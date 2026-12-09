"""Direct, duplicate-seat ReBeL-style search versus corrected advanced search.

Only complete two-hand group means enter inference. An excluded fixed pilot
freezes the confirmatory sample size from variance and throughput, never score.
Both players see DecisionView only; adaptive native bet sizes remain exact.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import json
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import signal
import time

import numpy as np

from .evaluation_stats import estimate
from .search_evaluate import _add_counts, _sample_action, _validate_limits, _write_json, freeze_plan

ARMS = ("rebel", "advanced")
DECISION_SECONDS = 30.
HARD_DECISION_SECONDS = 45.
INFERENCE_CAVEAT = (
    "Positive bb/100 means ReBeL-style learned PBS search beats corrected advanced search directly. "
    "The independent observation averages two seat-swapped hands sharing one deal. "
    "Pilot hands are excluded. An incomplete time-limited sample may select shorter "
    "hands and its interval is descriptive only. Pilot power is estimated, not guaranteed."
)


class DecisionHardLimit(RuntimeError):
    """A decision violated the safety limit; retain partial data and stop."""


@contextmanager
def decision_guard(seconds=HARD_DECISION_SECONDS):
    """Worker-local Unix timer; coordinator additionally checks wall deadlines.

    Python signal handling can be delayed inside a native call, so the measured
    post-call check and coordinator process termination remain necessary.
    """
    if not hasattr(signal, "setitimer"):
        raise RuntimeError("This experiment requires Unix decision timers")
    previous = signal.getsignal(signal.SIGALRM)
    def expired(signum, frame):
        raise DecisionHardLimit("Decision exceeded 45-second hard guard")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def default_configurations():
    from .advanced_search import AdvancedSearchConfig
    from .rebel_search import RebelSearchConfig
    return json.loads(json.dumps(dict(
        rebel=asdict(RebelSearchConfig(max_decision_seconds=DECISION_SECONDS, threads=4)),
        advanced=asdict(AdvancedSearchConfig(max_decision_seconds=DECISION_SECONDS)))))


def search_factory(arm, game, blueprint, config, seed, *, artifacts=None):
    if arm == "rebel":
        from .rebel_search import RebelSearchConfig, RebelSearchPolicy
        if artifacts is None:
            raise ValueError("Validated public-belief policy/value artifacts are required")
        return RebelSearchPolicy(game, blueprint, artifacts, seed=seed,
            config=RebelSearchConfig(**config))
    if arm == "advanced":
        from .advanced_search import AdvancedSearchConfig
        from .slumbot_search_policy import SlumbotSearchPolicy
        return SlumbotSearchPolicy(game, blueprint, AdvancedSearchConfig(**dict(config, seed=seed)))
    raise ValueError("Unknown search arm")


def _native_policy(arm, policy, view, deadline):
    if arm == "rebel":
        return policy.native_action_probabilities_from_view(view, decision_deadline=deadline)
    probabilities = policy.action_probabilities_from_view(view, decision_deadline=deadline)
    native = {}
    for action, probability in probabilities.items():
        value = view.native_actions[action]
        if value is None:
            if probability:
                raise ValueError("Control assigned mass to an illegal menu action")
            continue
        native[value] = native.get(value, 0.) + probability
    return native


def duplicate_group(game, blueprint, configurations, *, seed, phase, group_id,
                    deadline=math.inf, factory=search_factory, clock=time.monotonic,
                    progress=None, guard=decision_guard, artifacts=None):
    if phase not in ("pilot", "confirmatory") or seed < 0 or group_id < 0:
        raise ValueError("Invalid evaluation stream identity")
    streams = np.random.SeedSequence([seed, int(phase == "confirmatory"), group_id]).spawn(7)
    deck = np.random.default_rng(streams[0]).permutation(52)[:9]
    order = (0, 1) if group_id % 2 == 0 else (1, 0)
    row = dict(group_id=group_id, phase=phase, complete=False, legs_bb=[],
               rebel_seats=[], execution_order=list(order),
               diagnostics={arm: {} for arm in ARMS},
               decision_seconds={arm: [] for arm in ARMS},
               decision_streets={arm: [] for arm in ARMS})
    for seat in order:
        if clock() >= deadline:
            return row
        policies = {}
        for arm_index, arm in enumerate(ARMS):
            policy_seed = int(streams[1 + 2 * arm_index + seat].generate_state(1, dtype=np.uint64)[0])
            policies[arm] = factory(arm, game, blueprint, configurations[arm], policy_seed, artifacts=artifacts)
            policies[arm].reset_hand()
        action_rngs = [np.random.default_rng(streams[5 + actor]) for actor in (0, 1)]
        state, dealt = game.new_initial_state(), 0
        try:
            for _ in range(game.max_game_length() + 16):
                if state.is_terminal():
                    break
                if clock() >= deadline:
                    row["partial_leg"] = dict(rebel_seat=seat, dealt_cards=dealt)
                    return row
                if state.is_chance_node():
                    if dealt >= len(deck):
                        raise RuntimeError("Engine requested more than nine deal cards")
                    state.apply_action(int(deck[dealt]))
                    dealt += 1
                    continue
                actor = state.current_player()
                arm = "rebel" if actor == seat else "advanced"
                view = state.decision_view()
                started = clock()
                row["active_decision"] = dict(arm=arm, started_monotonic=started,
                                               hard_deadline_monotonic=started + HARD_DECISION_SECONDS)
                if progress:
                    progress(json.loads(json.dumps(row)))
                try:
                    with guard(HARD_DECISION_SECONDS):
                        probabilities = _native_policy(arm, policies[arm], view,
                            min(deadline, started + DECISION_SECONDS))
                finally:
                    elapsed = clock() - started
                    row["decision_seconds"][arm].append(elapsed)
                    row["decision_streets"][arm].append(view.street)
                    row.pop("active_decision", None)
                if elapsed >= HARD_DECISION_SECONDS:
                    raise DecisionHardLimit(f"{arm} measured decision took {elapsed:.6f}s")
                if clock() >= deadline:
                    row["partial_leg"] = dict(rebel_seat=seat, dealt_cards=dealt)
                    return row
                # The public engine validates the selected native amount. All
                # nonzero alternatives are validated on clones before sampling.
                for native, weight in probabilities.items():
                    if isinstance(native, bool) or not isinstance(native, (int, np.integer)):
                        raise ValueError("Native action IDs must be integers")
                    if weight:
                        state.clone().apply_native_action(int(native))
                action = _sample_action(probabilities, sorted(probabilities), action_rngs[actor])
                state.apply_native_action(action)
            if not state.is_terminal():
                raise RuntimeError("Evaluation hand exceeded engine bound")
            returns = state.returns()
            if len(returns) != 2 or not np.isfinite(returns).all() or abs(sum(returns)) > 1e-8:
                raise RuntimeError("Invalid or non-zero-sum settlement")
            row["legs_bb"].append(float(returns[seat]) / 100)
            row["rebel_seats"].append(seat)
        except DecisionHardLimit as exc:
            row.update(error=f"{type(exc).__name__}: {exc}",
                       partial_leg=dict(rebel_seat=seat, dealt_cards=dealt))
            return row
        finally:
            for arm, policy in policies.items():
                try:
                    _add_counts(row["diagnostics"][arm], policy.diagnostics())
                finally:
                    close = getattr(policy, "close", None)
                    if close is not None:
                        close()
            if progress:
                progress(json.loads(json.dumps(row)))
    row.update(complete=True, mean_bb=float(np.mean(row["legs_bb"])))
    return row


def timing(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(count=0, mean_seconds=None, median_seconds=None, min_seconds=None,
                    max_seconds=None, p95_seconds=None, over_30_seconds=0, over_45_seconds=0)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Decision timings must be finite and nonnegative")
    return dict(count=len(values), mean_seconds=float(values.mean()), median_seconds=float(np.median(values)),
                min_seconds=float(values.min()), max_seconds=float(values.max()),
                p95_seconds=float(np.quantile(values, .95)),
                over_30_seconds=int((values > 30).sum()), over_45_seconds=int((values >= 45).sum()))


def summarize(rows, *, complete, alpha=.05):
    if len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate group IDs")
    if any(not r["complete"] or len(r["legs_bb"]) != 2 for r in rows):
        raise ValueError("Only complete duplicate groups enter inference")
    diagnostics = {arm: {} for arm in ARMS}
    for row in rows:
        for arm in ARMS:
            _add_counts(diagnostics[arm], row.get("diagnostics", {}).get(arm, {}))
    timings = {arm: timing([value for row in rows for value in row.get("decision_seconds", {}).get(arm, [])])
               for arm in ARMS}
    by_street = {arm: {str(street): timing([value for row in rows for value, s in zip(
        row.get("decision_seconds", {}).get(arm, []), row.get("decision_streets", {}).get(arm, [])) if s == street])
        for street in range(4)} for arm in ARMS}
    return dict(completed_groups=len(rows), completed_hands=2 * len(rows),
        result=estimate([sum(r["legs_bb"]) / 2 for r in rows], alpha=alpha, complete=complete) if len(rows) >= 2 else None,
        search_diagnostics=diagnostics, decision_timing=timings, decision_timing_by_street=by_street,
        comparison_meaningful=diagnostics["rebel"].get("searched_decisions", 0) > 0,
        alpha=alpha, inference_caveat=INFERENCE_CAVEAT,
        inference_label="CONFIRMATORY" if complete else "DESCRIPTIVE_INCOMPLETE")


_worker_game = _worker_blueprint = _worker_configs = _worker_progress = None
_worker_artifacts = None
_worker_error = None


def _initialize(checkpoint, artifacts, configurations, progress, threads):
    global _worker_game, _worker_blueprint, _worker_configs, _worker_progress, _worker_error, _worker_artifacts
    try:
        import torch
        from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
        from .game import load_hunl_game
        from .persistent_range_search import warmup_compiled
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        warmup_compiled()
        payload = load_checkpoint_payload(checkpoint)
        _worker_game = load_hunl_game(payload["game"]["action_menu"])
        _worker_blueprint = LoadedHUNLPolicy(_worker_game, checkpoint)
        from .rebel_training import load_validated_artifacts
        _worker_artifacts = load_validated_artifacts(artifacts, _worker_blueprint)
        _worker_configs, _worker_progress = configurations, progress
        _worker_error = None
    except Exception as exc:
        _worker_error = f"{type(exc).__name__}: {exc}"


def _work(task):
    if _worker_error:
        raise RuntimeError(_worker_error)
    seed, phase, group_id, deadline = task
    return duplicate_group(_worker_game, _worker_blueprint, _worker_configs,
        seed=seed, phase=phase, group_id=group_id, deadline=deadline,
        progress=lambda row: _worker_progress.put(row), artifacts=_worker_artifacts)


class HeadToHeadRunner:
    def __init__(self, checkpoint, artifacts, configurations, workers, seed, threads=4):
        context = mp.get_context("spawn")
        self.progress = context.Queue()
        self.pool = context.Pool(workers, initializer=_initialize,
            initargs=(str(checkpoint), str(artifacts), configurations, self.progress, threads))
        self.workers, self.seed = workers, seed
        self.callback = None

    def collect(self, phase, count, deadline):
        started = time.monotonic()
        rows, pending, latest, next_id = [], {}, {}, 0
        error = None
        while (next_id < count or pending) and time.monotonic() < deadline:
            while next_id < count and len(pending) < self.workers:
                pending[next_id] = self.pool.apply_async(_work, ((self.seed, phase, next_id, deadline),))
                next_id += 1
            while True:
                try:
                    partial = self.progress.get_nowait()
                except Empty:
                    break
                if partial["phase"] == phase and partial["group_id"] in pending:
                    latest[partial["group_id"]] = partial
                    if self.callback:
                        self.callback("leg_progress", partial)
            ready = [i for i, job in pending.items() if job.ready()]
            halt = False
            # This parent process is not held up by a worker's native call.
            # Abort the experiment and terminate all workers if such a call
            # cannot deliver the signal-based 45-second guard promptly.
            for group_id, partial in latest.items():
                active = partial.get("active_decision")
                if active and group_id not in ready and time.monotonic() >= active["hard_deadline_monotonic"]:
                    error = f"DecisionHardLimit: worker group {group_id} exceeded 45 seconds"
                    partial["error"] = error
                    halt = True
                    break
            if halt:
                break
            for group_id in ready:
                try:
                    row = pending[group_id].get()
                except Exception as exc:
                    error, halt = f"{type(exc).__name__}: {exc}", True
                    break
                if not row["complete"]:
                    latest[group_id] = row
                    error, halt = row.get("error"), True
                    break
                pending.pop(group_id)
                latest.pop(group_id, None)
                rows.append(row)
                if self.callback:
                    self.callback("group_complete", row)
            if halt:
                break
            if not ready:
                time.sleep(min(.02, max(0, deadline - time.monotonic())))
        partial = [latest.get(i, dict(group_id=i, phase=phase, complete=False,
            legs_bb=[], progress_unavailable=True)) for i in sorted(pending)]
        return dict(rows=sorted(rows, key=lambda r: r["group_id"]), partial=partial,
                    seconds=time.monotonic() - started, error=error)

    def close(self):
        if getattr(self, "closed", False):
            return
        self.closed = True
        self.pool.terminate()
        self.pool.join()
        self.progress.close()
        self.progress.cancel_join_thread()


def _save_collection(output, phase, collection, *, complete=False, alpha=.05):
    path = output / f"{phase}.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w") as handle:
        for row in collection["rows"] + collection.get("partial", []):
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(path)
    summary = summarize(collection["rows"], complete=complete, alpha=alpha)
    summary.update(seconds=collection["seconds"], partial_groups=collection.get("partial", []), error=collection.get("error"))
    _write_json(output / f"{phase}.json", summary)
    return summary


def evaluate_with_runner(runner, output, *, identity, configurations, workers=4, threads=4,
                         seed=20261211, pilot_groups=16, minimum=500, maximum=10000,
                         max_seconds=24 * 3600, effect_bb100=2., alpha=.05,
                         power=.8, source_metadata=None, clock=time.monotonic):
    from .advanced_search import DEADLINE_FINALIZATION_REVISION
    from .advanced_search import ADVANCED_SEARCH_REVISION
    from .rebel_search import REBEL_SEARCH_REVISION
    _validate_limits(workers, pilot_groups, minimum, maximum, max_seconds, effect_bb100, alpha, power, seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("design.json", "report.json", "pilot.jsonl", "confirmatory.jsonl")):
        raise FileExistsError("Evaluation analysis already exists")
    started, rows = clock(), []
    deadline = started + max_seconds
    design = dict(experiment="rebel_search_direct_full_game_v1", identity=identity,
        source_metadata=source_metadata, configurations=configurations, workers=workers, threads_per_worker=threads,
        seed=seed, pilot_groups=pilot_groups, minimum=minimum, maximum=maximum,
        max_seconds=max_seconds, effect_bb100=effect_bb100, alpha=alpha, power=power, pilot_excluded=True,
        primary="rebel_vs_corrected_advanced_direct_bb100",
        earlier_streets="candidate learned public-belief value/policy search; control frozen P368",
        control="advanced_deadline_corrected_with_offmenu_model",
        advanced_search_revision=ADVANCED_SEARCH_REVISION,
        rebel_search_revision=REBEL_SEARCH_REVISION,
        shared_deadline_finalization_revision=DEADLINE_FINALIZATION_REVISION,
        observation="independent_two_hand_duplicate_deal_group",
        decision_limit_seconds=DECISION_SECONDS, hard_guard_seconds=HARD_DECISION_SECONDS,
        native_actions="exact engine bet amounts, including adaptive/off-menu actions",
        stopping_rule="fixed excluded pilot; freeze n from variance/throughput or fixed minimum if no candidate search; n or wall limit",
        inference_caveat=INFERENCE_CAVEAT)
    _write_json(output / "design.json", design)
    observed = {phase: {} for phase in ("pilot", "confirmatory")}
    partials = {phase: {} for phase in observed}
    saved_phases = set()
    active_phase, phase_started = "pilot", clock()
    def progress(event, row):
        phase, group_id = row["phase"], row["group_id"]
        if phase not in observed:
            raise ValueError("Unknown evaluation phase")
        if event == "group_complete":
            if not row.get("complete") or group_id in observed[phase]:
                raise ValueError("Invalid or duplicate completed evaluation group")
            observed[phase][group_id] = row
            partials[phase].pop(group_id, None)
            # These compact phase files are periodically published to cloud;
            # do not wait for a potentially day-long collection to finish.
            with (output / f"{phase}.jsonl").open("a") as handle:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        elif event == "leg_progress" and group_id not in observed[phase]:
            partials[phase][group_id] = row
        value = dict(event=event, elapsed_seconds=clock() - started, **row)
        _write_json(output / "progress.json", value)
        with (output / "progress.jsonl").open("a") as handle:
            handle.write(json.dumps(value, allow_nan=False) + "\n")
    runner.callback = progress
    report = dict(status="INCOMPLETE_PILOT", plan=None, pilot_excluded=True,
                  identity=identity, source_metadata=source_metadata, configurations=configurations)
    try:
        pilot = runner.collect("pilot", pilot_groups, deadline)
        report["pilot"] = _save_collection(output, "pilot", pilot, alpha=alpha)
        saved_phases.add("pilot")
        if pilot.get("error"):
            report.update(status="EVALUATION_ERROR", error=pilot["error"])
        elif len(pilot["rows"]) != pilot_groups:
            report["missing_pilot_groups"] = pilot_groups - len(pilot["rows"])
        else:
            plan = freeze_plan([r["mean_bb"] for r in pilot["rows"]], pilot_seconds=max(1e-9, pilot["seconds"]),
                remaining_seconds=max(0, deadline - clock()), minimum=minimum, maximum=maximum,
                effect_bb100=effect_bb100, alpha=alpha, power=power)
            plan.update(pilot_excluded=True, pilot_no_search_observed=not report["pilot"]["comparison_meaningful"])
            if plan["pilot_no_search_observed"]:
                selected = minimum if plan["feasible"] else 0
                plan.update(selected=selected, planned_groups=selected, planned_hands=2 * selected,
                    power_limited=True, estimated_power_at_target=None, estimated_detectable_effect_bb100=None,
                    power_estimates_unreliable=True, label="PILOT_SEARCH_COVERAGE_UNRESOLVED",
                    estimated_confirmatory_seconds=selected / plan["pilot_groups_per_second"])
            report["plan"] = plan
            _write_json(output / "plan.json", plan)
            if not plan["feasible"]:
                report["status"] = "INSUFFICIENT_TIME_FOR_MINIMUM"
            else:
                active_phase, phase_started = "confirmatory", clock()
                confirm = runner.collect("confirmatory", plan["planned_groups"], deadline)
                runner.close()
                rows = confirm["rows"]
                report.update(missing_groups=plan["planned_groups"] - len(rows), partial_groups=confirm.get("partial", []))
                report["status"] = ("EVALUATION_ERROR" if confirm.get("error") else
                    "COMPLETE" if len(rows) == plan["planned_groups"] else "INCOMPLETE_TIME_LIMIT")
                if confirm.get("error"):
                    report["error"] = confirm["error"]
                report["confirmation"] = _save_collection(output, "confirmatory", confirm,
                    complete=report["status"] == "COMPLETE", alpha=alpha)
                saved_phases.add("confirmatory")
    except KeyboardInterrupt:
        report.update(status="INTERRUPTED", error="Evaluation interrupted")
        raise
    except Exception as exc:
        report.update(status="EVALUATION_ERROR", error=f"{type(exc).__name__}: {exc}")
    finally:
        runner.close()
        if active_phase not in saved_phases:
            retained = dict(rows=sorted(observed[active_phase].values(), key=lambda row: row["group_id"]),
                partial=sorted(partials[active_phase].values(), key=lambda row: row["group_id"]),
                seconds=clock() - phase_started, error=report.get("error"))
            retained_summary = _save_collection(output, active_phase, retained, alpha=alpha)
            if active_phase == "pilot":
                report["pilot"] = retained_summary
                report["missing_pilot_groups"] = pilot_groups - len(retained["rows"])
            else:
                rows = retained["rows"]
                report.update(confirmation=retained_summary, partial_groups=retained["partial"],
                    missing_groups=report["plan"]["planned_groups"] - len(rows))
        summary = summarize(rows, complete=report["status"] == "COMPLETE", alpha=alpha)
        if report["status"] == "COMPLETE" and not summary["comparison_meaningful"]:
            report.update(status="SEARCH_NEVER_APPLIED")
            summary = summarize(rows, complete=False, alpha=alpha)
            summary["inference_label"] = "DESCRIPTIVE_SEARCH_NEVER_APPLIED"
            if summary["result"]:
                summary["result"].update(confirmatory=False, conclusion="rebel_search_never_applied")
            report["confirmation"].update(summary)
            _write_json(output / "confirmatory.json", report["confirmation"])
        report.update(summary)
        report.update(elapsed_seconds=clock() - started, max_seconds=max_seconds,
            workers_stopped=True, power_limited=bool(report["plan"] and report["plan"]["power_limited"]))
        _write_json(output / "report.json", report)
    return report


def run_evaluation(checkpoint, artifacts, output, *, configurations=None, workers=4, threads=4, **kwargs):
    from .advanced_search import AdvancedSearchConfig
    from .rebel_search import RebelSearchConfig
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload, sha256_file
    from .game import load_hunl_game
    from .rebel_training import load_validated_artifacts
    configurations = default_configurations() if configurations is None else configurations
    if set(configurations) != set(ARMS):
        raise ValueError("ReBeL candidate and corrected advanced configurations are required")
    RebelSearchConfig(**configurations["rebel"])
    AdvancedSearchConfig(**configurations["advanced"])
    if configurations["advanced"].get("early_search_enabled") is not False:
        raise ValueError("Corrected advanced control must preserve frozen P368 early-street play")
    if configurations["rebel"].get("threads") != threads:
        raise ValueError("Native threads must equal the per-worker compute allocation")
    if any(configurations[arm]["max_decision_seconds"] != DECISION_SECONDS for arm in ARMS):
        raise ValueError("Both arms require the same 30-second decision allowance")
    if type(threads) is not int or threads < 1:
        raise ValueError("Threads must be a positive integer")
    _validate_limits(workers, kwargs.get("pilot_groups", 16), kwargs.get("minimum", 500),
        kwargs.get("maximum", 10000), kwargs.get("max_seconds", 24 * 3600),
        kwargs.get("effect_bb100", 2.), kwargs.get("alpha", .05),
        kwargs.get("power", .8), kwargs.get("seed", 20261211))
    # Reject missing/invalid quality gates before spawning any game workers.
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload["game"]["action_menu"])
    blueprint = LoadedHUNLPolicy(game, checkpoint)
    load_validated_artifacts(artifacts, blueprint)
    identity = dict(checkpoint_sha256=sha256_file(checkpoint), frozen=True,
        artifact_manifest_sha256=sha256_file(Path(artifacts) / "manifest.json"))
    runner = HeadToHeadRunner(checkpoint, artifacts, configurations, workers,
                             kwargs.get("seed", 20261211), threads)
    try:
        return evaluate_with_runner(runner, output, identity=identity, configurations=configurations,
                                    workers=workers, threads=threads, **kwargs)
    finally:
        runner.close()
