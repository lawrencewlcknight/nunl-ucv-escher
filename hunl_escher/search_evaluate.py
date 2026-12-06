"""Budgeted, fixed-sample duplicate-deal evaluation of search on one blueprint.

The independent observation is the search player's average return across two
seat-swapped hands sharing one ordered deal. Pilot observations never enter the
reported win rate. Only pilot variance and throughput determine the frozen plan.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import json
import math
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import time

import numpy as np
from scipy.stats import norm

from .evaluation_stats import estimate, sample_plan


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _config_dict(config):
    return asdict(config) if is_dataclass(config) else dict(config or {})


def comparison_description(config):
    """Identify the modeled continuation game separately from the real opponent."""
    from .modicum import BELIEF_POLICY_REVISION
    players = _config_dict(config).get("continuation_players", "opponent")
    if players not in ("opponent", "both"):
        raise ValueError("Unknown continuation_players")
    return dict(
        search_variant=("both_player_continuations" if players == "both"
                        else "opponent_only_continuations"),
        continuation_players=players,
        belief_policy_revision=BELIEF_POLICY_REVISION,
        continuation_bias_multiplier=10,
        continuation_choice_visibility=("simultaneous_hidden" if players == "both"
                                        else "opponent_only"),
        search_arm="frozen_blueprint_with_depth_limited_search",
        baseline_arm="same_frozen_blueprint_without_search",
        interpretation="Continuation choices are inside the search model; the actual baseline opponent never searches.",
    )


def _add_counts(target, source):
    """Aggregate policy counters, including nested fallback-reason counts."""
    for key, value in source.items():
        if isinstance(value, dict):
            _add_counts(target.setdefault(key, {}), value)
        elif isinstance(value, (int, float, np.integer, np.floating)):
            if not math.isfinite(value):
                raise ValueError("Non-finite search diagnostic")
            target[key] = target.get(key, 0) + value
    return target


def _sample_action(probabilities, legal, rng):
    legal = tuple(legal)
    if not legal or any(a not in legal and p != 0 for a, p in probabilities.items()):
        raise ValueError("Policy returned an illegal action")
    weights = np.asarray([probabilities.get(a, 0) for a in legal], dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Policy returned invalid action probabilities")
    # Exactly one uniform per decision makes the common-random-number pairing
    # explicit, including decisions with only one legal action.
    cumulative = np.cumsum(weights / weights.sum())
    index = min(int(np.searchsorted(cumulative, rng.random(), side="right")), len(legal) - 1)
    return int(legal[index])


def duplicate_group(game, blueprint, search_factory, config, *, seed, phase,
                    group_id, deadline=math.inf, clock=time.monotonic,
                    progress=None):
    """Run one duplicate, coupling action uniforms by seat and decision ordinal.

    Deal, search and the two seat action streams are mutually independent.
    Each seat's action stream resets for the second leg, supplying common
    random numbers across the swap without changing either policy's marginal
    action distribution. Identical stochastic policies then cancel exactly.

    ``search_factory(game, blueprint, config, seed)`` returns a fresh policy per
    leg, supporting ``reset_hand()``, ``action_probabilities(state)`` and
    ``diagnostics()``. Its state interface must enforce information-set search:
    the evaluator never supplies the future predealt cards to either policy.
    The real Modicum wrapper extracts only the acting player's decision view.
    """
    if phase not in ("pilot", "confirmatory") or seed < 0 or group_id < 0:
        raise ValueError("Invalid evaluation stream identity")
    streams = np.random.SeedSequence([seed, 0 if phase == "pilot" else 1,
                                      group_id]).spawn(5)
    deck = np.random.default_rng(streams[0]).permutation(52)[:9]
    row = dict(group_id=group_id, phase=phase, legs_bb=[], search_seats=[],
               search_decisions=0, baseline_decisions=0, diagnostics={},
               complete=False)
    for search_seat in (0, 1):
        if clock() >= deadline:
            return row
        search_seed = int(streams[1 + search_seat].generate_state(1, dtype=np.uint64)[0])
        search = search_factory(game, blueprint, config, search_seed)
        search.reset_hand()
        action_rngs = [np.random.default_rng(streams[3 + seat]) for seat in (0, 1)]
        state, dealt = game.new_initial_state(), 0
        for _ in range(game.max_game_length() + 16):
            if state.is_terminal():
                break
            if clock() >= deadline:
                _add_counts(row["diagnostics"], search.diagnostics())
                row["partial_leg"] = dict(search_seat=search_seat,
                                          dealt_cards=dealt)
                return row
            if state.is_chance_node():
                if dealt >= len(deck):
                    raise RuntimeError("Engine requested more than nine deal cards")
                state.apply_action(int(deck[dealt]))
                dealt += 1
                continue
            searching = state.current_player() == search_seat
            if searching:
                probabilities = search.action_probabilities(state)
                row["search_decisions"] += 1
            else:
                probabilities = blueprint.action_probabilities_from_view(state.decision_view())
                row["baseline_decisions"] += 1
            action = _sample_action(probabilities, state.legal_actions(),
                                    action_rngs[state.current_player()])
            state.apply_action(action)
        if not state.is_terminal():
            raise RuntimeError("Evaluation hand exceeded engine bound")
        returns = state.returns()
        if len(returns) != 2 or not np.isfinite(returns).all() or abs(sum(returns)) > 1e-8:
            raise RuntimeError("Invalid or non-zero-sum hand settlement")
        row["legs_bb"].append(float(returns[search_seat]) / 100)
        row["search_seats"].append(search_seat)
        _add_counts(row["diagnostics"], search.diagnostics())
        if progress:
            # Snapshot copies prevent a queued progress event from mutating.
            progress(json.loads(json.dumps(row)))
    row.update(complete=True, mean_bb=float(np.mean(row["legs_bb"])))
    return row


def freeze_plan(pilot, *, pilot_seconds, remaining_seconds, minimum=1000,
                maximum=20000, effect_bb100=2., alpha=.05, power=.8,
                budget_fraction=.8):
    """Choose sample size from variance and throughput; never the pilot mean."""
    if (not math.isfinite(pilot_seconds) or pilot_seconds <= 0 or
            not math.isfinite(remaining_seconds) or remaining_seconds < 0 or
            not 0 < budget_fraction <= 1):
        raise ValueError("Invalid runtime planning inputs")
    base = sample_plan(pilot, minimum=minimum, maximum=maximum,
                       effect_bb100=effect_bb100, alpha=alpha, power=power)
    rate = len(pilot) / pilot_seconds
    affordable = max(0, int(budget_fraction * remaining_seconds * rate))
    feasible = affordable >= minimum
    selected = min(base["selected"], affordable) if feasible else 0
    variance = base["pilot_variance_bb2"]
    factor = float(norm.ppf(1 - alpha / 2) + norm.ppf(power))
    detectable = (100 * factor * math.sqrt(variance / selected)
                  if selected else None)
    noncentrality = ((effect_bb100 / 100) * math.sqrt(selected / variance)
                     if selected and variance > 0 else None)
    estimated_power = (float(norm.sf(norm.ppf(1 - alpha / 2) - noncentrality) +
                             norm.cdf(-norm.ppf(1 - alpha / 2) - noncentrality))
                       if noncentrality is not None else None)
    reasons = []
    if base["required"] > maximum:
        reasons.append("maximum_groups")
    if affordable < min(maximum, max(minimum, base["required"])):
        reasons.append("wall_budget")
    base.update(selected=selected, planned_groups=selected, planned_hands=2 * selected,
                requested_minimum=minimum, requested_maximum=maximum,
                capped=selected < base["required"], power_limited=selected < base["required"],
                cap_reasons=reasons, pilot_groups_per_second=rate,
                pilot_seconds=pilot_seconds, remaining_seconds=remaining_seconds,
                affordable_groups=affordable, budget_fraction=budget_fraction,
                feasible=feasible, frozen_before_confirmation=True,
                estimated_confirmatory_seconds=selected / rate,
                estimated_detectable_effect_bb100=detectable,
                estimated_power_at_target=estimated_power,
                power_caveat="Normal-approximation planning from a small pilot variance estimate; target power is not guaranteed.",
                degenerate_pilot_variance=variance == 0,
                label=("INFEASIBLE_MINIMUM" if not feasible else
                       "POWER_LIMITED" if selected < base["required"] else
                       "DEGENERATE_PILOT_VARIANCE" if variance == 0 else "TARGET_POWER_PLANNED"))
    if variance == 0:
        # A short zero-variance pilot (especially with paired common random
        # numbers) cannot establish a zero-variance population or target power.
        base.update(required=None, capped=False, power_limited=True,
                    estimated_detectable_effect_bb100=None,
                    estimated_power_at_target=None,
                    label="VARIANCE_UNRESOLVED" if feasible else "INFEASIBLE_MINIMUM")
        base["cap_reasons"].append("pilot_variance_unresolved")
    return base


def summarize_groups(rows, *, alpha=.05, complete=True):
    """A full-game search-positive estimate; SE clusters the two duplicate legs."""
    if any(not row["complete"] or len(row["legs_bb"]) != 2 for row in rows):
        raise ValueError("Only complete duplicate groups enter the estimate")
    if len({row["group_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate group identifiers")
    result = (estimate([sum(row["legs_bb"]) / 2 for row in rows],
                       alpha=alpha, complete=complete) if len(rows) >= 2 else None)
    diagnostics = {}
    for row in rows:
        _add_counts(diagnostics, row.get("diagnostics", {}))
    decisions = sum(row.get("search_decisions", 0) for row in rows)
    searched = diagnostics.get("searched_decisions", 0)
    fallback = diagnostics.get("fallback_decisions", 0)
    return dict(completed_groups=len(rows), completed_hands=2 * len(rows),
                search_decisions=decisions,
                baseline_decisions=sum(row.get("baseline_decisions", 0) for row in rows),
                search_diagnostics=diagnostics,
                search_coverage_percent=100 * searched / decisions if decisions else None,
                search_fallback_percent=100 * fallback / decisions if decisions else None,
                searched_decisions=searched, fallback_decisions=fallback,
                comparison_meaningful=searched > 0, result=result)


_worker_game = _worker_blueprint = _worker_config = _worker_progress = None
_worker_error = None


def _search_factory(game, blueprint, config, seed):
    from .modicum import ModicumConfig, ModicumPolicy
    return ModicumPolicy(game, blueprint, ModicumConfig(**dict(config, seed=seed)))


def _initialize_worker(checkpoint, config, progress_queue):
    global _worker_game, _worker_blueprint, _worker_config, _worker_progress, _worker_error
    try:
        import torch
        from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
        from .game import load_hunl_game
        torch.set_num_threads(1)
        payload = load_checkpoint_payload(checkpoint)
        _worker_game = load_hunl_game(payload["game"]["action_menu"])
        # One immutable model shared by both arms in this worker. No critic,
        # optimizer, training replay or policy refit is involved.
        _worker_blueprint = LoadedHUNLPolicy(_worker_game, checkpoint)
        _worker_config, _worker_progress = config, progress_queue
        _worker_error = None
    except Exception as exc:
        _worker_error = f"{type(exc).__name__}: {exc}"


def _worker_group(task):
    if _worker_error:
        raise RuntimeError(_worker_error)
    seed, phase, group_id, deadline = task
    return duplicate_group(_worker_game, _worker_blueprint, _search_factory,
        _worker_config, seed=seed, phase=phase, group_id=group_id, deadline=deadline,
        progress=lambda row: _worker_progress.put(row))


class ProcessGroupRunner:
    """Bounded dispatch with killable workers, including the one-worker case."""
    def __init__(self, checkpoint, config, workers, seed):
        context = mp.get_context("spawn")
        self.progress = context.Queue()
        self.pool = context.Pool(workers, initializer=_initialize_worker,
            initargs=(str(checkpoint), config, self.progress))
        self.workers, self.seed = workers, seed
        self.progress_callback = None

    def set_progress_callback(self, callback):
        self.progress_callback = callback

    def collect(self, phase, count, deadline):
        started = time.monotonic()
        rows, pending, latest, next_id = [], {}, {}, 0
        def partial_rows(extra=None):
            records = {i: latest.get(i, dict(group_id=i, phase=phase, complete=False,
                legs_bb=[], progress_unavailable=True)) for i in pending}
            if extra is not None:
                records[extra["group_id"]] = extra
            return [records[i] for i in sorted(records)]

        while (next_id < count or pending) and time.monotonic() < deadline:
            while next_id < count and len(pending) < self.workers:
                pending[next_id] = self.pool.apply_async(
                    _worker_group, ((self.seed, phase, next_id, deadline),))
                next_id += 1
            while True:
                try:
                    row = self.progress.get_nowait()
                except Empty:
                    break
                if row["phase"] == phase and row["group_id"] in pending:
                    latest[row["group_id"]] = row
                    if self.progress_callback:
                        self.progress_callback("leg_progress", row)
            ready = [i for i, result in pending.items() if result.ready()]
            for group_id in ready:
                try:
                    row = pending[group_id].get()
                except Exception as exc:
                    return dict(rows=rows, partial=partial_rows(),
                        seconds=time.monotonic() - started,
                        error=f"{type(exc).__name__}: {exc}")
                pending.pop(group_id)
                latest.pop(group_id, None)
                if row["complete"]:
                    rows.append(row)
                    if self.progress_callback:
                        self.progress_callback("group_complete", row)
                else:
                    latest[group_id] = row
                    return dict(rows=rows, partial=partial_rows(row),
                                seconds=time.monotonic() - started)
            if not ready:
                time.sleep(min(.01, max(0, deadline - time.monotonic())))
        partial = partial_rows()
        return dict(rows=sorted(rows, key=lambda row: row["group_id"]),
                    partial=partial, seconds=time.monotonic() - started)

    def close(self):
        # Never wait for a slow search call after the shared wall deadline.
        if getattr(self, "closed", False):
            return
        self.closed = True
        self.pool.terminate()
        self.pool.join()
        self.progress.close()
        self.progress.cancel_join_thread()


def _save_phase(output, phase, collection, raw_journals, alpha=.05):
    rows, partial = collection["rows"], collection.get("partial", [])
    summary = summarize_groups(rows, alpha=alpha, complete=False)
    summary.update(seconds=collection["seconds"], partial_groups=partial,
                   missing_partial_groups=len(partial),
                   error=collection.get("error"))
    _write_json(output / f"{phase}.json", summary)
    if raw_journals:
        with (output / f"{phase}.jsonl").open("x") as handle:
            for row in rows + partial:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
    return summary


def evaluate_with_runner(runner, output, *, identity, config=None, seed=582019,
                         workers=1, pilot_groups=16, minimum=1000, maximum=20000,
                         max_seconds=3600., effect_bb100=2., alpha=.05, power=.8,
                         source_metadata=None, raw_journals=True,
                         started=None, clock=time.monotonic):
    """Inject a runner for deterministic tests; production uses child processes.

    A runner returns ``{rows, partial, seconds}`` from ``collect(phase, n,
    deadline)`` and implements ``close()``. Output is a new directory.
    """
    _validate_limits(workers, pilot_groups, minimum, maximum, max_seconds,
                     effect_bb100, alpha, power, seed)
    comparison = comparison_description(config)
    started = clock() if started is None else started
    deadline = started + max_seconds
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    design = dict(arms={"search": identity, "no_search": identity},
        matched_blueprint=True, frozen_blueprint=True, source_metadata=source_metadata,
        comparison=comparison,
        search_config=_config_dict(config), seed=seed, workers=workers,
        pilot_groups=pilot_groups, minimum=minimum, maximum=maximum,
        max_seconds=max_seconds, effect_bb100=effect_bb100, alpha=alpha, power=power,
        confidence=1 - alpha, pilot_excluded=True,
        observation="independent_seat_swapped_duplicate_group_average_bb",
        direction="positive means search beats the same blueprint without search",
        inference_caveat="Time-limited incomplete samples may select shorter hands; their intervals are descriptive only. Pilot-based power is estimated, not guaranteed.",
        deal="same nine predealt cards by seat in both legs; independent groups",
        random_streams="SeedSequence([seed, phase_id, group_id]).spawn(5): deal, two independent search seeds, two independent seat action streams",
        duplicate_action_coupling="Per-seat action streams reset in each leg; one uniform per seat decision ordinal. No policy outcome enters the coupling. Groups and phases remain independent.",
        stopping_rule="fixed pilot, freeze n using only variance/throughput, then fixed n or hard wall deadline",
        budget_fraction=.8, raw_journals=raw_journals)
    _write_json(output / "design.json", design)
    if hasattr(runner, "set_progress_callback"):
        def save_progress(event, row):
            record = dict(event=event, elapsed_seconds=clock() - started, **row)
            _write_json(output / "progress.json", record)
            if raw_journals:
                with (output / "progress.jsonl").open("a") as handle:
                    handle.write(json.dumps(record, allow_nan=False) + "\n")
        runner.set_progress_callback(save_progress)
    report = dict(status="INCOMPLETE_PILOT", plan=None, result=None,
                  completed_groups=0, completed_hands=0, pilot_excluded=True,
                  identity=identity, matched_blueprint=True, source_metadata=source_metadata,
                  comparison=comparison, search_config=_config_dict(config),
                  missing_groups=None, partial_groups=[], missing_partial_groups=0)
    main = []
    try:
        pilot = runner.collect("pilot", pilot_groups, deadline)
        if pilot.get("error") or len(pilot["rows"]) != pilot_groups:
            runner.close()  # Kill unfinished searches before writing reports.
        report["pilot"] = _save_phase(output, "pilot", pilot, raw_journals, alpha)
        if pilot.get("error"):
            report.update(status="EVALUATION_ERROR", error=pilot["error"])
        elif len(pilot["rows"]) == pilot_groups:
            plan = freeze_plan([sum(r["legs_bb"]) / 2 for r in pilot["rows"]],
                pilot_seconds=max(pilot["seconds"], 1e-9),
                remaining_seconds=max(0, deadline - clock()),
                minimum=minimum, maximum=maximum, effect_bb100=effect_bb100,
                alpha=alpha, power=power)
            if not report["pilot"]["comparison_meaningful"]:
                # A zero-coverage pilot cannot justify spending the remaining
                # budget comparing two effective blueprint-only policies.
                plan.update(feasible=False, selected=0, planned_groups=0,
                    planned_hands=0, label="SEARCH_NEVER_APPLIED",
                    infeasible_reason="search_never_applied")
            report["plan"] = plan
            _write_json(output / "plan.json", plan)  # Before ANY confirmation call.
            if not plan["feasible"]:
                report["status"] = ("SEARCH_NEVER_APPLIED" if
                    plan.get("infeasible_reason") == "search_never_applied" else
                    "INSUFFICIENT_TIME_FOR_MINIMUM")
            else:
                confirm = runner.collect("confirmatory", plan["selected"], deadline)
                runner.close()
                main = confirm["rows"]
                report["confirmation"] = _save_phase(output, "confirmatory", confirm, raw_journals, alpha)
                report.update(missing_groups=plan["selected"] - len(main),
                    partial_groups=confirm.get("partial", []),
                    missing_partial_groups=len(confirm.get("partial", [])))
                report["status"] = ("EVALUATION_ERROR" if confirm.get("error") else
                    "COMPLETE" if len(main) == plan["selected"] else "INCOMPLETE_TIME_LIMIT")
                if confirm.get("error"):
                    report["error"] = confirm["error"]
        else:
            report.update(missing_pilot_groups=pilot_groups - len(pilot["rows"]),
                partial_groups=pilot.get("partial", []),
                missing_partial_groups=len(pilot.get("partial", [])))
    except Exception as exc:
        report.update(status="EVALUATION_ERROR", error=f"{type(exc).__name__}: {exc}")
    finally:
        runner.close()
        report.update(summarize_groups(main, alpha=alpha, complete=report["status"] == "COMPLETE"))
        if report["result"] and not report["comparison_meaningful"]:
            report["result"].update(confirmatory=False, conclusion="search_never_applied")
            if report["status"] == "COMPLETE":
                report.update(status="SEARCH_NEVER_APPLIED", no_search_applied_phase="confirmatory")
        seconds = clock() - started
        report.update(elapsed_seconds=seconds, max_seconds=max_seconds,
            confirmatory_groups_per_second=(len(main) / report["confirmation"]["seconds"]
                if main and report.get("confirmation", {}).get("seconds", 0) > 0 else None),
            power_limited=bool(report["plan"] and report["plan"]["power_limited"]),
            inference_caveat=design["inference_caveat"],
            inference_label=("INCOMPLETE" if report["status"] != "COMPLETE" else
                "COMPLETE_POWER_LIMITED" if report["plan"]["power_limited"] else "COMPLETE"))
        _write_json(output / "report.json", report)
    return report


def _validate_limits(workers, pilot_groups, minimum, maximum, max_seconds,
                     effect_bb100, alpha, power, seed):
    if (any(type(x) is not int for x in (workers, pilot_groups, minimum, maximum, seed))
            or workers < 1 or pilot_groups < 2 or not 2 <= minimum <= maximum
            or seed < 0 or not all(math.isfinite(x) and x > 0
                                  for x in (max_seconds, effect_bb100))
            or not 0 < alpha < 1 or not .5 < power < 1):
        raise ValueError("Invalid statistical or execution limits")


def run_evaluation(checkpoint, output, *, config=None, workers=1, **kwargs):
    """Evaluate one immutable policy artifact with and without Modicum search."""
    from .checkpointing import sha256_file
    from .modicum import ModicumConfig
    config = _config_dict(config if config is not None else ModicumConfig())
    # Validate before spawning workers or creating artifacts.
    _validate_limits(workers, kwargs.get("pilot_groups", 16), kwargs.get("minimum", 1000),
        kwargs.get("maximum", 20000), kwargs.get("max_seconds", 3600.),
        kwargs.get("effect_bb100", 2.), kwargs.get("alpha", .05), kwargs.get("power", .8),
        kwargs.get("seed", 582019))
    ModicumConfig(**config)
    if Path(output).exists():
        raise FileExistsError(output)
    started = time.monotonic()
    checkpoint = Path(checkpoint).resolve(strict=True)
    identity = dict(checkpoint=str(checkpoint), sha256=sha256_file(checkpoint))
    runner = ProcessGroupRunner(checkpoint, config, workers, kwargs.get("seed", 582019))
    try:
        return evaluate_with_runner(runner, output, identity=identity, config=config,
                                    workers=workers, started=started, **kwargs)
    except BaseException:
        runner.close()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", type=Path, help="JSON ModicumConfig fields")
    parser.add_argument("--source-metadata", type=Path, help="Optional source identity JSON")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=582019)
    parser.add_argument("--pilot-groups", type=int, default=16)
    parser.add_argument("--minimum", type=int, default=1000)
    parser.add_argument("--maximum", type=int, default=20000)
    parser.add_argument("--max-seconds", type=float, default=3600.)
    parser.add_argument("--effect-bb100", type=float, default=2.)
    parser.add_argument("--no-raw-journals", dest="raw_journals", action="store_false")
    args = vars(parser.parse_args(argv))
    for name in ("config", "source_metadata"):
        if args[name] is not None:
            args[name] = json.loads(args[name].read_text())
    report = run_evaluation(**args)
    print(json.dumps(report, indent=2))
    if report["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
