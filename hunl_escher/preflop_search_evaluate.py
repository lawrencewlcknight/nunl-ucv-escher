"""Twelve hours of fresh duplicate-deal play, followed by shutdown and analysis.

The number of hands is an outcome of this time-bounded experiment. It is never
a stopping target, and no score is used to alter the selected worker layout.
"""
from __future__ import annotations

from dataclasses import asdict
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from functools import partial
import json
import math
import os
from pathlib import Path
from queue import Empty
import time

from . import throughput_search_evaluate as shared
from . import balanced_flop_evaluate as balanced
from .combined_affinity import allocate_cpu_sets, apply_cpu_set
from .evaluation_stats import estimate
from .search_evaluate import _write_json

ARMS = ("preflop", "balanced_flop")
DEFAULT_SEED = 20261224
PLAY_SECONDS = 12 * 3600
INITIALIZATION_MAX_SECONDS = 1800
DECISION_SECONDS = 60.
HARD_DECISION_SECONDS = 75.
COMMON_ITERATION_CEILING = 1048576
decision_guard = shared.decision_guard
DecisionHardLimit = shared.DecisionHardLimit
_process_peak_bytes = shared._process_peak_bytes
INFERENCE_CAVEAT = (
    "Exploratory time-bounded comparison. The main study stops after twelve hours of play, "
    "independently of winnings, variance or hand count. Only complete seat-swapped duplicate "
    "pairs enter the score and pair-based Student interval. The achieved sample size is random; "
    "time censoring can favor shorter hands and intervals are descriptive, not a fixed-sample "
    "confirmatory guarantee. Partial pairs and all fallbacks remain in attempt diagnostics. "
    "Two hands of a duplicate pair are one independent dealt observation. Positive bb/100 "
    "favors adding preflop search to the shared balanced-flop and throughput-optimised compiled turn/river solver with full river sweeps."
)


def default_configurations(threads=12, artifact_directory=""):
    from .preflop_search_cloud import policy_configurations
    return policy_configurations(threads, artifact_directory=artifact_directory)


def search_factory(arm, game, blueprint, config, seed):
    if arm not in ARMS:
        raise ValueError("Unknown search arm")
    if config.get("batch_size") != 48:
        raise ValueError("Both arms require identical full river-sweep integration")
    if arm == "preflop":
        from .preflop_search import PreflopSearchConfig, PreflopSearchPolicy
        return PreflopSearchPolicy(game, blueprint,
            PreflopSearchConfig(**dict(config, seed=seed)))
    from .combined_balanced_flop_search import CombinedBalancedFlopConfig, CombinedBalancedFlopPolicy
    return CombinedBalancedFlopPolicy(game, blueprint,
        CombinedBalancedFlopConfig(**dict(config, seed=seed)))


def duplicate_group(game, blueprint, configurations, **kwargs):
    factory = kwargs.pop("factory", search_factory)
    return shared.duplicate_group(game, blueprint, configurations, factory=factory,
                                  arms=ARMS, **kwargs)


def _initialize(checkpoint, configurations):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .game import load_hunl_game
    from .combined_range_search import warmup_compiled as warmup_combined
    from .flop_solver import warmup_compiled as warmup_flop
    from .balanced_flop_rollouts import get_worker_pool
    from .preflop_rollouts import get_worker_pool as get_preflop_pool
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload["game"]["action_menu"])
    warmup_combined()
    warmup_flop()
    blueprint = LoadedHUNLPolicy(game, checkpoint)
    get_worker_pool(configurations["balanced_flop"]["parallel_rollout_workers"],
        action_menu=game.action_menu,
        feature_encoder_metadata=blueprint.feature_encoder.metadata())
    get_preflop_pool(configurations["preflop"]["parallel_rollout_workers"],
        action_menu=game.action_menu,
        feature_encoder_metadata=blueprint.feature_encoder.metadata())
    return game, blueprint


def _worker_loop(worker_id, tasks, messages, checkpoint, configurations, *, cpu_sets):
    try:
        # A dedicated group lets parent cancellation stop every rollout child,
        # even when this match process is interrupted during native search.
        if hasattr(os, "setsid"):
            os.setsid()
        affinity = apply_cpu_set(cpu_sets[worker_id])
        game, blueprint = _initialize(checkpoint, configurations)
        def emit(event, row):
            row.update(worker_id=worker_id, worker_cpu_affinity=affinity)
            if event == "result":
                row["finished_monotonic"] = time.monotonic()
            messages.put((worker_id, event, row))
        messages.put((worker_id, "ready", dict(pid=os.getpid(), cpu_affinity=affinity,
            rollout_workers_per_street=configurations["balanced_flop"]["parallel_rollout_workers"],
            resident_rollout_pools=2, rollout_streets_execute_sequentially=True)))
        while True:
            task = tasks.get()
            if task is None:
                return
            seed, phase, group_id, deadline = task
            row = duplicate_group(game, blueprint, configurations, seed=seed, phase=phase,
                group_id=group_id, deadline=deadline, progress=lambda row: emit("progress", row))
            emit("result", row)
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))
    finally:
        from .balanced_flop_rollouts import shutdown_worker_pools
        from .preflop_rollouts import shutdown_worker_pools as shutdown_preflop_pools
        try:
            shutdown_worker_pools()
        finally:
            shutdown_preflop_pools()


class HeadToHeadRunner(balanced.HeadToHeadRunner):
    """Persistent workers and a dynamic queue of whole duplicate pairs."""
    def __init__(self, checkpoint, configurations, workers, seed, threads=12):
        if (workers, threads) != (2, 12):
            raise ValueError("The fixed study requires two twelve-thread match teams")
        self.cpu_sets = allocate_cpu_sets(workers, threads)
        self.ready_records = {}
        super().__init__(checkpoint, configurations, workers, seed, threads,
            worker_target=partial(_worker_loop, cpu_sets=self.cpu_sets))

    def wait_ready(self, timeout=INITIALIZATION_MAX_SECONDS):
        deadline = time.monotonic() + timeout
        while len(self.available) < self.workers:
            if time.monotonic() >= deadline:
                raise RuntimeError("Match worker initialization exceeded its separate 30-minute allowance")
            try:
                worker_id, event, value = self.progress.get(timeout=max(1e-9, min(.1, deadline - time.monotonic())))
            except Empty:
                self._check_workers()
                continue
            if event == "error":
                raise RuntimeError(f"Worker {worker_id} initialization failed: {value}")
            if event != "ready" or worker_id in self.available:
                raise RuntimeError("Unexpected worker event before main-study start")
            self.available.add(worker_id)
            self.ready_records[str(worker_id)] = value
        self._check_workers()
        return self.ready_records

    def _check_workers(self):
        for worker_id, process in self.processes.items():
            if process.exitcode is not None:
                raise RuntimeError(f"Worker {worker_id} exited unexpectedly with code {process.exitcode}; no retry")

    def collect_until(self, deadline, *, started=None):
        """No count target: issue the next independent pair whenever a worker frees."""
        if len(self.available) != self.workers:
            raise RuntimeError("All match workers must be initialized before starting the play clock")
        started = time.monotonic() if started is None else started
        rows, pending, latest, next_id, error = [], {}, {}, 0, None

        def receive(worker_id, event, value):
            nonlocal error
            if event == "error":
                error = f"Worker {worker_id}: {value}"
                return
            if (worker_id not in pending or event not in ("progress", "result")
                    or value["phase"] != "main" or value["group_id"] != pending[worker_id]):
                raise RuntimeError("Unexpected worker result; pair retries and duplicate results are forbidden")
            latest[value["group_id"]] = value
            finished = value.get("finished_monotonic", math.inf)
            accepted = event == "result" and value["complete"] and finished <= deadline
            if accepted:
                rows.append(value)
                latest.pop(value["group_id"], None)
                pending.pop(worker_id)
                self.available.add(worker_id)
            elif event == "result":
                if value.get("error"):
                    error = value["error"]
                elif finished < deadline:
                    error = "Worker returned an incomplete pair before the study deadline"
            # The completed pair is owned by the returned collection before
            # auxiliary publication can fail. This keeps the canonical journal
            # and the final score consistent even if progress-file I/O fails.
            if self.callback:
                self.callback("group_complete" if accepted else "leg_progress", value)

        try:
            while time.monotonic() < deadline:
                while True:
                    try:
                        receive(*self.progress.get_nowait())
                    except Empty:
                        break
                if error:
                    break
                self._check_workers()
                now = time.monotonic()
                for row in latest.values():
                    active = row.get("active_decision")
                    if active and now >= active["hard_deadline_monotonic"]:
                        error = f"DecisionHardLimit: group {row['group_id']} exceeded 75 seconds"
                        row.update(error=error, censored_decision=dict(active,
                            observed_seconds=now - active["started_monotonic"]))
                        break
                if error:
                    break
                while self.available and time.monotonic() < deadline:
                    worker_id = min(self.available)
                    self.available.remove(worker_id)
                    pending[worker_id] = next_id
                    self.queues[worker_id].put((self.seed, "main", next_id, deadline))
                    next_id += 1
                time.sleep(min(.01, max(0., deadline - time.monotonic())))
            # Accept already received, pre-deadline completions. Never let a
            # match finish its second leg after the fixed play window.
            while True:
                try:
                    receive(*self.progress.get_nowait())
                except Empty:
                    break
        except BaseException as exc:
            error = f"{type(exc).__name__}: {exc}"
        stopped_at = time.monotonic()
        partial_rows = []
        for group_id in sorted(pending.values()):
            row = latest.get(group_id, dict(group_id=group_id, phase="main", complete=False,
                legs_bb=[], progress_unavailable=True))
            if row.get("complete"):
                row = dict(row, complete=False, completed_after_deadline=True)
            row["censoring_reason"] = "evaluation_error" if error else "fixed_play_deadline"
            active = row.get("active_decision")
            if active:
                row["censored_decision"] = dict(active,
                    observed_seconds=max(0., stopped_at - active["started_monotonic"]))
            partial_rows.append(row)
        shutdown_started = time.monotonic()
        try:
            self.close()
        except Exception as exc:
            error = "; ".join(filter(None, [error, f"Worker shutdown failed: {exc}"]))
        return dict(rows=sorted(rows, key=lambda row: row["group_id"]), partial=partial_rows,
            error=error, attempted_groups=next_id, seconds=stopped_at - started,
            shutdown_seconds=time.monotonic() - shutdown_started,
            stop_reason="evaluation_error" if error else "fixed_play_deadline",
            time_budget_reached=stopped_at >= deadline)


def _diagnostics(rows):
    result = shared._diagnostics(rows, arms=ARMS,
        diagnostic_prefixes={arm: "parallel" for arm in ARMS})
    quality = {}
    for arm in ARMS:
        counts = result["search_diagnostics"][arm]
        attempts = result["decision_timing_by_street"][arm]["2"]["count"]
        applied = counts.get("street_2_searched", 0)
        # Historical policy diagnostic names are shared by both integration
        # modes; expose neutral names in this experiment's analytical report.
        quality[arm] = dict(
            attempted_turn_decisions=attempts,
            deployed_turn_decisions=applied,
            fallback_turn_decisions=max(0, attempts - applied),
            completed_turn_rounds=counts.get("river_sweep_turn_update_rounds", 0),
            completed_full_sweeps=counts.get("parallel_backend_completed_full_sweeps", 0),
            public_card_evaluations=counts.get("parallel_backend_completed_card_evaluations", 0),
            mean_deployed_turn_mixture=(counts.get("river_sweep_turn_deployed_mixture_sum", 0.)
                / attempts if attempts else None))
    result["river_integration_quality"] = quality
    result["iteration_scope"] = ("One complete turn sweep is one CFR round. "
        "Both arms evaluate all 48 public rivers and apply identical admission and "
        "blueprint-mixture rules to completed CFR rounds. Preflop and flop rounds are reported separately.")
    # The existing helper expects balanced_flop/parallel. Remap each real arm
    # separately so shared flop diagnostics retain their actual agent identity.
    flop_quality, flop_usage = {}, {}
    for actual_arm in ARMS:
        mapped = []
        for row in rows:
            mapped.append({key: {("balanced_flop" if arm == actual_arm else "parallel"): record
                for arm, record in value.items()} if isinstance(value, dict)
                and any(arm in value for arm in ARMS) else value
                for key, value in row.items()})
        extra = balanced._diagnostics(mapped)
        flop_quality[actual_arm] = extra["balanced_flop_quality"]
        flop_usage[actual_arm] = extra["balanced_flop_resource_usage"]
    result["balanced_flop_quality"] = flop_quality
    result["balanced_flop_resource_usage"] = flop_usage
    result["preflop_quality"] = {key: value for key, value in
        result["search_diagnostics"]["preflop"].items() if key.startswith("preflop_")}
    total_usage = {}
    for arm in ARMS:
        parent = result["decision_resource_usage"][arm]
        counts = result["search_diagnostics"][arm]
        child_cpu = (counts.get("flop_rollout_worker_cpu_seconds", 0.)
                     + counts.get("preflop_rollout_worker_cpu_seconds", 0.))
        total_usage[arm] = dict(parent_cpu_seconds=parent["cpu_seconds"],
            rollout_child_cpu_seconds=child_cpu,
            measured_total_cpu_seconds=parent["cpu_seconds"] + child_cpu,
            mean_effective_cores_cpu_over_wall=(parent["cpu_seconds"] + child_cpu)
                / parent["wall_seconds"] if parent["wall_seconds"] else None,
            scope="Parent plus reported completed rollout tasks; cancelled/unreported child work may be omitted.")
    result["total_decision_resource_usage"] = total_usage
    result["preflop_computation_scope"] = (
        "Certified prepared strategies may be reused only for the identical public history, actor, "
        "legal action menu and normalized exact-combination beliefs for both players. Prepared "
        "learning batches are reported separately from live batches; the preparation-completed-batches "
        "counter sums certificate batch counts on each reuse and is not unique offline work. "
        "Actual-class updates and ESS likewise describe the selected certificate when reused. "
        "No offline visits or regrets "
        "are added to live solver counts. Isolated preparation/preflight fixtures do not establish actual "
        "reuse coverage: a real prior own action changes its exact likelihood and typically invalidates "
        "the isolated reraised artifact. Other states use independently admitted live search or P368.")
    result["cpu_measurement_scope"] = "Parent decision CPU and separately reported rollout-child CPU; idle rollout pools do not add CPU allocation."
    result["memory_scope"] = "Parent RSS excludes resident rollout-child memory; process-tree memory is reported by qualification."
    return result


def summarize(rows, *, alpha=.05):
    if len({row["group_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate pair IDs")
    if any(not row["complete"] or len(row["legs_bb"]) != 2 for row in rows):
        raise ValueError("Only complete two-hand duplicate pairs enter inference")
    result = estimate([sum(row["legs_bb"]) / 2 for row in rows], alpha=alpha,
                      complete=False) if len(rows) >= 2 else None
    if result:
        result.update(confirmatory=False, exploratory=True, conclusion="time_bounded_descriptive")
    diagnostics = _diagnostics(rows)
    meaningful = (diagnostics["search_diagnostics"]["preflop"].get("preflop_searched_decisions", 0) > 0
        and all(sum(diagnostics["search_diagnostics"][arm].get(f"street_{street}_searched", 0)
                    for street in (2, 3)) > 0 for arm in ARMS))
    return dict(completed_groups=len(rows), completed_hands=2 * len(rows),
        independent_dealt_observations=len(rows), random_achieved_sample_size=True,
        result=result, **diagnostics, comparison_meaningful=meaningful, alpha=alpha,
        inference_label="DESCRIPTIVE_TIME_BOUNDED", inference_caveat=INFERENCE_CAVEAT,
        search_coverage_caveat=None if meaningful else "Candidate never deployed preflop search or at least one arm never deployed late-street search.")


def validate_qualification(qualification, checkpoint_hash, *, seed=DEFAULT_SEED):
    if (qualification.get("status") != "PASS" or not qualification.get("admission_gate_passed")
            or not qualification.get("workers_stopped")):
        raise ValueError("A passed engineering qualification with stopped workers is required")
    if qualification.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Qualification checkpoint hash differs from the scored P368 checkpoint")
    layout = qualification.get("selected_layout", {})
    workers, threads = layout.get("workers"), layout.get("threads")
    if (workers, threads) != (2, 12):
        raise ValueError("Qualification must use the fixed two twelve-thread matches")
    artifact_directory = qualification.get("artifact_directory", "")
    if not artifact_directory or not qualification.get("artifact_manifest_sha256"):
        raise ValueError("Qualification must bind a frozen preflop preparation artifact")
    configurations = default_configurations(threads=threads, artifact_directory=artifact_directory)
    for config in configurations.values():
        config["seed"] = seed
    if qualification.get("configurations") != configurations:
        raise ValueError("Scoring must use the exact qualified frozen configurations")
    return workers, threads, configurations


def _summary_markdown(report):
    result = report.get("result")
    score = (f"{result['bb_per_100']:+.2f} bb/100; descriptive 95% interval "
             f"[{result['interval'][0]:+.2f}, {result['interval'][1]:+.2f}]" if result else
             "Insufficient complete duplicate pairs for an interval")
    diagnostics = report.get("attempt_diagnostics", {})
    preflop_counts = diagnostics.get("search_diagnostics", {}).get("preflop", {})
    engineering = []
    def number(value): return "—" if value is None else f"{value:.2f}"
    for arm in ARMS:
        counts = diagnostics.get("search_diagnostics", {}).get(arm, {})
        for street, street_name in ((0, "preflop"), (1, "flop"), (2, "turn"), (3, "river")):
            key = str(street)
            timing = diagnostics.get("decision_timing_by_street", {}).get(arm, {}).get(key, {})
            throughput = diagnostics.get("solver_throughput_by_street", {}).get(arm, {}).get(key, {})
            cpu = diagnostics.get("decision_resource_usage_by_street", {}).get(arm, {}).get(key, {})
            count = timing.get("count", 0)
            applied = counts.get("preflop_searched_decisions" if street == 0 else ("flop_searched_decisions" if street == 1 else f"street_{street}_searched"), 0)
            fallback = f"{max(0, count - applied)}/{count}" if count else "—"
            latencies = "/".join(number(timing.get(name + "_seconds")) for name in
                                  ("mean", "median", "min", "max"))
            engineering.append(f"| {arm} | {street_name} | {number(throughput.get('iterations_per_solver_second'))} "
                f"| {number(cpu.get('mean_effective_cores_cpu_over_wall'))} | {latencies} | {fallback} |")
    engineering_text = ("\nEngineering measurements across completed and partial attempts:\n\n"
        "| Agent | Street | Complete rounds/s | Parent CPU seconds/wall second | Decision seconds: mean/median/min/max | Fallbacks/decisions |\n"
        "| --- | --- | ---: | ---: | --- | ---: |\n" + "\n".join(engineering) + "\n\n"
        "Both agents use the same complete 48-card turn sweeps, 64-round minimum, card coverage requirements "
        "and blueprint mixture. Both agents use identical balanced flop search. Candidate preflop play may reuse "
        "a separately certified prepared strategy at an identical belief state; otherwise it attempts live search. "
        "Offline learning batches are distinct from live work. Live preflop search adds "
        "parallel continuation estimates and branch-support/stability admission; unsupported decisions retain P368. Continuation estimates "
        "use P368 and biased policies, rather than nesting the combined late-street solver. "
        "The full report contains flop support, stability, continuation precision and rollout-child CPU measurements. "
        "CPU ratios in the table exclude rollout subprocesses. "
        f"Peak match-parent RSS: {diagnostics.get('peak_worker_rss_bytes', 0) / 1024**3:.2f} GiB "
        "(excludes rollout-child memory). Interrupted decisions have only their last available diagnostics.\n")
    engineering_text += (
        f"\nPreflop exact-belief certificate reuses: {preflop_counts.get('preflop_reused_certified_search', 0):,}; "
        f"completed live preflop batches: {preflop_counts.get('preflop_completed_batches', 0):,}. "
        "The preparation-batch counter sums the certificate's batch count for every reuse, "
        "so it must not be interpreted as newly performed or unique offline learning. "
        "Isolated preflight acceptance does not imply reuse after an earlier committed own action.\n")
    return ("# P368 combined balanced-flop search with versus without preflop search\n\n"
        f"Status: **{report['status']}**.\n\n"
        f"Completed {report['completed_hands']:,} scored hands in {report['completed_groups']:,} "
        f"independent duplicate pairs. Candidate score: **{score}**.\n\n"
        f"Main play: {report.get('play_seconds', 0.) / 3600:.3f} hours; "
        f"{report['workers']} concurrent matches with {report['native_threads_per_worker']} "
        "native threads each. Qualification and worker initialization precede the 12-hour play clock.\n\n"
        f"Incomplete pairs: {len(report.get('partial_groups', []))}; completed hands excluded from "
        f"those partial pairs: {report.get('completed_unpaired_hands', 0)}. "
        "No pilot, no fixed hand target, no score-dependent stopping.\n\n"
        f"Match workers and rollout descendants stopped: **{report.get('workers_stopped', False)}**.\n\n"
        f"{INFERENCE_CAVEAT}\n" + engineering_text
        + (f"\nFailure: {report['error']}\n" if report.get("error") else ""))


def evaluate_with_runner(runner, output, *, identity, configurations, qualification,
                         workers=2, threads=12, seed=DEFAULT_SEED, alpha=.05,
                         source_metadata=None, clock=time.monotonic, play_seconds=PLAY_SECONDS,
                         on_play_start=None):
    """Testable lifecycle; production run_evaluation fixes play_seconds to 43200."""
    if not math.isfinite(play_seconds) or not 0 < play_seconds <= PLAY_SECONDS or not 0 < alpha < 1:
        raise ValueError("Invalid play duration or confidence level")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("design.json", "report.json", "main.jsonl")):
        raise FileExistsError("Analysis already exists; no automatic resume or pair retries")
    from .advanced_search import DEADLINE_FINALIZATION_REVISION
    plan = dict(planned_groups=None, planned_hands=None, play_seconds=play_seconds,
        all_hands_main=True, pilot_groups=0, sample_adaptation=False,
        stopping_rule="fixed play duration after qualification and all worker initialization; no score-dependent stopping",
        incomplete_pair_handling="cancel at deadline; retain partial diagnostics and exclude pair from score")
    budget = dict(decision_seconds=DECISION_SECONDS, hard_guard_seconds=HARD_DECISION_SECONDS,
        common_iteration_ceiling=COMMON_ITERATION_CEILING, candidate_turn_minimum_rounds=64,
        control_turn_minimum_rounds=64, candidate_public_rivers_per_turn_round=48,
        control_public_rivers_per_turn_round=48, shared_minimum_distinct_river_cards=48,
        shared_minimum_updates_per_river_card=4, max_memory_bytes_per_worker=16 * 1024**3,
        iteration_scope="one complete 48-card sweep is one CFR update for both arms, not 48 updates",
        candidate_rollout_workers_per_match=10,
        compute_caveat="Candidate adds preflop computation; equal decision limits do not equalize total hand compute")
    design = dict(experiment="hunl_p368_preflop_search_timed_12h_v1", identity=identity,
        source_metadata=source_metadata, configurations=configurations, workers=workers,
        native_threads_per_worker=threads, torch_threads_per_worker=1, blas_threads_per_worker=1,
        seed=seed, alpha=alpha, plan=plan, budget=budget, qualification=qualification,
        historical_results_pooled=False, earlier_streets="candidate searches preflop; both agents retain identical balanced flop search",
        candidate="P368 advanced search with throughput-optimised compiled solver, full river sweep, balanced flop and preflop search",
        control="P368 advanced search with the same throughput-optimised compiled solver, full river sweep and balanced flop search",
        isolated_change="preflop search; identical balanced flop and combined turn/river search",
        continuation_model="Balanced flop payoffs use four continuations: frozen P368 plus fold-, call- and raise-biased policies, not nested combined search",
        preflop_reuse="Certified complete prepared strategy only at identical public history, actor, legal menu and normalized exact-combination beliefs for both players within 1e-12",
        preflop_offline_work="Bounded auxiliary tabular CFR preparation, not new blueprint/neural training; offline batches are never live visit counts",
        preflop_fallback="Independent live support/stability admission or frozen P368; preparation evidence never substitutes for changed-state live coverage",
        rollout_workers_per_match=10,
        phase_scheduling="Preflop and flop rollouts use separate persistent child pools and run sequentially with native late-street search inside each 12-CPU match team",
        shared_turn_admission_rounds=64,
        shared_turn_mixture_rule="completed CFR rounds / (completed CFR rounds + 64); never card-evaluation count", cpu_affinity="disjoint equal sets preserving physical-core SMT siblings",
        shared_deadline_finalization_revision=DEADLINE_FINALIZATION_REVISION,
        inference_caveat=INFERENCE_CAVEAT)
    _write_json(output / "design.json", design)
    _write_json(output / "plan.json", plan)
    # The canonical analytical journal is durable throughout play, not only
    # after the twelve-hour collector returns. Progress logs are supplementary.
    journal = output / "main.jsonl"
    journal.touch(exist_ok=False)
    lifecycle_start, play_start, rows, partial_rows = clock(), None, [], []
    latest_progress = {}
    collection = {}
    report = dict(status="EVALUATION_ERROR", identity=identity, configurations=configurations,
        source_metadata=source_metadata, qualification=qualification, plan=plan, budget=budget,
        seed=seed, workers=workers, native_threads_per_worker=threads, historical_results_pooled=False)
    try:
        report["worker_initialization"] = runner.wait_ready(INITIALIZATION_MAX_SECONDS)
        report["initialization_seconds"] = clock() - lifecycle_start
        play_start = clock()
        started_utc = datetime.now(timezone.utc)
        report["play_started_utc"] = started_utc.isoformat()
        report["play_deadline_utc"] = (started_utc + timedelta(seconds=play_seconds)).isoformat()
        report["play_deadline_monotonic"] = play_start + play_seconds
        if on_play_start is not None:
            on_play_start(dict(play_started_utc=report["play_started_utc"],
                play_deadline_utc=report["play_deadline_utc"], play_seconds=play_seconds))
        def progress(event, row):
            if event == "group_complete":
                with journal.open("a") as handle:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                latest_progress.pop(row["group_id"], None)
            else:
                latest_progress[row["group_id"]] = deepcopy(row)
            value = dict(event=event, elapsed_play_seconds=clock() - play_start, **row)
            _write_json(output / "progress.json", value)
            with (output / "progress.jsonl").open("a") as handle:
                handle.write(json.dumps(value, allow_nan=False) + "\n")
        runner.callback = progress
        collection = runner.collect_until(play_start + play_seconds, started=play_start)
        rows, partial_rows = collection["rows"], collection.get("partial", [])
        journaled_ids = {json.loads(line)["group_id"] for line in journal.read_text().splitlines() if line}
        with journal.open("a") as handle:
            for row in rows + partial_rows:
                if row["group_id"] not in journaled_ids:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
                    journaled_ids.add(row["group_id"])
        report["status"] = ("COMPLETE_TIME_BUDGET" if collection.get("time_budget_reached")
                            and not collection.get("error") else "EVALUATION_ERROR")
        if collection.get("error"):
            report["error"] = collection["error"]
        elif not collection.get("time_budget_reached"):
            report["error"] = "Play stopped before the required time budget without a reported cause"
    except BaseException as exc:
        report.update(status="EVALUATION_ERROR", error=f"{type(exc).__name__}: {exc}")
        # Recover every previously published completed pair on a parent-level
        # interruption, even if collect_until itself did not return a value.
        persisted = [json.loads(line) for line in journal.read_text().splitlines() if line]
        rows = [row for row in persisted if row.get("complete")]
        partial_rows = [row for row in persisted if not row.get("complete")]
        persisted_ids = {row["group_id"] for row in persisted}
        with journal.open("a") as handle:
            for group_id, row in sorted(latest_progress.items()):
                if group_id not in persisted_ids:
                    row.update(complete=False, censoring_reason="parent_interrupted")
                    partial_rows.append(row)
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
    finally:
        try:
            runner.close()
        except Exception as exc:
            report.update(status="EVALUATION_ERROR", error=f"Worker shutdown failed: {type(exc).__name__}: {exc}")
        stopped = shared._runner_workers_stopped(runner)
        if not stopped:
            report.update(status="EVALUATION_ERROR", error="Match worker and rollout-descendant shutdown could not be verified")
        report.update(workers_stopped=stopped, partial_groups=partial_rows,
            completed_unpaired_hands=sum(len(row.get("legs_bb", [])) for row in partial_rows),
            attempted_groups=collection.get("attempted_groups", len(rows) + len(partial_rows)),
            play_seconds=collection.get("seconds", max(0., clock() - play_start) if play_start is not None else 0.),
            requested_play_seconds=play_seconds, shutdown_seconds=collection.get("shutdown_seconds"),
            elapsed_seconds=clock() - lifecycle_start, exploratory=True,
            stop_reason=collection.get("stop_reason", "evaluation_error"))
        processes = getattr(runner, "processes", {})
        report["worker_shutdown_records"] = {str(worker_id): dict(pid=process.pid,
            exitcode=process.exitcode, alive=process.is_alive()) for worker_id, process in processes.items()}
        try:
            report.update(summarize(rows, alpha=alpha))
            report["attempt_diagnostics"] = _diagnostics(rows + partial_rows)
        except Exception as exc:
            report.update(status="EVALUATION_ERROR", analysis_error=f"{type(exc).__name__}: {exc}",
                result=None, completed_groups=len(rows), completed_hands=2 * len(rows))
        main = {key: value for key, value in report.items() if key not in ("qualification", "source_metadata", "configurations")}
        _write_json(output / "main.json", main)
        _write_json(output / "report.json", report)
        (output / "summary.md").write_text(_summary_markdown(report))
    return report


def run_evaluation(checkpoint, output, *, qualification, source_metadata=None, seed=DEFAULT_SEED,
                   on_play_start=None):
    from .checkpointing import sha256_file
    from .preflop_preparation import validate_artifact
    if type(seed) is not int or seed != DEFAULT_SEED:
        raise ValueError("The fresh preflop-search study has a fixed seed")
    checkpoint_hash = sha256_file(checkpoint)
    workers, threads, configurations = validate_qualification(qualification, checkpoint_hash, seed=seed)
    validate_artifact(qualification["artifact_directory"], checkpoint_hash=checkpoint_hash,
        expected_manifest_sha256=qualification["artifact_manifest_sha256"])
    identity = dict(checkpoint_sha256=checkpoint_hash, frozen=True,
        artifact_manifest_sha256=qualification["artifact_manifest_sha256"])
    runner = HeadToHeadRunner(checkpoint, configurations, workers, seed, threads)
    try:
        return evaluate_with_runner(runner, output, identity=identity, configurations=configurations,
            qualification=qualification, workers=workers, threads=threads, seed=seed,
            source_metadata=source_metadata, on_play_start=on_play_start)
    finally:
        runner.close()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--qualification-report", required=True)
    parser.add_argument("--source-metadata")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    qualification = json.loads(Path(args.qualification_report).read_text())
    metadata = json.loads(Path(args.source_metadata).read_text()) if args.source_metadata else None
    report = run_evaluation(args.checkpoint, args.output_dir, qualification=qualification,
                            source_metadata=metadata, seed=args.seed)
    return 0 if report["status"] == "COMPLETE_TIME_BUDGET" else 1


if __name__ == "__main__":
    raise SystemExit(main())
