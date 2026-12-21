"""Twenty-four hours of expanded-tree search against the frozen Combined control."""
from __future__ import annotations

from dataclasses import asdict
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
import json
import math
import os
from pathlib import Path
import time

from . import throughput_search_evaluate as shared
from .combined_search_evaluate import HeadToHeadRunner as TimedRunner
from .combined_affinity import allocate_cpu_sets, apply_cpu_set
from .evaluation_stats import estimate
from .search_evaluate import _write_json

ARMS = ("expanded_tree", "combined")
DEFAULT_SEED = 20270101
PLAY_SECONDS = 24 * 3600
INITIALIZATION_MAX_SECONDS = 1800
DECISION_SECONDS_BY_ARM = {"expanded_tree": 300., "combined": 60.}
HARD_DECISION_SECONDS_BY_ARM = {"expanded_tree": 330., "combined": 75.}
COMMON_ITERATION_CEILING = 1048576
INFERENCE_CAVEAT = (
    "Exploratory time-bounded comparison. The main study stops after twenty-four hours of play, "
    "independently of winnings, variance or hand count. Only complete seat-swapped duplicate "
    "pairs enter the score and pair-based Student interval. The achieved sample size is random; "
    "time censoring can favor shorter hands and intervals are descriptive, not a fixed-sample "
    "confirmatory guarantee. Partial pairs and fallbacks remain in attempt diagnostics. "
    "Two hands of a duplicate pair are one independent dealt observation. Positive bb/100 "
    "favors expanded-tree search over the restricted-tree Combined control. Both use the same "
    "compiled throughput engine, full river sweeps and completed-round deployment formula. The candidate has a five-minute allowance, versus one minute for the control; this is an agent comparison, not equal-compute isolation. No historical or Slumbot results are pooled."
)


def default_configurations(threads=12):
    from .combined_search import CombinedSearchConfig
    from .expanded_tree_search import ExpandedTreeSearchConfig
    if type(threads) is not int or threads != 12:
        raise ValueError("The expanded-tree comparison requires twelve native threads per match")
    common = dict(seed=DEFAULT_SEED, solver_threads=threads,
        late_iterations=COMMON_ITERATION_CEILING, late_max_nodes=2147483647,
        late_prior_iterations=64, late_average_delay=16, batch_size=48,
        turn_min_iterations=64)
    return json.loads(json.dumps(dict(expanded_tree=asdict(ExpandedTreeSearchConfig(**common, max_decision_seconds=300., max_memory_bytes=32 * 1024**3)),
                                     combined=asdict(CombinedSearchConfig(**common, max_decision_seconds=60., max_memory_bytes=16 * 1024**3)))))


def search_factory(arm, game, blueprint, config, seed):
    if arm == "expanded_tree":
        from .expanded_tree_search import ExpandedTreeSearchConfig, ExpandedTreeSearchPolicy
        return ExpandedTreeSearchPolicy(game, blueprint, ExpandedTreeSearchConfig(**dict(config, seed=seed)))
    if arm == "combined":
        from .combined_search import CombinedSearchConfig, CombinedSearchPolicy
        return CombinedSearchPolicy(game, blueprint, CombinedSearchConfig(**dict(config, seed=seed)))
    raise ValueError("Unknown expanded-tree comparison arm")


def duplicate_group(game, blueprint, configurations, **kwargs):
    factory = kwargs.pop("factory", search_factory)
    return shared.duplicate_group(game, blueprint, configurations, factory=factory,
                                  arms=ARMS, decision_seconds_by_arm=DECISION_SECONDS_BY_ARM,
                                  hard_decision_seconds_by_arm=HARD_DECISION_SECONDS_BY_ARM, **kwargs)


def _initialize(checkpoint, configurations):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .game import load_hunl_game
    from .combined_range_search import warmup_compiled
    from .parallel_range_search import warmup_compiled as warmup_parallel
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload["game"]["action_menu"])
    warmup_parallel()
    warmup_compiled()
    return game, LoadedHUNLPolicy(game, checkpoint)


def _worker_loop(worker_id, tasks, messages, checkpoint, configurations, *, cpu_sets):
    try:
        affinity = apply_cpu_set(cpu_sets[worker_id])
        game, blueprint = _initialize(checkpoint, configurations)
        def emit(event, row):
            row.update(worker_id=worker_id, worker_cpu_affinity=affinity)
            if event == "result":
                row["finished_monotonic"] = time.monotonic()
            messages.put((worker_id, event, row))
        messages.put((worker_id, "ready", dict(pid=os.getpid(), cpu_affinity=affinity)))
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


class HeadToHeadRunner(TimedRunner):
    """Use the tested timed collector with two disjoint twelve-thread match workers."""
    def __init__(self, checkpoint, configurations, workers, seed, threads=12):
        self.cpu_sets = allocate_cpu_sets(workers, threads)
        self.ready_records = {}
        shared.HeadToHeadRunner.__init__(self, checkpoint, configurations, workers, seed, threads,
            worker_target=partial(_worker_loop, cpu_sets=self.cpu_sets))


def _distribution(values):
    if not values:
        return dict(count=0, mean=None, median=None, min=None, max=None)
    values = sorted(values)
    n = len(values)
    return dict(count=n, mean=sum(values)/n, median=(values[(n-1)//2]+values[n//2])/2,
                min=values[0], max=values[-1])


def _diagnostics(rows):
    result = shared._diagnostics(rows, arms=ARMS, diagnostic_prefixes={arm: "parallel" for arm in ARMS})
    quality = {}
    for arm in ARMS:
        counts = result["search_diagnostics"][arm]
        streets = {}
        for street in (2, 3):
            records = [values for row in rows for value_street, values in zip(
                row.get("decision_streets", {}).get(arm, []),
                row.get("decision_solver_diagnostics", {}).get(arm, [])) if value_street == street]
            deployed = [record for record in records if record.get(f"street_{street}_searched", 0)]
            for record in deployed:
                rounds, mixture = record.get("late_completed_iterations", 0), record.get("late_mixture_sum", 0.)
                if (not math.isfinite(rounds) or rounds < 64 or not math.isfinite(mixture)
                        or not math.isclose(mixture, rounds/(rounds+64.), abs_tol=1e-10, rel_tol=1e-10)):
                    raise ValueError("Deployed search violates the common completed-round mixture")
                if arm == "expanded_tree" and (record.get("expanded_tree_coverage_certificates") != 1
                        or record.get("parallel_backend_expanded_tree_covered_hand_rows", 0) < math.comb(52-(street+2), 2)
                        or record.get("parallel_backend_expanded_tree_covered_action_cells", 0) <= 0):
                    raise ValueError("Deployed candidate lacks a complete all-hand/action certificate")
            streets[str(street)] = dict(attempted_decisions=len(records),
                deployed_decisions=len(deployed), fallback_decisions=len(records)-len(deployed),
                deployed_completed_rounds=_distribution([r.get("late_completed_iterations", 0) for r in deployed]),
                deployed_mixture=_distribution([r.get("late_mixture_sum", 0.) for r in deployed]),
                mean_mixture_including_fallback=(sum(r.get("late_mixture_sum", 0.) for r in deployed) / len(records)
                                                 if records else None))
        quality[arm] = dict(by_street=streets,
            covered_decision_nodes=counts.get("parallel_backend_expanded_tree_covered_decision_nodes"),
            covered_hand_rows=counts.get("parallel_backend_expanded_tree_covered_hand_rows"),
            covered_action_cells=counts.get("parallel_backend_expanded_tree_covered_action_cells"),
            added_action_columns=counts.get("parallel_backend_expanded_tree_added_action_columns"),
            added_future_action_columns=counts.get("parallel_backend_expanded_tree_added_future_action_columns"),
            cap_boundary_nodes=counts.get("parallel_backend_expanded_tree_cap_boundary_nodes"),
            completed_update_rounds=counts.get("parallel_backend_expanded_tree_completed_update_rounds"),
            construction_seconds=counts.get("parallel_construction_seconds", 0.),
            scope="Search coverage and means include every recorded attempt; action-cell totals count compatible holdings, not dealt opponent cards; null coverage counters mean the control does not implement the expanded-tree certificate.")
    result["tree_menu_comparison"] = quality
    result["decision_budget_compliance"] = {arm: dict(
        decision_allowance_seconds=DECISION_SECONDS_BY_ARM[arm],
        hard_guard_seconds=HARD_DECISION_SECONDS_BY_ARM[arm],
        decisions_over_declared_allowance=sum(value > DECISION_SECONDS_BY_ARM[arm]
            for row in rows for value in row.get("decision_seconds", {}).get(arm, [])),
        decisions_at_or_over_own_hard_guard=sum(value >= HARD_DECISION_SECONDS_BY_ARM[arm]
            for row in rows for value in row.get("decision_seconds", {}).get(arm, [])),
        scope="Use these arm-specific limits; legacy over-60/75 timing counters are descriptive only")
        for arm in ARMS}
    result["iteration_scope"] = "One complete turn round evaluates all 48 public river cards in both arms."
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
    meaningful = (diagnostics["search_diagnostics"][ARMS[0]].get("street_2_searched", 0) > 0
                  and diagnostics["search_diagnostics"][ARMS[1]].get("street_2_searched", 0) > 0)
    return dict(completed_groups=len(rows), completed_hands=2 * len(rows),
        independent_dealt_observations=len(rows), random_achieved_sample_size=True,
        result=result, **diagnostics, comparison_meaningful=meaningful, alpha=alpha,
        inference_label="DESCRIPTIVE_TIME_BOUNDED", inference_caveat=INFERENCE_CAVEAT,
        search_coverage_caveat=None if meaningful else "At least one arm never deployed turn search.")


def validate_qualification(qualification, checkpoint_hash, *, seed=DEFAULT_SEED):
    if (qualification.get("status") != "PASS" or not qualification.get("admission_gate_passed")
            or not qualification.get("workers_stopped")):
        raise ValueError("A passed engineering qualification with stopped workers is required")
    if qualification.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Qualification checkpoint hash differs from the scored P368 checkpoint")
    layout = qualification.get("selected_layout", {})
    workers, threads = layout.get("workers"), layout.get("threads")
    if (workers, threads) != (2, 12):
        raise ValueError("Qualification must use two twelve-thread matches")
    configurations = default_configurations(threads=threads)
    for config in configurations.values():
        config["seed"] = seed
    if qualification.get("configurations") != configurations:
        raise ValueError("Scoring must use the exact qualified frozen configurations")
    return workers, threads, configurations


def _summary_markdown(report):
    result = report.get("result")
    score = (f"{result['bb_per_100']:+.2f} bb/100; descriptive 95% interval "
             f"[{result['interval'][0]:+.2f}, {result['interval'][1]:+.2f}]" if result else
             "Insufficient complete pairs for an interval")
    diagnostics = report.get("attempt_diagnostics", {})
    engineering = []
    def number(value): return "—" if value is None else f"{value:.3f}"
    for arm in ARMS:
        for street, name in ((2, "turn"), (3, "river")):
            timing = diagnostics.get("decision_timing_by_street", {}).get(arm, {}).get(str(street), {})
            throughput = diagnostics.get("solver_throughput_by_street", {}).get(arm, {}).get(str(street), {})
            cpu = diagnostics.get("decision_resource_usage_by_street", {}).get(arm, {}).get(str(street), {})
            coverage = diagnostics.get("tree_menu_comparison", {}).get(arm, {}).get("by_street", {}).get(str(street), {})
            latencies = "/".join(number(timing.get(key + "_seconds")) for key in ("mean", "median", "min", "max"))
            engineering.append(f"| {arm} | {name} | {number(throughput.get('iterations_per_solver_second'))} "
                f"| {number(cpu.get('mean_effective_cores_cpu_over_wall'))} | {latencies} "
                f"| {coverage.get('deployed_decisions', 0)}/{coverage.get('attempted_decisions', 0)} |")
    return ("# P368 expanded-tree search comparison\n\n"
        f"Status: **{report['status']}**.\n\n"
        f"Completed {report['completed_hands']:,} scored hands in {report['completed_groups']:,} "
        f"independent duplicate pairs. Expanded-tree minus restricted-tree score: **{score}**.\n\n"
        "The candidate includes every distinct legal P368 action at every searched betting node below "
        "the unchanged two-raise cap, including minimum raises and double-pot bets. The control "
        "retains the existing restricted tree. Both use Combined throughput optimisation, all 48 "
        "public river cards per turn sweep, P368 preflop/flop, and N/(N+64) deployment weighting. "
        "Candidate decisions have 300 seconds and 32 GiB solver accounting; control decisions "
        "retain 60 seconds and 16 GiB. Construction, solving and finalisation share each allowance. "
        "This tests the complete expanded-tree agent with additional computation, not an equal-time "
        "isolation of action abstraction.\n\n"
        f"Main play: {report.get('play_seconds', 0.) / 3600:.3f} hours; "
        f"{report['workers']} concurrent matches × {report['native_threads_per_worker']} native threads. "
        "Initialization and correctness qualification precede the 24-hour scoring clock. "
        "No pilot, speed threshold or hand-count target.\n\n"
        f"Incomplete pairs: {len(report.get('partial_groups', []))}; completed hands excluded from "
        f"those pairs: {report.get('completed_unpaired_hands', 0)}. "
        f"Workers stopped: **{report.get('workers_stopped', False)}**.\n\n"
        + INFERENCE_CAVEAT + "\n\n"
        "Engineering diagnostics include partial attempts. CPU/wall ratios are averages.\n\n"
        "| Agent | Street | Rounds/s | CPU/wall | Seconds mean/median/min/max | Search applied/attempted |\n"
        "| --- | --- | ---: | ---: | --- | ---: |\n" + "\n".join(engineering) + "\n"
        + (f"\nFailure: {report['error']}\n" if report.get("error") else ""))


def evaluate_with_runner(runner, output, *, identity, configurations, qualification,
                         workers=2, threads=12, seed=DEFAULT_SEED, alpha=.05,
                         source_metadata=None, clock=time.monotonic, play_seconds=PLAY_SECONDS,
                         initialization_max_seconds=INITIALIZATION_MAX_SECONDS):
    """Testable lifecycle; production run_evaluation fixes play_seconds to 86400."""
    if not math.isfinite(play_seconds) or not 0 < play_seconds <= PLAY_SECONDS or not 0 < alpha < 1:
        raise ValueError("Invalid play duration or confidence level")
    if not math.isfinite(initialization_max_seconds) or not 0 < initialization_max_seconds <= INITIALIZATION_MAX_SECONDS:
        raise ValueError("Invalid remaining worker initialization allowance")
    lifecycle_start = clock()
    initialization_deadline = lifecycle_start + initialization_max_seconds
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("design.json", "report.json", "main.jsonl")):
        raise FileExistsError("Analysis already exists; no automatic resume or pair retries")
    from .advanced_search import DEADLINE_FINALIZATION_REVISION
    plan = dict(planned_groups=None, planned_hands=None, play_seconds=play_seconds,
        all_hands_main=True, pilot_groups=0, sample_adaptation=False,
        stopping_rule="fixed play duration after qualification and all worker initialization; no score-dependent stopping",
        incomplete_pair_handling="cancel at deadline; retain partial diagnostics and exclude pair from score")
    budget = dict(decision_seconds_by_arm=DECISION_SECONDS_BY_ARM,
        hard_guard_seconds_by_arm=HARD_DECISION_SECONDS_BY_ARM,
        common_iteration_ceiling=COMMON_ITERATION_CEILING, minimum_rounds_per_arm=64,
        public_rivers_per_turn_round_per_arm=48,
        max_memory_bytes_by_arm={"expanded_tree": 32 * 1024**3, "combined": 16 * 1024**3},
        iteration_scope="One complete 48-card sweep is one CFR update for either arm, not 48 updates")
    design = dict(experiment="hunl_p368_expanded_tree_timed_24h_v1", identity=identity,
        source_metadata=source_metadata, configurations=configurations, workers=workers,
        native_threads_per_worker=threads, torch_threads_per_worker=1, blas_threads_per_worker=1,
        seed=seed, alpha=alpha, plan=plan, budget=budget, qualification=qualification,
        historical_results_pooled=False, earlier_streets="same frozen P368 preflop and flop",
        candidate="complete canonical P368 action menu throughout the searched tree below the two-raise cap",
        control="existing Combined restricted action menu",
        raise_cap="unchanged two-raise cap in both arms",
        shared_deployment_weight="N/(N+64), for both turn and river", changed_components=["tree action menu", "candidate decision allowance", "candidate memory allowance"],
        comparison_scope="complete improved agent; deliberately unequal compute budgets", cpu_affinity="disjoint equal sets preserving physical-core SMT siblings",
        shared_deadline_finalization_revision=DEADLINE_FINALIZATION_REVISION,
        inference_caveat=INFERENCE_CAVEAT)
    _write_json(output / "design.json", design)
    _write_json(output / "plan.json", plan)
    # The canonical analytical journal is durable throughout play, not only
    # after the twenty-four-hour collector returns. Progress logs are supplementary.
    journal = output / "main.jsonl"
    journal.touch(exist_ok=False)
    play_start, rows, partial_rows = None, [], []
    latest_progress = {}
    collection = {}
    report = dict(status="EVALUATION_ERROR", identity=identity, configurations=configurations,
        source_metadata=source_metadata, qualification=qualification, plan=plan, budget=budget,
        seed=seed, workers=workers, native_threads_per_worker=threads, historical_results_pooled=False)
    try:
        remaining = initialization_deadline - clock()
        if remaining <= 0:
            raise RuntimeError("Setup allowance exhausted before worker initialization")
        report["worker_initialization"] = runner.wait_ready(remaining)
        if clock() >= initialization_deadline:
            raise RuntimeError("Worker initialization exceeded the remaining setup allowance")
        report["initialization_seconds"] = clock() - lifecycle_start
        play_start = clock()
        report["play_started_utc"] = datetime.now(timezone.utc).isoformat()
        report["play_deadline_monotonic"] = play_start + play_seconds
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
            report.update(status="EVALUATION_ERROR", error="Native worker shutdown could not be verified")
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
                   initialization_max_seconds=INITIALIZATION_MAX_SECONDS):
    from .checkpointing import sha256_file
    if not math.isfinite(initialization_max_seconds) or not 0 < initialization_max_seconds <= INITIALIZATION_MAX_SECONDS:
        raise ValueError("Invalid remaining worker initialization allowance")
    initialization_deadline = time.monotonic() + initialization_max_seconds
    if type(seed) is not int or seed != DEFAULT_SEED:
        raise ValueError("The fresh expanded-tree study has a fixed seed")
    checkpoint_hash = sha256_file(checkpoint)
    workers, threads, configurations = validate_qualification(qualification, checkpoint_hash, seed=seed)
    identity = dict(checkpoint_sha256=checkpoint_hash, frozen=True)
    runner = HeadToHeadRunner(checkpoint, configurations, workers, seed, threads)
    try:
        remaining = initialization_deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("Setup allowance exhausted while preparing match workers")
        return evaluate_with_runner(runner, output, identity=identity, configurations=configurations,
            qualification=qualification, workers=workers, threads=threads, seed=seed,
            source_metadata=source_metadata, initialization_max_seconds=remaining)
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
    parser.add_argument("--initialization-max-seconds", type=float, default=INITIALIZATION_MAX_SECONDS)
    args = parser.parse_args(argv)
    qualification = json.loads(Path(args.qualification_report).read_text())
    metadata = json.loads(Path(args.source_metadata).read_text()) if args.source_metadata else None
    report = run_evaluation(args.checkpoint, args.output_dir, qualification=qualification,
                            source_metadata=metadata, seed=args.seed,
                            initialization_max_seconds=args.initialization_max_seconds)
    return 0 if report["status"] == "COMPLETE_TIME_BUDGET" else 1


if __name__ == "__main__":
    raise SystemExit(main())
