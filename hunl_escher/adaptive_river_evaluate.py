"""Fresh, fixed 500-pair comparison of adaptive river stopping and matched parallel search.

The shared duplicate-deal engine and process watchdog retain every attempted
decision, fallback and partial pair. Only complete two-hand pairs enter inference.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time

from .evaluation_stats import estimate
from .search_evaluate import _write_json
from . import throughput_search_evaluate as shared

ARMS = ("adaptive_river", "parallel")
DECISION_SECONDS = 60.
HARD_DECISION_SECONDS = 75.
DEFAULT_SEED = 20261221
DEFAULT_MAIN_GROUPS = 500
DEFAULT_PILOT_GROUPS = 0
COMMON_ITERATION_CEILING = 1048576
DecisionHardLimit = shared.DecisionHardLimit
decision_guard = shared.decision_guard
timing = shared.timing
_process_peak_bytes = shared._process_peak_bytes
INFERENCE_CAVEAT = (
    "Exploratory fixed-sample efficiency/strength comparison; positive bb/100 favors adaptive river stopping. "
    "The independent observation is the average of two seat-swapped hands sharing one fresh deal. "
    "Every completed duplicate pair enters inference; all fallbacks and incomplete attempts remain "
    "in descriptive diagnostics. No score, variance or throughput changes the fixed target. "
    "Time-censored incomplete samples may favor shorter hands and their intervals are descriptive. "
    "A nonsignificant score difference does not establish equivalence. River certificates concern "
    "a restricted game conditional on inferred ranges, not the full poker agent. Saved river time "
    "reduces compute use; it does not increase either arm's 60-second turn allowance."
)


def default_configurations():
    from .adaptive_river_search import AdaptiveRiverSearchConfig
    common = dict(seed=DEFAULT_SEED, max_decision_seconds=DECISION_SECONDS,
        solver_threads=12, batch_size=1, turn_min_iterations=512, max_memory_bytes=16 * 1024**3,
        late_iterations=COMMON_ITERATION_CEILING, late_max_nodes=2147483647,
        late_prior_iterations=64, late_average_delay=16)
    return json.loads(json.dumps({arm: asdict(AdaptiveRiverSearchConfig(
        **common, adaptive_enabled=arm == "adaptive_river")) for arm in ARMS}))


def search_factory(arm, game, blueprint, config, seed):
    if arm not in ARMS:
        raise ValueError("Unknown search arm")
    from .adaptive_river_search import AdaptiveRiverSearchConfig, AdaptiveRiverSearchPolicy
    return AdaptiveRiverSearchPolicy(game, blueprint,
        AdaptiveRiverSearchConfig(**dict(config, seed=seed)))


def duplicate_group(game, blueprint, configurations, *, seed, phase, group_id,
                    deadline=math.inf, factory=search_factory, clock=time.monotonic,
                    progress=None, guard=decision_guard):
    return shared.duplicate_group(game, blueprint, configurations, seed=seed, phase=phase,
        group_id=group_id, deadline=deadline, factory=factory, clock=clock,
        progress=progress, guard=guard, arms=ARMS)


def _diagnostics(rows):
    result = shared._diagnostics(rows, arms=ARMS,
        diagnostic_prefixes={arm: "parallel" for arm in ARMS})
    quality = {}
    for arm in ARMS:
        counts = result["search_diagnostics"][arm]
        records = [(street, diagnostic) for row in rows for street, diagnostic in zip(
            row.get("decision_streets", {}).get(arm, []),
            row.get("decision_solver_diagnostics", {}).get(arm, []))]
        rivers = [value for street, value in records if street == 3]
        turns = [value for street, value in records if street == 2]
        certificates = counts.get("river_certificate_count", 0)
        early_stops = counts.get("adaptive_early_stop_deployed", 0)
        checkpoint_summary = {}
        for label, values in counts.get("adaptive_checkpoints", {}).items():
            checks, certificates = values.get("checks", 0), values.get("certificates", 0)
            comparisons = values.get("comparisons", 0)
            checkpoint_summary[label] = dict(
                checks=checks, certificates=certificates, comparisons=comparisons,
                mean_check_seconds=values.get("seconds", 0.) / checks if checks else None,
                mean_deployed_nash_conv_bb=(values.get("deployed_nash_conv_bb_sum", 0.) / certificates
                    if certificates else None),
                mean_maximum_root_tv=(values.get("max_root_tv_sum", 0.) / comparisons
                    if comparisons else None),
                mean_root_tv=(values.get("mean_root_tv_sum", 0.) / comparisons
                    if comparisons else None),
                checks_passing_both_gates=values.get("gates_passed", 0),
                timeout_checks=values.get("timeouts", 0), resource_limited_checks=values.get("resource_limits", 0))
        turn_summary = {}
        for label, values in counts.get("turn_progress", {}).items():
            probes, comparisons = values.get("count", 0), values.get("comparisons", 0)
            turn_summary[label] = dict(probes=probes, skipped=values.get("skipped", 0),
                mean_completed_iterations=values.get("iterations_sum", 0.) / probes if probes else None,
                mean_elapsed_seconds=values.get("elapsed_seconds_sum", 0.) / probes if probes else None,
                mean_distinct_rivers=values.get("distinct_boards_sum", 0.) / probes if probes else None,
                comparisons=comparisons,
                mean_maximum_root_tv=(values.get("max_root_tv_sum", 0.) / comparisons if comparisons else None),
                mean_root_tv=values.get("mean_root_tv_sum", 0.) / comparisons if comparisons else None)
        certificates = counts.get("river_certificate_count", 0)
        quality[arm] = dict(
            measured_river_decisions=len(rivers), measured_turn_decisions=len(turns),
            searched_river_decisions=sum(record.get("street_3_searched", 0) for record in rivers),
            explicit_river_fallbacks=sum(record.get("fallback_decisions", 0) for record in rivers),
            checkpoint_summary=checkpoint_summary, turn_progress_summary=turn_summary,
            early_stopped_river_decisions=early_stops,
            early_stop_fraction=early_stops / len(rivers) if rivers else None,
            raw_river_certificate_count=certificates,
            raw_mean_nash_conv_bb=(counts.get("river_search_nash_conv_bb_sum", 0.) / certificates
                if certificates else None),
            final_certificate_seconds=counts.get("parallel_certificate_seconds", 0.),
            adaptive_check_seconds=counts.get("adaptive_checkpoint_seconds", 0.),
            adaptive_check_count=counts.get("adaptive_checkpoint_count", 0),
            early_stop_admitted_decisions=counts.get("adaptive_early_stop_admitted", 0),
            early_stop_finalization_fallbacks=counts.get("adaptive_early_stop_fallback", 0),
            early_stop_iterations_sum=counts.get("adaptive_early_stop_iterations_sum", 0),
            deployed_root_certificate_count=counts.get("adaptive_deployed_certificate_count", 0),
            deployed_root_mean_nash_conv_bb=(counts.get("adaptive_deployed_nash_conv_bb_sum", 0.)
                / counts["adaptive_deployed_certificate_count"]
                if counts.get("adaptive_deployed_certificate_count", 0) else None),
            turn_snapshot_seconds=counts.get("adaptive_turn_snapshot_seconds", 0.),
            adaptive_checkpoints=counts.get("adaptive_checkpoints", {}),
            turn_progress=counts.get("turn_progress", {}),
            deployed_certificate_scope="Exact full-range river evaluation with the published full-legal "
                "root mixture; restricted descendant betting trees, source average continuations on "
                "shared nodes and frozen P368 continuations on added root branches. This is not "
                "full-game exploitability or a guarantee about later re-solving.",
            scope="Checkpoint certificates use the deployed blueprint-mixed root. Raw river "
                "admission certificates and deployed-root certificates are distinct. Turn probes "
                "are matched observational overhead; they do not alter the stopping budget.")
    result["adaptive_river_quality"] = quality
    usage = result["decision_resource_usage_by_street"]
    ratios = {}
    for street in ("2", "3"):
        candidate, control = usage["adaptive_river"][street], usage["parallel"][street]
        def mean(value, key):
            return value[key] / value["decisions"] if value["decisions"] else None
        candidates = {key: mean(candidate, key) for key in ("wall_seconds", "cpu_seconds")}
        controls = {key: mean(control, key) for key in ("wall_seconds", "cpu_seconds")}
        ratios[street] = {key: (candidates[key] / controls[key]
            if candidates[key] is not None and controls[key] else None) for key in candidates}
    result["candidate_over_control_mean_resource_by_street"] = ratios
    result["resource_comparison_scope"] = (
        "Observed per-decision means; arms may reach different positions and numbers of decisions. "
        "These ratios are descriptive, not paired counterfactual speedups on identical positions.")
    return result


def summarize(rows, *, complete, alpha=.05):
    if len({row["group_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate group IDs")
    if any(not row["complete"] or len(row["legs_bb"]) != 2 for row in rows):
        raise ValueError("Only complete duplicate pairs enter inference")
    result = estimate([sum(row["legs_bb"]) / 2 for row in rows], alpha=alpha,
                      complete=complete) if len(rows) >= 2 else None
    diagnostics = _diagnostics(rows)
    meaningful = all(diagnostics["adaptive_river_quality"][arm]["searched_river_decisions"] > 0
                     for arm in ARMS)
    if result:
        result.update(confirmatory=False, exploratory=True)
        if not meaningful:
            result["conclusion"] = "search_comparison_not_demonstrated"
    return dict(completed_groups=len(rows), completed_hands=2 * len(rows), result=result,
        **diagnostics, comparison_meaningful=meaningful, alpha=alpha,
        inference_caveat=INFERENCE_CAVEAT,
        inference_label="EXPLORATORY_FIXED_SAMPLE" if complete else "DESCRIPTIVE_INCOMPLETE",
        search_coverage_caveat=None if meaningful else "At least one arm never deployed river search in the scored sample.")


def _initialize(checkpoint, configurations):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .game import load_hunl_game
    from .parallel_range_search import warmup_compiled as warmup_parallel
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload["game"]["action_menu"])
    warmup_parallel()
    return game, LoadedHUNLPolicy(game, checkpoint)


def _worker_loop(worker_id, tasks, messages, checkpoint, configurations):
    try:
        affinity = shared._configure_worker_affinity(worker_id, configurations)
        game, blueprint = _initialize(checkpoint, configurations)
        def emit(event, row):
            row.update(worker_id=worker_id, worker_cpu_affinity=affinity)
            messages.put((worker_id, event, row))
        messages.put((worker_id, "ready", None))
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


class HeadToHeadRunner(shared.HeadToHeadRunner):
    def __init__(self, checkpoint, configurations, workers, seed, threads=12, *, worker_target=_worker_loop):
        super().__init__(checkpoint, configurations, workers, seed, threads, worker_target=worker_target)


def validate_configurations(configurations, *, threads=12, seed=DEFAULT_SEED):
    from .adaptive_river_search import AdaptiveRiverSearchConfig
    if set(configurations) != set(ARMS):
        raise ValueError("Adaptive-river candidate and parallel control configurations are required")
    configs = json.loads(json.dumps({arm: asdict(AdaptiveRiverSearchConfig(
        **dict(configurations[arm], seed=seed))) for arm in ARMS}))
    common = configs["adaptive_river"].keys() & configs["parallel"].keys()
    if any(configs["adaptive_river"][key] != configs["parallel"][key]
           for key in common - {"adaptive_enabled"}):
        raise ValueError("Only adaptive_enabled may differ between shared configurations")
    expected = default_configurations()
    for arm in ARMS:
        expected[arm].update(seed=seed, solver_threads=threads)
        if configs[arm] != expected[arm]:
            raise ValueError("The fixed matched budgets and predefined stopping thresholds cannot change")
    return configs


def evaluate_with_runner(runner, output, *, identity, configurations, workers=2, threads=12,
                         seed=DEFAULT_SEED, pilot_groups=0, main_groups=DEFAULT_MAIN_GROUPS,
                         max_seconds=12 * 3600, alpha=.05, source_metadata=None,
                         group_start=0, clock=time.monotonic, _budget_started_at=None):
    shared._validate(workers, threads, seed, pilot_groups, main_groups, max_seconds, alpha, group_start)
    if group_start != 0:
        raise ValueError("This fresh study starts at group zero; no continuation or retry")
    if max_seconds > 12 * 3600:
        raise ValueError("The task allowance cannot exceed 12 hours")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("design.json", "report.json", "pilot.jsonl", "main.jsonl")):
        raise FileExistsError("Evaluation already exists; no automatic resume or retry")
    started = clock() if _budget_started_at is None else _budget_started_at
    plan = dict(planned_groups=main_groups, planned_hands=2 * main_groups, exploratory=True,
        all_hands_main=True, sample_adaptation=False,
        stopping_rule="fixed target or remaining wall budget; no score-dependent stopping")
    budget = dict(decision_seconds=DECISION_SECONDS, hard_guard_seconds=HARD_DECISION_SECONDS,
        common_iteration_ceiling=COMMON_ITERATION_CEILING, study_seed=seed,
        historical_results_pooled=False, public_rivers_per_turn_round=1,
        turn_minimum_rounds=512, prior_rounds=64, average_delay_rounds=16,
        candidate_first_river_check=1024, river_check_growth=2,
        required_consecutive_stability_checks=2, river_max_nash_conv_bb=.01,
        river_max_root_tv=.01, matched_turn_probe_seconds=[10., 20., 40.],
        iteration_scope="Completed CFR rounds; sampled cards are not independent observations",
        budget_transfer=False, turn_budget_seconds=60.)
    design = dict(experiment="hunl_p368_adaptive_river_search_fresh_1000_v1", identity=identity,
        source_metadata=source_metadata, configurations=configurations, workers=workers,
        native_threads_per_worker=threads, torch_threads_per_worker=1, blas_threads_per_worker=1,
        linux_worker_affinity="verified disjoint logical CPU sets, one per match",
        seed=seed, alpha=alpha, max_seconds=max_seconds, plan=plan, budget=budget,
        primary="adaptive_river_vs_parallel_direct_bb100", earlier_streets="same frozen P368 preflop and flop",
        candidate="adaptive_river_stopping", control="parallel_search_with_matched_observational_turn_probes",
        historical_results_pooled=False, observation="independent_two_hand_duplicate_deal_group",
        inference_caveat=INFERENCE_CAVEAT)
    _write_json(output / "design.json", design)
    _write_json(output / "plan.json", plan)
    def progress(event, row):
        value = dict(event=event, elapsed_seconds=clock() - started, **row)
        _write_json(output / "progress.json", value)
        with (output / "progress.jsonl").open("a") as handle:
            handle.write(json.dumps(value, allow_nan=False) + "\n")
    runner.callback = progress
    rows, partial, attempts = [], [], _diagnostics([])
    report = dict(status="INCOMPLETE_TIME_LIMIT", identity=identity, source_metadata=source_metadata,
        plan=plan, configurations=configurations, budget=budget, seed=seed,
        historical_results_pooled=False)
    try:
        collection = runner.collect("main", main_groups, started + max_seconds)
        rows, partial = collection["rows"], collection.get("partial", [])
        # Save raw rows before analysis so a malformed diagnostic cannot erase attempts.
        with (output / "main.jsonl").open("x") as handle:
            for row in rows + partial:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        runner.close()
        if not shared._runner_workers_stopped(runner):
            raise RuntimeError("Native worker shutdown could not be verified")
        report["status"] = ("EVALUATION_ERROR" if collection.get("error") else
                            "COMPLETE" if len(rows) == main_groups else "INCOMPLETE_TIME_LIMIT")
        if collection.get("error"):
            report["error"] = collection["error"]
        attempts = _diagnostics(rows + partial)
        main = summarize(rows, complete=report["status"] == "COMPLETE", alpha=alpha)
        main.update(seconds=collection["seconds"], partial_groups=partial,
                    error=collection.get("error"), attempts=attempts,
                    attempt_diagnostics_scope="all completed and incomplete pairs including fallbacks; "
                        "censored native calls retain their last available diagnostics")
        report["main"] = main
        _write_json(output / "main.json", main)
    except Exception as exc:
        report.update(status="EVALUATION_ERROR", error=f"{type(exc).__name__}: {exc}")
    finally:
        try:
            runner.close()
        except Exception as exc:
            report.update(status="EVALUATION_ERROR", error=f"Worker shutdown failed: {type(exc).__name__}: {exc}")
        stopped = shared._runner_workers_stopped(runner)
        if not stopped:
            report.update(status="EVALUATION_ERROR", error="Native worker shutdown could not be verified")
        try:
            report.update(summarize(rows, complete=report["status"] == "COMPLETE", alpha=alpha))
        except Exception as exc:
            report.update(status="EVALUATION_ERROR", result=None,
                completed_groups=sum(bool(row.get("complete")) for row in rows),
                completed_hands=sum(len(row.get("legs_bb", [])) for row in rows),
                analysis_error=f"{type(exc).__name__}: {exc}", inference_caveat=INFERENCE_CAVEAT)
        report.update(missing_groups=main_groups - len(rows), partial_groups=partial,
            elapsed_seconds=clock() - started, max_seconds=max_seconds,
            workers_stopped=stopped, exploratory=True, attempt_diagnostics=attempts)
        _write_json(output / "report.json", report)
    return report


def run_evaluation(checkpoint, output, *, configurations=None, workers=2, threads=12, **kwargs):
    started = kwargs.get("clock", time.monotonic)()
    from .checkpointing import sha256_file
    seed = kwargs.get("seed", DEFAULT_SEED)
    shared._validate(workers, threads, seed, kwargs.get("pilot_groups", 0),
        kwargs.get("main_groups", DEFAULT_MAIN_GROUPS), kwargs.get("max_seconds", 12 * 3600),
        kwargs.get("alpha", .05), kwargs.get("group_start", 0))
    if (workers != 2 or threads != 12 or seed != DEFAULT_SEED
            or kwargs.get("main_groups", DEFAULT_MAIN_GROUPS) != DEFAULT_MAIN_GROUPS
            or kwargs.get("group_start", 0) != 0 or kwargs.get("max_seconds", 12 * 3600) > 12 * 3600):
        raise ValueError("The fresh production study fixes 500 pairs, seed 20261221, two 12-thread workers and a 12-hour cap")
    configurations = validate_configurations(
        default_configurations() if configurations is None else configurations, threads=threads, seed=seed)
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("Production study requires verifiable Linux CPU affinity")
    if len(os.sched_getaffinity(0)) < workers * threads:
        raise RuntimeError("Production study requires 24 CPUs for two disjoint 12-thread workers")
    identity = dict(checkpoint_sha256=sha256_file(checkpoint), frozen=True)
    runner = HeadToHeadRunner(checkpoint, configurations, workers, seed, threads)
    try:
        return evaluate_with_runner(runner, output, identity=identity, configurations=configurations,
            workers=workers, threads=threads, _budget_started_at=started, **kwargs)
    finally:
        runner.close()
