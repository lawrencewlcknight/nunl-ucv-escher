"""Fresh, fixed 500-pair comparison of full-river sweeps and parallel search.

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

ARMS = ("river_sweep", "parallel")
DECISION_SECONDS = 60.
HARD_DECISION_SECONDS = 75.
DEFAULT_SEED = 20261219
DEFAULT_MAIN_GROUPS = 500
DEFAULT_PILOT_GROUPS = 0
COMMON_ITERATION_CEILING = 1048576
DecisionHardLimit = shared.DecisionHardLimit
decision_guard = shared.decision_guard
timing = shared.timing
_process_peak_bytes = shared._process_peak_bytes
INFERENCE_CAVEAT = (
    "Exploratory fixed-sample engineering comparison; positive bb/100 favors full-river-sweep search. "
    "The independent observation is the average of two seat-swapped hands sharing one fresh deal. "
    "Every completed duplicate pair enters inference; all fallbacks and incomplete attempts remain "
    "in descriptive diagnostics. No score, variance or throughput changes the fixed target. "
    "Time-censored incomplete samples may favor shorter hands and their intervals are descriptive. "
    "Full public-card coverage and admission at 64 sweeps do not certify convergence or playing strength."
)


def default_configurations():
    from .parallel_search import ParallelSearchConfig
    from .river_sweep_search import RiverSweepSearchConfig
    common = dict(seed=DEFAULT_SEED, max_decision_seconds=DECISION_SECONDS,
        solver_threads=12, max_memory_bytes=16 * 1024**3,
        late_iterations=COMMON_ITERATION_CEILING, late_max_nodes=2147483647,
        late_prior_iterations=64, late_average_delay=16)
    return json.loads(json.dumps(dict(
        river_sweep=asdict(RiverSweepSearchConfig(**common, batch_size=48, turn_min_iterations=64)),
        parallel=asdict(ParallelSearchConfig(**common, batch_size=1, turn_min_iterations=512)))))


def search_factory(arm, game, blueprint, config, seed):
    if arm == "river_sweep":
        from .river_sweep_search import RiverSweepSearchConfig, RiverSweepSearchPolicy
        return RiverSweepSearchPolicy(game, blueprint, RiverSweepSearchConfig(**dict(config, seed=seed)))
    if arm == "parallel":
        from .parallel_search import ParallelSearchConfig, ParallelSearchPolicy
        return ParallelSearchPolicy(game, blueprint, ParallelSearchConfig(**dict(config, seed=seed)))
    raise ValueError("Unknown search arm")


def duplicate_group(game, blueprint, configurations, *, seed, phase, group_id,
                    deadline=math.inf, factory=search_factory, clock=time.monotonic,
                    progress=None, guard=decision_guard):
    return shared.duplicate_group(game, blueprint, configurations, seed=seed, phase=phase,
        group_id=group_id, deadline=deadline, factory=factory, clock=clock,
        progress=progress, guard=guard, arms=ARMS)


def _diagnostics(rows):
    result = shared._diagnostics(rows, arms=ARMS, diagnostic_prefixes={"river_sweep": "parallel"})
    candidate = result["search_diagnostics"]["river_sweep"]
    attempted = (candidate.get("river_sweep_turn_searched_decisions", 0)
                 + candidate.get("river_sweep_turn_fallback_decisions", 0))
    coverage = {}
    for arm in ARMS:
        records = [record for row in rows for street, record in zip(
            row.get("decision_streets", {}).get(arm, []),
            row.get("decision_solver_diagnostics", {}).get(arm, [])) if street == 2]
        counts = [record["parallel_backend_turn_distinct_boards"] for record in records
                  if "parallel_backend_turn_distinct_boards" in record]
        coverage[arm] = dict(measured_turn_decisions=len(counts),
            missing_turn_decisions=len(records) - len(counts),
            minimum_distinct_boards=min(counts) if counts else None,
            maximum_distinct_boards=max(counts) if counts else None,
            mean_distinct_boards=sum(counts) / len(counts) if counts else None)
    result["turn_public_card_coverage"] = coverage
    result["river_sweep_quality"] = dict(
        attempted_turn_decisions=attempted,
        deployed_turn_decisions=candidate.get("river_sweep_turn_searched_decisions", 0),
        fallback_turn_decisions=candidate.get("river_sweep_turn_fallback_decisions", 0),
        completed_full_sweeps=candidate.get("parallel_backend_completed_full_sweeps", 0),
        public_card_evaluations=candidate.get("parallel_backend_completed_card_evaluations", 0),
        seat_evaluations=candidate.get("parallel_backend_completed_seat_evaluations", 0),
        mean_admitted_learned_policy_weight=(candidate.get("river_sweep_turn_mixture_sum", 0.)
            / attempted if attempted else None),
        mean_deployed_learned_policy_weight=(candidate.get("river_sweep_turn_deployed_mixture_sum", 0.)
            / attempted if attempted else None),
        mixture_scope="Per attempted turn decision, including zero-weight fallbacks. "
            "Admission weights can differ from actual deployment after finalization.",
        interpretation="Iterations are CFR rounds; a turn round completes all 48 public rivers. "
            "Card evaluations are work, not independent samples. Learned average policy and "
            "blueprint-mixed deployed policy have separate diagnostic weights; coverage is not convergence.")
    return result


def summarize(rows, *, complete, alpha=.05):
    if len({row["group_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate group IDs")
    if any(not row["complete"] or len(row["legs_bb"]) != 2 for row in rows):
        raise ValueError("Only complete duplicate pairs enter inference")
    result = estimate([sum(row["legs_bb"]) / 2 for row in rows], alpha=alpha,
                      complete=complete) if len(rows) >= 2 else None
    diagnostics = _diagnostics(rows)
    meaningful = (diagnostics["search_diagnostics"]["river_sweep"].get("river_sweep_turn_searched_decisions", 0) > 0
                  and diagnostics["search_diagnostics"]["parallel"].get("searched_decisions", 0) > 0)
    if result:
        result.update(confirmatory=False, exploratory=True)
        if not meaningful:
            result["conclusion"] = "search_comparison_not_demonstrated"
    return dict(completed_groups=len(rows), completed_hands=2 * len(rows), result=result,
        **diagnostics, comparison_meaningful=meaningful, alpha=alpha,
        inference_caveat=INFERENCE_CAVEAT,
        inference_label="EXPLORATORY_FIXED_SAMPLE" if complete else "DESCRIPTIVE_INCOMPLETE",
        search_coverage_caveat=None if meaningful else "Candidate never deployed turn sweeps or control never deployed search.")


def _initialize(checkpoint, configurations):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .game import load_hunl_game
    from .parallel_range_search import warmup_compiled as warmup_parallel
    from .river_sweep_range_search import warmup_compiled as warmup_sweep
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload["game"]["action_menu"])
    warmup_parallel()
    warmup_sweep()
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
    from .parallel_search import ParallelSearchConfig
    from .river_sweep_search import RiverSweepSearchConfig
    if set(configurations) != set(ARMS):
        raise ValueError("River-sweep candidate and parallel control configurations are required")
    configs = json.loads(json.dumps(dict(
        river_sweep=asdict(RiverSweepSearchConfig(**dict(configurations["river_sweep"], seed=seed))),
        parallel=asdict(ParallelSearchConfig(**dict(configurations["parallel"], seed=seed))))))
    permitted = {"batch_size", "turn_min_iterations"}
    common = configs["river_sweep"].keys() & configs["parallel"].keys()
    if any(configs["river_sweep"][key] != configs["parallel"][key] for key in common - permitted):
        raise ValueError("Only turn batch size and turn admission threshold differ between shared configurations")
    fixed = dict(max_decision_seconds=DECISION_SECONDS, late_iterations=COMMON_ITERATION_CEILING,
                 late_prior_iterations=64, late_average_delay=16, max_memory_bytes=16 * 1024**3,
                 solver_threads=threads, early_search_enabled=False)
    if any(config[key] != value for config in configs.values() for key, value in fixed.items()):
        raise ValueError("Both arms require the fixed matched decision, memory and learning budgets")
    for arm, batch, minimum in (("river_sweep", 48, 64), ("parallel", 1, 512)):
        if configs[arm]["batch_size"] != batch or configs[arm]["turn_min_iterations"] != minimum:
            raise ValueError("Candidate requires batch 48/admission 64; control requires batch 1/admission 512")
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
        historical_results_pooled=False, candidate_public_rivers_per_turn_round=48,
        control_public_rivers_per_turn_round=1, candidate_turn_minimum_rounds=64,
        control_turn_minimum_rounds=512, prior_rounds=64, average_delay_rounds=16,
        iteration_scope="CFR rounds, not public-card evaluations or private-hand samples")
    design = dict(experiment="hunl_p368_river_sweep_search_fresh_1000_v1", identity=identity,
        source_metadata=source_metadata, configurations=configurations, workers=workers,
        native_threads_per_worker=threads, torch_threads_per_worker=1, blas_threads_per_worker=1,
        linux_worker_affinity="verified disjoint logical CPU sets, one per match",
        seed=seed, alpha=alpha, max_seconds=max_seconds, plan=plan, budget=budget,
        primary="river_sweep_vs_parallel_direct_bb100", earlier_streets="same frozen P368 preflop and flop",
        candidate="full_48_public_river_sweep_search", control="existing_parallel_search",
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
        raise ValueError("The fresh production study fixes 500 pairs, seed 20261219, two 12-thread workers and a 12-hour cap")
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
