"""Fresh, fixed 500-pair comparison of balanced flop rollout search and parallel search.

The shared duplicate-deal engine and process watchdog retain every attempted
decision, fallback and partial pair. Only complete two-hand pairs enter inference.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
import signal
from pathlib import Path
import time

from .evaluation_stats import estimate
from .search_evaluate import _write_json
from . import throughput_search_evaluate as shared

ARMS = ("balanced_flop", "parallel")
DECISION_SECONDS = 60.
HARD_DECISION_SECONDS = 75.
DEFAULT_SEED = 20261220
DEFAULT_MAIN_GROUPS = 500
DEFAULT_PILOT_GROUPS = 0
COMMON_ITERATION_CEILING = 1048576
DecisionHardLimit = shared.DecisionHardLimit
decision_guard = shared.decision_guard
timing = shared.timing
_process_peak_bytes = shared._process_peak_bytes
INFERENCE_CAVEAT = (
    "Exploratory fixed-sample engineering comparison; positive bb/100 favors balanced flop search. "
    "The independent observation is the average of two seat-swapped hands sharing one fresh deal. "
    "Every completed duplicate pair enters inference; all fallbacks and incomplete attempts remain "
    "in descriptive diagnostics. No score, variance or throughput changes the fixed target. "
    "Time-censored incomplete samples may favor shorter hands and their intervals are descriptive. "
    "Measured branch support and rollout precision do not certify convergence or playing strength."
)


def default_configurations():
    from .parallel_search import ParallelSearchConfig
    from .balanced_flop_search import BalancedFlopSearchConfig
    common = dict(seed=DEFAULT_SEED, max_decision_seconds=DECISION_SECONDS,
        solver_threads=12, max_memory_bytes=16 * 1024**3,
        late_iterations=COMMON_ITERATION_CEILING, late_max_nodes=2147483647,
        late_prior_iterations=64, late_average_delay=16)
    return json.loads(json.dumps(dict(
        balanced_flop=asdict(BalancedFlopSearchConfig(**common)),
        parallel=asdict(ParallelSearchConfig(**common)))))


def search_factory(arm, game, blueprint, config, seed):
    if arm == "balanced_flop":
        from .balanced_flop_search import BalancedFlopSearchConfig, BalancedFlopSearchPolicy
        return BalancedFlopSearchPolicy(game, blueprint, BalancedFlopSearchConfig(**dict(config, seed=seed)))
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
    from . import flop_search_evaluate as flop
    result = shared._diagnostics(rows, arms=ARMS, diagnostic_prefixes={"balanced_flop": "parallel"})
    # Reuse the original flop quality calculations without mutating its globals
    # or reporting this candidate under the historical experiment's arm name.
    mapped = []
    for row in rows:
        value = dict(row)
        for key in ("diagnostics", "decision_seconds", "decision_streets",
                    "decision_solver_diagnostics", "decision_cpu_seconds"):
            value[key] = {("flop" if arm == "balanced_flop" else arm): records
                          for arm, records in row.get(key, {}).items()}
        mapped.append(value)
    quality = flop._diagnostics(mapped)["flop_search_quality"]
    quality.pop("reach_mass_coverage", None)
    records = [diagnostics for row in rows for street, diagnostics in zip(
        row.get("decision_streets", {}).get("balanced_flop", []),
        row.get("decision_solver_diagnostics", {}).get("balanced_flop", [])) if street == 1]
    def measured(key):
        values = [record[key] for record in records if key in record]
        return dict(measured_decisions=len(values), missing_decisions=len(records) - len(values),
            mean=sum(values) / len(values) if values else None,
            minimum=min(values) if values else None, maximum=max(values) if values else None)
    candidate = result["search_diagnostics"]["balanced_flop"]
    quality.update(branch_admission=dict(
        checks=candidate.get("flop_admission_checks", 0),
        minimum_supported_mass=measured("flop_branch_coverage_min_sum"),
        minimum_branch_weighted_ess=measured("flop_branch_ess_min_sum"),
        maximum_branch_weighted_strategy_tv=measured("flop_stability_tv_max_sum"),
        consequential_branch_count=measured("flop_consequential_branches"),
        stability_checks=candidate.get("flop_stability_checks", 0),
        rejected_support=candidate.get("flop_rejected_branch_support", 0),
        rejected_stability=candidate.get("flop_rejected_stability", 0),
        rejected_learning_rounds=candidate.get("flop_rejected_learning_rounds", 0),
        rejected_actual_hand_support=candidate.get("flop_rejected_actual_support", 0)),
        actual_bucket_ess=measured("flop_actual_bucket_ess"),
        used_buckets=measured("flop_used_buckets_sum"),
        admitted_search_weight=measured("flop_mixture_sum"),
        mixture_scope="Admission-stage weight for measured decisions; finalization can still fall back. Missing weights are not imputed.")
    quality["interpretation"] = (
        "Coverage and branch-support diagnostics are admission checks, not convergence. "
        "Payoff MCSE uses independent paired-rollout replicate means from the audit subset; it does not "
        "measure abstraction bias, future re-solving mismatch or policy uncertainty.")
    result["balanced_flop_quality"] = quality
    child_cpu = result["search_diagnostics"]["balanced_flop"].get("flop_rollout_worker_cpu_seconds", 0.)
    parent = result["decision_resource_usage"]["balanced_flop"]
    result["balanced_flop_resource_usage"] = dict(
        parent_cpu_seconds=parent["cpu_seconds"], rollout_worker_cpu_seconds=child_cpu,
        measured_total_cpu_seconds=parent["cpu_seconds"] + child_cpu,
        mean_effective_cores_cpu_over_wall=(parent["cpu_seconds"] + child_cpu) / parent["wall_seconds"]
            if parent["wall_seconds"] else None,
        scope="Reported completed rollout work plus parent decision CPU; startup and cancelled/unreported child work may be excluded.")
    result["cpu_measurement_scope"] = (
        "Decision CPU is parent match-process CPU including native threads. It excludes "
        "rollout subprocess CPU; use reported rollout-worker CPU counters for that work. "
        "Neither parent CPU/wall nor the configured worker count establishes total core use.")
    result["memory_scope"] = (
        "Maximum match-parent process high-water RSS and native backend gauges; "
        "rollout subprocess memory is excluded, so this is not total match memory.")
    return result


def summarize(rows, *, complete, alpha=.05):
    if len({row["group_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate group IDs")
    if any(not row["complete"] or len(row["legs_bb"]) != 2 for row in rows):
        raise ValueError("Only complete duplicate pairs enter inference")
    result = estimate([sum(row["legs_bb"]) / 2 for row in rows], alpha=alpha,
                      complete=complete) if len(rows) >= 2 else None
    diagnostics = _diagnostics(rows)
    meaningful = (diagnostics["search_diagnostics"]["balanced_flop"].get("flop_searched_decisions", 0) > 0
                  and diagnostics["search_diagnostics"]["parallel"].get("searched_decisions", 0) > 0)
    if result:
        result.update(confirmatory=False, exploratory=True)
        if not meaningful:
            result["conclusion"] = "search_comparison_not_demonstrated"
    return dict(completed_groups=len(rows), completed_hands=2 * len(rows), result=result,
        **diagnostics, comparison_meaningful=meaningful, alpha=alpha,
        inference_caveat=INFERENCE_CAVEAT,
        inference_label="EXPLORATORY_FIXED_SAMPLE" if complete else "DESCRIPTIVE_INCOMPLETE",
        search_coverage_caveat=None if meaningful else "Candidate never deployed flop search or control never deployed late-street search.")


def _initialize(checkpoint, configurations):
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .game import load_hunl_game
    from .parallel_range_search import warmup_compiled as warmup_parallel
    from .flop_solver import warmup_compiled as warmup_flop
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload["game"]["action_menu"])
    warmup_parallel()
    warmup_flop()
    blueprint = LoadedHUNLPolicy(game, checkpoint)
    from .balanced_flop_rollouts import get_worker_pool
    get_worker_pool(configurations["balanced_flop"]["parallel_rollout_workers"],
                    action_menu=game.action_menu,
                    feature_encoder_metadata=blueprint.feature_encoder.metadata())
    return game, blueprint


def _worker_loop(worker_id, tasks, messages, checkpoint, configurations):
    try:
        # Own a process group so parent cancellation can stop the rollout pool
        # even if this match worker is killed before its finally block runs.
        if hasattr(os, "setsid"):
            os.setsid()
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
    finally:
        from .balanced_flop_rollouts import shutdown_worker_pools
        shutdown_worker_pools()


class HeadToHeadRunner(shared.HeadToHeadRunner):
    def __init__(self, checkpoint, configurations, workers, seed, threads=12, *, worker_target=_worker_loop):
        self._rollout_groups_stopped = False
        super().__init__(checkpoint, configurations, workers, seed, threads, worker_target=worker_target)

    @property
    def workers_stopped(self):
        parents = super().workers_stopped
        return parents and (self._rollout_groups_stopped if self.closed else True)

    def close(self):
        if self.closed and self._rollout_groups_stopped:
            return
        try:
            super().close()
        finally:
            # Rollout workers share their match parent's dedicated process group.
            # SIGKILL is bounded and also covers a parent interrupted mid-cleanup.
            if hasattr(os, "killpg"):
                for process in self.processes.values():
                    if process.pid is not None:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
            groups = {process.pid for process in self.processes.values() if process.pid is not None}
            deadline = time.monotonic() + 2.
            while _live_group_members(groups) and time.monotonic() < deadline:
                time.sleep(.01)
            self._rollout_groups_stopped = not _live_group_members(groups)
            if not self._rollout_groups_stopped:
                raise RuntimeError("Rollout process-group shutdown could not be verified")


def _live_group_members(groups):
    """Return running group members, ignoring already-stopped Linux zombies."""
    if not groups:
        return []
    if Path("/proc").is_dir():
        live = []
        for path in Path("/proc").iterdir():
            if not path.name.isdecimal():
                continue
            try:
                # comm can contain spaces and parentheses; fields follow its last ')'.
                fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
                if int(fields[2]) in groups and fields[0] not in ("Z", "X"):
                    live.append(int(path.name))
            except (FileNotFoundError, ProcessLookupError):
                pass
        return live
    live = []
    for group in groups:
        try:
            os.killpg(group, 0)
            live.append(group)
        except ProcessLookupError:
            pass
    return live


def validate_configurations(configurations, *, threads=12, seed=DEFAULT_SEED):
    from .parallel_search import ParallelSearchConfig
    from .balanced_flop_search import BalancedFlopSearchConfig
    if set(configurations) != set(ARMS):
        raise ValueError("Balanced-flop candidate and parallel control configurations are required")
    configs = json.loads(json.dumps(dict(
        balanced_flop=asdict(BalancedFlopSearchConfig(**dict(configurations["balanced_flop"], seed=seed))),
        parallel=asdict(ParallelSearchConfig(**dict(configurations["parallel"], seed=seed))))))
    common = configs["balanced_flop"].keys() & configs["parallel"].keys()
    # Early-only candidate admission/abstraction settings may differ; every
    # setting used by the common turn/river engine remains matched.
    permitted = {key for key in common if key.startswith("early_")}
    if any(configs["balanced_flop"][key] != configs["parallel"][key] for key in common - permitted):
        raise ValueError("Both arms require identical shared late-search and compute settings")
    fixed = dict(max_decision_seconds=DECISION_SECONDS, late_iterations=COMMON_ITERATION_CEILING,
                 late_prior_iterations=64, late_average_delay=16, max_memory_bytes=16 * 1024**3,
                 solver_threads=threads, early_search_enabled=False, batch_size=1)
    if any(config[key] != value for config in configs.values() for key, value in fixed.items()):
        raise ValueError("Both arms require the fixed matched decision, memory and learning budgets")
    return configs


def evaluate_with_runner(runner, output, *, identity, configurations, workers=2, threads=12,
                         seed=DEFAULT_SEED, pilot_groups=0, main_groups=DEFAULT_MAIN_GROUPS,
                         max_seconds=18 * 3600, alpha=.05, source_metadata=None,
                         group_start=0, clock=time.monotonic, _budget_started_at=None):
    shared._validate(workers, threads, seed, pilot_groups, main_groups, max_seconds, alpha, group_start)
    if group_start != 0:
        raise ValueError("This fresh study starts at group zero; no continuation or retry")
    if max_seconds > 18 * 3600:
        raise ValueError("The task allowance cannot exceed 18 hours")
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
        historical_results_pooled=False,
        comparison_scope="Candidate adds balanced flop search; both arms use identical compiled turn/river search",
        compute_caveat="Candidate spends additional computation on the flop; equal decision limits do not equalize per-hand compute",
        iteration_scope="CFR rounds, not public-card evaluations or private-hand samples")
    design = dict(experiment="hunl_p368_balanced_flop_search_fresh_1000_v1", identity=identity,
        source_metadata=source_metadata, configurations=configurations, workers=workers,
        native_threads_per_worker=threads, torch_threads_per_worker=1, blas_threads_per_worker=1,
        linux_worker_affinity="verified disjoint logical CPU sets, one per match",
        seed=seed, alpha=alpha, max_seconds=max_seconds, plan=plan, budget=budget,
        primary="balanced_flop_vs_parallel_direct_bb100", earlier_streets="same frozen P368 preflop; candidate searches flop",
        candidate="balanced_bilateral_flop_rollout_search", control="existing_parallel_search",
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
        kwargs.get("main_groups", DEFAULT_MAIN_GROUPS), kwargs.get("max_seconds", 18 * 3600),
        kwargs.get("alpha", .05), kwargs.get("group_start", 0))
    if (workers != 2 or threads != 12 or seed != DEFAULT_SEED
            or kwargs.get("main_groups", DEFAULT_MAIN_GROUPS) != DEFAULT_MAIN_GROUPS
            or kwargs.get("group_start", 0) != 0 or kwargs.get("max_seconds", 18 * 3600) > 18 * 3600):
        raise ValueError("The fresh production study fixes 500 pairs, seed 20261220, two 12-thread workers and an 18-hour cap")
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
