"""Four combined balanced-flop processes with one private, serialized Slumbot wire.

The coordinator owns all sessions, hand reservations, HTTP calls and journals.
Search processes receive public DecisionViews only. A failed or timed-out hand
is never replaced. The historical serial benchmark remains independently usable.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

import numpy as np

from .combined_flop_slumbot_policy import CombinedBalancedFlopSearchAgent
from .combined_flop_slumbot_config import (EXPERIMENT, WORKERS, TOTAL_HANDS, ACTION_SEED,
    DECISION_SOFT_LIMIT_SECONDS, DECISION_LIMIT_SECONDS, STARTUP_SECONDS,
    REQUEST_TIMEOUT_SECONDS, BENCHMARK_SECONDS, search_configuration,
    experiment_design, verify_tested_sources,
    MACHINE_VCPUS, CPU_AFFINITY_MODE, SOLVER_THREADS)
from .combined_affinity import apply_cpu_set
from .api import APIError, JSONTransport, SlumbotClient
from .checkpointing import sha256_file
from .evaluation_stats import estimate
from .p128_benchmark import verified_candidate
from .play import Journal
from .remote import ProtocolError
from .train import write_json


def run_preflight(checkpoint, output, *, max_seconds=1200.):
    from .combined_flop_slumbot_preflight import run_preflight as qualify
    return qualify(checkpoint, output, max_seconds=max_seconds)


def _numerical_backend_verification():
    """Child-only provenance and native numerical verification."""
    from .combined_range_search import warmup_compiled, verify_backend
    from .flop_solver import warmup_compiled as warmup_flop, verify_backend as verify_flop
    from .balanced_flop_validation import verify_public_constraint
    sources = verify_tested_sources()
    compiled = warmup_compiled()
    numeric = verify_backend()
    flop_compiled, flop_numeric = warmup_flop(), verify_flop()
    constraint = verify_public_constraint()
    if any(item.get("status") != "VERIFIED" for item in (numeric, flop_numeric, constraint)):
        raise ValueError("Combined/flop search numerical or public constraint verification failed")
    return dict(status="VERIFIED", tested_sources=sources, compiled=compiled,
                numerical=numeric, flop_compiled=flop_compiled,
                flop_numerical=flop_numeric, balanced_public_constraint=constraint)


def _backend_worker(connection):
    try:
        # The compiler used by native warmup inherits this dedicated group.
        # A timeout can therefore stop it as well as the Python verifier.
        if hasattr(os, "setsid"):
            os.setsid()
        connection.send(_numerical_backend_verification())
    except BaseException as exc:
        connection.send(dict(status="FAILED", error_type=type(exc).__name__, error=str(exc)))
    finally:
        connection.close()


def verify_combined_backend(*, max_seconds=1200.):
    """Bound native compilation/verification even if it ignores Python signals."""
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= 1200.:
        raise ValueError("Backend verification needs a positive budget of at most 1200s")
    started = time.monotonic()
    deadline = started + max_seconds
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_backend_worker, args=(child,),
        name="combined-native-verification", daemon=True)
    report = dict(status="FAILED", error_type="BackendVerificationTimeout")
    launched = False
    forced_stop = False
    try:
        process.start()
        launched = True
        child.close()
        while time.monotonic() < deadline:
            if parent.poll(min(.1, max(0., deadline - time.monotonic()))):
                try:
                    result = parent.recv()
                except (EOFError, OSError):
                    report["error_type"] = "BackendWorkerEOF"
                else:
                    report = (result if isinstance(result, dict) else
                              dict(status="FAILED", error_type="BackendWorkerProtocolError"))
                break
            if not process.is_alive():
                report["error_type"] = "BackendWorkerExited"
                break
    finally:
        child.close()
        if launched:
            process.join(timeout=min(2., max(0., deadline - time.monotonic())))
            if process.is_alive():
                forced_stop = True
                import signal
                group = None
                if hasattr(os, "getpgid") and hasattr(os, "killpg"):
                    try:
                        if os.getpgid(process.pid) == process.pid:
                            group = process.pid
                    except ProcessLookupError:
                        pass
                if group is not None:
                    try:
                        os.killpg(group, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    process.terminate()
                process.join(timeout=2.)
                # Also stop any compiler child surviving the parent's exit.
                if group is not None:
                    try:
                        os.killpg(group, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            if process.is_alive():
                process.kill()
                process.join(timeout=2.)
        parent.close()
        stopped = not process.is_alive() if launched else True
        if report.get("status") == "VERIFIED" and (forced_stop or process.exitcode != 0):
            report.update(status="FAILED", error_type="BackendWorkerDidNotExitCleanly")
        if not stopped:
            report.update(status="FAILED", error_type="BackendWorkerShutdownFailure")
        report.update(workers_stopped=stopped, max_seconds=max_seconds,
            elapsed_seconds=time.monotonic() - started,
            worker_exitcode=process.exitcode if launched else None)
    return report


def validated_cpu_sets(preflight, *, policy_sha256):
    """Require four verified, disjoint twelve-CPU allocations before live play."""
    if (not isinstance(preflight, dict) or preflight.get("status") != "PASS"
            or preflight.get("workers_stopped") is not True
            or preflight.get("rollout_cleanup_verified") is not True
            or preflight.get("admission_gate_passed") is not True):
        raise ValueError("Combined/flop resource preflight must PASS and stop all workers")
    if preflight.get("checkpoint_sha256") != policy_sha256:
        raise ValueError("Resource preflight checkpoint differs from pinned P368")
    if preflight.get("search_configuration") != search_configuration():
        raise ValueError("Resource preflight search configuration differs from live play")
    sets = preflight.get("cpu_sets")
    if not isinstance(sets, list) or len(sets) != WORKERS:
        raise ValueError("Resource preflight must provide one CPU set per worker")
    seen = set()
    for cpus in sets:
        if (not isinstance(cpus, list) or len(cpus) != SOLVER_THREADS
                or any(type(cpu) is not int or cpu < 0 for cpu in cpus)
                or len(set(cpus)) != SOLVER_THREADS or seen.intersection(cpus)):
            raise ValueError("Resource preflight CPU allocations must be disjoint twelve-CPU sets")
        seen.update(cpus)
    if len(seen) != MACHINE_VCPUS:
        raise ValueError("Resource preflight does not cover the whole VM allocation")
    return [sorted(cpus) for cpus in sets]


def pin_worker_affinity(index, cpus):
    if type(index) is not int or not 0 <= index < WORKERS:
        raise ValueError("Invalid combined-search worker index")
    if len(cpus) != SOLVER_THREADS or len(set(cpus)) != SOLVER_THREADS:
        raise ValueError("Each combined-search worker needs twelve dedicated CPUs")
    return apply_cpu_set(cpus)


def is_gauge(key):
    return "peak" in key or "bytes" in key


def merge_diagnostics(target, source):
    for key, value in source.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Invalid numeric search diagnostic")
        target[key] = max(target.get(key, 0), value) if is_gauge(key) else target.get(key, 0) + value


def diagnostic_delta(current, baseline):
    return {key: value if is_gauge(key) else value - baseline.get(key, 0.)
            for key, value in current.items()}


def timing_by_street(records):
    return {name: timing_summary([row for row in records if row.get("street") == street])
            for street, name in enumerate(("preflop", "flop", "turn", "river"))}


def timing_summary(records):
    measured = [row for row in records if row.get("elapsed_seconds") is not None]
    samples = np.asarray([row["elapsed_seconds"] for row in measured], dtype=np.float64)
    count = len(samples)
    quantiles = np.quantile(samples, [.5, .95, .99]) if count else [None] * 3
    returned = sum(row["outcome"] == "returned" for row in measured)
    cpu_rows = [row for row in measured if row.get("cpu_seconds") is not None]
    cpu = np.asarray([row["cpu_seconds"] for row in cpu_rows], dtype=np.float64)
    child_cpu = np.asarray([row.get("rollout_child_cpu_seconds", 0.) for row in cpu_rows], dtype=np.float64)
    if not np.isfinite(cpu).all() or np.any(cpu < 0):
        raise ValueError("Invalid decision CPU duration")
    if not np.isfinite(child_cpu).all() or np.any(child_cpu < 0):
        raise ValueError("Invalid rollout child CPU duration")
    cpu_wall = sum(row["elapsed_seconds"] for row in cpu_rows)
    iterations = sum(row.get("completed_solver_iterations", 0) for row in measured)
    solve_seconds = sum(row.get("solver_seconds", 0.) for row in measured)
    return dict(count=count, mean_seconds=float(samples.mean()) if count else None,
        median_seconds=float(quantiles[0]) if count else None,
        min_seconds=float(samples.min()) if count else None,
        max_seconds=float(samples.max()) if count else None,
        returned_count=returned, failed_count=count - returned,
        over_limit_count=sum(row["elapsed_seconds"] >= DECISION_LIMIT_SECONDS for row in measured),
        limit_seconds=DECISION_LIMIT_SECONDS,
        attempt_count=len(records), censored_count=len(records) - count,
        censored_watchdog_count=sum(row.get("censored", False) and row["outcome"] == "watchdog" for row in records),
        p95_seconds=float(quantiles[1]) if count else None,
        p99_seconds=float(quantiles[2]) if count else None,
        cpu_measurement_count=len(cpu_rows), cpu_seconds_total=float(cpu.sum()),
        rollout_child_cpu_seconds_total=float(child_cpu.sum()),
        total_cpu_seconds=float(cpu.sum() + child_cpu.sum()),
        cpu_seconds_mean=float(cpu.mean()) if len(cpu) else None,
        effective_cores=float(cpu.sum() + child_cpu.sum()) / cpu_wall if cpu_wall else None,
        completed_solver_iterations=iterations, solver_seconds=solve_seconds,
        solver_iterations_per_second=iterations / solve_seconds if solve_seconds else None,
        effective_cores_scope="measured parent CPU plus reported continuation-child CPU / corresponding decision wall; child startup and unreported cancelled work are excluded")


def empty_decision_timing():
    return timing_summary([])


def balanced_flop_summary(diagnostics, records):
    """Separate actual deployment from admission-stage support measurements."""
    certificates = [row["branch_certificate"] for row in records
                    if row.get("street") == 1 and isinstance(row.get("branch_certificate"), dict)]
    def metric(name):
        values = [row[name] for row in certificates if isinstance(row.get(name), (int, float))
                  and not isinstance(row[name], bool) and math.isfinite(row[name])]
        return dict(count=len(values), mean=sum(values) / len(values) if values else None,
                    minimum=min(values) if values else None, maximum=max(values) if values else None)
    return dict(accepted_flop_decisions=diagnostics.get("flop_searched_decisions", 0),
        fallback_flop_decisions=diagnostics.get("flop_fallback_decisions", 0),
        admission_checks=diagnostics.get("flop_admission_checks", 0),
        support_rejections=diagnostics.get("flop_rejected_branch_support", 0),
        stability_rejections=diagnostics.get("flop_rejected_stability", 0),
        actual_hand_support_rejections=diagnostics.get("flop_rejected_actual_support", 0),
        minimum_supported_mass=metric("coverage_min"),
        minimum_branch_weighted_ess=metric("ess_min"),
        maximum_strategy_total_variation=metric("tv_max"),
        certificate_decisions=len(certificates),
        interpretation="Support/stability checks are admission diagnostics, not convergence guarantees. "
                       "A certificate can pass before finalization falls back to P368. Continuations "
                       "use four total choices (P368 plus fold/call/raise biases), "
                       "not nested future combined re-solving.")


def _shutdown_search_workers(slots):
    """Bound shutdown of each owned search group, including all rollout children."""
    from .balanced_flop_evaluate import _live_group_members
    groups = {slot.process.pid for slot in slots if slot.process.pid is not None}
    for slot in slots:
        if slot.process.is_alive():
            slot.process.terminate()
    until = time.monotonic() + 2.
    for slot in slots:
        slot.process.join(timeout=max(0., until - time.monotonic()))
    # Each real search worker calls setsid() before spawning children. It is
    # safe to address that dedicated group even after its leader has exited.
    if hasattr(os, "killpg"):
        for group in groups:
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
    for slot in slots:
        if slot.process.is_alive():
            slot.process.kill()
    until = time.monotonic() + 2.
    for slot in slots:
        slot.process.join(timeout=max(0., until - time.monotonic()))
        slot.pipe.close()
    until = time.monotonic() + 2.
    while _live_group_members(groups) and time.monotonic() < until:
        time.sleep(.01)
    parents = all(not slot.process.is_alive() for slot in slots)
    descendants = not _live_group_members(groups)
    return dict(workers_stopped=parents and descendants,
                parent_workers_stopped=parents, rollout_workers_stopped=descendants)


def _search_worker(connection, spec, identity, seed, deadline, cpu_set):
    """Persistent policy/beliefs for one session; no network access in workers."""
    agent = None
    try:
        from .balanced_flop_rollouts import _parent_death_guard
        parent = mp.parent_process()
        if parent is not None:
            _parent_death_guard(parent.pid)
        # The parent owns this group, including the ten persistent continuation
        # children. They inherit the same pinned CPU set and Linux death guard.
        if hasattr(os, "setsid"):
            os.setsid()
        affinity = pin_worker_affinity(seed - ACTION_SEED, cpu_set)
        source_verification = verify_tested_sources()
        from .combined_range_search import warmup_compiled
        from .flop_solver import warmup_compiled as warmup_flop
        from .balanced_flop_rollouts import get_worker_pool
        native_backend = warmup_compiled()
        flop_backend = warmup_flop()
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        agent = CombinedBalancedFlopSearchAgent(**spec, seed=seed, deadline=deadline,
            search_seconds=DECISION_SOFT_LIMIT_SECONDS,
            decision_limit_seconds=DECISION_LIMIT_SECONDS)
        if agent.checkpoint_hash != identity["policy_sha256"]:
            raise ValueError("Policy changed after verification")
        pool = get_worker_pool(search_configuration()["parallel_rollout_workers"],
            action_menu=agent.action_menu, deadline=min(deadline, time.monotonic() + STARTUP_SECONDS),
            feature_encoder_metadata=agent.policy.blueprint.feature_encoder.metadata())
        connection.send(dict(event="ready", policy_sha256=agent.checkpoint_hash,
                             action_menu=agent.action_menu, cpu_affinity=affinity,
                             cpu_affinity_mode=CPU_AFFINITY_MODE if affinity is not None else "unavailable_offline",
                             native_backend=native_backend, flop_backend=flop_backend,
                             rollout_worker_pids=list(pool.worker_pids),
                             process_group=os.getpgrp() if hasattr(os, "getpgrp") else None,
                             tested_source_verification=source_verification))
        while True:
            command = connection.recv()
            if command["cmd"] == "stop":
                break
            if command["cmd"] != "choose":
                raise ValueError("Unknown search command")
            decision_id = command["decision_id"]
            connection.send(dict(event="decision_started", decision_id=decision_id,
                                 started=time.monotonic()))
            records = []
            agent.on_decision = records.append
            action, status, error = None, "returned", None
            try:
                if command["reset"]:
                    agent.reset_hand()
                agent.deadline = min(deadline, command["deadline"])
                action = agent.choose(command["view"])
            except Exception as exc:
                error = type(exc).__name__
                status = ("INCOMPLETE_DECISION_TIME_LIMIT" if error == "DecisionTimeLimitExceeded"
                          else "INCOMPLETE_TIME_LIMIT" if isinstance(exc, TimeoutError)
                          else "EVALUATION_ERROR")
            connection.send(dict(event="decision_result", decision_id=decision_id,
                action=action, status=status, error_type=error,
                record=records[-1] if records else None, diagnostics=agent.diagnostics()))
            if status != "returned":
                break
    except EOFError:
        pass
    except BaseException as exc:
        try:
            connection.send(dict(event="worker_error", error_type=type(exc).__name__))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        try:
            if agent is not None and hasattr(agent, "close"):
                agent.close()
        finally:
            try:
                from .balanced_flop_rollouts import shutdown_worker_pools
                if shutdown_worker_pools() is not True:
                    raise RuntimeError("Rollout child shutdown was not verified")
            finally:
                connection.close()


@dataclass
class Slot:
    index: int
    pipe: object
    process: object
    client: object = None
    phase: str = "starting"
    completed: int = 0
    attempted: int = 0
    state: object = None
    ordinal: int | None = None
    action: int | None = None
    decision_id: int = 0
    decision_count: int = 0
    dispatched: float | None = None
    thinking_since: float | None = None
    hand_started: float | None = None
    diagnostics: dict = field(default_factory=dict)
    hand_baseline: dict = field(default_factory=dict)
    hand_times: list = field(default_factory=list)
    worker_metadata: dict = field(default_factory=dict)


def run_benchmark(experiment, output, *, max_seconds=BENCHMARK_SECONDS, workers=WORKERS,
                  smoke=False, transport=None, _worker_target=None,
                  setup_deadline_unix=None, hard_deadline_unix=None):
    """Run a fixed global sample. Smoke hooks never connect to a live provider."""
    started = time.monotonic()
    if workers != WORKERS or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("Use four workers and a finite positive time budget")
    wall_started = time.time()
    if any(value is not None and not math.isfinite(value)
           for value in (setup_deadline_unix, hard_deadline_unix)):
        raise ValueError("Absolute deadlines must be finite")
    hard_deadline = (started + max_seconds + 1800 if hard_deadline_unix is None else
                     started + hard_deadline_unix - wall_started)
    setup_deadline = min(hard_deadline, started + 1800 if setup_deadline_unix is None else
                         started + setup_deadline_unix - wall_started)
    deadline = setup_deadline
    if smoke and transport is None:
        raise ValueError("Smoke requires an injected offline transport")
    if not smoke and (transport is not None or _worker_target is not None):
        raise ValueError("Injected worker/transport requires offline smoke mode")
    spec, identity = verified_candidate(experiment, policy_hours=368, smoke=smoke)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    total = 8 if smoke else TOTAL_HANDS
    design = dict(experiment_design(), **identity, policy="P368", provider="slumbot",
        game_name="HUNL 200BB", smoke=smoke, max_seconds=max_seconds,
        time_budget_scope="main phase begins only after numerical/resource preflight and all workers are ready; setup and global hard deadlines independently enforced",
        setup_deadline_unix=setup_deadline_unix, hard_deadline_unix=hard_deadline_unix,
        primary_metric="raw_bb", fixed_sample=True, alpha=.05,
        interval_unit="independent fresh server hand; all four sessions pooled",
        implementation_sha256={name: sha256_file(Path(__file__).with_name(name)) for name in
            ("combined_flop_slumbot.py", "combined_flop_slumbot_config.py", "combined_flop_slumbot_policy.py",
             "combined_flop_slumbot_preflight.py", "combined_balanced_flop_search.py",
             "balanced_flop_search.py", "balanced_flop_rollouts.py", "balanced_flop_buckets.py",
             "balanced_flop_admission.py", "flop_solver.py", "flop_kernel.cpp",
             "combined_search.py", "combined_range_search.py",
             "combined_kernel.cpp", "combined_affinity.py",
             "parallel_search.py", "parallel_range_search.py", "parallel_kernel.cpp",
             "advanced_slumbot.py", "advanced_search.py", "range_search.py",
             "slumbot_search_policy.py", "modicum.py", "api.py", "remote.py", "play.py")})
    design.update(confirmation_hands=total, total_hand_cap=total, hands_per_worker=None,
        assignment="dynamic next free global ordinal; no per-worker quota; no replacement hands",
        diagnostic_gauge_scope="peak/bytes values are cumulative per-policy maxima; pooled gauges use max, never sum")
    write_json(output / "design.json", design)
    report = dict(design, status="STARTING", play_started=False, completed_pilot_hands=0,
        completed_confirmation_hands=0, fresh_hand_attempts=0, unresolved_hand_attempt=False,
        opponent_version_verified=False, scores={"pilot": [], "main": []},
        raw={"pilot": [], "main": []}, estimate=None, workers_stopped=False,
        search_diagnostics={}, completed_search_diagnostics={},
        decision_timing=empty_decision_timing(), completed_decision_timing=empty_decision_timing())
    write_json(output / "report.json", report)
    journals = {name: Journal(output / (name + ".jsonl")) for name in
                ("hands", "hand_results", "decision_times")}
    slots, decisions, completed_times, settled = [], [], [], {}
    completed_diagnostics = Counter()
    executor = None
    in_flight = None
    cursor = 0
    next_ordinal = 0
    play_started_at = None

    def save():
        values = [settled[key] for key in sorted(settled)]
        report.update(completed_confirmation_hands=len(values),
            fresh_hand_attempts=sum(slot.attempted for slot in slots),
            unresolved_hand_attempt=any(slot.attempted != slot.completed for slot in slots),
            unresolved_hands=[dict(worker_id=slot.index, ordinal=slot.ordinal,
                hand_id=slot.state.hand_id if slot.state else None) for slot in slots
                if slot.attempted != slot.completed],
            worker_progress=[dict(worker_id=slot.index, attempted=slot.attempted,
                completed=slot.completed, target=None, phase=slot.phase,
                **slot.worker_metadata) for slot in slots],
            scores={"pilot": [], "main": values}, raw={"pilot": [], "main": values},
            total_winnings_bb=sum(values), wall_seconds=time.monotonic() - started,
            decision_timing=timing_summary(decisions),
            completed_decision_timing=timing_summary(completed_times),
            decision_timing_by_street=timing_by_street(decisions),
            completed_decision_timing_by_street=timing_by_street(completed_times),
            completed_search_diagnostics={key: value for key, value in completed_diagnostics.items()
                                          if not is_gauge(key)},
            completed_search_diagnostic_gauges={key: value for key, value in completed_diagnostics.items()
                                               if is_gauge(key)})
        summed = {}
        for slot in slots:
            merge_diagnostics(summed, slot.diagnostics)
        report["search_diagnostics"] = dict(summed)
        report["balanced_flop_quality"] = balanced_flop_summary(summed, decisions)
        report["completed_balanced_flop_quality"] = balanced_flop_summary(completed_diagnostics, completed_times)
        report["search_diagnostic_gauges"] = {key: value for key, value in summed.items() if is_gauge(key)}
        report["diagnostics_incomplete"] = any(row.get("censored") for row in decisions)
        play_wall = max(0., time.monotonic() - play_started_at) if play_started_at is not None else 0.
        measured_cpu = report["decision_timing"]["total_cpu_seconds"]
        report["resource_use"] = dict(machine_vcpus=MACHINE_VCPUS,
            decision_cpu_seconds=measured_cpu, main_phase_wall_seconds=play_wall,
            parent_decision_cpu_seconds=report["decision_timing"]["cpu_seconds_total"],
            rollout_child_cpu_seconds=report["decision_timing"]["rollout_child_cpu_seconds_total"],
            effective_machine_cores=measured_cpu / play_wall if play_wall else None,
            measured_decision_cpu_capacity_fraction=(measured_cpu / (play_wall * MACHINE_VCPUS)
                                                     if play_wall else None),
            measurement_scope="measured parent and reported continuation-child CPU / main-phase wall; excludes setup, HTTP, coordinator CPU and unreported cancelled child work; censored work is missing",
            dynamic_global_queue=True, hand_reservations=next_ordinal,
            cpu_affinity_mode=CPU_AFFINITY_MODE)
        complete = report["status"] == "COMPLETE" and len(values) == total
        report["estimate"] = estimate(values, complete=False) if len(values) >= 2 else None
        report["raw_estimate"] = report["estimate"]
        if report["estimate"] is not None:
            report["estimate"].update(conclusion="descriptive_absolute_benchmark",
                confirmatory=False, full_fixed_sample=complete)
        report["incomplete_sample_warning"] = (None if complete else
            "Incomplete sample; missing or unresolved hands may bias the observed returns.")
        write_json(output / "report.json", report)

    def fail(status, error_type=None):
        if report["status"] in ("STARTING", "MAIN"):
            report["status"] = status
            if error_type:
                report["error_type"] = error_type

    def tags(slot):
        return dict(worker_id=slot.index, ordinal=slot.ordinal,
                    session_hand_id=slot.state.hand_id if slot.state else None)

    def record_decision(slot, record):
        row = dict(record, **tags(slot), decision_id=slot.decision_id)
        decisions.append(row)
        slot.hand_times.append(row)
        journals["decision_times"].write("decision_result", **row)

    def censor(slot, outcome):
        if slot.dispatched is not None:
            record = dict(elapsed_seconds=None, censored=True,
                watchdog_elapsed_seconds=max(0., time.monotonic() -
                    (slot.thinking_since or slot.dispatched)),
                street=slot.state.view.street, outcome=outcome, over_limit=outcome == "watchdog")
            slot.dispatched = slot.thinking_since = None
            record_decision(slot, record)

    def observe(slot, state):
        slot.state = state
        if not state.terminal:
            journals["hands"].write("observation", **tags(slot), **state.log_record())
            slot.phase = "need_decision"
            return
        if state.hand_id != slot.attempted or slot.ordinal in settled:
            raise ProtocolError("Duplicate or unexpected session hand identity")
        raw = float(state.winnings / 100)
        if not math.isfinite(raw):
            raise ProtocolError("Non-finite terminal score")
        delta = diagnostic_delta(slot.diagnostics, slot.hand_baseline)
        # Capture known settlement before any subsequent journal write can fail.
        settled[slot.ordinal] = raw
        slot.completed += 1
        completed_times.extend(slot.hand_times)
        merge_diagnostics(completed_diagnostics, delta)
        slot.phase = "need_hand"
        journals["hands"].write("observation", **tags(slot), **state.log_record())
        journals["hands"].write("hand_complete", **tags(slot), **state.log_record())
        journals["hand_results"].write("hand_result", **tags(slot), hand_id=state.hand_id,
            hero=state.hero, raw_bb=raw, wall_seconds=time.monotonic() - slot.hand_started,
            search_diagnostics={key: value for key, value in delta.items() if not is_gauge(key)},
            search_diagnostic_gauges={key: value for key, value in delta.items() if is_gauge(key)},
            decision_timing=timing_summary(slot.hand_times))
        save()

    def finish_http(future, slot):
        try:
            observe(slot, future.result())
        except APIError as exc:
            fail("INCOMPLETE_PROVIDER_ERROR", type(exc).__name__)
        except TimeoutError as exc:
            fail("INCOMPLETE_TIME_LIMIT", type(exc).__name__)
        except (ProtocolError, ValueError, RuntimeError) as exc:
            fail("EVALUATION_ERROR", type(exc).__name__)

    try:
        if time.monotonic() >= deadline:
            fail("INCOMPLETE_SETUP_TIME_LIMIT")
            return report
        report["backend_verification"] = verify_combined_backend(
            max_seconds=min(1200., max(.001, setup_deadline - time.monotonic())))
        write_json(output / "backend_verification.json", report["backend_verification"])
        if (not isinstance(report["backend_verification"], dict)
                or report["backend_verification"].get("status") != "VERIFIED"
                or report["backend_verification"].get("workers_stopped") is not True):
            raise ValueError("Compiled native preflight must report VERIFIED and stop its worker")
        if time.monotonic() >= deadline:
            fail("INCOMPLETE_SETUP_TIME_LIMIT")
            return report
        report["resource_preflight"] = run_preflight(spec["checkpoint"], output / "resource-preflight",
            max_seconds=min(1200., max(.001, setup_deadline - time.monotonic())))
        write_json(output / "resource_preflight.json", report["resource_preflight"])
        cpu_sets = validated_cpu_sets(report["resource_preflight"], policy_sha256=identity["policy_sha256"])
        save()
        if time.monotonic() >= deadline:
            fail("INCOMPLETE_SETUP_TIME_LIMIT")
            return report
        context = mp.get_context("spawn")
        # Limit native BLAS before child interpreters import NumPy/Torch.
        thread_variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
        previous = {key: os.environ.get(key) for key in thread_variables}
        try:
            for key in thread_variables:
                os.environ[key] = "1"
            for index in range(workers):
                parent, child = context.Pipe()
                process = context.Process(target=_worker_target or _search_worker,
                    args=(child, spec, identity, ACTION_SEED + index, hard_deadline, cpu_sets[index]),
                    name=f"slumbot-combined-flop-{index}", daemon=False)
                process.start()
                child.close()
                slots.append(Slot(index, parent, process))
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        transport = transport or JSONTransport("https://slumbot.com",
            timeout=REQUEST_TIMEOUT_SECONDS, min_interval=.5)
        transport.deadline = deadline
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slumbot-wire")
        startup_deadline = min(deadline, time.monotonic() + STARTUP_SECONDS)
        menu = None
        while report["status"] in ("STARTING", "MAIN"):
            now = time.monotonic()
            if now >= deadline:
                fail("INCOMPLETE_TIME_LIMIT")
                break
            if report["status"] == "STARTING" and now >= startup_deadline:
                fail("INCOMPLETE_WORKER_STARTUP_TIMEOUT")
                break
            for slot in slots:
                while slot.pipe.poll():
                    try:
                        message = slot.pipe.recv()
                    except (EOFError, OSError):
                        fail("INCOMPLETE_WORKER_FAILURE", "WorkerEOF")
                        break
                    event = message["event"]
                    if event == "ready" and slot.phase == "starting":
                        if message["policy_sha256"] != identity["policy_sha256"]:
                            raise ValueError("Worker policy hash differs from pinned P368")
                        candidate_menu = tuple(message["action_menu"])
                        if menu is not None and menu != candidate_menu:
                            raise ValueError("Worker policy action menus disagree")
                        menu = candidate_menu
                        if not smoke and message.get("cpu_affinity") != cpu_sets[slot.index]:
                            raise ValueError("Worker affinity differs from its verified dedicated CPU set")
                        if not smoke:
                            pids = message.get("rollout_worker_pids", [])
                            if (len(pids) != search_configuration()["parallel_rollout_workers"]
                                    or any(type(pid) is not int or pid <= 0 for pid in pids)
                                    or len(set(pids)) != len(pids)
                                    or message.get("process_group") != slot.process.pid):
                                raise ValueError("Search worker rollout pool was not ready in its owned process group")
                        slot.worker_metadata = {key: message[key] for key in
                            ("cpu_affinity", "cpu_affinity_mode", "native_backend", "flop_backend",
                             "rollout_worker_pids", "process_group", "tested_source_verification") if key in message}
                        slot.client = SlumbotClient(action_menu=menu, transport=transport)
                        slot.phase = "need_hand"
                    elif event == "decision_started" and slot.phase == "thinking":
                        if message["decision_id"] != slot.decision_id:
                            raise ValueError("Mismatched worker decision")
                        timestamp = float(message["started"])
                        if not slot.dispatched <= timestamp <= time.monotonic():
                            raise ValueError("Invalid worker decision clock")
                        slot.thinking_since = timestamp
                    elif event == "decision_result" and slot.phase == "thinking":
                        if message["decision_id"] != slot.decision_id or slot.thinking_since is None:
                            raise ValueError("Mismatched or unstarted worker decision")
                        record = message.get("record")
                        watchdog_elapsed = time.monotonic() - slot.thinking_since
                        delta = diagnostic_delta(message["diagnostics"], slot.diagnostics)
                        slot.diagnostics = message["diagnostics"]
                        if record is not None:
                            elapsed = record["elapsed_seconds"]
                            if not math.isfinite(elapsed) or elapsed < 0:
                                raise ValueError("Invalid decision duration")
                            record = dict(record,
                                completed_solver_iterations=delta.get("late_completed_iterations", 0),
                                solver_seconds=delta.get("parallel_solve_seconds", 0.))
                            slot.dispatched = slot.thinking_since = None
                            if watchdog_elapsed >= DECISION_LIMIT_SECONDS and message["status"] == "returned":
                                record = dict(record, outcome="parent_watchdog_rejection",
                                              watchdog_elapsed_seconds=watchdog_elapsed)
                            record_decision(slot, record)
                        else:
                            censor(slot, "worker_error")
                        slot.dispatched = slot.thinking_since = None
                        if message["status"] != "returned":
                            fail(message["status"], message.get("error_type"))
                        elif record is None:
                            fail("EVALUATION_ERROR", "MissingDecisionTiming")
                        elif watchdog_elapsed >= DECISION_LIMIT_SECONDS or record["elapsed_seconds"] >= DECISION_LIMIT_SECONDS:
                            fail("INCOMPLETE_DECISION_TIME_LIMIT")
                        else:
                            slot.action = message["action"]
                            slot.state.action(slot.action)  # Validate before any mutation.
                            slot.phase = "need_action"
                        save()
                    else:
                        fail("INCOMPLETE_WORKER_FAILURE", message.get("error_type", "WorkerProtocolError"))
                        break
                if report["status"] not in ("STARTING", "MAIN"):
                    break
                if not slot.process.is_alive():
                    fail("INCOMPLETE_WORKER_FAILURE", "WorkerExited")
                    break
                if slot.dispatched is not None and now - slot.dispatched >= DECISION_LIMIT_SECONDS:
                    censor(slot, "watchdog")
                    fail("INCOMPLETE_DECISION_TIME_LIMIT")
                    break
            if report["status"] not in ("STARTING", "MAIN"):
                break
            if report["status"] == "STARTING":
                if all(slot.phase == "need_hand" for slot in slots):
                    report["status"] = "MAIN"
                    play_started_at = time.monotonic()
                    report["setup_seconds"] = play_started_at - started
                    deadline = min(hard_deadline, play_started_at + max_seconds)
                    report["effective_main_budget_seconds"] = max(0., deadline - play_started_at)
                    transport.deadline = deadline
                    save()
                else:
                    time.sleep(.01)
                    continue
            if in_flight is not None and in_flight[0].done():
                future, slot = in_flight
                in_flight = None
                finish_http(future, slot)
                if report["status"] != "MAIN":
                    break
            for slot in slots:
                if slot.phase == "need_decision":
                    slot.decision_count += 1
                    if slot.decision_count > 218:
                        raise ProtocolError("Hand exceeded supported decision bound")
                    slot.decision_id += 1
                    journals["hands"].write("decision_start", **tags(slot), decision_id=slot.decision_id)
                    slot.dispatched = time.monotonic()
                    slot.pipe.send(dict(cmd="choose", decision_id=slot.decision_id,
                        reset=slot.decision_count == 1, view=slot.state.view, deadline=deadline))
                    slot.phase = "thinking"
            if next_ordinal == total:
                for slot in slots:
                    if slot.phase == "need_hand":
                        slot.phase = "done"
            if all(slot.phase == "done" for slot in slots):
                report["status"] = "COMPLETE"
                break
            if in_flight is None:
                for offset in range(workers):
                    slot = slots[(cursor + offset) % workers]
                    if slot.phase not in ("need_hand", "need_action"):
                        continue
                    cursor = (slot.index + 1) % workers
                    if slot.phase == "need_hand":
                        if next_ordinal >= total:
                            raise ProtocolError("Global hand budget exhausted")
                        slot.ordinal = next_ordinal
                        next_ordinal += 1
                        slot.attempted += 1
                        report["play_started"] = True
                        slot.state = None
                        slot.hand_started = time.monotonic()
                        slot.hand_baseline = dict(slot.diagnostics)
                        slot.hand_times = []
                        slot.decision_count = 0
                        journals["hands"].write("request_new_hand", **tags(slot),
                            global_attempt=sum(s.attempted for s in slots))
                        save()  # Durable reservation precedes the mutating POST.
                        operation = slot.client.new_hand
                    else:
                        kind, amount = slot.state.action(slot.action)
                        journals["hands"].write("action_intent", **tags(slot),
                            menu_index=slot.action, action=kind, street_raise_to=amount,
                            observation=asdict(slot.state.view))
                        operation = lambda slot=slot: slot.client.act(slot.action)
                    slot.phase = "http"
                    in_flight = (executor.submit(operation), slot)
                    break
            time.sleep(.005)
    except (KeyboardInterrupt, SystemExit):
        fail("INTERRUPTED")
        raise
    except (ProtocolError, ValueError, RuntimeError, OSError, AssertionError) as exc:
        fail("EVALUATION_ERROR", type(exc).__name__)
    finally:
        cleanup_errors = []
        for slot in slots:
            try:
                censor(slot, "interrupted")
            except Exception as exc:
                cleanup_errors.append(type(exc).__name__)
        # Stop native code and every persistent rollout child, including when
        # a hand or deadline interrupts the parent's ordinary finally block.
        report.update(_shutdown_search_workers(slots))
        # An already issued POST may settle a hand. Never silently discard it or
        # replay it after another search fails. Transport bounds its wait.
        try:
            if in_flight is not None:
                finish_http(*in_flight)
        except Exception as exc:
            cleanup_errors.append(type(exc).__name__)
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
        if not report["workers_stopped"]:
            report["status"] = "INCOMPLETE_WORKER_SHUTDOWN"
        if cleanup_errors:
            report.update(status="EVALUATION_ERROR", cleanup_error_types=cleanup_errors)
        try:
            save()
        finally:
            for journal in journals.values():
                journal.close()
    return report
