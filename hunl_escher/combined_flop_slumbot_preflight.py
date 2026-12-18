"""Offline qualification of the live combined-plus-balanced-flop Slumbot agent.

The four twelve-CPU teams and their rollout children are exercised before
any HTTP request. Historical late-street speed is descriptive, never a gate.
Fixed positions are engineering checks, not excluded pilot hands.
"""
from __future__ import annotations

from copy import deepcopy
import math
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import signal
import time

import numpy as np

from .balanced_flop_evaluate import _live_group_members
from .balanced_flop_preflight import FLOP_POSITIONS, verify_adapters
from .combined_affinity import allocate_cpu_sets, apply_cpu_set
from .combined_search_preflight import POSITIONS as LATE_POSITIONS
from .combined_slumbot_preflight import assess_measurement as _assess_late_measurement
from .combined_flop_slumbot_config import (
    WORKERS, SOLVER_THREADS, PREFLIGHT_MAX_SECONDS, search_configuration,
    verify_tested_sources)
from .modicum import normalise
from .river_sweep_preflight import fixed_position
from .search_evaluate import _write_json
from .sweep_isolation_evaluate import decision_guard, _process_peak_bytes

POSITIONS = tuple(FLOP_POSITIONS) + tuple(LATE_POSITIONS)
PREFLIGHT_REVISION = 2
ADAPTER_MAX_SECONDS = 300.
MEASUREMENT_SLOP_SECONDS = .25
THREAD_ENVIRONMENT = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def _own_process_group(expected_parent):
    os.setsid()
    # This also closes the race where the controller dies before prctl runs.
    from .balanced_flop_rollouts import _parent_death_guard
    _parent_death_guard(expected_parent)


def _stop_processes(processes):
    """Stop owned roots and every descendant, even before PID registration."""
    groups = {process.pid for process in processes if process.pid is not None}
    for process in processes:
        if process.pid is None:
            continue
        process.join(timeout=.2)
        if process.is_alive():
            process.terminate()
        process.join(timeout=1.)
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if process.is_alive():
            process.kill()
        process.join(timeout=1.)
    deadline = time.monotonic() + 2.
    while _live_group_members(groups) and time.monotonic() < deadline:
        time.sleep(.01)
    return (all(process.pid is None or not process.is_alive() for process in processes)
            and not _live_group_members(groups))


def _set_thread_environment():
    previous = {name: os.environ.get(name) for name in THREAD_ENVIRONMENT}
    for name in THREAD_ENVIRONMENT:
        os.environ[name] = "1"
    return previous


def _restore_thread_environment(previous):
    for name, value in previous.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def _adapter_worker(connection, checkpoint, configuration, cpus, deadline, expected_parent):
    result = {}
    try:
        _own_process_group(expected_parent)
        apply_cpu_set(cpus)
        result = verify_adapters(checkpoint, {"balanced_flop": configuration}, deadline=deadline)
    except BaseException as exc:
        result = dict(error=f"{type(exc).__name__}: {exc}")
    finally:
        try:
            from .balanced_flop_rollouts import shutdown_worker_pools
            result["rollout_cleanup_verified"] = shutdown_worker_pools() is True
        except BaseException as exc:
            result.update(rollout_cleanup_verified=False, error=f"Cleanup failed: {exc}")
        connection.send(result)
        connection.close()


def _verify_adapters(checkpoint, configuration, cpus, deadline):
    context = mp.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_adapter_worker, args=(send, str(checkpoint),
        configuration, cpus, deadline, os.getpid()))
    report, previous = {}, _set_thread_environment()
    try:
        process.start()
        send.close()
        while time.monotonic() < deadline:
            if receive.poll(min(.1, max(0., deadline - time.monotonic()))):
                report = receive.recv()
                break
            if process.exitcode is not None:
                raise RuntimeError(f"Adapter verifier exited unexpectedly ({process.exitcode})")
        else:
            raise TimeoutError("Continuation adapter validation exceeded its bounded allowance")
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        report["workers_stopped"] = _stop_processes([process])
        receive.close()
        send.close()
        _restore_thread_environment(previous)
    return report


def _decision_record(agent, spec, *, worker_id):
    """Exercise the actual Slumbot choose/deadline/action-sampling adapter."""
    from .game import load_hunl_game
    from .modicum import HAND_INDEX
    state = fixed_position(load_hunl_game(agent.action_menu), spec)
    view = state.decision_view()
    policy = agent.policy
    # Match BlueprintOracle's normalized policy, not raw float32 softmax mass.
    prior = normalise(policy.blueprint.action_probabilities_from_view(view))
    probabilities, timings = {}, []
    original = policy.action_probabilities_from_view
    callback = agent.on_decision

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        probabilities.update(result)
        return result

    policy.action_probabilities_from_view = capture
    agent.on_decision = timings.append
    started, cpu = time.monotonic(), time.process_time()
    try:
        with decision_guard():
            action = agent.choose(view)
        wall, cpu_seconds = time.monotonic() - started, time.process_time() - cpu
    finally:
        policy.action_probabilities_from_view = original
        agent.on_decision = callback
    if not probabilities or abs(sum(probabilities.values()) - 1.) > 1e-8:
        raise ValueError("Live adapter returned a non-normalized policy")
    for index, value in probabilities.items():
        if (not isinstance(index, (int, np.integer)) or isinstance(index, bool)
                or not 0 <= index < len(view.legal_mask) or not view.legal_mask[index]
                or not math.isfinite(value) or value < 0):
            raise ValueError("Live adapter returned illegal or nonfinite action mass")
        if value:
            state.clone().apply_native_action(view.native_actions[index])
    if action not in probabilities or probabilities[action] <= 0:
        raise ValueError("Live adapter sampled an unsupported action")
    holding = HAND_INDEX[tuple(sorted(view.hole_cards))]
    committed = deepcopy(policy.last_rows)
    if committed is not None and set(committed[holding]) != set(probabilities):
        raise ValueError("Actual and committed policies have different action support")
    for index, value in probabilities.items():
        if committed is not None and abs(committed[holding][index] - value) > 1e-10:
            raise ValueError("Actual action differs from the committed policy")
        likelihood = policy.beliefs.likelihood(view, view.native_actions[index])[holding]
        if abs(float(likelihood) - value) > 1e-10:
            raise ValueError("Range likelihood differs from the played policy")
    if policy.last_rows != committed:
        raise ValueError("Range query mutated the committed strategy")
    if len(timings) != 1 or timings[0].get("outcome") != "returned" or timings[0].get("over_limit"):
        raise ValueError("Live adapter did not report one safely returned decision")
    diagnostic = policy.diagnostics()
    mixture = (policy.last_turn_deployed_mixture if view.street == 2 else
        diagnostic.get("flop_mixture_sum" if view.street == 1 else "late_mixture_sum", 0.))
    return dict(position=spec["name"], street=spec["street"], worker_id=worker_id,
        arm="balanced_flop", search_seed=policy.config.seed,
        wall_seconds=wall, cpu_seconds=cpu_seconds, diagnostics=diagnostic,
        solver_diagnostics=deepcopy(getattr(policy, "last_solve_diagnostics", {})),
        branch_certificate=deepcopy(getattr(policy, "last_flop_certificate", None)),
        probabilities=probabilities, frozen_blueprint_probabilities=prior,
        selected_action=action, live_adapter_verified=True, decision_timing=timings[0],
        deployed_search_mixture=mixture, immutable_actual_commit_verified=True,
        normalized_legal_policy_verified=True, process_peak_rss_bytes=_process_peak_bytes())


def _position_worker(checkpoint, configuration, specs, cpus, worker_id,
                     barrier, messages, deadline, expected_parent):
    cleanup = False
    agent = None
    try:
        _own_process_group(expected_parent)
        apply_cpu_set(cpus)
        import torch
        from .balanced_flop_rollouts import get_worker_pool
        from .combined_flop_slumbot_policy import CombinedBalancedFlopSearchAgent
        from .combined_range_search import warmup_compiled as warmup_combined
        from .flop_solver import warmup_compiled as warmup_flop
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        warmup_combined()
        warmup_flop()
        for spec in specs:
            if time.monotonic() + 75. >= deadline:
                raise TimeoutError("Insufficient qualification budget for a guarded decision")
            agent = CombinedBalancedFlopSearchAgent(checkpoint=checkpoint, deadline=deadline)
            # No fixture-specific search seed or configuration may replace the
            # one frozen in the production adapter.
            from dataclasses import asdict
            if asdict(agent.policy.config) != configuration:
                raise ValueError("Qualification agent differs from live search configuration")
            pool = get_worker_pool(configuration["parallel_rollout_workers"],
                action_menu=agent.action_menu, deadline=deadline,
                feature_encoder_metadata=agent.policy.blueprint.feature_encoder.metadata())
            messages.put((worker_id, "children", list(pool.worker_pids)))
            barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
            messages.put((worker_id, "active", dict(position=spec["name"],
                hard_deadline=time.monotonic() + 75.)))
            record = _decision_record(agent, spec, worker_id=worker_id)
            record["cpu_affinity"] = list(cpus)
            messages.put((worker_id, "record", record))
            agent.close()
            agent = None
        barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))
    finally:
        try:
            if agent is not None:
                agent.close()
            from .balanced_flop_rollouts import shutdown_worker_pools
            cleanup = shutdown_worker_pools() is True
        except BaseException as exc:
            messages.put((worker_id, "error", f"Rollout shutdown failed: {exc}"))
        messages.put((worker_id, "done", dict(rollout_workers_stopped=cleanup)))


def _measure(checkpoint, configuration, cpu_sets, deadline, *, worker_target=_position_worker):
    context = mp.get_context("spawn")
    messages, barrier = context.Queue(), context.Barrier(WORKERS)
    processes, records, active, done, children = [], [], {}, {}, set()
    error, previous = None, _set_thread_environment()
    try:
        for worker, cpus in enumerate(cpu_sets):
            process = context.Process(target=worker_target, args=(str(checkpoint),
                configuration, POSITIONS, cpus, worker, barrier, messages, deadline, os.getpid()))
            process.start()
            processes.append(process)
        while len(done) < WORKERS:
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError("Qualification exhausted its bounded allowance")
            if any(now >= row["hard_deadline"] for row in active.values()):
                raise TimeoutError("Qualification decision exceeded its 75-second guard")
            try:
                worker, event, value = messages.get(timeout=min(.1, deadline - now))
            except Empty:
                for worker, process in enumerate(processes):
                    if process.exitcode is not None and worker not in done:
                        raise RuntimeError(f"Qualification worker {worker} exited ({process.exitcode})")
                continue
            if event == "error":
                raise RuntimeError(f"Qualification worker {worker}: {value}")
            if event == "children":
                children.update(map(int, value))
            elif event == "active":
                active[worker] = value
            elif event == "record":
                active.pop(worker, None)
                records.append(value)
            elif event == "done":
                active.pop(worker, None)
                done[worker] = value
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        stopped = _stop_processes(processes)
        _restore_thread_environment(previous)
        messages.close()
        messages.cancel_join_thread()
    return dict(records=records, workers=WORKERS, threads=SOLVER_THREADS,
        workers_stopped=stopped, rollout_cleanup_verified=stopped and len(done) == WORKERS
            and all(row.get("rollout_workers_stopped") is True for row in done.values()),
        rollout_child_pids=sorted(children), error=error)


def _blueprint_rows_match(reference, actual):
    """Normalize only reference mass and canonicalize saved JSON action keys."""
    if not isinstance(reference, dict) or not isinstance(actual, dict) or not actual:
        return False
    try:
        expected = normalise(reference)
        played = {int(action): float(value) for action, value in actual.items()}
        played_mass = math.fsum(played.values())
    except (TypeError, ValueError, OverflowError):
        return False
    if (len(expected) != len(reference) or len(played) != len(actual)
            or set(expected) != set(played)
            or any(not math.isfinite(value) or value < 0 for value in played.values())):
        return False
    return (abs(played_mass - 1.) <= 1e-8
            and all(abs(played[action] - value) <= 1e-8 for action, value in expected.items()))


def assess_measurement(measurement, cpu_sets, configuration=None):
    config = search_configuration() if configuration is None else configuration
    records = measurement.get("records", [])
    late = dict(measurement, records=[dict(row, arm="combined") for row in records if row.get("street") != 1])
    result = _assess_late_measurement(late, cpu_sets)
    failures = result["failures"]
    if measurement.get("rollout_cleanup_verified") is not True:
        failures.append("Rollout-descendant cleanup was not verified")
    expected = {(worker, spec["name"]) for worker in range(WORKERS) for spec in POSITIONS}
    actual = [(row.get("worker_id"), row.get("position")) for row in records]
    if set(actual) != expected or len(actual) != len(expected):
        failures.append("Incomplete or duplicate combined/flop qualification cases")
    by_name = {spec["name"]: spec for spec in POSITIONS}
    accepted = {str(worker): 0 for worker in range(WORKERS)}
    parallel_work = set()
    for row in records:
        name, worker = str(row.get("position")), row.get("worker_id")
        spec = by_name.get(name)
        if (spec is None or type(worker) is not int or not 0 <= worker < WORKERS
                or row.get("arm") != "balanced_flop" or row.get("street") != spec["street"]):
            failures.append(name + ": wrong qualification identity")
            continue
        if row.get("search_seed") != config["seed"]:
            failures.append(name + ": search seed differs from live agent")
        if not row.get("live_adapter_verified") or not row.get("normalized_legal_policy_verified"):
            failures.append(name + ": live action adapter was not verified")
        if row.get("street") != 1:
            continue
        d = row.get("diagnostics", {})
        wall, cpu = row.get("wall_seconds", math.nan), row.get("cpu_seconds", math.nan)
        if (not math.isfinite(wall) or not 0 < wall <= 60. + MEASUREMENT_SLOP_SECONDS
                or not math.isfinite(cpu) or cpu < 0):
            failures.append(name + ": invalid flop decision timing")
        if row.get("cpu_affinity") != cpu_sets[worker]:
            failures.append(name + ": incorrect flop CPU affinity")
        if not row.get("immutable_actual_commit_verified"):
            failures.append(name + ": immutable flop action commitment unverified")
        mixture = row.get("deployed_search_mixture", math.nan)
        if not math.isfinite(mixture) or not 0 <= mixture <= 1:
            failures.append(name + ": invalid flop mixture")
        if d.get("stop_finalization_time_limit", 0) or d.get("flop_backend_pending_minibatch", 0):
            failures.append(name + ": lost finalization or incomplete flop minibatch")
        searched, fallback = d.get("flop_searched_decisions", 0), d.get("flop_fallback_decisions", 0)
        if searched not in (0, 1) or fallback not in (0, 1) or searched + fallback != 1:
            failures.append(name + ": invalid flop decision disposition")
        if searched == 1:
            accepted[str(worker)] += 1
            for key, minimum in (("flop_actual_bucket_updates", config["early_min_updates"]),
                    ("flop_completed_batches", config["early_min_updates"]),
                    ("flop_branch_coverage_min_sum", config["flop_branch_min_coverage"]),
                    ("flop_actual_bucket_ess", config["flop_branch_min_ess"]),
                    ("flop_stability_checks", config["flop_stability_window"] + 1)):
                value = d.get(key, math.nan)
                if not math.isfinite(value) or value < minimum:
                    failures.append(name + ": " + key + " below acceptance threshold")
            certificate = row.get("branch_certificate") or {}
            if certificate.get("support_passed") is not True or certificate.get("stability_passed") is not True:
                failures.append(name + ": flop branch/stability certificate failed")
            tv = d.get("flop_stability_tv_max_sum", math.inf)
            if not math.isfinite(tv) or tv > config["flop_stability_tolerance"] or mixture <= 0:
                failures.append(name + ": stable supported flop strategy was not deployed")
        elif mixture != 0:
            failures.append(name + ": rejected flop strategy was deployed")
        else:
            prior, actual = row.get("frozen_blueprint_probabilities", {}), row.get("probabilities", {})
            if not _blueprint_rows_match(prior, actual):
                failures.append(name + ": flop fallback differs from P368")
        if (d.get("flop_rollout_peak_active_workers", 0) >= 2
                and d.get("flop_rollout_worker_tasks", 0) >= 2
                and d.get("flop_rollout_worker_cpu_seconds", 0.) > 0):
            parallel_work.add(worker)
    for worker in range(WORKERS):
        if accepted[str(worker)] < 1:
            failures.append(f"worker{worker}: all three fixed flop cases fell back")
        if worker not in parallel_work:
            failures.append(f"worker{worker}: genuine parallel rollout work unverified")
    result.update(status="FAIL" if failures else "PASS", admission_gate_passed=not failures,
        accepted_fixed_flops_by_worker=accepted, throughput_gate_enabled=False,
        reference_rate_comparison="historical_combined_late_street_diagnostic_only",
        balanced_flop_historical_rate_reference=None)
    return result


def run_preflight(checkpoint, output, *, max_seconds=PREFLIGHT_MAX_SECONDS):
    from .checkpointing import sha256_file
    if not math.isfinite(max_seconds) or not 10 < max_seconds <= PREFLIGHT_MAX_SECONDS:
        raise ValueError("Qualification requires more than 10s and at most 1200s")
    started, output = time.monotonic(), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "preflight.json"
    if target.exists():
        raise FileExistsError("Qualification exists; no automatic retry")
    config = search_configuration()
    report = dict(status="FAIL", admission_gate_passed=False, workers_stopped=True,
        rollout_cleanup_verified=False, revision=PREFLIGHT_REVISION,
        checkpoint_sha256=sha256_file(checkpoint), search_configuration=config,
        positions=list(POSITIONS), workers=WORKERS, threads=SOLVER_THREADS,
        max_seconds=max_seconds, search_seed=config["seed"], score_dependent_gate=False,
        throughput_gate_enabled=False, fixed_positions_are_not_pilot_hands=True,
        interpretation="The live candidate must deploy supported flop and full-sweep late search under four-way load, with immutable action commitments and inclusive decision deadlines. Fixed checks establish implementation integrity, not poker strength. No API calls or historical speed gate.")
    try:
        report["source_verification"] = verify_tested_sources()
        report["cpu_sets"] = cpu_sets = allocate_cpu_sets(WORKERS, SOLVER_THREADS)
        deadline = started + max_seconds - 10.
        adapters = _verify_adapters(checkpoint, config, cpu_sets[0],
            min(deadline, time.monotonic() + ADAPTER_MAX_SECONDS))
        report["adapter_validation"] = adapters
        report["workers_stopped"] = adapters.get("workers_stopped") is True
        if (adapters.get("error") or adapters.get("status") != "VERIFIED"
                or not report["workers_stopped"] or adapters.get("rollout_cleanup_verified") is not True):
            raise RuntimeError("Continuation adapter verification or descendant shutdown failed")
        measurement = _measure(checkpoint, config, cpu_sets, deadline)
        report["measurement"] = measurement
        report["workers_stopped"] &= measurement.get("workers_stopped") is True
        report["rollout_cleanup_verified"] = measurement.get("rollout_cleanup_verified") is True
        report.update(assess_measurement(measurement, cpu_sets, config))
    except BaseException as exc:
        report.update(status="FAIL", admission_gate_passed=False,
            error=f"{type(exc).__name__}: {exc}")
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        _write_json(target, report)
    return report
