"""Bounded numerical and real-position admission checks; never a poker pilot.

64 complete sweeps are a declared deployment threshold, not a convergence claim.
The corrected independent reference checks that threshold on a small fixture;
real P368 positions check full coverage, commitment, latency and contention.
"""
from __future__ import annotations

from copy import deepcopy
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from .flop_search_preflight import _measure
from .search_evaluate import _write_json
from .river_sweep_evaluate import (
    ARMS, DEFAULT_SEED, _initialize, _process_peak_bytes, decision_guard,
    default_configurations, search_factory, validate_configurations)

PREFLIGHT_REVISION = 1
PREFLIGHT_SEED = 2026121901
MEASUREMENT_SLOP_SECONDS = .25
MAX_PREFLIGHT_SECONDS = 1800.
MINIMUM_COMPLETE_SWEEPS = 64


def _fixed_specs():
    rng = np.random.default_rng(PREFLIGHT_SEED)
    specs = []
    for name, street, board in (
        ("turn_unpaired", 2, (4, 21, 38, 47, 9)),
        ("turn_connected", 2, (20, 25, 30, 35, 44)),
        ("turn_paired", 2, (12, 13, 34, 43, 46)),
        ("river", 3, (4, 21, 38, 47, 9)),
    ):
        private = tuple(map(int, rng.permutation([c for c in range(52) if c not in board])[:4]))
        specs.append(dict(name=name, street=street, board=board, private_cards=private))
    return tuple(specs)


POSITIONS = _fixed_specs()


def fixed_position(game, spec):
    state = game.new_initial_state()
    for card in spec["private_cards"]:
        state.apply_native_action(card)
    board = iter(spec["board"])
    while state.is_chance_node() or state.decision_view().street < spec["street"]:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    return state


def _decision_record(game, blueprint, configurations, spec, *, worker_id, phase, arm):
    from .modicum import HAND_INDEX
    state = fixed_position(game, spec)
    view = state.decision_view()
    policy = search_factory(arm, game, blueprint, configurations[arm], PREFLIGHT_SEED)
    # A separate frozen-policy query records the interpretation of the eventual
    # mixed row. It does not warm the candidate's own inference cache.
    prior = dict(blueprint.action_probabilities_from_view(view))
    started, cpu = time.monotonic(), time.process_time()
    try:
        with decision_guard():
            probabilities = policy.action_probabilities_from_view(view, decision_deadline=started + 60.)
        wall, cpu_seconds = time.monotonic() - started, time.process_time() - cpu
        if not probabilities or abs(sum(probabilities.values()) - 1.) > 1e-8:
            raise ValueError("Preflight action probabilities are not normalized")
        for action, value in probabilities.items():
            if (not isinstance(action, (int, np.integer)) or isinstance(action, bool)
                    or not 0 <= action < len(view.legal_mask) or not view.legal_mask[action]
                    or not math.isfinite(value) or value < 0):
                raise ValueError("Preflight policy contains illegal or non-finite action mass")
            if value:
                state.clone().apply_native_action(view.native_actions[action])
        index = HAND_INDEX[tuple(sorted(view.hole_cards))]
        committed = deepcopy(policy.last_rows)
        if committed is not None and set(committed[index]) != set(probabilities):
            raise ValueError("All-hand strategy commitment has different action support")
        for action, value in probabilities.items():
            if committed is not None and abs(committed[index][action] - value) > 1e-10:
                raise ValueError("Actual action differs from the committed strategy")
            assigned = policy.beliefs.likelihood(view, view.native_actions[action])[index]
            if abs(float(assigned) - value) > 1e-10:
                raise ValueError("Range likelihood differs from the deployed action policy")
        if policy.last_rows != committed:
            raise ValueError("Observing committed action likelihood changed the committed strategy")
        diagnostic = policy.diagnostics()
        mixture = (getattr(policy, "last_turn_deployed_mixture", 0.) if arm == "river_sweep" and view.street == 2
                   else diagnostic.get("late_mixture_sum", 0.))
        learned = ({action: (value - (1 - mixture) * prior.get(action, 0.)) / mixture
                    for action, value in probabilities.items()} if mixture > 0 else None)
        return dict(position=spec["name"], street=spec["street"], arm=arm,
            worker_id=worker_id, phase=phase, wall_seconds=wall, cpu_seconds=cpu_seconds,
            diagnostics=diagnostic, solver_diagnostics=deepcopy(getattr(policy, "last_solve_diagnostics", {})),
            probabilities=probabilities, frozen_blueprint_probabilities=prior,
            learned_actual_row=learned, deployed_search_mixture=mixture,
            learned_row_scope="Algebraically reconstructed from the actual committed mixed row and "
                "an independent frozen-blueprint query; small floating-point inference differences may remain.",
            admitted_search_mixture=(getattr(policy, "last_turn_mixture", 0.)
                if arm == "river_sweep" and view.street == 2 else mixture),
            immutable_actual_commit_verified=True, all_hand_commit_available=committed is not None,
            process_peak_rss_bytes=_process_peak_bytes())
    finally:
        policy.close()


def _position_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                     barrier, messages, deadline):
    try:
        os.sched_setaffinity(0, cpus)
        if sorted(os.sched_getaffinity(0)) != list(cpus):
            raise RuntimeError("Preflight CPU affinity was not applied")
        game, blueprint = _initialize(checkpoint, configurations)
        barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        for spec in specs:
            for arm in ARMS:
                if time.monotonic() + 75 >= deadline:
                    raise TimeoutError("Insufficient preflight budget for a complete guarded decision")
                messages.put((worker_id, "active", dict(position=spec["name"], arm=arm,
                    hard_deadline=time.monotonic() + 75.)))
                record = _decision_record(game, blueprint, configurations, spec,
                    worker_id=worker_id, phase=phase, arm=arm)
                record["cpu_affinity"] = list(cpus)
                messages.put((worker_id, "record", record))
                # Publish the failed observation before stopping. Once any
                # required decision cannot qualify, further cases cannot make
                # this fixed preflight pass and only spend the remaining cap.
                diagnostic = record["diagnostics"]
                if (not math.isfinite(record["wall_seconds"])
                        or not 0 <= record["wall_seconds"] <= 60. + MEASUREMENT_SLOP_SECONDS
                        or diagnostic.get("searched_decisions", 0) != 1
                        or diagnostic.get("stop_finalization_time_limit", 0)
                        or (arm == "river_sweep" and spec["street"] == 2
                            and record.get("solver_diagnostics", {}).get("completed_full_sweeps", 0)
                            < MINIMUM_COMPLETE_SWEEPS)):
                    raise RuntimeError(f"{phase}/{spec['name']}/{arm}: fixed-position admission failed; "
                                       "record preserved, no further measurements or retry")
                barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        messages.put((worker_id, "done", None))
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))


def assess_measurements(measurements, config=None):
    """Fail closed on missing/duplicate cases and partial sweeps, never on score."""
    failures, by_phase = [], {}
    expected_phases = {"serial12": 1, "concurrent12": 2}
    specifications = {spec["name"]: spec for spec in POSITIONS}
    if len(measurements) != len(expected_phases):
        failures.append("Exactly serial12 and concurrent12 measurements are required")
    for measurement in measurements:
        phase = measurement["phase"]
        if phase in by_phase or phase not in expected_phases:
            failures.append("Unexpected or duplicate measurement phase: " + phase)
            continue
        by_phase[phase] = measurement["records"]
        workers = expected_phases[phase]
        if measurement.get("threads") != 12 or measurement.get("workers") != workers:
            failures.append(phase + ": matched production layout was not measured")
        if measurement.get("error"):
            failures.append(str(measurement["error"]))
        if measurement.get("workers_stopped") is not True:
            failures.append(phase + ": worker shutdown unverified")
        expected = {(worker, spec["name"], arm) for worker in range(workers) for spec in POSITIONS for arm in ARMS}
        actual = [(r.get("worker_id"), r.get("position"), r.get("arm")) for r in measurement["records"]]
        if set(actual) != expected or len(actual) != len(expected):
            failures.append(phase + ": incomplete or duplicate fixed-position measurements")
        affinity = {}
        for record in measurement["records"]:
            label = phase + "/" + record["position"] + "/" + record["arm"]
            diagnostic = record["diagnostics"]
            spec = specifications.get(record["position"])
            if spec is None or record["street"] != spec["street"]:
                failures.append(label + ": position street does not match the fixed design")
                continue
            allocation = record.get("cpu_affinity", [])
            if len(allocation) != 12 or len(set(allocation)) != 12:
                failures.append(label + ": twelve distinct CPUs were not verified")
            previous = affinity.setdefault(record["worker_id"], set(allocation))
            if previous != set(allocation):
                failures.append(label + ": worker affinity changed")
            wall = record["wall_seconds"]
            if not math.isfinite(wall) or wall < 0 or wall > 60. + MEASUREMENT_SLOP_SECONDS:
                failures.append(label + ": decision did not finish within 60.25 seconds")
            if not record.get("immutable_actual_commit_verified"):
                failures.append(label + ": immutable actual action commitment not verified")
            if diagnostic.get("stop_finalization_time_limit", 0):
                failures.append(label + ": candidate lost during finalization")
            if diagnostic.get("searched_decisions", 0) != 1:
                failures.append(label + ": search was not deployed")
            mixture = record.get("deployed_search_mixture", 0.)
            if not math.isfinite(mixture) or not 0 < mixture <= 1:
                failures.append(label + ": no nonzero deployed search mixture")
            if record["street"] == 2 and record["arm"] == "river_sweep":
                solver = record.get("solver_diagnostics", {})
                sweeps = solver.get("completed_full_sweeps", 0)
                counts = solver.get("turn_board_counts", {})
                if type(sweeps) is not int or sweeps < MINIMUM_COMPLETE_SWEEPS:
                    failures.append(label + ": fewer than 64 complete full sweeps")
                counters = [diagnostic.get("late_completed_iterations")]
                counters += [solver[key] for key in ("iterations", "update_rounds") if key in solver]
                if "river_sweep_turn_update_rounds" in diagnostic:
                    counters.append(diagnostic["river_sweep_turn_update_rounds"])
                if any(value != sweeps for value in counters):
                    failures.append(label + ": policy/backend iteration counters contradict complete sweeps")
                expected_cards = {str(card) for card in range(52) if card not in spec["board"][:4]}
                if (solver.get("turn_distinct_boards") != 48 or len(counts) != 48
                        or {str(card) for card in counts} != expected_cards
                        or any(type(value) is not int or value != sweeps for value in counts.values())):
                    failures.append(label + ": all 48 board counts must equal completed sweeps")
                if solver.get("completed_card_evaluations") != 48 * sweeps:
                    failures.append(label + ": public-card evaluations do not match complete sweeps")
                if solver.get("completed_seat_evaluations") != 96 * sweeps:
                    failures.append(label + ": both seats did not traverse every river in each sweep")
                if diagnostic.get("river_sweep_turn_searched_decisions", 0) != 1:
                    failures.append(label + ": full-sweep turn admission was not deployed")
                expected_mixture = sweeps / (sweeps + 64.)
                if abs(mixture - expected_mixture) > 1e-10:
                    failures.append(label + ": deployed prior weight is not based on full sweep rounds")
        if workers == 2 and len(affinity) == 2:
            values = list(affinity.values())
            if values[0] & values[1]:
                failures.append(phase + ": concurrent CPU allocations overlap")
    comparisons = {}
    for arm in ARMS:
        comparisons[arm] = {}
        for spec in POSITIONS:
            rates = {}
            for phase in expected_phases:
                selected = [r for r in by_phase.get(phase, []) if r["arm"] == arm and r["position"] == spec["name"]]
                rates[phase] = float(np.mean([r["diagnostics"].get("late_completed_iterations", 0)
                    / max(r["wall_seconds"], 1e-9) for r in selected])) if selected else None
            base, concurrent = rates["serial12"], rates["concurrent12"]
            comparisons[arm][spec["name"]] = dict(rounds_per_wall_second=rates,
                concurrent_over_serial=(concurrent / base if base and concurrent is not None else None))
    return dict(status="PASS" if not failures else "FAIL", failures=failures,
        measurement_admission_passed=not failures, resource_comparisons=comparisons,
        interpretation="Full-sweep coverage, nonzero deployment and resource qualification; "
            "64 sweeps are not a convergence or playing-strength guarantee. Contention rates are descriptive.")


def _backend_worker(connection, cpus):
    try:
        os.sched_setaffinity(0, cpus)
        from . import parallel_range_search, river_sweep_range_search
        report = {}
        for name, backend in (("parallel", parallel_range_search), ("river_sweep", river_sweep_range_search)):
            report[name] = dict(metadata=backend.warmup_compiled(), verification=backend.verify_backend())
        connection.send(dict(backends=report))
    except BaseException as exc:
        connection.send(dict(error=f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def _verify_backends(cpus, deadline):
    """Compilation and native reference checks share the enforced preflight cap."""
    context = mp.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_backend_worker, args=(send, cpus[:12]))
    result = {}
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = "1"
        process.start()
        send.close()
        while time.monotonic() < deadline:
            if receive.poll(min(.1, max(0., deadline - time.monotonic()))):
                result = receive.recv()
                break
            if process.exitcode is not None:
                raise RuntimeError(f"Backend reference worker exited unexpectedly ({process.exitcode})")
        else:
            raise TimeoutError("Backend compilation/reference verification exceeded the preflight cap")
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if process.pid is not None:
            process.join(timeout=.5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
        result["workers_stopped"] = process.pid is None or not process.is_alive()
        receive.close()
        send.close()
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return result


def run_preflight(checkpoint, output, *, max_seconds=1800., solver_threads=12,
                  configurations=None, seed=DEFAULT_SEED, alpha=.05):
    from .checkpointing import sha256_file
    if solver_threads != 12 or not math.isfinite(max_seconds) or not 0 < max_seconds <= MAX_PREFLIGHT_SECONDS:
        raise ValueError("Preflight requires 12 threads and a positive budget at most 1,800 seconds")
    started = time.monotonic()
    deadline = started + max_seconds
    # Process termination/kill and final artifact publication consume the cap too.
    work_deadline = deadline - 10.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "engineering_preflight.json"
    if target.exists():
        raise FileExistsError("Preflight already exists; no automatic rerun")
    configurations = validate_configurations(default_configurations() if configurations is None else configurations)
    report = dict(status="FAIL", revision=PREFLIGHT_REVISION, admission_gate_passed=False,
        workers_stopped=True, checkpoint_sha256=sha256_file(checkpoint), seed=PREFLIGHT_SEED,
        scoring_seed=seed, scoring_alpha=alpha, positions=list(POSITIONS),
        configurations=configurations, maximum_seconds=max_seconds, measurements=[],
        fixed_positions_are_not_pilot_hands=True, production_threads=12, concurrent_workers=2,
        decision_seconds=60., measurement_tolerance_seconds=MEASUREMENT_SLOP_SECONDS,
        measurement_tolerance_scope="Scheduling/measurement only; each policy receives an unchanged 60-second deadline.",
        minimum_complete_sweeps=64, public_rivers_per_sweep=48,
        sample_adaptation=False, score_dependent_gate=False,
        qualification_scope="Numerical reference and fixed-position resource/admission checks; "
            "no parameter selection, poker score gate, or convergence/strength claim.")
    try:
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            raise RuntimeError("Production preflight requires verifiable Linux CPU affinity")
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < 24:
            raise RuntimeError("Preflight requires 24 available CPUs for two disjoint 12-thread workers")
        report["available_cpu_affinity"] = cpus
        verification = _verify_backends(cpus, work_deadline)
        report["backend_verification"] = verification
        report["workers_stopped"] &= verification["workers_stopped"]
        if verification.get("error") or not verification["workers_stopped"]:
            raise RuntimeError(verification.get("error") or "Backend verification worker did not stop")
        for arm in ARMS:
            if verification["backends"][arm]["verification"].get("status") != "VERIFIED":
                raise ValueError(arm + " backend failed independent numerical verification")
        reference = verification["backends"]["river_sweep"]["verification"].get("admission_reference", {})
        if (reference.get("status") != "VERIFIED" or reference.get("admission_sweeps") != 64
                or reference.get("cards_per_sweep") != 48 or reference.get("average_delay") != 16):
            raise ValueError("Missing independently corrected 64-sweep admission reference")
        report["admission_reference"] = reference
        _write_json(output / "backend_verification.json", verification)
        for phase, workers in (("serial12", 1), ("concurrent12", 2)):
            measurement = _measure(checkpoint, configurations, threads=12, workers=workers,
                phase=phase, cpus=cpus, deadline=work_deadline, specs=POSITIONS,
                worker_target=_position_worker, seed=PREFLIGHT_SEED)
            report["measurements"].append(measurement)
            report["workers_stopped"] &= measurement["workers_stopped"]
            _write_json(target, report)
            if measurement.get("error") or not measurement["workers_stopped"]:
                raise RuntimeError(measurement.get("error") or "Preflight worker did not stop")
        report.update(assess_measurements(report["measurements"], configurations["river_sweep"]))
        report["admission_gate_passed"] = report["status"] == "PASS"
    except BaseException as exc:
        report.update(status="FAIL", admission_gate_passed=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        if report["elapsed_seconds"] > max_seconds:
            report.update(status="FAIL", admission_gate_passed=False,
                          error="Preflight exceeded its complete wall-clock cap")
        _write_json(target, report)
    return report
