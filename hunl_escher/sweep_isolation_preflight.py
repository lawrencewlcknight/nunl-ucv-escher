"""Qualify matched sampled/swept resident agents before twelve hours of play.

Run two fully occupied 24-vCPU layouts on identical fixed P368 positions.
Choose three eight-thread matches only if every position/arm retains at least
90% of the complete update rate of two twelve-thread matches. Otherwise use
the qualified twelve-thread layout. This is resource selection, not poker play.
"""
from __future__ import annotations

from copy import deepcopy
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from .combined_affinity import allocate_cpu_sets
from .flop_search_preflight import _measure
from .river_sweep_preflight import fixed_position
from .search_evaluate import _write_json
from .sweep_isolation_evaluate import (ARMS, DEFAULT_SEED, _initialize,
    _process_peak_bytes, decision_guard, default_configurations, search_factory)

PREFLIGHT_REVISION = 1
PREFLIGHT_SEED = 2026122301
MAX_PREFLIGHT_SECONDS = 2700.
MEASUREMENT_SLOP_SECONDS = .25
MINIMUM_COMPLETE_SWEEPS = 64
MINIMUM_RATE_RETENTION = .90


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
        mixture = (getattr(policy, "last_turn_deployed_mixture", 0.) if arm in ARMS and view.street == 2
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
                if arm in ARMS and view.street == 2 else mixture),
            immutable_actual_commit_verified=True, all_hand_commit_available=committed is not None,
            process_peak_rss_bytes=_process_peak_bytes())
    finally:
        policy.close()



def _position_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                     barrier, messages, deadline):
    try:
        from .combined_affinity import apply_cpu_set
        apply_cpu_set(cpus)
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
                # Keep paired resource measurements synchronized, including
                # a clean fallback; assess coverage after all cases exist.
                barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        messages.put((worker_id, "done", None))
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))


def _assess_layout(measurement, workers, threads):
    unsafe, insufficient = [], []
    records = measurement.get("records", [])
    label = measurement.get("phase", "unknown")
    if measurement.get("workers") != workers or measurement.get("threads") != threads:
        unsafe.append(label + ": wrong layout")
    if measurement.get("error"):
        unsafe.append(str(measurement["error"]))
    if measurement.get("workers_stopped") is not True:
        unsafe.append(label + ": worker shutdown unverified")
    expected = {(w, s["name"], arm) for w in range(workers) for s in POSITIONS for arm in ARMS}
    actual = [(r.get("worker_id"), r.get("position"), r.get("arm")) for r in records]
    if set(actual) != expected or len(actual) != len(expected):
        unsafe.append(label + ": incomplete or duplicate measurement cases")
    specs = {s["name"]: s for s in POSITIONS}
    affinities = {}
    for r in records:
        name = label + "/" + str(r.get("position")) + "/" + str(r.get("arm"))
        spec = specs.get(r.get("position"))
        if spec is None or spec["street"] != r.get("street"):
            unsafe.append(name + ": invalid position")
            continue
        allocation = r.get("cpu_affinity", [])
        if len(allocation) != threads or len(set(allocation)) != threads:
            unsafe.append(name + ": incorrect affinity")
        previous = affinities.setdefault(r["worker_id"], set(allocation))
        if previous != set(allocation):
            unsafe.append(name + ": changed affinity")
        wall = r.get("wall_seconds", float("nan"))
        if not math.isfinite(wall) or not 0 < wall <= 60. + MEASUREMENT_SLOP_SECONDS:
            unsafe.append(name + ": invalid or over-budget latency")
        if not r.get("immutable_actual_commit_verified"):
            unsafe.append(name + ": played policy and immutable range commitment differ")
        d = r.get("diagnostics", {})
        if d.get("stop_finalization_time_limit", 0):
            insufficient.append(name + ": finalization lost a candidate")
        if d.get("late_stop_nonfinite_update", 0) or d.get("late_rejected_nonfinite", 0):
            unsafe.append(name + ": nonfinite solver state")
        mixture = r.get("deployed_search_mixture", 0.)
        if not math.isfinite(mixture) or not 0 <= mixture <= 1:
            unsafe.append(name + ": invalid policy mixture")
        if d.get("searched_decisions", 0) != 1 or mixture <= 0:
            insufficient.append(name + ": search not deployed")
        rounds = d.get("late_completed_iterations", 0)
        if not isinstance(rounds, (int, float)) or not math.isfinite(rounds) or rounds <= 0:
            insufficient.append(name + ": no complete learning rounds")
        if r["street"] == 2 and r["arm"] == "sweep":
            solver = r.get("solver_diagnostics", {})
            sweeps = solver.get("completed_full_sweeps", 0)
            if type(sweeps) is not int or sweeps < MINIMUM_COMPLETE_SWEEPS:
                insufficient.append(name + ": fewer than 64 complete sweeps")
            if sweeps != rounds:
                unsafe.append(name + ": contradictory sweep/iteration counters")
            expected_cards = {str(c) for c in range(52) if c not in spec["board"][:4]}
            counts = solver.get("turn_board_counts", {})
            if ({str(c) for c in counts} != expected_cards
                    or solver.get("turn_distinct_boards") != (48 if sweeps else 0)
                    or any(type(v) is not int or v != sweeps for v in counts.values())
                    or solver.get("completed_card_evaluations", 0) != 48 * sweeps
                    or solver.get("completed_seat_evaluations", 0) != 96 * sweeps):
                unsafe.append(name + ": incomplete sweep was counted as learning")
        if r["street"] == 2 and r["arm"] == "sampled":
            solver = r.get("solver_diagnostics", {})
            counts = solver.get("turn_board_counts", {})
            expected_cards = {str(c) for c in range(52) if c not in spec["board"][:4]}
            if (rounds < 64 or {str(c) for c in counts} != expected_cards
                    or any(type(v) is not int or v < 4 for v in counts.values())):
                insufficient.append(name + ": sampled coverage/admission not satisfied")
            if (sum(counts.values()) != rounds
                    or solver.get("completed_card_evaluations") != rounds
                    or solver.get("completed_seat_evaluations") != 2 * rounds
                    or solver.get("completed_full_sweeps") != 0):
                unsafe.append(name + ": sampled card counters do not match committed rounds")
        if mixture > 0 and abs(mixture - rounds / (rounds + 64.)) > 1e-10:
            unsafe.append(name + ": mixture does not count complete CFR rounds")
    allocations = list(affinities.values())
    if any(a & b for i, a in enumerate(allocations) for b in allocations[i+1:]):
        unsafe.append(label + ": overlapping CPU allocations")
    return dict(unsafe=unsafe, insufficient=insufficient,
                qualified=not unsafe and not insufficient)


def assess_measurements(measurements):
    layouts = {m.get("phase"): m for m in measurements}
    if len(layouts) != 2 or set(layouts) != {"concurrent12", "concurrent8"} or len(measurements) != 2:
        return dict(status="FAIL", admission_gate_passed=False, selected_layout=None,
                    failures=["Exactly the two declared simultaneous-load layouts are required"])
    baseline = _assess_layout(layouts["concurrent12"], 2, 12)
    preferred = _assess_layout(layouts["concurrent8"], 3, 8)
    ratios = {}
    for arm in ARMS:
        ratios[arm] = {}
        for spec in POSITIONS:
            rates = {}
            for name, measurement in layouts.items():
                rows = [r for r in measurement.get("records", [])
                        if r.get("arm") == arm and r.get("position") == spec["name"]]
                rates[name] = float(np.mean([r["diagnostics"].get("late_completed_iterations", 0)
                    / max(r["wall_seconds"], 1e-9) for r in rows])) if rows else 0.
            old, new = rates["concurrent12"], rates["concurrent8"]
            ratio = new / old if old > 0 else None
            ratios[arm][spec["name"]] = dict(rates=rates, eight_over_twelve=ratio)
            if ratio is None or not math.isfinite(ratio) or ratio < MINIMUM_RATE_RETENTION:
                preferred["insufficient"].append(arm + "/" + spec["name"] + ": update retention below 90%")
    # A numerical/commitment failure in either layout fails the experiment.
    # Only clean loss of work rate/coverage permits the declared 2x12 fallback.
    failures = baseline["unsafe"] + baseline["insufficient"] + preferred["unsafe"]
    selected = None if failures else (dict(workers=2, threads=12) if preferred["insufficient"]
                                     else dict(workers=3, threads=8))
    return dict(status="FAIL" if failures else "PASS", admission_gate_passed=not failures,
        selected_layout=selected, failures=failures, layout_assessments=dict(
            concurrent12=baseline, concurrent8=preferred), resource_comparisons=ratios,
        minimum_rate_retention=MINIMUM_RATE_RETENTION,
        selection_rationale=("Unsafe or unqualified baseline; no scoring" if failures else
            "Three eight-thread matches retain at least 90% of useful work in every fixed case" if selected["workers"] == 3 else
            "Use the qualified two-match twelve-thread layout; eight-thread coverage or retention is insufficient"),
        interpretation="Fixed-position engineering selection only, not a convergence or playing-strength guarantee.")


def _backend_worker(connection, cpus):
    try:
        from .combined_affinity import apply_cpu_set
        apply_cpu_set(cpus)
        from . import combined_range_search as backend
        report = {
            "sampled": dict(metadata=backend.warmup_compiled(batch_size=1),
                            verification=backend.verify_sampled_backend()),
            "sweep": dict(metadata=backend.warmup_compiled(),
                          verification=backend.verify_backend()),
        }
        connection.send(dict(backends=report))
    except BaseException as exc:
        connection.send(dict(error=f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def _verify_backends(cpus, deadline):
    context = mp.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_backend_worker, args=(send, cpus[:12]))
    result = {}
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    old = {name: os.environ.get(name) for name in names}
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
                raise RuntimeError(f"Backend worker exited unexpectedly ({process.exitcode})")
        else:
            raise TimeoutError("Backend verification exceeded the bounded preflight")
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
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return result


def run_preflight(checkpoint, output, *, max_seconds=MAX_PREFLIGHT_SECONDS):
    from .checkpointing import sha256_file
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= MAX_PREFLIGHT_SECONDS:
        raise ValueError("Preflight budget must be positive and at most 2700 seconds")
    started = time.monotonic()
    deadline = started + max_seconds - 10.  # shutdown and report publication reserve
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "engineering_preflight.json"
    if target.exists():
        raise FileExistsError("Preflight exists; no automatic rerun")
    report = dict(status="FAIL", admission_gate_passed=False, revision=PREFLIGHT_REVISION,
        workers_stopped=True, checkpoint_sha256=sha256_file(checkpoint),
        seed=PREFLIGHT_SEED, scoring_seed=DEFAULT_SEED, positions=list(POSITIONS),
        maximum_seconds=max_seconds, measurements=[], fixed_positions_are_not_pilot_hands=True,
        score_dependent_gate=False, decision_seconds=60., minimum_complete_sweeps=64, common_minimum_turn_rounds=64,
        minimum_rate_retention=MINIMUM_RATE_RETENTION, selected_layout=None,
        measurement_tolerance_seconds=MEASUREMENT_SLOP_SECONDS,
        measurement_tolerance_scope="Scheduler/measurement tolerance only; all policies have a strict 60-second deadline.")
    try:
        allocations = {threads: allocate_cpu_sets(workers, threads)
                       for workers, threads in ((2, 12), (3, 8))}
        report["cpu_allocations"] = allocations
        backend = _verify_backends([cpu for group in allocations[12] for cpu in group], deadline)
        report["backend_verification"] = backend
        report["workers_stopped"] &= backend.get("workers_stopped") is True
        if backend.get("error") or not report["workers_stopped"]:
            raise RuntimeError(backend.get("error", "Backend workers did not stop"))
        if any(backend.get("backends", {}).get(name, {}).get("verification", {}).get("status") != "VERIFIED"
               for name in ARMS):
            raise RuntimeError("Numerical reference verification failed")
        _write_json(output / "backend_verification.json", dict(status="VERIFIED", **backend))
        for workers, threads in ((2, 12), (3, 8)):
            config = default_configurations(threads=threads)
            measurement = _measure(checkpoint, config, threads=threads, workers=workers,
                phase=f"concurrent{threads}", cpus=[c for group in allocations[threads] for c in group],
                deadline=deadline, specs=POSITIONS, worker_target=_position_worker, seed=PREFLIGHT_SEED)
            report["measurements"].append(measurement)
            report["workers_stopped"] &= measurement.get("workers_stopped") is True
            _write_json(target, report)
            if measurement.get("error") or not report["workers_stopped"]:
                raise RuntimeError(measurement.get("error", "Measurement workers did not stop"))
        report.update(assess_measurements(report["measurements"]))
        if report["admission_gate_passed"]:
            report["configurations"] = default_configurations(threads=report["selected_layout"]["threads"])
    except BaseException as exc:
        report.update(status="FAIL", admission_gate_passed=False, selected_layout=None,
                      error=f"{type(exc).__name__}: {exc}")
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        _write_json(target, report)
    return report
