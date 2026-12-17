"""Bounded fixed-position correctness and stopping diagnostics, never a poker pilot.

Longer-budget controls are comparison references, not exact equilibria or labels
of true playing strength. Their disagreement with early-stopped strategies is
reported without selecting thresholds or gating on poker score.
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
from .adaptive_river_evaluate import (
    ARMS, DEFAULT_SEED, _initialize, _process_peak_bytes, decision_guard,
    default_configurations, search_factory, validate_configurations)

PREFLIGHT_REVISION = 1
PREFLIGHT_SEED = 2026122101
MEASUREMENT_SLOP_SECONDS = .25
MAX_PREFLIGHT_SECONDS = 1800.


def _fixed_specs():
    rng = np.random.default_rng(PREFLIGHT_SEED)
    result = []
    for name, street, board in (
        ("turn_unpaired", 2, (4, 21, 38, 47, 9)),
        ("turn_connected", 2, (20, 25, 30, 35, 44)),
        ("river_unpaired", 3, (4, 21, 38, 47, 9)),
        ("river_paired", 3, (12, 13, 34, 43, 46)),
    ):
        private = tuple(map(int, rng.permutation([c for c in range(52) if c not in board])[:4]))
        result.append(dict(name=name, street=street, board=board, private_cards=private))
    return tuple(result)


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
        if committed is None:
            raise ValueError("Search did not publish an all-hand root strategy")
        if set(committed[index]) != set(probabilities):
            raise ValueError("Actual action support differs from the committed strategy")
        for action, value in probabilities.items():
            if abs(committed[index][action] - value) > 1e-10:
                raise ValueError("Actual action differs from the committed strategy")
            assigned = policy.beliefs.likelihood(view, view.native_actions[action])[index]
            if abs(float(assigned) - value) > 1e-10:
                raise ValueError("Range likelihood differs from the deployed action policy")
        if policy.last_rows != committed:
            raise ValueError("Observing committed action likelihood changed the committed strategy")
        return dict(position=spec["name"], street=spec["street"], arm=arm,
            worker_id=worker_id, phase=phase, wall_seconds=wall, cpu_seconds=cpu_seconds,
            diagnostics=policy.diagnostics(),
            solver_diagnostics=deepcopy(getattr(policy, "last_solve_diagnostics", {})),
            probabilities=probabilities, immutable_actual_commit_verified=True,
            all_hand_commit_available=True, process_peak_rss_bytes=_process_peak_bytes(),
            _published_rows=committed)
    finally:
        policy.close()


def _compare_rows(candidate, control):
    if set(candidate) != set(control):
        raise ValueError("Counterfactual reference has different compatible root holdings")
    differences = []
    for index in candidate:
        first, second = candidate[index], control[index]
        for row in (first, second):
            if (not row or any(not math.isfinite(value) or value < 0 for value in row.values())
                    or abs(sum(row.values()) - 1.) > 1e-8):
                raise ValueError("Counterfactual root contains an invalid probability row")
        differences.append(.5 * sum(abs(first.get(action, 0.) - second.get(action, 0.))
                                   for action in first.keys() | second.keys()))
    return dict(compatible_holdings=len(differences),
        maximum_total_variation=max(differences) if differences else None,
        mean_total_variation=float(np.mean(differences)) if differences else None,
        scope="Fixed-position all-hand deployed policies, same seed and resources; the full-budget "
              "control is a longer-budget reference, not ground truth. This difference is descriptive "
              "and is not a poker-score, threshold-selection or convergence gate.")


def _record_failures(record, label):
    failures = []
    diagnostic = record["diagnostics"]
    wall = record["wall_seconds"]
    if not math.isfinite(wall) or not 0 <= wall <= 60. + MEASUREMENT_SLOP_SECONDS:
        failures.append(label + ": decision did not finish within 60.25 seconds")
    if not record.get("immutable_actual_commit_verified") or not record.get("all_hand_commit_available"):
        failures.append(label + ": immutable all-hand action commitment not verified")
    if diagnostic.get("stop_finalization_time_limit", 0):
        failures.append(label + ": search candidate lost during finalization")
    if diagnostic.get("searched_decisions", 0) != 1:
        failures.append(label + ": search was not deployed")
    if diagnostic.get("late_completed_iterations", 0) < (512 if record["street"] == 2 else 64):
        failures.append(label + ": incomplete minimum solver updates")
    if record["arm"] == "parallel" and diagnostic.get("adaptive_early_stop_deployed", 0):
        failures.append(label + ": full-budget control stopped adaptively")
    return failures


def _position_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                     barrier, messages, deadline):
    try:
        os.sched_setaffinity(0, cpus)
        if sorted(os.sched_getaffinity(0)) != list(cpus):
            raise RuntimeError("Preflight CPU affinity was not applied")
        game, blueprint = _initialize(checkpoint, configurations)
        barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        for spec in specs:
            candidate_rows = None
            for arm in ARMS:
                if time.monotonic() + 75 >= deadline:
                    raise TimeoutError("Insufficient preflight budget for a complete guarded decision")
                messages.put((worker_id, "active", dict(position=spec["name"], arm=arm,
                    hard_deadline=time.monotonic() + 75.)))
                record = _decision_record(game, blueprint, configurations, spec,
                    worker_id=worker_id, phase=phase, arm=arm)
                rows = record.pop("_published_rows")
                if arm == "adaptive_river":
                    candidate_rows = rows
                else:
                    record["adaptive_vs_fullbudget_reference"] = _compare_rows(candidate_rows, rows)
                record["cpu_affinity"] = list(cpus)
                messages.put((worker_id, "record", record))
                failures = _record_failures(record, phase + "/" + spec["name"] + "/" + arm)
                if failures:
                    raise RuntimeError("; ".join(failures) + "; record preserved, no retry")
                barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        messages.put((worker_id, "done", None))
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))


def assess_measurements(measurements, config=None):
    """Require complete fixed-position evidence; never gate on winning or speed."""
    failures, by_phase, references = [], {}, []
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
            failures.extend(_record_failures(record, label))
            if record["arm"] == "parallel":
                reference = record.get("adaptive_vs_fullbudget_reference", {})
                values = [reference.get(key) for key in ("maximum_total_variation", "mean_total_variation")]
                if (not reference.get("compatible_holdings") or any(
                        value is None or not math.isfinite(value) or not 0 <= value <= 1 + 1e-10 for value in values)):
                    failures.append(label + ": missing or invalid longer-budget root comparison")
                else:
                    references.append(dict(phase=phase, worker_id=record["worker_id"],
                        position=record["position"], street=record["street"], **reference))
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
        longer_budget_root_comparisons=references,
        interpretation="Complete fixed-position deadline, commitment and resource qualification. "
            "Longer-budget root differences and contention rates are descriptive; no strength, "
            "equivalence or full-game convergence claim, and no score-dependent gate.")


def verify_incremental_backend():
    """Fixed updates and expired-clock calls leave the live state reproducible."""
    from .game import load_hunl_game
    from .modicum import BlueprintOracle, HANDS
    from .parallel_range_search import ParallelRangeSearch
    from .search_cfr import SearchBudgetExpired
    class Prior:
        def action_probabilities_from_view(self, view):
            legal = [i for i, flag in enumerate(view.legal_mask) if flag]
            weights = np.asarray([7. if i == 1 else 1. for i in legal])
            return dict(zip(legal, weights / weights.sum()))
    reach = np.vstack((np.linspace(.2, 1.2, len(HANDS)), np.linspace(1.3, .3, len(HANDS))))
    maximum, checks = 0., []
    for street in (2, 3):
        spec = next(value for value in POSITIONS if value["street"] == street)
        game = load_hunl_game()
        state = fixed_position(game, spec)
        solvers = []
        try:
            for _ in range(2):
                solvers.append(ParallelRangeSearch(game, state, reach,
                    BlueprintOracle(Prior(), 50000), seed=PREFLIGHT_SEED, max_raises=1,
                    average_delay=2, threads=2, batch_size=1))
            incremental, reference = solvers
            for count in (3, 5, 3):
                incremental.advance(count)
            reference.advance(11)
            if incremental.iterations != reference.iterations or incremental.nodes.keys() != reference.nodes.keys():
                raise AssertionError("Resumed and uninterrupted state identities differ")
            for key in reference.nodes:
                for attribute in ("regrets", "strategy_sum", "default"):
                    first = getattr(incremental.nodes[key], attribute)
                    second = getattr(reference.nodes[key], attribute)
                    maximum = max(maximum, float(np.max(np.abs(first - second))))
                    np.testing.assert_allclose(first, second, atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(incremental.root_policy(), reference.root_policy(), atol=1e-10, rtol=1e-10)
            checks.append(f"street_{street}_resumed_matches_uninterrupted")
            snapshot = {key: (node.regrets.copy(), node.strategy_sum.copy()) for key, node in incremental.nodes.items()}
            rng = deepcopy(incremental.rng.bit_generator.state)
            counts = deepcopy(incremental.board_counts)
            incremental.advance(5, deadline=time.monotonic() - 1.)
            if incremental.iterations != 11 or incremental.rng.bit_generator.state != rng or incremental.board_counts != counts:
                raise AssertionError("Expired update changed iteration, random stream or public coverage")
            for key, (regrets, average) in snapshot.items():
                np.testing.assert_array_equal(incremental.nodes[key].regrets, regrets)
                np.testing.assert_array_equal(incremental.nodes[key].strategy_sum, average)
            checks.append(f"street_{street}_expired_deadline_preserves_completed_updates")
            # Exercise cancellation after the first real native seat traversal,
            # where incomplete staged work is available but must not be learned.
            original = incremental._compiled_walk
            def expire_second_seat(packed, player, *args, **kwargs):
                if player == 1:
                    raise SearchBudgetExpired()
                return original(packed, player, *args, **kwargs)
            incremental._compiled_walk = expire_second_seat
            try:
                incremental.advance(1, deadline=time.monotonic() + 30.)
            finally:
                incremental._compiled_walk = original
            if incremental.iterations != 11 or incremental.rng.bit_generator.state != rng or incremental.board_counts != counts:
                raise AssertionError("Cancelled second seat changed iteration, random stream or public coverage")
            for key, (regrets, average) in snapshot.items():
                np.testing.assert_array_equal(incremental.nodes[key].regrets, regrets)
                np.testing.assert_array_equal(incremental.nodes[key].strategy_sum, average)
            checks.append(f"street_{street}_partial_seat_cancellation_preserves_completed_updates")
        finally:
            for solver in solvers:
                solver.close()
    return dict(status="VERIFIED", checks=checks, absolute_tolerance=1e-10, maximum_absolute_error=maximum)


def _backend_worker(connection, cpus):
    try:
        os.sched_setaffinity(0, cpus)
        from . import parallel_range_search
        connection.send(dict(backend=dict(metadata=parallel_range_search.warmup_compiled(),
            verification=parallel_range_search.verify_backend()),
            incremental_verification=verify_incremental_backend()))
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
        sample_adaptation=False, score_dependent_gate=False,
        qualification_scope="Numerical reference, incremental identity, deadline rollback and fixed-position "
            "resource/admission checks; no parameter selection, score gate or full-game convergence claim.")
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
        if (verification.get("backend", {}).get("verification", {}).get("status") != "VERIFIED"
                or verification.get("incremental_verification", {}).get("status") != "VERIFIED"):
            raise ValueError("Missing compiled or incremental numerical verification")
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
        report.update(assess_measurements(report["measurements"], configurations["adaptive_river"]))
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
