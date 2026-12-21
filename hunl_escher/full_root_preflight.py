"""Correctness qualification of the full live-root menu, with no speed threshold.

The production layout is fixed: two matches, twelve native threads each. These
fixed-position decisions are engineering checks, never excluded pilot hands.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .combined_affinity import allocate_cpu_sets, apply_cpu_set
from .combined_search_preflight import POSITIONS as BASE_POSITIONS
from .combined_search_evaluate import decision_guard, _process_peak_bytes
from .flop_search_preflight import _measure
from .river_sweep_preflight import fixed_position as unraised_position
from .search_evaluate import _write_json
from .full_root_evaluate import ARMS, DEFAULT_SEED, _initialize, default_configurations, search_factory

WORKERS, THREADS = 2, 12
PREFLIGHT_SEED = 2026123101
MAX_PREFLIGHT_SECONDS = 2700.
POSITIONS = (*BASE_POSITIONS, dict(BASE_POSITIONS[0], name="turn_raised_pot",
    opening_action_sequence=("pot", "pot", "check_call", "pot", "check_call")))
EARLY_POSITIONS = tuple(dict(POSITIONS[0], name=name, street=street)
                       for name, street in (("preflop", 0), ("flop", 1)))
EXPIRED_POSITIONS = (BASE_POSITIONS[0], BASE_POSITIONS[-1])
PHASE_SPECS = {"production": (*POSITIONS, *EARLY_POSITIONS), "expired_deadline": EXPIRED_POSITIONS}


def fixed_position(game, spec):
    """Include a deterministic raised pot, not only identically sized limp trees."""
    sequence = spec.get("opening_action_sequence")
    if not sequence:
        return unraised_position(game, spec)
    state = game.new_initial_state()
    for card in spec["private_cards"]:
        state.apply_native_action(int(card))
    board = iter(spec["board"])
    for name in sequence:
        while state.is_chance_node():
            state.apply_native_action(next(board))
        view = state.decision_view()
        action = view.action_menu.index(name)
        if not view.legal_mask[action]:
            raise ValueError("Raised-pot fixture requested an unavailable canonical action")
        state.apply_native_action(view.native_actions[action])
    while state.is_chance_node():
        state.apply_native_action(next(board))
    if state.is_terminal() or state.decision_view().street != spec["street"]:
        raise ValueError("Raised-pot fixture did not reach the prescribed public turn")
    return state


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _backend_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                    barrier, messages, deadline):
    try:
        apply_cpu_set(cpus)
        from . import combined_range_search, full_root_range_search
        backends = {}
        for name, backend in (("combined", combined_range_search), ("full_root", full_root_range_search)):
            backends[name] = dict(verification=backend.verify_backend())
        messages.put((worker_id, "record", dict(backends=backends)))
        messages.put((worker_id, "done", None))
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))


def _decision_record(game, blueprint, configuration, spec, *, worker_id, phase, arm):
    from .modicum import HAND_INDEX, HAND_ARRAY
    from .full_root_search import FullRootSearchConfig, FullRootSearchPolicy
    from .combined_search import CombinedSearchConfig, CombinedSearchPolicy
    base = FullRootSearchPolicy if arm == "full_root" else CombinedSearchPolicy

    class RecordedPolicy(base):
        def _mixed_root_rows(self, solver, priors, iterations):
            rows, weight = super()._mixed_root_rows(solver, priors, iterations)
            learned, actions = solver.root_policy(), tuple(solver.actions)
            expected_indices = set(map(int, np.flatnonzero(~np.isin(HAND_ARRAY, spec["board"][:spec["street"]+2]).any(axis=1))))
            if set(rows) != set(priors) or set(priors) != expected_indices:
                raise AssertionError("All compatible private holdings must retain a deployed row")
            legal = set(np.flatnonzero(view.legal_mask))
            if arm == "full_root" and set(actions) != legal:
                raise AssertionError("Candidate root omitted a distinct legal P368 action")
            for index, prior in priors.items():
                if set(rows[index]) != set(prior) or set(prior) != legal:
                    raise AssertionError("All-hand mixture lost legal blueprint actions")
                expected = {a: (1-weight)*p + weight*(float(learned[index, actions.index(a)])
                            if a in actions else 0.) for a, p in prior.items()}
                total = sum(expected.values())
                for action, value in rows[index].items():
                    if not math.isfinite(value) or abs(value-expected[action]/total) > 1e-10:
                        raise AssertionError("All-hand deployment differs from original mixture formula")
            self.full_rows_verified = True
            self.checked_private_rows = len(priors)
            self.searched_actions = list(map(int, actions))
            self.root_blueprint_mass_omitted = sum(priors[actual_index].get(a, 0.) for a in legal-set(actions))
            return rows, weight

    state = fixed_position(game, spec)
    view = state.decision_view()
    actual_index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    config_type = FullRootSearchConfig if arm == "full_root" else CombinedSearchConfig
    policy = RecordedPolicy(game, blueprint, config_type(**dict(configuration, seed=PREFLIGHT_SEED)))
    prior = dict(blueprint.action_probabilities_from_view(view))
    started, cpu_started = time.monotonic(), time.process_time()
    try:
        with decision_guard():
            probabilities = policy.action_probabilities_from_view(view,
                decision_deadline=started-1. if phase == "expired_deadline" else started+60.)
        wall, cpu = time.monotonic()-started, time.process_time()-cpu_started
        legal = set(map(int, np.flatnonzero(view.legal_mask)))
        if set(probabilities) != legal or abs(sum(probabilities.values())-1.) > 1e-8:
            raise ValueError("Returned policy must cover every legal P368 action and be normalized")
        committed = deepcopy(policy.last_rows)
        for action, value in probabilities.items():
            if not math.isfinite(value) or value < 0:
                raise ValueError("Nonfinite or negative action probability")
            if value:
                state.clone().apply_native_action(view.native_actions[action])
            likelihood = policy.beliefs.likelihood(view, view.native_actions[action])
            if abs(float(likelihood[actual_index])-value) > 1e-10:
                raise ValueError("Actual returned policy differs from its immutable commitment")
            if committed is not None:
                for hand, row in committed.items():
                    if abs(float(likelihood[hand])-row.get(action, 0.)) > 1e-10:
                        raise ValueError("All-hand action likelihood differs from deployed rows")
        if committed is not None and committed[actual_index] != probabilities:
            raise ValueError("Actual hand differs from its all-hand commitment")
        if policy.last_rows != committed:
            raise ValueError("Likelihood observation changed committed rows")
        diagnostics = policy.diagnostics()
        applied = diagnostics.get(f"street_{view.street}_searched", 0) == 1
        fallback = not applied and all(abs(probabilities.get(a, 0.)-prior.get(a, 0.)) < 1e-7 for a in legal)
        if not applied and not fallback:
            raise ValueError("Rejected search must return full P368")
        return dict(position=spec["name"], street=spec["street"], worker_id=worker_id,
            phase=phase, arm=arm, threads=THREADS, wall_seconds=wall, cpu_seconds=cpu,
            effective_cores=cpu/wall, diagnostics=diagnostics,
            solver_diagnostics=deepcopy(policy.last_solve_diagnostics),
            probabilities=probabilities, frozen_blueprint_probabilities=prior,
            search_applied=applied, blueprint_fallback_verified=fallback,
            deployed_search_mixture=diagnostics.get("late_mixture_sum", 0.) if applied else 0.,
            immutable_actual_commit_verified=True, all_hand_commit_available=committed is not None,
            full_hand_mixture_verified=getattr(policy, "full_rows_verified", False),
            compatible_private_rows_verified=getattr(policy, "checked_private_rows", 0),
            legal_root_actions=sorted(legal), searched_root_actions=getattr(policy, "searched_actions", []),
            omitted_root_blueprint_mass=getattr(policy, "root_blueprint_mass_omitted", None),
            position_sha256=_digest(asdict(view)), process_peak_rss_bytes=_process_peak_bytes())
    finally:
        policy.close()


def _position_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                     barrier, messages, deadline):
    try:
        apply_cpu_set(cpus)
        game, blueprint = _initialize(checkpoint, configurations)
        barrier.wait(timeout=max(.01, min(120., deadline-time.monotonic())))
        for spec in specs:
            for arm in ARMS:
                if time.monotonic()+75 >= deadline:
                    raise TimeoutError("Insufficient preflight budget for a guarded decision")
                messages.put((worker_id, "active", dict(position=spec["name"], arm=arm,
                    hard_deadline=time.monotonic()+75.)))
                record = _decision_record(game, blueprint, configurations[arm], spec,
                    worker_id=worker_id, phase=phase, arm=arm)
                record["cpu_affinity"] = list(cpus)
                messages.put((worker_id, "record", record))
                barrier.wait(timeout=max(.01, min(120., deadline-time.monotonic())))
        messages.put((worker_id, "done", None))
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))


def assess_measurements(measurements, allocations):
    """Qualify validity and at least one useful solve per street; never relative speed."""
    failures, paired = [], {}
    phases = {m.get("phase"): m for m in measurements}
    if len(measurements) != len(PHASE_SPECS) or set(phases) != set(PHASE_SPECS):
        failures.append("Exactly production and expired-deadline measurements are required")
    if (len(allocations) != WORKERS or any(len(g) != THREADS or len(set(g)) != THREADS for g in allocations)
            or len({c for group in allocations for c in group}) != WORKERS*THREADS):
        failures.append("Production requires two disjoint twelve-CPU sets")
    applied_streets = {arm: set() for arm in ARMS}
    for phase, specs in PHASE_SPECS.items():
        measurement = phases.get(phase, {})
        if (measurement.get("error") or measurement.get("workers_stopped") is not True
                or measurement.get("workers") != WORKERS or measurement.get("threads") != THREADS):
            failures.append(phase+": worker layout or shutdown invalid")
        lookup = {s["name"]: s for s in specs}
        rows = measurement.get("records", [])
        expected = {(w, s["name"], a) for w in range(WORKERS) for s in specs for a in ARMS}
        actual = [(r.get("worker_id"), r.get("position"), r.get("arm")) for r in rows]
        if len(actual) != len(expected) or set(actual) != expected:
            failures.append(phase+": missing or duplicate fixed-position record")
        for row in rows:
            worker, arm, name = row.get("worker_id"), row.get("arm"), row.get("position")
            label = f"{phase}/{worker}/{name}/{arm}"
            spec = lookup.get(name)
            if spec is None or type(worker) is not int or not 0 <= worker < WORKERS or arm not in ARMS:
                failures.append(label+": invalid identity")
                continue
            street = spec["street"]
            if (row.get("street") != street or row.get("threads") != THREADS
                    or len(allocations) != WORKERS or row.get("cpu_affinity") != allocations[worker]):
                failures.append(label+": changed affinity/configuration")
            wall, cpu = row.get("wall_seconds", math.nan), row.get("cpu_seconds", math.nan)
            if not math.isfinite(wall) or not 0 < wall <= 60.25 or not math.isfinite(cpu) or cpu < 0:
                failures.append(label+": invalid or over-budget decision")
            if row.get("immutable_actual_commit_verified") is not True or not _valid_digest(row.get("position_sha256")):
                failures.append(label+": missing commitment/position proof")
            d, native = row.get("diagnostics", {}), row.get("solver_diagnostics", {})
            applied = row.get("search_applied") is True
            rounds, weight = d.get("late_completed_iterations", 0), row.get("deployed_search_mixture", math.nan)
            if not math.isfinite(rounds) or rounds < 0:
                failures.append(label+": invalid completed work")
                continue
            expected_weight = rounds/(rounds+64.) if applied else 0.
            if not math.isfinite(weight) or abs(weight-expected_weight) > 1e-10:
                failures.append(label+": changed deployment mixture")
            if d.get(f"street_{street}_searched", 0) != int(applied):
                failures.append(label+": contradictory application counter")
            if not applied and row.get("blueprint_fallback_verified") is not True:
                failures.append(label+": fallback differs from P368")
            if any(d.get(key, 0) for key in ("late_stop_nonfinite_update", "late_rejected_nonfinite", "stop_finalization_time_limit")):
                failures.append(label+": numerical or finalization defect")
            if phase == "expired_deadline" or street < 2:
                if applied or rounds or native:
                    failures.append(label+": early/expired-deadline call must retain P368 without solving")
            elif applied:
                applied_streets[arm].add(street)
                if (not row.get("all_hand_commit_available") or not row.get("full_hand_mixture_verified")
                        or row.get("compatible_private_rows_verified") != math.comb(52-len(spec["board"][:street+2]), 2)):
                    failures.append(label+": all compatible holding rows unverified")
                if rounds < 64:
                    failures.append(label+": insufficient completed updates")
                if street == 2:
                    sweeps = native.get("completed_full_sweeps", 0)
                    counts = native.get("turn_board_counts", {})
                    expected_cards = {str(c) for c in range(52) if c not in spec["board"][:4]}
                    if (sweeps != rounds or {str(c) for c in counts} != expected_cards
                            or any(v != rounds for v in counts.values())
                            or native.get("completed_card_evaluations") != 48*rounds
                            or native.get("completed_seat_evaluations") != 96*rounds):
                        failures.append(label+": incomplete sweep entered committed learning")
                if arm == "full_root":
                    if (set(row.get("searched_root_actions", [])) != set(row.get("legal_root_actions", []))
                            or row.get("omitted_root_blueprint_mass") != 0.
                            or native.get("full_root_complete_action_coverage") is not True
                            or native.get("full_root_learning_coverage_valid") is not True
                            or native.get("full_root_completed_update_rounds") != rounds):
                        failures.append(label+": applied search lacks complete legal-root learning")
            paired[phase, worker, name, arm] = row
    for phase, specs in PHASE_SPECS.items():
        for worker in range(WORKERS):
            for spec in specs:
                pair = [paired.get((phase, worker, spec["name"], arm)) for arm in ARMS]
                if all(pair):
                    if pair[0].get("position_sha256") != pair[1].get("position_sha256"):
                        failures.append(f"{phase}/{worker}/{spec['name']}: arm positions differ")
                    if phase == "expired_deadline" or spec["street"] < 2:
                        if pair[0].get("probabilities") != pair[1].get("probabilities"):
                            failures.append(f"{phase}/{worker}/{spec['name']}: unchanged P368 paths differ")
    for arm, streets in applied_streets.items():
        if streets != {2, 3}:
            failures.append(arm+": at least one complete turn and river deployment is required")
    return dict(status="FAIL" if failures else "PASS", admission_gate_passed=not failures,
        selected_layout=None if failures else dict(workers=WORKERS, threads=THREADS), failures=failures,
        throughput_gate_enabled=False, layout_selection_enabled=False, score_dependent_gate=False)


def run_preflight(checkpoint, output, *, max_seconds=MAX_PREFLIGHT_SECONDS):
    from .checkpointing import sha256_file
    if not math.isfinite(max_seconds) or not 10 < max_seconds <= MAX_PREFLIGHT_SECONDS:
        raise ValueError("Preflight budget must exceed 10s and be at most 2700s")
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output/"engineering_preflight.json"
    if target.exists():
        raise FileExistsError("Preflight evidence exists; no automatic rerun")
    configurations = default_configurations()
    report = dict(status="FAIL", admission_gate_passed=False, workers_stopped=True,
        checkpoint_sha256=sha256_file(checkpoint), configurations=configurations,
        selected_layout=None, prespecified_layout=dict(workers=WORKERS, threads=THREADS),
        maximum_seconds=max_seconds, decision_seconds=60., seed=PREFLIGHT_SEED, scoring_seed=DEFAULT_SEED,
        measurements=[], positions=list(POSITIONS), throughput_gate_enabled=False,
        layout_selection_enabled=False, score_dependent_gate=False, fixed_positions_are_not_pilot_hands=True,
        measurement_tolerance_seconds=.25,
        measurement_tolerance_scope="Scheduler measurement tolerance only; policy deadlines remain sixty seconds")
    deadline = started+max_seconds-10.
    try:
        if configurations[ARMS[0]] != configurations[ARMS[1]]:
            raise ValueError("Full-root and Combined configuration values must otherwise be identical")
        allocations = allocate_cpu_sets(WORKERS, THREADS)
        report["cpu_allocations"] = allocations
        backend = _measure(checkpoint, {}, threads=THREADS, workers=1, phase="backend",
            cpus=allocations[0], deadline=deadline, specs=(), worker_target=_backend_worker)
        report["backend_verification"] = backend
        report["workers_stopped"] &= backend.get("workers_stopped") is True
        records = backend.get("records", [])
        if (backend.get("error") or not report["workers_stopped"] or len(records) != 1
                or any(records[0].get("backends", {}).get(arm, {}).get("verification", {}).get("status") != "VERIFIED"
                       for arm in ARMS)):
            raise RuntimeError("Full-root or control numerical/cancellation verification failed")
        _write_json(output/"backend_verification.json", records[0])
        _write_json(target, report)
        for phase, specs in PHASE_SPECS.items():
            measurement = _measure(checkpoint, configurations, threads=THREADS, workers=WORKERS,
                phase=phase, cpus=[c for group in allocations for c in group], deadline=deadline,
                specs=specs, worker_target=_position_worker, seed=PREFLIGHT_SEED)
            report["measurements"].append(measurement)
            report["workers_stopped"] &= measurement.get("workers_stopped") is True
            _write_json(target, report)
            if measurement.get("error") or not report["workers_stopped"]:
                raise RuntimeError(measurement.get("error") or "Qualification workers did not stop")
        report.update(assess_measurements(report["measurements"], allocations))
    except BaseException as exc:
        report.update(status="FAIL", admission_gate_passed=False, selected_layout=None,
                      error=f"{type(exc).__name__}: {exc}")
    finally:
        report["elapsed_seconds"] = time.monotonic()-started
        _write_json(target, report)
    return report


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-seconds", type=float, default=MAX_PREFLIGHT_SECONDS)
    args = parser.parse_args(argv)
    report = run_preflight(args.checkpoint, args.output_dir, max_seconds=args.max_seconds)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
