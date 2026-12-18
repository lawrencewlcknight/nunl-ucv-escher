"""Check four-way search correctness and record throughput without a speed gate."""
from __future__ import annotations

import math
from pathlib import Path
import statistics
import time

from .combined_affinity import allocate_cpu_sets, apply_cpu_set
from .combined_search_evaluate import _initialize
from .combined_search_preflight import POSITIONS, PREFLIGHT_SEED, _decision_record
from .combined_slumbot_config import (WORKERS, SOLVER_THREADS, PREFLIGHT_MAX_SECONDS,
    REFERENCE_POSITION_RATES, THROUGHPUT_GATE_ENABLED, REFERENCE_PREFLIGHT_SHA256,
    search_configuration, verify_tested_sources)
from .flop_search_preflight import _measure
from .search_evaluate import _write_json


def _position_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                     barrier, messages, deadline):
    """All four workers start each identical fixed position simultaneously."""
    try:
        apply_cpu_set(cpus)
        game, blueprint = _initialize(checkpoint, configurations)
        barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        for spec in specs:
            if time.monotonic() + 75 >= deadline:
                raise TimeoutError("Insufficient qualification budget for a guarded decision")
            messages.put((worker_id, "active", dict(position=spec["name"],
                hard_deadline=time.monotonic() + 75.)))
            record = _decision_record(game, blueprint, configurations, spec,
                worker_id=worker_id, phase=phase, arm="combined")
            record["cpu_affinity"] = list(cpus)
            messages.put((worker_id, "record", record))
            barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        messages.put((worker_id, "done", None))
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))


def assess_measurement(measurement, cpu_sets):
    failures, comparisons = [], {}
    records = measurement.get("records", [])
    if measurement.get("workers_stopped") is not True or measurement.get("error"):
        failures.append("Measurement failed or worker shutdown was not verified")
    if measurement.get("workers") != WORKERS or measurement.get("threads") != SOLVER_THREADS:
        failures.append("Wrong qualification layout")
    expected = {(worker, spec["name"]) for worker in range(WORKERS) for spec in POSITIONS}
    actual = [(r.get("worker_id"), r.get("position")) for r in records]
    if set(actual) != expected or len(actual) != len(expected):
        failures.append("Incomplete or duplicate qualification cases")
    if (len(cpu_sets) != WORKERS or any(len(set(c)) != SOLVER_THREADS for c in cpu_sets)
            or len(set(cpu for cpus in cpu_sets for cpu in cpus)) != WORKERS * SOLVER_THREADS):
        failures.append("CPU allocations overlap or have incorrect size")
    specs = {s["name"]: s for s in POSITIONS}
    for record in records:
        name = str(record.get("position"))
        spec, worker = specs.get(name), record.get("worker_id")
        if (spec is None or type(worker) is not int or not 0 <= worker < WORKERS
                or record.get("street") != spec["street"] or record.get("arm") != "combined"):
            failures.append(name + ": wrong measurement identity")
            continue
        if record.get("cpu_affinity") != cpu_sets[worker]:
            failures.append(name + ": worker affinity differs from reserved CPUs")
        wall, cpu = record.get("wall_seconds", float("nan")), record.get("cpu_seconds", float("nan"))
        if not math.isfinite(wall) or not 0 < wall <= 60.25 or not math.isfinite(cpu) or cpu < 0:
            failures.append(name + ": invalid decision timing")
        if not record.get("immutable_actual_commit_verified"):
            failures.append(name + ": immutable action commitment unverified")
        diagnostic, solver = record.get("diagnostics", {}), record.get("solver_diagnostics", {})
        mixture, rounds = record.get("deployed_search_mixture", 0.), diagnostic.get("late_completed_iterations", 0)
        if (diagnostic.get("searched_decisions") != 1 or not math.isfinite(mixture)
                or not 0 < mixture <= 1 or not math.isfinite(rounds) or rounds <= 0):
            failures.append(name + ": supported search was not deployed")
        if any(diagnostic.get(k, 0) for k in (
                "stop_finalization_time_limit", "late_stop_nonfinite_update", "late_rejected_nonfinite")):
            failures.append(name + ": finalization or numerical failure")
        if spec["street"] == 2:
            sweeps, counts = solver.get("completed_full_sweeps", 0), solver.get("turn_board_counts", {})
            cards = {str(c) for c in range(52) if c not in spec["board"][:4]}
            if (type(sweeps) is not int or sweeps < 64 or sweeps != rounds
                    or {str(c) for c in counts} != cards
                    or solver.get("turn_distinct_boards") != 48
                    or any(type(v) is not int or v != sweeps for v in counts.values())
                    or solver.get("completed_card_evaluations") != 48 * sweeps
                    or solver.get("completed_seat_evaluations") != 96 * sweeps):
                failures.append(name + ": incomplete or insufficient full-river sweeps")
            if type(sweeps) is int and sweeps >= 64 and abs(mixture - sweeps / (sweeps + 64.)) > 1e-10:
                failures.append(name + ": incorrect complete-sweep policy mixture")
    for name, reference in REFERENCE_POSITION_RATES.items():
        rows = [r for r in records if r.get("position") == name]
        rates = [r.get("diagnostics", {}).get("late_completed_iterations", 0) /
                 max(r.get("wall_seconds", 0), 1e-9) for r in rows]
        measured = statistics.mean(rates) if rates else 0.
        ratio = measured / reference
        comparisons[name] = dict(reference_updates_per_second=reference,
            measured_updates_per_second=measured, worker_rates=rates, retention=ratio,
            effective_cores=[r.get("cpu_seconds", 0) / max(r.get("wall_seconds", 0), 1e-9) for r in rows])
    return dict(status="FAIL" if failures else "PASS", admission_gate_passed=not failures,
        failures=failures, resource_comparisons=comparisons,
        throughput_gate_enabled=THROUGHPUT_GATE_ENABLED,
        reference_rate_comparison="diagnostic_only")


def run_preflight(checkpoint, output, *, max_seconds=PREFLIGHT_MAX_SECONDS):
    if not math.isfinite(max_seconds) or not 10 < max_seconds <= PREFLIGHT_MAX_SECONDS:
        raise ValueError("Qualification requires more than 10s and at most 1200s")
    from .checkpointing import sha256_file
    started = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "preflight.json"
    if target.exists():
        raise FileExistsError("Qualification exists; no automatic retry")
    report = dict(status="FAIL", admission_gate_passed=False, workers_stopped=True,
        checkpoint_sha256=sha256_file(checkpoint), reference_preflight_sha256=REFERENCE_PREFLIGHT_SHA256,
        throughput_gate_enabled=THROUGHPUT_GATE_ENABLED,
        reference_rate_comparison="diagnostic_only", positions=list(POSITIONS),
        workers=WORKERS, threads=SOLVER_THREADS, max_seconds=max_seconds,
        score_dependent_gate=False, fixed_positions_are_not_pilot_hands=True,
        interpretation="Four simultaneous decisions must pass correctness, support, commitment and deadline checks. Historical throughput comparisons are diagnostic only and do not gate live play. CPU capacity is not a promise of continuous 100% utilization.")
    try:
        report["source_verification"] = verify_tested_sources()
        cpu_sets = allocate_cpu_sets(WORKERS, SOLVER_THREADS)
        report["cpu_sets"] = cpu_sets
        configuration = search_configuration()
        report["search_configuration"] = configuration
        measurement = _measure(checkpoint, {"combined": configuration},
            threads=SOLVER_THREADS, workers=WORKERS, phase="concurrent4x12",
            cpus=[cpu for allocation in cpu_sets for cpu in allocation],
            deadline=started + max_seconds - 10., specs=POSITIONS,
            worker_target=_position_worker, seed=PREFLIGHT_SEED)
        report["measurement"] = measurement
        report["workers_stopped"] = measurement.get("workers_stopped") is True
        report.update(assess_measurement(measurement, cpu_sets))
    except BaseException as exc:
        report.update(status="FAIL", admission_gate_passed=False,
            error=f"{type(exc).__name__}: {exc}")
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        _write_json(target, report)
    return report
