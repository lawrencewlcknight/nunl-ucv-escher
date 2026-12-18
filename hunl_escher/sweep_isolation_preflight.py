"""Qualify balanced-flop versus combined search on the fixed two-match layout.

Both arms use the same full-river-sweep late solver. Fixed engineering
positions check branch admission, immutable commitments, equal-work late
parity, inclusive deadlines and descendant shutdown before scored play.
These are not pilot hands and no poker outcome controls admission.
"""
from __future__ import annotations

from copy import deepcopy
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import time

import numpy as np

from .balanced_flop_preflight import (
    _measure, FLOP_POSITIONS as _FLOP_POSITIONS, verify_adapters)
from .balanced_flop_evaluate import _live_group_members
from .combined_affinity import allocate_cpu_sets
from .modicum import normalise
from .river_sweep_preflight import fixed_position
from .search_evaluate import _write_json
from .sweep_isolation_evaluate import (ARMS, DEFAULT_SEED, _initialize,
    _process_peak_bytes, decision_guard, default_configurations, search_factory)

PREFLIGHT_REVISION = 3
PREFLIGHT_SEED = 2026122301
MAX_PREFLIGHT_SECONDS = 2700.
MEASUREMENT_SLOP_SECONDS = .25
MINIMUM_COMPLETE_SWEEPS = 64
LATE_PARITY_ITERATIONS = 64


def _fixed_specs():
    rng = np.random.default_rng(PREFLIGHT_SEED)
    specs = [dict(spec, private_cards=(48, 49, 0, 1)) for spec in _FLOP_POSITIONS]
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
LATE_POSITIONS = (POSITIONS[3], POSITIONS[-1])


def _decision_record(game, blueprint, configurations, spec, *, worker_id, phase, arm):
    from .modicum import HAND_INDEX
    state = fixed_position(game, spec)
    view = state.decision_view()
    policy = search_factory(arm, game, blueprint, configurations[arm], PREFLIGHT_SEED)
    # A separate frozen-policy query records the interpretation of the eventual
    # mixed row. It does not warm the candidate's own inference cache.
    # LoadedHUNLPolicy returns float32 softmax values. The played blueprint
    # oracle normalizes these with float64 math.fsum; compare the same policy
    # representation rather than rejecting harmless softmax mass roundoff.
    prior = normalise(blueprint.action_probabilities_from_view(view))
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
                   else diagnostic.get("flop_mixture_sum" if view.street == 1 else "late_mixture_sum", 0.))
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
            branch_certificate=deepcopy(getattr(policy, "last_flop_certificate", None)),
            process_peak_rss_bytes=_process_peak_bytes())
    finally:
        policy.close()



def _position_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                     barrier, messages, deadline):
    cleanup = False
    try:
        os.setsid()
        configurations = deepcopy(configurations)
        for value in configurations.values():
            value["seed"] = PREFLIGHT_SEED
        from .combined_affinity import apply_cpu_set
        from .balanced_flop_rollouts import get_worker_pool
        apply_cpu_set(cpus)
        game, blueprint = _initialize(checkpoint, configurations)
        pool = get_worker_pool(configurations["balanced_flop"]["parallel_rollout_workers"],
            action_menu=game.action_menu, deadline=deadline,
            feature_encoder_metadata=blueprint.feature_encoder.metadata())
        messages.put((worker_id, "children", list(pool.worker_pids)))
        barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        for spec in specs:
            for arm in ARMS:
                if time.monotonic() + 75 >= deadline:
                    raise TimeoutError("Insufficient preflight budget for a complete guarded decision")
                config = deepcopy(configurations)
                if phase == "late_parity":
                    for value in config.values():
                        value["late_iterations"] = LATE_PARITY_ITERATIONS
                messages.put((worker_id, "active", dict(position=spec["name"], arm=arm,
                    hard_deadline=time.monotonic() + 75.)))
                record = _decision_record(game, blueprint, config, spec,
                    worker_id=worker_id, phase=phase, arm=arm)
                record["cpu_affinity"] = list(cpus)
                messages.put((worker_id, "record", record))
                barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))
    finally:
        try:
            from .balanced_flop_rollouts import shutdown_worker_pools
            cleanup = shutdown_worker_pools() is True
        except BaseException as exc:
            messages.put((worker_id, "error", f"Rollout shutdown failed: {exc}"))
        messages.put((worker_id, "done", dict(rollout_workers_stopped=cleanup)))


def _blueprint_rows_match(reference, actual):
    """Normalize only the reference; preserve every played probability.

    Saved JSON has string action keys, while live records have integer keys.
    Canonicalizing those keys must not hide missing actions or bad played mass.
    """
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


def _assess_flop(record, config):
    failures = []
    d = record["diagnostics"]
    if record["arm"] == "combined":
        if d.get("searched_decisions", 0) or record["deployed_search_mixture"] != 0:
            failures.append("control unexpectedly searched on the flop")
        prior, actual = record.get("frozen_blueprint_probabilities", {}), record.get("probabilities", {})
        if not _blueprint_rows_match(prior, actual):
            failures.append("control flop action differs from P368")
        return failures
    accepted = d.get("flop_searched_decisions", 0)
    if accepted + d.get("flop_fallback_decisions", 0) != 1:
        failures.append("flop decision disposition missing")
    if d.get("flop_backend_pending_minibatch", 0):
        failures.append("incomplete flop update remained pending")
    if accepted:
        for key, minimum in (
            ("flop_actual_bucket_updates", config["early_min_updates"]),
            ("flop_completed_batches", config["early_min_updates"]),
            ("flop_branch_coverage_min_sum", config["flop_branch_min_coverage"]),
            ("flop_actual_bucket_ess", config["flop_branch_min_ess"]),
            ("flop_stability_checks", config["flop_stability_window"] + 1),
        ):
            value = d.get(key, math.nan)
            if not math.isfinite(value) or value < minimum:
                failures.append(key + " below acceptance threshold")
        certificate = record.get("branch_certificate") or {}
        if certificate.get("support_passed") is not True or certificate.get("stability_passed") is not True:
            failures.append("branch admission certificate did not pass")
        tv = d.get("flop_stability_tv_max_sum", math.inf)
        if not math.isfinite(tv) or tv > config["flop_stability_tolerance"]:
            failures.append("flop strategy did not stabilize")
        if record["deployed_search_mixture"] <= 0:
            failures.append("accepted flop policy was not deployed")
    elif record["deployed_search_mixture"] != 0:
        # A certificate may fail, but a clean fallback must deploy P368.
        failures.append("rejected flop policy has nonzero deployed weight")
    return failures


def _assess_layout(measurement, specs, config):
    failures = []
    records = measurement.get("records", [])
    label = measurement.get("phase", "unknown")
    if measurement.get("workers") != 2 or measurement.get("threads") != 12:
        failures.append(label + ": wrong layout")
    if measurement.get("error"):
        failures.append(str(measurement["error"]))
    if measurement.get("workers_stopped") is not True or measurement.get("rollout_cleanup_verified") is not True:
        failures.append(label + ": match/rollout worker shutdown unverified")
    expected = {(w, s["name"], arm) for w in range(2) for s in specs for arm in ARMS}
    actual = [(r.get("worker_id"), r.get("position"), r.get("arm")) for r in records]
    if set(actual) != expected or len(actual) != len(expected):
        failures.append(label + ": incomplete or duplicate measurement cases")
    by_name = {s["name"]: s for s in specs}
    affinities = {}
    for r in records:
        name = label + "/" + str(r.get("position")) + "/" + str(r.get("arm"))
        spec = by_name.get(r.get("position"))
        if spec is None or spec["street"] != r.get("street"):
            failures.append(name + ": invalid position")
            continue
        allocation = r.get("cpu_affinity", [])
        if len(allocation) != 12 or len(set(allocation)) != 12:
            failures.append(name + ": incorrect affinity")
        previous = affinities.setdefault(r["worker_id"], set(allocation))
        if previous != set(allocation):
            failures.append(name + ": changed affinity")
        wall = r.get("wall_seconds", float("nan"))
        if not math.isfinite(wall) or not 0 < wall <= 60. + MEASUREMENT_SLOP_SECONDS:
            failures.append(name + ": invalid or over-budget latency")
        if not r.get("immutable_actual_commit_verified"):
            failures.append(name + ": played policy and immutable range commitment differ")
        d = r.get("diagnostics", {})
        if d.get("stop_finalization_time_limit", 0):
            failures.append(name + ": finalization lost a candidate")
        if d.get("late_stop_nonfinite_update", 0) or d.get("late_rejected_nonfinite", 0):
            failures.append(name + ": nonfinite solver state")
        mixture = r.get("deployed_search_mixture", 0.)
        if not math.isfinite(mixture) or not 0 <= mixture <= 1:
            failures.append(name + ": invalid policy mixture")
        if r["street"] == 1:
            failures.extend(name + ": " + reason for reason in _assess_flop(r, config))
            continue
        # A small equal-work parity fixture can correctly fail the common
        # river certificate. Production separately requires real deployment;
        # here both policies must complete the same work and agree on fallback.
        if label != "late_parity" and (d.get("searched_decisions", 0) != 1 or mixture <= 0):
            failures.append(name + ": late search not deployed")
        rounds = d.get("late_completed_iterations", 0)
        if not isinstance(rounds, (int, float)) or not math.isfinite(rounds) or rounds <= 0:
            failures.append(name + ": no complete learning rounds")
            continue
        if r["street"] == 2:
            solver = r.get("solver_diagnostics", {})
            sweeps = solver.get("completed_full_sweeps", 0)
            if type(sweeps) is not int or sweeps < MINIMUM_COMPLETE_SWEEPS:
                failures.append(name + ": fewer than 64 complete sweeps")
            if sweeps != rounds:
                failures.append(name + ": contradictory sweep/iteration counters")
            expected_cards = {str(c) for c in range(52) if c not in spec["board"][:4]}
            counts = solver.get("turn_board_counts", {})
            if ({str(c) for c in counts} != expected_cards
                    or solver.get("turn_distinct_boards") != (48 if sweeps else 0)
                    or any(type(v) is not int or v != sweeps for v in counts.values())
                    or solver.get("completed_card_evaluations", 0) != 48 * sweeps
                    or solver.get("completed_seat_evaluations", 0) != 96 * sweeps):
                failures.append(name + ": incomplete sweep was counted as learning")
        if mixture > 0 and abs(mixture - rounds / (rounds + 64.)) > 1e-10:
            failures.append(name + ": mixture does not count complete CFR rounds")
    allocations = list(affinities.values())
    if any(a & b for i, a in enumerate(allocations) for b in allocations[i+1:]):
        failures.append(label + ": overlapping CPU allocations")
    return failures


def assess_measurements(measurements, configurations=None):
    config = (default_configurations() if configurations is None else configurations)["balanced_flop"]
    layouts = {m.get("phase"): m for m in measurements}
    if set(layouts) != {"production", "late_parity"} or len(measurements) != 2:
        return dict(status="FAIL", admission_gate_passed=False, selected_layout=None,
                    failures=["Both production and equal-work late-parity measurements are required"])
    failures = _assess_layout(layouts["production"], POSITIONS, config)
    failures.extend(_assess_layout(layouts["late_parity"], LATE_POSITIONS, config))
    accepted, parity = {}, []
    for worker in range(2):
        flops = [r for r in layouts["production"]["records"]
                 if r["worker_id"] == worker and r["street"] == 1 and r["arm"] == "balanced_flop"]
        accepted[str(worker)] = sum(r["diagnostics"].get("flop_searched_decisions", 0) for r in flops)
        if accepted[str(worker)] < 1:
            failures.append(f"worker{worker}: all fixed flop positions fell back")
        if not any(r["diagnostics"].get("flop_rollout_peak_active_workers", 0) >= 2
                and r["diagnostics"].get("flop_rollout_worker_tasks", 0) >= 2
                and r["diagnostics"].get("flop_rollout_worker_cpu_seconds", 0.) > 0 for r in flops):
            failures.append(f"worker{worker}: genuine child-process rollout work unverified")
        for spec in LATE_POSITIONS:
            rows = [r for r in layouts["late_parity"]["records"]
                    if r["worker_id"] == worker and r["position"] == spec["name"]]
            arms = {r["arm"]: r for r in rows}
            if len(rows) != 2 or set(arms) != set(ARMS):
                continue  # incomplete measurement already rejected
            if any(r["diagnostics"].get("late_completed_iterations") != LATE_PARITY_ITERATIONS for r in rows):
                failures.append(f"worker{worker}/{spec['name']}: fixed parity work did not finish")
            if (len({r["diagnostics"].get("searched_decisions", 0) for r in rows}) != 1
                    or abs(rows[0]["deployed_search_mixture"] - rows[1]["deployed_search_mixture"]) > 1e-10):
                failures.append(f"worker{worker}/{spec['name']}: late admission/fallback differs")
            left, right = (arms[arm]["probabilities"] for arm in ARMS)
            difference = max((abs(left.get(a, 0.) - right.get(a, 0.)) for a in set(left) | set(right)), default=math.inf)
            parity.append(dict(worker_id=worker, position=spec["name"], max_action_difference=difference,
                both_deployed_search=all(r["diagnostics"].get("searched_decisions", 0) == 1 for r in rows)))
            if not math.isfinite(difference) or difference > 1e-10:
                failures.append(f"worker{worker}/{spec['name']}: unchanged late-street policies differ")
    return dict(status="FAIL" if failures else "PASS", admission_gate_passed=not failures,
        selected_layout=None if failures else dict(workers=2, threads=12), failures=failures,
        accepted_fixed_flops_by_worker=accepted, late_parity=parity,
        late_parity_iterations=LATE_PARITY_ITERATIONS, performance_gate=False,
        interpretation="Correctness/deployment checks, not a convergence or playing-strength guarantee.")


def _backend_worker(connection, checkpoint, configurations, cpus, deadline):
    try:
        os.setsid()
        from .combined_affinity import apply_cpu_set
        apply_cpu_set(cpus)
        from . import combined_range_search, flop_solver
        report = {}
        for name, backend in (("combined", combined_range_search), ("flop", flop_solver)):
            report[name] = dict(metadata=backend.warmup_compiled(), verification=backend.verify_backend())
        connection.send(dict(backends=report,
            adapter_validation=verify_adapters(checkpoint, configurations, deadline=deadline)))
    except BaseException as exc:
        connection.send(dict(error=f"{type(exc).__name__}: {exc}"))
    finally:
        from .balanced_flop_rollouts import shutdown_worker_pools
        shutdown_worker_pools()
        connection.close()


def _verify_backends(checkpoint, configurations, cpus, deadline):
    context = mp.get_context("spawn")
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=_backend_worker, args=(send, str(checkpoint), configurations, cpus[:12], deadline))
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
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
            stop_deadline = time.monotonic() + 2.
            while _live_group_members({process.pid}) and time.monotonic() < stop_deadline:
                time.sleep(.01)
        result["workers_stopped"] = (process.pid is None or
            (not process.is_alive() and not _live_group_members({process.pid})))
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
    deadline = started + max_seconds - 10.
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "engineering_preflight.json"
    if target.exists():
        raise FileExistsError("Preflight exists; no automatic rerun")
    config = default_configurations(threads=12)
    report = dict(status="FAIL", admission_gate_passed=False, revision=PREFLIGHT_REVISION,
        workers_stopped=True, checkpoint_sha256=sha256_file(checkpoint),
        seed=PREFLIGHT_SEED, scoring_seed=DEFAULT_SEED, positions=list(POSITIONS),
        maximum_seconds=max_seconds, measurements=[], fixed_positions_are_not_pilot_hands=True,
        score_dependent_gate=False, performance_gate=False, decision_seconds=60.,
        minimum_complete_sweeps=64, common_minimum_turn_rounds=64, selected_layout=None,
        measurement_tolerance_seconds=MEASUREMENT_SLOP_SECONDS,
        measurement_tolerance_scope="Scheduler/measurement tolerance only; policies have strict 60-second deadlines.")
    try:
        allocations = allocate_cpu_sets(2, 12)
        cpus = [cpu for group in allocations for cpu in group]
        report["cpu_allocations"] = allocations
        backend = _verify_backends(checkpoint, config, cpus, deadline)
        report["backend_verification"] = backend
        report["workers_stopped"] &= backend.get("workers_stopped") is True
        if backend.get("error") or not report["workers_stopped"]:
            raise RuntimeError(backend.get("error", "Backend workers did not stop"))
        if (any(backend.get("backends", {}).get(name, {}).get("verification", {}).get("status") != "VERIFIED"
                for name in ("combined", "flop"))
                or backend.get("adapter_validation", {}).get("status") != "VERIFIED"
                or backend.get("adapter_validation", {}).get("workers_stopped") is not True):
            raise RuntimeError("Numerical or continuation adapter verification failed")
        _write_json(output / "backend_verification.json", dict(status="VERIFIED", **backend))
        for phase, specs in (("production", POSITIONS), ("late_parity", LATE_POSITIONS)):
            measurement = _measure(checkpoint, config, phase=phase, workers=2,
                cpus=cpus, deadline=deadline, specs=specs, worker_target=_position_worker)
            report["measurements"].append(measurement)
            report["workers_stopped"] &= measurement.get("workers_stopped") is True
            _write_json(target, report)
            if measurement.get("error") or not report["workers_stopped"]:
                raise RuntimeError(measurement.get("error", "Measurement workers did not stop"))
        report.update(assess_measurements(report["measurements"], config))
        if report["admission_gate_passed"]:
            report["configurations"] = config
    except BaseException as exc:
        report.update(status="FAIL", admission_gate_passed=False, selected_layout=None,
                      error=f"{type(exc).__name__}: {exc}")
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        _write_json(target, report)
    return report
