"""Fail-closed engineering qualification before the fixed 1,000-hand study.

These are fixed positions, not pilot hands. No score determines sample size or
configuration. The 24-vCPU layout is measured with two disjoint 12-vCPU workers;
16-thread references run alone, never as an oversubscribed two-worker layout.
"""
from __future__ import annotations

from copy import deepcopy
import math
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import time

import numpy as np

from .search_evaluate import _write_json

PREFLIGHT_REVISION = 1
PREFLIGHT_SEED = 2026121801
MAX_RELATIVE_UPDATE_LOSS = .20
MEASUREMENT_SLOP_SECONDS = .25
POSITIONS = (
    dict(name="flop_dry", street=1, board=(12, 25, 38, 7, 44)),
    dict(name="flop_connected", street=1, board=(20, 24, 28, 33, 40)),
    dict(name="flop_paired", street=1, board=(12, 13, 34, 39, 44)),
    dict(name="turn", street=2, board=(12, 25, 38, 7, 44)),
    dict(name="river", street=3, board=(12, 25, 38, 7, 44)),
)


def fixed_position(game, spec):
    state = game.new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    board = iter(spec["board"])
    while state.is_chance_node() or state.decision_view().street < spec["street"]:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    return state


def _decision_record(game, blueprint, config, spec, *, worker_id, phase):
    from .flop_search import FlopSearchConfig, FlopSearchPolicy
    from .flop_search_evaluate import decision_guard, _process_peak_bytes
    from .modicum import HAND_INDEX
    state = fixed_position(game, spec)
    view = state.decision_view()
    policy = FlopSearchPolicy(game, blueprint, FlopSearchConfig(**config))
    started, cpu = time.monotonic(), time.process_time()
    try:
        with decision_guard():
            probabilities = policy.action_probabilities_from_view(view, decision_deadline=started + 60.)
        wall = time.monotonic() - started
        if not probabilities or abs(sum(probabilities.values()) - 1.) > 1e-8:
            raise ValueError("Preflight policy is not normalized")
        for action, value in probabilities.items():
            if not math.isfinite(value) or value < 0 or not view.legal_mask[action]:
                raise ValueError("Preflight policy contains illegal or non-finite mass")
            if value:
                state.clone().apply_native_action(view.native_actions[action])
        index = HAND_INDEX[tuple(sorted(view.hole_cards))]
        if policy.last_rows is not None:
            if set(policy.last_rows[index]) != set(probabilities):
                raise ValueError("Actual committed strategy has different support")
            for action, value in probabilities.items():
                if abs(policy.last_rows[index][action] - value) > 1e-10:
                    raise ValueError("Actual policy differs from committed all-hand strategy")
        for action, value in probabilities.items():
            assigned = policy.beliefs.likelihood(view, view.native_actions[action])[index]
            if abs(float(assigned) - value) > 1e-10:
                raise ValueError("Range likelihood differs from the action policy")
        return dict(position=spec["name"], street=spec["street"], worker_id=worker_id,
                    phase=phase, wall_seconds=wall, cpu_seconds=time.process_time() - cpu,
                    diagnostics=policy.diagnostics(), probabilities=probabilities,
                    immutable_actual_commit_verified=True,
                    process_peak_rss_bytes=_process_peak_bytes())
    finally:
        policy.close()


def _position_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                     barrier, messages, deadline):
    try:
        os.sched_setaffinity(0, cpus)
        if sorted(os.sched_getaffinity(0)) != list(cpus):
            raise RuntimeError("Preflight CPU affinity was not applied")
        from .flop_search_evaluate import _initialize
        game, blueprint = _initialize(checkpoint, configurations)
        barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        config = configurations["flop"]
        for spec in specs:
            if time.monotonic() + 75 >= deadline:
                raise TimeoutError("Insufficient preflight budget for a full decision")
            messages.put((worker_id, "active", dict(position=spec["name"],
                hard_deadline=time.monotonic() + 75.)))
            record = _decision_record(game, blueprint, config, spec,
                                      worker_id=worker_id, phase=phase)
            record["cpu_affinity"] = list(cpus)
            messages.put((worker_id, "record", record))
            # Both match workers begin each fixed-position comparison together.
            barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        messages.put((worker_id, "done", None))
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))


def _measure(checkpoint, configurations, *, threads, workers, phase, cpus, deadline,
             specs=POSITIONS, worker_target=_position_worker, seed=PREFLIGHT_SEED):
    """Bounded spawned processes; a worker crash/timeout never triggers a retry."""
    context = mp.get_context("spawn")
    messages = context.Queue()
    barrier = context.Barrier(workers)
    processes, records, active, done = [], [], {}, set()
    error = None
    cfg = deepcopy(configurations)
    for value in cfg.values():
        value.update(solver_threads=threads, seed=seed)
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = "1"
        for worker in range(workers):
            allocation = cpus[threads * worker:threads * (worker + 1)]
            if len(allocation) != threads:
                raise ValueError("Preflight workers would oversubscribe the CPU allocation")
            process = context.Process(target=worker_target, args=(str(checkpoint), cfg,
                specs, allocation, worker, phase, barrier, messages, deadline))
            process.start()
            processes.append(process)
        while len(done) < workers:
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError("Preflight exceeded the task's remaining budget")
            if any(now >= item["hard_deadline"] for item in active.values()):
                raise TimeoutError("Preflight decision exceeded its 75-second hard guard")
            try:
                worker, event, value = messages.get(timeout=min(.1, deadline - now))
            except Empty:
                for worker, process in enumerate(processes):
                    if process.exitcode is not None and worker not in done:
                        raise RuntimeError(f"Preflight worker {worker} exited unexpectedly ({process.exitcode})")
                continue
            if event == "error":
                raise RuntimeError(f"Preflight worker {worker}: {value}")
            if event == "active":
                active[worker] = value
            elif event == "record":
                active.pop(worker, None)
                records.append(value)
            elif event == "done":
                done.add(worker)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=2)
            if process.is_alive():
                process.kill()
                process.join(timeout=2)
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        stopped = all(not process.is_alive() for process in processes)
        messages.close()
        messages.cancel_join_thread()
    return dict(phase=phase, threads=threads, workers=workers, records=records,
                workers_stopped=stopped, error=error)


def _useful_updates(record):
    diagnostic = record["diagnostics"]
    return float(diagnostic.get("flop_actual_bucket_updates", 0) if record["street"] == 1
                 else diagnostic.get("late_completed_iterations", 0))


def assess_measurements(measurements, config):
    """A declared resource/coverage gate; never condition on won poker hands."""
    failures, ratios, by_phase = [], {}, {}
    for measurement in measurements:
        phase = measurement["phase"]
        by_phase[phase] = measurement["records"]
        if measurement.get("error"):
            failures.append(measurement["error"])
        if measurement.get("workers_stopped") is not True:
            failures.append(phase + ": worker shutdown unverified")
        if len(measurement["records"]) != len(POSITIONS) * measurement["workers"]:
            failures.append(phase + ": incomplete fixed-position measurements")
        for record in measurement["records"]:
            label = phase + "/" + record["position"]
            d = record["diagnostics"]
            if not math.isfinite(record["wall_seconds"]) or record["wall_seconds"] > 60 + MEASUREMENT_SLOP_SECONDS:
                failures.append(label + ": decision did not finish within its practical allowance")
            if not record.get("immutable_actual_commit_verified"):
                failures.append(label + ": actual action commitment not verified")
            if d.get("stop_finalization_time_limit", 0):
                failures.append(label + ": candidate lost during finalization")
            if record["street"] == 1:
                if d.get("flop_searched_decisions", 0) != 1:
                    failures.append(label + ": flop search failed its deployment coverage checks")
                if d.get("flop_actual_bucket_updates", 0) < config["early_min_updates"]:
                    failures.append(label + ": insufficient actual-hand bucket updates")
                if d.get("flop_completed_batches", 0) < config["early_min_updates"]:
                    failures.append(label + ": insufficient completed learning rounds")
                for key in ("flop_root_coverage_sum", "flop_opponent_response_coverage_sum",
                            "flop_continuation_0_coverage_sum", "flop_continuation_1_coverage_sum"):
                    if d.get(key, 0) < config["early_min_opponent_coverage"]:
                        failures.append(label + ": insufficient supported reach mass (" + key + ")")
                if d.get("flop_payoff_mcse_count", 0) <= 0:
                    failures.append(label + ": no measured continuation uncertainty")
            elif d.get("searched_decisions", 0) != 1:
                failures.append(label + ": late-search reference fell back")
            if not math.isfinite(_useful_updates(record)) or _useful_updates(record) <= 0:
                failures.append(label + ": no complete useful updates")
    for name, numerator, denominator in (("twelve_vs_sixteen", "serial12", "serial16"),
                                          ("concurrent12_vs_serial12", "concurrent12", "serial12")):
        per_street = {}
        for street in (1, 2, 3):
            left = [r for r in by_phase.get(numerator, []) if r["street"] == street]
            right = [r for r in by_phase.get(denominator, []) if r["street"] == street]
            # Aggregate within street, averaging replicas of the same position.
            left_rate = np.mean([_useful_updates(r) / max(r["wall_seconds"], 1e-9) for r in left]) if left else 0.
            right_rate = np.mean([_useful_updates(r) / max(r["wall_seconds"], 1e-9) for r in right]) if right else 0.
            ratio = float(left_rate / right_rate) if right_rate > 0 else None
            per_street[str(street)] = dict(ratio=ratio, numerator_updates_per_second=float(left_rate),
                                          denominator_updates_per_second=float(right_rate))
            if ratio is None or ratio < 1 - MAX_RELATIVE_UPDATE_LOSS:
                failures.append(f"{name}/street{street}: useful update rate materially lower")
        ratios[name] = per_street
    return dict(status="PASS" if not failures else "FAIL", failures=failures,
        resource_comparisons=ratios, maximum_relative_update_loss=MAX_RELATIVE_UPDATE_LOSS,
        interpretation="Engineering coverage and throughput qualification, not a convergence or playing-strength guarantee.")


def _scalar_continuation(blueprint, state, choices, *, seed, nonce, boundary, repetitions, deadline):
    """Independent sequential implementation of the documented rollout law."""
    import hashlib
    import random
    identity = seed, nonce, 0, boundary, state._cards
    mixed = int.from_bytes(hashlib.blake2b(repr(identity).encode(), digest_size=8).digest(), "little")
    values = []
    for child in np.random.SeedSequence(mixed).spawn(repetitions):
        streams = child.spawn(3)
        deck = iter(map(int, np.random.default_rng(streams[0]).permutation(
            [card for card in range(52) if card not in state._cards])))
        rngs = [random.Random(int(stream.generate_state(1, dtype=np.uint64)[0])) for stream in streams[1:]]
        current = state.clone()
        for _ in range(current.get_game().max_game_length() + 16):
            if time.monotonic() >= deadline:
                raise TimeoutError("Scalar rollout validation exceeded remaining preflight budget")
            if current.is_terminal():
                break
            if current.is_chance_node():
                current.apply_action(next(deck))
                continue
            view = current.decision_view()
            probabilities = dict(blueprint.action_probabilities_from_view(view))
            choice = choices[view.actor]
            for action in probabilities:
                native = view.native_actions[action]
                if ((choice == 1 and native == 0) or (choice == 2 and native == 1)
                        or (choice == 3 and native >= 2)):
                    probabilities[action] *= 5.
            total = sum(probabilities.values())
            # Mirror only the externally specified probability law. No batched
            # rollout, oracle, bias or sampling helper is used in this reference.
            residual = rngs[view.actor].random() * total
            selected = next(reversed(probabilities))
            for action, probability in probabilities.items():
                residual -= probability
                if residual < 0:
                    selected = action
                    break
            current.apply_action(selected)
        if not current.is_terminal() or len(current._cards) != len(set(current._cards)):
            raise ValueError("Scalar reference did not reach a blocker-valid terminal state")
        settlement = current.returns()
        if not np.isfinite(settlement).all() or abs(sum(settlement)) > 1e-8:
            raise ValueError("Non-finite or non-zero-sum scalar payoff")
        values.append(float(settlement[0]) / 100.)
    return float(np.mean(values))


def verify_continuations(checkpoint, *, deadline, estimates=64, reference_samples=256):
    """Check scalar identity and held-out sample agreement for all 16 choices.

    Independent seeds generate the substantial reference sample. The 4-SE +
    0.5bb gate detects gross estimator problems; it is not a guarantee that the
    single-rollout live leaf values or the restricted continuation portfolio are
    strategically accurate. All cell estimates and uncertainties are retained.
    """
    import random
    from dataclasses import replace
    import torch
    from .advanced_search import balanced_sampler, hand_buckets
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .flop_rollouts import BatchedContinuations, build_tree
    from .game import load_hunl_game
    from .modicum import BlueprintOracle, HANDS, HAND_INDEX
    torch.set_num_threads(1)
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload["game"]["action_menu"])
    blueprint = LoadedHUNLPolicy(game, checkpoint)
    records, scalar_errors, failures, blocker_samples = [], [], [], 0
    for spec in POSITIONS[:2]:
        state = fixed_position(game, spec)
        view = state.decision_view()
        labels = hand_buckets(view.board_cards)
        # Nonuniform independent ranges exercise both asymmetric proposals.
        reach = np.random.default_rng(PREFLIGHT_SEED).uniform(.01, 1., (2, len(HANDS)))
        reach[:, labels < 0] = 0.
        for actor in (0, 1):
            sampler = balanced_sampler(game, state, reach, actor, labels)
            support = sampler.proposal > 0
            np.testing.assert_allclose(sampler.proposal[support] * (
                sampler.marginal[support] / sampler.proposal[support]), sampler.marginal[support], atol=1e-14)
            if np.any((sampler.marginal > 0) & ~support):
                raise ValueError("Importance proposal does not cover the target distribution")
            for number in range(128):
                sample, weight = sampler.sample(random.Random(PREFLIGHT_SEED + number))
                if len(sample._cards) != len(set(sample._cards)) or not math.isfinite(weight) or weight <= 0:
                    raise ValueError("Root proposal produced conflicting cards or an invalid importance weight")
                holding = HAND_INDEX[tuple(sorted(sample._cards[2 * actor:2 * actor + 2]))]
                expected_weight = sampler.marginal[holding] / sampler.proposal[holding]
                if abs(weight - expected_weight) > 1e-12:
                    raise ValueError("Sample weight differs from its target/proposal importance ratio")
                blocker_samples += 1
        oracle = BlueprintOracle(blueprint, 100000)
        oracle.deadline = deadline
        indices = np.flatnonzero(labels >= 0)
        prior = dict(zip(map(int, indices), oracle.many([replace(view, hole_cards=HANDS[index]) for index in indices])))
        tree = build_tree(state, oracle, reach, labels, prior, deadline=deadline)
        boundary = next(node["boundary"] for node in tree.nodes if node["kind"] == "boundary")
        requests = np.asarray([[0, boundary, c0, c1] for c0 in range(4) for c1 in range(4)], dtype=np.int64)
        terminal_round = state.clone()
        for action in tree.boundaries[boundary]:
            terminal_round.apply_action(action)
        scalar = BatchedContinuations(oracle, tree, seed=PREFLIGHT_SEED, repetitions=3, deadline=deadline)
        batched = scalar.evaluate([state], requests, nonce=23)
        expected = [_scalar_continuation(blueprint, terminal_round, (c0, c1), seed=PREFLIGHT_SEED,
            nonce=23, boundary=boundary, repetitions=3, deadline=deadline) for c0 in range(4) for c1 in range(4)]
        scalar_error = float(np.max(np.abs(batched - expected)))
        scalar_errors.append(scalar_error)
        if scalar_error > 1e-8:
            failures.append(spec["name"] + ": batched payoff differs from independent scalar reference")
        live = BatchedContinuations(oracle, tree, seed=PREFLIGHT_SEED + 101,
                                   repetitions=estimates, deadline=deadline)
        reference = BatchedContinuations(oracle, tree, seed=PREFLIGHT_SEED + 301,
                                        repetitions=reference_samples, deadline=deadline)
        live.evaluate([state], requests, nonce=47)
        reference.evaluate([state], requests, nonce=97)
        for request in requests:
            key = tuple(map(int, request))
            left, right = live.last_estimates[key], reference.last_estimates[key]
            difference = left["mean_bb"] - right["mean_bb"]
            combined_variance = left["variance_of_mean_bb2"] + right["variance_of_mean_bb2"]
            threshold = 4. * math.sqrt(combined_variance) + .5
            passed = abs(difference) <= threshold
            records.append(dict(position=spec["name"], choices=list(key[2:]), estimate=left,
                independent_reference=right, difference_bb=difference,
                combined_standard_error_bb=math.sqrt(combined_variance),
                threshold_bb=threshold, passed=passed))
            if not passed:
                failures.append(spec["name"] + f": independent-sample payoff mismatch for choices {key[2:]} ")
    return dict(status="VERIFIED" if not failures else "FAILED", failures=failures,
        cells=records, estimates_per_cell=estimates, reference_samples_per_cell=reference_samples,
        max_exact_scalar_error_bb=max(scalar_errors), blocker_valid_samples=blocker_samples,
        full_support_importance_weights_verified=True,
        noise_adjusted_mse_bb2=float(np.mean([max(0., record["difference_bb"]**2 -
            record["combined_standard_error_bb"]**2) for record in records])),
        inference="Independent rollout samples check the estimator; they do not certify live-leaf precision, convergence, or future search consistency.")


def run_preflight(checkpoint, output, *, max_seconds=1800., solver_threads=12,
                  configurations=None, seed=20261218, alpha=.05):
    from .flop_search_evaluate import default_configurations
    from .checkpointing import sha256_file
    from . import parallel_range_search, flop_solver
    if solver_threads != 12 or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("The fixed preflight requires 12 production threads and a positive bounded budget")
    started = time.monotonic()
    deadline = started + max_seconds
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "engineering_preflight.json"
    if target.exists():
        raise FileExistsError("Preflight already exists; no automatic rerun")
    config = default_configurations() if configurations is None else configurations
    report = dict(status="FAIL", revision=PREFLIGHT_REVISION, workers_stopped=True,
        checkpoint_sha256=sha256_file(checkpoint), seed=PREFLIGHT_SEED,
        scoring_seed=seed, scoring_alpha=alpha, positions=list(POSITIONS),
        maximum_seconds=max_seconds, fixed_positions_are_not_pilot_hands=True,
        decision_seconds=60., serial_reference_threads=16, concurrent_workers=2,
        measurement_tolerance_seconds=MEASUREMENT_SLOP_SECONDS,
        measurement_tolerance_scope="Scheduler/measurement tolerance only; the policy receives an unchanged strict 60-second deadline.",
        production_threads=12, sample_adaptation=False, measurements=[],
        caveat="Flop continuation rollouts use fixed P368-based portfolios, not the live late-street search agent.")
    try:
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            raise RuntimeError("Production preflight requires verifiable Linux CPU affinity")
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < 24:
            raise RuntimeError("Production preflight needs the approved 24-vCPU allocation")
        report["available_cpu_affinity"] = cpus
        backends = {}
        for label, backend in (("parallel", parallel_range_search), ("flop", flop_solver)):
            if time.monotonic() >= deadline:
                raise TimeoutError("Preflight compilation exceeded remaining budget")
            metadata = backend.warmup_compiled()
            checks = backend.verify_backend()
            if checks.get("status") != "VERIFIED":
                raise ValueError(label + " backend failed numerical verification")
            backends[label] = dict(metadata=metadata, verification=checks)
        report["backends"] = backends
        _write_json(output / "backend_verification.json", dict(status="VERIFIED", backends=backends))
        # The implementation supplies blocker, coupled payoff and independent
        # reference-rollout validation. Missing validation is a failed gate.
        validation = verify_continuations(checkpoint, deadline=deadline)
        report["continuation_validation"] = validation
        if validation.get("status") != "VERIFIED":
            raise ValueError("Continuation rollout/reference quality checks failed")
        for phase, threads, workers in (("serial12", 12, 1), ("serial16", 16, 1), ("concurrent12", 12, 2)):
            measurement = _measure(checkpoint, config, threads=threads, workers=workers,
                                   phase=phase, cpus=cpus, deadline=deadline)
            report["measurements"].append(measurement)
            report["workers_stopped"] &= measurement["workers_stopped"]
            _write_json(target, report)
            if measurement.get("error") or not measurement["workers_stopped"]:
                raise RuntimeError(measurement.get("error") or "Preflight workers did not stop")
        report.update(assess_measurements(report["measurements"], config["flop"]))
    except BaseException as exc:
        report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        _write_json(target, report)
    return report
