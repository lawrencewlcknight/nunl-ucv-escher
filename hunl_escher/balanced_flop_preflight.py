"""Fail-closed qualification of the balanced flop agent before scored hands.

Three full-budget flop positions run under the actual two-match/24-vCPU
layout. A historical flop decision measures throughput without demanding a
speedup, and bounded equal-work late-street checks protect the common control.
These fixed engineering positions are not excluded pilot hands.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import math
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import signal
import time

import numpy as np

from .flop_search_preflight import POSITIONS, fixed_position
from .search_evaluate import _write_json

PREFLIGHT_REVISION = 2
PREFLIGHT_SEED = 2026121807
MAX_PREFLIGHT_SECONDS = 900.
MEASUREMENT_SLOP_SECONDS = .25
# This is a bounded engineering fixture, not a played-agent iteration limit.
# The fixed seed samples one river card only three times by update 512, so
# both correct agents reject that solution under their four-update minimum.
# At 1024 updates every card has at least eleven visits for this fixture.
LATE_PARITY_ITERATIONS = 1024
FLOP_POSITIONS = POSITIONS[:3]
LATE_POSITIONS = POSITIONS[3:]


def _policy_record(game, blueprint, config, spec, *, worker_id, arm):
    from .balanced_flop_evaluate import search_factory
    from .flop_search import FlopSearchConfig, FlopSearchPolicy
    from .flop_search_evaluate import decision_guard, _process_peak_bytes
    from .modicum import HAND_INDEX
    if arm == "historical_flop":
        permitted = {item.name for item in fields(FlopSearchConfig)}
        policy = FlopSearchPolicy(game, blueprint, FlopSearchConfig(**{
            key: value for key, value in config.items() if key in permitted}))
    else:
        policy = search_factory(arm, game, blueprint, config, config["seed"])
    state = fixed_position(game, spec)
    view = state.decision_view()
    started, cpu = time.monotonic(), time.process_time()
    try:
        with decision_guard():
            probabilities = policy.action_probabilities_from_view(view, decision_deadline=started + 60.)
        wall = time.monotonic() - started
        if not probabilities or abs(sum(probabilities.values()) - 1.) > 1e-8:
            raise ValueError("Preflight action policy is not normalized")
        for action, value in probabilities.items():
            if not math.isfinite(value) or value < 0 or not view.legal_mask[action]:
                raise ValueError("Preflight action policy contains illegal or nonfinite mass")
            if value:
                state.clone().apply_native_action(view.native_actions[action])
        index = HAND_INDEX[tuple(sorted(view.hole_cards))]
        if policy.last_rows is not None and set(policy.last_rows[index]) != set(probabilities):
            raise ValueError("Committed all-hand strategy has different action support")
        for action, value in probabilities.items():
            if policy.last_rows is not None and abs(policy.last_rows[index][action] - value) > 1e-10:
                raise ValueError("Actual policy differs from committed all-hand strategy")
            assigned = policy.beliefs.likelihood(view, view.native_actions[action])[index]
            if abs(float(assigned) - value) > 1e-10:
                raise ValueError("Range likelihood differs from the played action policy")
        return dict(position=spec["name"], street=spec["street"], worker_id=worker_id,
            arm=arm, wall_seconds=wall, cpu_seconds=time.process_time() - cpu,
            diagnostics=policy.diagnostics(), probabilities=probabilities,
            branch_certificate=getattr(policy, "last_flop_certificate", None),
            immutable_actual_commit_verified=True, normalized_legal_policy_verified=True,
            process_peak_rss_bytes=_process_peak_bytes())
    finally:
        policy.close()


def _position_worker(checkpoint, configurations, specs, cpus, worker_id, phase,
                     barrier, messages, deadline):
    cleanup = False
    try:
        os.setsid()
        os.sched_setaffinity(0, cpus)
        if sorted(os.sched_getaffinity(0)) != list(cpus):
            raise RuntimeError("Preflight CPU affinity was not applied")
        from .balanced_flop_evaluate import _initialize
        from .balanced_flop_rollouts import get_worker_pool
        game, blueprint = _initialize(checkpoint, configurations)
        pool = get_worker_pool(configurations["balanced_flop"]["parallel_rollout_workers"],
                               action_menu=game.action_menu, deadline=deadline)
        messages.put((worker_id, "children", list(pool.worker_pids)))
        barrier.wait(timeout=max(.01, min(120., deadline - time.monotonic())))
        for spec in specs:
            arms = (("balanced_flop", "parallel") if phase == "late_parity"
                    else ("historical_flop",) if phase == "historical_reference" else ("balanced_flop",))
            for arm in arms:
                if time.monotonic() + 75 >= deadline:
                    raise TimeoutError("Insufficient preflight budget for a complete decision")
                config = deepcopy(configurations["parallel" if arm == "parallel" else "balanced_flop"])
                if phase == "late_parity":
                    config["late_iterations"] = LATE_PARITY_ITERATIONS
                if arm == "historical_flop":
                    # Restore the tested historical estimator settings. The
                    # reference is descriptive, not a qualification hurdle.
                    config["flop_rollouts"] = 1
                    config["early_buckets"] = 128
                    config["flop_checkcall_proposal_mass"] = .8
                messages.put((worker_id, "active", dict(position=spec["name"], arm=arm,
                    hard_deadline=time.monotonic() + 75.)))
                record = _policy_record(game, blueprint, config, spec, worker_id=worker_id, arm=arm)
                record["cpu_affinity"] = list(cpus)
                messages.put((worker_id, "record", record))
            barrier.wait(timeout=max(.01, min(150., deadline - time.monotonic())))
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))
    finally:
        try:
            from .balanced_flop_rollouts import shutdown_worker_pools
            cleanup = shutdown_worker_pools() is True
        except BaseException as exc:
            messages.put((worker_id, "error", f"Rollout shutdown failed: {exc}"))
        messages.put((worker_id, "done", dict(rollout_workers_stopped=cleanup)))


def _pid_running(pid):
    """A zombie is stopped; it cannot perform work or hold computation threads."""
    try:
        if Path(f"/proc/{pid}/stat").exists():
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] == "Z":
                return False
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def _measure(checkpoint, configurations, *, phase, cpus, deadline, workers, specs,
             worker_target=_position_worker):
    context = mp.get_context("spawn")
    messages, barrier = context.Queue(), context.Barrier(workers)
    processes, records, active, done, child_pids = [], [], {}, {}, set()
    error = None
    config = deepcopy(configurations)
    for item in config.values():
        item.update(seed=PREFLIGHT_SEED, solver_threads=12)
    names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {name: os.environ.get(name) for name in names}
    try:
        for name in names:
            os.environ[name] = "1"
        for worker in range(workers):
            allocation = cpus[12 * worker:12 * (worker + 1)]
            if len(allocation) != 12:
                raise ValueError("Preflight worker allocation would oversubscribe the host")
            process = context.Process(target=worker_target, args=(str(checkpoint), config,
                specs, allocation, worker, phase, barrier, messages, deadline))
            process.start()
            processes.append(process)
        while len(done) < workers:
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError("Preflight exhausted its bounded task budget")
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
            if event == "children":
                child_pids.update(map(int, value))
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
        for process in processes:
            process.join(timeout=.2)
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            # Each worker created its own session; kill only that owned group.
            if process.pid is not None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if process.is_alive():
                process.kill()
            process.join(timeout=2)
        wait_until = time.monotonic() + 2
        while any(_pid_running(pid) for pid in child_pids) and time.monotonic() < wait_until:
            time.sleep(.01)
        stopped = (all(not process.is_alive() for process in processes)
                   and not any(_pid_running(pid) for pid in child_pids))
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        messages.close()
        messages.cancel_join_thread()
    return dict(phase=phase, workers=workers, threads=12, records=records,
        workers_stopped=stopped, rollout_cleanup_verified=all(
            value.get("rollout_workers_stopped") is True for value in done.values()) and len(done) == workers,
        rollout_child_pids=sorted(child_pids), error=error)


def assess_measurements(measurements, config):
    """Never use poker winnings or lower thresholds to admit the experiment."""
    failures, by_phase = [], {}
    expected = {"production": (2, 6), "historical_reference": (1, 1), "late_parity": (2, 8)}
    for measurement in measurements:
        phase = measurement["phase"]
        if phase in by_phase or phase not in expected:
            failures.append("Unknown or duplicate qualification phase: " + phase)
        by_phase[phase] = measurement.get("records", [])
        workers, count = expected.get(phase, (0, 0))
        if measurement.get("error"):
            failures.append(phase + ": " + measurement["error"])
        if measurement.get("workers") != workers or len(measurement.get("records", [])) != count:
            failures.append(phase + ": incomplete fixed-position measurements")
        if measurement.get("workers_stopped") is not True or measurement.get("rollout_cleanup_verified") is not True:
            failures.append(phase + ": match/rollout worker shutdown unverified")
        for record in measurement.get("records", []):
            label, d = phase + "/" + record["position"], record["diagnostics"]
            wall = record.get("wall_seconds", math.nan)
            if not math.isfinite(wall) or wall > 60. + MEASUREMENT_SLOP_SECONDS:
                failures.append(label + ": decision exceeded practical allowance")
            if not record.get("immutable_actual_commit_verified") or not record.get("normalized_legal_policy_verified"):
                failures.append(label + ": policy/commit integrity unverified")
            if d.get("stop_finalization_time_limit", 0):
                failures.append(label + ": candidate lost during finalization")
            if phase == "production":
                if d.get("flop_searched_decisions", 0) + d.get("flop_fallback_decisions", 0) != 1:
                    failures.append(label + ": flop decision disposition missing")
                if d.get("flop_backend_pending_minibatch", 0):
                    failures.append(label + ": incomplete update remained pending")
                if d.get("flop_searched_decisions", 0):
                    if d.get("flop_actual_bucket_updates", 0) < config["early_min_updates"]:
                        failures.append(label + ": actual-hand support below acceptance threshold")
                    if d.get("flop_completed_batches", 0) < config["early_min_updates"]:
                        failures.append(label + ": insufficient complete learning rounds")
                    coverage = d.get("flop_branch_coverage_min_sum", math.nan)
                    if not math.isfinite(coverage) or coverage < config["flop_branch_min_coverage"]:
                        failures.append(label + ": consequential branch support below acceptance threshold")
                    ess = d.get("flop_branch_ess_min_sum", math.nan)
                    if not math.isfinite(ess) or ess < 0:
                        failures.append(label + ": consequential branch ESS invalid")
                    actual_ess = d.get("flop_actual_bucket_ess", math.nan)
                    if not math.isfinite(actual_ess) or actual_ess < config["flop_branch_min_ess"]:
                        failures.append(label + ": actual-hand ESS below acceptance threshold")
                    certificate = record.get("branch_certificate") or {}
                    if certificate.get("support_passed") is not True or certificate.get("stability_passed") is not True:
                        failures.append(label + ": branch admission certificate did not pass")
                    if d.get("flop_stability_checks", 0) < config["flop_stability_window"] + 1:
                        failures.append(label + ": insufficient strategy stability checks")
                    tv = d.get("flop_stability_tv_max_sum", math.inf)
                    if not math.isfinite(tv) or tv > config["flop_stability_tolerance"]:
                        failures.append(label + ": root strategy did not stabilize")
    if set(by_phase) != set(expected):
        failures.append("Missing required qualification phase")
    accepted = {}
    for worker in range(2):
        rows = [r for r in by_phase.get("production", []) if r["worker_id"] == worker]
        if {r["position"] for r in rows} != {spec["name"] for spec in FLOP_POSITIONS}:
            failures.append(f"worker{worker}: fixed flop positions missing or duplicated")
        accepted[str(worker)] = sum(r["diagnostics"].get("flop_searched_decisions", 0) for r in rows)
        if accepted[str(worker)] < 1:
            failures.append(f"worker{worker}: all fixed flop positions fell back")
        if not any(r["diagnostics"].get("flop_rollout_peak_active_workers", 0) >= 2
                   and r["diagnostics"].get("flop_rollout_worker_tasks", 0) >= 2
                   and r["diagnostics"].get("flop_rollout_worker_cpu_seconds", 0.) > 0 for r in rows):
            failures.append(f"worker{worker}: genuine child-process rollout work unverified")
    parity = []
    for worker in range(2):
        for spec in LATE_POSITIONS:
            rows = [r for r in by_phase.get("late_parity", [])
                    if r["worker_id"] == worker and r["position"] == spec["name"]]
            arms = {r["arm"]: r for r in rows}
            if len(rows) != 2 or set(arms) != {"balanced_flop", "parallel"}:
                failures.append(f"worker{worker}/{spec['name']}: late parity observation missing")
                continue
            candidate, control = arms["balanced_flop"], arms["parallel"]
            for row in rows:
                if row["diagnostics"].get("late_completed_iterations", 0) != LATE_PARITY_ITERATIONS:
                    failures.append(f"worker{worker}/{spec['name']}: late parity did not finish fixed work")
                if row["diagnostics"].get("searched_decisions", 0) != 1:
                    diagnostics = row["diagnostics"]
                    reasons = {key: value for key, value in diagnostics.items()
                               if value and (key.startswith("late_rejected_")
                                             or key.startswith("river_rejected_")
                                             or key.startswith("stop_"))}
                    coverage = {key: diagnostics[key] for key in (
                        "late_completed_iterations", "parallel_backend_turn_distinct_boards",
                        "parallel_backend_turn_boards_at_least_four_sweeps") if key in diagnostics}
                    failures.append(f"worker{worker}/{spec['name']}/{row['arm']}: "
                        f"late reference fell back; rejection_counters={reasons}, coverage={coverage}")
            actions = set(candidate["probabilities"]) | set(control["probabilities"])
            difference = max(abs(candidate["probabilities"].get(action, 0.)
                                 - control["probabilities"].get(action, 0.)) for action in actions)
            parity.append(dict(worker_id=worker, position=spec["name"], max_action_difference=difference))
            if not math.isfinite(difference) or difference > 1e-10:
                failures.append(f"worker{worker}/{spec['name']}: unchanged late-street policies differ")
    historical = by_phase.get("historical_reference", [])
    baseline_rate = (historical[0]["diagnostics"].get("flop_completed_batches", 0.)
                     / max(historical[0]["wall_seconds"], 1e-9)) if len(historical) == 1 else None
    candidate_rates = [r["diagnostics"].get("flop_completed_batches", 0.) / max(r["wall_seconds"], 1e-9)
                       for r in by_phase.get("production", []) if r["position"] == FLOP_POSITIONS[0]["name"]]
    return dict(status="PASS" if not failures else "FAIL", admission_gate_passed=not failures,
        failures=failures, accepted_fixed_flops_by_worker=accepted, late_parity=parity,
        late_parity_iterations=LATE_PARITY_ITERATIONS,
        throughput=dict(historical_batches_per_second=baseline_rate,
            concurrent_candidate_batches_per_second=candidate_rates, performance_gate=False,
            caveat="Different estimators, representations and admission gates: descriptive throughput only."),
        interpretation="Correctness, deployment and lifecycle checks; no convergence or playing-strength guarantee.")


def verify_admission_rules():
    """A weak consequential sibling must fail even when another is mature."""
    from types import SimpleNamespace
    from .balanced_flop_admission import branch_certificate, strategy_snapshot
    from .flop_rollouts import FlopTree
    from .modicum import HANDS
    labels = np.arange(len(HANDS)) % 2
    nodes = [dict(kind="decision", player=0, children=[1, 2]),
             dict(kind="decision", player=1, children=[3, 4]),
             dict(kind="decision", player=1, children=[3, 4]),
             dict(kind="terminal", value=0.), dict(kind="terminal", value=0.)]
    tree = FlopTree(nodes, {i: np.full((2, 2), .5) for i in range(3)}, {}, [1, 2], labels, ())
    config = SimpleNamespace(early_buckets=2, early_min_updates=16,
        flop_branch_min_ess=8., flop_branch_min_coverage=.7,
        flop_branch_min_reach=.02, flop_stability_window=3, flop_stability_tolerance=.12)
    class TinySolver:
        weak = None
        changed = False
        def strategy(self, index):
            return np.tile([.9, .1] if self.changed and index == 0 else [.5, .5], (2, 1))
        def counts(self, index):
            counts = np.full(2, 0 if index == self.weak else 32)
            return dict(regret_updates=counts, average_updates=counts)
        def support(self, index):
            counts = np.full(2, 0 if index == self.weak else 32.)
            return dict(regret_ess=counts, average_ess=counts)
    solver = TinySolver()
    reach = np.full((2, len(HANDS)), 1. / len(HANDS))
    history = [strategy_snapshot(solver, tree) for _ in range(4)]
    accepted = branch_certificate(solver, tree, reach, config, history)
    if not accepted["support_passed"] or not accepted["stability_passed"]:
        raise AssertionError("Mature stable synthetic branches were rejected")
    solver.weak = 1
    rejected = branch_certificate(solver, tree, reach, config, history)
    if rejected["support_passed"] or rejected["coverage_min"] != 0.:
        raise AssertionError("A mature sibling hid an unsupported consequential branch")
    solver.weak, solver.changed = None, True
    unstable = branch_certificate(solver, tree, reach, config, history)
    if unstable["stability_passed"]:
        raise AssertionError("An unstable supported root strategy passed admission")
    insufficient = branch_certificate(solver, tree, reach, config, history[:2])
    if insufficient["stability_passed"]:
        raise AssertionError("Too few spaced snapshots passed stability admission")
    return dict(status="VERIFIED", mature_stable_branches_pass=True,
        unsupported_consequential_sibling_rejected=True, unstable_strategy_rejected=True,
        insufficient_snapshot_history_rejected=True)


def verify_adapters(checkpoint, configurations, *, deadline):
    """Independent chance enumeration, scalar stepping, blockers and gates.

    Exact serial/parallel equality checks the implementation. Independent pair
    samples check its mean against IID rollouts, with an uncertainty-scaled
    discrepancy bound; this does not certify strategic accuracy of P368 leaves.
    """
    from dataclasses import replace
    import random
    import torch
    from .advanced_search import balanced_sampler
    from .balanced_flop_buckets import potential_hand_buckets, potential_features
    from .balanced_flop_search import stratified_private_deals
    from .balanced_flop_validation import verify_public_constraint
    from .balanced_flop_rollouts import (BalancedContinuations, stratified_turn_pair,
        get_worker_pool, shutdown_worker_pools)
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .flop_rollouts import BatchedContinuations, build_tree
    from .game import load_hunl_game
    from .modicum import BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX
    from .search_cfr import SearchBudgetExpired
    torch.set_num_threads(1)
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload["game"]["action_menu"])
    blueprint = LoadedHUNLPolicy(game, checkpoint)
    config = configurations["balanced_flop"]
    records, failures, scalar_errors, blocker_samples = [], [], [], 0
    pool = None
    try:
        # Enumerate the randomization law instead of trusting a Monte Carlo
        # frequency test. Each pair member must have exactly uniform marginal.
        for count in (2, 3, 44, 45, 48, 49):
            cards = tuple(range(count))
            pairs = np.asarray([stratified_turn_pair(cards, offset) for offset in range(2 * count)])
            for column in range(2):
                if not np.array_equal(np.bincount(pairs[:, column], minlength=count), np.full(count, 2)):
                    raise AssertionError("Balanced chance samples do not have uniform marginals")
            if np.any(pairs[:, 0] == pairs[:, 1]):
                raise AssertionError("Balanced two-sample chance block repeated its public card")
        admission = verify_admission_rules()
        public_constraint = verify_public_constraint()
        if public_constraint["status"] != "VERIFIED":
            raise AssertionError("Constrained native public-policy solver failed independent verification")
        pool = get_worker_pool(2, action_menu=game.action_menu, deadline=deadline,
                               feature_encoder_metadata=blueprint.feature_encoder.metadata())
        for spec in FLOP_POSITIONS[:2]:
            state = fixed_position(game, spec)
            view = state.decision_view()
            oracle = BlueprintOracle(blueprint, 100000)
            oracle.deadline = deadline
            compatible = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
            prior = dict(zip(map(int, compatible), oracle.many([
                replace(view, hole_cards=HANDS[index]) for index in compatible])))
            labels = potential_hand_buckets(view, prior, config["early_buckets"], deadline=deadline)
            expected_valid = ~np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
            if not np.array_equal(labels >= 0, expected_valid) or not np.all(labels[expected_valid] < config["early_buckets"]):
                raise AssertionError("Private representation lost blocker validity or its bounded label count")
            changed_hero = replace(view, hole_cards=HANDS[int(compatible[-1])])
            other = potential_hand_buckets(changed_hero, prior, config["early_buckets"], deadline=deadline)
            if not np.array_equal(labels, other):
                raise AssertionError("Private abstraction depends on the actual hero holding")
            _, features = potential_features(view.board_cards, prior, deadline=deadline)
            if not np.isfinite(features).all() or features.shape[1] <= 14:
                raise AssertionError("Potential/policy feature representation is missing or nonfinite")
            reach = np.random.default_rng(PREFLIGHT_SEED).uniform(.01, 1., (2, len(HANDS)))
            reach[:, ~expected_valid] = 0.
            samplers = []
            for actor in (0, 1):
                sampler = balanced_sampler(game, state, reach, actor, labels)
                samplers.append(sampler)
                support = sampler.proposal > 0
                if np.any((sampler.marginal > 0) & ~support):
                    raise AssertionError("Private proposal omitted target support")
                np.testing.assert_allclose(sampler.proposal[support] *
                    (sampler.marginal[support] / sampler.proposal[support]), sampler.marginal[support], atol=1e-14)
            for batch in range(2):
                draws = stratified_private_deals(samplers, 64, random.Random(PREFLIGHT_SEED + batch), batch)
                for number, (sample, weight) in enumerate(draws):
                    actor = (batch + number) % 2
                    sampler = samplers[actor]
                    holding = HAND_INDEX[tuple(sorted(sample._cards[2 * actor:2 * actor + 2]))]
                    expected = sampler.marginal[holding] / sampler.proposal[holding]
                    if (len(set(sample._cards)) != len(sample._cards) or not math.isfinite(weight)
                            or weight <= 0 or abs(weight - expected) > 1e-12):
                        raise AssertionError("Private deal violates blockers or importance sampling identity")
                    blocker_samples += 1
            tree = build_tree(state, oracle, reach, labels, prior, deadline=deadline,
                              buckets=config["early_buckets"])
            boundary = next(node["boundary"] for node in tree.nodes if node["kind"] == "boundary")
            requests = np.asarray([[0, boundary, c0, c1] for c0 in range(4) for c1 in range(4)], dtype=np.int64)
            evaluator = BalancedContinuations(oracle, tree, seed=PREFLIGHT_SEED,
                repetitions=2, deadline=deadline, workers=2, pool=pool)
            actual = evaluator.evaluate([state], requests, nonce=23)
            expected = evaluator.serial_reference([state], requests, nonce=23)
            difference = float(np.max(np.abs(actual - expected)))
            scalar_errors.append(difference)
            if difference > 1e-8:
                failures.append(spec["name"] + ": subprocess payoff differs from sequential reference")
            # IID reference has a separate seed, and does not call the new
            # stratified rollout generation or parallel orchestration code.
            pair_means = []
            for nonce in range(16):
                pair_means.append(evaluator.evaluate([state], requests, nonce=1000 + nonce))
            pair_means = np.asarray(pair_means)
            iid = BatchedContinuations(oracle, tree, seed=PREFLIGHT_SEED + 301,
                                       repetitions=128, deadline=deadline)
            iid_values = iid.evaluate([state], requests, nonce=97)
            for index, request in enumerate(requests):
                reference = iid.last_estimates[tuple(map(int, request))]
                mean = float(pair_means[:, index].mean())
                variance = float(pair_means[:, index].var(ddof=1) / len(pair_means))
                se = math.sqrt(variance + reference["variance_of_mean_bb2"])
                difference = mean - float(iid_values[index])
                passed = abs(difference) <= 5. * se + .5
                pair_variance = float(pair_means[:, index].var(ddof=1))
                iid_two_draw_variance = float(reference["variance_of_mean_bb2"] * 64.)
                records.append(dict(position=spec["name"], choices=list(map(int, request[2:])),
                    stratified_pair_mean_bb=mean, iid_mean_bb=float(iid_values[index]),
                    independent_pair_blocks=len(pair_means), iid_samples=128,
                    difference_bb=difference, combined_standard_error_bb=se,
                    observed_stratified_pair_variance_bb2=pair_variance,
                    estimated_iid_two_draw_variance_bb2=iid_two_draw_variance,
                    observed_variance_ratio=(pair_variance / iid_two_draw_variance
                                             if iid_two_draw_variance > 0 else None),
                    threshold_bb=5. * se + .5, passed=passed))
                if not passed:
                    failures.append(spec["name"] + ": independent IID payoff comparison failed")
            evaluator.deadline = time.monotonic() - 1.
            try:
                evaluator.evaluate([state], requests, nonce=9999)
            except SearchBudgetExpired:
                pass
            else:
                raise AssertionError("Expired rollout evaluation returned a completed payoff vector")
        stopped = shutdown_worker_pools() is True
        if not stopped:
            raise AssertionError("Adapter validation left child processes running")
        return dict(status="VERIFIED" if not failures else "FAILED", failures=failures,
            exact_uniform_turn_marginals=True, independent_scalar_parallel_identity=True,
            max_scalar_error_bb=max(scalar_errors), independent_iid_comparisons=records,
            blocker_valid_samples=blocker_samples, full_support_importance_weights_verified=True,
            abstraction_hero_independence_verified=True, finite_potential_and_policy_features=True,
            expired_payoffs_rejected=True, workers_stopped=stopped, admission=admission,
            public_constraint=public_constraint,
            inference="Estimator/correctness checks only; no continuation-model accuracy or strength guarantee.")
    finally:
        shutdown_worker_pools()


def run_preflight(checkpoint, output, *, max_seconds=MAX_PREFLIGHT_SECONDS,
                  solver_threads=12, configurations=None):
    from .balanced_flop_evaluate import default_configurations
    from .checkpointing import sha256_file
    from . import flop_solver, parallel_range_search
    if solver_threads != 12 or not math.isfinite(max_seconds) or not 0 < max_seconds <= MAX_PREFLIGHT_SECONDS:
        raise ValueError("Qualification requires 12 threads and at most a 900-second budget")
    started = time.monotonic()
    deadline = started + max_seconds
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    target = output / "engineering_preflight.json"
    if target.exists():
        raise FileExistsError("Preflight already exists; no automatic rerun")
    config = default_configurations() if configurations is None else deepcopy(configurations)
    report = dict(status="FAIL", admission_gate_passed=False, revision=PREFLIGHT_REVISION,
        checkpoint_sha256=sha256_file(checkpoint), seed=PREFLIGHT_SEED,
        maximum_seconds=max_seconds, decision_seconds=60., positions=list(POSITIONS),
        late_parity_iterations=LATE_PARITY_ITERATIONS,
        fixed_positions_are_not_pilot_hands=True, workers_stopped=True, measurements=[],
        minimum_accepted_flops_per_worker=1, sample_adaptation=False,
        measurement_tolerance_seconds=MEASUREMENT_SLOP_SECONDS,
        measurement_tolerance_scope="Measurement/scheduling only; every policy receives a strict 60-second deadline.")
    try:
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            raise RuntimeError("Production qualification requires verifiable Linux affinity")
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus) < 24:
            raise RuntimeError("Production qualification requires the approved 24-vCPU allocation")
        report["available_cpu_affinity"] = cpus
        backends = {}
        for name, backend in (("parallel", parallel_range_search), ("flop", flop_solver)):
            if time.monotonic() >= deadline:
                raise TimeoutError("Backend qualification exceeded remaining budget")
            verified = backend.verify_backend()
            if verified.get("status") != "VERIFIED":
                raise ValueError(name + " backend failed independent numerical checks")
            backends[name] = verified
        report["backends"] = backends
        _write_json(output / "backend_verification.json", dict(status="VERIFIED", backends=backends))
        report["adapter_validation"] = verify_adapters(checkpoint, config, deadline=deadline)
        if report["adapter_validation"].get("status") != "VERIFIED":
            raise ValueError("Flop adapter validation failed")
        for phase, workers, specs in (("production", 2, FLOP_POSITIONS),
                ("historical_reference", 1, FLOP_POSITIONS[:1]), ("late_parity", 2, LATE_POSITIONS)):
            measurement = _measure(checkpoint, config, phase=phase, workers=workers,
                                   specs=specs, cpus=cpus, deadline=deadline)
            report["measurements"].append(measurement)
            report["workers_stopped"] &= measurement["workers_stopped"]
            _write_json(target, report)
            if measurement.get("error") or not measurement["workers_stopped"]:
                raise RuntimeError(measurement.get("error") or "Preflight workers failed to stop")
        report.update(assess_measurements(report["measurements"], config["balanced_flop"]))
    except BaseException as exc:
        report.update(status="FAIL", admission_gate_passed=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        try:
            from .balanced_flop_rollouts import shutdown_worker_pools
            report["workers_stopped"] &= shutdown_worker_pools() is True
        except BaseException as exc:
            report.update(status="FAIL", admission_gate_passed=False, workers_stopped=False,
                          shutdown_error=f"{type(exc).__name__}: {exc}")
        report["elapsed_seconds"] = time.monotonic() - started
        _write_json(target, report)
    return report


def run(checkpoint, configurations, output, deadline):
    return run_preflight(checkpoint, output, configurations=configurations,
        max_seconds=min(MAX_PREFLIGHT_SECONDS, deadline - time.monotonic()))
