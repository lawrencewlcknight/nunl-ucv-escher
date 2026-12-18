"""Parallel rollout law, private information, atomic abort, and worker lifetime."""
from collections import Counter
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher.balanced_flop_rollouts import (
    BalancedContinuations, ContinuationWorkerPool, get_worker_pool,
    rollout_randomness, shutdown_worker_pools, stratified_turn_pair,
)
from hunl_escher.flop_rollouts import BatchedContinuations
from hunl_escher.game import load_hunl_game
from hunl_escher.search_cfr import SearchBudgetExpired


class LocalOracle:
    """Must stay in the parent; deliberately cannot be pickled."""
    def __init__(self):
        self.pid = os.getpid()
        self.rows = 0

    def __getstate__(self):
        raise AssertionError("The blueprint must never be pickled into workers")

    def many(self, views):
        assert os.getpid() == self.pid
        result = []
        for view in views:
            assert len(view.hole_cards) == 2
            assert not set(view.hole_cards).intersection(view.board_cards)
            assert not hasattr(view, "_cards")
            values = {a: (7. if a == 1 else 1.) for a, legal in enumerate(view.legal_mask) if legal}
            mass = sum(values.values())
            result.append({a: p / mass for a, p in values.items()})
        self.rows += len(views)
        return result


def position(holes=(48, 49, 0, 1)):
    state = load_hunl_game().new_initial_state()
    for card in holes:
        state.apply_action(card)
    cards = iter((12, 17, 22))
    while state.is_chance_node() or state.decision_view().street < 1:
        state.apply_action(next(cards) if state.is_chance_node() else 1)
    return state


def requests():
    return np.asarray([[0, 0, a, b] for a in range(4) for b in range(4)] + [[0, 0, 0, 0]])


def tree():
    return SimpleNamespace(boundaries={0: (1, 1)})


def neural_oracle():
    import torch
    from hunl_escher.features import HUNLFeatureEncoder
    from hunl_escher.modicum import BlueprintOracle
    torch.set_num_threads(1)
    encoder = HUNLFeatureEncoder()
    torch.manual_seed(41)
    model = torch.nn.Linear(encoder.policy_size, encoder.action_size).eval()
    blueprint = SimpleNamespace(feature_encoder=encoder, model=model, _torch=torch)
    return BlueprintOracle(blueprint, capacity=1000)


def test_worker_feature_matrix_and_policies_are_exact_parent_encoder_equivalent(monkeypatch):
    import hunl_escher.balanced_flop_rollouts as module
    from hunl_escher.modicum import BlueprintOracle
    oracle = neural_oracle()
    original = module.encoded_blueprint_policies
    checked = []

    def validated(parent, views, features):
        expected = np.stack([parent.blueprint.feature_encoder.encode_decision(view) for view in views])
        np.testing.assert_array_equal(features, expected)
        assert all(not hasattr(view, "_cards") and len(view.hole_cards) == 2 for view in views)
        reference = BlueprintOracle(parent.blueprint, 1000).many(views)
        actual = original(parent, views, features)
        # Ready-worker batching can change GEMM batch shapes and cache hits.
        # Features are bit-exact; float32 neural probabilities agree within
        # rounding tolerance, without changing masks or the frozen model.
        for row, expected_row in zip(actual, reference):
            assert row.keys() == expected_row.keys()
            np.testing.assert_allclose(list(row.values()), list(expected_row.values()),
                                       rtol=1e-6, atol=1e-7)
        checked.append(len(views))
        return actual

    monkeypatch.setattr(module, "encoded_blueprint_policies", validated)
    state = position()
    evaluator = BalancedContinuations(oracle, tree(), seed=19, repetitions=2,
                                     workers=2, uncertainty_stride=0)
    actual = evaluator.evaluate([state], requests(), nonce=5)
    expected = evaluator.serial_reference([state], requests(), nonce=5)
    np.testing.assert_array_equal(actual, expected)
    assert sum(checked) > 0
    metrics = evaluator.diagnostics()
    assert metrics["feature_encoded_rows"] > 0 and metrics["feature_encoding_seconds"] > 0
    # An already encoded pool remains usable by a generic parent oracle too.
    generic = BalancedContinuations(LocalOracle(), tree(), seed=19, repetitions=2,
                                    workers=2, uncertainty_stride=0, pool=evaluator.pool)
    np.testing.assert_array_equal(generic.evaluate([state], requests(), nonce=5),
                                 generic.serial_reference([state], requests(), nonce=5))


def test_encoded_parent_inference_preserves_small_cache_eviction_and_rejects_invalid_rows():
    from dataclasses import replace
    from hunl_escher.modicum import BlueprintOracle
    from hunl_escher.balanced_flop_rollouts import encoded_blueprint_policies
    oracle = neural_oracle()
    reference = BlueprintOracle(oracle.blueprint, capacity=1)
    oracle.capacity = 1
    view = position().decision_view()
    views = [view, replace(view, hole_cards=(2, 3)), view]
    features = np.stack([oracle.blueprint.feature_encoder.encode_decision(item) for item in views])
    assert encoded_blueprint_policies(oracle, views, features) == reference.many(views)
    assert oracle.rows == reference.rows == 2 and list(oracle.cache) == list(reference.cache)
    assert encoded_blueprint_policies(oracle, views, features) == reference.many(views)
    assert oracle.rows == reference.rows == 3
    for invalid in (features.astype(np.float64), features[:, :-1], features * np.nan):
        with pytest.raises(ValueError, match="feature matrix"):
            encoded_blueprint_policies(oracle, views, invalid)


def test_encoded_inference_timeout_discards_batch_and_reuses_workers():
    oracle = neural_oracle()
    pool = get_worker_pool(2, action_menu=position().get_game().action_menu,
                           feature_encoder_metadata=oracle.blueprint.feature_encoder.metadata())
    pids = pool.worker_pids
    evaluator = BalancedContinuations(oracle, tree(), seed=19, repetitions=2,
                                     workers=2, uncertainty_stride=0, pool=pool)
    # Expire during the parent network call after children have produced exact
    # features, exercising cancellation of the new message type.
    calls = []
    def slow_forward(module, args):
        calls.append(True)
        evaluator.deadline = time.monotonic() + .02
        time.sleep(.03)
    handle = oracle.blueprint.model.register_forward_pre_hook(slow_forward)
    evaluator.deadline = time.monotonic() + 5.
    try:
        with pytest.raises(SearchBudgetExpired):
            evaluator.evaluate([position()], requests(), nonce=5)
    finally:
        handle.remove()
    assert calls and evaluator.rollouts == 0 and evaluator.last_estimates == {}
    assert pool.worker_pids == pids and all(p.is_alive() for p in pool.processes)
    evaluator.deadline = float("inf")
    assert np.isfinite(evaluator.evaluate([position()], requests(), nonce=6)).all()
    assert pool.worker_pids == pids


@pytest.fixture(autouse=True)
def cleanup():
    yield
    assert shutdown_worker_pools()


def test_odd_deck_strata_have_exact_uniform_marginals_and_correct_blockers():
    blocked = (48, 49, 0, 1, 12, 17, 22)
    remaining = tuple(c for c in range(52) if c not in blocked)
    pairs = [stratified_turn_pair(remaining, offset) for offset in range(90)]
    assert all(a != b for a, b in pairs)
    assert Counter(a for a, _ in pairs) == Counter({c: 2 for c in remaining})
    assert Counter(b for _, b in pairs) == Counter({c: 2 for c in remaining})
    # Any payoff's expectation is preserved. For this ordered, linear payoff,
    # the paired estimator has lower variance than two independent draws.
    payoffs = {c: i for i, c in enumerate(remaining)}
    means = np.asarray([(payoffs[a] + payoffs[b]) / 2 for a, b in pairs])
    assert means.mean() == np.mean(list(payoffs.values()))
    assert means.var() < np.var(list(payoffs.values())) / 2


def test_decks_are_blocker_valid_fresh_and_audit_preserves_primary_streams():
    cards = (48, 49, 0, 1, 12, 17, 22)
    kwargs = dict(seed=19, nonce=5, sample=0, boundary=0, repetitions=2)
    primary = rollout_randomness(cards, **kwargs)
    audited = rollout_randomness(cards, **kwargs, audit=True)
    assert primary == audited[:2] and len(audited) == 4
    assert primary != rollout_randomness(cards, **{**kwargs, "nonce": 6})
    for deck, seeds in audited:
        assert len(deck) == len(set(deck)) == 45
        assert set(deck).isdisjoint(cards)
        assert len(seeds) == 2
    assert primary[0][0][0] != primary[1][0][0]


def test_unstratified_processes_match_existing_batched_rollout_law_exactly():
    state, oracle = position(), LocalOracle()
    baseline = BatchedContinuations(oracle, tree(), seed=19, repetitions=3)
    parallel = BalancedContinuations(oracle, tree(), seed=19, repetitions=3,
        workers=2, stratified_turns=False, uncertainty_stride=0)
    expected = baseline.evaluate([state], requests(), nonce=5)
    actual = parallel.evaluate([state], requests(), nonce=5)
    np.testing.assert_array_equal(actual, expected)
    assert parallel.last_estimates.keys() == baseline.last_estimates.keys()
    for key in parallel.last_estimates:
        assert parallel.last_estimates[key]["variance_of_mean_bb2"] == pytest.approx(
            baseline.last_estimates[key]["variance_of_mean_bb2"])
    assert parallel.rollouts == 48 and parallel.unique_requests == 16
    assert parallel.peak_active_workers == 2 and parallel.worker_cpu_seconds > 0
    assert oracle.rows > 0


def test_parallel_matches_scalar_with_multiple_private_samples_and_boundaries():
    first, second = position(), position((2, 3, 44, 45))
    allin = first.get_game().action_menu.index("all_in")
    public_tree = SimpleNamespace(boundaries={0: (1, 1), 1: (allin, 1)})
    keys = np.asarray([[sample, boundary, a, b]
        for sample in range(2) for boundary in range(2) for a in range(4) for b in range(4)])
    oracle = LocalOracle()
    sequential = BalancedContinuations(oracle, public_tree, seed=31, repetitions=4,
                                     workers=2, uncertainty_stride=0)
    parallel = BalancedContinuations(oracle, public_tree, seed=31, repetitions=4,
                                   workers=2, uncertainty_stride=0)
    expected = sequential.serial_reference([first, second], keys, nonce=9)
    actual = parallel.evaluate([first, second], keys, nonce=9)
    np.testing.assert_array_equal(actual, expected)
    assert parallel.last_estimates == sequential.last_estimates
    assert parallel.diagnostics()["worker_count"] == 2
    assert parallel.worker_tasks >= 2 and parallel.peak_active_workers == 2


def test_uncertainty_uses_independent_pair_means_and_never_changes_primary():
    state, oracle = position(), LocalOracle()
    primary = BalancedContinuations(oracle, tree(), seed=919, repetitions=2,
                                   workers=2, uncertainty_stride=0)
    audited = BalancedContinuations(oracle, tree(), seed=919, repetitions=2,
                                   workers=2, uncertainty_stride=1)
    four = BalancedContinuations(oracle, tree(), seed=919, repetitions=4,
                                workers=2, uncertainty_stride=0)
    expected = primary.evaluate([state], requests(), nonce=13)
    actual = audited.evaluate([state], requests(), nonce=13)
    four_values = four.evaluate([state], requests(), nonce=13)
    np.testing.assert_array_equal(actual, expected)
    assert audited.rollouts == 64 and primary.rollouts == 32
    assert audited.mcse_count == 16 and primary.mcse_count == 0
    for i, key in enumerate(audited.last_estimates):
        row = audited.last_estimates[key]
        assert row["samples"] == row["audit_samples"] == 2
        assert row["independent_primary_units"] == 1
        # Four draw mean = (primary pair mean + audit pair mean)/2.
        independent_audit = 2 * four_values[i] - expected[i]
        assert row["variance_of_mean_bb2"] == pytest.approx(
            (expected[i] - independent_audit) ** 2 / 2)
        assert four.last_estimates[key]["variance_of_mean_bb2"] == pytest.approx(
            row["variance_of_mean_bb2"] / 2)


def test_pool_reused_across_evaluators_and_closed_with_join():
    state, oracle = position(), LocalOracle()
    pool = get_worker_pool(2, action_menu=state.get_game().action_menu)
    pids = pool.worker_pids
    for nonce in (1, 2):
        evaluator = BalancedContinuations(oracle, tree(), seed=7, workers=2)
        evaluator.evaluate([state], requests(), nonce=nonce)
        assert evaluator.pool is pool and evaluator.pool.worker_pids == pids
        assert evaluator.close() and not pool.closed
    assert get_worker_pool(2) is pool
    assert shutdown_worker_pools() and pool.closed
    assert all(not process.is_alive() and process.exitcode is not None for process in pool.processes)


def test_deadline_discards_entire_batch_and_reuses_idle_workers():
    state = position()
    pool = get_worker_pool(2, action_menu=state.get_game().action_menu)
    pids = pool.worker_pids
    class SlowOracle(LocalOracle):
        called = False
        def many(self, views):
            self.called = True
            time.sleep(.25)
            return super().many(views)
    oracle = SlowOracle()
    evaluator = BalancedContinuations(oracle, tree(), seed=19, workers=2,
        uncertainty_stride=0, deadline=time.monotonic() + .2)
    started = time.monotonic()
    with pytest.raises(SearchBudgetExpired):
        evaluator.evaluate([state], requests(), nonce=5)
    assert oracle.called, "Deadline must expire during work, not before dispatch"
    assert time.monotonic() - started < 1.
    assert evaluator.last_estimates == {}
    assert evaluator.rollouts == evaluator.unique_requests == evaluator.mcse_count == 0
    assert evaluator.aborted_evaluations == 1
    assert not pool.closed and not pool.busy and pool.worker_pids == pids
    following = BalancedContinuations(LocalOracle(), tree(), seed=19, workers=2,
        uncertainty_stride=0, deadline=time.monotonic() + 10.)
    assert len(following.evaluate([state], requests(), nonce=6)) == 17
    assert pool.worker_pids == pids


def test_oracle_failure_closes_all_children_without_partial_commit():
    class BrokenOracle(LocalOracle):
        def many(self, views):
            raise RuntimeError("test central inference failure")
    state = position()
    evaluator = BalancedContinuations(BrokenOracle(), tree(), seed=19, workers=2)
    with pytest.raises(RuntimeError, match="central inference failure"):
        evaluator.evaluate([state], requests(), nonce=5)
    assert evaluator.pool.closed and all(not p.is_alive() for p in evaluator.pool.processes)
    assert evaluator.last_estimates == {} and evaluator.rollouts == 0
    assert get_worker_pool(2) is not evaluator.pool


def test_dead_worker_closes_siblings_and_does_not_hang():
    state = position()
    pool = get_worker_pool(2, action_menu=state.get_game().action_menu)
    class KillingOracle(LocalOracle):
        def many(self, views):
            pool.processes[0].kill()
            pool.processes[0].join(timeout=1.)
            return super().many(views)
    evaluator = BalancedContinuations(KillingOracle(), tree(), seed=19, workers=2,
                                     deadline=time.monotonic() + 5.)
    with pytest.raises((RuntimeError, EOFError, BrokenPipeError, ConnectionResetError)):
        evaluator.evaluate([state], requests(), nonce=5)
    assert pool.closed and all(not p.is_alive() for p in pool.processes)
    assert evaluator.rollouts == 0 and evaluator.last_estimates == {}


def test_validation_limits_and_empty_batch_do_not_create_children():
    state, oracle = position(), LocalOracle()
    evaluator = BalancedContinuations(oracle, tree(), seed=1, workers=2, max_total_worlds=2)
    with pytest.raises(MemoryError, match="world limit"):
        evaluator.evaluate([state], requests(), nonce=1)
    with pytest.raises(ValueError, match="integer"):
        evaluator.evaluate([state], np.asarray([[0., 0., 0., 0.]]), nonce=1)
    with pytest.raises(ValueError, match="Unknown"):
        evaluator.evaluate([state], np.asarray([[0, 0, 4, 0]]), nonce=1)
    assert len(evaluator.evaluate([state], np.empty((0, 4), dtype=int), nonce=1)) == 0
    assert evaluator.pool.worker_pids == ()
    with pytest.raises(ValueError, match="even"):
        BalancedContinuations(oracle, tree(), seed=1, repetitions=3)


def _parent_death_host(pipe):
    game = load_hunl_game()
    pool = get_worker_pool(2, action_menu=game.action_menu)
    pipe.send(pool.worker_pids)
    pipe.close()
    while True:
        time.sleep(1.)


def _linux_running(pid):
    try:
        # A zombie has stopped using CPU; the namespace init must reap it.
        return Path(f"/proc/{pid}/stat").read_text().split(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux prctl parent-death guard")
def test_hard_parent_death_kills_descendants():
    context = mp.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_parent_death_host, args=(child,))
    pids = ()
    try:
        process.start()
        child.close()
        assert parent.poll(30.), "Parent did not warm its workers"
        pids = parent.recv()
        assert all(_linux_running(pid) for pid in pids)
        process.kill()
        process.join(timeout=5.)
        until = time.monotonic() + 3.
        while any(_linux_running(pid) for pid in pids) and time.monotonic() < until:
            time.sleep(.01)
        assert all(not _linux_running(pid) for pid in pids)
    finally:
        if process.is_alive():
            process.kill()
        process.join(timeout=3.)
        parent.close()
        for pid in pids:
            if _linux_running(pid):
                os.kill(pid, signal.SIGKILL)
