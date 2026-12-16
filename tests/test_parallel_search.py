"""Strategic identity, observation boundary and honest search-budget accounting."""
from dataclasses import replace
from types import SimpleNamespace
import sys
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX
from hunl_escher.parallel_search import (ParallelBlueprintOracle, ParallelSearchConfig,
                                         ParallelSearchPolicy)


class Uniform:
    def action_probabilities_from_view(self, view):
        return {a: 1 / sum(view.legal_mask) for a, legal in enumerate(view.legal_mask) if legal}


def position(street=3):
    state = load_hunl_game().new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    return state


@pytest.mark.parametrize('kwargs', [dict(solver_threads=0), dict(batch_size=True),
    dict(max_memory_bytes=-1), dict(early_search_enabled=True)])
def test_invalid_candidate_configuration_fails_closed(kwargs):
    with pytest.raises(ValueError):
        ParallelSearchConfig(**kwargs)


def test_preflop_flop_retain_blueprint_and_do_not_build_solver(monkeypatch):
    state = position(1)
    policy = ParallelSearchPolicy(state.get_game(), Uniform())
    monkeypatch.setattr(policy, '_late', lambda *a: pytest.fail('No early search'))
    view = state.decision_view()
    assert policy.action_probabilities_from_view(view) == Uniform().action_probabilities_from_view(view)
    assert policy.diagnostics()['blueprint_street_decisions'] == 1
    policy.close()


def fake_backend(monkeypatch, view, *, iterations=512, public_samples=8192):
    class Solver:
        instances = []

        def __init__(self, *args, **kwargs):
            self.kwargs, self.closed = kwargs, False
            self.actions = tuple(a for a, legal in enumerate(view.legal_mask) if legal)
            self.instances.append(self)

        def advance(self, count, deadline):
            self.advance_deadline = deadline
            return {'iterations': iterations, 'stopped_reason': 'time_limit',
                    'turn_distinct_boards': 48, 'turn_board_counts': {i: 100 for i in range(48)},
                    'public_card_evaluations': public_samples}

        def root_policy(self):
            rows = np.zeros((len(HANDS), len(self.actions)))
            rows[:, -1] = 1.
            return rows

        def river_certificate(self, deadline):
            return {'search_nash_conv_bb': 0., 'blueprint_nash_conv_bb': 1.}

        def diagnostics(self):
            return {'peak_memory_bytes': 12345}

        def close(self):
            self.closed = True

    monkeypatch.setitem(sys.modules, 'hunl_escher.parallel_range_search',
                        SimpleNamespace(ParallelRangeSearch=Solver))
    return Solver


def test_batch_samples_cannot_manufacture_maturity(monkeypatch):
    state, config = position(2), ParallelSearchConfig(batch_size=16)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, iterations=32, public_samples=512)
    policy = ParallelSearchPolicy(state.get_game(), Uniform(), config)
    actual = policy.action_probabilities_from_view(view)
    assert actual == Uniform().action_probabilities_from_view(view)
    assert policy.diagnostics()['late_rejected_iterations'] == 1
    assert policy.diagnostics()['late_completed_iterations'] == 32
    assert policy.diagnostics()['parallel_public_card_evaluations'] == 512
    assert backend.instances[0].closed


def test_matched_strategic_contract_and_immutable_actual_commit(monkeypatch):
    state = position(2)
    view = state.decision_view()
    backend = fake_backend(monkeypatch, view, public_samples=512)
    policy = ParallelSearchPolicy(state.get_game(), Uniform())
    outer_deadline = time.monotonic() + 5
    actual = policy.action_probabilities_from_view(view, decision_deadline=outer_deadline)
    solver = backend.instances[0]
    assert solver.kwargs['future_initialization'] == 'uniform'
    assert solver.kwargs['max_raises'] == 2
    assert solver.kwargs['threads'] == 16
    assert solver.kwargs['batch_size'] == 1
    assert solver.advance_deadline < outer_deadline
    assert solver.closed
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    assert policy.last_rows[index] == actual
    assert actual[solver.actions[-1]] == pytest.approx((1 - 512 / 576) / len(solver.actions) + 512 / 576)
    # The committed all-hand action probabilities are the returned strategy,
    # not an unweighted solver strategy.
    for action, value in actual.items():
        assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(value)
    assert policy.diagnostics()['late_all_hand_root_updates'] == 512 * 1128


@pytest.mark.parametrize('stage', ['solve', 'commit'])
def test_expired_candidate_commits_actual_blueprint_fallback(monkeypatch, stage):
    state = position()
    view = state.decision_view()
    policy = ParallelSearchPolicy(state.get_game(), Uniform())
    now = [100.]
    monkeypatch.setattr('hunl_escher.advanced_search.time.monotonic', lambda: now[0])
    def solve(view, public, reach, blueprint, deadline):
        rows = {i: {a: float(a == max(row)) for a in row} for i, row in blueprint.items()}
        if stage == 'solve':
            now[0] = 161.
        return rows, True
    monkeypatch.setattr(policy, '_late', solve)
    original = policy.beliefs.commit_rows
    def commit(view, rows, actual):
        original(view, rows, actual)
        if stage == 'commit' and rows is not None:
            now[0] = 161.
    monkeypatch.setattr(policy.beliefs, 'commit_rows', commit)
    actual = policy.action_probabilities_from_view(view)
    assert actual == Uniform().action_probabilities_from_view(view)
    assert policy.last_rows is None
    index = HAND_INDEX[tuple(sorted(view.hole_cards))]
    for action, value in actual.items():
        assert policy.beliefs.likelihood(view, view.native_actions[action])[index] == pytest.approx(value)


@pytest.mark.parametrize('street', [2, 3])
def test_factored_oracle_preserves_frozen_policy_across_subset_and_context_queries(street):
    import torch
    from hunl_escher.features import HUNLFeatureEncoder, StructuredHUNLMLP
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        encoder = HUNLFeatureEncoder()
        model = StructuredHUNLMLP(encoder.policy_layout, (16, 16), 7, branch_width=8)
        generator = torch.Generator().manual_seed(727)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * .1)
        model.eval()
        blueprint = SimpleNamespace(feature_encoder=encoder, model=model, _torch=torch)
        fast = ParallelBlueprintOracle(blueprint, 10000, {})
        original = BlueprintOracle(blueprint, 10000)
        state = position(street)
        # A partial range first must not poison a subsequent full-range cache.
        for action in (None, 200):
            if action is not None:
                state.apply_native_action(action)
            view = state.decision_view()
            indices = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
            subset = [replace(view, hole_cards=HANDS[i]) for i in indices[::2]]
            fast.many(subset)
            views = [replace(view, hole_cards=HANDS[i]) for i in indices[::17]]
            for actual, expected in zip(fast.many(views), original.many(views)):
                assert actual.keys() == expected.keys()
                np.testing.assert_allclose(list(actual.values()), list(expected.values()), atol=2e-7, rtol=2e-6)
    finally:
        torch.set_num_threads(old_threads)
