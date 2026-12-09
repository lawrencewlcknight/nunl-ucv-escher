"""Independent native-tree/NumPy checks for the compiled persistent backend."""
import copy
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, public_context
from hunl_escher.persistent_range_search import PersistentRangeSearch, warmup_compiled
from hunl_escher.range_search import RangeSearchLimit
from hunl_escher.search_cfr import SearchBudgetExpired


BOARD = (12, 17, 22, 27, 32)


class Prior:
    def action_probabilities_from_view(self, view):
        legal = [i for i, flag in enumerate(view.legal_mask) if flag]
        weights = np.asarray([7. if i == 1 else 1. for i in legal])
        return dict(zip(legal, weights / weights.sum()))


def public_state(street=3, holes=((48, 49), (0, 1))):
    state = load_hunl_game().new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_native_action(card)
    cursor = 0
    while len(state._cards) < (9 if street == 3 else 8):
        if state.is_chance_node():
            state.apply_native_action(BOARD[cursor])
            cursor += 1
        else:
            state.apply_action(1)
    return state


def make_solver(state=None, **kwargs):
    state = public_state() if state is None else state
    return PersistentRangeSearch(state.get_game(), state, np.ones((2, len(HANDS))),
        BlueprintOracle(Prior(), capacity=50000), **kwargs)


@pytest.mark.parametrize("street", [2, 3])
def test_compiled_traversal_matches_independent_numpy_tree_walk(street):
    search = make_solver(public_state(street), max_raises=1 if street == 3 else 0)
    card = 34 if street == 2 else None
    packed = search._pack(card)
    profile = {key: node.default for key, node in search.nodes.items()}
    own = search.kernels[search.board].valid.astype(float)
    for player in (0, 1):
        reference = {}
        expected = search._walk(search.root, player, own, search.reach[1-player], profile,
                                card, reference)
        actual, pending = search._compiled_walk(packed, player, profile)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        assert set(pending) == set(reference)
        for key in pending:
            np.testing.assert_allclose(pending[key][0], reference[key][0], atol=1e-12)
            np.testing.assert_allclose(pending[key][1], reference[key][1], atol=1e-12)
    search.close()


def test_native_full_menu_and_observed_off_menu_raise_survive_raise_cap():
    state = public_state()
    context = public_context(state.decision_view())
    full = make_solver(state, max_raises=1)
    assert full.actions == tuple(sorted(a for a in state.decision_view().native_actions if a is not None))
    capped = make_solver(state, max_raises=0, required_actions={context: (350,)})
    assert capped.actions == (1, 350)
    assert capped.root.children[350].history[-1] == pytest.approx(350 / 20000)
    full.close()
    capped.close()


def test_future_river_prior_uses_blueprint_and_never_live_private_holes():
    first = make_solver(public_state(2), max_raises=1, seed=10)
    second = make_solver(public_state(2, holes=((36, 37), (40, 41))), max_raises=1, seed=10)
    first._pack(34)
    second._pack(34)
    for key, node in first.nodes.items():
        np.testing.assert_array_equal(node.default, second.nodes[key].default)
        if len(node.board) == 5 and len(node.actions) > 1:
            index = np.flatnonzero(first.kernels[node.board].valid)[0]
            assert node.default[index, node.actions.index(1)] >= 7 / 13
    first.close()
    second.close()


def test_rebase_keeps_public_tree_but_discards_old_regrets_and_honors_commits():
    search = make_solver(max_raises=1, average_delay=0)
    search.advance(8)
    assert search.root.average_sweeps == 8
    old_root, old_kernel = search.root, search.kernels[search.board]
    actions, prior = search.policy_at(search.root_context)
    fixed = np.zeros_like(prior)
    fixed[:, actions.index(1)] = 1.
    search.rebase(np.ones_like(search.reach), {search.root_context: (actions, fixed)})
    assert search.root is old_root and search.kernels[search.board] is old_kernel
    assert search.iterations == 0
    assert all(not np.any(node.regrets) for node in search.nodes.values())
    search.warm_start()
    search.advance(4)
    valid = old_kernel.valid
    np.testing.assert_allclose(search.root_policy()[valid], fixed[valid])
    assert not np.any(search.root.regrets)
    search.close()


def test_observed_new_action_rebuild_reuses_cached_blueprint_and_kernel():
    search = make_solver(max_raises=1, average_delay=0)
    search.advance(2)
    previous_kernel = search.kernels[search.board]
    context = search.root_context
    search.rebase(np.ones_like(search.reach), {}, required_actions={context: (350,)})
    assert 350 in search.actions and search.kernels[search.board] is previous_kernel
    assert search.iterations == 0
    search.close()


def test_parallel_turn_batches_match_frozen_numpy_reductions_and_count_real_coverage():
    search = make_solver(public_state(2), max_raises=0, average_delay=0, threads=2, seed=5)
    original = copy.deepcopy(search.rng.bit_generator.state)
    cards, expected = search._batch(2)
    search.rng.bit_generator.state = original
    search.advance(2)
    assert search.iterations == 2 and sum(search.board_counts.values()) == 2
    for key, (delta, average) in expected.items():
        np.testing.assert_allclose(search.nodes[key].regrets, 2 * delta, atol=1e-12)
        np.testing.assert_allclose(search.nodes[key].strategy_sum, 2 * average, atol=1e-12)
    search.close()


def test_expired_second_traversal_commits_neither_player(monkeypatch):
    search = make_solver(max_raises=1, average_delay=0)
    before = {key: (node.regrets.copy(), node.strategy_sum.copy()) for key, node in search.nodes.items()}
    original = search._compiled_walk
    def fail_second(packed, player, *args, **kwargs):
        if player == 1:
            raise SearchBudgetExpired()
        return original(packed, player, *args, **kwargs)
    monkeypatch.setattr(search, "_compiled_walk", fail_second)
    search.advance(2)
    assert search.iterations == 0 and search.last_stop == "deadline"
    for key, (regrets, average) in before.items():
        np.testing.assert_array_equal(search.nodes[key].regrets, regrets)
        np.testing.assert_array_equal(search.nodes[key].strategy_sum, average)
    search.close()


def test_deadline_diagnostics_remain_readable_and_memory_guard_is_explicit():
    with pytest.raises(RangeSearchLimit, match="max_table_bytes"):
        make_solver(max_table_bytes=1)
    search = make_solver(max_raises=0)
    result = search.advance(1, deadline=time.monotonic() - .01)
    assert result["stopped_reason"] == "deadline"
    assert result["compiled_backend"] == "cpp17_full_range"
    search.close()


def test_response_refinement_rejects_unprofitable_candidates_without_changing_game():
    search = make_solver(max_raises=1, average_delay=0)
    search.advance(2)
    nodes, actions, root_policy = set(search.nodes), search.actions, search.root_policy().copy()
    result = search.refine(search.root_context, [350], threshold_bb=1e6)
    assert result["admitted"] == [] and result["estimator"] == "exact_river"
    assert set(search.nodes) == nodes and search.actions == actions
    np.testing.assert_array_equal(search.root_policy(), root_policy)
    search.close()


def test_true_blueprint_certificate_is_not_replaced_by_policy_warm_prior():
    search = make_solver(max_raises=1, average_delay=0)
    before = search.river_certificate()
    search.advance(30)
    search.rebase(np.ones_like(search.reach), {})
    after = search.river_certificate()
    assert after["blueprint_nash_conv_bb"] == pytest.approx(before["blueprint_nash_conv_bb"])
    assert "frozen neural blueprint" in after["blueprint_reference"]
    assert warmup_compiled()["source_sha256"]
    search.close()


def test_factored_neural_range_inference_matches_original_v5_encoder_and_network():
    import torch
    from hunl_escher.features import HUNLFeatureEncoder, StructuredHUNLMLP
    from dataclasses import replace
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    class Neural:
        pass
    blueprint = Neural()
    blueprint.feature_encoder = HUNLFeatureEncoder()
    blueprint.model = StructuredHUNLMLP(blueprint.feature_encoder.policy_layout, (16, 16), 7,
                                      branch_width=8)
    generator = torch.Generator().manual_seed(727)
    with torch.no_grad():
        for parameter in blueprint.model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * .1)
    blueprint.model.eval()
    blueprint._torch = torch
    try:
        state = public_state()
        search = PersistentRangeSearch(state.get_game(), state, np.ones((2, len(HANDS))),
                    BlueprintOracle(blueprint, 10000), max_raises=1)
        # Both an unopened position and facing a bet exercise differing
        # economics interactions, public histories, legal masks and actions.
        for node in (search.root, next(n for n in search.nodes.values()
                                     if n.state.decision_view().to_call > 0)):
            view = node.state.decision_view()
            indices = np.flatnonzero(search.kernels[node.board].valid)[::17]
            actual_actions, actual = search._blueprint(view)
            expected = search.oracle.many([replace(view, hole_cards=HANDS[i]) for i in indices])
            for i, row in zip(indices, expected):
                for menu, value in row.items():
                    assert actual[i, actual_actions.index(view.native_actions[menu])] == pytest.approx(
                        value, abs=2e-7)
        search.close()
    finally:
        torch.set_num_threads(previous_threads)
