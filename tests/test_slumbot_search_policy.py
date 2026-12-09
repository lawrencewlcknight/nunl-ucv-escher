"""Offline wire observations, exact replay and approximate opponent ranges."""
from dataclasses import replace
import math

import numpy as np
import pytest

from hunl_escher.advanced_search import AdvancedSearchConfig, AdvancedSearchPolicy, CommittedBeliefs
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX, public_context
from hunl_escher.offline import synthetic_payloads
from hunl_escher.remote import parse_slumbot
from hunl_escher.slumbot_search_policy import SlumbotSearchPolicy, SlumbotCommittedBeliefs


class Blueprint:
    def action_probabilities_from_view(self, view):
        # Vary the modeled range with both action and private cards.
        values = {a: 1. + ((sum(view.hole_cards) + 3 * a) % 11)
                  for a, legal in enumerate(view.legal_mask) if legal}
        return {a: value / sum(values.values()) for a, value in values.items()}


def position(street=0, menu=None):
    game = load_hunl_game() if menu is None else load_hunl_game(menu)
    state = game.new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while state.is_chance_node() or state.decision_view().street < street:
        state.apply_native_action(next(board) if state.is_chance_node() else 1)
    return state


def beliefs_for(state, cls=SlumbotCommittedBeliefs, floor=.1):
    return cls(state.get_game(), BlueprintOracle(Blueprint(), 10000), floor)


def interior_raise(view):
    raises = sorted(a for a, legal in zip(view.native_actions, view.legal_mask)
                    if legal and a is not None and a >= 2)
    lower, upper = next((a, b) for a, b in zip(raises, raises[1:]) if b - a > 1)
    return lower, (lower + upper) // 2, upper


def test_on_menu_likelihoods_are_identical_and_have_no_translation_events():
    state = position(1)
    original, live = beliefs_for(state, CommittedBeliefs), beliefs_for(state)
    view = state.decision_view()
    for native, legal in zip(view.native_actions, view.legal_mask):
        if legal:
            np.testing.assert_array_equal(live.likelihood(view, native), original.likelihood(view, native))
    assert live.diagnostics() == {}


def test_convex_interpolation_preserves_board_blockers_floor_and_exact_amount():
    state = position(1)
    view, beliefs = state.decision_view(), beliefs_for(state)
    lower, native, upper = interior_raise(view)
    price = max(view.contributions)
    x = lambda amount: math.log1p((amount - price) / view.pot)
    weight = (x(native) - x(lower)) / (x(upper) - x(lower))
    expected = ((1 - weight) * beliefs.likelihood(view, lower)
                + weight * beliefs.likelihood(view, upper))
    values = beliefs.likelihood(view, native)
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-16)
    blocked = np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
    assert np.all(values[blocked] == 0)
    assert np.all(values[~blocked] >= beliefs.floor / sum(view.legal_mask))
    assert not values.flags.writeable
    assert beliefs.likelihood(view, native) is values
    assert beliefs.diagnostics() == {"opponent_off_menu_likelihood_events": 1,
                                     "opponent_off_menu_interpolations": 1}
    assert state.decision_view() == view


def test_sparse_raise_grid_clamps_only_the_likelihood_not_public_replay():
    state = position(menu=("fold", "check_call", "pot", "all_in"))
    view, beliefs = state.decision_view(), beliefs_for(state)
    native = view.min_raise_to
    assert native not in view.native_actions
    nearest = min(a for a in view.native_actions if a is not None and a >= 2)
    np.testing.assert_array_equal(beliefs.likelihood(view, native), beliefs.likelihood(view, nearest))
    state.apply_native_action(native)
    rebuilt, reach = beliefs.at(state.decision_view())
    assert rebuilt.decision_view().contributions == state.decision_view().contributions
    assert rebuilt._public_history == state._public_history
    assert np.all(np.isfinite(reach))
    assert beliefs.diagnostics()["opponent_off_menu_clamps"] == 1


def test_own_off_menu_actions_rejected_and_known_own_rows_have_no_floor():
    state = position()
    view, beliefs = state.decision_view(), beliefs_for(state)
    rows = {i: {a: float(a == 1) for a, legal in enumerate(view.legal_mask) if legal}
            for i in range(len(HANDS))}
    beliefs.commit_rows(view, rows, rows[HAND_INDEX[tuple(sorted(view.hole_cards))]])
    np.testing.assert_array_equal(beliefs.likelihood(view, 1), np.ones(len(HANDS)))
    with pytest.raises(ValueError, match="Own off-menu"):
        beliefs.likelihood(view, interior_raise(view)[1])
    assert not beliefs.diagnostics()


@pytest.mark.parametrize("invalid", [0, 1])
def test_missing_fold_call_cannot_be_translated(invalid):
    state = position()
    view = state.decision_view()
    view = replace(view, native_actions=tuple(None if a == invalid else a for a in view.native_actions))
    with pytest.raises(ValueError, match="Only off-menu opponent raises"):
        beliefs_for(state).likelihood(view, invalid)


def test_no_legal_raise_and_illegal_amount_are_rejected():
    state = position()
    beliefs, view = beliefs_for(state), state.decision_view()
    with pytest.raises(ValueError, match="outside legal bounds"):
        beliefs.likelihood(view, view.min_raise_to - 1)
    state.apply_native_action(20000)
    with pytest.raises(ValueError, match="no legal raise model"):
        beliefs.likelihood(state.decision_view(), 19999)


def test_frozen_past_rows_are_used_and_translation_is_counted_once():
    state = position()
    beliefs, view = beliefs_for(state), state.decision_view()
    lower, native, upper = interior_raise(view)
    probabilities = Blueprint().action_probabilities_from_view(view)
    rows = {hand: dict(probabilities) for hand in HANDS}
    beliefs.committed_policies[public_context(view)] = beliefs._freeze(rows)
    state.apply_native_action(native)
    beliefs.observe(state.decision_view())
    values = beliefs.likelihood(view, native).copy()
    # A later replacement cannot rewrite the snapshot frozen at observation.
    beliefs.committed_policies[public_context(view)] = beliefs._freeze(
        {hand: {1: 1.} for hand in HANDS})
    beliefs.likelihood_cache.clear()
    np.testing.assert_array_equal(beliefs.likelihood(view, native), values)
    assert beliefs.diagnostics()["opponent_off_menu_likelihood_events"] == 1
    assert beliefs.diagnostics()["opponent_off_menu_interpolations"] == 1


def test_explicit_hand_reset_prevents_reused_cards_history_and_keeps_totals():
    state = position()
    policy = SlumbotSearchPolicy(state.get_game(), Blueprint())
    view = state.decision_view()
    native = interior_raise(view)[1]
    policy.beliefs.likelihood(view, native)
    policy.action_probabilities_from_view(view)
    assert policy.beliefs.own_contexts
    before = policy.diagnostics()
    policy.reset_hand()
    assert not policy.beliefs.own_contexts and policy.hero is None
    assert policy.diagnostics() == before
    policy.beliefs.likelihood(view, native)
    assert policy.diagnostics()["opponent_off_menu_likelihood_events"] == 2
    policy.reset_hand()
    policy.reset_hand()
    assert policy.diagnostics()["opponent_off_menu_likelihood_events"] == 2


def test_live_decision_deadline_is_forwarded_and_survives_hand_reset(monkeypatch):
    state = position()
    policy = SlumbotSearchPolicy(state.get_game(), Blueprint())
    deadlines = []
    def choose(self, view, *, decision_deadline=None):
        deadlines.append(decision_deadline)
        return {1: 1.}
    monkeypatch.setattr(AdvancedSearchPolicy, 'action_probabilities_from_view', choose)
    assert policy.decision_deadline is None
    policy.action_probabilities_from_view(state.decision_view())
    policy.decision_deadline = 129.
    policy.reset_hand()
    policy.action_probabilities_from_view(state.decision_view())
    policy.action_probabilities_from_view(state.decision_view(), decision_deadline=128.)
    policy.action_probabilities_from_view(state.decision_view(), decision_deadline=130.)
    policy.decision_deadline = None
    policy.action_probabilities_from_view(state.decision_view())
    assert deadlines == [None, 129., 128., 129., None]


def test_remote_off_menu_history_reaches_real_late_search_and_exact_replay():
    state = position()
    # Slumbot (seat 0) uses an off-menu preflop raise; our seat 1 calls.
    state.apply_native_action(275)
    payload, _ = synthetic_payloads(state, 1)
    remote = parse_slumbot(payload, 1)
    config = AdvancedSearchConfig(late_max_nodes=1, max_decision_seconds=30.)
    policy = SlumbotSearchPolicy(state.get_game(), Blueprint(), config)
    policy.action_probabilities_from_view(remote.view)
    state.apply_native_action(1)
    for card in (12, 17, 22):
        state.apply_native_action(card)
    payload, _ = synthetic_payloads(state, 1)
    policy.action_probabilities_from_view(parse_slumbot(payload, 1).view)
    state.apply_native_action(1)
    state.apply_native_action(1)
    state.apply_native_action(27)
    payload, _ = synthetic_payloads(state, 1)
    remote = parse_slumbot(payload, 1)
    result = policy.action_probabilities_from_view(remote.view)
    # A structural fallback is deliberately forced after real range assembly.
    assert result == Blueprint().action_probabilities_from_view(remote.view)
    stats = policy.diagnostics()
    assert stats["late_stop_structural_limit"] == 1
    assert stats["opponent_off_menu_likelihood_events"] == 1
    rebuilt, reach = policy.beliefs.at(remote.view)
    assert rebuilt._public_history == remote.view.public_history
    assert rebuilt.decision_view().contributions == remote.view.contributions == (275, 275)
    # A newly dealt board card removes blocked mass after the last normalized
    # action update. The solver accepts these proportional private-hand reaches.
    assert np.all(np.isfinite(reach)) and np.all(reach >= 0)
    assert np.all(reach.sum(axis=1) > 0)
    blocked = np.isin(HAND_ARRAY, remote.board).any(axis=1)
    assert np.all(reach[:, blocked] == 0)


def test_remote_off_menu_history_supports_accepted_real_river_search():
    state = position()
    state.apply_native_action(275)  # Exact Slumbot preflop raise outside our menu.
    config = AdvancedSearchConfig(late_iterations=80, late_min_iterations=32,
                                  late_max_raises=1, max_decision_seconds=30.)
    policy = SlumbotSearchPolicy(state.get_game(), Blueprint(), config)

    def remote_decision():
        payload, _ = synthetic_payloads(state, 1)
        remote = parse_slumbot(payload, 1)
        probabilities = policy.action_probabilities_from_view(remote.view)
        assert all(np.isfinite(p) and p >= 0 for p in probabilities.values())
        assert set(probabilities) == set(np.flatnonzero(remote.view.legal_mask))
        assert sum(probabilities.values()) == pytest.approx(1.)
        return remote, probabilities

    # Commit each actual hero decision before the corresponding call/check,
    # including the test-budget turn fallback (80 < default minimum of 512).
    _, probabilities = remote_decision()
    assert probabilities[1] > 0
    state.apply_native_action(1)
    for cards in ((12, 17, 22), (27,)):
        for card in cards:
            state.apply_native_action(card)
        _, probabilities = remote_decision()
        assert probabilities[1] > 0
        state.apply_native_action(1)
        state.apply_native_action(1)
    state.apply_native_action(32)
    remote, probabilities = remote_decision()

    stats = policy.diagnostics()
    assert stats["searched_decisions"] == stats["street_3_searched"] == 1
    assert stats["river_certificate_count"] == 1
    assert stats["opponent_off_menu_likelihood_events"] == 1
    assert policy.last_rows is not None
    snapshot = policy.beliefs.committed_policies[public_context(remote.view)]
    valid = ~np.isin(HAND_ARRAY, remote.board).any(axis=1)
    assert len(snapshot) == len(policy.last_rows) == int(valid.sum()) == 1081
    for index in np.flatnonzero(valid):
        assert dict(snapshot[HANDS[index]]) == policy.last_rows[index]
    actual = HAND_INDEX[tuple(sorted(remote.hole))]
    assert probabilities == policy.last_rows[actual]
    rebuilt, reach = policy.beliefs.at(remote.view)
    assert rebuilt._public_history == remote.view.public_history == state._public_history
    assert rebuilt.decision_view().contributions == remote.view.contributions == (275, 275)
    assert np.all(np.isfinite(reach)) and np.all(reach.sum(axis=1) > 0)
    assert np.all(reach[:, ~valid] == 0)
