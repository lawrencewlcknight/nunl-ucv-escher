"""Independent checks for dynamic PBS values, CFR-D, and sampled deployment."""
import copy
import time

import numpy as np
import pytest

from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX, public_context, rebuild_public
from hunl_escher.range_search import RangeSearchLimit
from hunl_escher.rebel_belief import PBS, blocker_mass
from hunl_escher.rebel_range_search import (BlueprintInitializer, ReBeLRangeSearch,
                                            persistent_teacher_examples, terminal_teacher_values)
from hunl_escher.search_cfr import SearchBudgetExpired


BOARD = (12, 17, 22, 27, 32)
SMALL = ((0, 1), (0, 8), (8, 9), (36, 37), (44, 45), (48, 49))


class Uniform:
    def action_probabilities_from_view(self, view):
        legal = [a for a, flag in enumerate(view.legal_mask) if flag]
        return {a: 1./len(legal) for a in legal}


class BeliefValues:
    """Exact conditional values for the toy payoff score(h0)-score(h1)."""
    def __init__(self):
        self.queries = []
        self.score = np.linspace(-1., 1., len(HANDS))

    def values(self, pbs):
        self.queries.append(pbs)
        values = np.zeros((2, len(HANDS)))
        for player in (0, 1):
            other = pbs.ranges[1-player]
            mass = blocker_mass(other, pbs.board)
            numerator = blocker_mass(other * (self.score+1.), pbs.board) - mass
            expectation = np.divide(numerator, mass, out=np.zeros_like(mass), where=mass > 0)
            values[player] = (self.score-expectation) * (min(pbs.contributions)/100.)
        return values * pbs.valid

    def many_values(self, pbss):
        return np.asarray([self.values(pbs) for pbs in pbss])


def state_at(street=0, holes=((48, 49), (0, 1))):
    state = load_hunl_game().new_initial_state()
    for card in (*holes[0], *holes[1]):
        state.apply_native_action(card)
    count = (0, 3, 4, 5)[street]
    cursor = 0
    while len(state._cards) < 4+count:
        if state.is_chance_node():
            state.apply_native_action(BOARD[cursor]); cursor += 1
        else:
            state.apply_native_action(1)
    return state


def solver(street=0, **kwargs):
    state = kwargs.pop("state", None)
    state = state_at(street) if state is None else state
    reach = kwargs.pop("reach", np.ones((2, len(HANDS))))
    evaluator = kwargs.pop("evaluator", BeliefValues())
    return ReBeLRangeSearch(state.get_game(), state, reach, evaluator, **kwargs)


def test_each_iteration_queries_every_leaf_with_both_current_ranges():
    evaluator = BeliefValues()
    search = solver(evaluator=evaluator, max_raises=1)
    result = search.advance(6)
    assert result["leaf_evaluations"] == 6 * len(search.leaves) == len(evaluator.queries)
    histories = {pbs.public_history for pbs in evaluator.queries}
    assert len(histories) == len(search.leaves)
    assert any(np.max(abs(rows[0].ranges[0]-rows[-1].ranges[0])) > 1e-7
               for history in histories
               if len(rows := [p for p in evaluator.queries if p.public_history == history]) > 1)
    assert any(np.max(abs(rows[0].ranges[1]-rows[-1].ranges[1])) > 1e-7
               for history in histories
               if len(rows := [p for p in evaluator.queries if p.public_history == history]) > 1)
    assert all(pbs.phase == "chance" and not pbs.board for pbs in evaluator.queries)
    assert all(n.sweeps == 6 for n in search.nodes.values())
    assert any((n.regrets < 0).any() for n in search.nodes.values())


@pytest.mark.parametrize("street", [0, 1, 2, 3])
def test_complete_current_round_native_tree_all_streets_and_no_private_sampling(street):
    search = solver(street, max_raises=2)
    assert search.actions == tuple(sorted(a for a in state_at(street).decision_view().native_actions
                                          if a is not None))
    root_length = len(search.root.history)
    if street < 3:
        assert max(len(n.history)-root_length for n in search.leaves.values()) > 3
        assert all(n.board == BOARD[:(0, 3, 4)[street]] and n.state.is_chance_node()
                   for n in search.leaves.values())
    else:
        assert not search.leaves
    search.advance(2)
    assert search.diagnostics()["global_private_hand_rows"] == 1326
    assert all(n.regrets.shape[0] == 1326 for n in search.nodes.values())
    assert search.diagnostics()["private_hand_sampling"] is False


def test_actual_holes_do_not_affect_state_tree_regrets_targets_or_selected_profile():
    first = solver(1, max_raises=1, seed=93)
    second = solver(state=state_at(1, ((36, 37), (40, 41))), max_raises=1, seed=93)
    first.advance(8); second.advance(8)
    assert first.sampled_iteration == second.sampled_iteration
    np.testing.assert_array_equal(first.root_values(), second.root_values())
    for key, node in first.nodes.items():
        other = second.nodes[key]
        assert node.state._cards == other.state._cards
        np.testing.assert_array_equal(node.regrets, other.regrets)
        np.testing.assert_array_equal(first.sampled_profile[key], second.sampled_profile[key])


def test_sampled_complete_profile_and_both_seat_likelihoods_share_one_iteration():
    search = solver(max_raises=1, seed=123)
    expected_rng = np.random.default_rng(123)
    expected_profile = None
    weight = 0
    expected_iteration = None
    for t in range(1, 16):
        profile = {key: search._matching(node).copy() for key, node in search.nodes.items()}
        if expected_rng.random() < t / (weight+t):
            expected_profile, expected_iteration = profile, t
        weight += t
        search.advance(1)
    assert search.sampled_iteration == expected_iteration
    for key, (actions, rows) in search.policies(sampled=True).items():
        np.testing.assert_array_equal(rows, expected_profile[key])
    # Reconstruct all sampled range paths with each acting seat's own rows.
    def visit(node, reach):
        np.testing.assert_allclose(search.sampled_reaches[node.context], reach, atol=1e-16)
        if node.kind == "decision":
            for col, action in enumerate(node.actions):
                child = reach.copy()
                child[node.player] *= expected_profile[node.context][:, col]
                visit(node.children[action], child)
    visit(search.root, search.reach)
    assert any(not np.allclose(rows, search.policies(sampled=False)[key][1])
               for key, rows in search.sampled_profile.items())


def test_linear_root_target_is_average_of_iteration_values_not_final_profile():
    search = solver(max_raises=1)
    total = np.zeros((2, len(HANDS)))
    for t in range(1, 6):
        profile = {key: search._matching(node) for key, node in search.nodes.items()}
        reaches, behaviours, beliefs, _ = search._propagate(profile)
        leaves = search._leaf_values(beliefs)
        values = search._walk(search.root, profile, reaches, behaviours, leaves, {})
        mass = np.asarray([blocker_mass(search.reach[1-p], search.board) for p in (0, 1)])
        conditional = np.divide(values, mass, out=np.zeros_like(values), where=mass > 0)
        total += t * conditional
        search.advance(1)
    np.testing.assert_allclose(search.root_values(), total/15., atol=1e-12)
    assert not np.allclose(search.root_values(), conditional)
    examples = search.training_examples()
    root = next(e for e in examples if e.values is not None)
    np.testing.assert_array_equal(root.values, search.root_values())
    np.testing.assert_array_equal(root.policy, search.root_policy(sampled=False))
    assert all(e.values is None for e in examples if e is not root)


def test_zero_reach_completion_only_affects_network_inputs_never_counterfactual_reach():
    class CallOnly:
        def policy(self, pbs, actions):
            rows = np.zeros((len(HANDS), len(actions)))
            rows[:, actions.index(1)] = 1.
            return rows
    search = solver(max_raises=1, policy_initializer=CallOnly())
    assert search.advance(1)["belief_completions"] > 0
    for key, node in search.nodes.items():
        if node.history[-1] > 0:
            assert (search.sampled_reaches[key].sum(axis=1) == 0).any()
            assert (search.node_pbs()[key].ranges.sum(axis=1) > 0).all()


def test_required_off_menu_actions_survive_cap_and_initializer_sees_node_beliefs():
    state = state_at()
    context = public_context(state.decision_view())
    after = state.clone(); after.apply_native_action(333)
    next_context = public_context(after.decision_view())
    class RangeInitializer:
        def __init__(self): self.seen = []
        def policy(self, pbs, actions):
            self.seen.append(pbs)
            rows = np.ones((len(HANDS), len(actions)))
            rows[:, 0] = np.linspace(.1, 3., len(HANDS))
            return rows
    initializer = RangeInitializer()
    search = solver(state=state, max_raises=0, policy_initializer=initializer,
                    required_actions={context: (333,), next_context: (700,)})
    assert 333 in search.actions and 700 in search.nodes[next_context].actions
    assert len(initializer.seen) == len(search.nodes)
    assert any(not np.array_equal(p.ranges, search.pbs.ranges) for p in initializer.seen)


def test_deadline_after_reservoir_draw_rolls_back_all_iteration_state(monkeypatch):
    search = solver(max_raises=1, seed=19)
    search.advance(1)
    before_rng = copy.deepcopy(search.rng.bit_generator.state)
    before_values = search.root_values()
    before_sample = search.sampled_profile
    before_regrets = {key: n.regrets.copy() for key, n in search.nodes.items()}
    original = search._check
    def expire_after_draw():
        original()
        if search.rng.bit_generator.state != before_rng:
            raise SearchBudgetExpired()
    monkeypatch.setattr(search, "_check", expire_after_draw)
    assert search.advance(1)["stopped_reason"] == "deadline"
    assert search.iterations == 1 and search.rng.bit_generator.state == before_rng
    np.testing.assert_array_equal(search.root_values(), before_values)
    for key, node in search.nodes.items():
        np.testing.assert_array_equal(node.regrets, before_regrets[key])
        np.testing.assert_array_equal(search.sampled_profile[key], before_sample[key])


def test_nonfinite_values_and_structural_limits_do_not_create_partial_updates():
    class Invalid:
        def values(self, pbs): return np.full((2, len(HANDS)), np.nan)
    search = solver(evaluator=Invalid(), max_raises=1)
    assert search.advance(3)["stopped_reason"] == "nonfinite_update"
    assert search.iterations == 0 and search.sampled_iteration is None
    assert not any(n.regrets.any() or n.strategy_sum.any() for n in search.nodes.values())
    with pytest.raises(ValueError, match="complete"):
        search.root_values()
    with pytest.raises(RangeSearchLimit, match="max_nodes"):
        solver(max_nodes=1)
    with pytest.raises(RangeSearchLimit, match="max_table_bytes"):
        solver(max_table_bytes=100)


def test_parallel_and_chunked_iterations_preserve_exact_targets_and_reservoir():
    serial = solver(max_raises=1, seed=81, threads=1)
    parallel = solver(max_raises=1, seed=81, threads=4)
    serial.advance(5); serial.advance(5); parallel.advance(10)
    assert serial.sampled_iteration == parallel.sampled_iteration
    np.testing.assert_array_equal(serial.root_values(), parallel.root_values())
    for key, node in serial.nodes.items():
        np.testing.assert_array_equal(node.regrets, parallel.nodes[key].regrets)
        np.testing.assert_array_equal(node.strategy_sum, parallel.nodes[key].strategy_sum)
    assert parallel._executor is None
    parallel.close()


def test_river_values_match_independent_native_payoffs_for_every_private_pair():
    state = state_at(3)
    ids = np.asarray([HAND_INDEX[h] for h in SMALL])
    reach = np.zeros((2, len(HANDS)))
    reach[0, ids], reach[1, ids] = (1, 2, 3, 4, 5, 6), (5, 2, 1, 3, 4, 2)
    search = solver(state=state, reach=reach, max_raises=1)
    initial = {key: node.default for key, node in search.nodes.items()}
    def native_value(current, holes):
        if current.is_terminal(): return current.returns()[0]/100.
        view = current.decision_view(); node = search.nodes[public_context(view)]
        index = HAND_INDEX[holes[view.actor]]
        result = 0.
        for col, action in enumerate(node.actions):
            child = current.clone(); child.apply_native_action(action)
            result += initial[node.context][index, col] * native_value(child, holes)
        return result
    expected = np.zeros((2, len(SMALL)))
    for player in (0, 1):
        for i, hand in enumerate(SMALL):
            total = mass = 0.
            for j, other in enumerate(SMALL):
                if set(hand) & set(other): continue
                holes = (hand, other) if player == 0 else (other, hand)
                replay = rebuild_public(state.get_game(), state._public_history, BOARD, holes)
                probability = search.reach[1-player, ids[j]]
                total += probability * (1 if player == 0 else -1) * native_value(replay, holes)
                mass += probability
            expected[player, i] = total/mass
    search.advance(1)
    np.testing.assert_allclose(search.root_values()[:, ids], expected, atol=1e-11)
    assert not search.value_evaluator.queries  # River never bootstraps a network.


def test_blueprint_initializer_matches_oracle_and_caches_public_all_hand_rows():
    state = state_at(1)
    oracle = BlueprintOracle(Uniform(), 50000)
    initializer = BlueprintInitializer(state.get_game(), oracle)
    pbs = PBS.from_state(state, np.ones((2, len(HANDS))))
    rows = initializer.policy(pbs, pbs.legal_actions)
    valid = pbs.valid
    np.testing.assert_allclose(rows[valid], 1./len(pbs.legal_actions))
    count = oracle.rows
    np.testing.assert_array_equal(rows, initializer.policy(pbs, pbs.legal_actions))
    assert oracle.rows == count == valid.sum()


def test_persistent_teacher_export_matches_native_turn_showdowns_and_restores_budget():
    from hunl_escher.persistent_range_search import PersistentRangeSearch
    state = state_at(2)
    reach = np.zeros((2, len(HANDS)))
    h0, h1 = (0, 1), (8, 9)
    reach[0, HAND_INDEX[h0]] = reach[1, HAND_INDEX[h1]] = 1.
    search = PersistentRangeSearch(state.get_game(), state, reach, BlueprintOracle(Uniform(), 50000),
        max_raises=0, future_max_raises=0, warm_start_weight=0., average_delay=0)
    try:
        search.advance(2)
        previous_rng = copy.deepcopy(search.rng.bit_generator.state)
        search.deadline = time.monotonic()-1
        search.oracle.deadline = search.deadline
        values = terminal_teacher_values(search, deadline=time.monotonic()+10)
        expected = []
        for card in range(52):
            if card in (*BOARD[:4], *h0, *h1): continue
            native = rebuild_public(state.get_game(), state._public_history, BOARD[:4], (h0, h1))
            while not native.is_terminal():
                native.apply_native_action(card if native.is_chance_node() else 1)
            expected.append(native.returns()[0]/100.)
        assert len(expected) == 44
        assert values[0, HAND_INDEX[h0]] == pytest.approx(np.mean(expected), abs=1e-12)
        assert values[1, HAND_INDEX[h1]] == pytest.approx(-np.mean(expected), abs=1e-12)
        for player in (0, 1):
            unsupported = blocker_mass(search.reach[1-player], search.board) == 0
            np.testing.assert_array_equal(values[player, unsupported], 0.)
        assert search.iterations == 2 and search.rng.bit_generator.state == previous_rng
        assert search.oracle.deadline == search.deadline < time.monotonic()
    finally:
        search.close()


def test_training_export_has_independent_deadline_after_search_budget_expires():
    search = solver(max_raises=1)
    search.advance(2)
    search.deadline = time.monotonic()-1
    assert search.training_examples()
    with pytest.raises(SearchBudgetExpired):
        search.training_examples(deadline=time.monotonic()-1)


def test_persistent_descendant_examples_condition_both_seats_and_public_cards():
    from hunl_escher.persistent_range_search import PersistentRangeSearch

    def make(holes):
        state = state_at(2, holes=holes)
        search = PersistentRangeSearch(state.get_game(), state, np.ones((2, len(HANDS))),
            BlueprintOracle(Uniform(), 50000), max_raises=1, future_max_raises=0,
            warm_start_weight=0., average_delay=0)
        for card in (2, 3):
            search._pack(card)
        # Deliberately distinct hand-dependent actions for BOTH seats. No CFR
        # implementation is needed to establish the expected posterior below.
        score = np.linspace(.03, 1.7, len(HANDS))
        for node in search.nodes.values():
            labels = np.asarray([(score if node.player == 0 else score[::-1]) ** (i+1)
                                 for i in range(len(node.actions))]).T
            labels[~search.kernels[node.board].valid] = 0.
            node.strategy_sum[:] = labels
        return search

    first, second = make(((48, 49), (0, 1))), make(((36, 37), (40, 41)))
    try:
        expected, breadth = {}, [(first.root, first.reach.copy())]
        # Independent breadth-first posterior reconstruction uses native
        # action columns and direct board masks, not exporter internals.
        while breadth:
            node, path = breadth.pop(0)
            path[:, np.isin(HAND_ARRAY, node.board).any(axis=1)] = 0.
            if node.kind == "decision":
                policy = first._average(node)
                if node is not first.root:
                    expected[node.context] = path / path.sum(axis=1, keepdims=True)
                for column, action in enumerate(node.actions):
                    child = path.copy()
                    child[node.player] *= policy[:, column]
                    breadth.append((node.children[action], child))
            elif node.kind == "chance":
                breadth.extend((node.children[card], path.copy()) for card in sorted(node.children))
        examples = persistent_teacher_examples(first, limit=16)
        other = persistent_teacher_examples(second, limit=16)
        assert len(examples) == len(other) == 16
        assert any(len(example.pbs.board) == 5 for example in examples)
        scores = []
        for example, alternate in zip(examples, other):
            pbs = example.pbs
            key = (pbs.actor, pbs.board, pbs.public_history)
            assert pbs == alternate.pbs and example.values is None
            np.testing.assert_allclose(pbs.ranges, expected[key], atol=1e-15)
            np.testing.assert_array_equal(example.policy, alternate.policy)
            np.testing.assert_array_equal(pbs.ranges[:, ~pbs.valid], 0.)
            assert key != first.root.context
            scores.append(np.square(pbs.ranges).sum()/2.)
        assert all(a >= b-1e-15 for a, b in zip(scores, scores[1:]))
        assert any(not np.allclose(e.pbs.ranges[0, e.pbs.valid],
                                  np.full(e.pbs.valid.sum(), 1/e.pbs.valid.sum()))
                   and not np.allclose(e.pbs.ranges[1, e.pbs.valid],
                                       np.full(e.pbs.valid.sum(), 1/e.pbs.valid.sum()))
                   for e in examples)
        assert persistent_teacher_examples(first, limit=0) == []
        assert len(persistent_teacher_examples(first, limit=3)) == 3
        with pytest.raises(SearchBudgetExpired):
            persistent_teacher_examples(first, deadline=time.monotonic()-1)
    finally:
        first.close(); second.close()
