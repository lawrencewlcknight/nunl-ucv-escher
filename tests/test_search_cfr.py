"""Independent game-theoretic and estimator checks for search MCCFR."""

from dataclasses import dataclass
from itertools import product
import math

import pytest

from hunl_escher.search_cfr import ExternalSamplingCFR, SearchBudgetExpired


@dataclass(frozen=True)
class Choice:
    """One information set; hidden type changes payoffs, never the key."""
    utilities: tuple[float, float] = (2.0, -2.0)
    player: int = 0
    selected: int | None = None
    key: str = "shared"

    def is_terminal(self): return self.selected is not None
    def is_chance_node(self): return False
    def current_player(self): return self.player
    def legal_actions(self): return [0, 1]
    def information_state_string(self, player): return f"{player}:{self.key}"
    def child(self, action): return Choice(self.utilities, self.player, action, self.key)
    def returns(self):
        value = self.utilities[self.selected]
        return [value, -value] if self.player == 0 else [-value, value]


@pytest.mark.parametrize("biased_proposal", [False, True])
def test_kuhn_average_policy_converges_against_exact_best_responses(biased_proposal):
    """OpenSpiel's exhaustive imperfect-information BR is the independent oracle."""
    import pyspiel
    from open_spiel.python import policy
    from open_spiel.python.algorithms import exploitability

    game = pyspiel.load_game("kuhn_poker")
    def proposal(state, target):
        preferred = max(target)
        return {action: .5 * mass + .5 * (action == preferred) for action, mass in target.items()}
    solver = ExternalSamplingCFR(lambda rng, traverser: (game.new_initial_state(), 1.0), seed=81,
                                 proposal_policy=proposal if biased_proposal else None)

    class AveragePolicy(policy.Policy):
        def __init__(self): super().__init__(game, [0, 1])
        def action_probabilities(self, state, player_id=None):
            player = state.current_player() if player_id is None else player_id
            return solver.strategy(state.information_state_string(player), state.legal_actions())

    untrained = exploitability.exploitability(game, AveragePolicy())
    stats = solver.solve(20_000)
    trained = exploitability.exploitability(game, AveragePolicy())
    assert stats.iterations_completed == 20_000
    assert stats.infosets == 12
    assert stats.chance_samples > 40_000
    assert untrained > 0.4
    assert trained < 0.025
    assert trained < untrained / 15


def test_root_importance_correction_matches_exact_target_expectation():
    # The target's good/bad hidden states have mass .25/.75. The proposal
    # reverses them. A missing p/q correction would reverse the regret sign.
    target = (.25, .75)
    proposal = (.75, .25)
    expected_regrets = [0.0, 0.0]
    expected_average = [0.0, 0.0]
    uncorrected_regrets = [0.0, 0.0]
    for hidden in (0, 1):
        state = Choice((2.0 if hidden == 0 else -2.0, 0.0))
        weight = target[hidden] / proposal[hidden]
        corrected = ExternalSamplingCFR(lambda rng, traverser: (state, weight))
        uncorrected = ExternalSamplingCFR(lambda rng, traverser: (state, 1.0))
        corrected.solve(1)
        uncorrected.solve(1)
        node = corrected.nodes["0:shared"]
        for action in (0, 1):
            expected_regrets[action] += proposal[hidden] * node.regrets[action]
            expected_average[action] += proposal[hidden] * node.strategy_sum[action]
            uncorrected_regrets[action] += proposal[hidden] * uncorrected.nodes["0:shared"].regrets[action]
    assert expected_regrets == pytest.approx([-.5, .5])
    assert expected_average == pytest.approx([.5, .5])
    assert uncorrected_regrets == pytest.approx([.5, -.5])


def test_action_proposal_matches_full_tree_regrets_and_averages_exactly():
    """Enumerate all proposal draws, then compare every node to full-tree CFR.

    The alternating three-level game has both ancestor and descendant updates,
    two actions by player 0, and an independent root importance factor. This
    catches either missing correction, a doubled correction, or averaging q.
    """
    utilities = (2.0, -1.0, 4.0, 3.0, -2.0, 7.0, 1.0, -5.0)
    target, proposal, root_weight = (.25, .75), (.75, .25), 2.0

    class Tree:
        def __init__(self, path=()): self.path = path
        def is_terminal(self): return len(self.path) == 3
        def is_chance_node(self): return False
        def current_player(self): return len(self.path) % 2
        def legal_actions(self): return [0, 1]
        def information_state_string(self, player): return repr(self.path)
        def child(self, action): return Tree((*self.path, action))
        def returns(self):
            index = sum(bit * 2 ** (2 - i) for i, bit in enumerate(self.path))
            return [utilities[index], -utilities[index]]

    class FixedDraws:
        def __init__(self, choices): self.choices = iter(choices)
        def random(self): return .1 if next(self.choices) == 0 else .9

    paths = [path for length in range(3) for path in product((0, 1), repeat=length)]
    regrets = {path: [0.0, 0.0] for path in paths}
    averages = {path: [0.0, 0.0] for path in paths}
    # Traverser 0 samples two opponent nodes; traverser 1 samples the root and
    # two descendant opponent nodes. There are exactly five random draws.
    for choices in product((0, 1), repeat=5):
        probability = math.prod(proposal[action] for action in choices)
        solver = ExternalSamplingCFR(lambda rng, traverser: (Tree(), root_weight),
            default_policy=lambda state: dict(enumerate(target)),
            proposal_policy=lambda state, sigma: dict(enumerate(proposal)))
        solver.rng = FixedDraws(choices)
        solver.solve(1)
        for path in paths:
            node = solver.nodes.get(repr(path))
            if node is not None:
                for action in (0, 1):
                    regrets[path][action] += probability * node.regrets[action]
                    averages[path][action] += probability * node.strategy_sum[action]

    def value(path):
        if len(path) == 3:
            return Tree(path).returns()[0]
        return sum(target[a] * value((*path, a)) for a in (0, 1))

    for path in paths:
        actor = len(path) % 2
        own_reach = math.prod(target[a] for depth, a in enumerate(path) if depth % 2 == actor)
        other_reach = math.prod(target[a] for depth, a in enumerate(path) if depth % 2 != actor)
        sign = 1 if actor == 0 else -1
        expected = [root_weight * other_reach * sign * (value((*path, a)) - value(path))
                    for a in (0, 1)]
        assert regrets[path] == pytest.approx(expected), path
        assert averages[path] == pytest.approx([root_weight * own_reach * p for p in target]), path


@pytest.mark.parametrize("proposal", [{0: 1.0}, {0: 0.0, 1: 1.0}, {},
                                      {0: -.1, 1: 1.1}, {0: float("nan"), 1: 1}, {2: 1}])
def test_invalid_action_proposals_fail_closed(proposal):
    solver = ExternalSamplingCFR(lambda rng, traverser: (Choice(), 1.0),
                                 proposal_policy=lambda state, target: proposal)
    with pytest.raises(ValueError):
        solver.solve(1)
    assert not solver.nodes
    assert solver.iterations == 0


def test_zero_target_proposal_branch_does_not_create_descendant_visits():
    class GuardedTree:
        def __init__(self, path=()): self.path = path
        def is_terminal(self): return len(self.path) == 2 or self.path == (0,)
        def is_chance_node(self): return False
        def current_player(self): return 0 if not self.path else 1
        def legal_actions(self): return [0, 1]
        def information_state_string(self, player): return "root" if not self.path else "unreachable"
        def child(self, action): return GuardedTree((*self.path, action))
        def returns(self): return [0.0, 0.0]

    class FixedDraws:
        # Traverser 0 enumerates both root actions and samples at the otherwise
        # unreachable player-1 node. Traverser 1 samples zero-target root action 1.
        def __init__(self): self.values = iter([.1, .9])
        def random(self): return next(self.values)

    solver = ExternalSamplingCFR(lambda rng, traverser: (GuardedTree(), 1.0),
        default_policy=lambda state: {0: 1.0, 1: 0.0},
        proposal_policy=lambda state, target: {0: .5, 1: .5})
    solver.rng = FixedDraws()
    stats = solver.solve(1)
    assert solver.nodes["root"].strategy_sum == (1.0, 0.0)
    assert solver.nodes["unreachable"].regret_updates == 0
    assert solver.nodes["unreachable"].average_updates == 1
    assert stats.nodes_visited == 5
    assert stats.terminal_evaluations == 2


def test_hidden_opponent_choice_has_one_information_set_and_no_oracle_value():
    def sample(rng, traverser):
        # Player 1 does not observe player 0's hidden root type. Correct play
        # cannot beat zero under the fair target, even though an oracle can win 1.
        hidden = rng.randrange(2)
        return Choice((1.0, -1.0) if hidden == 0 else (-1.0, 1.0), player=1), 1.0
    solver = ExternalSamplingCFR(sample, seed=7)
    solver.solve(1_000)
    assert list(solver.nodes) == ["1:shared"]
    sigma = solver.strategy("1:shared", [0, 1])
    expected = .5 * (sigma[0] - sigma[1]) + .5 * (-sigma[0] + sigma[1])
    assert expected == pytest.approx(0.0)
    clairvoyant = .5 * max(1.0, -1.0) + .5 * max(-1.0, 1.0)
    assert clairvoyant == 1.0
    assert sum(sigma.values()) == pytest.approx(1.0)


def test_simple_average_counts_own_reach_once_not_twice():
    class TwoMoves:
        def __init__(self, path=()): self.path = path
        def is_terminal(self): return self.path == (1,) or len(self.path) == 2
        def is_chance_node(self): return False
        def current_player(self): return 1
        def legal_actions(self): return [0, 1]
        def information_state_string(self, player): return "first" if not self.path else "second"
        def child(self, action): return TwoMoves((*self.path, action))
        def returns(self): return [0.0, 0.0]

    class FixedDraws:
        def __init__(self, first): self.draws = iter([first, .5])
        def random(self): return next(self.draws)

    average = [0.0, 0.0]
    for first_draw, probability in ((.1, .25), (.9, .75)):
        solver = ExternalSamplingCFR(lambda rng, traverser: (TwoMoves(), 1.0),
            default_policy=lambda state: {0: .25, 1: .75} if not state.path else {0: .4, 1: .6})
        solver.rng = FixedDraws(first_draw)
        solver.solve(1)
        sums = solver.nodes["second"].strategy_sum
        for action in (0, 1):
            average[action] += probability * sums[action]
    # Visiting "second" already happens with the player's own reach .25.
    # Weighting its update by .25 again would instead give [.025, .0375].
    assert average == pytest.approx([.1, .15])


def test_signed_regrets_frozen_iteration_and_correct_average():
    solver = ExternalSamplingCFR(lambda rng, traverser: (Choice(), 1.0))
    solver.solve(2)
    node = solver.nodes["0:shared"]
    assert node.regrets == pytest.approx([2.0, -6.0])
    assert node.strategy_sum == pytest.approx([1.5, .5])
    assert node.regret_updates == node.average_updates == 2
    assert solver.strategy("0:shared", [0, 1]) == {0: .75, 1: .25}
    assert solver.current_strategy("0:shared", [0, 1]) == {0: 1.0, 1: 0.0}


def test_blueprint_initialization_and_unvisited_fallback_only():
    solver = ExternalSamplingCFR(lambda rng, traverser: (Choice((0.0, 0.0)), 1.0),
                                 default_policy=lambda state: {0: 1.0, 1: 0.0})
    fallback = {0: .1, 1: .9}
    assert solver.strategy("unknown", [0, 1], fallback) == fallback
    solver.solve(1)
    assert solver.strategy("0:shared", [0, 1], fallback) == {0: 1.0, 1: 0.0}
    assert solver.current_strategy("0:shared", [0, 1]) == {0: .5, 1: .5}
    solver.solve(1)
    assert solver.strategy("0:shared", [0, 1], fallback) == {0: .75, 1: .25}


def test_deadline_and_adapter_abort_discard_the_entire_iteration():
    calls = 0
    def sample(rng, traverser):
        nonlocal calls
        calls += 1
        if calls == 4:
            raise SearchBudgetExpired("second player did not finish")
        return Choice(), 1.0
    solver = ExternalSamplingCFR(sample)
    solver.solve(1)
    before = solver.nodes
    stats = solver.solve(2)
    assert stats.stopped_reason == "time_limit"
    assert stats.iterations_completed == 0
    assert stats.total_iterations == 1
    assert solver.nodes == before
    assert solver.deadline is None
    untouched = ExternalSamplingCFR(lambda rng, traverser: (Choice(), 1.0))
    stats = untouched.solve(100, time_budget_seconds=0.0)
    assert stats.stopped_reason == "time_limit"
    assert stats.nodes_visited == stats.infosets == stats.iterations_completed == 0
    assert untouched.strategy("0:shared", [0, 1], {0: 1.0}) == {0: 1.0, 1: 0.0}


def test_deadline_after_slow_terminal_callback_cannot_commit():
    now = [0.0]
    class SlowTerminal(Choice):
        def child(self, action): return SlowTerminal(self.utilities, self.player, action)
        def returns(self):
            now[0] = 10.0
            return super().returns()
    solver = ExternalSamplingCFR(lambda rng, traverser: (SlowTerminal(), 1.0), clock=lambda: now[0])
    stats = solver.solve(1, time_budget_seconds=1.0)
    assert stats.stopped_reason == "time_limit"
    assert stats.iterations_completed == 0
    assert not solver.nodes


def test_node_limit_does_not_turn_partial_tree_into_a_game_value():
    solver = ExternalSamplingCFR(lambda rng, traverser: (Choice(), 1.0), max_nodes_per_iteration=3)
    stats = solver.solve(100)
    assert stats.stopped_reason == "node_limit"
    assert stats.iterations_completed == 0
    assert not solver.nodes


def test_discount_warmup_and_resume_count_completed_iterations():
    solver = ExternalSamplingCFR(lambda rng, traverser: (Choice(), 1.0),
                                 regret_discount_iterations=2, average_warmup_iterations=1)
    solver.solve(1)
    assert solver.nodes["0:shared"].strategy_sum == (0.0, 0.0)
    assert solver.strategy("0:shared", [0, 1], {1: 1}) == {0: 0.0, 1: 1.0}
    solver.solve(1)
    node = solver.nodes["0:shared"]
    assert node.regrets == pytest.approx([2 * math.sqrt(2 / 3), -2 * math.sqrt(2 / 3) - 4])
    assert node.strategy_sum == (1.0, 0.0)
    assert node.average_updates == 1


@pytest.mark.parametrize("probabilities", [[], [(0, -.1), (1, 1.1)],
                         [(0, .5), (1, .6)], [(0, float("nan")), (1, 1.0)],
                         [(0, .5), (0, .5)], [(0, 1.0)]])
def test_invalid_chance_models_are_rejected(probabilities):
    class Chance(Choice):
        def is_chance_node(self): return True
        def chance_outcomes(self): return probabilities
    solver = ExternalSamplingCFR(lambda rng, traverser: (Chance(), 1.0))
    with pytest.raises(ValueError, match="chance"):
        solver.solve(1)
    assert not solver.nodes


@pytest.mark.parametrize("weight", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_root_importance_weights_fail_closed(weight):
    solver = ExternalSamplingCFR(lambda rng, traverser: (Choice(), weight))
    with pytest.raises(ValueError, match="importance weight"):
        solver.solve(1)
    assert not solver.nodes


def test_inconsistent_information_sets_fail_closed():
    solver = ExternalSamplingCFR(lambda rng, traverser: (Choice(), 1.0))
    solver.solve(1)
    with pytest.raises(ValueError, match="identical ordered"):
        solver.strategy("0:shared", [1, 0])
    with pytest.raises(ValueError, match="illegal"):
        solver.strategy("missing", [0, 1], {2: 1.0})
    with pytest.raises(ValueError, match="finite"):
        solver.strategy("missing", [0, 1], {0: float("nan")})


def test_invalid_updates_cannot_mutate_committed_tables():
    solver = ExternalSamplingCFR(lambda rng, traverser: (Choice(), 1.0))
    solver.solve(1)
    before = solver.nodes
    solver.root_sampler = lambda rng, traverser: (Choice((1e308, -1e308)), 100.0)
    with pytest.raises((ValueError, OverflowError)):
        solver.solve(1)
    assert solver.nodes == before
