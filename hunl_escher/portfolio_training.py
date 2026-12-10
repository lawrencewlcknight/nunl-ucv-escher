"""Offline self-generative bilateral response learning and independent value gates.

The blueprint is immutable. Policy-gradient responses observe DecisionViews,
never the opponent's cards. Both hypothetical hands are permitted only in the
continuation-utility training target. No validation deal is used for fitting.
The learned value model is a finite-rank approximation, not a safety theorem.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np

from .benchmark_sources import benchmark_profile
from .modicum import (BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX,
                      JointRootSampler, public_context, rebuild_public, normalise)
from .persistent_search import NativeCommittedBeliefs, native_probabilities
from .search_cfr import SearchBudgetExpired
from .train import write_json


TRAINING_REVISION = 1


@dataclass(frozen=True)
class PortfolioTrainingConfig:
    seed: int = 20261210
    strategies_per_seat: int = 9
    training_flop_roots: int = 64
    validation_flop_roots: int = 32
    response_episodes: int = 8192
    response_batch: int = 256
    response_validation_pairs: int = 1024
    payoff_training_cells: int = 16384
    payoff_rollouts_per_cell: int = 4
    payoff_final_cells: int = 65536
    payoff_epochs: int = 12
    payoff_rank: int = 32
    payoff_hidden: int = 128
    payoff_replay_rows: int = 262144
    validation_cells_per_pair_street: int = 16
    validation_rollouts_per_cell: int = 64
    solver_seconds: float = 20.
    solver_iterations: int = 512
    solver_min_iterations: int = 64
    max_raises: int = 2
    max_nodes: int = 4096
    threads: int = 4
    max_noise_adjusted_rmse_bb: float = 1.
    max_bias_upper_bb: float = .5
    min_response_tv: float = .01
    max_response_degradation_bb: float = 1.
    min_response_positive_fraction: float = .5

    def __post_init__(self):
        integers = ('strategies_per_seat', 'training_flop_roots', 'validation_flop_roots',
            'response_episodes', 'response_batch', 'response_validation_pairs',
            'payoff_training_cells', 'payoff_rollouts_per_cell', 'payoff_final_cells',
            'payoff_epochs', 'payoff_rank', 'payoff_hidden', 'payoff_replay_rows',
            'validation_cells_per_pair_street', 'validation_rollouts_per_cell',
            'solver_iterations', 'solver_min_iterations', 'max_raises', 'max_nodes', 'threads')
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError('Invalid training seed')
        if any(type(getattr(self, k)) is not int or getattr(self, k) < 1 for k in integers):
            raise ValueError('Training counts must be positive integers')
        if not 2 <= self.strategies_per_seat <= 10:
            raise ValueError('Library requires two to ten strategies per seat')
        if (self.solver_min_iterations <= 16 or self.solver_iterations < self.solver_min_iterations
                or self.validation_rollouts_per_cell < 2 or self.response_validation_pairs < 2
                or self.validation_cells_per_pair_street < 2):
            raise ValueError('Insufficient averaging or variance observations')
        for k in ('solver_seconds', 'max_noise_adjusted_rmse_bb', 'max_bias_upper_bb',
                  'min_response_tv', 'max_response_degradation_bb', 'min_response_positive_fraction'):
            if not math.isfinite(getattr(self, k)) or getattr(self, k) <= 0:
                raise ValueError('Invalid threshold: ' + k)
        if self.min_response_tv > 1 or self.min_response_positive_fraction > 1:
            raise ValueError('Invalid response gate probability')


def _check(deadline):
    if time.monotonic() >= deadline:
        raise SearchBudgetExpired()


def stream(seed, purpose, generation=0, seat=0):
    """Stable, disjoint semantic RNG streams; validation never advances fitting."""
    return np.random.default_rng(np.random.SeedSequence([seed, purpose, generation, seat]))


def _draw(probabilities, rng):
    probabilities = normalise(probabilities)
    actions = sorted(probabilities)
    return actions[int(rng.choice(len(actions), p=[probabilities[a] for a in actions]))]


def _chance(state, rng):
    outcomes = state.chance_outcomes()
    actions, weights = zip(*outcomes)
    state.apply_native_action(int(rng.choice(actions, p=np.asarray(weights) / sum(weights))))


def compatible_deal(board, rng):
    cards = rng.choice([c for c in range(52) if c not in board], 4, replace=False)
    return tuple(sorted(map(int, cards[:2]))), tuple(sorted(map(int, cards[2:])))


def boundary_state(game, boundary, hands):
    return rebuild_public(game, boundary.public_history, boundary.board_cards, hands)


def future_streams(state, seed):
    """A fixed unseen deck and separate seat/choice draws for paired rollouts."""
    streams = np.random.SeedSequence(int(seed)).spawn(4)
    available = [c for c in range(52) if c not in state._cards]
    deck = iter(np.random.default_rng(streams[0]).permutation(available))
    actions = [np.random.default_rng(streams[p+1]) for p in (0,1)]
    return deck, actions, np.random.default_rng(streams[3])


def rollout_batch(game, portfolio, states, choices, seeds, *, deadline=math.inf):
    """Batched neural continuation rollouts; future cards use independent RNGs.

    Each player commits its own continuation at this leaf information set.
    Policies see only their own DecisionView. The two choices are never input
    to the other player's network. Common seeds allow paired comparisons.
    """
    states = [s.clone() for s in states]
    futures = [future_streams(state,seed) for state,seed in zip(states,seeds)]
    if len(states) != len(choices) or len(states) != len(seeds):
        raise ValueError('Mismatched rollout inputs')
    for _ in range(game.max_game_length() + 16):
        _check(deadline)
        groups = defaultdict(list)
        active = False
        for i, state in enumerate(states):
            if state.is_terminal():
                continue
            active = True
            if state.is_chance_node():
                state.apply_native_action(int(next(futures[i][0])))
            else:
                actor = state.current_player()
                groups[(actor, int(choices[i][actor]))].append(i)
        if not active:
            values = np.asarray([s.returns()[0] / 100. for s in states])
            if not np.isfinite(values).all() or (abs(values) > 200 + 1e-8).any():
                raise ValueError('Invalid continuation settlement')
            return values
        for (actor, choice), indices in groups.items():
            views = [states[i].decision_view() for i in indices]
            probabilities = portfolio.many(views, actor, choice)
            for i, row in zip(indices, probabilities):
                states[i].apply_action(_draw(row, futures[i][1][actor]))
    raise RuntimeError('Continuation exceeded engine game-length bound')


def make_roots(game, blueprint, count, rng, *, forbidden_boards=(), deadline=math.inf):
    """P368 public histories plus deliberately broad menu exploration.

    Training and validation flop boards are disjoint. Public roots retain
    blueprint-conditioned ranges; every private holding remains represented.
    """
    oracle = BlueprintOracle(blueprint, 100000)
    roots, seen = [], set(tuple(sorted(x)) for x in forbidden_boards)
    pre = game.new_initial_state()
    for c in (0, 1, 2, 3):
        pre.apply_native_action(c)
    roots.append((pre, np.ones((2, len(HANDS)))))
    # Cover the live preflop abstraction's non-all-in betting histories before
    # adding stochastic scenarios. Otherwise 32 self-play hands could miss
    # almost all large-pot branches and make the next-street model unusable.
    public_leaves = [b for b in enumerate_boundaries(game, pre) if not b.all_in]
    for boundary in public_leaves[:count]:
        _check(deadline)
        while True:
            board = tuple(map(int, rng.choice(52, 3, replace=False)))
            if tuple(sorted(board)) not in seen:
                break
        seen.add(tuple(sorted(board)))
        hands = compatible_deal(board, rng)
        state = boundary_state(game, boundary, hands)
        for card in board:
            state.apply_native_action(card)
        beliefs = NativeCommittedBeliefs(game, oracle, 1e-6)
        root, reach = beliefs.at(state.decision_view())
        roots.append((root, reach))
    attempts = 0
    while len(roots) <= count:
        _check(deadline)
        attempts += 1
        if attempts > count * 1000:
            raise RuntimeError('Could not obtain independent flop roots')
        state = game.new_initial_state()
        for c in rng.choice(52, 4, replace=False):
            state.apply_native_action(int(c))
        for _ in range(game.max_game_length() + 16):
            _check(deadline)
            if state.is_terminal():
                break
            if state.is_chance_node():
                _chance(state, rng)
                continue
            view = state.decision_view()
            if view.street == 1:
                key = tuple(sorted(view.board_cards))
                if key not in seen:
                    seen.add(key)
                    beliefs = NativeCommittedBeliefs(game, oracle, 1e-6)
                    root, reach = beliefs.at(view)
                    roots.append((root, reach))
                break
            if view.street > 1:
                break
            probabilities = oracle.probabilities(view)
            # Exploration is only for scenario collection, never the benchmark.
            probabilities = {a: .8*p + .2/len(probabilities) for a, p in probabilities.items()}
            state.apply_action(_draw(probabilities, rng))
    return roots


def enumerate_boundaries(game, root, *, max_raises=2, max_nodes=4096):
    from .continuation_portfolio import Boundary
    result, count = [], 0
    def visit(state, raises):
        nonlocal count
        count += 1
        if count > max_nodes:
            raise ValueError('Offline public tree exceeds structural budget')
        if state.is_terminal():
            return
        if state.is_chance_node():
            result.append(Boundary.from_state(state))
            return
        view = state.decision_view()
        actions = sorted({a for a in view.native_actions if a is not None
                          and (a < 2 or raises < max_raises)})
        for action in actions:
            child = state.clone()
            child.apply_native_action(action)
            visit(child, raises + int(action >= 2))
    visit(root, 0)
    return result


def sample_payoffs(game, portfolio, boundaries, count, repeats, rng, *, deadline=math.inf):
    from .continuation_portfolio import PayoffRow
    by_street = {n: [b for b in boundaries if len(b.board_cards) == n] for n in (0, 3)}
    if not all(by_street.values()):
        raise ValueError('Payoff fitting needs both early streets')
    rows = []
    for offset in range(0, count, 64):
        _check(deadline)
        records, states, choices, seeds = [], [], [], []
        for index in range(offset, min(count, offset + 64)):
            street = (0, 3)[index % 2]
            pool = by_street[street]
            boundary = pool[int(rng.integers(len(pool)))]
            hands = compatible_deal(boundary.board_cards, rng)
            # Independent balanced Cartesian choices, not correlated diagonals.
            pair = (int(rng.integers(portfolio.sizes[0])), int(rng.integers(portfolio.sizes[1])))
            records.append((boundary, hands, pair))
            public = boundary_state(game, boundary, hands)
            states.extend([public] * repeats)
            choices.extend([pair] * repeats)
            seeds.extend(map(int, rng.integers(0, 2**63, repeats)))
        values = rollout_batch(game, portfolio, states, choices, seeds, deadline=deadline)
        for index, (boundary, hands, pair) in enumerate(records):
            # Keep individual draws: different repetitions are not fake cells.
            for value in values[index * repeats:(index+1) * repeats]:
                rows.append(PayoffRow(boundary, HAND_INDEX[hands[0]], HAND_INDEX[hands[1]],
                                      pair[0], pair[1], float(value)))
    return rows


def solve_teachers(game, blueprint, payoff, roots, config, deadline):
    from .portfolio_range_search import PortfolioRangeSearch
    teachers, reports = [], []
    for root, reach in roots:
        _check(deadline)
        until = min(deadline, time.monotonic() + config.solver_seconds)
        oracle = BlueprintOracle(blueprint, 100000)
        oracle.deadline = until
        solver = PortfolioRangeSearch(game, root, reach, oracle, payoff,
            max_raises=config.max_raises, max_nodes=config.max_nodes, deadline=until,
            threads=config.threads, average_delay=16, warm_start_weight=15)
        stats = solver.advance(config.solver_iterations, deadline=until)
        if stats['iterations'] < config.solver_min_iterations:
            raise RuntimeError('Offline teacher did not reach full-range maturity')
        teachers.append(solver)
        reports.append(stats)
    return teachers, reports


def response_episodes(game, portfolio, seat, choice, roots, teachers, count, rng,
                      *, deadline=math.inf, collect=True, force_blueprint=False):
    """On-policy response against frozen solved early play and leaf mixtures.

    Opponent continuation selections depend on its own hand and boundary
    information only. The responding policy never receives teacher private
    ranges, hole cards, terminal board or selected opponent continuation.
    """
    from .continuation_portfolio import Boundary
    episodes = []
    for i in range(count):
        index = i % len(roots)
        root, reach = roots[index]
        marginal = reach[0].copy()
        representative = HANDS[int(np.flatnonzero(marginal > 0)[0])]
        sampler = JointRootSampler(game, root, reach, 0, representative, 0.)
        state, weight = sampler.sample(random.Random(int(rng.integers(2**63))))
        if abs(weight - 1) > 1e-8:
            raise ValueError('Response episodes require on-target root sampling')
        deck, actions, choices = future_streams(state,int(rng.integers(2**63)))
        episodes.append(dict(state=state, teacher=teachers[index], selected=None,
            deck=deck, action_rngs=actions, choice_rng=choices, trajectory=[], fallback=0))
    for _ in range(game.max_game_length() + 16):
        _check(deadline)
        groups = defaultdict(list)
        active = False
        for i, episode in enumerate(episodes):
            state, teacher = episode['state'], episode['teacher']
            if state.is_terminal():
                continue
            active = True
            if state.is_chance_node():
                if episode['selected'] is None:
                    boundary = Boundary.from_state(state)
                    opponent = 1-seat
                    hand = HAND_INDEX[tuple(sorted(state._cards[2*opponent:2*opponent+2]))]
                    try:
                        distribution = teacher.continuation_at(boundary, opponent)[hand]
                        episode['selected'] = int(episode['choice_rng'].choice(len(distribution), p=distribution))
                    except KeyError:
                        episode['selected'] = 0
                        episode['fallback'] += 1
                state.apply_native_action(int(next(episode['deck'])))
                continue
            actor = state.current_player()
            view = state.decision_view()
            if actor == seat:
                groups[(actor, 0 if force_blueprint else choice)].append(i)
            elif episode['selected'] is None:
                try:
                    actions, rows = teacher.policy_at(public_context(view))
                    hand = HAND_INDEX[tuple(sorted(view.hole_cards))]
                    probabilities = dict(zip(actions, map(float, rows[hand])))
                    state.apply_native_action(_draw(probabilities, episode['action_rngs'][actor]))
                except KeyError:
                    episode['fallback'] += 1
                    groups[(actor, 0)].append(i)
            else:
                groups[(actor, episode['selected'])].append(i)
        if not active:
            observations, actions, returns, scores = [], [], [], []
            for episode in episodes:
                score = float(episode['state'].returns()[seat]) / 100.
                scores.append(score)
                for view, action in episode['trajectory']:
                    observations.append(view)
                    actions.append(action)
                    returns.append(score)
            return observations, actions, np.asarray(returns), np.asarray(scores), sum(e['fallback'] for e in episodes)
        for (actor, selected), indices in groups.items():
            views = [episodes[i]['state'].decision_view() for i in indices]
            probabilities = portfolio.many(views, actor, selected)
            for i, view, row in zip(indices, views, probabilities):
                action = _draw(row, episodes[i]['action_rngs'][actor])
                if actor == seat and collect:
                    episodes[i]['trajectory'].append((view, action))
                episodes[i]['state'].apply_action(action)
    raise RuntimeError('Response episode exceeded game-length bound')


def train_generated_response(game, portfolio, seat, roots, teachers, config, generation, deadline):
    from .continuation_portfolio import train_response
    choice = portfolio.add_response(seat, name=f'generated_{generation}_seat_{seat}',
                                    seed=config.seed + generation * 10 + seat)
    rng = stream(config.seed, 31, generation, seat)
    baseline, count, fallback, samples = 0., 0, 0, 0
    losses = []
    for offset in range(0, config.response_episodes, config.response_batch):
        views, actions, rewards, scores, misses = response_episodes(game, portfolio, seat, choice,
            roots, teachers, min(config.response_batch, config.response_episodes-offset), rng,
            deadline=deadline)
        if views:
            # Baseline comes from PRIOR batches and is independent of this action.
            advantages = (rewards-baseline) / 50.
            losses.append(train_response(portfolio, seat, choice, views, actions, advantages,
                                         epochs=1, lr=3e-4, method='policy_gradient', deadline=deadline))
            samples += len(views)
        baseline = (baseline * count + scores.sum()) / (count + len(scores))
        count += len(scores)
        fallback += misses
    return choice, dict(seat=seat, choice=choice, episodes=count, decision_samples=samples,
        mean_training_return_bb=baseline, teacher_off_tree_fallbacks=fallback, updates=len(losses))


def _interval(values):
    values = np.asarray(values, float)
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError('Need at least two finite independent observations')
    se = float(values.std(ddof=1) / math.sqrt(len(values)))
    mean = float(values.mean())
    return dict(count=len(values), mean=mean, se=se, lower=mean-1.96*se, upper=mean+1.96*se)


def validate_response(game, portfolio, seat, choice, roots, teachers, config, generation, deadline):
    # Disjoint validation seeds, never used by policy fitting. Independent
    # replay of identical RNG seeds gives a paired baseline (not same actions).
    differences, probes = [], []
    for offset in range(0, config.response_validation_pairs, config.response_batch):
        count = min(config.response_batch, config.response_validation_pairs-offset)
        local_seed = int(stream(config.seed, 41, generation, seat).integers(2**63)) + offset
        views, _, _, learned, _ = response_episodes(game, portfolio, seat, choice, roots, teachers,
            count, np.random.default_rng(local_seed), deadline=deadline)
        _, _, _, base, _ = response_episodes(game, portfolio, seat, choice, roots, teachers,
            count, np.random.default_rng(local_seed), deadline=deadline, collect=False, force_blueprint=True)
        differences.extend(learned-base)
        probes.extend(views[:128])
    # Difference from EVERY existing policy, not merely from index-zero P368.
    distances = []
    current = portfolio.many(probes, seat, choice)
    for previous in range(choice):
        old = portfolio.many(probes, seat, previous)
        distances.append(float(np.mean([.5*sum(abs(p.get(a, 0)-q.get(a, 0))
                    for a in set(p)|set(q)) for p, q in zip(current, old)])) if probes else 0.)
    result = _interval(differences)
    result.update(seat=seat, choice=choice, nearest_policy_tv=min(distances, default=0),
        comparison='paired generated response minus P368 against frozen solved teacher',
        independent_validation=True)
    result['passed'] = (result['lower'] >= -config.max_response_degradation_bb
                        and result['nearest_policy_tv'] >= config.min_response_tv)
    return result


def validation_metrics(cells, config, *, choices=None):
    """Cells, not repeated rollouts, are independent units for error analysis.

    Report MC noise separately; subtract its known estimated contribution to
    mean-square error. Bias intervals use independent cell residuals. Gates
    apply separately to both streets and every ordered continuation pair.
    """
    choices = (config.strategies_per_seat,) * 2 if choices is None else tuple(choices)
    if len(choices) != 2 or any(type(size) is not int or size < 1 for size in choices):
        raise ValueError('Expected continuation choices must be two positive integers')
    expected_pairs = {f'pair_{street}_{c0}_{c1}' for street in (0, 1)
                      for c0 in range(choices[0]) for c1 in range(choices[1])}
    grouped = defaultdict(list)
    for cell in cells:
        values = np.asarray(cell['rollouts'], float)
        if len(values) < 2 or not np.isfinite(values).all() or not math.isfinite(cell['prediction']):
            raise ValueError('Invalid payoff validation cell')
        residual = cell['prediction'] - float(values.mean())
        noise = float(values.var(ddof=1) / len(values))
        item = (residual, noise)
        grouped['all'].append(item)
        grouped[f"street_{cell['street']}"].append(item)
        grouped[f"pair_{cell['street']}_{cell['c0']}_{cell['c1']}"].append(item)
    summaries = {}
    for label, entries in grouped.items():
        residuals, noise = np.asarray(entries).T
        mean = float(residuals.mean())
        se = float(residuals.std(ddof=1) / math.sqrt(len(entries))) if len(entries) > 1 else None
        excess = math.sqrt(max(0., float(np.mean(residuals**2-noise))))
        summaries[label] = dict(cells=len(entries), bias_bb=mean,
            bias_95_upper_absolute_bb=abs(mean)+1.96*se if se is not None else None,
            rmse_bb=math.sqrt(float(np.mean(residuals**2))), noise_adjusted_rmse_bb=excess,
            mean_monte_carlo_se_bb=math.sqrt(float(noise.mean())))
    # Pair-level mean bounds with sixteen cells are diagnostic; the per-pair
    # excess RMSE still gates, so gross strategy-specific failure cannot hide.
    required = ['all', 'street_0', 'street_1']
    present_pairs = {label for label in summaries if label.startswith('pair_')}
    missing = sorted(expected_pairs - present_pairs)
    unexpected = sorted(present_pairs - expected_pairs)
    incorrect_counts = {label: summaries[label]['cells'] for label in sorted(expected_pairs & present_pairs)
                        if summaries[label]['cells'] != config.validation_cells_per_pair_street}
    complete_coverage = not missing and not unexpected and not incorrect_counts
    passed = all(k in summaries for k in required) and complete_coverage
    for label, row in summaries.items():
        passed &= row['noise_adjusted_rmse_bb'] <= config.max_noise_adjusted_rmse_bb
        if label in required:
            bound = row['bias_95_upper_absolute_bb']
            passed &= bound is not None and bound <= config.max_bias_upper_bb
    return dict(passed=bool(passed), cells=len(cells), strata=summaries,
        coverage=dict(complete=complete_coverage, expected_choices=list(choices),
            expected_ordered_pairs_per_street=int(np.prod(choices)),
            expected_cells_per_pair_street=config.validation_cells_per_pair_street,
            missing_pair_strata=missing, unexpected_pair_strata=unexpected,
            incorrect_pair_cell_counts=incorrect_counts),
        thresholds=dict(max_noise_adjusted_rmse_bb=config.max_noise_adjusted_rmse_bb,
                        max_bias_upper_bb=config.max_bias_upper_bb),
        caveat='Empirical held-out utility calibration, not an exploitability or worst-case value guarantee.')


def validate_payoff(game, portfolio, payoff, boundaries, config, deadline):
    from .continuation_portfolio import PayoffRow
    rng = stream(config.seed, 51)
    pools = {n: [b for b in boundaries if len(b.board_cards) == n] for n in (0, 3)}
    cells = []
    for street, n in enumerate((0, 3)):
        for c0 in range(portfolio.sizes[0]):
            for c1 in range(portfolio.sizes[1]):
                for _ in range(config.validation_cells_per_pair_street):
                    _check(deadline)
                    boundary = pools[n][int(rng.integers(len(pools[n])))]
                    hands = compatible_deal(boundary.board_cards, rng)
                    state = boundary_state(game, boundary, hands)
                    repeats = config.validation_rollouts_per_cell
                    values = rollout_batch(game, portfolio, [state]*repeats, [(c0,c1)]*repeats,
                        rng.integers(2**63, size=repeats), deadline=deadline)
                    row = PayoffRow(boundary, HAND_INDEX[hands[0]], HAND_INDEX[hands[1]], c0,c1,0.)
                    prediction = float(payoff.predict_rows([row])[0])
                    cells.append(dict(street=street,c0=c0,c1=c1,prediction=prediction,
                                      rollouts=values.tolist()))
    report = validation_metrics(cells, config, choices=tuple(portfolio.sizes))
    report.update(ordered_pairs_per_street=int(np.prod(portfolio.sizes)),
        rollouts=len(cells)*config.validation_rollouts_per_cell,
        validation_stream=[config.seed,51], disjoint_flop_boards=True)
    return report


def quality_gate_failure_reasons(payoff_validation, response_validation, config):
    """Explain existing gate outcomes without changing their acceptance rules."""
    reasons = []
    strata = payoff_validation.get('strata', {})
    coverage = payoff_validation.get('coverage', {})
    if not coverage.get('complete', False):
        reasons.append(dict(code='payoff_coverage_incomplete',
            missing_pair_strata=coverage.get('missing_pair_strata', []),
            unexpected_pair_strata=coverage.get('unexpected_pair_strata', []),
            incorrect_pair_cell_counts=coverage.get('incorrect_pair_cell_counts', {})))
    excess = [(label, row['noise_adjusted_rmse_bb']) for label, row in strata.items()
              if row.get('noise_adjusted_rmse_bb') is not None
              and row['noise_adjusted_rmse_bb'] > config.max_noise_adjusted_rmse_bb]
    if excess:
        worst_label, worst_value = max(excess, key=lambda item: item[1])
        reasons.append(dict(code='payoff_rmse_exceeded', metric='noise_adjusted_rmse_bb',
            maximum=config.max_noise_adjusted_rmse_bb, failed_strata=len(excess),
            checked_strata=len(strata),
            aggregate={label: strata[label].get('noise_adjusted_rmse_bb')
                       for label in ('all', 'street_0', 'street_1') if label in strata},
            worst=dict(stratum=worst_label, value=worst_value)))
    bias = [dict(stratum=label, value=strata[label].get('bias_95_upper_absolute_bb'))
            for label in ('all', 'street_0', 'street_1') if label in strata
            and (strata[label].get('bias_95_upper_absolute_bb') is None
                 or strata[label]['bias_95_upper_absolute_bb'] > config.max_bias_upper_bb)]
    if bias:
        reasons.append(dict(code='payoff_bias_exceeded', metric='bias_95_upper_absolute_bb',
                            maximum=config.max_bias_upper_bb, failures=bias))
    if not payoff_validation.get('passed', False) and not reasons:
        reasons.append(dict(code='payoff_gate_failed',
                            description='The payoff validation did not pass; inspect payoff_validation.json.'))
    response_reasons = []
    responses = response_validation.get('responses', [])
    diversity = [dict(seat=row['seat'], choice=row['choice'], value=row['nearest_policy_tv'])
                 for row in responses if row['nearest_policy_tv'] < config.min_response_tv]
    if diversity:
        response_reasons.append(dict(code='response_diversity_below_minimum', metric='nearest_policy_tv',
                                      minimum=config.min_response_tv, failures=diversity))
    degradation = [dict(seat=row['seat'], choice=row['choice'], value=row['lower'])
                   for row in responses if row['lower'] < -config.max_response_degradation_bb]
    if degradation:
        response_reasons.append(dict(code='response_lower_bound_below_minimum',
            metric='paired_return_95_lower_bb', minimum=-config.max_response_degradation_bb,
            failures=degradation))
    positive = response_validation.get('positive_fraction')
    if positive is not None and positive < config.min_response_positive_fraction:
        response_reasons.append(dict(code='insufficient_positive_responses', metric='positive_fraction',
                                      minimum=config.min_response_positive_fraction, value=positive))
    if not response_validation.get('passed', False) and not response_reasons:
        response_reasons.append(dict(code='response_gate_failed',
            description='The response validation did not pass; inspect response_validation.json.'))
    return reasons + response_reasons


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _support(boundaries):
    result = {}
    for size in (0,3):
        selected = [b for b in boundaries if len(b.board_cards)==size]
        result[str(size)] = dict(min_pot=min(sum(b.contributions) for b in selected),
            max_pot=max(sum(b.contributions) for b in selected),
            max_history=max(len(b.public_history) for b in selected),
            betting_signatures=sorted({_betting_signature(b) for b in selected}))
    return result


def _betting_signature(boundary):
    # Board identity generalizes through the held-out-board validation; unseen
    # bet histories/amounts do not. Chance identity is already redacted.
    return json.dumps([boundary.public_history, boundary.contributions], separators=(',', ':'))


class CalibratedPayoff:
    """Reject out-of-support live leaves; never silently extrapolate bet scale."""
    def __init__(self, model, support):
        self.model, self.support, self.choices = model, support, tuple(model.choices)
        self.signatures = {key: frozenset(value['betting_signatures']) for key,value in support.items()}

    def factors(self, boundary):
        from .range_search import RangeSearchLimit
        domain = self.support.get(str(len(boundary.board_cards)))
        if (domain is None or not domain['min_pot'] <= sum(boundary.contributions) <= domain['max_pot']
                or len(boundary.public_history) > domain['max_history']):
            raise RangeSearchLimit('Boundary outside validated continuation support')
        if _betting_signature(boundary) not in self.signatures[str(len(boundary.board_cards))]:
            raise RangeSearchLimit('Betting history outside validated continuation support')
        return self.model.factors(boundary)


def load_validated_artifacts(directory, blueprint):
    from .continuation_portfolio import Portfolio, LowRankPayoff
    root = Path(directory)
    if root.is_symlink() or (root/'manifest.json').is_symlink():
        raise ValueError('Learned artifact roots must not be symbolic links')
    manifest = json.loads((root/'manifest.json').read_text())
    if (manifest.get('revision') != TRAINING_REVISION or manifest.get('quality_gate_passed') is not True
            or manifest.get('blueprint_sha256') != benchmark_profile(368)['policy_sha256']):
        raise ValueError('Portfolio is not a validated P368 artifact')
    checkpoint_path = getattr(blueprint, 'checkpoint_path', None)
    if checkpoint_path is None or _hash(checkpoint_path) != manifest['blueprint_sha256']:
        raise ValueError('Loaded blueprint does not match validated portfolio')
    files = manifest.get('files', {})
    required_files = {'portfolio/metadata.json', 'portfolio/arrays.npz',
                      'payoff/metadata.json', 'payoff/arrays.npz'}
    if set(files) != required_files:
        raise ValueError('Learned manifest must cover exactly the policy and payoff files')
    for name, expected in files.items():
        relative = Path(name)
        path = root / relative
        if (relative.is_absolute() or '..' in relative.parts
                or any(p.is_symlink() for p in (path,*path.parents) if p==root or root in p.parents)
                or not path.is_file() or _hash(path) != expected):
            raise ValueError('Invalid or changed learned artifact: ' + name)
    portfolio = Portfolio.load(root/'portfolio', blueprint)
    payoff = LowRankPayoff.load(root/'payoff')
    if list(portfolio.sizes) != manifest['sizes'] or tuple(payoff.choices) != tuple(portfolio.sizes):
        raise ValueError('Library choices differ from validated model')
    return portfolio, CalibratedPayoff(payoff, manifest['support'])


def train_portfolio(game, blueprint, output, config=None, deadline=math.inf):
    from .continuation_portfolio import Portfolio, LowRankPayoff
    config = config or PortfolioTrainingConfig()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = getattr(blueprint, 'checkpoint_path', None)
    if checkpoint is None or _hash(checkpoint) != benchmark_profile(368)['policy_sha256']:
        raise ValueError('Self-generation requires the pinned frozen P368 checkpoint')
    write_json(output/'training_design.json', dict(revision=TRAINING_REVISION, config=asdict(config),
        procedure='solve current portfolio, train both approximate responses against frozen teacher, add together',
        payoff='hand-pair/choice-pair conditioned low-rank utility with exact blocker contractions',
        training_streams=[11,21,22,31], validation_streams=[12,41,51],
        value_target='fixed learned continuation policies; later live re-solving is not rolled out',
        caveats=['Bilateral extension; not an exact replication of Modicum.',
                 'The fixed-policy continuation model differs from subsequent late-street re-solving.',
                 'Quality gates are empirical. Full-game safety or improved strength is not guaranteed.']))
    report = dict(status='TRAINING', quality_gate=dict(passed=False), generations=[],
                  started_unix=time.time(), requested_sizes=[config.strategies_per_seat]*2)
    def publish():
        report['updated_unix'] = time.time()
        write_json(output/'training_report.json', report)
    publish()
    try:
        roots = make_roots(game, blueprint, config.training_flop_roots, stream(config.seed,11), deadline=deadline)
        boards = [r._cards[4:] for r,_ in roots if len(r._cards[4:])==3]
        validation_roots = make_roots(game, blueprint, config.validation_flop_roots,
            stream(config.seed,12), forbidden_boards=boards, deadline=deadline)
        boundaries = [b for root,_ in roots for b in enumerate_boundaries(game,root,
            max_raises=config.max_raises,max_nodes=config.max_nodes)]
        validation_boundaries = [b for root,_ in validation_roots for b in enumerate_boundaries(game,root,
            max_raises=config.max_raises,max_nodes=config.max_nodes)]
        portfolio = Portfolio(blueprint, seed=config.seed)
        payoff = LowRankPayoff(choices=portfolio.sizes,rank=config.payoff_rank,
                              hidden_size=config.payoff_hidden, seed=config.seed)
        replay, responses = [], []
        for generation in range(1, config.strategies_per_seat):
            _check(deadline)
            report.update(generation=generation,phase='sampling_continuation_utilities')
            publish()
            new_rows = sample_payoffs(game, portfolio, boundaries,config.payoff_training_cells,
                config.payoff_rollouts_per_cell,stream(config.seed,21,generation),deadline=deadline)
            replay.extend(new_rows)
            if len(replay)>config.payoff_replay_rows:
                indices = stream(config.seed,22,generation).choice(len(replay),config.payoff_replay_rows,replace=False)
                replay = [replay[int(i)] for i in indices]
            report['phase']='fitting_continuation_utilities'
            publish()
            fit = payoff.fit(replay, epochs=config.payoff_epochs,deadline=deadline,seed=config.seed+generation)
            report['phase']='solving_teachers'
            publish()
            teachers, teacher_stats = solve_teachers(game,blueprint,payoff,roots,config,deadline)
            validation_teachers, _ = solve_teachers(game,blueprint,payoff,validation_roots,config,deadline)
            generation_report = dict(generation=generation, teacher_sizes=list(portfolio.sizes),
                                     payoff_rows=len(replay), payoff_fit=fit,teachers=teacher_stats,responses=[])
            # Both teachers reference the OLD portfolio choices. The first new
            # response cannot silently become the second player's adversary.
            for seat in (0,1):
                report.update(phase='training_response',response_seat=seat)
                publish()
                choice, training = train_generated_response(game,portfolio,seat,roots,teachers,config,generation,deadline)
                validation = validate_response(game,portfolio,seat,choice,validation_roots,
                                               validation_teachers,config,generation,deadline)
                responses.append(validation)
                generation_report['responses'].append(dict(training=training,validation=validation))
            report['generations'].append(generation_report)
            with (output/'generation_report.jsonl').open('a') as f:
                f.write(json.dumps(generation_report,allow_nan=False)+'\n')
            report['actual_sizes']=list(portfolio.sizes)
            publish()
            # Large per-root full-range factors must not overlap generations.
            teachers.clear()
            validation_teachers.clear()
            # Expand learned choice embeddings, retaining earlier payoff fit.
            payoff.resize_choices(portfolio.sizes)
        report['phase']='sampling_final_continuation_utilities'
        publish()
        new_rows = sample_payoffs(game,portfolio,boundaries,config.payoff_final_cells,
            config.payoff_rollouts_per_cell,stream(config.seed,21,config.strategies_per_seat),deadline=deadline)
        replay.extend(new_rows)
        if len(replay)>config.payoff_replay_rows:
            indices=stream(config.seed,22,config.strategies_per_seat).choice(len(replay),config.payoff_replay_rows,replace=False)
            replay=[replay[int(i)] for i in indices]
        report['phase']='fitting_final_continuation_utilities'
        publish()
        report['final_payoff_fit']=payoff.fit(replay,epochs=config.payoff_epochs,deadline=deadline,seed=config.seed+100)
        report['status']='VALIDATING'
        report['phase']='independent_payoff_validation'
        publish()
        validation=validate_payoff(game,portfolio,payoff,validation_boundaries,config,deadline)
        write_json(output/'payoff_validation.json',validation)
        positive=sum(row['mean']>0 for row in responses)/len(responses)
        response_gate=dict(passed=all(r['passed'] for r in responses) and
            positive>=config.min_response_positive_fraction, positive_fraction=positive, responses=responses)
        write_json(output/'response_validation.json',response_gate)
        passed=bool(validation['passed'] and response_gate['passed'])
        report['quality_gate']=dict(passed=passed,payoff=validation['passed'],responses=response_gate['passed'])
        report['failure_reasons']=quality_gate_failure_reasons(validation,response_gate,config)
        artifacts=output/'artifacts'
        artifacts.mkdir()
        portfolio.save(artifacts/'portfolio')
        payoff.save(artifacts/'payoff')
        files={str(p.relative_to(artifacts)):_hash(p) for p in sorted(artifacts.rglob('*')) if p.is_file()}
        manifest=dict(revision=TRAINING_REVISION,quality_gate_passed=passed,
            blueprint_sha256=benchmark_profile(368)['policy_sha256'],sizes=list(portfolio.sizes),files=files,
            support=_support(boundaries+validation_boundaries))
        write_json(artifacts/'manifest.json',manifest)
        report.update(status='READY' if passed else 'QUALITY_GATE_FAILED',artifacts='artifacts',
                      artifact_manifest_sha256=_hash(artifacts/'manifest.json'))
    except SearchBudgetExpired:
        report['status']='INCOMPLETE_TRAINING_TIME_LIMIT'
    except BaseException as exc:
        report.update(status='FAILED',error=f'{type(exc).__name__}: {exc}')
        publish()
        raise
    report['completed_unix']=time.time()
    publish()
    return report
