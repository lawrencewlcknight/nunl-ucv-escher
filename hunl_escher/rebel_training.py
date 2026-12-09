"""Staged public-belief distillation, CFR-D self-play, and independent gates.

P368 is a frozen scenario proposal / fallback, never an optimization target's
privileged critic. Late teachers solve terminal public games; earlier stages
bootstrap from the previous frozen curriculum snapshot. A final independent
terminal-rollout calibration is mandatory as well as teacher agreement. These
are empirical gates, not certificates of equilibrium or improved strength.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .benchmark_sources import benchmark_profile
from .modicum import (BlueprintOracle, HANDS, HAND_ARRAY, HAND_INDEX,
                      public_context, rebuild_public)
from .portfolio_range_search import BlockerKernel
from .range_search import HandKernel, RangeSearchLimit
from .search_cfr import SearchBudgetExpired
from .train import write_json


TRAINING_REVISION = 1
STRATA = ('decision_0', 'decision_3', 'decision_4', 'decision_5',
          'chance_0', 'chance_3', 'chance_4')


@dataclass(frozen=True)
class RebelTrainingConfig:
    seed: int = 20261211
    roots_per_street: int = 128
    validation_roots_per_stratum: int = 16
    teacher_iterations: int = 4096
    teacher_min_iterations: int = 512
    teacher_seconds: float = 120.
    turn_teacher_seconds: float = 600.
    turn_export_reserve_seconds: float = 45.
    turn_teacher_iterations: int = 4096
    turn_teacher_min_iterations: int = 512
    chance_samples: int = 48
    validation_chance_samples: int = 16
    all_in_samples: int = 256
    selfplay_generations: int = 3
    selfplay_hands: int = 256
    solver_iterations: int = 512
    solver_min_iterations: int = 64
    solver_seconds: float = 30.
    max_raises: int = 2
    max_nodes: int = 4096
    threads: int = 4
    epochs: int = 20
    hidden_size: int = 128
    batch_size: int = 4
    replay_roots: int = 8192
    rollout_probes_per_root: int = 2
    rollout_repeats: int = 16
    rollout_iterations: int = 128
    rollout_min_iterations: int = 32
    rollout_seconds: float = 5.
    max_value_rmse_pot: float = .10
    max_value_bias_pot: float = .025
    max_policy_mse: float = .02
    max_relative_value_rmse: float = .95
    max_rollout_rmse_pot: float = .15
    max_rollout_bias_pot: float = .05
    min_supported_fraction: float = .90

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == 'seed':
                if type(value) is not int or value < 0:
                    raise ValueError('Invalid seed')
            elif isinstance(value, int):
                if type(value) is not int or value < 1:
                    raise ValueError(name + ' must be positive')
            elif not math.isfinite(value) or value <= 0:
                raise ValueError(name + ' must be finite and positive')
        if (self.teacher_iterations < self.teacher_min_iterations
                or self.turn_teacher_iterations < self.turn_teacher_min_iterations
                or self.solver_iterations < self.solver_min_iterations
                or self.rollout_iterations < self.rollout_min_iterations
                or self.validation_roots_per_stratum < 2 or self.rollout_repeats < 2
                or self.rollout_probes_per_root < 2
                or self.turn_export_reserve_seconds >= self.turn_teacher_seconds
                or self.min_supported_fraction > 1):
            raise ValueError('Invalid maturity, validation, or support configuration')


def _check(deadline):
    if time.monotonic() >= deadline:
        raise SearchBudgetExpired()


def stream(seed, purpose, generation=0):
    return np.random.default_rng(np.random.SeedSequence([seed, purpose, generation]))


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def stratum(pbs):
    return f'{pbs.phase}_{len(pbs.board)}'


def _draw(actions, probabilities, rng):
    p = np.asarray(probabilities, dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError('Invalid sampling policy')
    return int(actions[int(rng.choice(len(actions), p=p/p.sum()))])


def compatible_private_deal(pbs, rng, *, seat=None, hand=None):
    """Sample the joint factor product subject to exact public/private blockers."""
    kernel = BlockerKernel(pbs.board)
    reach = pbs.reach
    if seat is None:
        mass = reach[0] * kernel.compatible_mass(reach[1])
        index = int(rng.choice(len(HANDS), p=mass/mass.sum()))
        seat, hand = 0, HANDS[index]
    else:
        hand = tuple(sorted(hand))
        if not kernel.valid[HAND_INDEX[hand]]:
            raise ValueError('Probe hand conflicts with the public board')
    opposite = reach[1-seat] * ~np.isin(HAND_ARRAY, hand).any(axis=1)
    if opposite.sum() <= 0:
        raise RangeSearchLimit('Probe holding has no compatible opponent')
    other = HANDS[int(rng.choice(len(HANDS), p=opposite/opposite.sum()))]
    return (hand, other) if seat == 0 else (other, hand)


def _public_state(game, pbs, extra_board=()):
    board = (*pbs.board, *extra_board)
    dummy = [c for c in range(52) if c not in board][:4]
    state = rebuild_public(game, pbs.public_history, pbs.board, (dummy[:2], dummy[2:]))
    for card in extra_board:
        state.apply_native_action(int(card))
    return state


def _target(pbs, values, *, actions=(), policy=None):
    from .rebel_belief import BeliefTarget
    # Counterfactual coverage must not vanish simply because OUR root range
    # assigns a holding zero mass. It still needs a valid opponent response.
    kernel = BlockerKernel(pbs.board)
    weights = np.stack([kernel.compatible_mass(pbs.reach[1-p]) for p in (0,1)])
    return BeliefTarget(pbs, values, policy_actions=tuple(actions), policy=policy,
                        value_weights=weights)


def reachable_roots(game, blueprint, per_stratum, rng, *, forbidden_flops=(),
                    forbidden_preflop_histories=(), deadline=math.inf):
    """Reachable broad behavior, including exact non-menu native bet amounts.

    Every observed action updates the all-hand likelihood of the behavior that
    generated it. The scenario generator uses no actual opponent cards in any
    policy input. Complete flop boards, not individual rows, define the split.
    """
    from .rebel_belief import PBS
    from .rebel_range_search import BlueprintInitializer
    oracle = BlueprintOracle(blueprint, 100000)
    initial = BlueprintInitializer(game, oracle)
    roots = {key: [] for key in STRATA}
    forbidden = {tuple(sorted(x)) for x in forbidden_flops}
    forbidden_preflop = set(tuple(x) for x in forbidden_preflop_histories)
    seen = set()
    attempts = 0
    while min(map(len, roots.values())) < per_stratum:
        _check(deadline)
        attempts += 1
        if attempts > per_stratum*2000:
            raise RuntimeError('Insufficient reachable public roots')
        state = game.new_initial_state()
        deck = rng.permutation(52)
        for card in deck[:4]:
            state.apply_native_action(int(card))
        dealt = 4
        reach = np.ones((2,len(HANDS)), dtype=float)
        flop = tuple(sorted(map(int, deck[4:7])))
        if flop in forbidden or flop in seen:
            continue
        seen.add(flop)
        for _ in range(game.max_game_length()+16):
            _check(deadline)
            if state.is_terminal():
                break
            pbs = PBS.from_state(state, reach)
            key = stratum(pbs)
            # Different preflop histories/ranges count as different roots;
            # never repeatedly add the identical initial preflop PBS.
            signature = (pbs.board, pbs.public_history)
            if (pbs.board or pbs.public_history not in forbidden_preflop) and len(roots[key]) < per_stratum and not any(
                    (x.board,x.public_history)==signature for x in roots[key]):
                roots[key].append(pbs)
            if state.is_chance_node():
                # Record only complete betting-round chance boundaries.
                while state.is_chance_node() and not state.is_terminal():
                    card = int(deck[dealt]); dealt += 1
                    state.apply_native_action(card)
                    reach[:,np.any(HAND_ARRAY==card,axis=1)] = 0.
                continue
            view = state.decision_view()
            actions = {int(a) for a in view.native_actions if a is not None}
            if view.min_raise_to is not None:
                # Exact unseen sizes enrich teacher support. They are present
                # only in data collection; heldout deals use a separate RNG.
                amount = round(max(view.contributions) + float(rng.choice([1/3,.75,1.5]))
                               * (view.pot+view.to_call))
                if view.min_raise_to <= amount <= view.max_raise_to:
                    actions.add(amount)
            actions = tuple(sorted(actions))
            rows = initial.policy(pbs, actions)
            # A check/call component produces enough late-street examples;
            # the resulting distribution is committed for EVERY holding.
            behavior = .6*rows + .2/len(actions)
            if 1 in actions:
                behavior[:,actions.index(1)] += .2
            else:
                behavior += .2/len(actions)
            actual = HAND_INDEX[tuple(sorted(view.hole_cards))]
            action = _draw(actions, behavior[actual], rng)
            reach[view.actor] *= behavior[:,actions.index(action)]
            state.apply_native_action(action)
    return roots


def chance_target(game, pbs, child_value, rng, *, samples=48, all_in_samples=256,
                  deadline=math.inf):
    """Integrate conditional child values with exact chance/blocker weights.

    The proposal excludes PUBLIC cards only. Conditional on two private hands,
    a next card has 48-board_size possibilities. Sampling from 52-board_size
    therefore needs the explicit combinatorial correction below. No private
    cards are fixed or accidentally removed for all hypothetical holdings.
    """
    if pbs.phase != 'chance':
        raise ValueError('Expected a betting-round chance boundary')
    from .rebel_belief import PBS, blocker_mass
    state = _public_state(game, pbs)
    all_in = max(state._spent()) == 20000
    remaining = [c for c in range(52) if c not in pbs.board]
    count = (5-len(pbs.board)) if all_in else (3 if not pbs.board else 1)
    n = all_in_samples if all_in and count > 1 else samples
    if count == 1 and n >= len(remaining):
        additions = [(c,) for c in remaining]
    else:
        additions = [tuple(map(int,rng.choice(remaining,count,replace=False))) for _ in range(n)]
    correction = math.comb(len(remaining),count)/math.comb(len(remaining)-4,count)
    denominators = np.stack([blocker_mass(pbs.reach[1-p],pbs.board) for p in (0,1)])
    mean, second = np.zeros((2,len(HANDS))), np.zeros((2,len(HANDS)))
    for extra in additions:
        _check(deadline)
        child = _public_state(game,pbs,extra)
        kernel = BlockerKernel(child._cards[4:])
        raw = pbs.reach * kernel.valid
        if child.is_terminal():
            # Even a zero-joint-mass public outcome can contribute to an
            # individual counterfactual hand with zero own reach. Terminal
            # evaluation needs only that hand's ORIGINAL opponent factor.
            terminal = HandKernel(child._cards[4:])
            values = np.stack([terminal.showdown(raw[1-p],player=p,spent=child._spent())
                               for p in (0,1)])
            sample = np.divide(values, denominators, out=np.zeros_like(values),
                               where=denominators>0)*correction
        else:
            masses = np.stack([blocker_mass(raw[1-p],child._cards[4:]) for p in (0,1)])
            if raw[0] @ masses[0] > 0:
                values = np.array(child_value(PBS.from_state(child,raw)),dtype=float,copy=True)
            else:
                # Only complete neural inputs; never invent counterfactual
                # reach. For each needed seat retain its original opponent
                # factor, replacing its own incompatible/empty factor with
                # a deterministic board-valid prior. Mutually incompatible
                # nonempty factors require two different completed PBSs.
                values = np.zeros_like(mean)
                for player in (0,1):
                    if raw[1-player].sum() <= 0:
                        continue
                    _check(deadline)
                    completed = raw.copy()
                    completed[player] = kernel.valid.astype(float)
                    predicted = np.asarray(child_value(PBS.from_state(child,completed)),dtype=float)
                    values[player] = predicted[player]
            values[:,~kernel.valid] = 0.
            sample = np.divide(values*masses,denominators,out=np.zeros_like(values),
                               where=denominators>0)*correction
        mean += sample/len(additions)
        second += sample*sample/len(additions)
    exact_chance = count==1 and len(additions)==len(remaining)
    se = np.zeros_like(mean) if exact_chance else np.sqrt(
        np.maximum(0,second-mean*mean)/max(1,len(additions)-1))
    oversized=int(np.count_nonzero(abs(mean)>200.))
    maximum=float(np.max(abs(mean)))
    # Finite importance estimates may overshoot the true expectation's known
    # utility bound. Keep those unbiased labels; the network's predictions
    # remain bounded. Report overshoots instead of silently clipping targets.
    return mean, se, dict(samples=len(additions),exact_chance_enumeration=exact_chance,
                          importance=correction,all_in=all_in,out_of_bounds_mc_targets=oversized,
                          max_unclipped_absolute_bb=maximum)


def solve_target(game, pbs, evaluator, initializer, config, rng, deadline, *, strong=False):
    try:
        return _solve_target(game,pbs,evaluator,initializer,config,rng,deadline,strong=strong)
    except SearchBudgetExpired:
        if time.monotonic()>=deadline:
            raise
        raise RangeSearchLimit('Individual teacher budget expired before valid target finalization') from None


def _solve_target(game, pbs, evaluator, initializer, config, rng, deadline, *, strong=False):
    from .rebel_range_search import (ReBeLRangeSearch, persistent_teacher_values,
                                    persistent_teacher_examples)
    from .persistent_range_search import PersistentRangeSearch
    if pbs.phase != 'decision':
        raise ValueError('A solve requires a decision PBS')
    state = _public_state(game,pbs)
    if strong and len(pbs.board)==4:
        oracle = initializer.oracle
        end = min(deadline,time.monotonic()+config.turn_teacher_seconds)
        solver = PersistentRangeSearch(game,state,pbs.reach,oracle,
            seed=int(rng.integers(2**63)),max_raises=config.max_raises,
            max_nodes=max(config.max_nodes,131072),threads=config.threads,
            deadline=end,warm_start_weight=15.,future_max_raises=1)
        try:
            stats=solver.advance(config.turn_teacher_iterations,
                deadline=end-config.turn_export_reserve_seconds)
            if stats['iterations']<config.turn_teacher_min_iterations:
                raise RangeSearchLimit('Turn teacher did not meet its iteration requirement')
            values=persistent_teacher_values(solver,deadline=end)
            actions,policy=solver.policy_at(public_context(state.decision_view()))
            descendants=persistent_teacher_examples(solver,limit=16,deadline=end)
            stats=dict(stats,concentrated_teacher_policy_targets=len(descendants))
            return [_target(pbs,values,actions=actions,policy=policy),*descendants],stats
        finally:
            solver.close()
    seconds=config.teacher_seconds if strong else config.solver_seconds
    iterations=config.teacher_iterations if strong else config.solver_iterations
    minimum=config.teacher_min_iterations if strong else config.solver_min_iterations
    end=min(deadline,time.monotonic()+seconds)
    solver=ReBeLRangeSearch(game,state,pbs.reach,evaluator,policy_initializer=initializer,
        seed=int(rng.integers(2**63)),max_raises=config.max_raises,max_nodes=config.max_nodes,
        deadline=end,warm_start_weight=15.,threads=config.threads)
    try:
        stats=solver.advance(iterations,deadline=end-1.)
        if stats['iterations']<minimum:
            raise RangeSearchLimit('Teacher did not meet its full-range iteration requirement')
        actions,policy=solver.policies(sampled=False)[public_context(state.decision_view())]
        targets=[_target(pbs,solver.root_values(),actions=actions,policy=policy)]
        # Policy-only records initialize all local information sets, with the
        # beliefs actually inducing their average strategy, not a root vector
        # incorrectly attached to every descendant.
        for node_pbs,node_actions,node_rows in solver.node_examples():
            if node_pbs.public_history!=pbs.public_history:
                targets.append(_target(node_pbs,None,actions=node_actions,policy=node_rows))
        return targets,stats
    finally:
        solver.close()


def _scale(pbs):
    return max(1.,sum(pbs.contributions)/100.)


def exclude_heldout_targets(targets, heldout_flops, heldout_preflop_histories):
    """Exclude validation families even when reached inside a different solve.

    Filtering only scenario roots is insufficient: teacher descendants and
    search self-play can revisit a held-out public position. The full flop is
    the split unit after the flop; public action history is the preflop unit.
    """
    flops={tuple(sorted(board)) for board in heldout_flops}
    histories={tuple(history) for history in heldout_preflop_histories}
    return [target for target in targets
            if ((tuple(sorted(target.pbs.board[:3])) not in flops) if target.pbs.board
                else (target.pbs.public_history not in histories))]


def bounded_replay(targets, limit, rng):
    """Protect scarce value roots from the much larger policy-only expansion.

    Reserve half the capacity for per-hand values, balancing their seven
    public phases. Fill the remaining space across policy-only street strata,
    and use any spare capacity for overflow. Selection never uses validation.
    """
    if len(targets)<=limit:
        return list(targets)
    groups=defaultdict(list)
    for index,target in enumerate(targets):
        groups[(target.values is not None,stratum(target.pbs))].append(index)
    for indices in groups.values():
        rng.shuffle(indices)
    selected=[]
    def take(value,capacity):
        keys=sorted(k for k in groups if k[0]==value)
        for _ in range(capacity):
            available=[key for key in keys if groups[key]]
            if not available:
                break
            # Stable round robin over public strata; every call consumes one.
            key=available[_%len(available)]
            selected.append(groups[key].pop())
    take(True,(limit+1)//2)
    take(False,limit-len(selected))
    take(True,limit-len(selected))
    return [targets[index] for index in selected]


def support_features(pbs):
    kernel=BlockerKernel(pbs.board)
    rows=pbs.reach
    return np.array([sum(pbs.contributions)/40000.,
        max(pbs.contributions)/20000.,float(rows[0]@kernel.compatible_mass(rows[1])),
        *(1./(r@r)/len(HANDS) for r in rows),*(float(r.max()) for r in rows)])


def fit_support(pbss):
    grouped=defaultdict(list)
    for pbs in pbss:
        grouped[stratum(pbs)].append(support_features(pbs))
    result={}
    for key,rows in grouped.items():
        a=np.asarray(rows)
        low,high=a.min(axis=0),a.max(axis=0)
        # Public economics may reach any valid stack fraction. Range shape is
        # conservatively expanded around measured training support, never
        # silently accepted on the basis of board/hand count alone.
        padding=np.maximum(.05,(high-low)*.25)
        result[key]=dict(count=len(rows),low=(low-padding).tolist(),high=(high+padding).tolist())
    return result


class ValidatedBeliefEvaluator:
    def __init__(self,model,support):
        self.model,self.support=model,support

    def check_support(self,pbs):
        entry=self.support.get(stratum(pbs))
        x=support_features(pbs)
        if entry is None or not np.isfinite(x).all() or np.any(x<entry['low']) or np.any(x>entry['high']):
            raise RangeSearchLimit('Public belief is outside calibrated training support')

    def values(self,pbs):
        self.check_support(pbs)
        return self.model.values(pbs)

    def many_values(self,pbss):
        for pbs in pbss:
            self.check_support(pbs)
        return self.model.many_values(pbss)

    def policy(self,pbs,actions):
        self.check_support(pbs)
        return self.model.policy(pbs,actions)


def validation_metrics(records,config):
    """Aggregate public roots, never call 1326 correlated rows independent."""
    groups=defaultdict(list)
    for row in records:
        groups[row['stratum']].append(row)
    unexpected=sorted(set(groups)-set(STRATA))
    metrics={}
    for key in STRATA:
        rows=groups[key]
        if (len(rows)!=config.validation_roots_per_stratum
                or len({r['root'] for r in rows})!=config.validation_roots_per_stratum):
            metrics[key]=dict(passed=False,roots=len(rows),reason='incomplete independent root sample')
            continue
        invalid=any(not all(isinstance(r.get(n),(int,float)) and math.isfinite(r[n])
                          for n in ('mse_pot','zero_mse_pot','bias_pot'))
                    or r['mse_pot']<0 or r['zero_mse_pot']<0
                    or not isinstance(r.get('bias_pot_by_seat'),(list,tuple))
                    or len(r['bias_pot_by_seat'])!=2
                    or not all(isinstance(x,(int,float)) and math.isfinite(x)
                               for x in r['bias_pot_by_seat'])
                    or (key.startswith('decision') and (not isinstance(r.get('policy_mse'),(int,float))
                        or not math.isfinite(r['policy_mse']) or r['policy_mse']<0)) for r in rows)
        if invalid:
            metrics[key]=dict(passed=False,roots=len(rows),reason='missing or invalid validation metric')
            continue
        mse=float(np.mean([r['mse_pot'] for r in rows]))
        baseline=float(np.mean([r['zero_mse_pot'] for r in rows]))
        # Opposing-seat errors often have opposite signs by construction.
        # Pooling those signs can conceal a systematically miscalibrated value
        # head even when every root is wrong. Each seat uses independent roots
        # as the sample unit; both must pass their own bias bound.
        biases=np.array([r['bias_pot_by_seat'] for r in rows])
        bias_bounds=abs(biases.mean(axis=0))+1.96*biases.std(axis=0,ddof=1)/math.sqrt(len(rows))
        bias_upper=float(bias_bounds.max())
        policy=[r['policy_mse'] for r in rows if r.get('policy_mse') is not None]
        p_mse=float(np.mean(policy)) if policy else None
        relative=math.sqrt(mse/max(baseline,1e-12))
        supported=float(np.mean([r['supported'] for r in rows]))
        passed=(math.sqrt(mse)<=config.max_value_rmse_pot and bias_upper<=config.max_value_bias_pot
            and (baseline<1e-10 or relative<=config.max_relative_value_rmse)
            and (p_mse is None or p_mse<=config.max_policy_mse)
            and supported>=config.min_supported_fraction)
        metrics[key]=dict(passed=bool(passed),roots=len(rows),rmse_pot=math.sqrt(mse),
            relative_rmse=relative,bias_95_upper_pot=bias_upper,policy_mse=p_mse,
            bias_95_upper_pot_by_seat=bias_bounds.tolist(),
            supported_fraction=supported)
    return dict(passed=not unexpected and all(m['passed'] for m in metrics.values()),strata=metrics,
                unexpected_strata=unexpected,
                unit='pot-normalized bb; independent public roots',records=records)


def load_validated_artifacts(directory,blueprint):
    from .rebel_belief import ReBeLBeliefModel
    root=Path(directory)
    manifest=json.loads((root/'manifest.json').read_text())
    expected=benchmark_profile(368)['policy_sha256']
    checkpoint=getattr(blueprint,'checkpoint_path',None)
    if (manifest.get('revision')!=TRAINING_REVISION or manifest.get('quality_gate_passed') is not True
            or manifest.get('blueprint_sha256')!=expected or checkpoint is None or _hash(checkpoint)!=expected):
        raise ValueError('Unvalidated or wrong-blueprint public-belief artifacts')
    files=manifest.get('files',{})
    if (set(files)!={'model/metadata.json','model/arrays.npz'}
            or root.is_symlink() or (root/'manifest.json').is_symlink()
            or any(p.is_symlink() for p in root.rglob('*'))
            or any(Path(n).is_absolute() or '..' in Path(n).parts for n in files)):
        raise ValueError('Invalid artifact manifest paths')
    actual={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.name!='manifest.json'}
    if set(files)!=actual or any(_hash(root/n)!=digest for n,digest in files.items()):
        raise ValueError('Public-belief artifact checksum/file-set mismatch')
    return ValidatedBeliefEvaluator(ReBeLBeliefModel.load(root/'model'),manifest['support'])


def selfplay_targets(game,model,config,rng,*,forbidden_flops=(),deadline=math.inf):
    """Search-generated data with ReBeL's sampled-iteration belief transition.

    One randomly chosen seat explores 10% of actions during data collection.
    The PBS remains induced by the sampled search profile, as in Algorithm 1;
    a zero-probability explored path is discarded, not silently floored.
    """
    from .rebel_belief import PBS
    from .rebel_range_search import ReBeLRangeSearch
    forbidden={tuple(sorted(b)) for b in forbidden_flops}
    targets,stats=[],Counter()
    for _ in range(config.selfplay_hands):
        _check(deadline)
        while True:
            deck=rng.permutation(52)
            if tuple(sorted(map(int,deck[4:7]))) not in forbidden:
                break
        state=game.new_initial_state()
        for card in deck[:4]:
            state.apply_native_action(int(card))
        dealt,reach,profile=4,np.ones((2,len(HANDS))),{}
        explore=int(rng.integers(2))
        try:
            for _step in range(game.max_game_length()+16):
                _check(deadline)
                if state.is_terminal():
                    stats['completed_hands']+=1
                    break
                pbs=PBS.from_state(state,reach)
                if state.is_chance_node():
                    values,_,_=chance_target(game,pbs,model.values,rng,
                        samples=config.chance_samples,all_in_samples=config.all_in_samples,deadline=deadline)
                    targets.append(_target(pbs,values))
                    while state.is_chance_node() and not state.is_terminal():
                        card=int(deck[dealt]);dealt+=1
                        state.apply_native_action(card)
                        reach[:,np.any(HAND_ARRAY==card,axis=1)]=0.
                    profile={}
                    continue
                if not profile:
                    end=min(deadline,time.monotonic()+config.solver_seconds)
                    solver=ReBeLRangeSearch(game,state,reach,model,policy_initializer=model,
                        seed=int(rng.integers(2**63)),max_raises=config.max_raises,
                        max_nodes=config.max_nodes,deadline=end,warm_start_weight=15.,threads=config.threads)
                    try:
                        result=solver.advance(config.solver_iterations,deadline=end-1.)
                        if result['iterations']<config.solver_min_iterations:
                            raise RangeSearchLimit('Immature self-play solve')
                        profile=solver.policies(sampled=True)
                        targets.extend(solver.training_examples())
                        stats['solved_rounds']+=1
                        stats['full_range_iterations']+=result['iterations']
                    finally:
                        solver.close()
                view=state.decision_view()
                actions,rows=profile[public_context(view)]
                actual=HAND_INDEX[tuple(sorted(view.hole_cards))]
                probability=rows[actual]
                if view.actor==explore:
                    probability=.9*probability+.1/len(actions)
                action=_draw(actions,probability,rng)
                reach[view.actor]*=rows[:,actions.index(action)]
                state.apply_native_action(action)
            else:
                raise RuntimeError('Self-play exceeded the game length bound')
        except (RangeSearchLimit,ValueError,SearchBudgetExpired) as exc:
            if isinstance(exc,SearchBudgetExpired) and time.monotonic()>=deadline:
                raise
            # Invalid model outputs must not be silently called successful
            # episodes. The curriculum gate below checks the failure count.
            stats['discarded_hands']+=1
            stats['last_discard_type_'+type(exc).__name__]+=1
    stats['targets']=len(targets)
    return targets,dict(stats)


def _rollout(game,pbs,model,blueprint,config,rng,*,seat,hand,deadline):
    """Independent terminal returns under a sampled-profile search policy.

    Validation has its own finite solving budget, recorded in the report. It
    checks learned predictions against actual settlements, not other network
    predictions. No searched policy observes either sampled opponent holding.
    """
    from .rebel_belief import PBS
    from .rebel_range_search import ReBeLRangeSearch
    hands=compatible_private_deal(pbs,rng,seat=seat,hand=hand)
    state=rebuild_public(game,pbs.public_history,pbs.board,hands)
    reach=pbs.reach.copy()
    profile={}
    oracle=BlueprintOracle(blueprint,10000)
    fallback=False
    searches=0
    for _ in range(game.max_game_length()+16):
        _check(deadline)
        if state.is_terminal():
            return float(state.returns()[seat])/100.,searches,int(fallback)
        if state.is_chance_node():
            while state.is_chance_node() and not state.is_terminal():
                outcomes=state.chance_outcomes()
                cards,weights=zip(*outcomes)
                card=_draw(cards,weights,rng)
                state.apply_native_action(card)
                reach[:,np.any(HAND_ARRAY==card,axis=1)]=0.
            profile={}
            continue
        view=state.decision_view()
        if not profile and not fallback:
            end=min(deadline,time.monotonic()+config.rollout_seconds)
            solver=None
            try:
                solver=ReBeLRangeSearch(game,state,reach,model,policy_initializer=model,
                    seed=int(rng.integers(2**63)),max_raises=config.max_raises,max_nodes=config.max_nodes,
                    deadline=end,warm_start_weight=15.,threads=config.threads)
                result=solver.advance(config.rollout_iterations,deadline=end-.25)
                if result['iterations']<config.rollout_min_iterations:
                    raise RangeSearchLimit('Immature calibration rollout solve')
                profile=solver.policies(sampled=True)
                searches+=1
            except (RangeSearchLimit,SearchBudgetExpired):
                fallback=True
            finally:
                if solver is not None:
                    solver.close()
        if fallback:
            policy=oracle.probabilities(view)
            action=_draw(tuple(policy),tuple(policy.values()),rng)
            state.apply_action(action)
        else:
            actions,rows=profile[public_context(view)]
            actual=HAND_INDEX[tuple(sorted(view.hole_cards))]
            action=_draw(actions,rows[actual],rng)
            reach[view.actor]*=rows[:,actions.index(action)]
            state.apply_native_action(action)
    raise RuntimeError('Calibration rollout exceeded game length bound')


def validate_rollouts(game,model,blueprint,roots,config,deadline):
    rng=stream(config.seed,91)
    records=[]
    for key in STRATA:
        for root_index,pbs in enumerate(roots[key]):
            raw_model=model.model if isinstance(model,ValidatedBeliefEvaluator) else model
            prediction=raw_model.values(pbs)
            kernel=BlockerKernel(pbs.board)
            probes=[]
            for probe in range(config.rollout_probes_per_root):
                seat=probe%2
                mass=pbs.reach[seat]*kernel.compatible_mass(pbs.reach[1-seat])
                index=int(rng.choice(len(HANDS),p=mass/mass.sum()))
                returns=[];searches=fallbacks=0
                for _ in range(config.rollout_repeats):
                    value,count,fallback=_rollout(game,pbs,model,blueprint,config,rng,
                        seat=seat,hand=HANDS[index],deadline=deadline)
                    returns.append(value);searches+=count;fallbacks+=fallback
                mean=float(np.mean(returns));variance=float(np.var(returns,ddof=1))
                scale=_scale(pbs)
                error=float(prediction[seat,index])-mean
                probes.append(dict(seat=seat,holding=list(HANDS[index]),prediction_bb=float(prediction[seat,index]),
                    rollout_mean_bb=mean,rollout_variance_bb=variance,samples=len(returns),
                    error_pot=error/scale,noise_variance_pot=variance/len(returns)/scale**2,
                    solved_rounds=searches,fallbacks=fallbacks))
            records.append(dict(stratum=key,root=root_index,probes=probes))
    metrics={}
    for key in STRATA:
        rows=[r for r in records if r['stratum']==key]
        errors=np.array([[np.mean([p['error_pot'] for p in r['probes'] if p['seat']==seat])
                          for seat in (0,1)] for r in rows])
        mse=float(np.mean([p['error_pot']**2-p['noise_variance_pot'] for r in rows for p in r['probes']]))
        bias_bounds=abs(errors.mean(axis=0))+1.96*errors.std(axis=0,ddof=1)/math.sqrt(len(errors))
        bias_upper=float(bias_bounds.max())
        fallback=sum(p['fallbacks'] for r in rows for p in r['probes'])
        samples=sum(p['samples'] for r in rows for p in r['probes'])
        # If calibration predominantly played the blueprint, it did not
        # validate a search continuation, regardless of an attractive score.
        passed=(math.sqrt(max(0,mse))<=config.max_rollout_rmse_pot
                and bias_upper<=config.max_rollout_bias_pot and fallback/samples<=.1)
        metrics[key]=dict(passed=bool(passed),roots=len(rows),samples=samples,
            noise_adjusted_rmse_pot=math.sqrt(max(0,mse)),bias_95_upper_pot=bias_upper,
            bias_95_upper_pot_by_seat=bias_bounds.tolist(),
            fallback_fraction=fallback/samples)
    return dict(passed=all(r['passed'] for r in metrics.values()),strata=metrics,records=records,
        budget=dict(seconds=config.rollout_seconds,iterations=config.rollout_iterations,
                    min_iterations=config.rollout_min_iterations),
        caveat='Finite-budget search self-play calibration, not an exact Nash-value oracle.')


def train_rebel(game,blueprint,output,config=None,deadline=math.inf,progress=None):
    from .rebel_belief import ReBeLBeliefModel
    from .rebel_range_search import BlueprintInitializer
    config=config or RebelTrainingConfig()
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    checkpoint=getattr(blueprint,'checkpoint_path',None)
    expected=benchmark_profile(368)['policy_sha256']
    if checkpoint is None or _hash(checkpoint)!=expected:
        raise ValueError('Training requires the pinned frozen P368 checkpoint')
    design=dict(revision=TRAINING_REVISION,config=asdict(config),blueprint_sha256=expected,
        algorithm='Linear CFR-D with dynamic two-range leaf values; weighted sampled-iteration deployment',
        value_target='Per-holding conditional own-seat total return in big blinds',
        curriculum=['terminal river and turn teachers','late chance integration','flop solves',
                    'preflop chance integration and solves','search-generated self-play'],
        validation='Disjoint public roots; terminal late teachers and independent terminal rollout calibration',
        caveats=['Poker adaptation, not the official Liar\u2019s Dice implementation.',
                 'Earlier-street teacher targets bootstrap from frozen auxiliary networks.',
                 'Finite action abstraction, approximate values and fallbacks preclude a safety guarantee.',
                 'Quality gates and stronger playing performance are separate outcomes.'])
    write_json(output/'training_design.json',design)
    report=dict(status='TRAINING',phase='initializing',quality_gate=dict(passed=False),
                generations=[],started_unix=time.time(),blueprint_sha256=expected)
    def publish():
        report['updated_unix']=time.time()
        write_json(output/'training_report.json',report)
        if progress:
            progress(dict(report))
    def append(name,row):
        with (output/name).open('a') as handle:
            handle.write(json.dumps(row,allow_nan=False)+'\n')
    publish()
    try:
        _check(deadline)
        report['phase']='reachable_training_and_heldout_roots';publish()
        roots=reachable_roots(game,blueprint,config.roots_per_street,stream(config.seed,11),deadline=deadline)
        training_flops={tuple(p.board[:3]) for items in roots.values() for p in items if len(p.board)>=3}
        preflop_histories={p.public_history for items in roots.values() for p in items if not p.board}
        validation=reachable_roots(game,blueprint,config.validation_roots_per_stratum,stream(config.seed,12),
            forbidden_flops=training_flops,forbidden_preflop_histories=preflop_histories,deadline=deadline)
        heldout_flops={tuple(p.board[:3]) for items in validation.values() for p in items if len(p.board)>=3}
        heldout_preflop={p.public_history for items in validation.values() for p in items if not p.board}
        model=ReBeLBeliefModel(hidden_size=config.hidden_size,seed=config.seed)
        initializer=BlueprintInitializer(game,BlueprintOracle(blueprint,100000))
        replay=[]
        def fit_stage(name,new_targets):
            nonlocal replay
            _check(deadline)
            accepted=exclude_heldout_targets(new_targets,heldout_flops,heldout_preflop)
            replay.extend(accepted)
            if not replay:
                raise RangeSearchLimit('No non-held-out training targets remain')
            if len(replay)>config.replay_roots:
                replay=bounded_replay(replay,config.replay_roots,
                    stream(config.seed,22,len(report['generations'])))
            report.update(phase='fit_'+name,training_targets=len(replay));publish()
            fitted=model.fit(replay,epochs=config.epochs,batch_size=config.batch_size,
                             seed=config.seed+len(replay),deadline=deadline)
            append('curriculum_report.jsonl',dict(stage=name,added=len(accepted),
                   excluded_heldout=len(new_targets)-len(accepted),
                   replay=len(replay),fit=fitted))
            _check(deadline)
        # The first auxiliary fit uses exclusively terminal teacher targets.
        report['phase']='terminal_late_teachers';publish()
        late=[]
        for key in ('decision_5','decision_4'):
            for index,pbs in enumerate(roots[key]):
                targets,stats=solve_target(game,pbs,model,initializer,config,stream(config.seed,31,index),
                                           deadline,strong=True)
                late.extend(targets)
                append('teacher_report.jsonl',dict(stratum=key,root=index,source='terminal_teacher',stats=stats))
        fit_stage('terminal_late',late)
        # Bootstrap boundaries from a FROZEN previous-stage model. Re-fitting
        # never changes targets partway through a curriculum stage.
        frozen=copy.deepcopy(model)
        boundary=[]
        for key in ('chance_4','chance_3'):
            for index,pbs in enumerate(roots[key]):
                values,se,stats=chance_target(game,pbs,frozen.values,stream(config.seed,41,index),
                    samples=config.chance_samples,all_in_samples=config.all_in_samples,deadline=deadline)
                boundary.append(_target(pbs,values))
                append('teacher_report.jsonl',dict(stratum=key,root=index,source='frozen_late_distillation',
                                                   mean_target_se_bb=float(se.mean()),stats=stats))
        fit_stage('late_boundaries',boundary)
        frozen=copy.deepcopy(model)
        early=[]
        for index,pbs in enumerate(roots['decision_3']):
            targets,stats=solve_target(game,pbs,frozen,frozen,config,stream(config.seed,51,index),deadline)
            early.extend(targets)
            append('teacher_report.jsonl',dict(stratum='decision_3',root=index,source='bootstrap_flop',stats=stats))
        fit_stage('flop',early)
        frozen=copy.deepcopy(model)
        pre=[]
        for index,pbs in enumerate(roots['chance_0']):
            values,se,stats=chance_target(game,pbs,frozen.values,stream(config.seed,61,index),
                samples=config.chance_samples,all_in_samples=config.all_in_samples,deadline=deadline)
            pre.append(_target(pbs,values))
            append('teacher_report.jsonl',dict(stratum='chance_0',root=index,source='frozen_flop_distillation',
                                               mean_target_se_bb=float(se.mean()),stats=stats))
        fit_stage('preflop_boundaries',pre)
        frozen=copy.deepcopy(model)
        pre=[]
        for index,pbs in enumerate(roots['decision_0']):
            targets,stats=solve_target(game,pbs,frozen,frozen,config,stream(config.seed,71,index),deadline)
            pre.extend(targets)
            append('teacher_report.jsonl',dict(stratum='decision_0',root=index,source='bootstrap_preflop',stats=stats))
        fit_stage('preflop',pre)
        for generation in range(config.selfplay_generations):
            report.update(phase='search_selfplay',generation=generation);publish()
            frozen=copy.deepcopy(model)
            new,stats=selfplay_targets(game,frozen,config,stream(config.seed,81,generation),
                forbidden_flops=heldout_flops,deadline=deadline)
            append('selfplay_report.jsonl',dict(generation=generation,**stats))
            if stats.get('completed_hands',0)<.9*config.selfplay_hands:
                raise RangeSearchLimit('Too few completed search self-play hands')
            report['generations'].append(stats)
            fit_stage('selfplay_'+str(generation),new)
        report.update(status='VALIDATING',phase='independent_teacher_validation');publish()
        support=fit_support([target.pbs for target in replay])
        calibrated=ValidatedBeliefEvaluator(model,support)
        records=[]
        for key in STRATA:
            for index,pbs in enumerate(validation[key]):
                _check(deadline)
                if pbs.phase=='chance':
                    def child_values(child):
                        target,_=solve_target(game,child,model,initializer if len(child.board)>=4 else model,
                            config,stream(config.seed,92,index),deadline,strong=True)
                        return target[0].values
                    target_values,_,_=chance_target(game,pbs,child_values,stream(config.seed,93,index),
                        samples=(48 if len(pbs.board)==4 else config.validation_chance_samples),
                        all_in_samples=config.all_in_samples,deadline=deadline)
                    target=_target(pbs,target_values)
                else:
                    targets,_=solve_target(game,pbs,model,initializer if len(pbs.board)>=4 else model,
                        config,stream(config.seed,94,index),deadline,strong=True)
                    target=targets[0]
                prediction=model.values(pbs)
                weights=target.value_weights
                error=(prediction-target.values)/_scale(pbs)
                denom=max(float(weights.sum()),1e-12)
                p_mse=None
                if target.policy is not None:
                    rows=model.policy(pbs,target.policy_actions)
                    mask=BlockerKernel(pbs.board).valid
                    p_mse=float(np.mean((rows[mask]-target.policy[mask])**2))
                try:
                    calibrated.check_support(pbs);supported=True
                except RangeSearchLimit:
                    supported=False
                records.append(dict(stratum=key,root=index,mse_pot=float((weights*error**2).sum()/denom),
                    bias_pot=float((weights*error).sum()/denom),
                    bias_pot_by_seat=[float((weights[p]*error[p]).sum()/max(float(weights[p].sum()),1e-12))
                                      for p in (0,1)],
                    zero_mse_pot=float((weights*(target.values/_scale(pbs))**2).sum()/denom),
                    policy_mse=p_mse,supported=supported))
        value_validation=validation_metrics(records,config)
        write_json(output/'value_validation.json',value_validation)
        write_json(output/'policy_validation.json',dict(passed=all(
            x.get('policy_mse') is None or x['policy_mse']<=config.max_policy_mse
            for x in value_validation['strata'].values()),
            strata={k:v for k,v in value_validation['strata'].items() if k.startswith('decision')}))
        report['phase']='independent_terminal_rollout_validation';publish()
        rollout=validate_rollouts(game,calibrated,blueprint,validation,config,deadline)
        write_json(output/'rollout_validation.json',rollout)
        write_json(output/'support_report.json',dict(support=support,
            validation_flops_disjoint=not bool({tuple(sorted(t.pbs.board[:3])) for t in replay if t.pbs.board}
                                             & {tuple(sorted(b)) for b in heldout_flops}),
            validation_preflop_histories_disjoint=not bool({t.pbs.public_history for t in replay if not t.pbs.board}
                                                          & heldout_preflop),
            split_applied_to_all_teacher_descendants_and_selfplay_targets=True))
        passed=bool(value_validation['passed'] and rollout['passed'])
        report['quality_gate']=dict(passed=passed,teacher_agreement=value_validation['passed'],
                                    terminal_rollouts=rollout['passed'])
        artifacts=output/'artifacts';artifacts.mkdir()
        model.training_metadata.update(design=design,quality_gate=report['quality_gate'])
        model.support_metadata=support
        model.save(artifacts/'model')
        files={str(p.relative_to(artifacts)):_hash(p) for p in sorted(artifacts.rglob('*')) if p.is_file()}
        write_json(artifacts/'manifest.json',dict(revision=TRAINING_REVISION,quality_gate_passed=passed,
            blueprint_sha256=expected,files=files,support=support))
        report.update(status='READY' if passed else 'QUALITY_GATE_FAILED',artifacts='artifacts',
                      artifact_manifest_sha256=_hash(artifacts/'manifest.json'))
        if _hash(checkpoint)!=expected:
            raise RuntimeError('Frozen P368 checkpoint changed during auxiliary training')
    except SearchBudgetExpired:
        report['status']='INCOMPLETE_TRAINING_TIME_LIMIT'
    except RangeSearchLimit as exc:
        report.update(status='QUALITY_GATE_FAILED',reason=str(exc))
    except BaseException as exc:
        report.update(status='FAILED',error=f'{type(exc).__name__}: {exc}')
        publish()
        raise
    report['completed_unix']=time.time()
    publish()
    return report
