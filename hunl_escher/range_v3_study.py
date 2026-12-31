"""Independent public-prefix deals, complete searched policies and model selection."""
from __future__ import annotations

import hashlib
import random
import time

import numpy as np
import torch

from .combined_search import CombinedSearchPolicy
from .modicum import HAND_INDEX, draw, public_context
from .parallel_search import ParallelBlueprintOracle
from .range_dcfr_evaluate import CONFIG
from .range_dcfr_model import LARGE_POT, js
from .range_dcfr_search import RangeDCFRPolicy, blueprint_matrix
from .range_v2_model import V2Beliefs, size_emission
from .range_v2_slumbot_policy import OfflineRangeV2Policy
from .range_v2_study import behavioural_rows, check_time
from .range_v3_model import MEMBERS, Ensemble, Residual, assess, inputs, large
from .rebel_belief import PBS
from .throughput_search_evaluate import decision_guard

SEED = 2026123103
TEACHERS = ("combined", "range_dcfr", "general")
STYLES = ("tight", "loose", "aggressive")
GRID = (.125, .25, .5, .75, 1.)


def stratum(index):
    # Interleave the first 10k so that earlier checkpoints cover every family.
    return (("large_pot",)*3 + ("river_overbet",)*3 + ("turn_overbet",)*2 + ("raise",)*2)[index % 10]


def sample(game, blueprint, index, kind, attempt, deadline):
    """One prefix per fresh shuffled deal. No selection on teacher action or outcome."""
    rng = random.Random(f"{SEED}/{index}/{attempt}")
    for _ in range(4000):
        check_time(deadline)
        state = game.new_initial_state()
        deck = iter(rng.sample(range(52), 9))
        candidates, prefix = [], []
        while not state.is_terminal():
            if state.is_chance_node():
                state.apply_action(next(deck))
                continue
            view = state.decision_view()
            if view.street >= 2 and view.max_raise_to is not None:
                high = max(view.contributions)
                start = len(view.public_history) - view.public_history[::-1].index(0)
                current = view.public_history[start:]
                eligible = (kind == "natural" or
                    (kind == "large_pot" and view.pot >= LARGE_POT) or
                    (kind == "raise" and view.to_call and
                     (current[0] == -.5 or sum(a > 0 for a in current) >= 2)) or
                    (kind in ("turn_overbet", "river_overbet") and
                     view.street == (2 if kind == "turn_overbet" else 3) and
                     view.max_raise_to > 3*high))
                if eligible:
                    candidates.append((view, tuple(prefix)))

            prefix.append(view)
            if kind in ("natural", "large_pot"):
                action = draw(rng, blueprint.action_probabilities_from_view(view))
            else:
                # Vary pot size and depth. Only the sampled pre-action prefix
                # is supplied to the teacher and model.
                actions = [a for a in (2, 3, 4, 5) if view.legal_mask[a]
                           and view.native_actions[a] < 20000]
                prob = .20 if view.to_call else .44
                if kind == "raise" and view.street >= 2:
                    prob = .8 if view.to_call else (.55 if view.street_contributions == (0, 0) else .9)
                action = rng.choice(actions) if actions and rng.random() < prob else 1
            state.apply_action(action)
        if candidates:
            return rng.choice(candidates)
    raise RuntimeError("No eligible public prefix")


def forecast(game, blueprint, general, view, prefix, config):
    oracle = ParallelBlueprintOracle(blueprint, config.policy_cache_size, {})
    observer = V2Beliefs(game, oracle, config.range_floor, general)
    # Reconstruct the other seat's public style posterior exactly as in live play.
    observer.own_contexts.update(public_context(v) for v in prefix if v.actor != view.actor)
    observer.at(view)
    pbs = PBS.from_state(*observer.reference.at(view))
    prior = blueprint_matrix(view, oracle)
    baseline = general.forecast(pbs, prior, observer.styles)[0]
    return pbs, prior, inputs(pbs, baseline)


def solve(game, blueprint, models, view, prefix, teacher, deadline, config=CONFIG):
    if teacher == "combined":
        agent = CombinedSearchPolicy(game, blueprint, config)
    elif teacher == "range_dcfr":
        agent = RangeDCFRPolicy(game, blueprint, config, models["predictor"].v1)
    else:
        agent = OfflineRangeV2Policy(game, blueprint, config, **models)
    try:
        # These are isolated teacher queries on a frozen P368 public prefix.
        # Do not turn previous own actions into evidence about the opponent.
        agent.beliefs.own_contexts.update(public_context(v) for v in prefix if v.actor == view.actor)
        start = time.monotonic()
        if start + config.max_decision_seconds > deadline:
            raise TimeoutError("Incomplete v3 teacher budget")
        with decision_guard(75.):
            played = agent.action_probabilities_from_view(view,
                decision_deadline=start + config.max_decision_seconds)
        diag = agent.diagnostics()
        if not diag.get(f"street_{view.street}_searched"):
            return None
        rows = agent.last_rows
        if rows is None or rows[HAND_INDEX[tuple(sorted(view.hole_cards))]] != played:
            raise ValueError("Teacher rows do not match the committed policy")
        return rows, dict(seconds=time.monotonic()-start, iterations=int(diag["late_completed_iterations"]))
    finally:
        agent.close()


def example(game, blueprint, models, directory, index, kind, deadline, *,
            style=False, ensemble=None, config=CONFIG):
    teacher = STYLES[index % 3] if style else TEACHERS[index % 3]
    for attempt in range(32):
        view, prefix = sample(game, blueprint, index, kind, attempt, deadline)
        meta = dict(index=index, kind=kind, attempt=attempt, teacher=teacher,
                    street=view.street, pot=view.pot, facing=view.to_call,
                    prefix=hashlib.sha256(repr(public_context(view)).encode()).hexdigest())
        # Reserve each public state just once, including across spawned
        # workers. The active shortlist is only a query, not a training row.
        if ensemble is None:
            try:
                (directory/("used-"+meta["prefix"])).touch(exist_ok=False)
            except FileExistsError:
                continue
        if not style and ensemble is None:
            result = solve(game, blueprint, models, view, prefix, teacher, deadline, config)
            if result is None:
                continue
            rows, diagnostics = result
            meta.update(diagnostics)
        pbs, prior, (x, base, mass) = forecast(game, blueprint, models["predictor"], view, prefix, config)
        emissions = np.stack([size_emission(pbs, a) for a in pbs.native_actions if large(pbs, a)])
        if ensemble is not None:
            pred = ensemble.predict(x, base)
            meta["disagreement"] = max(assess(pred, base, mass, e)[2]["disagreement"] for e in emissions)
            return meta
        if style:
            target = behavioural_rows(teacher, pbs, prior)
        else:
            if len(rows) != int(pbs.valid.sum()):
                raise ValueError("Partial teacher coverage")
            target = prior.copy()
            for h, row in rows.items():
                target[h] = [row.get(a, 0.) for a in range(7)]
        if (not np.isfinite(target).all() or not np.allclose(target.sum(1), 1.)
                or target.min() < 0 or target[:, np.logical_not(view.legal_mask)].any()):
            raise ValueError("Malformed teacher distribution")
        valid = pbs.valid
        np.savez(directory/f"{index}.npz", x=x[valid], base=base[valid], mass=mass[valid],
                 target=target[valid].astype('f'), emissions=emissions)
        return meta
    raise RuntimeError(f"Too many teacher rejections for {index}")


def active_indices(pool, count=2000):
    # Reserve the exact remaining teacher quotas so that no arm dominates.
    chosen = []
    for k in range(len(TEACHERS)):
        rows = sorted((r for r in pool if r["index"] % 3 == k),
                      key=lambda r: (-r["disagreement"], r["index"]))
        quota = sum(i % len(TEACHERS) == k for i in range(10000, 10000+count))
        chosen.extend(r["index"] for r in rows[:quota])
    if len(set(chosen)) != count:
        raise ValueError("Insufficient active candidate pool")
    return sorted(chosen)


def fit(directory, indices, deadline, epochs=12, rows=256):
    """Reach-weighted all-hand distillation with deal-level bootstrap ensembles.

    Draw a stratified sample from every policy matrix to bound RAM. Importance
    weights recover the reach distribution in the batch. The extra loss is
    conditional holding log loss given a large bet. Simply upweighting
    positive actions in cross-entropy would inflate their forecast frequency.
    """
    rng = np.random.default_rng(SEED)
    batch = None
    for i, index in enumerate(indices):
        check_time(deadline)
        with np.load(directory/f"{index}.npz", allow_pickle=False) as d:
            mass = d["mass"].astype(float)
            q = .8*mass/mass.sum() + .2/len(mass)
            pick = np.searchsorted(q.cumsum(), (rng.random()+np.arange(rows))/rows)
            label = d["target"][pick] * (mass[pick]/q[pick])[:, None]
            arrays = (d["x"][pick], d["base"][pick], label, d["emissions"].sum(0)[None])
            if batch is None:
                batch = [torch.empty((len(indices), *a.shape), dtype=torch.float32) for a in arrays]
            for dest, a in zip(batch, arrays):
                dest[i] = torch.from_numpy(a)
    nets = []
    for member in range(MEMBERS):
        torch.manual_seed(SEED+member)
        net = Residual(batch[0].size(-1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=.0015)
        bag = torch.randint(len(indices), (len(indices),))
        for epoch in range(epochs):
            if epoch == epochs*3//4:
                optimizer.param_groups[0]["lr"] *= .3
            for ids in bag[torch.randperm(len(bag))].split(32):
                check_time(deadline)
                x, base, target, bets = (torch.index_select(a, 0, ids) for a in batch)
                logp = net(x, base)
                frequency = (target.sum(-1, keepdim=True)*logp.exp()).mean(1, keepdim=True)
                log_ratio = logp - frequency.clamp_min(1e-20).log()
                loss = -(target*(logp + 2*bets*log_ratio)).sum(-1).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        nets.append(net)
    return Ensemble(nets)


def evaluate(directory, indices, ensemble, deadline, grid=GRID):
    """Expected JS after material bets, weighted by their teacher probability."""
    totals = np.zeros((len(grid), 5))
    for index in indices:
        check_time(deadline)
        with np.load(directory/f"{index}.npz", allow_pickle=False) as d:
            base, mass, truth = d["base"], d["mass"].astype(float), d["target"]
            pred = ensemble.predict(d["x"], base)
            for e in d["emissions"]:
                joint = mass * (truth @ e)
                freq = joint.sum()
                if freq < 1e-12:
                    continue
                actual = joint/freq
                old, proposed, stats = assess(pred, base, mass, e)
                before = mass*old / (mass@old)
                for row, w in zip(totals, grid):
                    mix = old + w * stats["trust"] * (proposed-old)
                    after = mass*mix / (mass@mix)
                    gain = actual @ np.log(after.clip(1e-30)/before.clip(1e-30))
                    row += freq*np.array([1., js(actual, before), js(actual, after),
                                          gain, float(stats["trust"] > 0)])
    if not np.isfinite(totals).all() or totals[:, 0].min() <= 0:
        raise ArithmeticError("Invalid held-out posterior scores")
    return [dict(weight=w, positions=len(indices), expected_bets=float(r[0]),
                 general_js=float(r[1]/r[0]), v3_js=float(r[2]/r[0]),
                 log_gain=float(r[3]/r[0]), coverage=float(r[4]/r[0]))
            for w, r in zip(grid, totals)]
