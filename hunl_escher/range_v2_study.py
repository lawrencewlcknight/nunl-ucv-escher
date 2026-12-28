"""Complete teacher trajectories, held-out calibration and fresh duplicate play."""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
import time

import numpy as np
import torch

from .combined_search import CombinedSearchPolicy
from .evaluation_stats import estimate
from .modicum import HAND_ARRAY, HAND_INDEX, public_context
from .parallel_search import ParallelBlueprintOracle
from .range_dcfr_evaluate import CONFIG
from .range_dcfr_model import Example, features, js, score
from .range_dcfr_search import LearnedBeliefs, RangeDCFRPolicy, blueprint_matrix
from .range_v2_model import (CONTEXTS, STYLES, PredictorV2, RangeNet, RangeV2Policy,
                             context, initial_styles, size_emission, strength, update_styles)
from .rebel_belief import PBS
from .slumbot_search_policy import SlumbotCommittedBeliefs
from .throughput_search_evaluate import _diagnostics, decision_guard, duplicate_group

SEED = 20270127
ARMS = ("general", "v1")
GRID = (0., .25, .5, .75, 1.)


def check_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Range v2 work budget exhausted")


def behavioural_rows(style, pbs, prior):
    if style == "p368":
        return prior.copy()
    # Include hand-dependent distortions. Pure aggregate action rescaling
    # misses differences in bluffing, value thresholds and call selection.
    s = strength(pbs)
    multipliers = {
        "tight": (1.-s, -.15, -.65+1.1*s),
        "loose": (-.8+.4*s, .75-.4*s, .2-.3*s),
        "aggressive": (-.15, -.6, .8+.35*np.abs(s)),
    }[style]
    logits = np.zeros_like(prior)
    logits[:, 0], logits[:, 1] = multipliers[:2]
    logits[:, 2:] = np.broadcast_to(multipliers[2], s.shape)[:, None]
    if style == "aggressive":
        logits[:, 4:6] += .35
    rows = prior*np.exp(logits)
    return rows / rows.sum(1, keepdims=True)


def trajectory(game, blueprint, v1, index, directory, deadline, config=CONFIG):
    rng = np.random.default_rng([SEED, index])
    styles = tuple(rng.choice(STYLES, size=2).tolist())
    deck = iter(rng.permutation(52)[:9])
    oracle = ParallelBlueprintOracle(blueprint, config.policy_cache_size, {})
    neutral = SlumbotCommittedBeliefs(game, oracle, config.range_floor)
    agents, records = {}, []
    state = game.new_initial_state()
    try:
        for seat, style in enumerate(styles):
            if style == "combined":
                agents[seat] = CombinedSearchPolicy(game, blueprint, config)
            elif style == "range_dcfr":
                agents[seat] = RangeDCFRPolicy(game, blueprint, config, v1)
        while not state.is_terminal():
            check_time(deadline)
            if state.is_chance_node():
                state.apply_action(int(next(deck)))
                continue
            view = state.decision_view()
            actor = view.actor
            style = styles[actor]
            pbs = PBS.from_state(*neutral.at(view))
            prior = blueprint_matrix(view, oracle)
            dealt = HAND_INDEX[tuple(sorted(view.hole_cards))]
            applied = False
            if actor in agents:
                policy = agents[actor]
                counter = f"street_{view.street}_searched"
                before = policy.diagnostics().get(counter, 0)
                with decision_guard(75.):
                    played = policy.action_probabilities_from_view(view,
                        decision_deadline=min(deadline, time.monotonic()+config.max_decision_seconds))
                target = prior.copy()
                applied = policy.diagnostics().get(counter, 0) > before
                if policy.last_rows is not None:
                    for h, row in policy.last_rows.items():
                        target[h] = [row.get(a, 0.) for a in range(7)]
                if not np.allclose(target[dealt], [played.get(a, 0.) for a in range(7)], atol=1e-6):
                    raise ValueError("Inconsistent played teacher row")
            else:
                target = behavioural_rows(style, pbs, prior)
            if not np.allclose(target.sum(1), 1.) or target.min() < 0:
                raise ValueError("Invalid teacher probabilities")
            action = int(rng.choice(7, p=target[dealt]/target[dealt].sum()))
            sample = Example(index, pbs, prior, target, dealt)
            sample.save(directory/f"deal-{index}-{len(records)}.npz")
            records.append(dict(style=style, street=view.street, action=action,
                                large=sample.large, searched=applied))
            state.apply_action(action)
    finally:
        for agent in agents.values():
            agent.close()
    return dict(index=index, records=records)


def partition(index):
    return "train" if index % 10 < 8 else ("tune" if index % 10 == 8 else "test")


def examples(directory, deals, split, deadline):
    for deal in sorted(deals, key=lambda row: row["index"]):
        index = deal["index"]
        if partition(index) == split:
            for n, record in enumerate(deal["records"]):
                check_time(deadline)
                sample = Example.load(directory/f"deal-{index}-{n}.npz")
                if sample.index != index or sample.pbs.street != record["street"]:
                    raise ValueError("Trajectory ordering mismatch")
                yield sample, record


def train_net(directory, deals, deadline, epochs=16):
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    net = RangeNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015)
    rows = []
    for example, record in examples(directory, deals, "train", deadline):
        pbs = example.pbs
        # The exactly known teachers are hard-coded at inference. No gradients
        # from their numerous preflop rows should swamp the search teachers.
        if record["style"] == "p368" or (record["style"] in STYLES[-2:] and pbs.street < 2):
            continue
        public, hand, prior, mass = features(pbs, example.prior)
        ids = rng.choice(len(mass), 128, p=mass)
        rows.append((public, hand[ids], prior[ids], np.array([a is not None for a in pbs.native_actions]),
                     STYLES.index(record["style"]), example.target[ids], 1. + .5*example.large))
    if not rows:
        raise ValueError("Empty training split")
    tensors = [torch.from_numpy(np.stack(items)) for items in zip(*rows)]
    n = len(rows)
    del rows
    losses = []
    for _ in range(epochs):
        total = 0.
        for ids in torch.randperm(n).split(32):
            check_time(deadline)
            public, hand, prior, legal, style, target, importance = (v[ids] for v in tensors)
            # Each of the 128 sampled holdings was drawn from the actor marginal.
            logp = net(public, hand, prior, torch.full(prior.shape[:2], 1/128), legal)
            chosen = logp[torch.arange(len(ids)), :, style, :]
            loss = -(importance * (chosen * target).sum(-1).mean(-1)).mean()
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite teacher loss")
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(ids)
        losses.append(total/n)
    return net.eval(), dict(optimized_positions=n, weighted_cross_entropy=losses)


def evaluate(directory, deals, model, split, deadline):
    """Integrate over all legal actions and holdings at each public prefix."""
    losses = np.zeros((CONTEXTS, 2, len(GRID)))
    counts = np.zeros((CONTEXTS, 2), dtype=int)
    results = []
    last = None
    for sample, record in examples(directory, deals, split, deadline):
        if sample.index != last:
            styles = [initial_styles(), initial_styles()]
            last = sample.index
        pbs = sample.pbs
        actor = pbs.actor
        ref, proposal, experts, u = model.components(pbs, sample.prior, styles[actor])
        i = context(pbs)
        size = pbs.native_actions[record["action"]]
        styles[actor] = update_styles(styles[actor], experts, size_emission(pbs, size))
        if split == "tune":
            losses[i, u] += [score(sample, (1-w)*ref + w*proposal)["learned_js"] for w in GRID]
            counts[i, u] += 1
        else:
            w = model.weights[i, u]
            raw = score(replace(sample, prior=ref), (1-w)*ref + w*proposal)
            results.append(dict(raw, style=record["style"]))
    if split == "tune":
        # Shrink sparse contexts toward their street. An entirely unseen
        # pressure/size context falls back to the reference likelihood.
        for i in range(CONTEXTS):
            street = slice(i//4*4, i//4*4+4)
            pool = losses[street].sum(axis=(0, 1)) / max(1, counts[street].sum())
            for u in range(2):
                if counts[i, u]:
                    model.weights[i, u] = GRID[np.argmin(losses[i, u] + 16*pool)]
        return dict(counts=counts.tolist(), weights=model.weights.tolist())

    def summarize(rows):
        if not rows:
            return dict(positions=0)
        return dict(positions=len(rows), **{k: float(np.mean([r[k] for r in rows]))
                    for k in ("baseline_js", "learned_js", "expected_log_gain", "dealt_log_gain")})
    return dict(overall=summarize(results), large=summarize([r for r in results if r["large"]]),
                by_street=[summarize([r for r in results if r["street"] == s]) for s in range(4)],
                by_teacher={t: summarize([r for r in results if r["style"] == t]) for t in STYLES},
                reference="P368 early and frozen v1 late, evaluated on common neutral prefix ranges")


def train_general(directory, deals, v1, deadline):
    counts = Counter(partition(d["index"]) for d in deals for _ in d["records"])
    teachers = Counter(r["style"] for d in deals for r in d["records"])
    searches = Counter(r["style"] for d in deals for r in d["records"] if r["searched"])
    if set(teachers) != set(STYLES) or any(not searches[t] for t in STYLES[-2:]):
        raise ValueError("Missing teacher or no accepted search trajectories")
    torch.set_num_threads(6)
    try:
        net, report = train_net(directory, deals, deadline)
    finally:
        torch.set_num_threads(1)
    model = PredictorV2(net, v1, np.zeros((CONTEXTS, 2)))
    tune = evaluate(directory, deals, model, "tune", deadline)
    if not model.weights.any():
        raise ValueError("General model had no supported improvements in tuning")
    model.save(directory/"general.npz")
    frozen = PredictorV2.load(directory/"general.npz", v1)
    test = evaluate(directory, deals, frozen, "test", deadline)
    return frozen, dict(report, positions=dict(counts), teachers=dict(teachers),
                        accepted_searches=dict(searches), tuning=tune, held_out=test)


def range_audit(candidate, control):
    """Only after both legs. Compare estimates on exactly the same action prefixes.

    Recompute v1 with candidate commitments. Score against the control's frozen
    policy for every possible hand including rows where it reverted to P368.
    """
    # duplicate_group closes both live policies before returning. Their caches
    # and decision deadlines belong to live play, never to the post-hand audit.
    oracle = ParallelBlueprintOracle(candidate.blueprint, candidate.config.policy_cache_size, {})
    reference = LearnedBeliefs(candidate.game, oracle, candidate.config.range_floor,
                               candidate.predictor.v1)
    reference.own_contexts.update(candidate.beliefs.own_contexts)
    reference.committed_policies.update(candidate.beliefs.committed_policies)
    truth, old, new = np.ones((3, len(HAND_ARRAY)))
    for view, native, prior, values, weight in candidate.beliefs.updates:
        if view.actor != control.hero:
            raise ValueError("Unexpected opponent seat")
        action = view.native_actions.index(native)
        actual = prior[:, action].copy()
        for hand, row in control.beliefs.committed_policies[public_context(view)].items():
            actual[HAND_INDEX[hand]] = row.get(action, 0.)
        valid = ~np.isin(HAND_ARRAY, (*candidate.hand, *view.board_cards)).any(1)
        for reach, observation in ((truth, actual), (old, reference.likelihood(view, native)),
                                   (new, values)):
            reach *= observation * valid
            if not np.isfinite(reach).all() or reach.sum() <= 0:
                raise ValueError("Invalid audited posterior")
            reach /= reach.sum()
        h = HAND_INDEX[control.hand]
        yield dict(street=view.street, weight=float(weight), v1_js=float(js(truth, old)),
                   general_js=float(js(truth, new)), dealt_log_gain=float(np.log(new[h]/old[h])))


def match(game, blueprint, general, index, deadline, config=CONFIG):
    if general.offsets is not None:
        raise ValueError("The matched study requires the general model")
    agents = {name: [] for name in ARMS}

    def factory(name, game, blueprint, settings, seed):
        settings = replace(settings, seed=seed)
        agent = (RangeV2Policy(game, blueprint, settings, general) if name == "general"
                 else RangeDCFRPolicy(game, blueprint, settings, general.v1))
        agents[name].append(agent)
        return agent

    row = duplicate_group(game, blueprint, {a: config for a in ARMS}, seed=SEED+1,
                          phase="main", group_id=index, deadline=deadline, arms=ARMS, factory=factory)
    if row["complete"]:
        row["range_audit"] = [item for leg in zip(agents["general"], agents["v1"])
                              for item in range_audit(*leg)]
    return row


def summarize_match(rows, target):
    ids = [r["group_id"] for r in rows]
    if len(set(ids)) != len(ids) or not set(ids).issubset(range(target)):
        raise ValueError("Invalid duplicate group IDs")
    pairs = [r for r in rows if r["complete"]]
    if any(r.get("error") or sorted(r["general_seats"]) != [0, 1] or len(r["legs_bb"]) != 2
           or r["phase"] != "main" for r in pairs):
        raise ValueError("Expected one matched pair per deal")
    gains = [sum(r["legs_bb"])/2 for r in pairs]
    result = estimate(gains, complete=len(gains) == target) if len(gains) >= 2 else None
    if result:
        result["confirmatory"] = False
    audit = {}
    for street in range(4):
        records = [v for r in pairs for v in r["range_audit"] if v["street"] == street]
        audit[str(street)] = dict(updates=len(records), **{k: float(np.mean([v[k] for v in records]))
            for k in ("weight", "general_js", "v1_js", "dealt_log_gain") if records})
    return dict(completed_pairs=len(pairs), completed_hands=2*len(pairs),
                unscored_pairs=target-len(pairs), partial_pairs=len(rows)-len(pairs),
                candidate_total_bb=2*sum(gains), result=result, range_audit_by_street=audit,
                diagnostics=_diagnostics(pairs, arms=ARMS, diagnostic_prefixes=dict.fromkeys(ARMS, "parallel"))
                if pairs else {})
