"""Offline-only approximation of Range/DCFR decisions for preflop leaf pricing."""
from __future__ import annotations

from dataclasses import replace
import time

import numpy as np
import torch
from torch import nn

from .modicum import HANDS, HAND_INDEX, draw
from .offline_preflop import LABELS, N, SEED, check, draw_holes
from .preflop_equity import preflop_equity
from .range_dcfr_evaluate import CONFIG
from .range_dcfr_search import RangeDCFRPolicy, blueprint_matrix
from .throughput_search_evaluate import decision_guard


def range_features(tree, profile):
    """Public summaries only. Integrate blockers before summarising each seat."""
    reach = tree.reaches(profile)[tree.flop]
    joint = tree.joint[None] * reach[:, 0, :, None] * reach[:, 1, None, :]
    mass = joint.sum((1, 2))
    equity = np.array([preflop_equity(HANDS[np.flatnonzero(LABELS == i)[0]])[0] for i in range(N)])
    classes = np.arange(N)
    descriptors = np.column_stack((equity, equity**2, classes < 13,
                                   (classes >= 13) & (classes < 91), equity >= .60))
    marginals = np.stack((joint.sum(2), joint.sum(1)), axis=1)
    # Keep a neutral descriptor even at zero-reach boundary nodes.
    marginals += 1e-8*tree.joint.sum(0)
    marginals /= marginals.sum(-1, keepdims=True)
    return joint, mass, (marginals @ descriptors).reshape(len(mass), -1).astype("f")


def snapshot(table):
    """Expand a class policy before freezing the strategy for every own holding."""
    rows = [{int(a): float(p[a]) for a in np.flatnonzero(p)} for p in table]
    return {i: rows[c] for i, c in enumerate(LABELS)}


def sample_position(game, policy, tree, profile, index, deadline):
    """Draw a reachable line. Earlier postflop actions follow P368 during labelling."""
    import random
    rng = np.random.default_rng([SEED, index, 11])
    stream = random.Random(SEED*100000+index)
    joint, mass, features = range_features(tree, profile)
    # Include both frequent and rarer raised pots, preserving conditional deals.
    weights = .5*mass/mass.sum() + .5*np.sqrt(mass)/np.sqrt(mass).sum()
    street = 3 if index % 3 == 2 else 2
    skip = int(rng.choice(3, p=[.55, .35, .10]))
    for _ in range(2000):
        check(deadline)
        b = int(rng.choice(len(mass), p=weights))
        cell = rng.choice(N*N, p=joint[b].ravel()/mass[b])
        holes = draw_holes(np.array([cell]), rng)[0]
        deck = iter(rng.permutation(np.setdiff1d(np.arange(52), holes)))
        state = game.new_initial_state()
        for card in holes:
            state.apply_native_action(int(card))
        previous = []
        for n, amount in enumerate(tree.paths[b]):
            previous.append((state.decision_view(), tree.lookup[tree.paths[b][:n]]))
            state.apply_native_action(amount)
        k = 0
        while not state.is_terminal():
            if state.is_chance_node():
                state.apply_native_action(int(next(deck)))
                continue
            view = state.decision_view()
            if view.street > street:
                break
            if view.street == street:
                if k == skip:
                    return view, previous, b, features[b]
                k += 1
            previous.append((view, None))
            state.apply_action(draw(stream, policy.oracle.probabilities(view)))
    raise ValueError("No reachable teacher position")


def teacher(game, blueprint, v1, tree, profile, index, directory, deadline, config=CONFIG):
    policy = RangeDCFRPolicy(game, blueprint, replace(config, seed=SEED+index), v1)
    try:
        view, previous, branch, desc = sample_position(game, policy, tree, profile, index, deadline)
        # The actor knows its earlier deployed strategy. The rival is always
        # modelled from the public prefix by the unchanged v1 estimator.
        for old, slot in previous:
            if old.actor != view.actor:
                continue
            rows = snapshot(profile[slot]) if slot is not None else None
            actual = (policy.oracle.probabilities(old) if rows is None else
                      rows[HAND_INDEX[tuple(sorted(old.hole_cards))]])
            policy.beliefs.commit_rows(old, rows, actual)
        start = time.monotonic()
        if start+config.max_decision_seconds >= deadline:
            raise TimeoutError("Insufficient teacher time")
        with decision_guard(75.):
            played = policy.action_probabilities_from_view(view,
                decision_deadline=start+config.max_decision_seconds)
        elapsed = time.monotonic()-start
        prior = blueprint_matrix(view, policy.oracle)
        target = prior.copy()
        if policy.last_rows is not None:
            for h, row in policy.last_rows.items():
                target[h] = [row.get(a, 0.) for a in range(7)]
        if not np.allclose(target[HAND_INDEX[tuple(sorted(view.hole_cards))]],
                           [played.get(a, 0.) for a in range(7)], atol=1e-6):
            raise ValueError("Teacher probabilities differ from the deployed row")
        from .rebel_belief import PBS
        pbs = PBS.from_state(*policy.beliefs.at(view))
        ids = np.flatnonzero(pbs.valid)
        encoded = np.stack([blueprint.feature_encoder.encode_decision(
            replace(view, hole_cards=HANDS[i])) for i in ids])
        samples = pbs.marginals()[view.actor, ids]
        if not np.isclose(samples.sum(), 1.) or not np.allclose(target.sum(1), 1.):
            raise ValueError("Invalid teacher distribution")
        np.savez(directory/f"teacher-{index}.npz", features=encoded[:, 208:],
                 ranges=desc, legal=np.array(view.legal_mask, bool),
                 prior=prior[ids].astype('f'), target=target[ids].astype('f'),
                 mass=samples.astype('f'), street=view.street)
        return dict(index=index, branch=branch, street=view.street, seconds=elapsed,
                    rows=len(ids), applied=bool(policy.diagnostics().get("searched_decisions")),
                    iterations=policy.last_solve_diagnostics.get("iterations", 0))
    finally:
        policy.close()


class Correction(nn.Module):
    """Own strategic cards, public context, preflop range summaries and P368 policy."""
    def __init__(self, size):
        super().__init__()
        self.size = size
        self.delta = nn.Sequential(nn.Linear(size+10+14, 128), nn.SiLU(),
                                   nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 7))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, features, ranges, prior, legal):
        logp = prior.clamp_min(1e-6).log()
        x = torch.cat((features, ranges, prior, logp/12), -1)
        return (logp+self.delta(x)).masked_fill(~legal, -1e9).softmax(-1)

    def save(self, path, weight):
        np.savez(path, width=self.size, weight=weight,
                 **{k: v.detach().numpy() for k, v in self.state_dict().items()})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            model = cls(int(data["width"]))
            model.load_state_dict({k: torch.from_numpy(data[k]) for k in model.state_dict()})
            weight = float(data["weight"])
            if not 0 <= weight <= 1:
                raise ValueError("Invalid correction weight")
            return model.eval(), weight


def fit(directory, count, deadline, *, epochs=24):
    """Whole-position splits. Tune a conservative mixture before the blind check."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    groups = [[], [], []]
    for index in range(count):
        check(deadline)
        with np.load(directory/f"teacher-{index}.npz", allow_pickle=False) as data:
            group = 2 if index % 8 == 7 else 1 if index % 8 == 6 else 0
            n = len(data["mass"])
            groups[group].append(tuple(torch.from_numpy(a) for a in (
                data["features"], np.tile(data["ranges"], (n, 1)), data["prior"],
                np.tile(data["legal"], (n, 1)), data["target"], data["mass"])))
    train, tune, test = groups
    if not all(groups):
        raise ValueError("Missing continuation split")
    model = Correction(train[0][0].shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    for _ in range(epochs):
        order = rng.permutation(len(train))
        for start in range(0, len(train), 8):
            check(deadline)
            batch = [train[k] for k in order[start:start+8]]
            x, ranges, prior, legal, target, mass = [torch.cat(a) for a in zip(*batch)]
            p = model(x, ranges, prior, legal)
            loss = -(mass*(target*p.clamp_min(1e-12).log()).sum(-1)).sum()/len(batch)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite continuation loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()

    @torch.no_grad()
    def cross_entropy(rows, weights):
        losses = np.zeros(len(weights))
        for x, ranges, prior, legal, target, mass in rows:
            predicted = model(x, ranges, prior, legal)
            for i, w in enumerate(weights):
                probs = prior*(1-w)+predicted*w
                losses[i] -= float(mass @ (target*probs.clamp_min(1e-12).log()).sum(-1))
        return losses/len(rows)

    grid = np.arange(9)/8
    tune_loss = cross_entropy(tune, grid)
    weight = float(grid[tune_loss.argmin()])
    baseline, corrected = cross_entropy(test, [0., weight])
    if not np.isfinite([*tune_loss, baseline, corrected]).all():
        raise ArithmeticError("Invalid held-out prediction")
    report = dict(split_sizes=list(map(len, groups)), tuning_cross_entropy=tune_loss.tolist(),
                  weight=weight, held_out_p368=float(baseline), held_out_corrected=float(corrected),
                  accepted=bool(weight > 0 and corrected < baseline))
    # A failed model never overwrites an already validated approximation.
    if report["accepted"]:
        model.save(directory/"continuation.npz", weight)
    return report


@torch.inference_mode()
def predict(blueprint, correction, views, ranges):
    x = torch.from_numpy(np.stack([blueprint.feature_encoder.encode_decision(v) for v in views]))
    legal = torch.tensor([v.legal_mask for v in views], dtype=torch.bool)
    prior = blueprint.model(x).masked_fill(~legal, -1e9).softmax(-1)
    model, weight = correction
    late = torch.tensor([v.street >= 2 for v in views])
    if weight and late.any():
        adjusted = model(x[late, 208:], torch.from_numpy(ranges)[late], prior[late], legal[late])
        prior[late] = (1-weight)*prior[late]+weight*adjusted
    if not torch.isfinite(prior).all():
        raise ArithmeticError("Invalid simulation probabilities")
    return prior.numpy()
