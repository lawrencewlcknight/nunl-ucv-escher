"""Supervised all-hand likelihood correction. Never consumes a dealt private hand."""
from __future__ import annotations

from dataclasses import dataclass
import json
import time

import numpy as np
import torch
from torch import nn

from .modicum import HANDS
from .rebel_belief import (PBS, HAND_FEATURE_SIZE, PUBLIC_FEATURE_SIZE,
                           _hand_features, _public_features)

LARGE_POT = 2000  # chips = 20 bb
SEED = 20270104
POSITIONS = 2048
EPOCHS = 24


@dataclass
class Example:
    index: int
    pbs: PBS
    prior: np.ndarray
    target: np.ndarray
    dealt_index: int

    @property
    def large(self):
        return sum(self.pbs.contributions) >= LARGE_POT

    def save(self, path):
        np.savez_compressed(path, index=self.index, public=json.dumps(self.pbs.public_dict()),
                            ranges=self.pbs.ranges, prior=self.prior.astype('f'),
                            target=self.target.astype('f'), dealt=self.dealt_index)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            pbs = PBS(**json.loads(str(data["public"])), ranges=data["ranges"])
            return cls(int(data["index"]), pbs, data["prior"], data["target"], int(data["dealt"]))


def features(pbs, prior):
    # Local blockers, probability mass in both ranges and range-weighted
    # percentiles of made hand strength supplement the public history.
    hand = _hand_features(tuple(pbs.board_cards))
    strength = hand[:, 76]
    order = np.argsort(strength)
    ranks = np.searchsorted(strength[order], strength)
    columns = [hand, prior, np.log(prior.clip(1e-6)) / 12]
    for seat in (pbs.actor, 1-pbs.actor):
        cumulative = np.r_[0., np.cumsum(pbs.marginals()[seat, order])]
        columns += [np.log1p(1326 * pbs.ranges[seat]), pbs.compatible_mass()[seat],
                    cumulative[ranks]]
    return (_public_features(pbs), np.column_stack(columns).astype('f'),
            np.asarray(prior, dtype='f'), np.asarray(pbs.marginals()[pbs.actor], dtype='f'))


class ResidualNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.public = nn.Sequential(nn.Linear(PUBLIC_FEATURE_SIZE, 64), nn.SiLU(), nn.Linear(64, 32))
        self.hand = nn.Sequential(nn.Linear(HAND_FEATURE_SIZE + 20, 96), nn.SiLU())
        self.adjustment = nn.Sequential(nn.Linear(128, 96), nn.SiLU(), nn.Linear(96, 7))

    def forward(self, public, hand, prior, legal):
        context = self.public(public)[:, None, :].expand(-1, hand.shape[1], -1)
        delta = self.adjustment(torch.cat((context, self.hand(hand)), dim=-1))
        # Permit positive search support even on a zero-probability legal action.
        logits = prior.clamp_min(1e-6).log() + delta
        return logits.masked_fill(~legal[:, None, :], -1e9).log_softmax(-1)


def stratum(pbs):
    return (pbs.street, sum(pbs.contributions) >= LARGE_POT,
            tuple(x is not None for x in pbs.native_actions))


class Predictor:
    def __init__(self, net, weight, supported):
        if not 0 <= weight <= 1:
            raise ValueError("Bad likelihood calibration")
        self.net = net.eval()
        self.weight = weight
        self.supported = set(supported)

    @torch.inference_mode()
    def predict(self, pbs, prior):
        group = stratum(pbs)
        if group not in self.supported:
            return prior, 0.
        inputs = [torch.tensor(a[None]) for a in features(pbs, prior)[:3]]
        prediction = self.net(*inputs, torch.tensor([group[-1]])).exp()[0].numpy()
        if not np.isfinite(prediction).all():
            raise ArithmeticError("Non-finite auxiliary likelihood")
        rows = (1-self.weight) * prior + self.weight * prediction
        return rows / rows.sum(axis=1, keepdims=True), self.weight

    def save(self, path):
        np.savez_compressed(path, weight=self.weight, support=json.dumps(sorted(self.supported)),
                            **{k: v.detach().numpy() for k, v in self.net.state_dict().items()})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            net = ResidualNet()
            net.load_state_dict({k: torch.from_numpy(data[k]) for k in net.state_dict()})
            groups = [(s, big, tuple(mask)) for s, big, mask in json.loads(str(data["support"]))]
            return cls(net, float(data["weight"]), groups)


def js(p, q):
    """Jensen-Shannon divergence, summed over private holdings in nats."""
    m = (p+q) * .5
    return .5 * sum((a * (np.log(a.clip(1e-30))-np.log(m.clip(1e-30)))).sum(axis=0)
                    for a in (p, q))


def score(example, predicted):
    """Integrate over teacher actions, including folds. Never sample a showdown."""
    mass = example.pbs.marginals()[example.pbs.actor][:, None]
    def posterior(rows):
        joint = mass * rows
        actions = joint.sum(axis=0)
        return joint / actions.clip(1e-30), actions
    truth, freq = posterior(example.target)
    # Match the live likelihood floor on both estimates. The teacher
    # distribution is the actual played distribution, without smoothing.
    legal = np.array([a is not None for a in example.pbs.native_actions])
    uniform = legal / legal.sum()
    inferred, _ = posterior((1-1e-6)*predicted + 1e-6*uniform)
    baseline, _ = posterior((1-1e-6)*example.prior + 1e-6*uniform)
    gain = np.log(inferred.clip(1e-30)) - np.log(baseline.clip(1e-30))
    return dict(index=example.index, large=example.large, street=example.pbs.street,
                baseline_js=float(freq @ js(truth, baseline)),
                learned_js=float(freq @ js(truth, inferred)),
                expected_log_gain=float(freq @ (truth * gain).sum(axis=0)),
                dealt_log_gain=float(example.target[example.dealt_index] @ gain[example.dealt_index]))


def validate(records):
    def summary(rows):
        return {key: float(np.mean([row[key] for row in rows]))
                for key in ("baseline_js", "learned_js", "dealt_log_gain", "expected_log_gain")}
    if not records:
        raise ValueError("Empty held-out validation set")
    overall = summary(records)
    large = [r for r in records if r["large"]]
    big = summary(large) if large else None
    passed = bool(big and overall["baseline_js"] > 0
                  and overall["learned_js"] <= .9 * overall["baseline_js"]
                  and overall["dealt_log_gain"] > 0 and overall["expected_log_gain"] > 0
                  and big["learned_js"] <= 1.05 * big["baseline_js"])
    return dict(passed=passed, overall=overall, large_pots=big, large_count=len(large),
                validation_positions=len(records), positions=records)


def split(examples):
    """Reserve 20% by independent public position, split equally for tuning and audit."""
    seen = set()
    buckets = {}
    for e in examples:
        key = (e.pbs.board_cards, e.pbs.public_history)
        if key in seen:
            raise ValueError("Duplicate public position")
        seen.add(key)
        buckets.setdefault((e.pbs.street, e.large), []).append(e)
    rng = np.random.default_rng(SEED)
    training, calibration, validation = [], [], []
    for key in sorted(buckets):
        group = sorted(buckets[key], key=lambda e: e.index)
        rng.shuffle(group)
        n = max(1, round(len(group) / 10))
        if len(group) <= 2*n:
            raise ValueError("Insufficient examples in a public-position stratum")
        training.extend(group[2*n:])
        calibration.extend(group[:n])
        validation.extend(group[n:2*n])
    return training, calibration, validation


def train(examples, deadline, *, epochs=EPOCHS):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    training, calibration, validation = split(examples)
    net = ResidualNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002)
    def encode(e):
        return (*features(e.pbs, e.prior), np.array(stratum(e.pbs)[-1]), e.target.astype('f'))
    tensors = [torch.from_numpy(np.stack(items)) for items in zip(*(encode(e) for e in training))]
    losses = []
    for epoch in range(epochs):
        net.train()
        indices = rng.permutation(len(training))
        loss_sum = 0.
        for start in range(0, len(training), 8):
            if time.monotonic() >= deadline:
                raise TimeoutError("Training deadline")
            batch = indices[start:start+8]
            public, hand, prior, mass, legal, target = (a[batch] for a in tensors)
            logp = net(public, hand, prior, legal)
            loss = -(mass * (target * logp).sum(-1)).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
        losses.append(loss_sum / len(training))

    predictor = Predictor(net, 1., {stratum(e.pbs) for e in training})
    predicted = [predictor.predict(e.pbs, e.prior)[0] for e in calibration]
    def objective(weight):
        return float(np.mean([score(e, (1-weight)*e.prior + weight*rows)["learned_js"]
                              for e, rows in zip(calibration, predicted)]))
    curve = [(w, objective(w)) for w in (0., .125, .25, .375, .5, .625, .75, .875, 1.)]
    predictor.weight = min(curve, key=lambda item: item[1])[0]
    result = validate([score(e, predictor.predict(e.pbs, e.prior)[0]) for e in validation])
    result.update(loss=losses, calibration_js=curve, weight=predictor.weight,
                  training_ids=[e.index for e in training], calibration_ids=[e.index for e in calibration])
    return predictor, result
