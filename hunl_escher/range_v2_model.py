"""Public-prefix opponent model for the second Range/DCFR study."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .modicum import HANDS, public_context
from .range_dcfr_model import features, LARGE_POT
from .range_dcfr_search import RangeDCFRPolicy, blueprint_matrix
from .rebel_belief import PBS, HAND_FEATURE_SIZE, PUBLIC_FEATURE_SIZE, _hand_features
from .slumbot_search_policy import SlumbotCommittedBeliefs

STYLES = ("p368", "tight", "loose", "aggressive", "combined", "range_dcfr")
FLOOR = 1e-6
CONTEXTS = 16


def context(pbs):
    facing = pbs.contributions[pbs.actor] < max(pbs.contributions)
    return 4 * pbs.street + 2 * int(facing) + int(sum(pbs.contributions) >= LARGE_POT)


def strength(pbs):
    """Bounded covariate for action calibration. Preflop uses ranks, pairs and suits."""
    h = _hand_features(tuple(pbs.board_cards))
    if pbs.board_cards:
        return 2 * h[:, 76] - 1
    return (h[:, 52] + h[:, 53] + .45*h[:, 54] + .12*h[:, 55] - 1.2).clip(-1, 1)


def size_emission(pbs, native):
    """P(exact observed chips | abstract action). Each legal column sums to one.

    Keep discrete atoms. Spread 5% of each raise over interior integer amounts
    next to that anchor with triangular weights, normalized separately per anchor.
    """
    actions = pbs.native_actions
    out = np.zeros(7)
    if native in (0, 1) and native in actions:
        out[actions.index(native)] = 1.
        return out
    if pbs.min_raise_to is None or not pbs.min_raise_to <= native <= pbs.max_raise_to:
        raise ValueError("Illegal observed amount")
    anchors = sorted((x, i) for i, x in enumerate(actions) if x is not None and x >= 2)
    if not anchors or (anchors[0][0], anchors[-1][0]) != (pbs.min_raise_to, pbs.max_raise_to):
        raise ValueError("Expected the complete P368 menu including both endpoints")
    for k, (x, i) in enumerate(anchors):
        left = anchors[k-1][0] if k else x
        right = anchors[k+1][0] if k+1 < len(anchors) else x
        z = .5 * (max(0, x-left-1) + max(0, right-x-1))
        if native == x:
            out[i] = .95 if z else 1.
        elif left < native < x:
            out[i] = .05 * (native-left) / ((x-left)*z)
        elif x < native < right:
            out[i] = .05 * (right-native) / ((right-x)*z)
    return out


class RangeNet(nn.Module):
    """Shared range encoder and a residual logit head per simulated opponent."""
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Linear(HAND_FEATURE_SIZE+20, 96), nn.SiLU())
        self.public = nn.Sequential(nn.Linear(PUBLIC_FEATURE_SIZE, 64), nn.SiLU())
        self.join = nn.Linear(2*96+64, 128)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128),
            nn.SiLU(), nn.Linear(128, 128)) for _ in range(2))
        self.output = nn.Linear(128, len(STYLES)*7)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, public, hand, prior, mass, legal):
        hidden = self.encode(hand)
        pooled = (mass.unsqueeze(-1) * hidden).sum(1)
        common = torch.cat((pooled, self.public(public)), -1)
        x = self.join(torch.cat((hidden, common[:, None].expand(-1, hidden.size(1), -1)), -1))
        for block in self.blocks:
            x = x + block(x)
        delta = self.output(x).reshape(*prior.shape[:2], len(STYLES), 7)
        logits = prior.clamp_min(1e-6).log()[:, :, None] + delta
        return logits.masked_fill(~legal[:, None, None], -1e9).log_softmax(-1)


def initial_styles():
    return np.full((len(HANDS), len(STYLES)), 1/len(STYLES))


def update_styles(styles, experts, emission):
    # A style persists for the hand. Update separately for every hypothetical
    # holding, without ever conditioning the network on the actual private deal.
    joint = styles * (experts @ emission).clip(1e-30)
    return joint / joint.sum(1, keepdims=True)


def adjust(base, covariate, offsets):
    logits = base.clip(1e-12).log() + offsets[..., 0:1, :] + covariate.unsqueeze(-1)*offsets[..., 1:2, :]
    return logits.masked_fill(base <= 0, -1e9).softmax(-1)


class PredictorV2:
    def __init__(self, net, v1, weights, offsets=None):
        self.net = net.eval()
        self.v1 = v1
        self.weights = np.asarray(weights, dtype=float)
        self.offsets = None if offsets is None else np.asarray(offsets, dtype='f')
        if (self.weights.shape != (CONTEXTS, 2) or not np.isfinite(self.weights).all()
                or self.weights.min() < 0 or self.weights.max() > 1):
            raise ValueError("Invalid context calibration")
        if offsets is not None and (self.offsets.shape != (CONTEXTS, 2, 7)
                                    or not np.isfinite(self.offsets).all()):
            raise ValueError("Invalid private calibration")

    @torch.inference_mode()
    def components(self, pbs, prior, styles):
        legal = np.array([a is not None for a in pbs.native_actions])
        args = [torch.from_numpy(a[None]) for a in features(pbs, prior)]
        experts = self.net(*args, torch.from_numpy(legal[None])).exp()[0].numpy()
        # The first teacher is known exactly. Both search teachers also play
        # unmodified P368 until turn. Do not approximate these known policies.
        experts[:, 0] = prior
        if pbs.street < 2:
            experts[:, -2:] = prior[:, None]
        experts = (1-FLOOR) * experts + FLOOR * legal/legal.sum()
        proposal = (styles[:, :, None] * experts).sum(1)
        disagreement = (.5 * np.abs(experts-proposal[:, None]).sum(-1) * styles).sum(1)
        uncertain = int(pbs.marginals()[pbs.actor] @ disagreement >= .10)
        reference = self.v1.predict(pbs, prior)[0] if pbs.street >= 2 else prior
        if not np.isfinite(proposal).all():
            raise ArithmeticError("Nonfinite range forecast")
        return reference, proposal, experts, uncertain

    def forecast(self, pbs, prior, styles):
        baseline, proposal, experts, uncertain = self.components(pbs, prior, styles)
        weight = self.weights[context(pbs), uncertain]
        legal = np.array([a is not None for a in pbs.native_actions])
        rows = (1-weight)*baseline + weight*proposal
        rows = (1-FLOOR)*rows + FLOOR*legal/legal.sum()
        if self.offsets is not None:
            rows = adjust(torch.tensor(rows, dtype=torch.float32), torch.tensor(strength(pbs)),
                          torch.from_numpy(self.offsets[context(pbs)])).numpy()
        if not np.allclose(rows.sum(1), 1., atol=1e-5) or rows.min() < 0:
            raise ArithmeticError("Invalid opponent forecast")
        return rows, experts, weight

    def save(self, path):
        fields = {k: a.cpu().numpy() for k, a in self.net.state_dict().items()}
        if self.offsets is not None:
            fields["offsets"] = self.offsets
        np.savez(path, version=2, weights=self.weights, **fields)

    @classmethod
    def load(cls, path, v1, *, private=False):
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 2 or ("offsets" in data) != private:
                raise ValueError("Wrong range model or privacy boundary")
            net = RangeNet()
            net.load_state_dict({k: torch.from_numpy(data[k]) for k in net.state_dict()})
            return cls(net, v1, data["weights"], data["offsets"] if private else None)


class V2Beliefs(SlumbotCommittedBeliefs):
    def __init__(self, game, oracle, floor, predictor):
        super().__init__(game, oracle, floor)
        self.predictor = predictor
        self.styles = initial_styles()
        self.updates = []
        # A neutral feature reference is reproducible from the public prefix in
        # both archived and live hands. The solve uses the actual committed reach.
        self.reference = SlumbotCommittedBeliefs(game, oracle, floor)

    def likelihood(self, view, native):
        ctx = public_context(view)
        if ctx in self.own_contexts:
            return super().likelihood(view, native)
        key = ctx, native
        if key not in self.likelihood_cache:
            pbs = PBS.from_state(*self.reference.at(view))
            emission = size_emission(pbs, native)
            prior = blueprint_matrix(view, self.oracle)
            rows, experts, weight = self.predictor.forecast(pbs, prior, self.styles)
            values = rows @ emission
            values[~pbs.valid] = 0.
            updated = update_styles(self.styles, experts, emission)
            self.oracle.check_budget()
            values.flags.writeable = False
            self.likelihood_cache[key] = values
            self.updates.append((view, native, prior, values, weight))
            self.styles = updated
            off_menu = native not in view.native_actions
            self.off_menu_actions += int(off_menu)
            self._translation_stats["opponent_off_menu_likelihood_events"] += int(off_menu)
            self._translation_stats[f"range_updates_{view.street}"] += 1
            self._translation_stats[f"range_weight_sum_{view.street}"] += float(weight)
        return self.likelihood_cache[key]


class RangeV2Policy(RangeDCFRPolicy):
    def reset_hand(self):
        super().reset_hand()
        self.beliefs = V2Beliefs(self.game, self.oracle, self.config.range_floor, self.predictor)
