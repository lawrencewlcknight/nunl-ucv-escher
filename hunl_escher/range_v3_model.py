"""Large-bet action likelihoods for the public prefix, relative to frozen General v2."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .game import STACK_CHIPS
from .range_search import HandKernel
from .rebel_belief import _hand_features

MEMBERS = 5
MIN_SUPPORT = 32
MAX_DISAGREEMENT = .12


def large(pbs, native):
    """Raises use total chips committed for the hand, including previous rounds."""
    if pbs.street < 2 or native is None or native < 2:
        return False
    high = max(pbs.contributions)
    return native == STACK_CHIPS or native - high >= .75 * (2 * high)


def inputs(pbs, baseline):
    """Only public information and one hypothetical holding per row."""
    board = tuple(pbs.board_cards)
    h, prev = _hand_features(board), _hand_features(board[:-1])
    kernel = HandKernel(board)
    mass, other = pbs.marginals()[[pbs.actor, 1-pbs.actor]]
    strength = h[:, 76]
    order = np.argsort(strength)
    cdf = np.r_[0., np.cumsum(other[order])]
    pct = cdf[np.searchsorted(strength[order], strength)]
    # The fraction of the upper tail removed by each pair of blockers.
    nuts = other * (pct >= .95)
    blockers = 1 - kernel.compatible_mass(nuts) / max(nuts.sum(), 1e-12)
    top = h[:, 74] + h[:, 75] >= 1. - 1e-7
    missed = (prev[:, 79:81] > 0) & (h[:, [63, 64]] == 0) & (h[:, 67:68] == 0)
    high = max(pbs.contributions)
    scale = 2 * high
    sizes = [np.log1p((a-high)/scale) if a and a > 1 else -1 for a in pbs.native_actions]
    context = np.array([pbs.street-2, pbs.actor, high/STACK_CHIPS,
        (high - pbs.contributions[pbs.actor])/scale, np.log1p((STACK_CHIPS-high)/scale),
        sum(x > 0 for x in pbs.public_history)/8, *sizes], dtype='f')
    x = np.column_stack((h[:, 52:], prev[:, 76:81], strength-prev[:, 76], top, pct,
        blockers, missed, np.log1p(1326*mass), kernel.compatible_mass(other),
        baseline, np.log(baseline.clip(1e-7))/12,
        np.broadcast_to(context, (len(h), len(context))))).astype('f')
    return x, baseline.astype('f'), mass.astype('f')


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(width, 96), nn.SiLU(), nn.Linear(96, 64),
                                    nn.SiLU(), nn.Linear(64, 7))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x, base):
        logits = self.layers(x) + base.clamp_min(1e-7).log()
        return logits.masked_fill(base <= 0, -1e9).log_softmax(-1)


def assess(predictions, base, mass, emission):
    """Compare the five *conditional holding distributions* for this bet.

    Support and disagreement use the public range. Choosing a weight based on
    the actual hole cards would leak them into subsequent range reconstruction.
    """
    likelihood = predictions @ emission
    joint = likelihood * mass
    posterior = joint / joint.sum(1, keepdims=True).clip(1e-30)
    center = posterior.mean(0)
    dispersion = float(.5*np.abs(posterior-center).sum(1).mean())
    support = float(1 / max(1e-30, center @ center))
    ok = bool(np.isfinite(posterior).all() and joint.sum(1).min() > 1e-9
              and support >= MIN_SUPPORT and dispersion < MAX_DISAGREEMENT)
    trust = max(0., 1 - dispersion / MAX_DISAGREEMENT) if ok else 0.
    return base @ emission, likelihood.mean(0), dict(support=support,
        disagreement=dispersion, trust=trust)


class Ensemble:
    def __init__(self, nets, weight=1.):
        if len(nets) != MEMBERS or not 0 < weight <= 1:
            raise ValueError("Invalid v3 ensemble or calibration")
        self.nets = [n.eval() for n in nets]
        self.weight = float(weight)

    @torch.inference_mode()
    def predict(self, x, base):
        a, b = torch.from_numpy(x), torch.from_numpy(base)
        out = np.stack([net(a, b).exp().numpy() for net in self.nets])
        if not np.isfinite(out).all() or not np.allclose(out.sum(-1), 1., atol=1e-6):
            raise ArithmeticError("Invalid v3 predictions")
        return out

    def save(self, path):
        np.savez(path, version=3, weight=self.weight,
                 **{f"{i}.{k}": v.numpy() for i, n in enumerate(self.nets)
                    for k, v in n.state_dict().items()})

    @classmethod
    def load(cls, path):
        nets = []
        with np.load(path, allow_pickle=False) as data:
            if int(data["version"]) != 3:
                raise ValueError("Unexpected residual model version")
            for i in range(MEMBERS):
                net = Residual(data["0.layers.0.weight"].shape[1])
                net.load_state_dict({k: torch.from_numpy(data[f"{i}.{k}"]) for k in net.state_dict()})
                if not all(torch.isfinite(p).all() for p in net.parameters()):
                    raise ValueError("Nonfinite v3 weights")
                nets.append(net)
            return cls(nets, float(data["weight"]))
