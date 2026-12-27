"""Offline private opponent calibration. No API access, settlements or opponent cards."""
from __future__ import annotations

import json
import numpy as np
import torch

from .modicum import HAND_ARRAY
from .parallel_search import ParallelBlueprintOracle
from .range_dcfr_evaluate import CONFIG
from .range_dcfr_search import blueprint_matrix
from .range_v2_model import (CONTEXTS, PredictorV2, adjust, context, initial_styles,
                             size_emission, strength, update_styles)
from .range_v2_study import SEED, check_time
from .rebel_belief import PBS
from .remote import reconstruct
from .slumbot_search_policy import SlumbotCommittedBeliefs


def read_hands(stream, expected=4000):
    by_ordinal = {}
    for line in stream:
        row = json.loads(line)
        if row.get("event") != "hand_complete":
            continue
        index = row["ordinal"]
        if (row["provider"] != "slumbot" or row["terminal"] is not True
                or type(index) is not int or index in by_ordinal):
            raise ValueError("Invalid or repeated historical hand")
        by_ordinal[index] = (row["hero"], tuple(row["hole"]), tuple(row["board"]), tuple(row["history"]))
    if sorted(by_ordinal) != list(range(expected)):
        raise ValueError("Expected the complete pinned cohort")
    return [by_ordinal[i] for i in range(expected)]


def opponent_moves(hero, hole, board, history):
    if not reconstruct(hero, hole, board, history).is_terminal():
        raise ValueError("Unsettled public history")
    for i, token in enumerate(history):
        if token == "/":
            continue
        prefix = history[:i]
        visible = board[:(0, 3, 4, 5)[prefix.count("/")]]
        view = reconstruct(hero, hole, visible, prefix).decision_view()
        if view.actor == hero:
            continue
        if token.startswith("b"):
            native = int(token[1:]) + view.contributions[view.actor] - view.street_contributions[view.actor]
        else:
            native = {"c": 1, "k": 1, "f": 0}[token]
        yield view, native


def encode_hand(game, blueprint, general, hand):
    if general.offsets is not None:
        raise ValueError("Calibration requires a frozen general model")
    oracle = ParallelBlueprintOracle(blueprint, CONFIG.policy_cache_size, {})
    reference = SlumbotCommittedBeliefs(game, oracle, CONFIG.range_floor)
    styles, actions = initial_styles(), []
    for view, native in opponent_moves(*hand):
        pbs = PBS.from_state(*reference.at(view))
        rows, experts, _ = general.forecast(pbs, blueprint_matrix(view, oracle), styles)
        emission = size_emission(pbs, native)
        actions.append((rows.astype('f'), strength(pbs), context(pbs), emission.astype('f')))
        styles = update_styles(styles, experts, emission)
    # Terminal blockers affect only the latent-hand integral. No forecast
    # above has access to hero's cards, later public cards or later actions.
    _, hole, board, _ = hand
    compatible = ~np.isin(HAND_ARRAY, hole+board).any(1)
    return actions, compatible


def log_evidence(hands, offsets):
    """One hidden opponent holding throughout a hand, summed out exactly.

    With no opponent decisions (e.g. first-action hero fold) the likelihood
    contribution is one. Keep such hands in the original chronological split.
    """
    observations = [(i, *action) for i, (actions, _) in enumerate(hands) for action in actions]
    if not observations:
        return offsets.sum()*0 + torch.zeros(len(hands))
    idx, rows, covariate, contexts, emissions = (torch.from_numpy(np.stack(v))
                                                  for v in zip(*observations))
    predicted = adjust(rows, covariate, offsets[contexts])
    probs = (predicted * emissions[:, None, :]).sum(-1)
    if not (probs > 0).all():
        raise ValueError("Zero likelihood for a legal observation")
    valid = torch.from_numpy(np.stack([mask for _, mask in hands]))
    joint = torch.zeros(valid.shape, dtype=probs.dtype).index_add(0, idx, probs.log())
    return joint.masked_fill(~valid, -torch.inf).logsumexp(1) - valid.sum(1).to(probs.dtype).log()


def fit_offsets(hands, deadline, epochs=10):
    # Penalize context offsets as Gaussian effects with stronger shrinkage for
    # the less identifiable hand-strength slopes.
    offsets = torch.zeros(CONTEXTS, 2, 7, requires_grad=True)
    rng = np.random.default_rng(SEED+2)
    optimizer = torch.optim.Adam([offsets], lr=.035)
    for _ in range(epochs):
        order = rng.permutation(len(hands))
        for start in range(0, len(hands), 64):
            check_time(deadline)
            batch = [hands[i] for i in order[start:start+64]]
            nll = -log_evidence(batch, offsets).mean()
            penalty = (offsets / torch.tensor([.5, .25])[None, :, None]).square().sum()
            loss = nll + .5 * penalty / len(hands)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite calibration objective")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return offsets.detach()


@torch.no_grad()
def evidence(hands, offsets, deadline):
    values = []
    for start in range(0, len(hands), 64):
        check_time(deadline)
        values.append(log_evidence(hands[start:start+64], offsets))
    return torch.cat(values).double().numpy()


def private_study(directory, game, blueprint, general, deadline, progress):
    def cohort(name):
        with (directory/name).open() as stream:
            records = read_hands(stream)
        encoded = []
        for i, hand in enumerate(records, 1):
            check_time(deadline)
            encoded.append(encode_hand(game, blueprint, general, hand))
            if i % 500 == 0:
                progress(name, i)
        return encoded, dict(hands=len(records), folds=sum("f" in h[3] for h in records),
                             opponent_actions=sum(len(h[0]) for h in encoded))

    data, n4d = cohort("n4d.jsonl")
    offsets = fit_offsets(data[:3200], deadline)
    scores = [dict(scale=s, mean_log_evidence=float(evidence(data[3200:], offsets*s, deadline).mean()))
              for s in (0., .25, .5, .75, 1.)]
    scale = max(scores, key=lambda row: row["mean_log_evidence"])["scale"]
    del data
    private = PredictorV2(general.net, general.v1, general.weights, (offsets*scale).numpy())
    private.save(directory/"private.npz")
    frozen = PredictorV2.load(directory/"private.npz", general.v1, private=True)
    # First access to C4 observations happens only after finalizing the model.
    held, c4 = cohort("c4.jsonl")
    base = evidence(held, torch.zeros_like(offsets), deadline)
    fitted = evidence(held, torch.from_numpy(frozen.offsets), deadline)
    return dict(n4d=n4d, fit_hands=3200, tuning_hands=800, tuning=scores,
                scale=scale, adjustment_applied=scale > 0, c4_held_out=c4,
                mean_log_evidence_general=float(base.mean()), mean_log_evidence_private=float(fitted.mean()),
                mean_gain_nats_per_hand=float((fitted-base).mean()),
                metric="Opponent action sequence likelihood conditional on observed cards. No win-rate inference.")
