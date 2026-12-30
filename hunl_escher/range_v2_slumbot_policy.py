"""Live policy and offline qualification for the two frozen Slumbot agents."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import range_v2_slumbot as study
from .modicum import HAND_INDEX
from .offline_preflop import Tree, LABELS
from .offline_preflop_evaluate import OfflinePolicy
from .range_dcfr_followup import load_predictor
from .range_v2_model import PredictorV2, RangeV2Policy, V2Beliefs


class OfflineRangeV2Policy(OfflinePolicy, RangeV2Policy):
    """Reuse OfflinePolicy's all-hand preflop commitments and v2's hand reset.

    Both parents delegate late decisions to the same RangeDCFRPolicy. This
    keeps the original turn DCFR, river CFR+ and inclusive decision deadlines.
    """


def load_inputs(game, checkpoint, profile):
    """Verify the selected artefacts again in each independent scoring process."""
    directory = Path(checkpoint).parent
    # The new sampling streams belong to the run, the frozen predictor to its parent.
    profile = study.EXTENSIONS.get(profile, profile)
    private = profile == study.SPECIALIST
    model_name = study.MODELS[profile][0]
    if (directory / ("general.npz" if private else "private.npz")).exists():
        raise ValueError("Both v2 predictors present in one scoring directory")
    records = study.pins(profile)
    for name in ("preflop.npz", model_name):
        study.verify_file(directory / name, records[name])
    base = load_predictor(directory / "model.npz")
    predictor = PredictorV2.load(directory / model_name, base, private=private)
    if not predictor.weights.any() or (private and not predictor.offsets.any()):
        raise ValueError("Missing v2 calibration")
    tree = Tree(game)
    return dict(predictor=predictor, tree=tree, profile=tree.load(directory / "preflop.npz"))


def replay_early_streets(policy, spec, target):
    """Exercise the live hand boundary on the fixed limp/check preflight paths."""
    state = policy.game.new_initial_state()
    for card in spec["private_cards"]:
        state.apply_native_action(card)
    board = iter(spec["board"])
    own = None
    while state.is_chance_node() or state.decision_view().street < target.street:
        if state.is_chance_node():
            state.apply_native_action(next(board))
            continue
        view = state.decision_view()
        if view.actor == target.actor and view.street < 2:
            chosen = policy.action_probabilities_from_view(view)
            if view.street == 0:
                own = view
                table, mode = policy.lookup(view)
                if mode != "exact" or not isinstance(policy.beliefs, V2Beliefs):
                    raise ValueError("Preflight did not use the offline table with v2 beliefs")
                i = HAND_INDEX[tuple(sorted(view.hole_cards))]
                actual = [chosen.get(a, 0.) for a in range(7)]
                if not np.allclose(actual, table[LABELS[i]], rtol=0, atol=1e-10):
                    raise ValueError("Preflop row differs from the frozen profile")
            elif chosen != policy.oracle.probabilities(view):
                raise ValueError("Flop policy differs from P368")
        elif view.actor == target.actor and view.street == 2:
            # The standalone river fixture uses a blueprint check on the turn.
            # Identify it as our own so it cannot update the opponent model.
            policy.beliefs.observe(view)
            policy.beliefs.commit_rows(view, None, policy.oracle.probabilities(view))
        state.apply_native_action(1)
    if own is None or state.decision_view().public_history != target.public_history:
        raise ValueError("Invalid v2 preflight path")
    # Check all possible own hands after a later decision, before late solving.
    observed = policy.beliefs.likelihood(own, 1)
    if not np.allclose(observed, table[LABELS, 1], rtol=0, atol=1e-10):
        raise ValueError("Later range reconstruction changed preflop commitments")
