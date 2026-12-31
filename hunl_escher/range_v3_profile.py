"""Shared preparation and scoring contract. No ML imports at launch time."""
from __future__ import annotations

import re

TRAIN = "hunl-p368-range-dcfr-v3-20261231"
MATCH = "hunl-p368-range-dcfr-v3-slumbot-20261231"
PROFILE = "slumbot-v3"
SEED = 36831101
CHECKPOINTS = (2000, 6000, 12000)


def model_pin(encoded):
    from .range_dcfr_followup import ROOT
    if not re.fullmatch(r"(2000|6000|12000):[1-9][0-9]*:[1-9][0-9]*:[a-f0-9]{64}", encoded):
        raise ValueError("Invalid v3 checkpoint pin")
    n, generation, size, digest = encoded.split(":")
    return dict(uri=ROOT+TRAIN+f"/artifacts/v3-{n}.npz", generation=generation,
                size=int(size), sha256=digest)


def match_design(general, pin):
    return dict(general, experiment=MATCH, candidate="RangeV3Policy", policy_class="RangeV3Policy",
        reference_run=TRAIN, general_reference=general["reference_run"],
        worker_seeds=list(range(SEED, SEED+4)), model_inputs={**general["model_inputs"], "v3.npz": pin},
        opponent_model_scope="General v2 with five-model residual on large late raises and shoves",
        unsupported_model="General v2 likelihood on low support or high disagreement",
        all_in="Exact blocker-aware call equity for supported turn and river shoves",
        interpretation="8,000 fresh private hands. Frozen general model without Slumbot calibration.")
