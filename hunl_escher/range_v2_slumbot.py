"""Frozen inputs for two independent, anonymous 8,000-hand P368 matches.

Keep this module stdlib-only for local preparation and submission.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from . import range_dcfr_followup as v1

GENERAL = "slumbot-v2-general"
SPECIALIST = "slumbot-v2-specialist"
RUNS = {
    GENERAL: "hunl-p368-range-dcfr-v2-general-slumbot-20261229",
    SPECIALIST: "hunl-p368-range-dcfr-v2-specialist-slumbot-20261229",
}
SEEDS = {GENERAL: 36829101, SPECIALIST: 36829201}
HANDS = 8000
PREFLOP_RUN = "hunl-p368-offline-preflop-dcfr-20261227"
V2_RUN = "hunl-p368-range-dcfr-v2-20261227-r2"
# The migrated objects have different generations from the original training bucket.
P368_URI = v1.ROOT + "hunl-p296-plus72-batch-20261201"
P368_OBJECTS = {
    "continuation.json": dict(generation="1798564165368490", bytes=111824),
    "P368.json": dict(generation="1798564165606482", bytes=7064),
    "P368.pkl": dict(generation="1798564164902424", bytes=1233680),
}
FROZEN = {
    "range_v2_model.py": "e9697c4e3825c498ac92ba0131620bbba6354e88d2822f27e1a4a7bdc96ed1af",
    "offline_preflop.py": "c3209bca54a2b32d2cb16a9fdd96b86e787d8531471ef3e31033f9784a893391",
    "offline_preflop_evaluate.py": "a9d3692d6742dfeb6ace87d9635a8bb9181b5b196fdc2c48cb3accf6b1e026f5",
    "offline_continuation.py": "da65bd4072562c2f2d79d45931da91c9ee7aa88d84da09ce01c08f35cca72dcb",
}
# Each recovered predictor is self-contained apart from the shared v1 network.
# Never stage the other predictor or archived Slumbot journals on a worker.
MODELS = {
    GENERAL: ("general.npz", "1798470738047069", 591770,
              "5d253af1ca188925763dd4867a536126411971ebd283a441b5e504a9668daa13"),
    SPECIALIST: ("private.npz", "1798470741608981", 592912,
                 "885dda672c3b8368f5f2ee7f00f96d61d2feb15f38f3f2e697808ab3ebf699c5"),
}


def pins(study):
    name, generation, size, digest = MODELS[study]
    return {
        **v1.pins("slumbot"),
        "preflop.npz": dict(uri=v1.ROOT + PREFLOP_RUN + "/artifacts/preflop.npz",
            generation="1798404838056038", size=621350,
            sha256="91a8ade303ebf17aa07954f3456fddb1dd561525d5dc28e9e2dfaa7416ae8d4c"),
        name: dict(uri=v1.ROOT + V2_RUN + "/artifacts/" + name,
                   generation=generation, size=size, sha256=digest),
    }


def design(study):
    specialist = study == SPECIALIST
    result = v1.design("slumbot")
    result.pop("opponent_model_weight")
    result.update(experiment=RUNS[study], reference_run=V2_RUN, preflop_run=PREFLOP_RUN,
        policy_class="OfflineRangeV2Policy", candidate="OfflineRangeV2Policy",
        early="Frozen offline preflop DCFR, P368 flop", model_inputs=pins(study),
        opponent_model_scope="Frozen v2 contextual style mixture on all streets",
        off_menu="Exact chip history, v2 size likelihoods, log interpolation for supported opens",
        unsupported_model="P368 for unsupported preflop histories and rejected searches",
        slumbot_calibration=specialist, calibration_scale=1.0 if specialist else 0.0,
        worker_seeds=list(range(SEEDS[study], SEEDS[study]+4)),
        confirmation_hands=HANDS, total_hand_cap=HANDS,
        interpretation="Independent private match using " +
            ("frozen Slumbot action calibration." if specialist else "only general opponent modelling."))
    return result


def verify_file(path, record):
    if (path.is_symlink() or path.stat().st_size != record["size"]
            or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]):
        raise ValueError("Frozen v2 input mismatch: " + path.name)


def download_inputs(study, output_uri, directory):
    from .parallel_search_cloud import storage
    if output_uri != v1.ROOT + RUNS[study]:
        raise ValueError("Unexpected v2 Slumbot output")
    directory = Path(directory)
    for name, record in pins(study).items():
        path = directory / name
        storage("cp", output_uri + "/inputs/range-dcfr/" + name, path)
        verify_file(path, record)
    v1.verify_reference(directory)


def verify_sources(package=None):
    root = Path(package) if package else Path(__file__).parent
    for name, digest in FROZEN.items():
        path = root / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Frozen v2 or preflop implementation changed: " + name)
