"""Frozen inputs for the private P368 v2 matches and their extensions.

Keep this module stdlib-only for local preparation and submission.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from . import range_dcfr_followup as v1
from . import range_v3_profile as v3

GENERAL = "slumbot-v2-general"
SPECIALIST = "slumbot-v2-specialist"
GENERAL_EXTENSION = "slumbot-v2-general-8k"
SPECIALIST_EXTENSION = "slumbot-v2-specialist-8k"
ORIGINAL_PAIR = (GENERAL, SPECIALIST)
EXTENSIONS = {GENERAL_EXTENSION: GENERAL, SPECIALIST_EXTENSION: SPECIALIST}
RUNS = {
    GENERAL: "hunl-p368-range-dcfr-v2-general-slumbot-20261229",
    SPECIALIST: "hunl-p368-range-dcfr-v2-specialist-slumbot-20261229",
    GENERAL_EXTENSION: "hunl-p368-range-dcfr-v2-general-slumbot-8k-20261230",
    SPECIALIST_EXTENSION: "hunl-p368-range-dcfr-v2-specialist-slumbot-8k-20261230",
}
SEEDS = {GENERAL: 36829101, SPECIALIST: 36829201, GENERAL_EXTENSION: 36830101,
         SPECIALIST_EXTENSION: 36830201}
# The live coordinator and spawned workers receive the qualified checkpoint
# together. Legacy v2 launchers never enumerate v3 as a standalone profile.
if os.environ.get("HUNL_RANGE_DCFR_SLUMBOT") == v3.PROFILE:
    RUNS[v3.PROFILE] = v3.MATCH
    SEEDS[v3.PROFILE] = v3.SEED
HANDS = 8000
# Hash each original launch.json evaluation_design using canonical JSON.
ORIGINAL_DESIGN_SHA256 = {
    GENERAL: "20257d4de7b3a5a7e76cbf077dbcf15033ce141624838eb1e4d236c563bc1d46",
    SPECIALIST: "2477218a15b560517e1cf08b6e36d6b408a18d6bad05907f2f0a50c84dd00f8e",
}
# Each extension pools only its parent's two analysis files. Neither goes in
# the policy input directory or influences action selection.
GENERAL_HISTORY = {
    "report.json": dict(uri=v1.ROOT + RUNS[GENERAL] + "/benchmark/report.json",
        generation="1798649376481639", size=639795,
        sha256="4b59e77e153002504680155e74ee9a51d42a7a50a96c6e92ac91af9427675fab"),
    "hand_results.jsonl": dict(uri=v1.ROOT + RUNS[GENERAL] + "/benchmark/hand_results.jsonl",
        generation="1798649379020199", size=37665701,
        sha256="1e6e8d051ab12a0f460ad2bd5e46e2dc44b1b60468b47d122cf68027c074cc71"),
}
SPECIALIST_HISTORY = {
    "report.json": dict(uri=v1.ROOT + RUNS[SPECIALIST] + "/benchmark/report.json",
        generation="1798650645678905", size=670185,
        sha256="fdbe9beee181471c43344d0533360972cb380c59f1d6b4c1d836a4c1c9d0d235"),
    "hand_results.jsonl": dict(uri=v1.ROOT + RUNS[SPECIALIST] + "/benchmark/hand_results.jsonl",
        generation="1798650647355601", size=37653846,
        sha256="6eb98e15c8dc88cb4c208a76f34e626b1858d48e0723f29b92f952f6c4ac9e05"),
}
HISTORY = {GENERAL: GENERAL_HISTORY, SPECIALIST: SPECIALIST_HISTORY}
PREFLOP_RUN = "hunl-p368-offline-preflop-dcfr-20261227"
V2_RUN = "hunl-p368-range-dcfr-v2-20261227-r2"
# The migrated objects have different generations from the original training bucket.
P368_URI = v1.ROOT + "hunl-p296-plus72-batch-20261201"
P368_OBJECTS = {
    "continuation.json": dict(generation="1798564165368490", bytes=111824),
    "P368.json": dict(generation="1798564165606482", bytes=7064),
    "P368.pkl": dict(generation="1798564164902424", bytes=1233680),
}
# The original loader only recognises the original Specialist profile name.
LEGACY_LOADER_SHA256 = "02234dedc5be9d0f231339853f3dc253d7c09facd289b074458386b504ade41f"
FROZEN = {
    "range_v2_slumbot_policy.py": "675582c2c2c9e43d5db6a8a86999c3ccfbb40a6c9d2c42ee6620dc26bbd1078e",
    "sweep_slumbot_policy.py": "93ae0a76e14c4e5e03e153350ea3b468a3e582b5343b7f36b3975b576b1e5f28",
    "sweep_slumbot_preflight.py": "b8b2ad77b4bc2055b35ccbe2823c5354ad4817249b97a0bdd8fe0a83d80642f2",
    "sweep_slumbot_config.py": "4be67b3961f54ce52b73cca0f6cdd904bdf84a4dc0c1d3f304140c68a0503928",
    **{name: v1.N4D_SLUMBOT_FILES[name] for name in
       ("sweep_slumbot.py", "sweep_slumbot_memory.py", "combined_affinity.py")},
    "range_v2_model.py": "e9697c4e3825c498ac92ba0131620bbba6354e88d2822f27e1a4a7bdc96ed1af",
    "offline_preflop.py": "c3209bca54a2b32d2cb16a9fdd96b86e787d8531471ef3e31033f9784a893391",
    "offline_preflop_evaluate.py": "a9d3692d6742dfeb6ace87d9635a8bb9181b5b196fdc2c48cb3accf6b1e026f5",
    "offline_continuation.py": "da65bd4072562c2f2d79d45931da91c9ee7aa88d84da09ce01c08f35cca72dcb",
}
# Each recovered predictor is self-contained apart from the shared v1 network.
# Never mix predictors or stage archived gameplay logs.
MODELS = {
    GENERAL: ("general.npz", "1798470738047069", 591770,
              "5d253af1ca188925763dd4867a536126411971ebd283a441b5e504a9668daa13"),
    SPECIALIST: ("private.npz", "1798470741608981", 592912,
                 "885dda672c3b8368f5f2ee7f00f96d61d2feb15f38f3f2e697808ab3ebf699c5"),
}
MODELS.update({extension: MODELS[parent] for extension, parent in EXTENSIONS.items()})


def pins(study):
    if study == v3.PROFILE:
        return {**pins(GENERAL), "v3.npz": v3.model_pin(os.environ["HUNL_V3_MODEL_PIN"])}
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
    if study == v3.PROFILE:
        return v3.match_design(design(GENERAL), pins(study)["v3.npz"])
    parent = EXTENSIONS.get(study, study)
    specialist = parent == SPECIALIST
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
    if study in EXTENSIONS:
        agent = "specialist" if specialist else "general"
        result.update(historical_pooling=True, reference_slumbot_run=RUNS[parent],
            historical_hands=HANDS, cumulative_hands=2*HANDS,
            interpretation=f"Primary result on 8,000 fresh {agent} hands. Pool only with the original {agent} match for a descriptive 16,000-hand result.")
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
