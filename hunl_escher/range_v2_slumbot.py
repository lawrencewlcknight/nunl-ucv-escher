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
GENERAL_FINAL = "slumbot-v2-general-4k"
SPECIALIST_FINAL = "slumbot-v2-specialist-4k"
ORIGINAL_PAIR = (GENERAL, SPECIALIST)
FINAL_PAIR = (GENERAL_FINAL, SPECIALIST_FINAL)
# Always resolve directly to the original policy, even for the third sample.
EXTENSIONS = {GENERAL_EXTENSION: GENERAL, SPECIALIST_EXTENSION: SPECIALIST,
              GENERAL_FINAL: GENERAL, SPECIALIST_FINAL: SPECIALIST}
SECOND_SAMPLE = {GENERAL_FINAL: GENERAL_EXTENSION, SPECIALIST_FINAL: SPECIALIST_EXTENSION}
RUNS = {
    GENERAL: "hunl-p368-range-dcfr-v2-general-slumbot-20261229",
    SPECIALIST: "hunl-p368-range-dcfr-v2-specialist-slumbot-20261229",
    GENERAL_EXTENSION: "hunl-p368-range-dcfr-v2-general-slumbot-8k-20261230",
    SPECIALIST_EXTENSION: "hunl-p368-range-dcfr-v2-specialist-slumbot-8k-20261230",
    GENERAL_FINAL: "hunl-p368-range-dcfr-v2-general-slumbot-4k-20261231",
    SPECIALIST_FINAL: "hunl-p368-range-dcfr-v2-specialist-slumbot-4k-20261231",
}
SEEDS = {GENERAL: 36829101, SPECIALIST: 36829201, GENERAL_EXTENSION: 36830101,
         SPECIALIST_EXTENSION: 36830201, GENERAL_FINAL: 36831201, SPECIALIST_FINAL: 36831301}
# The live coordinator and spawned workers receive the qualified checkpoint
# together. Legacy v2 launchers never enumerate v3 as a standalone profile.
if os.environ.get("HUNL_RANGE_DCFR_SLUMBOT") == v3.PROFILE:
    RUNS[v3.PROFILE] = v3.MATCH
    SEEDS[v3.PROFILE] = v3.SEED
HANDS = 8000
FINAL_HANDS = 4000
# Hash each original launch.json evaluation_design using canonical JSON.
ORIGINAL_DESIGN_SHA256 = {
    GENERAL: "20257d4de7b3a5a7e76cbf077dbcf15033ce141624838eb1e4d236c563bc1d46",
    SPECIALIST: "2477218a15b560517e1cf08b6e36d6b408a18d6bad05907f2f0a50c84dd00f8e",
}
# Each completed sample contributes its own report and hand results.
# These files stay separate from all policy inputs.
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
SECOND_HISTORY = {
    GENERAL_EXTENSION: {
        "report.json": dict(uri=v1.ROOT + RUNS[GENERAL_EXTENSION] + "/benchmark/report.json",
            generation="1798721855142096", size=668554,
            sha256="51b5f3e9f14ba39f48023a9bd0e4e605b5970a63d11457ba55ef5ced4116d9f4"),
        "hand_results.jsonl": dict(uri=v1.ROOT + RUNS[GENERAL_EXTENSION] + "/benchmark/hand_results.jsonl",
            generation="1798721856645706", size=37638485,
            sha256="e10d29b382f2f787619d1aabe723f4caa468e1f378e84cb4995982fe4316e433"),
    },
    SPECIALIST_EXTENSION: {
        "report.json": dict(uri=v1.ROOT + RUNS[SPECIALIST_EXTENSION] + "/benchmark/report.json",
            generation="1798726624332874", size=659581,
            sha256="1542d06f2fe853d9165ecebad2218147bfef231b9d73bc4b2eb1bb4a51a30de9"),
        "hand_results.jsonl": dict(uri=v1.ROOT + RUNS[SPECIALIST_EXTENSION] + "/benchmark/hand_results.jsonl",
            generation="1798726626455572", size=37623815,
            sha256="b3f09f393860372eab56e8e7320d27386240b7ba85c94dcd8cfc2e7d652fc5b3"),
    },
}


def prior_samples(study):
    """Map local filename prefixes to independent historical matches in play order."""
    samples = {"": EXTENSIONS[study]}
    if study in FINAL_PAIR:
        samples["second_"] = SECOND_SAMPLE[study]
    return samples


def history_files(study):
    return {prefix + name: pin for prefix, sample in prior_samples(study).items()
            for name, pin in (HISTORY if sample in ORIGINAL_PAIR else SECOND_HISTORY)[sample].items()}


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
# Final jobs package the exact adapter used before v3 added a new policy path.
V2_ADAPTER_SHA256 = "8a1efe9324e580ab0dbea6e77cba375913dd906aca638883ddc4d2e7e3a72134"
FINAL_FROZEN = {**FROZEN, "sweep_slumbot_policy.py": V2_ADAPTER_SHA256}
if os.environ.get("HUNL_RANGE_DCFR_SLUMBOT") in FINAL_PAIR:
    FROZEN = FINAL_FROZEN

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
    agent = "specialist" if specialist else "general"
    if study in FINAL_PAIR:
        result.update(confirmation_hands=FINAL_HANDS, total_hand_cap=FINAL_HANDS,
            historical_pooling=True, reference_slumbot_run=RUNS[parent],
            reference_slumbot_extension=RUNS[SECOND_SAMPLE[study]],
            historical_hands=2*HANDS, cumulative_hands=2*HANDS+FINAL_HANDS,
            interpretation=f"Report 4,000 fresh {agent} hands separately. Pool only the three {agent} samples for a descriptive 20,000-hand result.")
    elif study in EXTENSIONS:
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
