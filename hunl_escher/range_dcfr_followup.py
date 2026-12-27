"""Frozen inputs and design for the P368 range/DCFR follow-ups (stdlib only)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .benchmark_sources import benchmark_profile
from .full_root_cloud import policy_configurations

REFERENCE = "hunl-p368-range-dcfr-search-20261222"
ROOT = "gs://praxis-citron-391817-fhp-escher-results/hunl/"
N4D_EXTENSION = "slumbot-n4d-8k"
RUNS = {"extension": "hunl-p368-range-dcfr-extension-20261226",
        "slumbot": "hunl-p368-range-dcfr-slumbot-20261226",
        "slumbot-c4": "hunl-p368-range-dcfr-slumbot-c4-20261226",
        N4D_EXTENSION: "hunl-p368-range-dcfr-slumbot-n4d-8k-20261227"}
ORIGINAL_PAIRS = 1200
TARGET_PAIRS = 4000
FRESH_PAIRS = TARGET_PAIRS - ORIGINAL_PAIRS
SLUMBOT_HANDS = 4000
N4D_FRESH_HANDS = 8000
SLUMBOT_MACHINE = "n4d-custom-48-32768"
SLUMBOT_MEMORY_MIB = 28672
ACTION_SEED = 36826101
SLUMBOT_PROFILES = {
    "slumbot": dict(machine=SLUMBOT_MACHINE, memory_mib=SLUMBOT_MEMORY_MIB, hands=SLUMBOT_HANDS,
                    physical_memory_gib=32, action_seed=ACTION_SEED),
    "slumbot-c4": dict(machine="c4-highcpu-48", memory_mib=90000, hands=SLUMBOT_HANDS,
                       physical_memory_gib=96, action_seed=36827201),
}
SLUMBOT_PROFILES[N4D_EXTENSION] = dict(SLUMBOT_PROFILES["slumbot"],
                                       hands=N4D_FRESH_HANDS, action_seed=36827301)
# Keep the original N4D match separate from both the C4 replication and
# the Combined-vs-Slumbot cohorts. Only these two analytical objects are staged.
N4D_HISTORY = {
    "report.json": dict(uri=ROOT + RUNS["slumbot"] + "/benchmark/report.json",
        generation="1798348360128964", size=423993,
        sha256="6f0d215e38b94971721bd75e121d1b8b2a84c401b6d000cadc535011254f4a39"),
    "hand_results.jsonl": dict(uri=ROOT + RUNS["slumbot"] + "/benchmark/hand_results.jsonl",
        generation="1798348361246486", size=18068602,
        sha256="46eef7ea267428c67d1b1441fc36787bd3c51fe7c3c528e1393d5d15eb9079d7"),
}
# Independent of the 26 shared solver and model pins below. These files are
# from the actual N4D private match and include its interrupted-hand handling.
N4D_SLUMBOT_FILES = {
    "combined_affinity.py": "4544087547fd53843ef5aa7c261ee21c80efc01d2a3e07dcdcf2fd1df4881508",
    "sweep_slumbot.py": "1c1a4d182236e09fb941acd75b995c31383dcbc112dbf577a3ce17930489d548",
    "sweep_slumbot_policy.py": "4e43f32cef74aab7038160f98b2443b0ff07f238108229d017dc9121722a5843",
    "sweep_slumbot_preflight.py": "db89856fd2e519fdbd5d861ffb6d29f9a76c31b29713ede2247a74000f73259d",
    "sweep_slumbot_memory.py": "df818fd63b1fe05cf7292bde22653a341d6c6838b016ea12e0da3b913dffbc70",
}
WEIGHT = .875
SEARCH_SEED = 20270104
SOURCE_FILES = {
    "model.npz": ("artifacts/model.npz", "1798049212143618", 215059,
                  "e3d7d3dec93f1b88f0f6dbf79a46cf562481d10081ec3d16dfd933f8cd26bba2"),
    "report.json": ("report.json", "1798114597935559", 3075,
                    "9ed6f1060342682e9068a242ca83183122cde998fb978570e5b155ebc62971e0"),
    "main.jsonl": ("main.jsonl", "1798114599957735", 12851349,
                   "1e5eafa78bf160d3355ece186a5e114fd2e8644fe670553b8f0e73088ca53c9b"),
}

# From the completed study's source_verification.json. The older Slumbot
# archive overlay predates the discounted kernel and must never be used here.
FROZEN = {
    "range_dcfr_search.py": "5bef9e1902cb8d4616d888f3bec67f6dbe456b1d39a77f0f39d41d617b1324bd",
    "range_dcfr_model.py": "24c35d201731ca937cabbdaf566f3ef7ae3f044505b1fbf475c0155dd5a5a835",
    "rebel_belief.py": "3dae6c412d8468beb067ead94e5e138c1bc42dbf3da9898e8ec02f0b4c2f64c0",
    "combined_search.py": "2ae8c111a750ca4892a5ccea85aee97766ee22c6d7e1b21a683c1a60f4694abb",
    "combined_range_search.py": "7685a8131f4354d85cf066ef58d82c1b12a47c5710b2422b13be28e3c8fa2a40",
    "combined_kernel.cpp": "ffaa8d00d6194ad75e4c6c5272cca8cb53f1f3d258c817677302031075cab17e",
    "combined_search_evaluate.py": "b6ea4ad40ac47e76b6b5931453b93964de31efeebaee70a2229a86c17cf49a76",
    "throughput_search_evaluate.py": "77cff172e5ae3f607fd6a7f38d5b63858c32448fbff165affdb7980662547822",
    "river_sweep_search.py": "b2c721d07cf10d7e0042160d90f3849d2d1116a677d21ba871d5a92ee359f637",
    "river_sweep_range_search.py": "b3632aa1ce6b30cf4b89d2277f8fbbd868f0f7c6e640306b7b010e17da95b412",
    "parallel_search.py": "d7f9e3e9329387861516309a351fda394a545d2daa928581efa7d966fd6682c7",
    "parallel_range_search.py": "d711591de78c54c8544818020088813f95c2d4b691a355cb0e59216d79a06b8a",
    "parallel_kernel.cpp": "7ff98ec2bc1b87feb620906f2a721f5b1050e790c4ed3d0cf1ad7128294ae6fe",
    "advanced_search.py": "87a9f6da148a20cd350160944d7b18ce9e8a74468b168d35750172d79586579e",
    "range_search.py": "c76a3eecf3d1a76d621ac68fbe51fa0bfcca549c74a158cbd5344305104db988",
    "modicum.py": "427c5ab41bb287ecaa534afd62f0001b23f98572c41daf1941b9a719c81e7598",
    "sweep_weight_evaluate.py": "f24bca548abbe6ef463794cf320b9e27824a4eaa4d41e8acd6ba270be744298a",
    "slumbot_search_policy.py": "9ad57cc57b10fc5e56a2a9ddfc56cad01dd9481efdfb0f9534bd4c1d2494e934",
    "game.py": "24ca9ecce1968000ff1b7f12b97ce321a0cc43ad09c914c1ab95f9c6e12e758b",
    "features.py": "820d7b9275d4df22c034b5a21c4862e8ab7b9c94eee7aed9ce2a8064c5d73e5f",
    "checkpointing.py": "fcfad9ab1c84023a3182db138932c30f2dff243e011ef1a7e0e534eaa8cc22eb",
    "advanced_slumbot.py": "6564a3e42311035903fba78d9370ff015fedc256842d8b9f145859f4a30fb41c",
    "play.py": "27a086dbd0cb994411e2b51940ad31d49de448cad380bd7db1a13350f880afd3",
    "api.py": "d11e02bff5415e4ea290649e8846f5c5a06a028cef4bfcad0e56f4f5cd86754d",
    "remote.py": "1ea924d7dc7c7f21f66f0de0b60e86d4eff6d4b9a13e77494b9a6707655fb087",
    "evaluation_stats.py": "c1667b8bb4cb974a028f1ed531d1136730853cb120b118a21153f7afe7bfe53f"
}


def verify_sources(package=None):
    package = Path(package) if package else Path(__file__).parent
    for name, digest in FROZEN.items():
        path = package / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Range/DCFR reference source mismatch: " + name)
    return dict(status="VERIFIED", reference_run=REFERENCE, implementation_sha256=dict(FROZEN))


def pins(study):
    if study not in RUNS:
        raise ValueError("Unknown range/DCFR study")
    return {name: dict(uri=ROOT + REFERENCE + "/" + key, generation=generation, size=size, sha256=digest)
            for name, (key, generation, size, digest) in SOURCE_FILES.items()
            if name != "main.jsonl" or study == "extension"}


def validate_file(path):
    path = Path(path)
    _, _, size, digest = SOURCE_FILES[path.name]
    if (path.is_symlink() or path.stat().st_size != size
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
        raise ValueError("Range/DCFR input checksum or size mismatch: " + path.name)


def download_inputs(study, output_uri, directory):
    from .parallel_search_cloud import storage
    if output_uri != ROOT + RUNS[study]:
        raise ValueError("Unexpected range/DCFR destination")
    directory = Path(directory)
    for name in pins(study):
        path = directory / name
        storage("cp", output_uri + "/inputs/range-dcfr/" + name, path)
        validate_file(path)
    return verify_reference(directory)


def verify_reference(directory):
    validate_file(directory / "report.json")
    report = json.loads((directory / "report.json").read_text())
    if (report["status"] != "COMPLETE" or report["workers_stopped"] is not True
            or report["completed_pairs"] != ORIGINAL_PAIRS
            or not report["solver_gate"]["passed"] or not report["model_gate"]["passed"]
            or report["model_gate"]["weight"] != WEIGHT):
        raise ValueError("Reference study did not qualify this candidate")
    load_predictor(directory / "model.npz")
    return report


def load_predictor(path):
    from .range_dcfr_model import Predictor
    validate_file(path)
    predictor = Predictor.load(path)
    if predictor.weight != WEIGHT or not predictor.supported:
        raise ValueError("Invalid saved opponent model calibration")
    return predictor


def search_configuration():
    return dict(policy_configurations(threads=12)["combined"], seed=SEARCH_SEED)


def design(study):
    external = study in SLUMBOT_PROFILES
    result = dict(experiment="hunl_p368_range_dcfr_" + study.replace("-", "_") + "_v1",
        reference_run=REFERENCE, candidate="RangeDCFRPolicy",
        policy_sha256=benchmark_profile(368)["policy_sha256"], training=False,
        model_inputs=pins(study), opponent_model_weight=WEIGHT,
        opponent_model_scope="Supported on-menu opponent actions on turn and river",
        off_menu="Original P368 raise interpolation with exact chip history",
        unsupported_model="P368", early="Frozen P368 preflop and flop",
        turn_solver_class="DiscountedTurn", dcfr=[1.5, 0, 2], delay=16,
        min_sweeps=64, cards_per_sweep=48, deployment="N/(N+64)",
        river="Combined CFR+", decision_seconds=60, watchdog_seconds=75,
        search_config=search_configuration(), native_threads_per_worker=12,
        workers=4 if external else 2, pilot_hands=0, automatic_retries=0)
    if external:
        profile = SLUMBOT_PROFILES[study]
        first_seed = profile["action_seed"]
        result.update(variant="range_dcfr", private_slumbot_session=True, anonymous_session=True,
            throughput_optimizations=True, river_card_parallelism=False, historical_combined_pooling=False,
            policy_class="RangeDCFRPolicy", solver_class="DiscountedTurn",
            control="Slumbot", machine=profile["machine"], machine_vcpus=48, cpu_milli=48000,
            memory_mib=profile["memory_mib"], total_native_threads=48, session_count=4,
            worker_seeds=list(range(first_seed, first_seed+4)), total_hand_cap=profile["hands"],
            confirmation_hands=profile["hands"], decision_soft_limit_seconds=60,
            decision_limit_seconds=75, request_timeout_seconds=180,
            max_concurrent_http_requests=1, minimum_request_interval_seconds=.5,
            historical_pooling=False, throughput_gate_enabled=False,
            interpretation="Independent private benchmark. The range model learned from Combined, not Slumbot.")
        if study == N4D_EXTENSION:
            result.update(historical_pooling=True, reference_slumbot_run=RUNS["slumbot"],
                historical_hands=SLUMBOT_HANDS, cumulative_hands=SLUMBOT_HANDS + profile["hands"],
                interpretation="Primary result on fresh N4D hands. Descriptive pooled result with the original N4D match only.")
    else:
        result.update(control="CombinedSearchPolicy", deal_seed=SEARCH_SEED+3,
            previous_pairs=ORIGINAL_PAIRS, first_pair_id=ORIGINAL_PAIRS,
            last_pair_id=TARGET_PAIRS-1, fresh_pairs=FRESH_PAIRS, target_pairs=TARGET_PAIRS,
            fresh_hands=FRESH_PAIRS*2, cumulative_hands=TARGET_PAIRS*2,
            interval_unit="seat-swapped pair", primary="fresh pairs",
            interpretation="Report the original and fresh results separately. The pooled estimate is descriptive because the extension followed the original result.")
    return result
