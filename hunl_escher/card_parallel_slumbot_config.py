"""Pinned card-parallel P368 benchmark contract; standard-library-only preparation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath

from .combined_search_cloud import policy_configurations

EXPERIMENT = "hunl_p368_card_parallel_slumbot_4000_v1"
REFERENCE_RUN = "hunl-p368-combined-slumbot-20261218-r2"
WORKERS = 3
SOLVER_THREADS = 16
CARD_WORKERS = 4
MACHINE_TYPE = "c4-standard-48"
MACHINE_VCPUS = 48
CPU_MILLI = 48000
MEMORY_MIB = 180000
CPU_AFFINITY_MODE = "disjoint_16_vcpu_per_worker"
TOTAL_HANDS = 4000
ACTION_SEED = 36819101
DECISION_SOFT_LIMIT_SECONDS = 60.
DECISION_LIMIT_SECONDS = 75.
STARTUP_SECONDS = 600.
REQUEST_TIMEOUT_SECONDS = 180.
SETUP_MAX_SECONDS = 3 * 3600
PREFLIGHT_MAX_SECONDS = 3600.
BENCHMARK_SECONDS = 24 * 3600
PUBLICATION_RESERVE_SECONDS = 3600
TASK_MAX_SECONDS = SETUP_MAX_SECONDS + BENCHMARK_SECONDS + PUBLICATION_RESERVE_SECONDS
THROUGHPUT_GATE_ENABLED = False
FIXED_TURN_MIXTURE = .875
FIXED_RIVER_MIXTURE = 1.
SOURCE_MANIFEST_NAME = "source_integrity.json"
# Literal identities of the existing frozen runtime dependencies. New experiment
# files are separately bound by the immutable archive's source-integrity manifest.
TESTED_SOURCE_HASHES = {
    "advanced_search.py": "87a9f6da148a20cd350160944d7b18ce9e8a74468b168d35750172d79586579e",
    "advanced_slumbot.py": "6564a3e42311035903fba78d9370ff015fedc256842d8b9f145859f4a30fb41c",
    "api.py": "d11e02bff5415e4ea290649e8846f5c5a06a028cef4bfcad0e56f4f5cd86754d",
    "checkpointing.py": "fcfad9ab1c84023a3182db138932c30f2dff243e011ef1a7e0e534eaa8cc22eb",
    "combined_affinity.py": "4544087547fd53843ef5aa7c261ee21c80efc01d2a3e07dcdcf2fd1df4881508",
    "combined_kernel.cpp": "84c3d97b9703641e0d42ed9fef25abf96ae22d624f3ad4edd4253f3bfbc89cb2",
    "combined_range_search.py": "7685a8131f4354d85cf066ef58d82c1b12a47c5710b2422b13be28e3c8fa2a40",
    "combined_search.py": "2ae8c111a750ca4892a5ccea85aee97766ee22c6d7e1b21a683c1a60f4694abb",
    "combined_search_cloud.py": "76819b27b5299d7b81c0679cf6f16242f1b12d7a218c2369e507eb5deed005ed",
    "combined_search_evaluate.py": "3cff020d9ce827d509e3efb51bd57e65199ca5474a087b6f17ec1bc3b103547c",
    "combined_search_preflight.py": "9f5d5226037af2674de61b24bf8e370b1216e77189f5a178230051f91d513387",
    "combined_slumbot.py": "87ed48402b96463d6b43685ce66a995eb63b4ed9f1900f0f7f7dbc0f371956c9",
    "combined_slumbot_cloud.py": "79972cdfabdccb6f388793fe21d71130470fb79bb7da1bb4a578310191d49913",
    "combined_slumbot_config.py": "5a96eeae0bb90f368e11b041c52dd229a58eb97b14a4d95f5f7cd4924e91c797",
    "combined_slumbot_policy.py": "234efd2d4241147425c1d1afd27dcdb108d344a3f941337a91f663db77cf698b",
    "combined_slumbot_preflight.py": "03fb2bb047ca222765087a0f215e9c524b86d077f33ca6f9bf1684117887606a",
    "compiled_slumbot.py": "e2ce9318bbde89bbcdac6b7e07b1e0d3ec77c45bfe49f3ccea8cff78a2936442",
    "features.py": "820d7b9275d4df22c034b5a21c4862e8ab7b9c94eee7aed9ce2a8064c5d73e5f",
    "game.py": "24ca9ecce1968000ff1b7f12b97ce321a0cc43ad09c914c1ab95f9c6e12e758b",
    "modicum.py": "427c5ab41bb287ecaa534afd62f0001b23f98572c41daf1941b9a719c81e7598",
    "parallel_kernel.cpp": "7ff98ec2bc1b87feb620906f2a721f5b1050e790c4ed3d0cf1ad7128294ae6fe",
    "parallel_range_search.py": "d711591de78c54c8544818020088813f95c2d4b691a355cb0e59216d79a06b8a",
    "parallel_search.py": "d7f9e3e9329387861516309a351fda394a545d2daa928581efa7d966fd6682c7",
    "parallel_search_cloud.py": "9dc29d766e29eefa57050a9278f9f924d8892393eb24a020c2aa445188202318",
    "parallel_slumbot.py": "a7c09626b478bb211718d5e8369a5d23bd921e9de805daea4808e6558878d0c4",
    "persistent_range_search.py": "6c84cb282be823be1ac236af1c53f1643227fa78d8bcf282212307e35ee04b6e",
    "play.py": "27a086dbd0cb994411e2b51940ad31d49de448cad380bd7db1a13350f880afd3",
    "range_search.py": "c76a3eecf3d1a76d621ac68fbe51fa0bfcca549c74a158cbd5344305104db988",
    "remote.py": "1ea924d7dc7c7f21f66f0de0b60e86d4eff6d4b9a13e77494b9a6707655fb087",
    "river_sweep_preflight.py": "7635a01c849477b47e4f062b0bfa8224fe0642087e784df82b71511dc2d2276b",
    "river_sweep_range_search.py": "b3632aa1ce6b30cf4b89d2277f8fbbd868f0f7c6e640306b7b010e17da95b412",
    "river_sweep_search.py": "b2c721d07cf10d7e0042160d90f3849d2d1116a677d21ba871d5a92ee359f637",
    "search_cfr.py": "e1dfefa16a291e5ec770a2c4ea4c8ac00d9564aa4ed404fd9b19ba3e52ca7247",
    "slumbot_search_policy.py": "9ad57cc57b10fc5e56a2a9ddfc56cad01dd9481efdfb0f9534bd4c1d2494e934"
}


def search_configuration(threads=SOLVER_THREADS):
    if threads not in (12, 16):
        raise ValueError("Card-parallel scaling allows only 12 or 16 native threads")
    return dict(policy_configurations(threads=12)["combined"], solver_threads=threads,
                card_workers=CARD_WORKERS, fixed_turn_mixture=FIXED_TURN_MIXTURE,
                fixed_river_mixture=FIXED_RIVER_MIXTURE)


def verify_tested_sources(package=None):
    package = Path(__file__).parent if package is None else Path(package)
    actual = {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
              for name in TESTED_SOURCE_HASHES}
    changed = [name for name, expected in TESTED_SOURCE_HASHES.items() if actual[name] != expected]
    if changed:
        raise ValueError("Frozen card-parallel dependency changed: " + ", ".join(changed))
    return dict(status="VERIFIED", reference_run=REFERENCE_RUN,
                scope="unchanged frozen dependencies, including normalized-reference verification fix",
                implementation_sha256=actual)


def verify_source_integrity(repository=None):
    repository = Path(__file__).resolve().parents[1] if repository is None else Path(repository)
    manifest_path = repository / SOURCE_MANIFEST_NAME
    if manifest_path.is_symlink():
        raise ValueError("Source manifest must not be a symbolic link")
    manifest = json.loads(manifest_path.read_text())
    hashes = manifest.get("files", {})
    if manifest.get("schema") != "hunl-runtime-source-integrity-v1" or not hashes:
        raise ValueError("Missing or invalid archived source manifest")
    actual = {}
    for name, expected in hashes.items():
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or name == SOURCE_MANIFEST_NAME
                or not isinstance(expected, str) or len(expected) != 64):
            raise ValueError("Invalid archived source manifest entry")
        source = repository / name
        if not source.is_file() or any(p.is_symlink() for p in (source, *source.parents)
                                       if p == repository or repository in p.parents):
            raise ValueError("Missing or unsafe archived runtime file: " + name)
        actual[name] = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual[name] != expected:
            raise ValueError("Archived runtime source changed: " + name)
    return dict(status="VERIFIED", manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                verified_file_count=len(actual), implementation_sha256=actual)


def experiment_design():
    return dict(experiment=EXPERIMENT, policy_variant="card_parallel_combined_turn_river_search",
        policy_class="CardParallelSearchPolicy", solver_class="CardParallelRangeSearch",
        reference_run=REFERENCE_RUN, tested_source_sha256=dict(TESTED_SOURCE_HASHES),
        new_source_integrity="All archived runtime files verified against source_integrity.json; full archive digest pinned by launcher/bootstrap",
        search_config=search_configuration(), workers=WORKERS, concurrent_hands=WORKERS,
        session_count=WORKERS, native_threads_per_worker=SOLVER_THREADS, card_workers=CARD_WORKERS,
        total_native_threads=WORKERS * SOLVER_THREADS, torch_threads=1, blas_threads=1,
        machine=MACHINE_TYPE, machine_vcpus=MACHINE_VCPUS, cpu_milli=CPU_MILLI,
        memory_mib=MEMORY_MIB, cpu_affinity_mode=CPU_AFFINITY_MODE,
        cpu_allocation_note="Three disjoint topology-aware 16-vCPU sets; four concurrent river cards share each worker's fixed native thread budget, not extra CPUs",
        fixed_turn_mixture=FIXED_TURN_MIXTURE, fixed_river_mixture=FIXED_RIVER_MIXTURE,
        mixture_scope="Fixed weights for accepted supported search candidates; existing conservative P368 fallback retained",
        preflop_and_flop_policy="Frozen P368 unchanged",
        card_parallelism="Freeze an update's strategies, evaluate river cards concurrently with independent scratch buffers, reduce in original card order and commit complete 48-card sweeps only",
        preflight_design=dict(threads=[12,16], concurrent_positions=3, decision_seconds=60,
            order="AB/BA", identical_positions_and_ranges=True, live_slumbot_hands=0,
            statistical_scope="Engineering scaling only; fixed 3x16 layout is never selected or tuned from observed results"),
        throughput_gate_enabled=False, reference_rate_comparison="diagnostic_only",
        native_verification_required=True,
        correctness_gate="Fixed-work numerical equivalence, ordered reductions and deadline cancellation; failed or incomplete updates must not change the played strategy",
        resource_utilization_note="Report complete sweeps, CPU/wall, latency, peak memory and fallback; allocated threads do not imply full physical-core utilization",
        worker_seeds=[ACTION_SEED+i for i in range(WORKERS)],
        worker_seed_scope="Distinct action streams; frozen search seed retained",
        private_slumbot_session=True, anonymous_session=True,
        pilot_hands=0, confirmation_hands=TOTAL_HANDS, total_hand_cap=TOTAL_HANDS,
        assignment="Dynamic global hand reservations; every completed hand is main study; unresolved hands are not replaced",
        decision_soft_limit_seconds=DECISION_SOFT_LIMIT_SECONDS,
        decision_limit_seconds=DECISION_LIMIT_SECONDS,
        decision_finish_reserve_seconds=DECISION_LIMIT_SECONDS-DECISION_SOFT_LIMIT_SECONDS,
        decision_time_limit_policy="60s inclusive cooperative search/finalization with P368 fallback; independent 75s watchdog stops play and rejects unsent late actions",
        decision_timing_scope="All algorithm attempts including errors/unresolved hands, excluding HTTP/report I/O",
        completed_decision_timing_scope="Algorithm decisions from completed hands only",
        search_diagnostics_scope="All attempted decisions; peak/byte gauges use maxima",
        completed_search_diagnostics_scope="Counter increments from completed hands; cumulative gauges separate",
        max_concurrent_http_requests=1, minimum_request_interval_seconds=.5,
        request_timeout_seconds=REQUEST_TIMEOUT_SECONDS, automatic_retries=0,
        timing_percentiles="Exact mean/median/extrema and linear p95/p99; censored attempts separate",
        opponent_action_model="log1p_raise_increment_over_public_pot_v1",
        opponent_range_model="Frozen P368 with established off-menu raise likelihood interpolation",
        off_menu_likelihood_model="Neighboring legal raises; log1p(raise increment / pot) interpolation; endpoint clamp",
        public_history_model="Exact native bets; no action rounding in state",
        parallel_session_note="Three private anonymous sessions share a serialized paced HTTP transport; provider failure stops all sessions",
        interpretation="Absolute private Slumbot benchmark with fixed deployment mixture. Offline scaling isolates thread allocation; comparison with earlier Slumbot runs uses different deals and changed mixture, so is not a causal estimate of card parallelism alone")
