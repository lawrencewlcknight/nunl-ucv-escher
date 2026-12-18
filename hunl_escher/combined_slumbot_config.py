"""Frozen combined-search agent and resource contract; preparation needs stdlib only."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .combined_search_cloud import policy_configurations

EXPERIMENT = "hunl_p368_combined_search_slumbot_4000_v2"
REFERENCE_RUN = "hunl-p368-combined-search-20261218"
TESTED_SOURCE_ARCHIVE_SHA256 = "25ea0c98602ac0cfe4a615a9c353c143d398602bdc05459512604b57c290adc6"
REFERENCE_PREFLIGHT_SHA256 = "8b930f38256a27137b975671ffab9091fabc2b568cce04244a47479b85d4855c"
REFERENCE_PREFLIGHT_URI = "gs://praxis-citron-391817-fhp-escher-results/hunl/" + REFERENCE_RUN + "/engineering_preflight.json"
# Measured candidate means from the reference's qualified concurrent 2x12 layout.
REFERENCE_POSITION_RATES = {
    "turn_unpaired": 7.242587864245971,
    "turn_connected": 7.26866028320194,
    "turn_paired": 7.3120059286083565,
    "river": 1933.5362554625308,
}
THROUGHPUT_GATE_ENABLED = False
WORKERS = 4
SOLVER_THREADS = 12
MACHINE_TYPE = "c4-standard-48"
MACHINE_VCPUS = 48
CPU_MILLI = 48000
MEMORY_MIB = 180000
CPU_AFFINITY_MODE = "disjoint_12_vcpu_per_worker"
TOTAL_HANDS = 4000
ACTION_SEED = 36818101
DECISION_SOFT_LIMIT_SECONDS = 60.
DECISION_LIMIT_SECONDS = 75.
STARTUP_SECONDS = 600.
REQUEST_TIMEOUT_SECONDS = 180.
SETUP_MAX_SECONDS = 3 * 3600
PREFLIGHT_MAX_SECONDS = 1200.
BENCHMARK_SECONDS = 18 * 3600
TASK_MAX_SECONDS = 21 * 3600
PUBLICATION_RESERVE_SECONDS = 900
# Extracted from the archived reference, not recomputed expectations at runtime.
TESTED_SOURCE_HASHES = {
    "combined_search.py": "2ae8c111a750ca4892a5ccea85aee97766ee22c6d7e1b21a683c1a60f4694abb",
    "combined_range_search.py": "57ed6593089f892eb014c68365d05339bc9c058dcc717a9acb7d54299baa02ff",
    "combined_kernel.cpp": "71c867c4a1d492d4aa4f699804313eab5f45b93a22aa61159f41fe1a6895fd4a",
    "combined_search_cloud.py": "76819b27b5299d7b81c0679cf6f16242f1b12d7a218c2369e507eb5deed005ed",
    "combined_search_preflight.py": "9f5d5226037af2674de61b24bf8e370b1216e77189f5a178230051f91d513387",
    "combined_search_evaluate.py": "3cff020d9ce827d509e3efb51bd57e65199ca5474a087b6f17ec1bc3b103547c",
    "combined_affinity.py": "4544087547fd53843ef5aa7c261ee21c80efc01d2a3e07dcdcf2fd1df4881508",
    "river_sweep_search.py": "b2c721d07cf10d7e0042160d90f3849d2d1116a677d21ba871d5a92ee359f637",
    "river_sweep_range_search.py": "b3632aa1ce6b30cf4b89d2277f8fbbd868f0f7c6e640306b7b010e17da95b412",
    "river_sweep_preflight.py": "7635a01c849477b47e4f062b0bfa8224fe0642087e784df82b71511dc2d2276b",
    "parallel_search_cloud.py": "9dc29d766e29eefa57050a9278f9f924d8892393eb24a020c2aa445188202318",
    "parallel_search.py": "d7f9e3e9329387861516309a351fda394a545d2daa928581efa7d966fd6682c7",
    "parallel_range_search.py": "d711591de78c54c8544818020088813f95c2d4b691a355cb0e59216d79a06b8a",
    "parallel_kernel.cpp": "7ff98ec2bc1b87feb620906f2a721f5b1050e790c4ed3d0cf1ad7128294ae6fe",
    "advanced_search.py": "87a9f6da148a20cd350160944d7b18ce9e8a74468b168d35750172d79586579e",
    "range_search.py": "c76a3eecf3d1a76d621ac68fbe51fa0bfcca549c74a158cbd5344305104db988",
    "modicum.py": "427c5ab41bb287ecaa534afd62f0001b23f98572c41daf1941b9a719c81e7598",
    "search_cfr.py": "e1dfefa16a291e5ec770a2c4ea4c8ac00d9564aa4ed404fd9b19ba3e52ca7247",
    "slumbot_search_policy.py": "9ad57cc57b10fc5e56a2a9ddfc56cad01dd9481efdfb0f9534bd4c1d2494e934",
    "persistent_range_search.py": "6c84cb282be823be1ac236af1c53f1643227fa78d8bcf282212307e35ee04b6e",
    "game.py": "24ca9ecce1968000ff1b7f12b97ce321a0cc43ad09c914c1ab95f9c6e12e758b",
    "features.py": "820d7b9275d4df22c034b5a21c4862e8ab7b9c94eee7aed9ce2a8064c5d73e5f",
    "checkpointing.py": "fcfad9ab1c84023a3182db138932c30f2dff243e011ef1a7e0e534eaa8cc22eb",
    "advanced_slumbot.py": "6564a3e42311035903fba78d9370ff015fedc256842d8b9f145859f4a30fb41c",
    "play.py": "27a086dbd0cb994411e2b51940ad31d49de448cad380bd7db1a13350f880afd3",
    "api.py": "d11e02bff5415e4ea290649e8846f5c5a06a028cef4bfcad0e56f4f5cd86754d",
    "remote.py": "1ea924d7dc7c7f21f66f0de0b60e86d4eff6d4b9a13e77494b9a6707655fb087"
}


def search_configuration():
    """The actually selected reference uses 12 threads, not the default eight."""
    return dict(policy_configurations(threads=SOLVER_THREADS)["combined"])


def verify_tested_sources(package=None):
    package = Path(__file__).parent if package is None else Path(package)
    actual = {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
              for name in TESTED_SOURCE_HASHES}
    changed = [name for name, expected in TESTED_SOURCE_HASHES.items()
               if actual[name] != expected]
    if changed:
        raise ValueError("Reference combined-search source changed: " + ", ".join(changed))
    return dict(status="VERIFIED", reference_run=REFERENCE_RUN,
        reference_source_archive_sha256=TESTED_SOURCE_ARCHIVE_SHA256,
        reference_engineering_preflight_sha256=REFERENCE_PREFLIGHT_SHA256,
        implementation_sha256=actual)


def experiment_design():
    return dict(experiment=EXPERIMENT, policy_variant="reference_combined_turn_river_search",
        policy_class="CombinedSearchPolicy", solver_class="CombinedRangeSearch",
        reference_run=REFERENCE_RUN,
        reference_source_archive_sha256=TESTED_SOURCE_ARCHIVE_SHA256,
        reference_engineering_preflight_sha256=REFERENCE_PREFLIGHT_SHA256,
        reference_engineering_preflight_uri=REFERENCE_PREFLIGHT_URI,
        tested_source_sha256=dict(TESTED_SOURCE_HASHES), search_config=search_configuration(),
        reference_selected_layout=dict(workers=2, threads=12, machine="c4-standard-24"),
        workers=WORKERS, concurrent_hands=WORKERS, session_count=WORKERS,
        native_threads_per_worker=SOLVER_THREADS, torch_threads=1, blas_threads=1,
        machine=MACHINE_TYPE, machine_vcpus=MACHINE_VCPUS,
        cpu_milli=CPU_MILLI, memory_mib=MEMORY_MIB,
        cpu_affinity_mode=CPU_AFFINITY_MODE, total_native_threads=WORKERS * SOLVER_THREADS,
        cpu_allocation_note="Four disjoint topology-aware 12-vCPU sets preserve the qualified reference allocation per decision; available SMT siblings stay together",
        hardware_equivalence_verified=False,
        compute_comparability_note="Identical solver sources and per-decision settings; four-way fixed-position throughput is measured and compared with the historical reference for reporting only, not admission",
        reference_position_update_rates=dict(REFERENCE_POSITION_RATES),
        throughput_gate_enabled=THROUGHPUT_GATE_ENABLED,
        reference_rate_comparison="diagnostic_only",
        resource_utilization_note="Dedicated CPU capacity is not a guarantee of 100% utilization. Record useful complete sweeps, process CPU/wall, worker activity and throughput; do not silently oversubscribe or change the solver",
        worker_seeds=[ACTION_SEED + i for i in range(WORKERS)],
        worker_seed_scope="Distinct action-sampling streams; reference search seed remains 20261222",
        private_slumbot_session=True, anonymous_session=True,
        pilot_hands=0, confirmation_hands=TOTAL_HANDS, total_hand_cap=TOTAL_HANDS,
        assignment="Dynamic global hand reservations; each free session receives the next unused ordinal; no fixed session quota and no replacement of unresolved hands",
        decision_soft_limit_seconds=DECISION_SOFT_LIMIT_SECONDS,
        decision_limit_seconds=DECISION_LIMIT_SECONDS,
        decision_finish_reserve_seconds=DECISION_LIMIT_SECONDS - DECISION_SOFT_LIMIT_SECONDS,
        decision_time_limit_policy="60s cooperative search/finalization deadline with committed P368 fallback; independent 75s watchdog rejects unsent late actions and stops play",
        decision_timing_scope="All algorithm decision attempts including errors and unresolved hands; excludes HTTP/report I/O",
        completed_decision_timing_scope="Algorithm decisions from completed hands only",
        search_diagnostics_scope="All attempted decisions; peak/byte gauges use maxima",
        completed_search_diagnostics_scope="Counter increments from completed hands; cumulative gauges separate",
        max_concurrent_http_requests=1, minimum_request_interval_seconds=.5,
        request_timeout_seconds=REQUEST_TIMEOUT_SECONDS, automatic_retries=0,
        timing_percentiles="Exact median/extrema and linear p95/p99; censored attempts reported separately",
        opponent_action_model="log1p_raise_increment_over_public_pot_v1",
        opponent_range_model="Frozen P368 with the reference's off-menu raise likelihood interpolation",
        off_menu_likelihood_model="Neighboring legal raises; log1p(raise increment / pot) interpolation; endpoint clamp",
        public_history_model="Exact native bets; no action rounding in game state",
        parallel_session_note="Four private anonymous sessions share one paced serialized HTTP transport; provider failures stop all sessions",
        interpretation="Absolute private Slumbot benchmark of the frozen reference combined agent; historical comparisons are unpaired and opponent-version-unverified, not a causal improvement or exploitability estimate")
