"""Frozen combined plus balanced-flop agent and resource contract; preparation needs stdlib only."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .sweep_isolation_cloud import policy_configurations

EXPERIMENT = "hunl_p368_combined_balanced_flop_slumbot_4000_v1"
REFERENCE_RUN = "hunl-p368-sweep-isolation-20261218"
REFERENCE_STATUS = "PREPARED_NOT_MEASURED"
REFERENCE_COMMIT = "6f48886"
TESTED_SOURCE_ARCHIVE_SHA256 = "f590962f3aa6b3f6b71ab0db4fdbf89bf8027851b995a82401a7e470ab8f69c9"
REFERENCE_PREFLIGHT_SHA256 = None
REFERENCE_PREFLIGHT_URI = None
HISTORICAL_REFERENCE_RUN = "hunl-p368-combined-search-20261218"
HISTORICAL_PREFLIGHT_SHA256 = "8b930f38256a27137b975671ffab9091fabc2b568cce04244a47479b85d4855c"
HISTORICAL_PREFLIGHT_URI = "gs://praxis-citron-391817-fhp-escher-results/hunl/" + HISTORICAL_REFERENCE_RUN + "/engineering_preflight.json"
# Historical combined late-street rates only. The new composition is not yet measured.
REFERENCE_POSITION_RATES = {
    "turn_unpaired": 7.242587864245971,
    "turn_connected": 7.26866028320194,
    "turn_paired": 7.3120059286083565,
    "river": 1933.5362554625308,
}
THROUGHPUT_GATE_ENABLED = False
WORKERS = 4
SOLVER_THREADS = 12
ROLLOUT_WORKERS = 10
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
# Fixed from the prepared revision-2 head-to-head source at commit 6f48886.
# Verification compares against these literals; it never blesses current files dynamically.
TESTED_SOURCE_HASHES = {
    "advanced_search.py": "87a9f6da148a20cd350160944d7b18ce9e8a74468b168d35750172d79586579e",
    "advanced_slumbot.py": "6564a3e42311035903fba78d9370ff015fedc256842d8b9f145859f4a30fb41c",
    "api.py": "d11e02bff5415e4ea290649e8846f5c5a06a028cef4bfcad0e56f4f5cd86754d",
    "balanced_flop_admission.py": "886f795530161db40b71945e8cd655b93ad495466b60cd813d559a0e7d09cc10",
    "balanced_flop_buckets.py": "0f8d9c44e396de874d508ba6dbe8224d26ed5391b60b2691aa9b9c2288f3454b",
    "balanced_flop_cloud.py": "d6fd63f4bcac958c99e4d3c1ebee5f3ee8424d2586e5666d7e8467a43e255002",
    "balanced_flop_rollouts.py": "acae369cc7738ff92c6bb23ea264c288012f9d659672a1e54d4eae4792ff132f",
    "balanced_flop_search.py": "b1ded9bd3a97eaa7f69c153b599ec3b9dad73d4c173bdc4da14cca756fb50341",
    "balanced_flop_validation.py": "d3cc23ae4032e374fcad5d55437816b3039245e63fb466d4ccde74d3e786757e",
    "checkpointing.py": "fcfad9ab1c84023a3182db138932c30f2dff243e011ef1a7e0e534eaa8cc22eb",
    "combined_affinity.py": "4544087547fd53843ef5aa7c261ee21c80efc01d2a3e07dcdcf2fd1df4881508",
    "combined_balanced_flop_search.py": "963f45f23899186a47f37554919fbd1ce310524d84b8021c83f554987d9ad681",
    "combined_kernel.cpp": "84c3d97b9703641e0d42ed9fef25abf96ae22d624f3ad4edd4253f3bfbc89cb2",
    "combined_range_search.py": "7685a8131f4354d85cf066ef58d82c1b12a47c5710b2422b13be28e3c8fa2a40",
    "combined_search.py": "2ae8c111a750ca4892a5ccea85aee97766ee22c6d7e1b21a683c1a60f4694abb",
    "combined_search_cloud.py": "76819b27b5299d7b81c0679cf6f16242f1b12d7a218c2369e507eb5deed005ed",
    "combined_search_evaluate.py": "3cff020d9ce827d509e3efb51bd57e65199ca5474a087b6f17ec1bc3b103547c",
    "combined_search_preflight.py": "9f5d5226037af2674de61b24bf8e370b1216e77189f5a178230051f91d513387",
    "data/preflop_equity_v1.json": "460df22fe919ba899d98229b17a53ea0cc12694feed6ed2c6f83dfbaaef94e2b",
    "features.py": "820d7b9275d4df22c034b5a21c4862e8ab7b9c94eee7aed9ce2a8064c5d73e5f",
    "flop_kernel.cpp": "9f4d2a32377b1197679285cbd06bc7f509c476d7808137c5007a574767b4598d",
    "flop_rollouts.py": "814e6e27762e5c66e8afe1237bc3fa4abc70c59a02e7e19af1c497ae9bc5aa9d",
    "flop_search.py": "5bfb137ea0c60f2f74c68104bd3e62fd0c55fbbce00aca041d9edb287457da0d",
    "flop_search_cloud.py": "a3523e1b3a8e6da7822037630afcee44803cf5ee39ab0d363678e693230ed391",
    "flop_solver.py": "33401c20ec0d1a7df148867f19b12aa360361318a1f519e6bdea62a8337b38d2",
    "game.py": "24ca9ecce1968000ff1b7f12b97ce321a0cc43ad09c914c1ab95f9c6e12e758b",
    "legacy_strategic_features.py": "ee4ad6d48ec6158c5d243856c366c35cea8709144b2bebb2c68db08b915284b1",
    "modicum.py": "427c5ab41bb287ecaa534afd62f0001b23f98572c41daf1941b9a719c81e7598",
    "offline.py": "80d04de286caf5d99cfb6eb8da4c0c4556c5b2901853e1fbe9171afff983eb2e",
    "parallel_kernel.cpp": "7ff98ec2bc1b87feb620906f2a721f5b1050e790c4ed3d0cf1ad7128294ae6fe",
    "parallel_range_search.py": "d711591de78c54c8544818020088813f95c2d4b691a355cb0e59216d79a06b8a",
    "parallel_search.py": "d7f9e3e9329387861516309a351fda394a545d2daa928581efa7d966fd6682c7",
    "parallel_search_cloud.py": "9dc29d766e29eefa57050a9278f9f924d8892393eb24a020c2aa445188202318",
    "persistent_range_search.py": "6c84cb282be823be1ac236af1c53f1643227fa78d8bcf282212307e35ee04b6e",
    "play.py": "27a086dbd0cb994411e2b51940ad31d49de448cad380bd7db1a13350f880afd3",
    "preflop_equity.py": "4495aaed05513bf0a6e78e71113a6a4bd7fa3e500d9f256b2cb01aa1dbfd69e7",
    "range_search.py": "c76a3eecf3d1a76d621ac68fbe51fa0bfcca549c74a158cbd5344305104db988",
    "remote.py": "1ea924d7dc7c7f21f66f0de0b60e86d4eff6d4b9a13e77494b9a6707655fb087",
    "river_sweep_preflight.py": "7635a01c849477b47e4f062b0bfa8224fe0642087e784df82b71511dc2d2276b",
    "river_sweep_range_search.py": "b3632aa1ce6b30cf4b89d2277f8fbbd868f0f7c6e640306b7b010e17da95b412",
    "river_sweep_search.py": "b2c721d07cf10d7e0042160d90f3849d2d1116a677d21ba871d5a92ee359f637",
    "search_cfr.py": "e1dfefa16a291e5ec770a2c4ea4c8ac00d9564aa4ed404fd9b19ba3e52ca7247",
    "slumbot_search_policy.py": "9ad57cc57b10fc5e56a2a9ddfc56cad01dd9481efdfb0f9534bd4c1d2494e934",
    "strategic_features.py": "19af78dd39570d91d72f54e3bc98c97750d4ca30c90319992c7d16d62e7bf48e",
    "sweep_isolation_cloud.py": "63e78d0050ce76bb08e5a1f65978c0639caa468a512b91c95a9a57ce0e1a5b32",
    "sweep_isolation_evaluate.py": "7bf167aedebc86c938649dcee8a06941533630f7048de976f7a61914d3ed29eb",
    "v4_strategic_features.py": "f0e47e7aa3afc183720842bd537d990c12800603ebb048990bfb6a1884020eeb"
}


def search_configuration():
    """Exact candidate config of the amended prepared head-to-head experiment."""
    return dict(policy_configurations(threads=SOLVER_THREADS)["balanced_flop"])


def verify_tested_sources(package=None):
    package = Path(__file__).parent if package is None else Path(package)
    actual = {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
              for name in TESTED_SOURCE_HASHES}
    changed = [name for name, expected in TESTED_SOURCE_HASHES.items()
               if actual[name] != expected]
    if changed:
        raise ValueError("Reference combined balanced-flop source changed: " + ", ".join(changed))
    return dict(status="VERIFIED", reference_run=REFERENCE_RUN, reference_status=REFERENCE_STATUS, reference_commit=REFERENCE_COMMIT,
        reference_source_archive_sha256=TESTED_SOURCE_ARCHIVE_SHA256,
        reference_engineering_preflight_sha256=REFERENCE_PREFLIGHT_SHA256,
        implementation_sha256=actual)


def experiment_design():
    return dict(experiment=EXPERIMENT, policy_variant="combined_late_search_plus_balanced_flop",
        policy_class="CombinedBalancedFlopPolicy", solver_class="CombinedRangeSearch",
        reference_run=REFERENCE_RUN, reference_status=REFERENCE_STATUS, reference_commit=REFERENCE_COMMIT,
        reference_source_archive_sha256=TESTED_SOURCE_ARCHIVE_SHA256,
        reference_engineering_preflight_sha256=REFERENCE_PREFLIGHT_SHA256,
        reference_engineering_preflight_uri=REFERENCE_PREFLIGHT_URI,
        tested_source_sha256=dict(TESTED_SOURCE_HASHES), search_config=search_configuration(),
        reference_prepared_layout=dict(workers=2, threads=12, machine="c4-standard-24"),
        reference_playing_strength_measured=False,
        candidate_change="Add the exact prepared CombinedBalancedFlopPolicy; keep the original combined Slumbot benchmark protocol",
        parallel_rollout_workers_per_session=ROLLOUT_WORKERS,
        rollout_cpu_allocation="Ten single-threaded rollout children inherit their session's 12-vCPU set; flop rollout and late native solving are sequential, not extra CPU allocations",
        flop_continuation_model="Four bilateral choices: P368 plus fold-, call- and raise-biased continuations; not nested combined turn/river search",
        flop_admission="Established consequential-branch support, effective sample size and strategy-stability checks; conservative P368 fallback",
        workers=WORKERS, concurrent_hands=WORKERS, session_count=WORKERS,
        native_threads_per_worker=SOLVER_THREADS, torch_threads=1, blas_threads=1,
        machine=MACHINE_TYPE, machine_vcpus=MACHINE_VCPUS,
        cpu_milli=CPU_MILLI, memory_mib=MEMORY_MIB,
        cpu_affinity_mode=CPU_AFFINITY_MODE, total_native_threads=WORKERS * SOLVER_THREADS,
        cpu_allocation_note="Four disjoint topology-aware 12-vCPU sets preserve the prepared reference allocation per decision; available SMT siblings stay together",
        hardware_equivalence_verified=False,
        compute_comparability_note="Identical solver sources and per-decision settings; four-way fixed-position throughput and balanced-flop support are measured before play; any historical late-street rate comparison is reporting only, not admission",
        reference_position_update_rates=dict(REFERENCE_POSITION_RATES),
        historical_rate_reference_run=HISTORICAL_REFERENCE_RUN,
        historical_rate_reference_preflight_sha256=HISTORICAL_PREFLIGHT_SHA256,
        historical_rate_reference_scope="Late-street combined solver only; no balanced-flop rate or strength measurement exists for this composition",
        throughput_gate_enabled=THROUGHPUT_GATE_ENABLED,
        reference_rate_comparison="diagnostic_only",
        resource_utilization_note="Dedicated CPU capacity is not a guarantee of 100% utilization. Record useful complete sweeps, process CPU/wall, worker activity and throughput; do not silently oversubscribe or change the solver",
        worker_seeds=[ACTION_SEED + i for i in range(WORKERS)],
        worker_seed_scope="Distinct action-sampling streams; reference search seed remains 20261223",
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
        interpretation="Absolute private Slumbot benchmark of the prepared combined-plus-balanced-flop candidate; historical comparisons are unpaired and opponent-version-unverified, not a causal improvement or exploitability estimate")
