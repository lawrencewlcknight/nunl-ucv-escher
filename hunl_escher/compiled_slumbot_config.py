"""Pinned, standard-library-only contract for the tested compiled P368 agent."""
from __future__ import annotations

import hashlib
from pathlib import Path

from .parallel_search_cloud import policy_configurations

EXPERIMENT = 'hunl_p368_compiled_parallel_slumbot_4000_v2'
WORKERS = 3
SOLVER_THREADS = 16
MACHINE_TYPE = 'c4-standard-24'
MACHINE_VCPUS = 24
CPU_MILLI = MACHINE_VCPUS * 1000
MEMORY_MIB = 84000
CPU_AFFINITY_MODE = 'shared_24_vcpu_pool'
TOTAL_HANDS = 4000
ACTION_SEED = 36816101
DECISION_SOFT_LIMIT_SECONDS = 60.
DECISION_LIMIT_SECONDS = 75.
STARTUP_SECONDS = 600.
REQUEST_TIMEOUT_SECONDS = 180.
BENCHMARK_SECONDS = 24 * 3600
TASK_MAX_SECONDS = 26 * 3600
PUBLICATION_RESERVE_SECONDS = 900
REFERENCE_RUN = 'hunl-p368-parallel-advanced-search-20261216'
TESTED_SOURCE_ARCHIVE_SHA256 = 'c8288eb77f76813f9a03fdb4f12c3ae147be58ea540625d915043d931fe9271f'
# Extracted from the source archive of the completed reference experiment.
# Do not silently turn this benchmark into an assessment of a newer solver.
TESTED_SOURCE_HASHES = {
    'parallel_search_cloud.py': '9dc29d766e29eefa57050a9278f9f924d8892393eb24a020c2aa445188202318',
    'parallel_search.py': 'f64e5252c05c408baf0ffbb063793b53b97bbc66c33cca3b70c88f1ca68d2df8',
    'parallel_range_search.py': 'd711591de78c54c8544818020088813f95c2d4b691a355cb0e59216d79a06b8a',
    'parallel_kernel.cpp': '7ff98ec2bc1b87feb620906f2a721f5b1050e790c4ed3d0cf1ad7128294ae6fe',
    'advanced_search.py': 'e68e7f11ea5d1f6f1a494fc906fb7acb3c38a4afff4a192cce22fe1aea8b0e3f',
    'range_search.py': '6498153102c7f6d5aa25b537ed4d60c29babdf05c8cb0543acef40888e85c380',
    'modicum.py': '427c5ab41bb287ecaa534afd62f0001b23f98572c41daf1941b9a719c81e7598',
    'search_cfr.py': 'e1dfefa16a291e5ec770a2c4ea4c8ac00d9564aa4ed404fd9b19ba3e52ca7247',
    'slumbot_search_policy.py': '9ad57cc57b10fc5e56a2a9ddfc56cad01dd9481efdfb0f9534bd4c1d2494e934',
    'persistent_range_search.py': '6c84cb282be823be1ac236af1c53f1643227fa78d8bcf282212307e35ee04b6e',
    'game.py': '24ca9ecce1968000ff1b7f12b97ce321a0cc43ad09c914c1ab95f9c6e12e758b',
    'features.py': '820d7b9275d4df22c034b5a21c4862e8ab7b9c94eee7aed9ce2a8064c5d73e5f',
    'checkpointing.py': 'fcfad9ab1c84023a3182db138932c30f2dff243e011ef1a7e0e534eaa8cc22eb',
    'advanced_slumbot.py': '6564a3e42311035903fba78d9370ff015fedc256842d8b9f145859f4a30fb41c',
    'play.py': '27a086dbd0cb994411e2b51940ad31d49de448cad380bd7db1a13350f880afd3',
    'api.py': 'd11e02bff5415e4ea290649e8846f5c5a06a028cef4bfcad0e56f4f5cd86754d',
    'remote.py': '1ea924d7dc7c7f21f66f0de0b60e86d4eff6d4b9a13e77494b9a6707655fb087',
}


def search_configuration():
    """Original 65,536-round policy, not the new throughput candidate/control."""
    return dict(policy_configurations()['parallel'])


def worker_targets(total=TOTAL_HANDS):
    if type(total) is not int or total < WORKERS:
        raise ValueError('Total hands must be an integer at least equal to workers')
    quotient, remainder = divmod(total, WORKERS)
    return tuple(quotient + int(index < remainder) for index in range(WORKERS))


def verify_tested_sources(package=None):
    package = Path(__file__).parent if package is None else Path(package)
    actual = {name: hashlib.sha256((package / name).read_bytes()).hexdigest()
              for name in TESTED_SOURCE_HASHES}
    changed = [name for name, expected in TESTED_SOURCE_HASHES.items() if actual[name] != expected]
    if changed:
        raise ValueError('Tested compiled-search source changed: ' + ', '.join(changed))
    return dict(status='VERIFIED', reference_run=REFERENCE_RUN,
        reference_source_archive_sha256=TESTED_SOURCE_ARCHIVE_SHA256,
        implementation_sha256=actual)


def experiment_design():
    return dict(experiment=EXPERIMENT, policy_variant='tested_compiled_parallel_turn_river_search',
        policy_class='ParallelSearchPolicy', reference_run=REFERENCE_RUN,
        reference_source_archive_sha256=TESTED_SOURCE_ARCHIVE_SHA256,
        tested_source_sha256=dict(TESTED_SOURCE_HASHES), search_config=search_configuration(),
        private_slumbot_session=True, anonymous_session=True,
        workers=WORKERS, concurrent_hands=WORKERS, session_count=WORKERS,
        native_threads_per_worker=SOLVER_THREADS, torch_threads=1, blas_threads=1,
        machine=MACHINE_TYPE, machine_vcpus=MACHINE_VCPUS,
        cpu_milli=CPU_MILLI, memory_mib=MEMORY_MIB,
        cpu_affinity_mode=CPU_AFFINITY_MODE,
        total_native_threads=WORKERS * SOLVER_THREADS,
        cpu_allocation_note='All three processes share the same 24-vCPU affinity set; 16 native software threads per process are retained, without dedicated CPUs per session',
        hardware_equivalence_verified=False,
        compute_comparability_note='Solver sources and settings match the tested reference; shared CPU contention may change completed search work and strategies within the 60-second deadline',
        worker_seeds=[ACTION_SEED + i for i in range(WORKERS)],
        worker_seed_scope='distinct action-sampling streams; tested search seed remains 20261216',
        pilot_hands=0, confirmation_hands=TOTAL_HANDS, total_hand_cap=TOTAL_HANDS,
        hands_per_worker=list(worker_targets()),
        assignment='fixed disjoint contiguous hand ordinals; quotas 1334/1333/1333; no replacements',
        decision_soft_limit_seconds=DECISION_SOFT_LIMIT_SECONDS,
        decision_limit_seconds=DECISION_LIMIT_SECONDS,
        decision_finish_reserve_seconds=DECISION_LIMIT_SECONDS - DECISION_SOFT_LIMIT_SECONDS,
        decision_time_limit_policy='60s cooperative search/finalization deadline with committed P368 fallback; independent 75s watchdog rejects unsent late actions and stops the experiment',
        decision_timing_scope='all algorithm decision attempts including errors and unresolved hands; excludes HTTP/report I/O',
        completed_decision_timing_scope='algorithm decisions from completed hands only',
        search_diagnostics_scope='all attempted decisions; peak/byte gauges use maxima',
        completed_search_diagnostics_scope='counter increments from completed hands; cumulative gauges are separate',
        max_concurrent_http_requests=1, minimum_request_interval_seconds=.5,
        request_timeout_seconds=REQUEST_TIMEOUT_SECONDS, automatic_retries=0,
        timing_percentiles='linear quantiles of measured decisions; censored attempts reported separately',
        opponent_action_model='log1p_raise_increment_over_public_pot_v1',
        opponent_range_model='frozen P368 with explicit off-menu raise likelihood interpolation',
        off_menu_likelihood_model='neighboring legal raises; log1p(raise increment / pot) interpolation; endpoint clamp',
        public_history_model='exact native bets; no action rounding in game state',
        parallel_session_note='Three anonymous sessions share one paced HTTP transport; provider failures stop all sessions',
        interpretation='Absolute private Slumbot benchmark of the tested compiled P368 solver. Historical scores are unpaired and opponent-version-unverified; this is not an exploitability estimate or a causal search-improvement test.')
