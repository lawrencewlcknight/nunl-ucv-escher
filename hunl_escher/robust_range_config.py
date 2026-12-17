"""Frozen standard-library contract for the opponent-range Slumbot A/B study."""
from __future__ import annotations

import hashlib
from pathlib import Path

EXPERIMENT = 'hunl_p368_robust_range_slumbot_ab4000_v1'
ARMS = ('candidate', 'control')
WORKERS = 2
SOLVER_THREADS = 12
TOTAL_HANDS = 4000
HANDS_PER_WORKER = 2000
BLOCK_SIZE = 20
ACTION_SEED = 36817101
ASSIGNMENT_SEED = 20261217
TEMPERATURE = 1.5
SMOOTHING = .02
DECISION_SOFT_LIMIT_SECONDS = 60.
DECISION_LIMIT_SECONDS = 75.
STARTUP_SECONDS = 600.
REQUEST_TIMEOUT_SECONDS = 180.
TASK_MAX_SECONDS = 16 * 3600
PUBLICATION_RESERVE_SECONDS = 900
PREFLIGHT_MAX_SECONDS = 900
BENCHMARK_SECONDS = TASK_MAX_SECONDS - PUBLICATION_RESERVE_SECONDS
MACHINE_TYPE = 'c4-standard-24'
MACHINE_VCPUS = 24
CPU_MILLI = 24000
MEMORY_MIB = 84000
CPU_AFFINITY_MODE = 'disjoint_12_vcpu_per_worker'
BASELINE_COMMIT = 'a868001a1125c1aab3ac017376a0adb31324bebc'

# Pin the shared current solver and live interface, not an historical archive
# predating the shared backend hooks. New experiment files are archive-bound.
SOURCE_HASHES = {
    'hunl_escher/parallel_search.py': '665361e0d1845771d3e6e4ce8fa0e412581c54fd68b473510b26eee244efbfd1',
    'hunl_escher/parallel_range_search.py': 'd711591de78c54c8544818020088813f95c2d4b691a355cb0e59216d79a06b8a',
    'hunl_escher/parallel_kernel.cpp': '7ff98ec2bc1b87feb620906f2a721f5b1050e790c4ed3d0cf1ad7128294ae6fe',
    'hunl_escher/advanced_search.py': '87a9f6da148a20cd350160944d7b18ce9e8a74468b168d35750172d79586579e',
    'hunl_escher/range_search.py': '6498153102c7f6d5aa25b537ed4d60c29babdf05c8cb0543acef40888e85c380',
    'hunl_escher/modicum.py': '427c5ab41bb287ecaa534afd62f0001b23f98572c41daf1941b9a719c81e7598',
    'hunl_escher/search_cfr.py': 'e1dfefa16a291e5ec770a2c4ea4c8ac00d9564aa4ed404fd9b19ba3e52ca7247',
    'hunl_escher/slumbot_search_policy.py': '9ad57cc57b10fc5e56a2a9ddfc56cad01dd9481efdfb0f9534bd4c1d2494e934',
    'hunl_escher/persistent_range_search.py': '6c84cb282be823be1ac236af1c53f1643227fa78d8bcf282212307e35ee04b6e',
    'hunl_escher/game.py': '24ca9ecce1968000ff1b7f12b97ce321a0cc43ad09c914c1ab95f9c6e12e758b',
    'hunl_escher/features.py': '820d7b9275d4df22c034b5a21c4862e8ab7b9c94eee7aed9ce2a8064c5d73e5f',
    'hunl_escher/checkpointing.py': 'fcfad9ab1c84023a3182db138932c30f2dff243e011ef1a7e0e534eaa8cc22eb',
    'hunl_escher/advanced_slumbot.py': '6564a3e42311035903fba78d9370ff015fedc256842d8b9f145859f4a30fb41c',
    'hunl_escher/play.py': '27a086dbd0cb994411e2b51940ad31d49de448cad380bd7db1a13350f880afd3',
    'hunl_escher/api.py': 'd11e02bff5415e4ea290649e8846f5c5a06a028cef4bfcad0e56f4f5cd86754d',
    'hunl_escher/remote.py': '1ea924d7dc7c7f21f66f0de0b60e86d4eff6d4b9a13e77494b9a6707655fb087',
    'hunl_escher/compiled_slumbot.py': 'e2ce9318bbde89bbcdac6b7e07b1e0d3ec77c45bfe49f3ccea8cff78a2936442',
}


def search_configuration():
    """Both arms use one-card turn updates and the same current compiled solver."""
    return dict(seed=20261216, max_decision_seconds=60., early_search_enabled=False,
        early_iterations=32768, early_buckets=128, early_rollouts=3, early_min_updates=16,
        early_prior_updates=64, early_max_mixture=.8, early_min_opponent_coverage=.5,
        range_floor=1e-6, policy_cache_size=100000, max_nodes_per_iteration=100000,
        late_iterations=65536, late_min_iterations=64, turn_min_iterations=512,
        late_average_delay=16, late_max_raises=2, late_max_nodes=2147483647,
        late_prior_iterations=64, late_max_mixture=1., late_min_board_samples=48,
        turn_min_updates_per_board=4, river_certificate_tolerance_bb=.01,
        solver_threads=SOLVER_THREADS, batch_size=1, max_memory_bytes=16 * 1024 ** 3)


def worker_targets(total=TOTAL_HANDS):
    if type(total) is not int or total <= 0 or total % (WORKERS * BLOCK_SIZE):
        raise ValueError('Sample must contain balanced whole blocks for both workers')
    return (total // WORKERS,) * WORKERS


def verify_sources(root=None):
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    actual = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCE_HASHES}
    changed = [name for name, expected in SOURCE_HASHES.items() if actual[name] != expected]
    if changed:
        raise ValueError('Pinned range-study solver source changed: ' + ', '.join(changed))
    return dict(status='VERIFIED', baseline_commit=BASELINE_COMMIT, hashes=actual,
        interpretation='Current shared source; kernel and solver unchanged between arms. '
                       'This is not an exact replay of an historical machine configuration.')


def experiment_design():
    return dict(experiment=EXPERIMENT, baseline_commit=BASELINE_COMMIT,
        source_hashes=dict(SOURCE_HASHES), arms=list(ARMS),
        policy_variant='compiled_turn_river_search_opponent_range_ab',
        candidate_policy='RobustRangeSearchPolicy', control_policy='ParallelSearchPolicy',
        search_config=search_configuration(),
        candidate_opponent_model=dict(temperature=TEMPERATURE, uniform_smoothing=SMOOTHING,
            formula='0.98 * normalized(p ** (2/3)) + 0.02 / legal_actions',
            parameters_frozen=True, calibrated_optimum=False),
        control_opponent_model=dict(temperature=1., uniform_smoothing=1e-6),
        own_committed_likelihoods='unchanged and unsmoothed', blockers='exact',
        opponent_action_model='log1p_raise_increment_over_public_pot_v1',
        off_menu_likelihood_model='transform full legal policy rows before existing neighboring-raise interpolation',
        public_history_model='exact native bet amounts; no action rounding',
        private_slumbot_session=True, anonymous_session=True,
        workers=WORKERS, concurrent_hands=WORKERS, session_count=WORKERS,
        native_threads_per_worker=SOLVER_THREADS, torch_threads=1, blas_threads=1,
        machine=MACHINE_TYPE, machine_vcpus=MACHINE_VCPUS,
        cpu_affinity_mode=CPU_AFFINITY_MODE, total_native_threads=WORKERS * SOLVER_THREADS,
        pilot_hands=0, total_hand_cap=TOTAL_HANDS, confirmation_hands=TOTAL_HANDS,
        hands_per_worker=list(worker_targets()), hands_per_arm=TOTAL_HANDS // 2,
        block_size=BLOCK_SIZE, assignment_seed=ASSIGNMENT_SEED,
        worker_seeds=[ACTION_SEED + i for i in range(WORKERS)],
        assignment='Within each session, preassigned shuffled blocks of 20 contain 10 hands per arm; arm reserved before new_hand and retained through settlement',
        primary_metric='candidate_minus_control_raw_bb100',
        interval_unit='randomized balanced block within session; no paired server deals',
        alpha=.05, fixed_sample=True, exploratory=True, historical_results_pooled=False,
        missing_data_note='All completed hands contribute to raw scores; incomplete blocks and unresolved hands are identified. Interrupted studies are descriptive.',
        decision_soft_limit_seconds=DECISION_SOFT_LIMIT_SECONDS,
        decision_limit_seconds=DECISION_LIMIT_SECONDS,
        decision_time_limit_policy='60s including inference/search/finalization, committed P368 fallback; independent 75s watchdog rejects unsent late actions and stops all sessions',
        max_concurrent_http_requests=1, minimum_request_interval_seconds=.5,
        request_timeout_seconds=REQUEST_TIMEOUT_SECONDS, automatic_retries=0,
        no_cross_hand_model_learning=True, task_max_seconds=TASK_MAX_SECONDS,
        interpretation='One fixed opponent-range correction against a contemporaneous control. No guaranteed strength improvement or exploitability bound; absolute scores also reported.')
