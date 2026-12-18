"""The new benchmark changes the candidate, not the established protocol."""
from dataclasses import asdict
from pathlib import Path

import pytest

from hunl_escher import combined_flop_slumbot_config as config
from hunl_escher import combined_slumbot_config as previous
from hunl_escher.combined_balanced_flop_search import CombinedBalancedFlopConfig
from hunl_escher.sweep_isolation_evaluate import default_configurations


def test_exact_prepared_candidate_and_protocol_retained():
    candidate = config.search_configuration()
    assert candidate == default_configurations(threads=12)["balanced_flop"]
    assert candidate == asdict(CombinedBalancedFlopConfig(**candidate))
    assert candidate["seed"] == 20261223
    assert candidate["parallel_rollout_workers"] == 10
    assert candidate["batch_size"] == 48 and candidate["turn_min_iterations"] == 64
    for name in ("WORKERS", "SOLVER_THREADS", "MACHINE_TYPE", "MACHINE_VCPUS",
                 "CPU_MILLI", "MEMORY_MIB", "CPU_AFFINITY_MODE", "TOTAL_HANDS",
                 "ACTION_SEED", "DECISION_SOFT_LIMIT_SECONDS", "DECISION_LIMIT_SECONDS",
                 "STARTUP_SECONDS", "REQUEST_TIMEOUT_SECONDS", "SETUP_MAX_SECONDS",
                 "PREFLIGHT_MAX_SECONDS", "BENCHMARK_SECONDS", "TASK_MAX_SECONDS",
                 "PUBLICATION_RESERVE_SECONDS", "THROUGHPUT_GATE_ENABLED"):
        assert getattr(config, name) == getattr(previous, name), name


def test_reference_is_prepared_not_evidence_of_playing_strength():
    design = config.experiment_design()
    assert design["policy_class"] == "CombinedBalancedFlopPolicy"
    assert design["reference_status"] == "PREPARED_NOT_MEASURED"
    assert not design["reference_playing_strength_measured"]
    assert design["reference_engineering_preflight_sha256"] is None
    assert design["historical_rate_reference_run"] == previous.REFERENCE_RUN
    assert design["historical_rate_reference_preflight_sha256"] == previous.REFERENCE_PREFLIGHT_SHA256
    assert design["reference_rate_comparison"] == "diagnostic_only"
    assert not design["throughput_gate_enabled"]
    assert "not nested combined" in design["flop_continuation_model"]
    assert design["parallel_rollout_workers_per_session"] == 10
    assert "12-vCPU" in design["rollout_cpu_allocation"]
    assert design["pilot_hands"] == 0 and design["total_hand_cap"] == 4000
    assert design["private_slumbot_session"] and design["anonymous_session"]
    assert design["max_concurrent_http_requests"] == 1
    assert design["minimum_request_interval_seconds"] == .5
    assert design["automatic_retries"] == 0


def test_candidate_pins_include_both_solvers_and_belief_commit_boundary():
    required = {"combined_balanced_flop_search.py", "combined_range_search.py", "combined_kernel.cpp",
                "balanced_flop_search.py", "balanced_flop_rollouts.py", "balanced_flop_admission.py",
                "balanced_flop_buckets.py", "flop_solver.py", "flop_kernel.cpp", "flop_rollouts.py",
                "slumbot_search_policy.py", "modicum.py", "game.py", "features.py"}
    assert required <= config.TESTED_SOURCE_HASHES.keys()
    verification = config.verify_tested_sources()
    assert verification["status"] == "VERIFIED"
    assert verification["reference_status"] == "PREPARED_NOT_MEASURED"
    assert config.TESTED_SOURCE_ARCHIVE_SHA256 == "f590962f3aa6b3f6b71ab0db4fdbf89bf8027851b995a82401a7e470ab8f69c9"


def test_reference_core_tampering_is_rejected(tmp_path):
    package = Path(config.__file__).parent
    for name in config.TESTED_SOURCE_HASHES:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes((package / name).read_bytes())
    path = tmp_path / "balanced_flop_admission.py"
    path.write_bytes(path.read_bytes() + b"\n# altered support checks\n")
    with pytest.raises(ValueError, match="balanced_flop_admission.py"):
        config.verify_tested_sources(tmp_path)


def test_old_historical_pins_are_not_rewritten():
    assert previous.REFERENCE_RUN == "hunl-p368-combined-search-20261218"
    assert previous.TESTED_SOURCE_HASHES["combined_kernel.cpp"] == "71c867c4a1d492d4aa4f699804313eab5f45b93a22aa61159f41fe1a6895fd4a"
    assert config.TESTED_SOURCE_HASHES["combined_kernel.cpp"] != previous.TESTED_SOURCE_HASHES["combined_kernel.cpp"]
