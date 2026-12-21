"""The only strategy delta is removal of the throughput backend."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from hunl_escher import combined_slumbot_config as original
from hunl_escher import sweep_slumbot_config as config


def test_both_variants_preserve_exact_original_search_configuration():
    expected = original.search_configuration()
    assert expected["seed"] == 20261222
    assert expected["max_decision_seconds"] == 60
    assert expected["solver_threads"] == 12
    assert expected["batch_size"] == 48
    assert expected["turn_min_iterations"] == 64
    assert expected["late_prior_iterations"] == 64
    assert expected["late_iterations"] == 1048576
    assert expected["max_memory_bytes"] == 16 * 1024 ** 3
    assert not expected["early_search_enabled"]
    for variant in config.VARIANTS:
        actual = config.search_configuration(variant)
        assert actual == expected
        assert "fixed_turn_mixture" not in actual and "card_workers" not in actual
        actual["solver_threads"] = 999
        assert config.search_configuration(variant) == expected


def test_design_is_explicit_about_hardware_agents_and_historical_pooling():
    combined, sweep = (config.experiment_design(v) for v in config.VARIANTS)
    for design in (combined, sweep):
        assert design["machine"] == "c4-highcpu-48"
        assert design["memory_mib"] == 90000 and design["machine_vcpus"] == 48
        assert design["workers"] == 4 and design["native_threads_per_worker"] == 12
        assert design["confirmation_hands"] == 4000 and design["pilot_hands"] == 0
        assert design["decision_soft_limit_seconds"] == 60
        assert design["decision_limit_seconds"] == 75
        assert not design["throughput_gate_enabled"]
        assert not design["river_card_parallelism"]
        assert not design["hardware_equivalence_verified"]
        assert design["minimum_request_interval_seconds"] == .5
        assert design["max_concurrent_http_requests"] == 1
        assert "Per job only" in design["pacing_scope"]
    assert combined["policy_class"] == "CombinedSearchPolicy"
    assert combined["turn_solver_class"] == combined["river_solver_class"] == "CombinedRangeSearch"
    assert sweep["policy_class"] == "RiverSweepSearchPolicy"
    assert sweep["turn_solver_class"] == "RiverSweepRangeSearch"
    assert sweep["river_solver_class"] == "ParallelRangeSearch"
    assert combined["historical_combined_pooling"] and not sweep["historical_combined_pooling"]


def test_action_streams_are_distinct_from_history_and_each_other():
    old = set(range(original.ACTION_SEED, original.ACTION_SEED + original.WORKERS))
    new = [set(config.experiment_design(v)["worker_seeds"]) for v in config.VARIANTS]
    assert not old.intersection(*new)
    assert all(not old.intersection(group) for group in new)
    assert not new[0].intersection(new[1])
    assert all(len(group) == 4 for group in new)


@pytest.mark.parametrize("variant", ["", "parallel", "balanced_flop", None, 1, True])
def test_unknown_variant_is_never_silently_combined(variant):
    for function in (config.validate_variant, config.search_configuration,
                     config.experiment_design, config.action_seed):
        with pytest.raises(ValueError, match="Variant"):
            function(variant)


def test_original_source_pins_are_not_reblessed_from_current_files(tmp_path, monkeypatch):
    assert config.TESTED_SOURCE_HASHES == original.TESTED_SOURCE_HASHES
    assert config.TESTED_SOURCE_HASHES["combined_kernel.cpp"] == "71c867c4a1d492d4aa4f699804313eab5f45b93a22aa61159f41fe1a6895fd4a"
    path = tmp_path / "fixture.py"
    path.write_bytes(b"original")
    monkeypatch.setattr(original, "TESTED_SOURCE_HASHES", {
        "fixture.py": hashlib.sha256(b"original").hexdigest()})
    assert config.verify_tested_sources("combined", tmp_path)["status"] == "VERIFIED"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source changed"):
        config.verify_tested_sources("river_sweep", tmp_path)


def test_preparation_is_standard_library_only():
    result = subprocess.run([sys.executable, "-S", "-c",
        "import json,sys; from hunl_escher import sweep_slumbot_config as c; "
        "from hunl_escher import sweep_slumbot_cloud; "
        "assert not {'torch','numpy','pyspiel'} & set(sys.modules); "
        "print(json.dumps(c.experiment_design('river_sweep')))"],
        cwd=Path(__file__).resolve().parents[1], check=True,
        capture_output=True, text=True)
    assert json.loads(result.stdout)["policy_class"] == "RiverSweepSearchPolicy"
