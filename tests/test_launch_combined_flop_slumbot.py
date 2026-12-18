"""Immutable offline launch bundle and explicit create-only submission."""
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    spec = importlib.util.spec_from_file_location("compiled_launcher", root / "tools/launch_combined_flop_slumbot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_old_checker_bundle_cannot_be_submitted_even_with_valid_plan_digest(tmp_path, monkeypatch, launcher):
    plan = launcher.build_bundle(tmp_path / "bundle")
    plan.pop("preflight_revision")
    plan.pop("blueprint_reference_comparison")
    plan["plan_sha256"] = launcher.plan_digest(plan)
    (tmp_path / "bundle" / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("No cloud call for stale checker"))
    with pytest.raises(ValueError):
        launcher.submit_prepared(tmp_path / "bundle")


def test_offline_bundle_pins_tested_solver_and_resources(tmp_path, monkeypatch, launcher):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Preparation must remain offline"))
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    assert launcher.validate_prepared(root) == plan
    assert plan["job_name"] == "hunl-p368-combined-flop-slumbot-20261218"
    assert plan["project"] == "praxis-citron-391817" and plan["region"] == "us-central1"
    assert plan["runtime_revision"] == 1 and plan["experiment"].endswith("_v1")
    assert plan["machine"] == "c4-standard-48" and plan["machine_vcpus"] == 48
    assert plan["cpu_milli"] == 48000 and plan["memory_mib"] == 180000
    assert plan["cpu_affinity_mode"] == "disjoint_12_vcpu_per_worker" and plan["total_native_threads"] == 48
    assert plan["total_hands"] == 4000 and plan["pilot_hands"] == 0
    assert "worker_hand_targets" not in plan
    assert "atomic global queue" in plan["hand_assignment"]
    assert plan["workers"] == 4 and plan["native_threads_per_worker"] == 12
    assert plan["policy_class"] == "CombinedBalancedFlopPolicy" and plan["solver_class"] == "CombinedRangeSearch"
    assert plan["search_configuration"]["late_iterations"] == 1048576
    assert plan["search_configuration"] == launcher.config.search_configuration()
    assert plan["native_verification_required"]
    assert plan["search_configuration"]["parallel_rollout_workers"] == 10
    assert plan["benchmark_design"]["reference_status"] == "PREPARED_NOT_MEASURED"
    assert plan["benchmark_design"]["reference_playing_strength_measured"] is False
    assert plan["benchmark_design"]["flop_continuation_model"].startswith("Four bilateral choices: P368")
    assert plan["throughput_gate_enabled"] is False
    assert plan["reference_rate_comparison"] == "diagnostic_only"
    assert plan["tested_source_verification"]["status"] == "VERIFIED"
    assert plan["decision_soft_limit_seconds"] == 60 and plan["decision_watchdog_seconds"] == 75
    assert plan["benchmark_max_seconds"] == 64800 and plan["task_max_seconds"] == 75600
    assert plan["global_max_http_in_flight"] == 1 and plan["minimum_request_interval_seconds"] == .5
    assert plan["runtime_estimate_hours"] is None
    assert not plan["runtime_estimate_validated"]
    assert "balanced flop" in plan["runtime_estimate_caveat"]
    assert plan["scored_play_estimate_hours"] is None
    assert plan["setup_max_seconds"] == 10800
    assert not any(plan[key] for key in ("automatic_launch", "automatic_extension", "automatic_monitor"))
    job = json.loads((root / "job.json").read_text())
    task_group, = job["taskGroups"]
    assert task_group["taskCount"] == task_group["parallelism"] == task_group["taskCountPerNode"] == 1
    task = task_group["taskSpec"]
    assert task["maxRunDuration"] == "75600s" and task["maxRetryCount"] == 0
    assert task["computeResource"] == dict(cpuMilli=48000, memoryMib=180000)
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "c4-standard-48" and policy["bootDisk"]["sizeGb"] == 100
    assert policy["provisioningModel"] == "STANDARD"
    assert job["allocationPolicy"]["location"] == {"allowedLocations": ["regions/us-central1"]}
    script = (root / "run.sh").read_text()
    assert "hunl_escher.combined_flop_slumbot_cloud" in script
    assert script.index("COMBINED_FLOP_SLUMBOT_TASK_STARTED_UNIX") < script.index("apt-get")
    assert "timeout --signal=TERM --kill-after=15s 75585s /bin/bash" in script
    assert "--workers 4 --threads 12 --task-max-seconds 75600" in script
    assert "build-essential" in script and "DPkg::Lock::Timeout=600" in script
    assert "COMBINED_FLOP_SETUP_REMAINING=$((10800 - $(date +%s) + COMBINED_FLOP_SLUMBOT_TASK_STARTED_UNIX))" in script
    assert 'timeout --signal=TERM --kill-after=15s "$((COMBINED_FLOP_SETUP_REMAINING - 15))s"' in script
    assert script.index("HUNL_COMBINED_FLOP_SLUMBOT_SETUP") < script.index("apt-get")
    assert script.rindex("HUNL_COMBINED_FLOP_SLUMBOT_SETUP") < script.index("hunl_escher.combined_flop_slumbot_cloud")
    assert "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in script
    assert {"benchmark/hands.jsonl", "batch-run.log", "P368.pkl"}.isdisjoint(plan["download_files"])
    assert "benchmark/backend_verification.json" in plan["download_files"]
    with tarfile.open(root / "source.tar.gz") as archive:
        names = archive.getnames()
    assert "hunl_escher/parallel_kernel.cpp" in names
    assert "hunl_escher/combined_flop_slumbot.py" in names
    assert "hunl_escher/combined_balanced_flop_search.py" in names
    assert "hunl_escher/balanced_flop_rollouts.py" in names
    assert "hunl_escher/flop_kernel.cpp" in names
    assert not any(name.startswith("outputs/") or name.endswith((".pkl", ".so", ".dylib", ".env")) for name in names)


def test_preparation_without_site_packages_and_valid_shell(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-S", str(root / "tools/launch_combined_flop_slumbot.py"),
        "--output", str(tmp_path / "bundle")], check=True, capture_output=True, text=True)
    subprocess.run(["bash", "-n", str(tmp_path / "bundle/run.sh")], check=True)


@pytest.mark.parametrize("field,value", [
    ("total_hands", 8000), ("task_max_seconds", 86400), ("workers", 3),
    ("native_threads_per_worker", 8), ("memory_mib", 200000), ("max_retry_count", 1),
    ("decision_soft_limit_seconds", 30), ("decision_watchdog_seconds", 90),
    ("expected_policy_sha256", "0" * 64), ("project", "other-project"),
    ("policy_class", "ThroughputSearchPolicy"), ("hand_assignment", "static"),
    ("machine", "c4-standard-24"), ("machine_vcpus", 24), ("cpu_milli", 24000),
    ("memory_mib", 168000), ("runtime_revision", 3), ("cpu_affinity_mode", "dedicated_16_vcpu_slices"),
    ("throughput_gate_enabled", True), ("reference_rate_comparison", "admission_gate"),
])
def test_modified_fixed_contract_fails_before_cloud(tmp_path, monkeypatch, launcher, field, value):
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    plan[field] = value
    plan["plan_sha256"] = launcher.plan_digest(plan)
    (root / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Invalid plan called cloud"))
    with pytest.raises(ValueError, match="pinned combined 4000-hand"):
        launcher.submit_prepared(root)


@pytest.mark.parametrize("filename", ["source.tar.gz", "job.json", "run.sh", "launch.json"])
def test_changed_prepared_files_fail_before_cloud(tmp_path, monkeypatch, launcher, filename):
    root = tmp_path / "bundle"
    launcher.build_bundle(root)
    if filename == "launch.json":
        plan = json.loads((root / filename).read_text())
        plan["cleanup"] += "changed"
        (root / filename).write_text(json.dumps(plan))
    else:
        with (root / filename).open("ab") as handle:
            handle.write(b"changed")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Changed bundle called cloud"))
    with pytest.raises(ValueError, match="changed|differs"):
        launcher.submit_prepared(root)


def test_archive_rejects_tampered_frozen_source_even_with_new_tar_digest(tmp_path, launcher):
    root = tmp_path / "bundle"
    launcher.build_bundle(root)
    with tarfile.open(root / "source.tar.gz") as source:
        members = [(member, source.extractfile(member).read()) for member in source.getmembers()]
    with tarfile.open(root / "source.tar.gz", "w:gz") as destination:
        for member, contents in members:
            if member.name == "hunl_escher/parallel_kernel.cpp":
                contents += b"\n// changed\n"
                member.size = len(contents)
            destination.addfile(member, io.BytesIO(contents))
    with pytest.raises(ValueError, match="tested combined-search"):
        launcher.verify_source_archive(root / "source.tar.gz")


def test_source_archive_requires_compiled_kernel(tmp_path, launcher):
    archive = tmp_path / "incomplete.tar.gz"
    with tarfile.open(archive, "w:gz"):
        pass
    with pytest.raises(ValueError, match="missing combined balanced-flop Slumbot"):
        launcher.verify_source_archive(archive)


@pytest.mark.parametrize("run", ["hunl-p368-parallel-advanced-search-20261216", "hunl-p368-throughput-search-20261216", "hunl-p368-combined-search-20261218", "hunl-p368-compiled-slumbot-20261216", "hunl-p368-combined-slumbot-20261218-r2", "hunl-p368-sweep-isolation-20261218"])
def test_protected_prior_run_rejected_without_local_mutation(tmp_path, launcher, run):
    with pytest.raises(ValueError, match="protected prior"):
        launcher.build_bundle(tmp_path / "bundle", run_name=run)
    assert not (tmp_path / "bundle").exists()


def test_existing_local_bundle_is_never_overwritten(tmp_path, launcher):
    root = tmp_path / "bundle"
    launcher.build_bundle(root)
    before = (root / "launch.json").read_bytes()
    with pytest.raises(FileExistsError):
        launcher.build_bundle(root)
    assert (root / "launch.json").read_bytes() == before


def test_staging_is_generation_pinned_and_create_only(tmp_path, launcher):
    plan = launcher.build_bundle(tmp_path / "bundle")
    commands = launcher.submission_commands(tmp_path / "bundle", plan)
    assert commands[-1][:4] == ["gcloud", "batch", "jobs", "submit"]
    assert all(command[:4] == ["gcloud", "storage", "cp", "--if-generation-match=0"] for command in commands[:-1])
    for command, (name, record) in zip(commands[1:4], launcher.SOURCE_OBJECTS.items()):
        assert command[4] == plan["source_uri"] + "/" + name + "#" + record["generation"]
        assert command[5] == plan["uri"] + "/inputs/" + name
    assert all(command[-1].startswith(plan["uri"] + "/") for command in commands[:-1])


def test_duplicate_job_stops_before_writes(tmp_path, launcher, monkeypatch):
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    monkeypatch.setattr(launcher, "verify_remote_manifest", lambda plan: None)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda plan: pytest.fail("Must stop at duplicate"))
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([{"name": "projects/p/locations/r/jobs/" + plan["job_name"]}]))
    monkeypatch.setattr(launcher.subprocess, "run", run)
    with pytest.raises(ValueError, match="already exists"):
        launcher.submit_prepared(root)
    assert len(calls) == 1 and calls[0][:4] == ["gcloud", "batch", "jobs", "list"]


def test_nonempty_prefix_stops_before_uploads(tmp_path, launcher, monkeypatch):
    root = tmp_path / "bundle"
    launcher.build_bundle(root)
    monkeypatch.setattr(launcher, "verify_remote_manifest", lambda plan: None)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="[]"))
    def nonempty(plan):
        raise ValueError("prefix already contains objects")
    monkeypatch.setattr(launcher, "verify_empty_prefix", nonempty)
    with pytest.raises(ValueError, match="prefix already"):
        launcher.submit_prepared(root)


def test_submit_uses_validated_commands_only(tmp_path, launcher, monkeypatch):
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    calls = []
    monkeypatch.setattr(launcher, "verify_remote_manifest", lambda plan: None)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda plan: None)
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="[]")
    monkeypatch.setattr(launcher.subprocess, "run", run)
    assert launcher.submit_prepared(root) == plan
    assert calls[1:] == plan["commands"]


def test_submit_cannot_mix_preparation_flags(launcher):
    with pytest.raises(SystemExit):
        launcher.main(["--submit-prepared", "bundle", "--run-name", "changed-job"])
