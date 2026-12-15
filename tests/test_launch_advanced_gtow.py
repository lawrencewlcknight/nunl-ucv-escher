"""Offline GTO launch integrity, credential isolation and duplicate protection."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from hunl_escher import advanced_gtow_cloud as cloud


@pytest.mark.parametrize("version", [(3, 9, 6), (3, 13, 0)])
def test_unsupported_python_fails_before_loading_runtime_dependencies(version):
    script = Path(__file__).resolve().parents[1] / "tools/launch_advanced_gtow.py"
    code = (
        "import runpy, sys; "
        "sys.version_info = " + repr(version) + "; "
        "sys.argv = [" + repr(str(script)) + ", '--help']; "
        "runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    # -S deliberately removes site-packages: this must fail clearly before
    # importing the poker engine or neural-network dependencies.
    result = subprocess.run([sys.executable, "-S", "-c", code],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode != 0
    assert "requires Python 3.10-3.12" in result.stderr
    assert ".".join(map(str, version)) in result.stderr
    assert sys.executable in result.stderr
    assert "shell alias" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.fixture
def launcher():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("advanced_gtow_launcher", root / "tools/launch_advanced_gtow.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.pop(0)


@pytest.fixture
def prepared(tmp_path, launcher):
    output = tmp_path / "bundle"
    return output, launcher.build_bundle(output)


def save_plan(launcher, output, plan):
    plan["plan_sha256"] = launcher.plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan))


def test_offline_bundle_pins_corrected_search_four_workers_and_single_vm(tmp_path, launcher, monkeypatch):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Preparation must be offline"))
    output = tmp_path / "bundle"
    plan = launcher.build_bundle(output)
    assert plan["source_sha256"] == launcher.digest(output / "source.tar.gz")
    assert plan["job_sha256"] == launcher.digest(output / "job.json")
    assert plan["plan_sha256"] == launcher.plan_digest(plan)
    assert plan["project"] == "praxis-citron-391817" and plan["region"] == "us-central1"
    assert plan["service_account"] == "494844078624-compute@developer.gserviceaccount.com"
    assert plan["runtime_revision"] == 2
    assert plan["job_name"] == "hunl-p368-advanced-gtow-parallel-20261214"
    assert plan["runtime_input_location"] == "experiment_output_prefix/inputs"
    assert set(plan["source_objects"]) == {"continuation.json", "P368.json", "P368.pkl"}
    assert plan["uri"].startswith("gs://praxis-citron-391817-fhp-escher-results/hunl/")
    assert plan["expected_policy_sha256"] == "7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98"
    assert plan["benchmark_design"]["pilot_hands"] == 0
    assert plan["benchmark_design"]["confirmation_hands"] == plan["benchmark_design"]["total_hand_cap"] == 8000
    assert plan["benchmark_design"]["session_count"] == plan["workers"] == 4
    assert plan["benchmark_design"]["hands_per_worker"] == plan["hands_per_worker"] == 2000
    assert plan["benchmark_design"]["search_workers"] == 4
    assert plan["policy_design"]["workers"] == 4
    assert plan["torch_threads_per_worker"] == 1
    assert plan["benchmark_design"]["max_concurrent_http_requests"] == 4
    assert plan["benchmark_design"]["max_concurrent_http_requests_per_worker"] == 1
    assert plan["benchmark_design"]["request_interval_scope"] == "global_request_start"
    assert plan["benchmark_design"]["minimum_request_interval_seconds"] == .5
    assert plan["secret_project"] == "clever-overview-399515"
    assert plan["gto_secret"] == "gtowizard-benchmark-api-key"
    assert plan["search_configuration"]["max_decision_seconds"] == 60
    assert plan["decision_soft_limit_seconds"] == 60 and plan["decision_watchdog_seconds"] == 75
    assert plan["download_files"] == list(cloud.ANALYTICS_FILES)
    assert "benchmark/hands.jsonl" not in plan["download_files"]
    assert "benchmark/hands.jsonl" in plan["cloud_audit_files"]
    job = json.loads((output / "job.json").read_text())
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == group["taskCountPerNode"] == 1
    assert group["taskSpec"]["computeResource"] == dict(cpuMilli=16000, memoryMib=56000)
    assert group["taskSpec"]["maxRunDuration"] == "360000s"
    assert group["taskSpec"]["maxRetryCount"] == 0
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "c4-standard-16" and policy["provisioningModel"] == "STANDARD"
    assert policy["bootDisk"]["sizeGb"] == 50
    assert job["allocationPolicy"]["location"] == dict(allowedLocations=["regions/us-central1"])
    script = (output / "run.sh").read_text()
    assert script.startswith(launcher.BATCH_PATH + '\nexport ADVANCED_GTOW_TASK_STARTED_UNIX="$(date +%s)"')
    assert "DPkg::Lock::Timeout=600" in script
    assert "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in script
    assert "--gto-secret gtowizard-benchmark-api-key --max-hours 96 --task-max-hours 100" in script
    assert 'kill -TERM "$ADVANCED_GTOW_WORKER_PID"' in script
    assert 'wait "$ADVANCED_GTOW_WORKER_PID"' in script
    with tarfile.open(output / "source.tar.gz") as archive:
        names = archive.getnames()
    assert "hunl_escher/advanced_gtow.py" in names
    assert "hunl_escher/advanced_gtow_cloud.py" in names
    assert not any(name.startswith("outputs/") or name.endswith(".pkl") or ".env" in name for name in names)


def test_shell_parses_and_existing_bundle_is_never_replaced(launcher, prepared):
    output, _ = prepared
    subprocess.run(["bash", "-n", str(output / "run.sh")], check=True)
    before = (output / "launch.json").read_bytes()
    with pytest.raises(FileExistsError):
        launcher.build_bundle(output)
    assert (output / "launch.json").read_bytes() == before


@pytest.mark.parametrize("key,value", [("machine", "c4-standard-4"), ("workers", 1), ("hands_per_worker", 8000),
    ("task_max_hours", 101), ("benchmark_max_hours", 100), ("decision_soft_limit_seconds", 30),
    ("decision_watchdog_seconds", 60), ("max_retry_count", 1),
    ("expected_policy_sha256", "0" * 64), ("download_files", ["P368.pkl"])])
def test_rehashed_contract_change_cannot_reach_cloud(launcher, prepared, monkeypatch, key, value):
    output, plan = prepared
    plan[key] = value
    save_plan(launcher, output, plan)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Invalid contract reached cloud"))
    with pytest.raises(ValueError, match="pinned P368"):
        launcher.submit_prepared(output)


@pytest.mark.parametrize("section,key,value", [("search_configuration", "early_search_enabled", True),
    ("benchmark_design", "confirmation_hands", 32000), ("benchmark_design", "session_count", 8),
    ("benchmark_design", "minimum_request_interval_seconds", .1),
    ("benchmark_design", "max_concurrent_http_requests", 1),
    ("benchmark_design", "hands_per_worker", 8000)])
def test_changed_search_or_api_budget_cannot_submit(launcher, prepared, monkeypatch, section, key, value):
    output, plan = prepared
    plan[section][key] = value
    save_plan(launcher, output, plan)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Changed experiment submitted"))
    with pytest.raises(ValueError, match="pinned P368"):
        launcher.submit_prepared(output)


@pytest.mark.parametrize("filename", ["source.tar.gz", "job.json", "run.sh"])
def test_modified_bundle_is_rejected(launcher, prepared, monkeypatch, filename):
    output, _ = prepared
    (output / filename).write_bytes(b"modified")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Changed bundle reached cloud"))
    with pytest.raises(ValueError, match="changed|differs"):
        launcher.submit_prepared(output)


def test_rehashed_multinode_job_is_rejected(launcher, prepared, monkeypatch):
    output, plan = prepared
    job = json.loads((output / "job.json").read_text())
    job["taskGroups"][0]["taskCount"] = 4
    (output / "job.json").write_text(json.dumps(job))
    plan["job_sha256"] = launcher.digest(output / "job.json")
    save_plan(launcher, output, plan)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Changed job reached cloud"))
    with pytest.raises(ValueError, match="differs from the bounded"):
        launcher.submit_prepared(output)


def test_duplicate_and_prefix_reservation_fail_before_paid_submit(launcher, prepared, monkeypatch):
    output, plan = prepared
    monkeypatch.setattr(launcher, "verify_remote_manifest", lambda plan: None)
    calls = []
    def duplicate(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([dict(name="projects/x/locations/y/jobs/" + plan["job_name"])]))
    monkeypatch.setattr(launcher.subprocess, "run", duplicate)
    with pytest.raises(ValueError, match="already exists"):
        launcher.submit_prepared(output)
    assert len(calls) == 1
    calls.clear()
    def reserved(command, **kwargs):
        calls.append(command)
        if command[1:4] == ["batch", "jobs", "list"]:
            return SimpleNamespace(stdout="[]")
        if command[1:3] == ["storage", "ls"]:
            return SimpleNamespace(returncode=1, stdout="", stderr="One or more URLs matched no objects.")
        assert command[1:4] == ["storage", "cp", "--if-generation-match=0"]
        assert command[-1].endswith("/launch.json")
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(launcher.subprocess, "run", reserved)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.submit_prepared(output)
    assert len(calls) == 3


def test_submit_uses_reconstructed_commands_not_saved_arbitrary_commands(launcher, prepared, monkeypatch):
    output, plan = prepared
    plan["commands"] = [["arbitrary", "do not execute"]]
    save_plan(launcher, output, plan)
    monkeypatch.setattr(launcher, "verify_remote_manifest", lambda plan: None)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda plan: None)
    calls = []
    monkeypatch.setattr(launcher.subprocess, "run", lambda command, **kwargs:
        calls.append(command) or SimpleNamespace(stdout="[]"))
    launcher.submit_prepared(output)
    assert len(calls) == 8 and all(command[0] == "gcloud" for command in calls)
    assert all(command[1:4] == ["storage", "cp", "--if-generation-match=0"] for command in calls[1:-1])
    assert calls[1][-1] == plan["uri"] + "/launch.json"
    for command, (name, record) in zip(calls[2:5], plan["source_objects"].items()):
        assert command[-2] == plan["source_uri"] + "/" + name + "#" + record["generation"]
        assert command[-1] == plan["uri"] + "/inputs/" + name
    assert calls[-1][1:4] == ["batch", "jobs", "submit"]


def test_input_staging_failure_never_submits_compute(launcher, prepared, monkeypatch):
    output, _ = prepared
    monkeypatch.setattr(launcher, "verify_remote_manifest", lambda plan: None)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda plan: None)
    calls = []
    def transfer(command, **kwargs):
        calls.append(command)
        if command[-1].endswith("/inputs/P368.pkl"):
            raise subprocess.CalledProcessError(1, command)
        return SimpleNamespace(stdout="[]")
    monkeypatch.setattr(launcher.subprocess, "run", transfer)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.submit_prepared(output)
    assert not any(command[1:4] == ["batch", "jobs", "submit"] for command in calls)


@pytest.mark.parametrize("old_revision", [0, 1])
def test_old_serial_runtime_is_rejected(launcher, prepared, monkeypatch, old_revision):
    output, plan = prepared
    plan["runtime_revision"] = old_revision
    save_plan(launcher, output, plan)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Old runtime submitted"))
    with pytest.raises(ValueError, match="pinned P368"):
        launcher.submit_prepared(output)


def test_submit_cannot_mix_build_options(launcher, monkeypatch):
    monkeypatch.setattr(launcher, "submit_prepared", lambda *a: pytest.fail("Conflicting options submitted"))
    with pytest.raises(SystemExit):
        launcher.main(["--submit-prepared", "bundle", "--region", "europe-west2"])
