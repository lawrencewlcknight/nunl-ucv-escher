"""Offline resource/integrity checks for the one-shot Slumbot Batch launch."""
from dataclasses import asdict
import importlib.util
import json
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tarfile
import time
from types import SimpleNamespace

import pytest

from hunl_escher.advanced_search import AdvancedSearchConfig
from hunl_escher import advanced_slumbot_cloud as cloud


@pytest.fixture
def launcher():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("advanced_slumbot_launcher", root / "tools/launch_advanced_slumbot.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.pop(0)


@pytest.fixture
def prepared(tmp_path, launcher):
    output = tmp_path / "bundle"
    plan = launcher.build_bundle(output, run_name="hunl-p368-advanced-slumbot-test")
    return output, plan


def save_plan(launcher, output, plan):
    plan["plan_sha256"] = launcher.plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan))


def test_offline_bundle_has_exact_resources_private_no_pilot_design_and_hashes(tmp_path, launcher, monkeypatch):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Preparation must be offline"))
    output = tmp_path / "bundle"
    plan = launcher.build_bundle(output, run_name="hunl-p368-advanced-slumbot-test")
    assert plan["source_sha256"] == launcher.digest(output / "source.tar.gz")
    assert plan["job_sha256"] == launcher.digest(output / "job.json")
    assert plan["plan_sha256"] == launcher.plan_digest(plan)
    profile = launcher.benchmark_profile(368)
    assert plan["source_uri"] == profile["uri"]
    assert plan["expected_policy_sha256"] == profile["policy_sha256"]
    assert plan["expected_manifest_sha256"] == profile["manifest_sha256"]
    assert plan["benchmark_design"]["pilot_hands"] == 0
    assert plan["benchmark_design"]["confirmation_hands"] == plan["benchmark_design"]["total_hand_cap"] == 8000
    assert plan["benchmark_design"]["session_count"] == plan["workers"] == plan["torch_threads"] == 1
    assert plan["benchmark_design"]["private_slumbot_session"] is True
    assert plan["benchmark_design"]["anonymous_session"] is True
    assert plan["search_configuration"] == asdict(AdvancedSearchConfig(max_decision_seconds=30.))
    assert plan["runtime_revision"] == 3
    assert plan["decision_limit_seconds"] == 45
    assert plan["decision_finish_reserve_seconds"] == 15
    assert plan["search_configuration"]["seed"] == 20261206
    assert plan["policy_design"]["opponent_action_model"] == "log1p_raise_increment_over_public_pot_v1"
    assert plan["download_files"] == list(cloud.ANALYTICS_FILES)
    assert "benchmark/hands.jsonl" in plan["cloud_audit_files"]
    assert "benchmark/hands.jsonl" not in plan["download_files"]
    assert "benchmark/decision_times.jsonl" in plan["download_files"]
    job = json.loads((output / "job.json").read_text())
    group = job["taskGroups"][0]
    assert group["taskCount"] == group["parallelism"] == group["taskCountPerNode"] == 1
    assert group["taskSpec"]["computeResource"] == dict(cpuMilli=4000, memoryMib=14000)
    assert group["taskSpec"]["maxRunDuration"] == "360000s"
    assert group["taskSpec"]["maxRetryCount"] == 0
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "c4-standard-4" and policy["provisioningModel"] == "STANDARD"
    assert policy["bootDisk"]["sizeGb"] == 50
    assert job["allocationPolicy"]["location"] == dict(allowedLocations=["regions/europe-west1"])
    script = (output / "run.sh").read_text()
    assert script.startswith(launcher.BATCH_PATH + '\nexport ADVANCED_SLUMBOT_TASK_STARTED_UNIX="$(date +%s)"')
    assert launcher.BATCH_PATH in script
    assert "DPkg::Lock::Timeout=600" in script
    assert "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in script
    assert "--workers 1 --max-hours 96 --task-max-hours 100" in script
    assert 'kill -TERM "$ADVANCED_SLUMBOT_WORKER_PID"' in script
    assert 'wait "$ADVANCED_SLUMBOT_WORKER_PID"' in script
    assert "timeout 60s gcloud storage cp /workspace/batch-run.log" in script
    with tarfile.open(output / "source.tar.gz") as archive:
        names = archive.getnames()
    assert "hunl_escher/advanced_slumbot.py" in names
    assert "hunl_escher/advanced_slumbot_cloud.py" in names
    assert not any(name.startswith("outputs/") or name.endswith(".pkl") or ".env" in name for name in names)


def test_shell_parses_and_existing_local_bundle_cannot_be_replaced(launcher, prepared):
    output, _ = prepared
    subprocess.run(["bash", "-n", str(output / "run.sh")], check=True)
    before = (output / "launch.json").read_bytes()
    with pytest.raises(FileExistsError):
        launcher.build_bundle(output, run_name="hunl-p368-advanced-slumbot-test")
    assert (output / "launch.json").read_bytes() == before


@pytest.mark.parametrize("key,value", [("machine", "c4-standard-8"), ("workers", 2),
    ("task_max_hours", 24), ("benchmark_max_hours", 24), ("runtime_revision", 2),
    ("decision_limit_seconds", 60), ("decision_finish_reserve_seconds", 0),
    ("memory_mib", 32000), ("max_retry_count", 1), ("expected_policy_sha256", "0" * 64),
    ("download_files", ["P368.pkl"]), ("provisioning_model", "SPOT")])
def test_rehashed_changed_contract_cannot_reach_cloud(launcher, prepared, monkeypatch, key, value):
    output, plan = prepared
    plan[key] = value
    save_plan(launcher, output, plan)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Invalid contract must not reach cloud"))
    with pytest.raises(ValueError, match="pinned P368"):
        launcher.submit_prepared(output)


@pytest.mark.parametrize("section,key,value", [("search_configuration", "early_search_enabled", True),
    ("search_configuration", "seed", 3687901), ("search_configuration", "max_decision_seconds", 10.),
    ("benchmark_design", "pilot_hands", 10), ("benchmark_design", "confirmation_hands", 9000),
    ("benchmark_design", "private_slumbot_session", False), ("benchmark_design", "session_count", 2),
    ("policy_design", "opponent_action_model", "changed_model")])
def test_changed_search_or_hand_budget_cannot_submit(launcher, prepared, monkeypatch, section, key, value):
    output, plan = prepared
    plan[section][key] = value
    save_plan(launcher, output, plan)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Changed experiment must not submit"))
    with pytest.raises(ValueError, match="pinned P368"):
        launcher.submit_prepared(output)


@pytest.mark.parametrize("filename", ["source.tar.gz", "job.json", "run.sh"])
def test_modified_bundle_cannot_reach_cloud(launcher, prepared, monkeypatch, filename):
    output, _ = prepared
    (output / filename).write_bytes(b"modified")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Changed bundle must not submit"))
    with pytest.raises(ValueError, match="changed|differs"):
        launcher.submit_prepared(output)


def test_rehashed_unbounded_job_is_rejected(launcher, prepared, monkeypatch):
    output, plan = prepared
    job = json.loads((output / "job.json").read_text())
    job["taskGroups"][0]["taskSpec"]["maxRetryCount"] = 5
    (output / "job.json").write_text(json.dumps(job))
    plan["job_sha256"] = launcher.digest(output / "job.json")
    save_plan(launcher, output, plan)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("No cloud for altered job"))
    with pytest.raises(ValueError, match="differs from the bounded"):
        launcher.submit_prepared(output)


def test_plan_hash_detects_unrecorded_destination_change(launcher, prepared, monkeypatch):
    output, plan = prepared
    plan["region"] = "europe-west2"
    (output / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Changed plan must not submit"))
    with pytest.raises(ValueError, match="launch plan changed"):
        launcher.submit_prepared(output)


def test_source_manifest_hash_must_match(launcher, prepared, monkeypatch):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"wrong manifest"))
    with pytest.raises(ValueError, match="differs from pinned P368"):
        launcher.verify_remote_manifest(prepared[1])


def test_duplicate_job_and_reserved_prefix_prevent_paid_submit(launcher, prepared, monkeypatch):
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


@pytest.mark.parametrize("result,error", [
    (SimpleNamespace(returncode=0, stdout="gs://test/output/benchmark/report.json\n", stderr=""), ValueError),
    (SimpleNamespace(returncode=1, stdout="", stderr="403 Permission denied"), RuntimeError),
    (SimpleNamespace(returncode=1, stdout="", stderr=""), RuntimeError)])
def test_existing_or_unverifiable_prefix_fails_closed(launcher, prepared, monkeypatch, result, error):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: result)
    with pytest.raises(error):
        launcher.verify_empty_prefix(prepared[1])


def test_submission_rebuilds_safe_commands_from_validated_fields(launcher, prepared, monkeypatch):
    output, plan = prepared
    plan["commands"] = [["arbitrary", "do not execute"]]
    save_plan(launcher, output, plan)
    monkeypatch.setattr(launcher, "verify_remote_manifest", lambda plan: None)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda plan: None)
    calls = []
    monkeypatch.setattr(launcher.subprocess, "run", lambda command, **kwargs:
        calls.append(command) or SimpleNamespace(stdout="[]"))
    launcher.submit_prepared(output)
    assert len(calls) == 5 and all(command[0] == "gcloud" for command in calls)
    assert all(command[1:4] == ["storage", "cp", "--if-generation-match=0"] for command in calls[1:4])
    assert calls[-1][1:4] == ["batch", "jobs", "submit"]


def test_submit_prepared_cannot_mix_build_options(launcher, monkeypatch):
    monkeypatch.setattr(launcher, "submit_prepared", lambda *a: pytest.fail("Conflicting options must not submit"))
    with pytest.raises(SystemExit):
        launcher.main(["--submit-prepared", "bundle", "--region", "europe-west2"])


def test_shell_forwards_term_and_waits_for_worker_publication_before_exit(tmp_path, launcher, prepared, monkeypatch):
    ready, published, cleanup = (tmp_path / name for name in ("ready", "published", "cleanup"))
    worker = tmp_path / "worker.py"
    worker.write_text("import pathlib, signal, time, sys\n"
        "def stop(signum, frame):\n"
        "    time.sleep(.1)\n"
        f"    pathlib.Path({str(published)!r}).write_text('final report')\n"
        "    sys.exit(0)\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        f"pathlib.Path({str(ready)!r}).write_text('ready')\n"
        "while True: time.sleep(.05)\n")
    def stub_bootstrap(command, *args, **kwargs):
        return "\n".join(["set -Eeuo pipefail",
            'finish() { code=$?; trap - EXIT; echo "$code" > ' + shlex.quote(str(cleanup)) + '; exit "$code"; }',
            "trap finish EXIT", "trap 'exit 143' TERM",
            "python() { exec " + shlex.join([sys.executable, str(worker)]) + "; }",
            shlex.join(command), ""])
    monkeypatch.setattr(launcher, "bootstrap", stub_bootstrap)
    _, script = launcher.make_job(prepared[1])
    process = subprocess.Popen(["bash", "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 5
        while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(.02)
        assert ready.exists()
        process.send_signal(signal.SIGTERM)
        _, stderr = process.communicate(timeout=5)
        assert process.returncode == 143, stderr.decode()
        assert published.read_text() == "final report"
        assert cleanup.read_text().strip() == "143"
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate(timeout=5)
