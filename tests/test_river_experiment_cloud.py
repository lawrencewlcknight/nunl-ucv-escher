"""Pinned river diagnostic packaging, budgets and analytics-only publication."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import threading
from types import SimpleNamespace

import pytest

from hunl_escher import river_experiment_cloud as cloud


def launcher():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("river_launcher", root / "tools/launch_river_experiment.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_offline_bundle_has_pinned_inputs_design_resources_and_hashes(tmp_path, monkeypatch):
    mod = launcher()
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Preparation must remain offline"))
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-river-test")
    profile = mod.benchmark_profile(368)
    assert plan["source_uri"] == profile["uri"]
    assert plan["expected_policy_sha256"] == profile["policy_sha256"]
    assert plan["expected_manifest_sha256"] == profile["manifest_sha256"]
    assert plan["source_sha256"] == mod.digest(output / "source.tar.gz")
    assert plan["job_sha256"] == mod.digest(output / "job.json")
    assert plan["plan_sha256"] == mod.plan_digest(plan)
    assert plan["diagnostic_design"] == dict(positions=16, seeds=[1729, 2718, 31415],
        sampled_budgets=[256, 1024, 4096], reference_budgets=[256, 2048, 8192], seed=20261206)
    assert plan["download_files"] == list(cloud.ANALYTICS_FILES)
    job = json.loads((output / "job.json").read_text())
    task = job["taskGroups"][0]["taskSpec"]
    assert task["computeResource"] == dict(cpuMilli=8000, memoryMib=28000)
    assert task["maxRunDuration"] == "28800s" and task["maxRetryCount"] == 0
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "c4-standard-8"
    assert policy["bootDisk"]["sizeGb"] == 100
    assert job["allocationPolicy"]["location"]["allowedLocations"] == ["regions/europe-west1"]
    script = (output / "run.sh").read_text()
    assert script.startswith('export RIVER_TASK_STARTED_UNIX="$(date +%s)"')
    assert "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in script
    assert "--workers 8 --max-hours 6 --task-max-hours 8" in script
    assert "chmod 0644 /usr/share/keyrings/cloud.google.gpg" in script
    with tarfile.open(output / "source.tar.gz") as archive:
        names = archive.getnames()
    assert "hunl_escher/river_experiment_cloud.py" in names
    assert not any(name.startswith("outputs/") or name.endswith(".pkl") or ".env" in name for name in names)


def test_script_syntax_and_fresh_bundle_required(tmp_path):
    mod = launcher()
    output = tmp_path / "bundle"
    mod.build_bundle(output, run_name="hunl-p368-river-test")
    subprocess.run(["bash", "-n", str(output / "run.sh")], check=True)
    before = (output / "launch.json").read_bytes()
    with pytest.raises(FileExistsError):
        mod.build_bundle(output, run_name="hunl-p368-river-test")
    assert (output / "launch.json").read_bytes() == before


@pytest.mark.parametrize("key,value", [("machine", "c4-standard-16"), ("workers", 16),
    ("task_max_hours", 24), ("evaluation_max_hours", 7), ("runtime_revision", 1),
    ("max_retry_count", 1), ("expected_policy_sha256", "0" * 64)])
def test_changed_contract_rejected_before_cloud(tmp_path, monkeypatch, key, value):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-river-test")
    plan[key] = value
    plan["plan_sha256"] = mod.plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("No cloud for invalid plan"))
    with pytest.raises(ValueError, match="pinned P368 river"):
        mod.submit_prepared(output)


@pytest.mark.parametrize("filename", ["source.tar.gz", "job.json", "run.sh"])
def test_changed_bundle_rejected_before_cloud(tmp_path, monkeypatch, filename):
    mod = launcher()
    output = tmp_path / "bundle"
    mod.build_bundle(output, run_name="hunl-p368-river-test")
    (output / filename).write_bytes(b"changed")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("No cloud for changed bundle"))
    with pytest.raises(ValueError, match="changed|differs"):
        mod.submit_prepared(output)


def test_plan_hash_catches_unrecorded_destination_change(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-river-test")
    plan["region"] = "europe-west2"
    (output / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("No cloud for changed plan"))
    with pytest.raises(ValueError, match="launch plan changed"):
        mod.submit_prepared(output)


def test_rehashed_unbounded_job_is_rejected(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-river-test")
    job = json.loads((output / "job.json").read_text())
    job["taskGroups"][0]["taskSpec"]["maxRunDuration"] = "172800s"
    (output / "job.json").write_text(json.dumps(job))
    plan["job_sha256"] = mod.digest(output / "job.json")
    plan["plan_sha256"] = mod.plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("No cloud for changed job"))
    with pytest.raises(ValueError, match="bounded river diagnostic"):
        mod.submit_prepared(output)


def test_duplicate_job_and_reserved_prefix_block_replay(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    mod.build_bundle(output, run_name="hunl-p368-river-test")
    monkeypatch.setattr(mod, "verify_remote_manifest", lambda plan: None)
    calls = []
    def duplicate(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([dict(name="projects/x/locations/y/jobs/hunl-p368-river-test")]))
    monkeypatch.setattr(mod.subprocess, "run", duplicate)
    with pytest.raises(ValueError, match="already exists"):
        mod.submit_prepared(output)
    assert len(calls) == 1
    calls.clear()
    def reserved(command, **kwargs):
        calls.append(command)
        if command[1] == "batch":
            return SimpleNamespace(stdout="[]")
        assert command[1:4] == ["storage", "cp", "--if-generation-match=0"]
        assert command[-1].endswith("/launch.json")
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(mod.subprocess, "run", reserved)
    with pytest.raises(subprocess.CalledProcessError):
        mod.submit_prepared(output)
    assert len(calls) == 2


def test_submission_rebuilds_commands_from_validated_fields(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-river-test")
    plan["commands"] = [["unexpected", "never execute"]]
    plan["plan_sha256"] = mod.plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(mod, "verify_remote_manifest", lambda plan: None)
    calls = []
    monkeypatch.setattr(mod.subprocess, "run", lambda command, **kwargs:
        calls.append(command) or SimpleNamespace(stdout="[]"))
    mod.submit_prepared(output)
    assert len(calls) == 5 and all(command[0] == "gcloud" for command in calls)
    assert calls[-1][1:4] == ["batch", "jobs", "submit"]


def test_remote_training_manifest_must_match(tmp_path, monkeypatch):
    mod = launcher()
    plan = mod.build_bundle(tmp_path / "bundle", run_name="hunl-p368-river-test")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"wrong manifest"))
    with pytest.raises(ValueError, match="differs from pinned P368"):
        mod.verify_remote_manifest(plan)


def test_submit_prepared_rejects_extra_options(monkeypatch):
    mod = launcher()
    monkeypatch.setattr(mod, "submit_prepared", lambda *a: pytest.fail("Conflicting options must not submit"))
    with pytest.raises(SystemExit):
        mod.main(["--submit-prepared", "bundle", "--execute"])


def test_analytics_allowlist_excludes_weights_logs_and_partial_lines(tmp_path):
    output, snapshot = tmp_path / "results", tmp_path / "snapshot"
    output.mkdir()
    for name in cloud.ANALYTICS_FILES:
        (output / name).write_bytes(b'{"complete": true}\n')
    (output / "measurements.jsonl").write_bytes(b'{"complete": true}\n{"partial":')
    for name in ("P368.pkl", "state.json", "source.tar.gz", "batch-run.log", "weights.json"):
        (output / name).write_bytes(b"must not publish")
    cloud.snapshot_analytics(output, snapshot)
    assert sorted(p.name for p in snapshot.iterdir()) == sorted(cloud.ANALYTICS_FILES)
    assert (snapshot / "measurements.jsonl").read_bytes() == b'{"complete": true}\n'


def test_publication_runs_separate_thread_and_finalizes_after_failure(tmp_path, monkeypatch):
    calls, uploaded = [], threading.Event()
    def transfer(*args):
        calls.append((threading.current_thread().name, args))
        if args[0] == "cp":
            uploaded.set()
    monkeypatch.setattr(cloud, "storage", transfer)
    with pytest.raises(RuntimeError, match="diagnostic failed"):
        with cloud.publication(tmp_path / "worker", "gs://test/output", interval=.01) as (_, _, stage):
            assert uploaded.wait(2)
            stage("EVALUATING")
            raise RuntimeError("diagnostic failed")
    assert any(name == "river-analytics-publisher" for name, _ in calls)
    assert calls[-1][1][0] == "cp" and calls[-1][1][-1].endswith("cloud_status.json")
    assert json.loads((tmp_path / "worker/results/cloud_status.json").read_text())["status"] == "FAILED"


def worker_fixture(tmp_path, monkeypatch):
    @contextmanager
    def publish(workspace, uri):
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = {}
        yield output, status, lambda value: status.update(status=value)
    monkeypatch.setattr(cloud, "publication", publish)
    checkpoint = tmp_path / "P368.pkl"
    metadata = dict(policy_sha256="fixture", outer_iteration=17331)
    monkeypatch.setattr(cloud, "download_policy", lambda *a: (checkpoint, metadata))
    monkeypatch.setattr(cloud.time, "time", lambda: 100000.)
    return checkpoint, metadata


def test_worker_passes_fixed_design_and_reduces_budget_after_slow_setup(tmp_path, monkeypatch):
    checkpoint, metadata = worker_fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("RIVER_TASK_STARTED_UNIX", str(100000 - 3 * 3600))
    def evaluate(policy, output, **kwargs):
        assert policy == checkpoint
        assert kwargs == dict(positions=16, seeds=(1729, 2718, 31415),
            sampled_budgets=(256, 1024, 4096), reference_budgets=(256, 2048, 8192),
            workers=8, max_hours=4.75, seed=20261206)
        return dict(status="INCOMPLETE", completed_positions=4, planned_positions=16,
                    measurements=172, incomplete_positions=list(range(4, 16)), failed_positions=[])
    monkeypatch.setitem(sys.modules, "hunl_escher.river_experiment", SimpleNamespace(run_experiment=evaluate))
    result = cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output")
    assert result["status"] == "INCOMPLETE"
    assert result["evaluation"]["completed_positions"] == 4
    assert result["evaluation"]["planned_positions"] == 16
    assert result["evaluation"]["measurements"] == 172
    assert result["evaluation"]["failed_positions"] == 0
    verification = json.loads((tmp_path / "worker/results/source_verification.json").read_text())
    assert verification == dict(metadata, status="VERIFIED", verified_unix=100000.)


def test_setup_exhaustion_does_not_start_experiment(tmp_path, monkeypatch):
    worker_fixture(tmp_path, monkeypatch)
    monkeypatch.setenv("RIVER_TASK_STARTED_UNIX", str(100000 - 8 * 3600))
    def forbidden(*args, **kwargs):
        pytest.fail("Setup used the full task budget")
    monkeypatch.setitem(sys.modules, "hunl_escher.river_experiment", SimpleNamespace(run_experiment=forbidden))
    result = cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output")
    assert result["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"


@pytest.mark.parametrize("kwargs", [dict(workers=16), dict(max_hours=7), dict(task_max_hours=24)])
def test_worker_rejects_unapproved_resources_before_cloud(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a: pytest.fail("Invalid budget must not access cloud"))
    with pytest.raises(ValueError, match="requires eight workers"):
        cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output", **kwargs)
