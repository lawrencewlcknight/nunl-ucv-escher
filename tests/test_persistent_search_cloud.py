"""Pinned native source, resource equality, clean publication and no duplicate launches."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from hunl_escher import persistent_search_cloud as cloud


def launcher():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("persistent_launcher", root / "tools/launch_persistent_search.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_offline_bundle_source_identity_equal_resources_and_bounded_runtime(tmp_path, monkeypatch):
    mod = launcher()
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Preparation stays offline"))
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-persistent-test")
    profile = mod.benchmark_profile(368)
    assert plan["source_uri"] == profile["uri"]
    assert plan["expected_policy_sha256"] == profile["policy_sha256"]
    assert plan["expected_manifest_sha256"] == profile["manifest_sha256"]
    assert plan["source_sha256"] == mod.digest(output / "source.tar.gz")
    assert plan["plan_sha256"] == mod.plan_digest(plan)
    assert plan["evaluation_design"] == dict(pilot_groups=16, minimum=500, maximum=10000,
        seed=20261209, effect_bb100=2., alpha=.05, power=.8)
    assert plan["workers"] == plan["torch_threads"] == plan["native_threads"] == 4
    assert all(c["max_decision_seconds"] == 30 for c in plan["configurations"].values())
    assert all(not c["early_search_enabled"] for c in plan["configurations"].values())
    mod.validate_plan(json.loads((output / "launch.json").read_text()))
    job = json.loads((output / "job.json").read_text())
    task = job["taskGroups"][0]["taskSpec"]
    assert task["computeResource"] == dict(cpuMilli=16000, memoryMib=56000)
    assert task["maxRunDuration"] == "100800s" and task["maxRetryCount"] == 0
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "c4-standard-16"
    script = (output / "run.sh").read_text()
    assert "build-essential" in script and "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4" in script
    assert "--workers 4 --threads 4 --max-hours 24 --task-max-hours 28" in script
    with tarfile.open(output / "source.tar.gz") as archive:
        names = archive.getnames()
    assert "hunl_escher/persistent_search_evaluate.py" in names
    assert not any(name.startswith("outputs/") or name.endswith((".pkl", ".so", ".dylib")) or ".env" in name for name in names)


def test_native_source_allowlist_and_script_syntax(tmp_path):
    mod = launcher()
    repository = tmp_path / "source"
    repository.mkdir()
    for name in ("pyproject.toml", "README.md"):
        (repository / name).write_text("fixture")
    package = repository / "hunl_escher"
    package.mkdir()
    for name in ("kernel.cpp", "kernel.h", "binding.py", "secret.env", "weights.pkl", "built.so"):
        (package / name).write_text("fixture")
    archive = tmp_path / "source.tar.gz"
    mod.source_archive(repository, archive)
    with tarfile.open(archive) as packed:
        names = packed.getnames()
    assert set(names) == {"pyproject.toml", "README.md", "hunl_escher/kernel.cpp", "hunl_escher/kernel.h", "hunl_escher/binding.py"}
    mod.build_bundle(tmp_path / "bundle", run_name="hunl-p368-persistent-test")
    subprocess.run(["bash", "-n", str(tmp_path / "bundle/run.sh")], check=True)


@pytest.mark.parametrize("key,value", [("workers", 16), ("torch_threads", 1), ("native_threads", 1),
    ("task_max_hours", 30), ("evaluation_max_hours", 48), ("expected_policy_sha256", "0" * 64)])
def test_changed_contract_rejected_before_cloud(tmp_path, monkeypatch, key, value):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-persistent-test")
    plan[key] = value
    plan["plan_sha256"] = mod.plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Invalid plan cannot reach cloud"))
    with pytest.raises(ValueError, match="pinned P368 persistent-search"):
        mod.submit_prepared(output)


def test_changed_bundle_and_duplicate_are_rejected(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    mod.build_bundle(output, run_name="hunl-p368-persistent-test")
    monkeypatch.setattr(mod, "verify_remote_manifest", lambda plan: None)
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps([
        dict(name="projects/test/locations/europe-west1/jobs/hunl-p368-persistent-test")])))
    with pytest.raises(ValueError, match="already exists"):
        mod.submit_prepared(output)
    (output / "source.tar.gz").write_bytes(b"modified")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Changed source cannot submit"))
    with pytest.raises(ValueError, match="changed"):
        mod.submit_prepared(output)


def test_remote_manifest_must_match_and_reserved_prefix_is_not_overwritten(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-persistent-test")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"wrong source"))
    with pytest.raises(ValueError, match="differs from pinned P368"):
        mod.verify_remote_manifest(plan)
    monkeypatch.setattr(mod, "verify_remote_manifest", lambda plan: None)
    calls = []
    def reserved(command, **kwargs):
        calls.append(command)
        if command[1] == "batch": return SimpleNamespace(stdout="[]")
        assert command[1:4] == ["storage", "cp", "--if-generation-match=0"]
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(mod.subprocess, "run", reserved)
    with pytest.raises(subprocess.CalledProcessError): mod.submit_prepared(output)
    assert len(calls) == 2


def test_only_analytical_files_are_snapshotted_with_complete_jsonl_records(tmp_path):
    output, target = tmp_path / "results", tmp_path / "snapshot"
    output.mkdir()
    for name in cloud.ANALYTICS_FILES:
        (output / name).write_text('{"complete":true}\n')
    (output / "confirmatory.jsonl").write_text('{"complete":true}\n{"unfinished":')
    for name in ("P368.pkl", "source.tar.gz", "batch-run.log", "weights.json"):
        (output / name).write_text("excluded")
    cloud.snapshot_analytics(output, target)
    assert {p.name for p in target.iterdir()} == set(cloud.ANALYTICS_FILES)
    assert (target / "confirmatory.jsonl").read_text() == '{"complete":true}\n'


def test_worker_setup_budget_prewarm_and_partial_status(tmp_path, monkeypatch):
    @contextmanager
    def publish(workspace, uri):
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = {}
        yield output, status, lambda value: status.update(status=value)
    monkeypatch.setattr(cloud, "publication", publish)
    monkeypatch.setattr(cloud, "download_policy", lambda *a: (tmp_path / "P368.pkl", {"policy_sha256": "fixture"}))
    monkeypatch.setattr(cloud.time, "time", lambda: 100000.)
    monkeypatch.setenv("PERSISTENT_SEARCH_TASK_STARTED_UNIX", str(100000 - 5 * 3600))
    warmed = []
    monkeypatch.setitem(sys.modules, "hunl_escher.persistent_range_search",
                        SimpleNamespace(warmup_compiled=lambda: warmed.append(True)))
    def evaluate(checkpoint, output, **kwargs):
        assert warmed and kwargs["workers"] == kwargs["threads"] == 4
        assert kwargs["max_seconds"] == 22.75 * 3600
        assert kwargs["minimum"] == 500 and kwargs["pilot_groups"] == 16
        return dict(status="INCOMPLETE_TIME_LIMIT", completed_groups=100, completed_hands=200,
                    workers_stopped=True, power_limited=True)
    monkeypatch.setitem(sys.modules, "hunl_escher.persistent_search_evaluate", SimpleNamespace(run_evaluation=evaluate))
    status = cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_TIME_LIMIT" and status["evaluation"]["workers_stopped"]


@pytest.mark.parametrize("kwargs", [dict(workers=16), dict(threads=1), dict(max_hours=25), dict(task_max_hours=24)])
def test_unapproved_resources_rejected_before_download(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a: pytest.fail("No cloud for invalid resources"))
    with pytest.raises(ValueError, match="four workers"):
        cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output", **kwargs)
