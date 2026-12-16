"""Offline pinning, staged provenance, bounded runtime and analytics-only output."""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from hunl_escher import parallel_search_cloud as cloud


def launcher():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("parallel_search_launcher", root / "tools/launch_parallel_search.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_offline_bundle_pins_one_vm_12h_inclusive_and_fixed_sample(tmp_path, monkeypatch):
    mod = launcher()
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Preparation must stay offline"))
    directory = tmp_path / "bundle"
    plan = mod.build_bundle(directory)
    assert plan["project"] == "praxis-citron-391817" and plan["region"] == "us-central1"
    assert plan["evaluation_design"] == dict(workers=3, threads=16, pilot_groups=0, main_groups=864, seed=20261216, alpha=.05)
    assert plan["runtime_revision"] == 2
    assert not any(name.startswith("pilot.") for name in plan["download_files"])
    assert plan["plan_sha256"] == mod.plan_digest(plan)
    assert plan["source_sha256"] == mod.digest(directory / "source.tar.gz")
    job = json.loads((directory / "job.json").read_text())
    group, = job["taskGroups"]
    assert group["taskCount"] == group["parallelism"] == group["taskCountPerNode"] == 1
    task = group["taskSpec"]
    assert task["maxRunDuration"] == "43200s" and task["maxRetryCount"] == 0
    assert task["computeResource"] == dict(cpuMilli=48000, memoryMib=168000)
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "c4-standard-48"
    assert job["allocationPolicy"]["location"] == {"allowedLocations": ["regions/us-central1"]}
    script = (directory / "run.sh").read_text()
    assert script.index("PARALLEL_SEARCH_TASK_STARTED_UNIX") < script.index("apt-get")
    assert "timeout --signal=TERM --kill-after=15s 43185s /bin/bash" in script
    assert "--task-max-seconds 43200" in script and "build-essential" in script
    assert "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in script
    assert "chmod 0644 /usr/share/keyrings/cloud.google.gpg" in script
    assert "DPkg::Lock::Timeout=600" in script
    assert "--workers 3 --threads 16" in script
    assert all(config["max_decision_seconds"] == 60 and config["early_search_enabled"] is False
               for config in plan["configurations"].values())
    candidate = plan["configurations"]["parallel"]
    assert candidate["max_memory_bytes"] == 16 * 1024 ** 3
    assert candidate["solver_threads"] == 16
    assert candidate["batch_size"] == 1
    with tarfile.open(directory / "source.tar.gz") as packed:
        names = packed.getnames()
    assert "hunl_escher/parallel_search_cloud.py" in names
    assert not any(name.startswith("outputs/") or name.endswith((".pkl", ".so", ".dylib", ".env")) for name in names)


def test_source_allowlist_covers_cpp_and_prepared_shell_is_valid(tmp_path):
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
    mod.build_bundle(tmp_path / "bundle")
    subprocess.run(["bash", "-n", str(tmp_path / "bundle/run.sh")], check=True)


def test_preparation_needs_no_site_packages_or_neural_imports(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-S", str(root / "tools/launch_parallel_search.py"),
        "--output", str(tmp_path / "bundle")], check=True, capture_output=True, text=True)


@pytest.mark.parametrize("key,value", [("workers", 4), ("task_max_seconds", 46800),
    ("memory_mib", 200000), ("decision_soft_limit_seconds", 30),
    ("native_threads_per_worker", 1), ("expected_policy_sha256", "0" * 64),
    ("runtime_revision", 1),
    ("evaluation_design", dict(workers=3, threads=16, pilot_groups=64, main_groups=800, seed=20261216, alpha=.05))])
def test_changed_contract_cannot_submit(tmp_path, monkeypatch, key, value):
    mod = launcher()
    directory = tmp_path / "bundle"
    plan = mod.build_bundle(directory)
    plan[key] = value
    plan["plan_sha256"] = mod.plan_digest(plan)
    (directory / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Invalid plan cannot call cloud"))
    with pytest.raises(ValueError, match="pinned 12h"):
        mod.submit_prepared(directory)


def test_staged_inputs_use_exact_generations_and_never_overwrite(tmp_path):
    mod = launcher()
    plan = mod.build_bundle(tmp_path / "bundle")
    commands = mod.submission_commands(tmp_path / "bundle", plan)
    assert commands[0][-1].endswith("/launch.json")
    assert commands[-1][:4] == ["gcloud", "batch", "jobs", "submit"]
    for command in commands[:-1]:
        assert command[:4] == ["gcloud", "storage", "cp", "--if-generation-match=0"]
    for command, (name, record) in zip(commands[1:4], mod.SOURCE_OBJECTS.items()):
        assert command[4] == plan["source_uri"] + "/" + name + "#" + record["generation"]
        assert command[5] == plan["uri"] + "/inputs/" + name


def test_duplicate_job_or_changed_bundle_cannot_submit(tmp_path, monkeypatch):
    mod = launcher()
    directory = tmp_path / "bundle"
    plan = mod.build_bundle(directory)
    monkeypatch.setattr(mod, "verify_remote_manifest", lambda plan: None)
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps([
        {"name": "projects/p/locations/us-central1/jobs/" + plan["job_name"]}])))
    with pytest.raises(ValueError, match="already exists"):
        mod.submit_prepared(directory)
    (directory / "source.tar.gz").write_bytes(b"changed")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Changed bundle cannot call cloud"))
    with pytest.raises(ValueError, match="Prepared bundle changed"):
        mod.submit_prepared(directory)


def test_existing_prefix_and_manifest_mismatch_fail_closed(tmp_path, monkeypatch):
    mod = launcher()
    plan = mod.build_bundle(tmp_path / "bundle")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"wrong source"))
    with pytest.raises(ValueError, match="differs from pinned"):
        mod.verify_remote_manifest(plan)
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="existing-object", stderr=""))
    with pytest.raises(ValueError, match="already contains objects"):
        mod.verify_empty_prefix(plan)


def test_snapshot_excludes_weights_logs_and_partial_journal_records(tmp_path):
    output, snapshot = tmp_path / "results", tmp_path / "snapshot"
    output.mkdir()
    for name in cloud.ANALYTICS_FILES:
        (output / name).write_text('{"complete":true}\n')
    (output / "main.jsonl").write_text('{"complete":true}\n{"incomplete":')
    for name in ("P368.pkl", "source.tar.gz", "batch-run.log", "weights.json", "pilot.json", "pilot.jsonl"):
        (output / name).write_text("excluded")
    cloud.snapshot_analytics(output, snapshot)
    assert {path.name for path in snapshot.iterdir()} == set(cloud.ANALYTICS_FILES)
    assert (snapshot / "main.jsonl").read_text() == '{"complete":true}\n'


def test_runtime_deducts_setup_and_verification_within_twelve_hours(tmp_path, monkeypatch):
    @contextmanager
    def publication(workspace, uri):
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = {}
        yield output, status, lambda value: status.update(status=value)
    monkeypatch.setattr(cloud, "publication", publication)
    downloaded = []
    def download(source, root, **kwargs):
        downloaded.append(kwargs["download_uri"])
        return tmp_path / "P368.pkl", {"policy_sha256": "fixture"}
    monkeypatch.setattr(cloud, "download_policy", download)
    clock = [100000.]
    monkeypatch.setattr(cloud.time, "time", lambda: clock[0])
    monkeypatch.setenv("PARALLEL_SEARCH_TASK_STARTED_UNIX", str(100000 - 3600))
    warmed = []
    def verify():
        clock[0] += 120
        return {"status": "VERIFIED"}
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setitem(sys.modules, "hunl_escher.parallel_range_search", SimpleNamespace(
        warmup_compiled=lambda: warmed.append(True) or {"backend": "native"}, verify_backend=verify))
    def evaluate(checkpoint, output, **kwargs):
        assert warmed
        assert kwargs["max_seconds"] == 11 * 3600 - 120 - 900
        assert kwargs["pilot_groups"] == 0 and kwargs["main_groups"] == 864
        assert kwargs["workers"] == 3 and kwargs["threads"] == 16
        assert kwargs["configurations"] == cloud.policy_configurations()
        return dict(status="INCOMPLETE_TIME_LIMIT", completed_main_groups=100,
                    workers_stopped=True, exploratory=True)
    monkeypatch.setitem(sys.modules, "hunl_escher.parallel_search_evaluate", SimpleNamespace(run_evaluation=evaluate))
    status = cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output")
    assert downloaded == ["gs://test/output/inputs"]
    assert status["status"] == "INCOMPLETE_TIME_LIMIT" and status["evaluation"]["workers_stopped"]


def test_expired_setup_skips_model_download_and_evaluation(tmp_path, monkeypatch):
    @contextmanager
    def publication(workspace, uri):
        status = {}
        yield tmp_path, status, lambda value: status.update(status=value)
    monkeypatch.setattr(cloud, "publication", publication)
    monkeypatch.setattr(cloud.time, "time", lambda: 100000.)
    monkeypatch.setenv("PARALLEL_SEARCH_TASK_STARTED_UNIX", "50000")
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("Expired task cannot download"))
    status = cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"


@pytest.mark.parametrize("kwargs", [dict(workers=4), dict(threads=8), dict(task_max_seconds=13 * 3600)])
def test_unapproved_resources_fail_before_download(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("No download"))
    with pytest.raises(ValueError, match="three matches"):
        cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output", **kwargs)


def test_config_contract_matches_runtime_dataclasses():
    from hunl_escher.parallel_search_evaluate import default_configurations
    assert cloud.policy_configurations() == default_configurations()
