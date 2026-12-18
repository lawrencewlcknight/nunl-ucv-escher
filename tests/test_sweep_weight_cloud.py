"""Fixed diagnostic resources, immutable preparation and truthful publication."""
from contextlib import contextmanager
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from hunl_escher import sweep_weight_cloud as cloud


@pytest.fixture
def launcher(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    spec = importlib.util.spec_from_file_location("sweep_weight_launcher", root / "tools/launch_sweep_weight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundle_is_offline_pinned_and_bounded(tmp_path, monkeypatch, launcher):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Offline preparation called cloud"))
    directory = tmp_path / "bundle"
    plan = launcher.build_bundle(directory)
    assert launcher.validate_prepared(directory) == plan
    assert (plan["job_name"], plan["project"], plan["region"]) == (
        "hunl-p368-sweep-weight-20261218", "praxis-citron-391817", "us-central1")
    assert plan["evaluation_design"] == dict(positions=48, sweep_budgets=[64, 128, 512],
        mixtures=[0., .5, 2 / 3, .875, 1.], samples=4096, seed=20261228,
        position_max_seconds=900.)
    assert (plan["workers"], plan["native_threads_per_worker"]) == (2, 12)
    assert plan["diagnostic_max_seconds"] == 43200 and plan["task_max_seconds"] == 57600
    assert plan["setup_max_seconds"] + plan["diagnostic_max_seconds"] + plan["finalization_reserve_seconds"] == plan["task_max_seconds"]
    assert not plan["live_agent_benchmark"] and not plan["historical_results_pooled"]
    assert plan["download_files"] == list(cloud.ANALYTICS_FILES)
    assert "decision_soft_limit_seconds" not in plan
    job = json.loads((directory / "job.json").read_text())
    task = job["taskGroups"][0]["taskSpec"]
    assert task["maxRunDuration"] == "57600s" and task["maxRetryCount"] == 0
    assert task["computeResource"] == dict(cpuMilli=24000, memoryMib=84000)
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "c4-standard-24"
    assert job["allocationPolicy"]["location"] == {"allowedLocations": ["regions/us-central1"]}
    script = (directory / "run.sh").read_text()
    assert "hunl_escher.sweep_weight_cloud" in script
    assert "timeout --signal=TERM --kill-after=15s 57585s" in script
    assert script.index("SWEEP_WEIGHT_TASK_STARTED_UNIX") < script.index("apt-get")
    assert "build-essential" in script and "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in script
    assert "kill -TERM \"$SWEEP_WEIGHT_WORKER_PID\"" in script
    commands = plan["commands"]
    assert all(command[:4] == ["gcloud", "storage", "cp", "--if-generation-match=0"] for command in commands[:-1])
    assert commands[-1][:4] == ["gcloud", "batch", "jobs", "submit"]
    for command, (name, record) in zip(commands[1:4], launcher.SOURCE_OBJECTS.items()):
        assert command[4] == plan["source_uri"] + "/" + name + "#" + record["generation"]
    with tarfile.open(directory / "source.tar.gz") as archive:
        names = archive.getnames()
    assert launcher.REQUIRED_SOURCE_FILES.issubset(names)
    assert not any(name.startswith("outputs/") or name.endswith((".pkl", ".log", ".so", ".env")) for name in names)


def test_prepare_without_site_packages_and_shell_is_valid(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-S", str(root / "tools/launch_sweep_weight.py"),
        "--output", str(tmp_path / "bundle")], check=True, capture_output=True, text=True)
    subprocess.run(["bash", "-n", str(tmp_path / "bundle/run.sh")], check=True)


@pytest.mark.parametrize("filename", ["launch.json", "source.tar.gz", "job.json", "run.sh"])
def test_tampered_bundle_never_calls_cloud(tmp_path, monkeypatch, launcher, filename):
    directory = tmp_path / "bundle"
    launcher.build_bundle(directory)
    if filename == "launch.json":
        plan = json.loads((directory / filename).read_text())
        plan["cleanup"] += " changed"
        (directory / filename).write_text(json.dumps(plan))
    else:
        with (directory / filename).open("ab") as handle:
            handle.write(b"changed")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Tampered bundle called cloud"))
    with pytest.raises(ValueError, match="changed|differs"):
        launcher.submit_prepared(directory)


@pytest.mark.parametrize("field,value", [("workers", 3), ("native_threads_per_worker", 8),
    ("task_max_seconds", 86400), ("diagnostic_max_seconds", 46800), ("max_retry_count", 1),
    ("project", "other-project"), ("expected_policy_sha256", "0" * 64),
    ("evaluation_design", {}), ("live_agent_benchmark", True)])
def test_rehashed_changed_contract_rejected(tmp_path, monkeypatch, launcher, field, value):
    directory = tmp_path / "bundle"
    plan = launcher.build_bundle(directory)
    plan[field] = value
    plan["plan_sha256"] = launcher.plan_digest(plan)
    (directory / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Changed contract called cloud"))
    with pytest.raises(ValueError, match="pinned"):
        launcher.submit_prepared(directory)


def test_existing_local_bundle_not_overwritten(tmp_path, launcher):
    directory = tmp_path / "bundle"
    launcher.build_bundle(directory)
    original = (directory / "launch.json").read_bytes()
    with pytest.raises(FileExistsError):
        launcher.build_bundle(directory)
    assert (directory / "launch.json").read_bytes() == original


@pytest.mark.parametrize("protected", cloud.PROTECTED_OUTPUT_URIS)
def test_protected_destinations_rejected(tmp_path, launcher, protected):
    for destination in (protected, protected + "/nested", protected.rsplit("/", 1)[0]):
        with pytest.raises(ValueError, match="protected prior"):
            cloud.validate_destination("gs://source/P368", destination)
    with pytest.raises(ValueError, match="protected prior"):
        launcher.build_bundle(tmp_path / "bundle", run_name=protected.rsplit("/", 1)[-1])
    assert not (tmp_path / "bundle").exists()


def test_duplicate_job_is_not_staged(tmp_path, monkeypatch, launcher):
    directory = tmp_path / "bundle"
    plan = launcher.build_bundle(directory)
    calls = []
    monkeypatch.setattr(launcher, "verify_remote_manifest", lambda _: None)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda _: pytest.fail("No staging after duplicate"))
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([{"name": "projects/test/jobs/" + plan["job_name"]}]))
    monkeypatch.setattr(launcher.subprocess, "run", run)
    with pytest.raises(ValueError, match="already exists"):
        launcher.submit_prepared(directory)
    assert len(calls) == 1 and calls[0][:4] == ["gcloud", "batch", "jobs", "list"]


@pytest.mark.parametrize("unsafe", ["../outside.py", "/absolute.py"])
def test_archive_rejects_unsafe_paths(tmp_path, launcher, unsafe):
    archive = tmp_path / "unsafe.tar.gz"
    with tarfile.open(archive, "w:gz") as packed:
        info = tarfile.TarInfo(unsafe)
        info.size = 1
        packed.addfile(info, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="safe regular"):
        launcher.verify_source_archive(archive)


def test_analytical_allowlist_truncates_partial_records_and_excludes_models(tmp_path):
    output, snapshot = tmp_path / "results", tmp_path / "snapshot"
    output.mkdir()
    for name in cloud.ANALYTICS_FILES:
        (output / name).write_text('{"complete":true}\n')
    (output / "measurements.jsonl").write_text('{"complete":true}\n{"unfinished":')
    for name in ("P368.pkl", "source.tar.gz", "batch-run.log", "private_state.json", "model.pt"):
        (output / name).write_text("excluded")
    cloud.snapshot_analytics(output, snapshot)
    assert {path.name for path in snapshot.iterdir()} == set(cloud.ANALYTICS_FILES)
    assert (snapshot / "measurements.jsonl").read_text() == '{"complete":true}\n'
    (output / "summary.md").unlink()
    (output / "summary.md").symlink_to(tmp_path / "secret")
    with pytest.raises(ValueError, match="symbolic"):
        cloud.snapshot_analytics(output, snapshot)


def test_completion_marker_follows_analytics(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cloud, "storage", lambda *args: calls.append(args))
    with cloud.publication(tmp_path / "worker", "gs://test/output") as (output, status, stage):
        cloud.write_json(output / "summary.json", dict(status="COMPLETE", workers_stopped=True))
        stage("COMPLETE")
    assert calls[0][0] == "rsync"
    assert calls[-1][0] == "cp" and calls[-1][-1].endswith("/cloud_status.json")
    assert status["status"] == "COMPLETE"


def test_failed_final_publication_cannot_be_complete(tmp_path, monkeypatch):
    calls = []
    def storage(*args):
        calls.append(args)
        if args[0] == "rsync":
            raise TimeoutError("fixture")
    monkeypatch.setattr(cloud, "storage", storage)
    with pytest.raises(TimeoutError):
        with cloud.publication(tmp_path / "worker", "gs://test/output") as (output, status, stage):
            cloud.write_json(output / "summary.json", dict(status="COMPLETE", completed_positions=48))
            stage("COMPLETE")
    summary = json.loads((output / "summary.json").read_text())
    marker = json.loads((output / "cloud_status.json").read_text())
    assert summary["status"] == marker["status"] == "FAILED_PUBLICATION"
    assert summary["evaluation_status"] == "COMPLETE" and summary["completed_positions"] == 48
    assert calls[-1][0] == "cp"


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    clock = [100000.]
    calls = []
    @contextmanager
    def publication(workspace, uri):
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = {}
        yield output, status, lambda value: status.update(status=value)
    monkeypatch.setattr(cloud, "publication", publication)
    monkeypatch.setattr(cloud.time, "time", lambda: clock[0])
    monkeypatch.setenv("SWEEP_WEIGHT_TASK_STARTED_UNIX", str(clock[0] - 3600))
    def download(source, root, **kwargs):
        calls.append(("download", kwargs))
        return tmp_path / "P368.pkl", {"policy_sha256": "fixture"}
    monkeypatch.setattr(cloud, "download_policy", download)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: calls.append(("torch", n))))
    return SimpleNamespace(clock=clock, calls=calls, workspace=tmp_path / "worker")


def test_run_uses_separate_fixed_diagnostic_budget(runtime, monkeypatch):
    def evaluate(checkpoint, output, **kwargs):
        assert kwargs == dict(workers=2, threads=12, max_seconds=43200,
            source_metadata=dict(policy_sha256="fixture", status="VERIFIED", verified_unix=100000.))
        return dict(status="COMPLETE", complete_factorial_positions=48,
                    incomplete_position_ids=[], workers_stopped=True)
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_weight_evaluate", SimpleNamespace(run_experiment=evaluate))
    status = cloud.run_worker(runtime.workspace, "gs://source/P368", "gs://test/output")
    assert status["status"] == "COMPLETE" and status["workers_stopped"]
    assert status["evaluation"]["complete_factorial_positions"] == 48
    assert status["evaluation"]["incomplete_position_ids"] == []
    assert runtime.calls == [("download", dict(download_uri="gs://test/output/inputs")), ("torch", 1)]


def test_expired_setup_never_downloads(runtime):
    runtime.clock[0] += 70000
    assert cloud.run_worker(runtime.workspace, "gs://source/P368", "gs://test/output")["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert not runtime.calls


@pytest.mark.parametrize("stopped", [False, None, 1])
def test_verified_shutdown_required(runtime, monkeypatch, stopped):
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_weight_evaluate", SimpleNamespace(
        run_experiment=lambda *a, **k: dict(status="COMPLETE", workers_stopped=stopped)))
    status = cloud.run_worker(runtime.workspace, "gs://source/P368", "gs://test/output")
    assert status["status"] == "FAILED_WORKER_STOP" and not status["workers_stopped"]


@pytest.mark.parametrize("status", ["INCOMPLETE", "FAILED"])
def test_noncompletion_exits_unsuccessfully(tmp_path, monkeypatch, status):
    monkeypatch.setattr(cloud, "run_worker", lambda **kwargs: {"status": status})
    with pytest.raises(SystemExit) as error:
        cloud.main(["--workspace", str(tmp_path), "--source-uri", "gs://source/P368", "--output-uri", "gs://test/output"])
    assert error.value.code == 1
