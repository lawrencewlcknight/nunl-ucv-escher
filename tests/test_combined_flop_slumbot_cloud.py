"""Bounded setup, analytical publication, truthful partial completion."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from hunl_escher import combined_flop_slumbot_cloud as cloud


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    clock, calls = [100000.], []

    @contextmanager
    def publication(workspace, uri):
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = {}
        yield output, status, lambda value: status.update(status=value)

    monkeypatch.setattr(cloud, "publication", publication)
    monkeypatch.setattr(cloud.time, "time", lambda: clock[0])
    monkeypatch.setenv("COMBINED_FLOP_SLUMBOT_TASK_STARTED_UNIX", str(clock[0] - 3600))
    monkeypatch.setattr(cloud.config, "verify_tested_sources", lambda: dict(status="VERIFIED", fixture=True))

    def download(source, root, **kwargs):
        calls.append(("download", kwargs["download_uri"]))
        clock[0] += 120
        return Path(root) / "P368.pkl", {"policy_sha256": "fixture"}

    monkeypatch.setattr(cloud, "download_policy", download)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: calls.append(("torch", n))))
    return SimpleNamespace(clock=clock, calls=calls, workspace=tmp_path / "worker")


def install_benchmark(monkeypatch, callback):
    monkeypatch.setitem(sys.modules, "hunl_escher.combined_flop_slumbot", SimpleNamespace(run_benchmark=callback))


def test_fixed_budget_and_four_workers_reach_runner(runtime, monkeypatch):
    def benchmark(experiment, output, **kwargs):
        assert experiment == runtime.workspace / "policy"
        assert output == runtime.workspace / "results/benchmark"
        assert kwargs == dict(max_seconds=64800, workers=4, setup_deadline_unix=107200., hard_deadline_unix=171100.)
        assert runtime.calls == [("download", "gs://test/output/inputs"), ("torch", 1)]
        return dict(status="INCOMPLETE_TIME_LIMIT", completed_confirmation_hands=1234, workers_stopped=True)
    install_benchmark(monkeypatch, benchmark)
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_TIME_LIMIT"
    assert status["benchmark"]["completed_confirmation_hands"] == 1234
    assert status["benchmark"]["workers_stopped"]
    assert status["machine"] == "c4-standard-48" and status["machine_vcpus"] == 48
    assert status["cpu_milli"] == 48000 and status["memory_mib"] == 180000
    assert status["workers"] == 4 and status["native_threads_per_worker"] == 12
    assert status["total_native_threads"] == 48 and status["cpu_affinity_mode"] == "disjoint_12_vcpu_per_worker"
    assert status["benchmark_max_seconds"] == 64800 and status["task_max_seconds"] == 75600
    assert status["publication_reserve_seconds"] == 900
    verification = json.loads((runtime.workspace / "results/tested_source_verification.json").read_text())
    assert verification["status"] == "VERIFIED"


def test_delayed_setup_reduces_allowance_and_keeps_publication_reserve(runtime, monkeypatch):
    monkeypatch.setenv("COMBINED_FLOP_SLUMBOT_TASK_STARTED_UNIX", str(runtime.clock[0] - 2.9 * 3600))
    observed = []
    install_benchmark(monkeypatch, lambda *a, **kw: observed.append(kw) or dict(status="INCOMPLETE_TIME_LIMIT"))
    cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert observed[0]["max_seconds"] == pytest.approx(18.1 * 3600 - 120 - 900)
    assert observed[0]["hard_deadline_unix"] == 164260.
    assert observed[0]["setup_deadline_unix"] == 100360.


def test_expired_setup_skips_source_and_policy(runtime, monkeypatch):
    runtime.clock[0] += 100000
    monkeypatch.setattr(cloud.config, "verify_tested_sources", lambda: pytest.fail("No source processing after cap"))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT" and not runtime.calls


def test_download_exhaustion_skips_benchmark(runtime, monkeypatch):
    monkeypatch.setenv("COMBINED_FLOP_SLUMBOT_TASK_STARTED_UNIX", str(runtime.clock[0] - cloud.SETUP_MAX_SECONDS + 100))
    install_benchmark(monkeypatch, lambda *a, **k: pytest.fail("No live play after setup cap"))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert len(runtime.calls) == 1


def test_changed_tested_sources_prevent_model_download(runtime, monkeypatch):
    def changed():
        raise ValueError("Tested compiled-search source changed")
    monkeypatch.setattr(cloud.config, "verify_tested_sources", changed)
    with pytest.raises(ValueError, match="source changed"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert not runtime.calls


@pytest.mark.parametrize("kwargs", [dict(workers=3), dict(threads=8), dict(task_max_seconds=86400)])
def test_resource_changes_fail_before_download(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("No download"))
    with pytest.raises(ValueError, match="four workers"):
        cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output", **kwargs)


@pytest.mark.parametrize("timestamp", ["nan", "inf", "200000"])
def test_invalid_start_timestamp_rejected(runtime, monkeypatch, timestamp):
    monkeypatch.setenv("COMBINED_FLOP_SLUMBOT_TASK_STARTED_UNIX", timestamp)
    with pytest.raises(ValueError, match="timestamp"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert not runtime.calls


@pytest.mark.parametrize("protected", cloud.PROTECTED_OUTPUT_URIS)
def test_protected_runs_and_ancestors_cannot_be_written(protected):
    for output in (protected, protected + "/nested", protected.rsplit("/", 1)[0]):
        with pytest.raises(ValueError, match="protected prior"):
            cloud.validate_destination("gs://source/model", output)


def test_snapshot_and_download_exclude_weights_logs_and_private_audit(tmp_path):
    output, snapshot = tmp_path / "results", tmp_path / "snapshot"
    output.mkdir()
    for name in (*cloud.ANALYTICS_FILES, *cloud.AUDIT_FILES):
        path = output / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text('{"complete":true}\n')
    (output / "benchmark/hand_results.jsonl").write_text('{"complete":true}\n{"partial":')
    for name in ("P368.pkl", "source.tar.gz", "batch-run.log", "token.json"):
        (output / name).write_text("excluded")
    cloud.snapshot_results(output, snapshot)
    names = {str(path.relative_to(snapshot)) for path in snapshot.rglob("*") if path.is_file()}
    assert names == set(cloud.ANALYTICS_FILES + cloud.AUDIT_FILES)
    assert (snapshot / "benchmark/hand_results.jsonl").read_text() == '{"complete":true}\n'
    assert "benchmark/backend_verification.json" in cloud.DOWNLOAD_FILES
    assert not set(cloud.AUDIT_FILES) & set(cloud.DOWNLOAD_FILES)
    assert not {"batch-run.log", "P368.pkl", "token.json"} & set(cloud.DOWNLOAD_FILES)


def test_snapshot_rejects_symlinked_parent(tmp_path):
    output = tmp_path / "results"
    output.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (output / "benchmark").symlink_to(elsewhere, target_is_directory=True)
    (elsewhere / "report.json").write_text('{}\n')
    with pytest.raises(ValueError, match="symbolic links"):
        cloud.snapshot_results(output, tmp_path / "snapshot")


def test_publication_completion_marker_follows_reports(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cloud, "storage", lambda *args: calls.append(args))
    with cloud.publication(tmp_path / "worker", "gs://test/output") as (output, status, stage):
        cloud.write_json(output / "benchmark/report.json", {"status": "COMPLETE", "completed_confirmation_hands": 4000})
        stage("COMPLETE")
    assert calls[0][0] == "rsync"
    assert calls[-1][0] == "cp" and calls[-1][-1] == "gs://test/output/cloud_status.json"
    assert status["status"] == "COMPLETE"


def test_final_publication_failure_is_never_complete(tmp_path, monkeypatch):
    calls = []
    def storage(*args):
        calls.append(args)
        if args[0] == "rsync":
            raise TimeoutError("fixture transfer timeout")
    monkeypatch.setattr(cloud, "storage", storage)
    with pytest.raises(TimeoutError):
        with cloud.publication(tmp_path / "worker", "gs://test/output") as (output, status, stage):
            cloud.write_json(output / "benchmark/report.json", {"status": "COMPLETE", "completed_confirmation_hands": 4000})
            stage("COMPLETE")
    report = json.loads((output / "benchmark/report.json").read_text())
    marker = json.loads((output / "cloud_status.json").read_text())
    assert report["status"] == marker["status"] == "FAILED_PUBLICATION"
    assert report["benchmark_status"] == "COMPLETE" and report["completed_confirmation_hands"] == 4000
    assert len(calls) == 2 and calls[-1][0] == "cp"


def test_setup_exception_publishes_explicit_zero_hand_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "storage", lambda *a: None)
    with pytest.raises(ValueError):
        with cloud.publication(tmp_path / "worker", "gs://test/output"):
            raise ValueError("fixture setup failure")
    report = json.loads((tmp_path / "worker/results/benchmark/report.json").read_text())
    assert report["status"] == "FAILED" and report["completed_confirmation_hands"] == 0
    assert report["workers_stopped"] and not report["play_started"]


@pytest.mark.parametrize("report", [None, {}, {"status": None}])
def test_missing_completion_status_rejected(runtime, monkeypatch, report):
    install_benchmark(monkeypatch, lambda *a, **k: report)
    with pytest.raises(ValueError, match="explicit completion status"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
