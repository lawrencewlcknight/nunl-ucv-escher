"""Offline checks for the four-worker contract and recoverable cloud results."""
import json
import signal
import threading

import pytest

from hunl_escher import parallel_slumbot, parallel_slumbot_cloud as cloud
from hunl_escher import p128_benchmark_cloud as policy_cloud
from hunl_escher.checkpointing import sha256_file
from hunl_escher.train import write_json


def test_snapshot_allowlist_excludes_models_logs_and_worker_private_files(tmp_path):
    output, snapshot = tmp_path / "output", tmp_path / "snapshot"
    for name in cloud.ANALYTICS_FILES + cloud.AUDIT_FILES:
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'{"complete":true}\n')
    for name in ("benchmark/hand_results.jsonl", "benchmark/decision_times.jsonl", "benchmark/hands.jsonl"):
        (output / name).write_bytes(b'{"complete":true}\n{"partial":')
    for name in ("P368.pkl", "source.tar.gz", "batch-run.log", "benchmark/private.json"):
        (output / name).write_bytes(b"not analysis")
    cloud.snapshot_results(output, snapshot)
    assert sorted(str(p.relative_to(snapshot)) for p in snapshot.rglob("*") if p.is_file()) == sorted(
        cloud.ANALYTICS_FILES + cloud.AUDIT_FILES)
    assert "benchmark/hands.jsonl" not in cloud.ANALYTICS_FILES
    for name in ("benchmark/hand_results.jsonl", "benchmark/decision_times.jsonl", "benchmark/hands.jsonl"):
        assert (snapshot / name).read_bytes() == b'{"complete":true}\n'


def test_setup_failure_publishes_correct_experiment_and_status_last(tmp_path, monkeypatch):
    calls, uploaded = [], threading.Event()
    def transfer(*args):
        calls.append((threading.current_thread().name, args))
        if args[0] == "cp":
            uploaded.set()
    monkeypatch.setattr(cloud, "storage", transfer)
    with pytest.raises(RuntimeError, match="setup failed"):
        with cloud.publication(tmp_path / "worker", "gs://test/output", interval=.01):
            assert uploaded.wait(2)
            raise RuntimeError("setup failed")
    assert any(name == "parallel-slumbot-publisher" for name, _ in calls)
    assert calls[-2][1][0] == "rsync"
    assert calls[-1][1][0] == "cp" and calls[-1][1][-1].endswith("/cloud_status.json")
    results = tmp_path / "worker/results"
    report = json.loads((results / "benchmark/report.json").read_text())
    design = json.loads((results / "benchmark/design.json").read_text())
    assert report["status"] == "FAILED" and report["play_started"] is False
    assert report["experiment"] == parallel_slumbot.EXPERIMENT
    assert report["fresh_hand_attempts"] == report["completed_pilot_hands"] == 0
    assert report["workers"] == design["session_count"] == 4
    assert design["total_hand_cap"] == 8000 and design["global_max_http_in_flight"] == 1
    assert report["decision_timing"] == parallel_slumbot.empty_decision_timing()
    assert report["decision_timing"]["limit_seconds"] == 75
    assert report["estimate"] is None


def test_publication_preserves_partial_report_and_final_upload_is_required(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "storage", lambda *args: None)
    report = dict(status="INCOMPLETE_UNRESOLVED_HAND", fresh_hand_attempts=6,
                  completed_confirmation_hands=2, completed_pilot_hands=0)
    with pytest.raises(KeyboardInterrupt):
        with cloud.publication(tmp_path / "worker", "gs://test/output") as (output, _, stage):
            (output / "benchmark").mkdir()
            write_json(output / "benchmark/report.json", report)
            stage("BENCHMARK")
            raise KeyboardInterrupt()
    assert json.loads((tmp_path / "worker/results/benchmark/report.json").read_text()) == report
    assert json.loads((tmp_path / "worker/results/cloud_status.json").read_text())["status"] == "INTERRUPTED"
    def fail(*args):
        raise RuntimeError("publication failed")
    monkeypatch.setattr(cloud, "storage", fail)
    with pytest.raises(RuntimeError, match="publication failed"):
        with cloud.publication(tmp_path / "other", "gs://test/output") as (_, _, stage):
            stage("COMPLETE")


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "storage", lambda *args: None)
    monkeypatch.delenv("PARALLEL_SLUMBOT_TASK_STARTED_UNIX", raising=False)
    monkeypatch.setattr(cloud.time, "time", lambda: 400000.)
    def download(source, root, *, policy_hours, download_uri):
        assert source == cloud.benchmark_profile(368)["uri"] and policy_hours == 368
        assert download_uri == "gs://test/output/inputs"
        root.mkdir()
        return root
    monkeypatch.setattr(cloud, "download_policy", download)
    return tmp_path / "worker", cloud.benchmark_profile(368)["uri"], "gs://test/output"


def test_worker_calls_four_worker_runner_with_remaining_budget(worker, monkeypatch):
    monkeypatch.setenv("PARALLEL_SLUMBOT_TASK_STARTED_UNIX", str(400000 - 6 * 3600))
    report = dict(status="INCOMPLETE_TIME_LIMIT", completed_confirmation_hands=2300,
        completed_pilot_hands=0, fresh_hand_attempts=2304, workers=4,
        unresolved_hand_attempts=[1, 2, 3, 4], estimate={"mean_bb100": 12.})
    def benchmark(root, output, **kwargs):
        assert root == worker[0] / "policy"
        assert kwargs == dict(max_seconds=93.75 * 3600, workers=4)
        output.mkdir()
        write_json(output / "report.json", report)
        return report
    monkeypatch.setattr(parallel_slumbot, "run_benchmark", benchmark)
    status = cloud.run_worker(*worker)
    assert status["status"] == report["status"] and status["benchmark"] == report
    assert status["workers"] == 4 and status["torch_threads_per_worker"] == 1
    assert status["design"]["pilot_hands"] == 0
    assert status["design"]["confirmation_hands"] == 8000
    verification = json.loads((worker[0] / "results/source_verification.json").read_text())
    assert verification["policy_sha256"] == cloud.benchmark_profile(368)["policy_sha256"]
    assert verification["outer_iteration"] == 17331
    assert verification["source_uri"] == worker[1]
    assert verification["download_uri"] == worker[2] + "/inputs"


@pytest.mark.parametrize("corrupt", [None, "continuation.json", "P368.pkl"])
def test_worker_uses_staged_inputs_and_rejects_corruption_before_deserialize_or_play(
        tmp_path, monkeypatch, corrupt):
    artifacts = {name: name.encode() for name in ("continuation.json", "P368.json", "P368.pkl")}
    source = tmp_path / "source"
    source.mkdir()
    for name, data in artifacts.items():
        (source / name).write_bytes(data)
    profile = dict(cloud.benchmark_profile(368),
        manifest_sha256=sha256_file(source / "continuation.json"),
        policy_sha256=sha256_file(source / "P368.pkl"))
    monkeypatch.setattr(cloud, "benchmark_profile", lambda hours: profile)
    monkeypatch.setattr(policy_cloud, "benchmark_profile", lambda hours: profile)
    monkeypatch.setattr(cloud, "storage", lambda *a: None)
    monkeypatch.delenv("PARALLEL_SLUMBOT_TASK_STARTED_UNIX", raising=False)
    reads, verified, played = [], [], []
    def transfer(operation, uri, destination):
        assert operation == "cp"
        assert uri.startswith("gs://test/output/inputs/")
        reads.append(uri)
        name = uri.rsplit("/", 1)[1]
        destination.write_bytes(b"corrupt" if name == corrupt else artifacts[name])
    def verify(root, *, policy_hours):
        # This boundary performs metadata validation and model deserialization.
        assert corrupt is None and policy_hours == 368
        verified.append(root)
    def benchmark(root, output, **kwargs):
        assert verified == [root]
        played.append(root)
        output.mkdir()
        report = dict(status="COMPLETE", completed_confirmation_hands=8000)
        write_json(output / "report.json", report)
        return report
    monkeypatch.setattr(policy_cloud, "storage", transfer)
    monkeypatch.setattr(policy_cloud, "verified_candidate", verify)
    monkeypatch.setattr(parallel_slumbot, "run_benchmark", benchmark)
    workspace = tmp_path / "worker"
    if corrupt:
        with pytest.raises(ValueError, match="artifact checksum mismatch"):
            cloud.run_worker(workspace, profile["uri"], "gs://test/output")
        assert not verified and not played
        report = json.loads((workspace / "results/benchmark/report.json").read_text())
        assert report["play_started"] is False and report["fresh_hand_attempts"] == 0
    else:
        assert cloud.run_worker(workspace, profile["uri"], "gs://test/output")["status"] == "COMPLETE"
        assert verified == played == [workspace / "policy"]
    expected_names = ["continuation.json"] if corrupt == "continuation.json" else list(artifacts)
    assert reads == ["gs://test/output/inputs/" + name for name in expected_names]


def test_setup_exhaustion_never_requests_live_hands(worker, monkeypatch):
    monkeypatch.setenv("PARALLEL_SLUMBOT_TASK_STARTED_UNIX", str(400000 - 100 * 3600))
    monkeypatch.setattr(parallel_slumbot, "run_benchmark", lambda *a, **k: pytest.fail("No play after cap"))
    assert cloud.run_worker(*worker)["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    report = json.loads((worker[0] / "results/benchmark/report.json").read_text())
    assert report["fresh_hand_attempts"] == 0 and report["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"


@pytest.mark.parametrize("kwargs", [dict(workers=1), dict(max_hours=24), dict(task_max_hours=101)])
def test_contract_changes_are_rejected_before_cloud(worker, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("Changed contract reached cloud"))
    with pytest.raises(ValueError, match="four workers"):
        cloud.run_worker(*worker, **kwargs)
    assert not worker[0].exists()


@pytest.mark.parametrize("timestamp", ["nan", "inf", "400002"])
def test_invalid_task_start_is_rejected(worker, timestamp, monkeypatch):
    monkeypatch.setenv("PARALLEL_SLUMBOT_TASK_STARTED_UNIX", timestamp)
    with pytest.raises(ValueError, match="timestamp"):
        cloud.run_worker(*worker)


def test_sigterm_arms_bounded_publication_and_restores_handlers(monkeypatch):
    handlers, alarms = {}, []
    def install(number, handler):
        previous = handlers.get(number, signal.SIG_DFL)
        handlers[number] = handler
        return previous
    monkeypatch.setattr(cloud.signal, "signal", install)
    monkeypatch.setattr(cloud.signal, "alarm", alarms.append)
    def interrupted(**kwargs):
        handlers[signal.SIGTERM](signal.SIGTERM, None)
    monkeypatch.setattr(cloud, "run_worker", interrupted)
    with pytest.raises(KeyboardInterrupt):
        cloud.main(["--workspace", "/unused", "--source-uri", "gs://test/source", "--output-uri", "gs://test/out"])
    assert alarms == [900, 0]
    assert handlers[signal.SIGTERM] == handlers[signal.SIGALRM] == signal.SIG_DFL
