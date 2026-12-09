"""No live API calls: bounded worker budgets and recoverable publication."""
import json
from pathlib import Path
import signal
import threading

import pytest

from hunl_escher import advanced_slumbot, advanced_slumbot_cloud as cloud
from hunl_escher.train import write_json


def test_snapshot_contains_only_analysis_and_audit_complete_lines(tmp_path):
    output, snapshot = tmp_path / "output", tmp_path / "snapshot"
    for name in cloud.ANALYTICS_FILES + cloud.AUDIT_FILES:
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'{"complete":true}\n')
    (output / "benchmark/hands.jsonl").write_bytes(b'{"complete":true}\n{"partial":')
    (output / "benchmark/hand_results.jsonl").write_bytes(b'{"complete":true}\n{"partial":')
    (output / "benchmark/decision_times.jsonl").write_bytes(b'{"complete":true}\n{"partial":')
    for name in ("P368.pkl", "source.tar.gz", "batch-run.log", "weights.json", "benchmark/private.json"):
        (output / name).write_bytes(b"not analysis")
    cloud.snapshot_results(output, snapshot)
    assert sorted(str(p.relative_to(snapshot)) for p in snapshot.rglob("*") if p.is_file()) == sorted(
        cloud.ANALYTICS_FILES + cloud.AUDIT_FILES)
    for name in ("benchmark/hands.jsonl", "benchmark/hand_results.jsonl", "benchmark/decision_times.jsonl"):
        assert (snapshot / name).read_bytes() == b'{"complete":true}\n'
    assert "benchmark/hands.jsonl" not in cloud.ANALYTICS_FILES


@pytest.mark.parametrize("directory_link", [False, True])
def test_snapshot_rejects_symlink_results(tmp_path, directory_link):
    output, secret = tmp_path / "output", tmp_path / "secret"
    output.mkdir()
    secret.mkdir()
    (secret / "report.json").write_text("secret")
    if directory_link:
        (output / "benchmark").symlink_to(secret, target_is_directory=True)
    else:
        (output / "benchmark").mkdir()
        (output / "benchmark/report.json").symlink_to(secret / "report.json")
    with pytest.raises(ValueError, match="symbolic"):
        cloud.snapshot_results(output, tmp_path / "snapshot")


def test_snapshot_reads_status_before_reports_and_reports_before_journals(tmp_path, monkeypatch):
    output, snapshot = tmp_path / "output", tmp_path / "snapshot"
    for name in cloud.ANALYTICS_FILES + cloud.AUDIT_FILES:
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}\n')
    opened = []
    original = Path.open
    def capture(path, mode="r", *args, **kwargs):
        if mode == "rb":
            opened.append(str(path.relative_to(output)))
        return original(path, mode, *args, **kwargs)
    monkeypatch.setattr(Path, "open", capture)
    cloud.snapshot_results(output, snapshot)
    assert opened[0] == "cloud_status.json"
    assert opened.index("benchmark/report.json") < opened.index("benchmark/hand_results.jsonl")
    assert opened.index("benchmark/report.json") < opened.index("benchmark/hands.jsonl")
    assert opened.index("benchmark/report.json") < opened.index("benchmark/decision_times.jsonl")


def test_periodic_and_failure_publication_puts_final_status_last(tmp_path, monkeypatch):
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
    assert any(name == "advanced-slumbot-publisher" for name, _ in calls)
    assert calls[-2][1][0] == "rsync"
    assert calls[-1][1][0] == "cp" and calls[-1][1][-1].endswith("/cloud_status.json")
    results = tmp_path / "worker/results"
    assert json.loads((results / "cloud_status.json").read_text())["status"] == "FAILED"
    report = json.loads((results / "benchmark/report.json").read_text())
    assert report["status"] == "FAILED" and report["play_started"] is False
    assert report["fresh_hand_attempts"] == report["completed_pilot_hands"] == 0
    assert report["estimate"] is None
    assert report["decision_timing"] == report["completed_decision_timing"] == advanced_slumbot.empty_decision_timing()
    assert report["decision_timing"]["count"] == 0
    assert report["decision_timing"]["max_seconds"] is None


def test_publication_preserves_benchmark_failure_report_and_requires_final_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "storage", lambda *args: None)
    report = dict(status="INCOMPLETE_UNRESOLVED_HAND", fresh_hand_attempts=2,
                  completed_confirmation_hands=1, completed_pilot_hands=0)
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
    monkeypatch.delenv("ADVANCED_SLUMBOT_TASK_STARTED_UNIX", raising=False)
    monkeypatch.setattr(cloud.time, "time", lambda: 400000.)
    def download(source, root, *, policy_hours):
        assert source == cloud.benchmark_profile(368)["uri"]
        assert policy_hours == 368
        root.mkdir()
        return root
    monkeypatch.setattr(cloud, "download_policy", download)
    return tmp_path / "worker", cloud.benchmark_profile(368)["uri"], "gs://test/output"


def test_worker_preserves_no_pilot_design_and_reduces_budget_for_setup(worker, monkeypatch):
    monkeypatch.setenv("ADVANCED_SLUMBOT_TASK_STARTED_UNIX", str(400000 - 6 * 3600))
    report = dict(status="INCOMPLETE_TIME_LIMIT", completed_confirmation_hands=2300,
        completed_pilot_hands=0, fresh_hand_attempts=2300,
        search_diagnostics={"searched_decisions": 900}, estimate={"mean_bb100": 12.},
        decision_timing=dict(count=3, mean_seconds=15.5, median_seconds=1., min_seconds=.1,
            max_seconds=45.4, over_limit_count=1, returned_count=2, failed_count=1,
            limit_seconds=45.),
        completed_decision_timing=dict(count=2, mean_seconds=.55, median_seconds=.55,
            min_seconds=.1, max_seconds=1., over_limit_count=0, returned_count=2,
            failed_count=0, limit_seconds=45.))
    def benchmark(root, output, **kwargs):
        assert root == worker[0] / "policy"
        assert kwargs == dict(max_seconds=93.75 * 3600)
        output.mkdir()
        write_json(output / "report.json", report)
        return report
    monkeypatch.setattr(advanced_slumbot, "run_benchmark", benchmark)
    status = cloud.run_worker(*worker)
    assert status["status"] == report["status"]
    assert status["benchmark"] == report
    assert status["design"]["pilot_hands"] == 0
    assert status["design"]["confirmation_hands"] == status["design"]["total_hand_cap"] == 8000
    assert status["search_configuration"]["seed"] == 20261206
    assert status["search_configuration"]["max_decision_seconds"] == 30
    assert status["decision_limit_seconds"] == 45
    assert status["decision_finish_reserve_seconds"] == 15
    verification = json.loads((worker[0] / "results/source_verification.json").read_text())
    assert verification["policy_sha256"] == cloud.benchmark_profile(368)["policy_sha256"]
    assert verification["outer_iteration"] == 17331


def test_worker_setup_exhaustion_publishes_explicit_zero_play_report(worker, monkeypatch):
    monkeypatch.setenv("ADVANCED_SLUMBOT_TASK_STARTED_UNIX", str(400000 - 100 * 3600))
    monkeypatch.setattr(advanced_slumbot, "run_benchmark", lambda *a, **k: pytest.fail("No live play after setup cap"))
    result = cloud.run_worker(*worker)
    assert result["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    report = json.loads((worker[0] / "results/benchmark/report.json").read_text())
    assert report["status"] == "INCOMPLETE_SETUP_TIME_LIMIT" and report["fresh_hand_attempts"] == 0
    assert report["decision_timing"] == report["completed_decision_timing"] == advanced_slumbot.empty_decision_timing()


@pytest.mark.parametrize("kwargs", [dict(workers=2), dict(max_hours=24), dict(task_max_hours=101)])
def test_worker_rejects_changed_resource_contract_before_cloud(worker, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("No cloud for changed contract"))
    with pytest.raises(ValueError, match="one worker"):
        cloud.run_worker(*worker, **kwargs)
    assert not worker[0].exists()


@pytest.mark.parametrize("timestamp", ["nan", "inf", "400002"])
def test_worker_rejects_invalid_task_start(worker, timestamp, monkeypatch):
    monkeypatch.setenv("ADVANCED_SLUMBOT_TASK_STARTED_UNIX", timestamp)
    with pytest.raises(ValueError, match="timestamp"):
        cloud.run_worker(*worker)


def test_sigterm_arms_bounded_finalize_and_restores_handlers(monkeypatch):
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


def test_storage_retries_are_bounded_and_never_include_game_requests(monkeypatch):
    captured = []
    monkeypatch.setattr(cloud, "run_transfer", lambda command, **kwargs: captured.append((command, kwargs)))
    cloud.storage("cp", "source", "destination")
    assert captured == [(["gcloud", "storage", "cp", "source", "destination"], dict(timeout=120))]
