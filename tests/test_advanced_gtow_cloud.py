"""Offline cloud contract checks; never fetch credentials or request live hands."""
import json
from io import StringIO
from pathlib import Path
import signal
import subprocess
import threading

import pytest

from hunl_escher import advanced_gtow, advanced_gtow_cloud as cloud
from hunl_escher import gtow_p32_cloud as secret_cloud
from hunl_escher import p128_benchmark_cloud as policy_cloud
from hunl_escher.checkpointing import sha256_file
from hunl_escher.train import write_json


def test_snapshot_contains_only_analysis_and_audit_complete_lines(tmp_path):
    output, snapshot = tmp_path / "output", tmp_path / "snapshot"
    for name in cloud.ANALYTICS_FILES + cloud.AUDIT_FILES:
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'{"complete":true}\n')
        if path.suffix == ".jsonl":
            with path.open("ab") as stream:
                stream.write(b'{"partial":')
    for name in ("P368.pkl", "source.tar.gz", "batch-run.log", "benchmark/private.json"):
        (output / name).write_bytes(b"not analysis")
    cloud.snapshot_results(output, snapshot)
    assert sorted(str(p.relative_to(snapshot)) for p in snapshot.rglob("*") if p.is_file()) == sorted(
        cloud.ANALYTICS_FILES + cloud.AUDIT_FILES)
    assert "benchmark/hands.jsonl" not in cloud.ANALYTICS_FILES
    for name in cloud.ANALYTICS_FILES + cloud.AUDIT_FILES:
        assert (snapshot / name).read_bytes() == b'{"complete":true}\n'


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


def test_setup_failure_publishes_zero_play_and_status_last(tmp_path, monkeypatch):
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
    assert any(name == "advanced-gtow-publisher" for name, _ in calls)
    assert calls[-2][1][0] == "rsync"
    assert calls[-1][1][0] == "cp" and calls[-1][1][-1].endswith("/cloud_status.json")
    results = tmp_path / "worker/results"
    report = json.loads((results / "benchmark/report.json").read_text())
    design = json.loads((results / "benchmark/design.json").read_text())
    assert report["status"] == "FAILED" and report["play_started"] is False
    assert report["experiment"] == advanced_gtow.EXPERIMENT
    assert report["fresh_hand_attempts"] == report["completed_pilot_hands"] == 0
    assert report["workers_stopped"] is True
    assert report["workers"] == design["session_count"] == design["search_workers"] == 4
    assert design["max_concurrent_http_requests"] == 4
    assert design["max_concurrent_http_requests_per_worker"] == 1
    assert design["hands_per_worker"] == report["hands_per_worker"] == 2000
    assert design["request_interval_scope"] == "global_request_start"
    assert design["minimum_request_interval_seconds"] == .5
    assert design["total_hand_cap"] == 8000
    assert design["decision_soft_limit_seconds"] == 60 and design["decision_limit_seconds"] == 75
    assert report["decision_timing"] == advanced_gtow.empty_decision_timing()
    assert report["estimate"] is None


def test_publication_preserves_partial_report_and_final_upload_is_required(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "storage", lambda *args: None)
    report = dict(status="INCOMPLETE_UNRESOLVED_HAND", fresh_hand_attempts=6,
                  completed_confirmation_hands=5, completed_pilot_hands=0,
                  workers_stopped=True)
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
def captured_text(monkeypatch):
    stdout, stderr = StringIO(), StringIO()
    monkeypatch.setattr("sys.stdout", stdout)
    monkeypatch.setattr("sys.stderr", stderr)
    return stdout, stderr


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "storage", lambda *args: None)
    monkeypatch.delenv("ADVANCED_GTOW_TASK_STARTED_UNIX", raising=False)
    monkeypatch.setattr(cloud.time, "time", lambda: 400000.)
    def download(source, root, *, policy_hours, download_uri):
        assert source == cloud.benchmark_profile(368)["uri"] and policy_hours == 368
        assert download_uri == "gs://test/output/inputs"
        root.mkdir()
        return root
    monkeypatch.setattr(cloud, "download_policy", download)
    monkeypatch.setattr(cloud, "read_secret", lambda project, name: "test-secret-not-for-output")
    return tmp_path / "worker", cloud.benchmark_profile(368)["uri"], "gs://test/output"


def test_worker_uses_explicit_secret_project_memory_key_and_remaining_budget(worker, monkeypatch):
    monkeypatch.setenv("GTO_WIZARD_API_KEY", "pre-existing-value")
    monkeypatch.setenv("ADVANCED_GTOW_TASK_STARTED_UNIX", str(400000 - 6 * 3600))
    seen, construction, transfers, clients = [], [], [], []
    def secret(project, name):
        assert "GTO_WIZARD_API_KEY" not in cloud.os.environ
        seen.append((project, name))
        return "test-secret-not-for-output"
    def client(**kwargs):
        construction.append(kwargs)
        instance = object()
        clients.append(instance)
        return instance
    def transfer(*args):
        assert "GTO_WIZARD_API_KEY" not in cloud.os.environ
        transfers.append(args)
    report = dict(status="INCOMPLETE_TIME_LIMIT", completed_confirmation_hands=2300,
        completed_pilot_hands=0, fresh_hand_attempts=2300, workers_stopped=True,
        estimate={"mean_bb100": 12.}, workers=4, hands_per_worker=2000,
        worker_summary=[dict(worker_id=0, completed_hands=600)],
        worker_progress=[600, 600, 600, 500], unresolved_hand_attempts=[False] * 4)
    def benchmark(root, output, *, max_seconds, client_factory):
        assert root == worker[0] / "policy"
        assert max_seconds == 93.75 * 3600
        assert "GTO_WIZARD_API_KEY" not in cloud.os.environ
        created = [client_factory("gtow", ("fold", "call")) for _ in range(4)]
        assert len({id(client) for client in created}) == 4
        assert created == clients
        with pytest.raises(ValueError, match="provider"):
            client_factory("slumbot", ())
        output.mkdir()
        write_json(output / "report.json", report)
        return report
    monkeypatch.setattr(cloud, "read_secret", secret)
    monkeypatch.setattr(cloud, "GTOWizardClient", client)
    monkeypatch.setattr(cloud, "storage", transfer)
    monkeypatch.setattr(advanced_gtow, "run_benchmark", benchmark)
    status = cloud.run_worker(*worker, secret_project="secret-project", gto_secret="specific-secret")
    assert status["status"] == report["status"] and status["benchmark"] == report
    assert seen == [("secret-project", "specific-secret")]
    assert construction == [dict(api_key="test-secret-not-for-output", action_menu=("fold", "call"))] * 4
    assert cloud.os.environ["GTO_WIZARD_API_KEY"] == "pre-existing-value"
    assert transfers and all("test-secret-not-for-output" not in str(row) for row in transfers)
    assert status["workers"] == 4 and status["torch_threads_per_worker"] == 1
    assert status["hands_per_worker"] == 2000
    verification = json.loads((worker[0] / "results/source_verification.json").read_text())
    assert verification["policy_sha256"] == cloud.benchmark_profile(368)["policy_sha256"]
    assert verification["outer_iteration"] == 17331
    assert verification["source_uri"] == worker[1]
    assert verification["download_uri"] == worker[2] + "/inputs"
    for path in (worker[0] / "results").rglob("*.json"):
        assert "test-secret-not-for-output" not in path.read_text()
        assert "pre-existing-value" not in path.read_text()


@pytest.mark.parametrize("inherited", [None, "pre-existing-value"])
def test_failure_restores_environment_and_sanitizes_exception(worker, monkeypatch, inherited, captured_text):
    if inherited is None:
        monkeypatch.delenv("GTO_WIZARD_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GTO_WIZARD_API_KEY", inherited)
    def fail(*args, **kwargs):
        raise RuntimeError("unexpected text: test-secret-not-for-output")
    monkeypatch.setattr(advanced_gtow, "run_benchmark", fail)
    with pytest.raises(RuntimeError, match="sanitized reports") as raised:
        cloud.run_worker(*worker)
    assert "test-secret-not-for-output" not in str(raised.value)
    assert cloud.os.environ.get("GTO_WIZARD_API_KEY") == inherited
    assert "test-secret-not-for-output" not in "".join(stream.getvalue() for stream in captured_text)
    report = json.loads((worker[0] / "results/benchmark/report.json").read_text())
    assert report["status"] == "FAILED" and report["fresh_hand_attempts"] == 0


@pytest.mark.parametrize("stopped", [None, False])
def test_completion_requires_confirmed_search_shutdown(worker, monkeypatch, stopped):
    def benchmark(root, output, **kwargs):
        report = dict(status="COMPLETE", completed_confirmation_hands=8000,
                      workers_stopped=stopped)
        output.mkdir()
        write_json(output / "report.json", report)
        return report
    monkeypatch.setattr(advanced_gtow, "run_benchmark", benchmark)
    with pytest.raises(RuntimeError, match="shutdown"):
        cloud.run_worker(*worker)
    status = json.loads((worker[0] / "results/cloud_status.json").read_text())
    assert status["status"] == "FAILED"


@pytest.mark.parametrize("corrupt", [None, "continuation.json", "P368.pkl"])
def test_worker_rejects_staged_corruption_before_deserialization_secret_or_play(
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
    monkeypatch.delenv("ADVANCED_GTOW_TASK_STARTED_UNIX", raising=False)
    reads, verified, played, secrets = [], [], [], []
    def transfer(operation, uri, destination):
        assert operation == "cp" and uri.startswith("gs://test/output/inputs/")
        reads.append(uri)
        name = uri.rsplit("/", 1)[1]
        destination.write_bytes(b"corrupt" if name == corrupt else artifacts[name])
    def verify(root, *, policy_hours):
        assert corrupt is None and policy_hours == 368
        verified.append(root)
    def secret(project, name):
        assert verified
        secrets.append(name)
        return "not-exported"
    def benchmark(root, output, **kwargs):
        assert verified == [root]
        played.append(root)
        output.mkdir()
        report = dict(status="COMPLETE", completed_confirmation_hands=8000, workers_stopped=True)
        write_json(output / "report.json", report)
        return report
    monkeypatch.setattr(policy_cloud, "storage", transfer)
    monkeypatch.setattr(policy_cloud, "verified_candidate", verify)
    monkeypatch.setattr(cloud, "read_secret", secret)
    monkeypatch.setattr(advanced_gtow, "run_benchmark", benchmark)
    workspace = tmp_path / "worker"
    if corrupt:
        with pytest.raises(ValueError, match="artifact checksum mismatch"):
            cloud.run_worker(workspace, profile["uri"], "gs://test/output")
        assert not verified and not played and not secrets
        report = json.loads((workspace / "results/benchmark/report.json").read_text())
        assert report["play_started"] is False and report["fresh_hand_attempts"] == 0
    else:
        assert cloud.run_worker(workspace, profile["uri"], "gs://test/output")["status"] == "COMPLETE"
        assert verified == played == [workspace / "policy"]
        assert secrets == [cloud.DEFAULT_GTO_SECRET]
    expected_names = ["continuation.json"] if corrupt == "continuation.json" else list(artifacts)
    assert reads == ["gs://test/output/inputs/" + name for name in expected_names]


def test_setup_exhaustion_never_downloads_reads_secrets_or_requests_hands(worker, monkeypatch):
    monkeypatch.setenv("ADVANCED_GTOW_TASK_STARTED_UNIX", str(400000 - 100 * 3600))
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("No download after cap"))
    monkeypatch.setattr(cloud, "read_secret", lambda *a, **k: pytest.fail("No secret after cap"))
    monkeypatch.setattr(advanced_gtow, "run_benchmark", lambda *a, **k: pytest.fail("No play after cap"))
    assert cloud.run_worker(*worker)["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    report = json.loads((worker[0] / "results/benchmark/report.json").read_text())
    assert report["fresh_hand_attempts"] == 0 and report["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"


@pytest.mark.parametrize("kwargs", [dict(max_hours=24), dict(task_max_hours=101)])
def test_contract_changes_are_rejected_before_cloud(worker, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("Changed contract reached cloud"))
    with pytest.raises(ValueError, match="96h benchmark"):
        cloud.run_worker(*worker, **kwargs)
    assert not worker[0].exists()


def test_wrong_source_is_rejected_before_workspace_or_cloud(worker):
    with pytest.raises(ValueError, match="pinned P368"):
        cloud.run_worker(worker[0], "gs://different/source", worker[2])
    assert not worker[0].exists()


@pytest.mark.parametrize("timestamp", ["nan", "inf", "400002"])
def test_invalid_task_start_is_rejected(worker, timestamp, monkeypatch):
    monkeypatch.setenv("ADVANCED_GTOW_TASK_STARTED_UNIX", timestamp)
    with pytest.raises(ValueError, match="timestamp"):
        cloud.run_worker(*worker)


@pytest.mark.parametrize("failure", ["nonzero", "empty", "multiline", "timeout", "missing"])
def test_secret_failure_is_sanitized_and_bounded(monkeypatch, failure, captured_text):
    def run(command, **kwargs):
        assert command == ["gcloud", "secrets", "versions", "access", "latest", "--project",
                           "explicit-project", "--secret", "explicit-secret"]
        assert kwargs == dict(capture_output=True, text=True, timeout=60)
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, 60, output="sensitive-value")
        if failure == "missing":
            raise OSError("sensitive-value")
        stdout = {"nonzero": "sensitive-value", "empty": "", "multiline": "sensitive-value\nsecond"}[failure]
        return subprocess.CompletedProcess(command, 1 if failure == "nonzero" else 0,
                                           stdout=stdout, stderr="sensitive-value")
    monkeypatch.setattr(secret_cloud.subprocess, "run", run)
    with pytest.raises(RuntimeError) as raised:
        cloud.read_secret("explicit-project", "explicit-secret")
    assert "sensitive-value" not in str(raised.value)
    assert "sensitive-value" not in "".join(stream.getvalue() for stream in captured_text)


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
