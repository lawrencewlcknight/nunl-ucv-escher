"""Fail-closed preflight, bounded setup and truthful analytics publication."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from hunl_escher import sweep_isolation_cloud as cloud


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
    monkeypatch.setenv("SWEEP_ISOLATION_TASK_STARTED_UNIX", str(clock[0] - 3600))
    def download(source, root, **kwargs):
        calls.append(("download", kwargs["download_uri"]))
        return tmp_path / "P368.pkl", {"policy_sha256": "fixture"}
    monkeypatch.setattr(cloud, "download_policy", download)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: calls.append(("torch", n))))
    def preflight(checkpoint, output, **kwargs):
        calls.append(("preflight", kwargs))
        clock[0] += 120
        return {"status": "PASS", "workers_stopped": True, "admission_gate_passed": True, "fixture": True,
            "selected_layout": {"workers": 2, "threads": 12}, "configurations": cloud.policy_configurations(12)}
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_preflight", SimpleNamespace(run_preflight=preflight))
    return SimpleNamespace(clock=clock, calls=calls, workspace=tmp_path / "worker")


def test_preflight_pass_required_and_setup_does_not_shorten_play(runtime, monkeypatch):
    def evaluate(checkpoint, output, **kwargs):
        assert runtime.calls[:2] == [("download", "gs://test/output/inputs"), ("torch", 1)]
        assert runtime.calls[2] == ("preflight", dict(max_seconds=2700))
        assert "max_seconds" not in kwargs  # The evaluator owns a fresh fixed 12h play clock.
        assert kwargs["qualification"]["selected_layout"] == dict(workers=2, threads=12)
        assert kwargs["qualification"]["configurations"] == cloud.policy_configurations(12)
        assert kwargs["seed"] == 20261223
        return dict(status="COMPLETE_TIME_BUDGET", completed_main_groups=100,
                    completed_hands=200, workers_stopped=True, exploratory=True)
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_evaluate", SimpleNamespace(run_evaluation=evaluate))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "COMPLETE_TIME_BUDGET"
    assert status["evaluation"]["workers_stopped"]
    assert status["play_seconds"] == 43200
    assert status["setup_deadline_unix"] == 100000 - 3600 + 10800
    report = json.loads((runtime.workspace / "results/report.json").read_text())
    assert report["engineering_preflight"]["excluded_from_scored_play_budget"]


def test_qualified_fixed_allocation_is_used(runtime, monkeypatch):
    result = {"status": "PASS", "workers_stopped": True, "admission_gate_passed": True,
              "selected_layout": dict(workers=2, threads=12), "configurations": cloud.policy_configurations(12)}
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_preflight", SimpleNamespace(run_preflight=lambda *a, **k: result))
    def evaluate(checkpoint, output, **kwargs):
        assert kwargs["qualification"] is result
        return dict(status="COMPLETE_TIME_BUDGET", workers_stopped=True)
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_evaluate", SimpleNamespace(run_evaluation=evaluate))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert (status["workers"], status["native_threads"]) == (2, 12)


@pytest.mark.parametrize("result", [{"status": "FAIL"}, {"status": "INCOMPLETE"}, {}, {"status": "PASS", "workers_stopped": False}, {"status": "PASS", "workers_stopped": True}, {"status": "PASS", "workers_stopped": True, "admission_gate_passed": False}])
def test_failed_or_missing_preflight_status_prevents_play(runtime, monkeypatch, result):
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_preflight", SimpleNamespace(run_preflight=lambda *a, **k: result.copy()))
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_evaluate",
        SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail("Failed preflight cannot play")))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "QUALITY_GATE_FAILED"
    report = json.loads((runtime.workspace / "results/report.json").read_text())
    assert not report["play_started"] and report["completed_hands"] == 0
    assert report["estimate"] is None


def test_expired_setup_skips_download(runtime):
    runtime.clock[0] += 70000
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert not runtime.calls


def test_preflight_budget_exhaustion_skips_play(runtime, monkeypatch):
    monkeypatch.setenv("SWEEP_ISOLATION_TASK_STARTED_UNIX", str(runtime.clock[0] - cloud.SETUP_MAX_SECONDS + 100))
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_evaluate",
        SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail("Expired setup cannot play")))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert runtime.calls[2][1]["max_seconds"] == 100


def test_heavy_import_setup_exhaustion_never_starts_preflight(runtime, monkeypatch):
    def consume_budget(_):
        runtime.clock[0] += cloud.TASK_MAX_SECONDS
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=consume_budget))
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_preflight",
        SimpleNamespace(run_preflight=lambda *a, **k: pytest.fail("Expired setup cannot preflight")))
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_evaluate",
        SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail("Expired setup cannot play")))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert status["workers_stopped"] is True


@pytest.mark.parametrize("kwargs", [dict(task_max_seconds=43200), dict(task_max_seconds=64800)])
def test_resource_changes_fail_before_download(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("No download"))
    with pytest.raises(ValueError, match="16h total task"):
        cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output", **kwargs)


@pytest.mark.parametrize("protected", cloud.PROTECTED_OUTPUT_URIS)
def test_protected_runs_and_ancestors_cannot_be_written(protected):
    for output in (protected, protected + "/nested", protected.rsplit("/", 1)[0]):
        with pytest.raises(ValueError, match="protected prior"):
            cloud.validate_destination("gs://source/model", output)


def test_snapshot_and_download_allowlists(tmp_path):
    output, snapshot = tmp_path / "results", tmp_path / "snapshot"
    output.mkdir()
    for name in cloud.ANALYTICS_FILES:
        (output / name).write_text('{"complete":true}\n')
    (output / "main.jsonl").write_text('{"complete":true}\n{"partial":')
    for name in ("P368.pkl", "source.tar.gz", "batch-run.log", "pilot.json", "pooled.jsonl"):
        (output / name).write_text("excluded")
    cloud.snapshot_analytics(output, snapshot)
    assert {path.name for path in snapshot.iterdir()} == set(cloud.ANALYTICS_FILES)
    assert (snapshot / "main.jsonl").read_text() == '{"complete":true}\n'
    assert "engineering_preflight.json" in cloud.DOWNLOAD_FILES
    assert not {"progress.json", "progress.jsonl", "batch-run.log", "P368.pkl"} & set(cloud.DOWNLOAD_FILES)


def test_publication_uploads_completion_marker_last(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cloud, "storage", lambda *args: calls.append(args))
    with cloud.publication(tmp_path / "worker", "gs://test/output") as (output, status, stage):
        cloud.write_json(output / "report.json", {"status": "COMPLETE", "completed_hands": 1000})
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
            cloud.write_json(output / "report.json", {"status": "COMPLETE", "completed_hands": 1000})
            (output / "summary.md").write_text("Status: COMPLETE_TIME_BUDGET\n")
            stage("COMPLETE")
    report = json.loads((output / "report.json").read_text())
    marker = json.loads((output / "cloud_status.json").read_text())
    assert report["status"] == marker["status"] == "FAILED_PUBLICATION"
    assert report["evaluation_status"] == "COMPLETE" and report["completed_hands"] == 1000
    assert len(calls) == 2 and calls[-1][0] == "cp"
    assert (output / "summary.md").read_text().startswith("# Final publication failed")


def test_setup_failure_publishes_report_and_reraises(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cloud, "storage", lambda *args: calls.append(args))
    with pytest.raises(ValueError, match="fixture"):
        with cloud.publication(tmp_path / "worker", "gs://test/output") as (output, status, stage):
            raise ValueError("fixture")
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "FAILED" and not report["play_started"]
    assert report["completed_hands"] == 0 and report["workers_stopped"]
    assert calls[-1][0] == "cp"


def test_missing_evaluation_report_does_not_claim_zero_play(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "storage", lambda *args: None)
    with pytest.raises(ValueError, match="fixture"):
        with cloud.publication(tmp_path / "worker", "gs://test/output") as (output, status, stage):
            status.update(evaluation_started=True, workers_stopped=False)
            (output / "main.jsonl").write_text('{"group_id":0,"complete":true}\n')
            stage("EVALUATING")
            raise ValueError("fixture")
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "FAILED" and report["evaluation_started"]
    assert report["play_started"] is None
    assert report["completed_hands"] is None and report["completed_main_groups"] is None
    assert report["workers_stopped"] is False
    assert "journals" in report["reason"]


def test_incomplete_status_exits_unsuccessfully(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "run_worker", lambda **kwargs: {"status": "INCOMPLETE_TIME_LIMIT"})
    with pytest.raises(SystemExit) as error:
        cloud.main(["--workspace", str(tmp_path), "--source-uri", "gs://source/model", "--output-uri", "gs://test/output"])
    assert error.value.code == 1


def test_configuration_contract_matches_runtime_dataclasses():
    from hunl_escher.sweep_isolation_evaluate import default_configurations
    configs = cloud.policy_configurations()
    assert configs == default_configurations(threads=12)
    for arm in ("combined", "balanced_flop"):
        assert configs[arm]["solver_threads"] == 12
        assert configs[arm]["late_iterations"] == 1048576
        assert configs[arm]["batch_size"] == 48
        assert configs[arm]["turn_min_iterations"] == 64
        assert configs[arm]["late_average_delay"] == 16
        assert configs[arm]["late_prior_iterations"] == 64
    assert configs["balanced_flop"]["parallel_rollout_workers"] == 10
    assert configs["balanced_flop"]["early_buckets"] == 16
    assert configs["combined"]["early_buckets"] == 128
    for key, value in configs["combined"].items():
        if key != "early_buckets":
            assert configs["balanced_flop"][key] == value


@pytest.mark.parametrize("threads", [8, 16, 24])
def test_unsupported_match_width_is_rejected(threads):
    with pytest.raises(ValueError, match="twelve-thread"):
        cloud.policy_configurations(threads)


@pytest.mark.parametrize("layout", [dict(workers=4, threads=6), dict(workers=3, threads=8), dict(workers=3, threads=12), None])
def test_unqualified_layout_never_starts_play(runtime, monkeypatch, layout):
    result = dict(status="PASS", workers_stopped=True, admission_gate_passed=True,
                  selected_layout=layout, configurations=cloud.policy_configurations())
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_preflight", SimpleNamespace(run_preflight=lambda *a, **k: result))
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_evaluate", SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail("No play")))
    assert cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")["status"] == "QUALITY_GATE_FAILED"


@pytest.mark.parametrize("stopped", [False, None, 1])
def test_completion_requires_explicit_verified_shutdown(runtime, monkeypatch, stopped):
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_evaluate",
        SimpleNamespace(run_evaluation=lambda *a, **k: dict(status="COMPLETE",
            completed_main_groups=500, completed_hands=1000, workers_stopped=stopped)))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "FAILED_WORKER_STOP"
    assert status["workers_stopped"] is False
    report = json.loads((runtime.workspace / "results/report.json").read_text())
    assert report["evaluation_status"] == "COMPLETE"
    assert report["status"] == "FAILED_WORKER_STOP"
    assert report["workers_stopped"] is False


def test_snapshot_rejects_preflight_symlink(tmp_path):
    output = tmp_path / "results"
    output.mkdir()
    (output / "engineering_preflight.json").symlink_to(tmp_path / "secret.json")
    with pytest.raises(ValueError, match="symbolic"):
        cloud.snapshot_analytics(output, tmp_path / "snapshot")


def test_fixed_time_completion_exits_successfully(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "run_worker", lambda **kwargs: {"status": "COMPLETE_TIME_BUDGET"})
    cloud.main(["--workspace", str(tmp_path), "--source-uri", "gs://source/model", "--output-uri", "gs://test/output"])


def test_cloud_status_changes_to_playing_only_when_workers_are_ready(runtime, monkeypatch):
    stages, captured = [], {}
    @contextmanager
    def publication(workspace, uri):
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = captured.setdefault("status", {})
        def stage(value):
            status["status"] = value
            stages.append(value)
        yield output, status, stage
    monkeypatch.setattr(cloud, "publication", publication)
    def evaluate(checkpoint, output, **kwargs):
        assert captured["status"]["status"] == "INITIALIZING_MATCH_WORKERS"
        assert not captured["status"].get("play_started")
        kwargs["on_play_start"](dict(play_started_utc="2026-12-18T15:00:00+00:00",
            play_deadline_utc="2026-12-19T03:00:00+00:00", play_seconds=43200))
        assert captured["status"]["status"] == "PLAYING"
        assert captured["status"]["play_started"] is True
        assert captured["status"]["play_deadline_utc"] == "2026-12-19T03:00:00+00:00"
        return dict(status="COMPLETE_TIME_BUDGET", workers_stopped=True)
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_isolation_evaluate", SimpleNamespace(run_evaluation=evaluate))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert stages == ["ENGINEERING_PREFLIGHT", "INITIALIZING_MATCH_WORKERS", "PLAYING", "COMPLETE_TIME_BUDGET"]
    assert status["play_started"] is True
