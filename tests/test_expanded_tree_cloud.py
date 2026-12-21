"""Fail-closed preflight, bounded setup and truthful analytics publication."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from hunl_escher import expanded_tree_cloud as cloud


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
    monkeypatch.setenv("EXPANDED_TREE_SEARCH_TASK_STARTED_UNIX", str(clock[0] - 3600))
    def download(source, root, **kwargs):
        calls.append(("download", kwargs["download_uri"]))
        return tmp_path / "P368.pkl", {"policy_sha256": "fixture"}
    monkeypatch.setattr(cloud, "download_policy", download)
    monkeypatch.setattr(cloud, "verify_source_integrity", lambda: {"status":"VERIFIED"})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: calls.append(("torch", n))))
    def preflight(checkpoint, output, **kwargs):
        calls.append(("preflight", kwargs))
        clock[0] += 120
        return {"status": "PASS", "workers_stopped": True, "admission_gate_passed": True, "fixture": True,
            "selected_layout": {"workers": 2, "threads": 12}, "configurations": cloud.policy_configurations(12)}
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_preflight", SimpleNamespace(run_preflight=preflight))
    return SimpleNamespace(clock=clock, calls=calls, workspace=tmp_path / "worker")


def test_preflight_pass_required_and_setup_does_not_shorten_play(runtime, monkeypatch):
    def evaluate(checkpoint, output, **kwargs):
        assert runtime.calls[:2] == [("download", "gs://test/output/inputs"), ("torch", 1)]
        assert runtime.calls[2] == ("preflight", dict(max_seconds=7200))
        assert "max_seconds" not in kwargs  # The evaluator owns a fresh fixed 24h play clock.
        assert kwargs["qualification"]["selected_layout"] == dict(workers=2, threads=12)
        assert kwargs["qualification"]["configurations"] == cloud.policy_configurations(12)
        assert kwargs["seed"] == 20270101
        assert kwargs["initialization_max_seconds"] == 1800
        return dict(status="COMPLETE_TIME_BUDGET", completed_main_groups=100,
                    completed_hands=200, workers_stopped=True, exploratory=True)
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_evaluate", SimpleNamespace(run_evaluation=evaluate))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "COMPLETE_TIME_BUDGET"
    assert status["evaluation"]["workers_stopped"]
    assert status["play_seconds"] == 86400
    assert status["setup_deadline_unix"] == 100000 - 3600 + 10800
    report = json.loads((runtime.workspace / "results/report.json").read_text())
    assert report["engineering_preflight"]["excluded_from_scored_play_budget"]




@pytest.mark.parametrize("result", [{"status": "FAIL"}, {"status": "INCOMPLETE"}, {}, {"status": "PASS", "workers_stopped": False}, {"status": "PASS", "workers_stopped": True}, {"status": "PASS", "workers_stopped": True, "admission_gate_passed": False}])
def test_failed_or_missing_preflight_status_prevents_play(runtime, monkeypatch, result):
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_preflight", SimpleNamespace(run_preflight=lambda *a, **k: result.copy()))
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_evaluate",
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
    monkeypatch.setenv("EXPANDED_TREE_SEARCH_TASK_STARTED_UNIX", str(runtime.clock[0] - cloud.SETUP_MAX_SECONDS + 100))
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_evaluate",
        SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail("Expired setup cannot play")))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert runtime.calls[2][1]["max_seconds"] == 100


def test_heavy_import_setup_exhaustion_never_starts_preflight(runtime, monkeypatch):
    def consume_budget(_):
        runtime.clock[0] += cloud.TASK_MAX_SECONDS
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=consume_budget))
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_preflight",
        SimpleNamespace(run_preflight=lambda *a, **k: pytest.fail("Expired setup cannot preflight")))
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_evaluate",
        SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail("Expired setup cannot play")))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert status["workers_stopped"] is True


@pytest.mark.parametrize("kwargs", [dict(task_max_seconds=86400), dict(task_max_seconds=64800)])
def test_resource_changes_fail_before_download(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("No download"))
    with pytest.raises(ValueError, match="28h total task"):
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
    from hunl_escher.expanded_tree_evaluate import default_configurations
    configs = cloud.policy_configurations()
    assert configs == default_configurations(threads=12)
    assert {key for key in configs["expanded_tree"] if configs["expanded_tree"][key] != configs["combined"][key]} == {"max_decision_seconds", "max_memory_bytes"}
    assert configs["expanded_tree"]["max_decision_seconds"] == 300.
    assert configs["combined"]["max_decision_seconds"] == 60.
    assert configs["expanded_tree"]["max_memory_bytes"] == 32 * 1024**3
    assert configs["combined"]["max_memory_bytes"] == 16 * 1024**3
    for config in configs.values():
        assert config["late_iterations"] == 1048576
        assert config["batch_size"] == 48 and config["turn_min_iterations"] == 64
        assert config["late_average_delay"] == 16 and config["late_prior_iterations"] == 64
        assert config["solver_threads"] == 12
        assert "card_workers" not in config and "fixed_turn_mixture" not in config
        assert config["early_search_enabled"] is False


@pytest.mark.parametrize("layout", [dict(workers=4, threads=6), dict(workers=3, threads=12), None])
def test_unqualified_layout_never_starts_play(runtime, monkeypatch, layout):
    result = dict(status="PASS", workers_stopped=True, admission_gate_passed=True,
                  selected_layout=layout, configurations=cloud.policy_configurations())
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_preflight", SimpleNamespace(run_preflight=lambda *a, **k: result))
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_evaluate", SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail("No play")))
    assert cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")["status"] == "QUALITY_GATE_FAILED"


@pytest.mark.parametrize("stopped", [False, None, 1])
def test_completion_requires_explicit_verified_shutdown(runtime, monkeypatch, stopped):
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_evaluate",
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


def test_initialization_budget_is_inside_setup_limit(runtime, monkeypatch):
    monkeypatch.setenv("EXPANDED_TREE_SEARCH_TASK_STARTED_UNIX",
                       str(runtime.clock[0] - cloud.SETUP_MAX_SECONDS + 200))
    def evaluate(checkpoint, output, **kwargs):
        assert kwargs["initialization_max_seconds"] == 80
        assert "max_seconds" not in kwargs
        return dict(status="COMPLETE_TIME_BUDGET", workers_stopped=True)
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_evaluate",
                       SimpleNamespace(run_evaluation=evaluate))
    assert cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")["status"] == "COMPLETE_TIME_BUDGET"


def test_budget_reserves_cover_bounded_publication_and_leave_full_play():
    assert cloud.SETUP_MAX_SECONDS + cloud.PLAY_SECONDS + cloud.FINALIZATION_RESERVE_SECONDS == cloud.TASK_MAX_SECONDS
    # One draining publisher (two <=120s transfers), final data + marker,
    # and one failure marker fit inside the signal-time publication reserve.
    assert cloud.PUBLISHER_JOIN_SECONDS + 2 * 120 + 120 <= cloud.PUBLICATION_RESERVE_SECONDS
    assert cloud.PUBLICATION_RESERVE_SECONDS + 180 + 2 * 330 + 15 < cloud.FINALIZATION_RESERVE_SECONDS


@pytest.mark.parametrize("field,value", [("late_max_mixture", .99),
    ("late_iterations", 65536), ("solver_threads", 16),
    ("turn_min_iterations", 32), ("late_max_raises", 3)])
def test_unmatched_arm_configuration_fails_before_play(runtime, monkeypatch, field, value):
    configs = cloud.policy_configurations()
    configs["combined"][field] = value
    preflight = dict(status="PASS", workers_stopped=True, admission_gate_passed=True,
                     selected_layout=dict(workers=2, threads=12), configurations=configs)
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_preflight",
                       SimpleNamespace(run_preflight=lambda *a, **k: preflight))
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_evaluate",
                       SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail("No play")))
    assert cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")["status"] == "QUALITY_GATE_FAILED"


def test_backend_verification_is_published_as_named_analytic(runtime, monkeypatch):
    backend = dict(records=[dict(verification=dict(status="VERIFIED"))], workers_stopped=True)
    result = dict(status="PASS", workers_stopped=True, admission_gate_passed=True,
        selected_layout=dict(workers=2, threads=12), configurations=cloud.policy_configurations(),
        backend_verification=backend)
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_preflight",
                       SimpleNamespace(run_preflight=lambda *a, **k: result))
    monkeypatch.setitem(sys.modules, "hunl_escher.expanded_tree_evaluate",
                       SimpleNamespace(run_evaluation=lambda *a, **k: dict(status="COMPLETE_TIME_BUDGET", workers_stopped=True)))
    cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert json.loads((runtime.workspace / "results/backend_verification.json").read_text()) == backend


def test_source_integrity_fails_before_checkpoint_load(runtime, monkeypatch):
    monkeypatch.setattr(cloud, "verify_source_integrity", lambda: (_ for _ in ()).throw(ValueError("corrupt source")))
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("Cannot load checkpoint with corrupt runtime"))
    with pytest.raises(ValueError, match="corrupt source"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")


def test_runtime_integrity_checks_every_source_byte(tmp_path):
    import hashlib
    source = tmp_path / "hunl_escher"
    source.mkdir()
    module = source / "fixture.py"
    module.write_text("original")
    manifest = dict(schema="hunl-runtime-source-integrity-v1", files={
        "hunl_escher/fixture.py": hashlib.sha256(module.read_bytes()).hexdigest()})
    (tmp_path / "source_integrity.json").write_text(json.dumps(manifest))
    verified = cloud.verify_source_integrity(tmp_path)
    assert verified["status"] == "VERIFIED" and verified["verified_file_count"] == 1
    module.write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        cloud.verify_source_integrity(tmp_path)
