"""Bounded setup, mandatory dual verification, truthful publication and completion."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from hunl_escher import throughput_search_cloud as cloud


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
    monkeypatch.setenv("THROUGHPUT_SEARCH_TASK_STARTED_UNIX", str(clock[0] - 3600))
    def download(source, root, **kwargs):
        calls.append(("download", kwargs["download_uri"]))
        return tmp_path / "P368.pkl", {"policy_sha256": "fixture"}
    monkeypatch.setattr(cloud, "download_policy", download)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: calls.append(("torch", n))))
    import hunl_escher
    for label in ("parallel", "throughput"):
        def warmup(label=label):
            calls.append((label, "warmup"))
            return {"backend": label}
        def verify(label=label):
            calls.append((label, "verify"))
            clock[0] += 120
            return {"status": "VERIFIED", "label": label}
        module = SimpleNamespace(warmup_compiled=warmup, verify_backend=verify)
        monkeypatch.setitem(sys.modules, "hunl_escher." + label + "_range_search", module)
        monkeypatch.setattr(hunl_escher, label + "_range_search", module, raising=False)
    return SimpleNamespace(clock=clock, calls=calls, workspace=tmp_path / "worker")


def test_both_backends_verified_and_all_setup_deducted(runtime, monkeypatch):
    def evaluate(checkpoint, output, **kwargs):
        assert runtime.calls == [("download", "gs://test/output/inputs"), ("torch", 1),
            ("parallel", "warmup"), ("parallel", "verify"), ("throughput", "warmup"), ("throughput", "verify")]
        assert kwargs["max_seconds"] == 11 * 3600 - 240 - 900
        assert {key: kwargs[key] for key in cloud.EVALUATION_DESIGN} == cloud.EVALUATION_DESIGN
        assert kwargs["configurations"] == cloud.policy_configurations()
        return dict(status="INCOMPLETE_TIME_LIMIT", completed_main_groups=100,
                    completed_hands=200, workers_stopped=True, exploratory=True)
    monkeypatch.setitem(sys.modules, "hunl_escher.throughput_search_evaluate", SimpleNamespace(run_evaluation=evaluate))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_TIME_LIMIT"
    assert status["evaluation"]["workers_stopped"]
    report = json.loads((runtime.workspace / "results/report.json").read_text())
    preflight = report["engineering_preflight"]
    assert preflight["status"] == "VERIFIED"
    assert set(preflight["backends"]) == {"parallel", "throughput"}
    assert preflight["included_in_total_task_budget"]


@pytest.mark.parametrize("backend", ["parallel", "throughput"])
def test_failed_native_check_prevents_play(runtime, monkeypatch, backend):
    sys.modules["hunl_escher." + backend + "_range_search"].verify_backend = lambda: {"status": "FAILED"}
    monkeypatch.setitem(sys.modules, "hunl_escher.throughput_search_evaluate",
        SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail("Failed verification cannot play")))
    with pytest.raises(ValueError, match=backend + " native backend"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")


def test_expired_setup_skips_download(runtime):
    runtime.clock[0] += 50000
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert not runtime.calls


def test_preflight_budget_exhaustion_skips_play(runtime, monkeypatch):
    monkeypatch.setenv("THROUGHPUT_SEARCH_TASK_STARTED_UNIX", str(runtime.clock[0] - cloud.TASK_MAX_SECONDS + 1000))
    monkeypatch.setitem(sys.modules, "hunl_escher.throughput_search_evaluate",
        SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail("Expired setup cannot play")))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert ("parallel", "verify") in runtime.calls
    assert ("throughput", "warmup") not in runtime.calls


@pytest.mark.parametrize("kwargs", [dict(workers=4), dict(threads=8), dict(task_max_seconds=46800)])
def test_resource_changes_fail_before_download(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("No download"))
    with pytest.raises(ValueError, match="three matches"):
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
        cloud.write_json(output / "report.json", {"status": "COMPLETE", "completed_hands": 2000})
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
            cloud.write_json(output / "report.json", {"status": "COMPLETE", "completed_hands": 2000})
            stage("COMPLETE")
    report = json.loads((output / "report.json").read_text())
    marker = json.loads((output / "cloud_status.json").read_text())
    assert report["status"] == marker["status"] == "FAILED_PUBLICATION"
    assert report["evaluation_status"] == "COMPLETE" and report["completed_hands"] == 2000
    assert len(calls) == 2 and calls[-1][0] == "cp"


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


def test_incomplete_status_exits_unsuccessfully(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "run_worker", lambda **kwargs: {"status": "INCOMPLETE_TIME_LIMIT"})
    with pytest.raises(SystemExit) as error:
        cloud.main(["--workspace", str(tmp_path), "--source-uri", "gs://source/model", "--output-uri", "gs://test/output"])
    assert error.value.code == 1


def test_configuration_contract_matches_runtime_dataclasses():
    from hunl_escher.throughput_search_evaluate import default_configurations
    configs = cloud.policy_configurations()
    assert configs == default_configurations()
    assert configs["parallel"] == configs["throughput"]
    assert configs["parallel"]["late_iterations"] == 1048576
