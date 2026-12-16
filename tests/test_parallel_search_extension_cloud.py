"""Offline continuation provenance, bounded setup and analytics-only publication."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from hunl_escher import parallel_search_extension_cloud as cloud


@pytest.fixture
def worker(tmp_path, monkeypatch):
    state = SimpleNamespace(clock=100000., events=[], stages=[], evaluations=[], aggregations=[],
        downloads=[], output=tmp_path / "worker/results", report_status="COMPLETE",
        completed_groups=cloud.protocol.NEW_GROUPS)

    @contextmanager
    def publication(workspace, uri):
        state.events.append("publication")
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = {}
        def stage(value):
            state.stages.append(value)
            status["status"] = value
        yield output, status, stage

    def runtime():
        state.events.append("runtime_verified")
        state.clock += 20
        return dict(status="VERIFIED", files_verified=3)

    def storage(operation, source, target):
        assert operation == "cp" and "/prior_inputs/" in source
        state.events.append("prior_download:" + Path(target).name)
        state.clock += 10
        Path(target).write_text('{"prior":"immutable"}\n')

    def prior(root):
        state.events.append("prior_verified")
        assert set(path.name for path in Path(root).iterdir()) == set(cloud.protocol.PRIOR_FILES)
        state.clock += 40
        return dict(files=dict(cloud.protocol.PRIOR_FILES), status="VERIFIED")

    def policy(source, root, **kwargs):
        state.events.append("policy_downloaded")
        assert "prior_verified" in state.events
        state.downloads.append((source, Path(root), kwargs))
        state.clock += 50
        Path(root).mkdir()
        checkpoint = Path(root) / "P368.pkl"
        checkpoint.write_bytes(b"model must never be published as analysis")
        return checkpoint, dict(policy="P368", policy_sha256=cloud.protocol.POLICY_SHA256,
            final_recovery_verified=True)

    def warmup():
        state.events.append("backend_warmed")
        state.clock += 60
        return dict(backend="compiled")

    def verify():
        state.events.append("backend_verified")
        state.clock += 70
        return dict(status="VERIFIED")

    def evaluate(checkpoint, output, **kwargs):
        state.events.append("evaluation")
        state.evaluations.append(kwargs)
        assert state.events.index("prior_verified") < state.events.index("policy_downloaded")
        assert state.events.index("backend_verified") < state.events.index("evaluation")
        report = dict(status=state.report_status, completed_groups=state.completed_groups,
            completed_hands=2 * state.completed_groups,
            missing_groups=cloud.protocol.NEW_GROUPS - state.completed_groups, workers_stopped=True)
        cloud.base.write_json(Path(output) / "report.json", report)
        (Path(output) / "main.jsonl").write_text('{"group_id":864,"complete":true}\n')
        return report

    def aggregate(prior, new, output):
        state.events.append("aggregate")
        state.aggregations.append((Path(prior), Path(new), Path(output)))
        assert Path(new, "report.json").is_file()
        result = dict(status=state.report_status,
            completed_groups=cloud.protocol.PRIOR_GROUPS + state.completed_groups,
            completed_hands=2 * (cloud.protocol.PRIOR_GROUPS + state.completed_groups), workers_stopped=True)
        cloud.base.write_json(Path(output) / "pooled.json", result)
        (Path(output) / "pooled.jsonl").write_text('{"group_id":0,"complete":true}\n'
                                                 '{"group_id":864,"complete":true}\n')
        return result

    monkeypatch.setattr(cloud, "publication", publication)
    monkeypatch.setattr(cloud, "verify_runtime_sources", runtime)
    monkeypatch.setattr(cloud.base, "storage", storage)
    monkeypatch.setattr(cloud.protocol, "validate_prior", prior)
    monkeypatch.setattr(cloud.base, "download_policy", policy)
    monkeypatch.setattr(cloud.protocol, "aggregate", aggregate)
    monkeypatch.setattr(cloud.time, "time", lambda: state.clock)
    monkeypatch.setenv("PARALLEL_SEARCH_TASK_STARTED_UNIX", "96400")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: None))
    monkeypatch.setitem(sys.modules, "hunl_escher.parallel_range_search", SimpleNamespace(
        warmup_compiled=warmup, verify_backend=verify))
    monkeypatch.setitem(sys.modules, "hunl_escher.parallel_search_evaluate", SimpleNamespace(
        run_evaluation=evaluate))
    return state


def test_worker_verifies_prior_before_model_then_runs_only_new_pairs_with_same_agents(tmp_path, worker):
    status = cloud.run_worker(tmp_path / "worker", "gs://test/p368", "gs://test/new")
    assert status["status"] == "COMPLETE"
    assert worker.events.index("runtime_verified") < worker.events.index("prior_verified")
    assert worker.events.index("prior_verified") < worker.events.index("policy_downloaded")
    assert worker.events.index("evaluation") < worker.events.index("aggregate")
    assert len(worker.evaluations) == 1
    arguments = worker.evaluations[0]
    assert {key: arguments[key] for key in cloud.EVALUATION_DESIGN} == dict(
        workers=3, threads=16, pilot_groups=0, main_groups=1136, group_start=864, seed=20261216, alpha=.05)
    assert arguments["configurations"] == cloud.base.policy_configurations()
    assert all(config["max_decision_seconds"] == 60 for config in arguments["configurations"].values())
    assert arguments["source_metadata"]["status"] == "VERIFIED"
    assert worker.downloads[0][2] == dict(download_uri="gs://test/new/inputs")
    assert status["evaluation"]["completed_hands"] == 2272
    assert status["pooled"]["completed_hands"] == 4000
    assert status["evaluation"]["workers_stopped"] and status["pooled"]["workers_stopped"]
    assert worker.aggregations == [(worker.output / "prior", worker.output, worker.output)]


def test_twelve_hour_task_budget_includes_downloads_and_all_verifications(tmp_path, worker):
    status = cloud.run_worker(tmp_path / "worker", "gs://test/p368", "gs://test/new")
    elapsed_setup = 20 + 3 * 10 + 40 + 50 + 60 + 70
    expected = 12 * 3600 - 3600 - cloud.base.PUBLICATION_RESERVE_SECONDS - elapsed_setup
    assert worker.evaluations[0]["max_seconds"] == expected
    assert status["evaluation_deadline_unix"] == 96400 + 12 * 3600 - 900
    assert status["publication_reserve_seconds"] == 900


def test_new_and_pooled_analytics_remain_separate_and_snapshot_excludes_models(tmp_path, worker):
    cloud.run_worker(tmp_path / "worker", "gs://test/p368", "gs://test/new")
    snapshot = tmp_path / "snapshot"
    for name in ("P368.pkl", "weights.json", "source.tar.gz", "batch-run.log"):
        (worker.output / name).write_text("excluded")
    cloud.snapshot_analytics(worker.output, snapshot)
    files = {str(path.relative_to(snapshot)) for path in snapshot.rglob("*") if path.is_file()}
    assert files <= set(cloud.ANALYTICS_FILES)
    assert {"report.json", "main.jsonl", "pooled.json", "pooled.jsonl",
            "prior_verification.json", "reference_verification.json", "extension_design.json"} <= files
    assert {"prior/" + name for name in cloud.protocol.PRIOR_FILES} <= files
    assert json.loads((snapshot / "report.json").read_text())["completed_groups"] == 1136
    assert json.loads((snapshot / "pooled.json").read_text())["completed_groups"] == 2000
    assert not any(name.endswith((".pkl", ".log", ".tar.gz")) for name in files)
    assert "weights.json" not in files
    assert "progress.json" not in cloud.DOWNLOAD_FILES and "progress.jsonl" not in cloud.DOWNLOAD_FILES


def test_incomplete_extension_is_pooled_but_never_marked_complete(tmp_path, worker):
    worker.report_status, worker.completed_groups = "INCOMPLETE_TIME_LIMIT", 2
    status = cloud.run_worker(tmp_path / "worker", "gs://test/p368", "gs://test/new")
    assert status["status"] == "INCOMPLETE_EXTENSION"
    assert status["pooled"]["completed_groups"] == 866
    assert status["pooled"]["status"] == "INCOMPLETE_TIME_LIMIT"
    assert status["evaluation"]["missing_groups"] == 1134


def test_invalid_prior_fails_before_policy_download_or_play(tmp_path, monkeypatch, worker):
    def invalid(root):
        raise ValueError("Original analysis checksum/size mismatch: main.jsonl")
    monkeypatch.setattr(cloud.protocol, "validate_prior", invalid)
    with pytest.raises(ValueError, match="checksum"):
        cloud.run_worker(tmp_path / "worker", "gs://test/p368", "gs://test/new")
    assert not worker.downloads and not worker.evaluations and not worker.aggregations
    assert "backend_warmed" not in worker.events


def test_changed_runtime_stops_before_prior_download_or_play(tmp_path, monkeypatch, worker):
    def changed():
        raise ValueError("Original agent/runtime source changed: hunl_escher/parallel_search.py")
    monkeypatch.setattr(cloud, "verify_runtime_sources", changed)
    with pytest.raises(ValueError, match="source changed"):
        cloud.run_worker(tmp_path / "worker", "gs://test/p368", "gs://test/new")
    assert worker.events == ["publication"]
    assert not worker.downloads and not worker.evaluations


@pytest.mark.parametrize("protected", ["gs://test/p368", cloud.protocol.PRIOR_URI])
@pytest.mark.parametrize("relation", ["equal", "child", "parent"])
def test_protected_prefix_or_ancestor_rejected_before_any_io(tmp_path, monkeypatch, protected, relation):
    output = protected if relation == "equal" else protected + "/extension" if relation == "child" else protected.rsplit("/", 1)[0]
    monkeypatch.setattr(cloud, "publication", lambda *args: pytest.fail("Protected output cannot be opened"))
    with pytest.raises(ValueError, match="overlap"):
        cloud.run_worker(tmp_path / "worker", "gs://test/p368", output)
    assert not (tmp_path / "worker").exists()


@pytest.mark.parametrize("kwargs", [dict(workers=4), dict(threads=8), dict(task_max_seconds=13 * 3600)])
def test_unapproved_resources_fail_before_publication(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "publication", lambda *args: pytest.fail("Invalid resources cannot start"))
    with pytest.raises(ValueError, match="three matches"):
        cloud.run_worker(tmp_path / "worker", "gs://test/p368", "gs://test/new", **kwargs)


def test_setup_expiry_before_prior_verification_skips_policy_and_play(tmp_path, monkeypatch, worker):
    monkeypatch.setenv("PARALLEL_SEARCH_TASK_STARTED_UNIX", str(worker.clock - 43200))
    status = cloud.run_worker(tmp_path / "worker", "gs://test/p368", "gs://test/new")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert worker.events == ["publication"]
    assert not worker.downloads and not worker.evaluations


def test_setup_expiry_during_prior_validation_skips_policy_and_play(tmp_path, monkeypatch, worker):
    def valid_but_slow(root):
        worker.clock += 43200
        return dict(files=dict(cloud.protocol.PRIOR_FILES), status="VERIFIED")
    monkeypatch.setattr(cloud.protocol, "validate_prior", valid_but_slow)
    status = cloud.run_worker(tmp_path / "worker", "gs://test/p368", "gs://test/new")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert not worker.downloads and not worker.evaluations


def test_runtime_source_manifest_rejects_changed_missing_and_symlinked_files(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    source = root / "solver.py"
    source.write_bytes(b"original")
    manifest = tmp_path / "reference.json"
    manifest.write_text(json.dumps(dict(files={"solver.py": hashlib.sha256(b"original").hexdigest()},
        reference_run="prior", source_sha256="fixture", scope="original solver")))
    monkeypatch.setattr(cloud, "REFERENCE_MANIFEST", manifest)
    assert cloud.verify_runtime_sources(root)["files_verified"] == 1
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="source changed"):
        cloud.verify_runtime_sources(root)
    source.unlink()
    with pytest.raises(ValueError, match="source changed"):
        cloud.verify_runtime_sources(root)
    original = tmp_path / "original"
    original.write_bytes(b"original")
    source.symlink_to(original)
    with pytest.raises(ValueError, match="source changed"):
        cloud.verify_runtime_sources(root)


def test_snapshot_retains_complete_records_only_and_rejects_prior_symlink(tmp_path):
    output, snapshot = tmp_path / "results", tmp_path / "snapshot"
    output.mkdir()
    (output / "pooled.jsonl").write_text('{"group_id":0}\n{"group_id":')
    cloud.snapshot_analytics(output, snapshot)
    assert (snapshot / "pooled.jsonl").read_text() == '{"group_id":0}\n'
    prior = tmp_path / "prior"
    prior.mkdir()
    (prior / "design.json").write_text("{}")
    (output / "prior").symlink_to(prior, target_is_directory=True)
    with pytest.raises(ValueError, match="symbolic"):
        cloud.snapshot_analytics(output, tmp_path / "unsafe-snapshot")


def test_publication_uploads_new_and_pooled_analysis_then_status_without_models(tmp_path, monkeypatch):
    calls, uploaded = [], {}
    def storage(*args):
        calls.append(args)
        if args[0] == "rsync":
            snapshot, uri = Path(args[-2]), args[-1]
            assert uri == "gs://test/new"
            uploaded.update({str(path.relative_to(snapshot)): path.read_bytes()
                             for path in snapshot.rglob("*") if path.is_file()})
        else:
            assert args[0] == "cp" and str(args[-1]) == "gs://test/new/cloud_status.json"
    monkeypatch.setattr(cloud.base, "storage", storage)
    with cloud.publication(tmp_path / "worker", "gs://test/new") as (output, status, stage):
        for name in ("report.json", "main.jsonl", "pooled.json", "pooled.jsonl"):
            (output / name).write_text('{"analysis":true}\n')
        for name in ("P368.pkl", "worker.log", "source.tar.gz"):
            (output / name).write_bytes(b"must not publish")
        stage("COMPLETE")
    assert [call[0] for call in calls] == ["rsync", "cp"]
    assert set(uploaded) == {"report.json", "main.jsonl", "pooled.json", "pooled.jsonl", "cloud_status.json"}
    assert json.loads(uploaded["cloud_status.json"])["status"] == "COMPLETE"


def test_publication_records_preplay_validation_failure_without_claiming_play(tmp_path, monkeypatch):
    uploaded = {}
    def storage(*args):
        if args[0] == "rsync":
            snapshot = Path(args[-2])
            uploaded.update({str(path.relative_to(snapshot)): path.read_bytes()
                             for path in snapshot.rglob("*") if path.is_file()})
    monkeypatch.setattr(cloud.base, "storage", storage)
    with pytest.raises(ValueError, match="invalid prior"):
        with cloud.publication(tmp_path / "worker", "gs://test/new"):
            raise ValueError("invalid prior")
    report = json.loads(uploaded["report.json"])
    assert report["status"] == "FAILED" and report["play_started"] is False
    assert report["completed_hands"] == 0 and report["workers_stopped"] is True
    assert report["error_type"] == "ValueError"
