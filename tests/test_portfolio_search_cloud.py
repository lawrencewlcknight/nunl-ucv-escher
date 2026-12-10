"""Offline pipeline gates, storage boundaries, budgets and launch integrity."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from hunl_escher import portfolio_search_cloud as cloud
from hunl_escher.train import write_json


def launcher():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("portfolio_launcher", root / "tools/launch_portfolio_search.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_bundle_pins_two_phase_resources_and_analysis_without_cloud(tmp_path, monkeypatch):
    mod = launcher()
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Preparation stays offline"))
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-portfolio-test")
    assert (plan["training_max_hours"], plan["evaluation_max_hours"], plan["task_max_hours"]) == (48, 24, 76)
    assert plan["workers"] == plan["torch_threads"] == plan["native_threads"] == 4
    assert plan["disk_gb"] == 150 and plan["max_retry_count"] == 0
    assert plan["evaluation_design"] == dict(pilot_groups=16, minimum=500, maximum=10000,
        seed=20261210, effect_bb100=2., alpha=.05, power=.8)
    assert set(plan["configurations"]) == {"portfolio", "persistent"}
    assert all(c["max_decision_seconds"] == 30 for c in plan["configurations"].values())
    assert plan["source_sha256"] == mod.digest(output / "source.tar.gz")
    assert plan["plan_sha256"] == mod.plan_digest(plan)
    assert plan["expected_policy_sha256"] == mod.benchmark_profile(368)["policy_sha256"]
    assert plan["download_files"] == list(cloud.ANALYTICS_FILES)
    assert not any(name.startswith("learned/") or name.endswith("npz") for name in plan["download_files"])
    job = json.loads((output / "job.json").read_text())
    task = job["taskGroups"][0]["taskSpec"]
    assert task["computeResource"] == dict(cpuMilli=16000, memoryMib=56000)
    assert task["maxRunDuration"] == "273600s" and task["maxRetryCount"] == 0
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "c4-standard-16" and policy["bootDisk"]["sizeGb"] == 150
    script = (output / "run.sh").read_text()
    assert script.startswith(mod.BATCH_PATH)
    assert "build-essential" in script
    assert "--workers 4 --threads 4 --training-hours 48 --max-hours 24 --task-max-hours 76" in script
    assert 'kill -TERM "$PORTFOLIO_SEARCH_WORKER_PID"' in script
    with tarfile.open(output / "source.tar.gz") as archive:
        names = archive.getnames()
    assert "hunl_escher/portfolio_search_evaluate.py" in names
    assert not any(n.startswith("outputs/") or n.endswith((".npz", ".pkl", ".so")) for n in names)


@pytest.mark.parametrize("key,value", [("workers", 16), ("training_max_hours", 72),
    ("task_max_hours", 100), ("evaluation_max_hours", 48), ("max_retry_count", 1),
    ("download_files", ["learned/portfolio/arrays.npz"])])
def test_changed_launch_contract_cannot_reach_cloud(tmp_path, monkeypatch, key, value):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-portfolio-test")
    plan[key] = value
    plan["plan_sha256"] = mod.plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Invalid contract cannot reach cloud"))
    with pytest.raises(ValueError, match="pinned P368"):
        mod.submit_prepared(output)


def test_shell_validates_and_duplicate_submission_is_rejected(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-portfolio-test")
    subprocess.run(["bash", "-n", str(output / "run.sh")], check=True)
    monkeypatch.setattr(mod, "verify_remote_manifest", lambda p: None)
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=json.dumps([
        dict(name="projects/x/locations/y/jobs/" + plan["job_name"])])))
    with pytest.raises(ValueError, match="already exists"):
        mod.submit_prepared(output)


def test_snapshot_never_copies_models_logs_and_truncates_partial_rows(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    for name in cloud.ANALYTICS_FILES:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}\n{"partial":' if path.suffix == ".jsonl" else '{}\n')
    (source / "training/artifacts").mkdir()
    (source / "training/artifacts/weights.npz").write_bytes(b"model")
    (source / "batch-run.log").write_text("log")
    cloud.snapshot_analytics(source, target)
    assert {str(p.relative_to(target)) for p in target.rglob("*") if p.is_file()} == set(cloud.ANALYTICS_FILES)
    assert (target / "training/generation_report.jsonl").read_text() == '{}\n'


def artifact_fixture(tmp_path):
    artifacts = tmp_path / "artifacts"
    (artifacts / "portfolio").mkdir(parents=True)
    payload = artifacts / "portfolio/arrays.npz"
    payload.write_bytes(b"learned test array")
    manifest = dict(quality_gate_passed=True, blueprint_sha256="blueprint",
        files={"portfolio/arrays.npz": hashlib.sha256(payload.read_bytes()).hexdigest()})
    write_json(artifacts / "manifest.json", manifest)
    return artifacts, manifest


def test_learned_publication_uses_separate_prefix_and_manifest_last(tmp_path, monkeypatch):
    artifacts, manifest = artifact_fixture(tmp_path)
    calls = []
    monkeypatch.setattr(cloud, "storage", lambda *args: calls.append(args))
    assert cloud.publish_learned(artifacts, "gs://test/output", "blueprint") == manifest
    assert [call[-1] for call in calls] == ["gs://test/output/learned/portfolio/arrays.npz", "gs://test/output/learned/manifest.json"]


@pytest.mark.parametrize("change", ["checksum", "traversal", "gate", "identity", "symlink"])
def test_invalid_learned_artifacts_cannot_upload(tmp_path, monkeypatch, change):
    artifacts, manifest = artifact_fixture(tmp_path)
    if change == "checksum": manifest["files"]["portfolio/arrays.npz"] = "wrong"
    if change == "traversal": manifest["files"] = {"../secret": "wrong"}
    if change == "gate": manifest["quality_gate_passed"] = False
    if change == "identity": manifest["blueprint_sha256"] = "other"
    if change == "symlink":
        path = artifacts / "portfolio/arrays.npz"
        path.unlink()
        path.symlink_to(tmp_path / "secret")
    write_json(artifacts / "manifest.json", manifest)
    monkeypatch.setattr(cloud, "storage", lambda *a: pytest.fail("Bad artifact cannot upload"))
    with pytest.raises(ValueError):
        cloud.publish_learned(artifacts, "gs://test/output", "blueprint")


@pytest.fixture
def worker(tmp_path, monkeypatch):
    @contextmanager
    def publication(workspace, uri):
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = {}
        yield output, status, lambda state: status.update(status=state)
    monkeypatch.setattr(cloud, "publication", publication)
    monkeypatch.setattr(cloud, "download_policy", lambda *a: (tmp_path / "P368.pkl", {"policy_sha256": "blueprint"}))
    monkeypatch.setattr(cloud, "training_configuration", lambda: {})
    monkeypatch.setattr(cloud, "publish_learned", lambda *a: {"files": {"fixture": "fixture"}})
    monkeypatch.setattr(cloud.time, "time", lambda: 100000.)
    monkeypatch.setattr(cloud.time, "monotonic", lambda: 1000.)
    monkeypatch.delenv("PORTFOLIO_SEARCH_TASK_STARTED_UNIX", raising=False)
    from hunl_escher import checkpointing, game
    monkeypatch.setattr(checkpointing, "load_checkpoint_payload", lambda p: {"game": {"action_menu": "fixture"}})
    monkeypatch.setattr(checkpointing, "LoadedHUNLPolicy", lambda *a: "blueprint")
    monkeypatch.setattr(checkpointing, "sha256_file", lambda p: "blueprint")
    monkeypatch.setattr(game, "load_hunl_game", lambda _: "game")
    monkeypatch.setitem(sys.modules, "hunl_escher.persistent_range_search", SimpleNamespace(warmup_compiled=lambda: {}))
    return tmp_path / "worker", "gs://test/source", "gs://test/output"


def test_failed_training_gate_prevents_any_head_to_head(worker, monkeypatch):
    reasons = [dict(code="payoff_rmse_exceeded", maximum=1., aggregate=dict(all=35.24))]
    monkeypatch.setitem(sys.modules, "hunl_escher.portfolio_training", SimpleNamespace(
        PortfolioTrainingConfig=lambda **k: k,
        train_portfolio=lambda *a: dict(status="VALIDATION_FAILED", quality_gate=dict(passed=False),
                                       failure_reasons=reasons),
        load_validated_artifacts=lambda *a: pytest.fail("No artifact use after failed gate")))
    monkeypatch.setitem(sys.modules, "hunl_escher.portfolio_search_evaluate", SimpleNamespace(
        run_evaluation=lambda *a, **k: pytest.fail("No head-to-head after failed gate")))
    status = cloud.run_worker(*worker)
    assert status["status"] == "QUALITY_GATE_FAILED"
    report = json.loads((worker[0] / "results/report.json").read_text())
    assert report["evaluation_started"] is False
    assert report["failure_reasons"] == reasons


@pytest.mark.parametrize("status", ["COMPLETE", "QUALITY_GATE_FAILED", "INCOMPLETE_TRAINING_TIME_LIMIT", "FAILED"])
def test_main_keeps_nonzero_batch_exit_for_unaccepted_or_incomplete_experiment(tmp_path, monkeypatch, status):
    monkeypatch.setattr(cloud, "run_worker", lambda **kwargs: dict(status=status))
    monkeypatch.setattr(cloud.signal, "signal", lambda *args: None)
    monkeypatch.setattr(cloud.signal, "alarm", lambda *args: None)
    argv = ["--workspace", str(tmp_path / "worker"), "--source-uri", "gs://test/source",
            "--output-uri", "gs://test/output"]
    if status == "COMPLETE":
        assert cloud.main(argv) is None
    else:
        with pytest.raises(SystemExit) as failure:
            cloud.main(argv)
        assert failure.value.code == 1


def test_ready_artifact_gate_and_reserved_eval_budget(worker, monkeypatch):
    monkeypatch.setenv("PORTFOLIO_SEARCH_TASK_STARTED_UNIX", str(100000 - 5 * 3600))
    events = []
    def train(*args):
        events.append("train")
        assert args[-1] == 1000 + 46.75 * 3600
        return dict(status="READY", quality_gate=dict(passed=True))
    def evaluate(*args, **kwargs):
        events.append("evaluate")
        assert kwargs["workers"] == kwargs["threads"] == 4
        assert kwargs["max_seconds"] == 24 * 3600
        return dict(status="COMPLETE", workers_stopped=True, completed_groups=500, completed_hands=1000)
    monkeypatch.setitem(sys.modules, "hunl_escher.portfolio_training", SimpleNamespace(
        PortfolioTrainingConfig=lambda **k: k, train_portfolio=train,
        load_validated_artifacts=lambda *a: events.append("validate")))
    monkeypatch.setitem(sys.modules, "hunl_escher.portfolio_search_evaluate", SimpleNamespace(run_evaluation=evaluate))
    status = cloud.run_worker(*worker)
    assert events == ["train", "validate", "evaluate"]
    assert status["status"] == "COMPLETE" and status["evaluation"]["workers_stopped"]


@pytest.mark.parametrize("kwargs", [dict(workers=8), dict(threads=1), dict(training_hours=72), dict(task_max_hours=80)])
def test_changed_resource_budget_rejected_before_cloud(worker, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a: pytest.fail("No cloud for changed resources"))
    with pytest.raises(ValueError, match="Pinned portfolio"):
        cloud.run_worker(*worker, **kwargs)


def test_publication_failure_keeps_zero_evaluation_report_and_final_marker_last(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cloud, "storage", lambda *args: calls.append(args))
    with pytest.raises(RuntimeError, match="setup broke"):
        with cloud.publication(tmp_path / "worker", "gs://test/output"):
            raise RuntimeError("setup broke")
    report = json.loads((tmp_path / "worker/results/report.json").read_text())
    assert report["status"] == "FAILED" and report["evaluation_started"] is False
    assert calls[-2][0] == "rsync"
    assert calls[-1][0] == "cp" and calls[-1][-1].endswith("/cloud_status.json")


@pytest.mark.parametrize("has_partial", [False, True])
def test_interrupted_publication_records_evaluation_start_and_preserves_partial_results(tmp_path, monkeypatch, has_partial):
    monkeypatch.setattr(cloud, "storage", lambda *args: None)
    with pytest.raises(KeyboardInterrupt):
        with cloud.publication(tmp_path / "worker", "gs://test/output") as (output, status, stage):
            stage("EVALUATING")
            if has_partial:
                (output / "evaluation").mkdir()
                write_json(output / "evaluation/report.json", dict(status="INTERRUPTED",
                    completed_groups=12, completed_hands=24, workers_stopped=True))
            raise KeyboardInterrupt()
    report = json.loads((tmp_path / "worker/results/report.json").read_text())
    assert report["status"] == "INTERRUPTED" and report["evaluation_started"] is True
    if has_partial:
        assert report["completed_groups"] == 12 and report["completed_hands"] == 24
        assert report["workers_stopped"] is True
        assert report["evaluation_status"] == "INTERRUPTED"
