"""Bounded launch, immutable input identity and analytics-only publication."""
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import threading
from types import SimpleNamespace

import pytest

from hunl_escher import search_comparison_cloud as cloud
from hunl_escher.checkpointing import sha256_file


def launcher():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("search_launcher", root / "tools/launch_search_comparison.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


@pytest.mark.parametrize("hours", [8, 24])
@pytest.mark.parametrize("continuation_players", ["opponent", "both"])
def test_offline_bounded_bundle_and_immutable_source(tmp_path, monkeypatch, hours, continuation_players):
    mod = launcher()
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Preparation must be offline"))
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-search-test", max_hours=hours,
                            continuation_players=continuation_players)
    job = json.loads((output / "job.json").read_text())
    task = job["taskGroups"][0]["taskSpec"]
    assert task["maxRunDuration"] == f"{hours * 3600}s"
    assert task["maxRetryCount"] == 0
    assert task["computeResource"] == dict(cpuMilli=16000, memoryMib=60000)
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "c4-standard-16"
    assert plan["evaluation_max_hours"] == hours - 2
    assert plan["workers"] == 16 and plan["torch_threads"] == 1
    assert plan["search_config"]["continuation_players"] == continuation_players
    assert plan["search_config"]["max_decision_seconds"] == 60.0
    assert plan["search_config"]["iterations"] == 4096
    expected_experiment = mod.BILATERAL_EXPERIMENT if continuation_players == "both" else mod.EXPERIMENT
    assert plan["experiment"] == expected_experiment
    assert plan["runtime_revision"] == 2
    assert plan["belief_policy_revision"] == 2
    assert job["labels"]["belief-policy-revision"] == "2"
    assert job["labels"]["purpose"] == ("hunl-p368-bilateral-search" if continuation_players == "both"
                                         else "hunl-p368-search-comparison")
    assert plan["evaluation_design"] == dict(pilot_groups=16, minimum=1000, maximum=20000,
        effect_bb100=2.0, alpha=.05, power=.8, seed=582019)
    script = (output / "run.sh").read_text()
    assert script.startswith('export SEARCH_TASK_STARTED_UNIX="$(date +%s)"')
    assert "OMP_NUM_THREADS=1" in script
    assert "--max-seconds " + str((hours - 2) * 3600) in script
    assert "--task-max-seconds " + str(hours * 3600) in script
    assert '"max_decision_seconds":60.0' in script
    assert '"iterations":4096' in script
    assert plan["source_sha256"] == sha256_file(output / "source.tar.gz")
    with tarfile.open(output / "source.tar.gz") as archive:
        names = archive.getnames()
    assert "hunl_escher/search_comparison_cloud.py" in names
    assert "hunl_escher/search_evaluate.py" in names
    assert not any(name.startswith("outputs/") or name.endswith(".pkl") or ".env" in name for name in names)


def test_shell_script_and_config_roundtrip(tmp_path):
    mod = launcher()
    from hunl_escher.modicum import BELIEF_POLICY_REVISION, ModicumConfig
    assert mod.BELIEF_POLICY_REVISION == BELIEF_POLICY_REVISION
    config = ModicumConfig()
    plan = mod.build_bundle(tmp_path / "bundle", run_name="hunl-p368-search-test", config=config)
    assert mod.configuration(plan["search_config"]) == plan["search_config"]
    subprocess.run(["bash", "-n", str(tmp_path / "bundle/run.sh")], check=True)


def test_bilateral_config_and_explicit_option_must_agree(tmp_path):
    mod = launcher()
    plan = mod.build_bundle(tmp_path / "both", run_name="hunl-p368-bilateral-test",
                            config={"continuation_players": "both"}, continuation_players="both")
    assert plan["experiment"] == mod.BILATERAL_EXPERIMENT
    assert '\\"continuation_players\\":\\"both\\"' not in (tmp_path / "both/run.sh").read_text()
    assert '"continuation_players":"both"' in (tmp_path / "both/run.sh").read_text()
    with pytest.raises(ValueError, match="conflicts"):
        mod.build_bundle(tmp_path / "conflict", run_name="hunl-p368-search-test",
                         config={"continuation_players": "opponent"}, continuation_players="both")
    assert not (tmp_path / "conflict").exists()


def test_bilateral_identity_cannot_disagree_with_mode(tmp_path):
    mod = launcher()
    plan = mod.build_bundle(tmp_path / "bundle", run_name="hunl-p368-bilateral-test",
                            continuation_players="both")
    plan["experiment"] = mod.EXPERIMENT
    with pytest.raises(ValueError, match="pinned search comparison"):
        mod.validate_plan(plan)
    plan["experiment"] = mod.BILATERAL_EXPERIMENT
    del plan["search_config"]["continuation_players"]
    with pytest.raises(ValueError, match="complete validated"):
        mod.validate_plan(plan)


def test_current_plan_requires_complete_search_configuration(tmp_path):
    mod = launcher()
    plan = mod.build_bundle(tmp_path / "bundle", run_name="hunl-p368-search-20261205")
    del plan["search_config"]["continuation_players"]
    with pytest.raises(ValueError, match="complete validated"):
        mod.validate_plan(plan)


@pytest.mark.parametrize("continuation_players", ["opponent", "both"])
@pytest.mark.parametrize("runtime_revision", [None, 1])
def test_affected_prepared_bundle_is_rejected_before_cloud_without_rewriting(
        tmp_path, monkeypatch, continuation_players, runtime_revision):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-search-test",
                            continuation_players=continuation_players)
    if runtime_revision is None:
        del plan["runtime_revision"]
    else:
        plan["runtime_revision"] = runtime_revision
    (output / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
    before = {name: (output / name).read_bytes() for name in ("launch.json", "job.json", "run.sh", "source.tar.gz")}
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Affected bundle must not access cloud"))
    with pytest.raises(ValueError, match="affected APT bootstrap.*Prepare a fresh bundle"):
        mod.submit_prepared(output)
    assert all((output / name).read_bytes() == content for name, content in before.items())


@pytest.mark.parametrize("continuation_players", ["opponent", "both"])
@pytest.mark.parametrize("belief_policy_revision", [None, 1])
def test_bootstrap_only_bundle_rejected_before_cloud_without_rewriting(
        tmp_path, monkeypatch, continuation_players, belief_policy_revision):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-search-test",
                            continuation_players=continuation_players)
    assert plan["runtime_revision"] == 2
    if belief_policy_revision is None:
        del plan["belief_policy_revision"]
    else:
        plan["belief_policy_revision"] = belief_policy_revision
    (output / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
    before = {name: (output / name).read_bytes() for name in ("launch.json", "job.json", "run.sh", "source.tar.gz")}
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Affected bundle must not access cloud"))
    with pytest.raises(ValueError, match="predates committed-policy range bookkeeping.*Prepare a fresh bundle"):
        mod.submit_prepared(output)
    assert all((output / name).read_bytes() == content for name, content in before.items())


@pytest.mark.parametrize("hours", [-1, 0, 7, 9, 25, 48])
def test_unapproved_task_caps_rejected_before_bundle(tmp_path, hours):
    mod = launcher()
    with pytest.raises(ValueError, match="Task cap"):
        mod.build_bundle(tmp_path / "bundle", run_name="hunl-p368-search-test", max_hours=hours)
    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize("changed", ["source.tar.gz", "job.json", "run.sh"])
def test_mutated_bundle_rejected_before_network(tmp_path, monkeypatch, changed):
    mod = launcher()
    output = tmp_path / "bundle"
    mod.build_bundle(output, run_name="hunl-p368-search-test")
    (output / changed).write_bytes(b"changed")
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("No network for a changed bundle"))
    with pytest.raises(ValueError, match="changed|differs"):
        mod.submit_prepared(output)


def test_rehashed_unbounded_job_is_rejected(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-search-test")
    job = json.loads((output / "job.json").read_text())
    job["taskGroups"][0]["taskSpec"]["maxRunDuration"] = "172800s"
    (output / "job.json").write_text(json.dumps(job))
    plan["job_sha256"] = sha256_file(output / "job.json")
    (output / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("No network for a changed job"))
    with pytest.raises(ValueError, match="bounded comparison"):
        mod.submit_prepared(output)


def test_duplicate_job_and_prefix_reservation_block_replay(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    mod.build_bundle(output, run_name="hunl-p368-search-test")
    monkeypatch.setattr(mod, "verify_remote_manifest", lambda plan: None)
    calls = []
    def duplicate(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([dict(name="projects/x/locations/y/jobs/hunl-p368-search-test")]))
    monkeypatch.setattr(mod.subprocess, "run", duplicate)
    with pytest.raises(ValueError, match="already exists"):
        mod.submit_prepared(output)
    assert len(calls) == 1
    calls.clear()
    def reserved(command, **kwargs):
        calls.append(command)
        if command[1] == "batch":
            return SimpleNamespace(stdout="[]")
        assert command[1:4] == ["storage", "cp", "--if-generation-match=0"]
        assert command[-1].endswith("/launch.json")
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(mod.subprocess, "run", reserved)
    with pytest.raises(subprocess.CalledProcessError):
        mod.submit_prepared(output)
    assert len(calls) == 2


def test_submission_reconstructs_commands_instead_of_trusting_plan(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-p368-search-test")
    plan["commands"] = [["unexpected-program", "should-not-run"]]
    (output / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(mod, "verify_remote_manifest", lambda plan: None)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="[]")
    monkeypatch.setattr(mod.subprocess, "run", run)
    mod.submit_prepared(output)
    assert len(calls) == 5
    assert all(command[0] == "gcloud" for command in calls)
    assert calls[-1][1:4] == ["batch", "jobs", "submit"]


def test_submission_cannot_silently_ignore_smaller_budget_option(tmp_path, monkeypatch):
    mod = launcher()
    monkeypatch.setattr(mod, "submit_prepared", lambda *a: pytest.fail("Conflicting budget must not submit"))
    with pytest.raises(SystemExit) as exc:
        mod.main(["--submit-prepared", str(tmp_path), "--max-hours", "8"])
    assert exc.value.code == 2


def policy_fixture(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "P368.pkl").write_bytes(b"opaque fixture; must never be unpickled")
    profile = dict(cloud.benchmark_profile(368), uri="gs://test/source",
                   policy_sha256=sha256_file(source / "P368.pkl"))
    marker = dict(label="P368", sha256=profile["policy_sha256"], outer_iteration=17331,
        active_seconds=1325360., metrics=dict(policy_validation=dict(
            group_sampling="objective_mass", policy_sampling_seed=[20261115, 17331])))
    training = dict(status="TRAINING_COMPLETE", smoke=False, final_recovery_verified=True,
                    checkpoints=dict(P368=marker))
    (source / "P368.json").write_text(json.dumps(marker))
    (source / "continuation.json").write_text(json.dumps(training))
    profile["manifest_sha256"] = sha256_file(source / "continuation.json")
    monkeypatch.setattr(cloud, "benchmark_profile", lambda hours: profile)
    transfers = []
    def transfer(operation, uri, destination):
        assert operation == "cp"
        name = uri.rsplit("/", 1)[-1]
        transfers.append(name)
        shutil.copyfile(source / name, destination)
    monkeypatch.setattr(cloud, "storage", transfer)
    return source, profile, transfers


def test_only_three_verified_policy_inputs_no_recovery_or_deserialization(tmp_path, monkeypatch):
    source, profile, transfers = policy_fixture(tmp_path, monkeypatch)
    checkpoint, metadata = cloud.download_policy("gs://test/source", tmp_path / "download")
    assert transfers == ["continuation.json", "P368.json", "P368.pkl"]
    assert checkpoint.name == "P368.pkl"
    assert metadata["outer_iteration"] == 17331
    assert metadata["policy_sampling_seed"] == [20261115, 17331]
    (source / "P368.pkl").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        cloud.download_policy("gs://test/source", tmp_path / "corrupt")


def test_invalid_grouping_rejected_before_policy_download(tmp_path, monkeypatch):
    source, profile, transfers = policy_fixture(tmp_path, monkeypatch)
    marker = json.loads((source / "P368.json").read_text())
    marker["metrics"]["policy_validation"]["group_sampling"] = "uniform"
    (source / "P368.json").write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="objective_mass"):
        cloud.download_policy("gs://test/source", tmp_path / "download")
    assert transfers == ["continuation.json", "P368.json"]


def test_analytics_allowlist_excludes_models_and_partial_journal_lines(tmp_path):
    output, snapshot = tmp_path / "results", tmp_path / "snapshot"
    (output / "evaluation").mkdir(parents=True)
    (output / "evaluation/report.json").write_text('{}\n')
    (output / "evaluation/progress.jsonl").write_bytes(b'{"complete": true}\n{"partial":')
    for name in ("P368.pkl", "state.json", "source.tar.gz", "weights.json", "evaluation/weights.json"):
        (output / name).write_bytes(b"must not publish")
    cloud.snapshot_analytics(output, snapshot)
    assert sorted(str(p.relative_to(snapshot)) for p in snapshot.rglob("*") if p.is_file()) == [
        "evaluation/progress.jsonl", "evaluation/report.json"]
    assert (snapshot / "evaluation/progress.jsonl").read_bytes() == b'{"complete": true}\n'


def test_publication_runs_separate_thread_and_finalizes_after_error(tmp_path, monkeypatch):
    calls, uploaded = [], threading.Event()
    def transfer(*args):
        calls.append((threading.current_thread().name, args))
        if args[0] == "cp":
            uploaded.set()
    monkeypatch.setattr(cloud, "storage", transfer)
    with pytest.raises(RuntimeError, match="evaluation failed"):
        with cloud.publication(tmp_path / "worker", "gs://test/output", interval=.01) as (_, status, stage):
            assert uploaded.wait(2)
            stage("EVALUATING")
            raise RuntimeError("evaluation failed")
    assert any(name == "search-analytics-publisher" for name, _ in calls)
    assert calls[-1][1][0] == "cp" and calls[-1][1][-1].endswith("cloud_status.json")
    assert json.loads((tmp_path / "worker/results/cloud_status.json").read_text())["status"] == "FAILED"


def test_setup_consumes_task_budget_before_evaluation(tmp_path, monkeypatch):
    @contextmanager
    def publish(workspace, uri):
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = {}
        yield output, status, lambda value: status.update(status=value)
    monkeypatch.setattr(cloud, "publication", publish)
    monkeypatch.setattr(cloud, "download_policy", lambda *a: (tmp_path / "P368.pkl", {}))
    monkeypatch.setattr(cloud.time, "time", lambda: 100000.)
    monkeypatch.setenv("SEARCH_TASK_STARTED_UNIX", str(100000 - 24 * 3600))
    result = cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output", {})
    assert result["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"


@pytest.mark.parametrize("continuation_players", ["opponent", "both"])
def test_worker_passes_frozen_design_and_reduces_budget_after_slow_setup(tmp_path, monkeypatch, continuation_players):
    from hunl_escher import search_evaluate
    from hunl_escher.modicum import ModicumConfig
    @contextmanager
    def publish(workspace, uri):
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = {}
        yield output, status, lambda value: status.update(status=value)
    monkeypatch.setattr(cloud, "publication", publish)
    metadata = dict(policy_sha256="fixture", outer_iteration=17331)
    checkpoint = tmp_path / "P368.pkl"
    monkeypatch.setattr(cloud, "download_policy", lambda *a: (checkpoint, metadata))
    monkeypatch.setattr(cloud.time, "time", lambda: 100000.)
    monkeypatch.setenv("SEARCH_TASK_STARTED_UNIX", str(100000 - 3 * 3600))
    def evaluate(policy, output, **kwargs):
        assert policy == checkpoint
        assert kwargs["workers"] == 16
        assert kwargs["max_seconds"] == 21 * 3600 - cloud.PUBLICATION_RESERVE_SECONDS
        assert kwargs["source_metadata"] == metadata
        assert isinstance(kwargs["config"], ModicumConfig)
        assert kwargs["config"].continuation_players == continuation_players
        for key, value in cloud.EVALUATION_DESIGN.items():
            assert kwargs[key] == value
        return dict(status="COMPLETE", inference_label="COMPLETE_POWER_LIMITED")
    monkeypatch.setattr(search_evaluate, "run_evaluation", evaluate)
    result = cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output",
                              {"continuation_players": continuation_players})
    assert result["status"] == "COMPLETE"
    assert result["evaluation"]["inference_label"] == "COMPLETE_POWER_LIMITED"
    assert result["comparison"]["continuation_players"] == continuation_players
    assert result["comparison"]["belief_policy_revision"] == 2
