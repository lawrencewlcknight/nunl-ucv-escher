"""Preparation, qualification and scored play have separate enforced budgets."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from hunl_escher import preflop_search_cloud as cloud


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    clock, calls = [100000.], []
    artifact = str(tmp_path / 'artifact')
    @contextmanager
    def publication(workspace, uri):
        output = Path(workspace) / 'results'
        output.mkdir(parents=True)
        status = {}
        yield output, status, lambda value: status.update(status=value)
    monkeypatch.setattr(cloud, 'publication', publication)
    monkeypatch.setattr(cloud.time, 'time', lambda: clock[0])
    monkeypatch.setenv('PREFLOP_SEARCH_TASK_STARTED_UNIX', str(clock[0] - 600))
    def download(source, root, **kwargs):
        calls.append(('download', kwargs['download_uri']))
        return tmp_path / 'P368.pkl', {'policy_sha256': 'checkpoint'}
    monkeypatch.setattr(cloud, 'download_policy', download)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(set_num_threads=lambda n: calls.append(('torch', n))))
    preparation = dict(status='PASS', admission_gate_passed=True, workers_stopped=True,
        artifact_directory=artifact, artifact_manifest_sha256='a' * 64)
    def prepare(checkpoint, output, **kwargs):
        calls.append(('prepare', kwargs))
        clock[0] += 14400
        return preparation.copy()
    def validate(directory, **kwargs):
        calls.append(('validate', directory, kwargs))
        assert kwargs == dict(checkpoint_hash='checkpoint', expected_manifest_sha256='a' * 64)
    monkeypatch.setattr(cloud, 'publish_preparation_artifact', lambda *a, **k: dict(status='VERIFIED'))
    monkeypatch.setitem(sys.modules, 'hunl_escher.preflop_preparation',
        SimpleNamespace(prepare=prepare, validate_artifact=validate))
    qualification = dict(status='PASS', workers_stopped=True, admission_gate_passed=True,
        selected_layout=dict(workers=2, threads=12),
        configurations=cloud.policy_configurations(12, artifact_directory=artifact),
        artifact_directory=artifact, artifact_manifest_sha256='a' * 64)
    def preflight(checkpoint, output, **kwargs):
        calls.append(('preflight', kwargs))
        clock[0] += 120
        return qualification.copy()
    monkeypatch.setitem(sys.modules, 'hunl_escher.preflop_search_preflight', SimpleNamespace(run_preflight=preflight))
    return SimpleNamespace(clock=clock, calls=calls, workspace=tmp_path / 'worker',
        artifact=artifact, preparation=preparation, qualification=qualification)


def test_preparation_and_qualification_do_not_shorten_twelve_hours(runtime, monkeypatch):
    def evaluate(checkpoint, output, **kwargs):
        assert ('prepare', dict(max_seconds=14400)) in runtime.calls
        assert ('preflight', dict(max_seconds=2700, artifact_directory=runtime.artifact)) in runtime.calls
        assert 'max_seconds' not in kwargs
        assert kwargs['qualification']['configurations'] == cloud.policy_configurations(12, runtime.artifact)
        assert kwargs['seed'] == 20261224
        return dict(status='COMPLETE_TIME_BUDGET', completed_hands=200, workers_stopped=True)
    monkeypatch.setitem(sys.modules, 'hunl_escher.preflop_search_evaluate', SimpleNamespace(run_evaluation=evaluate))
    status = cloud.run_worker(runtime.workspace, 'gs://test/source', 'gs://test/output')
    assert status['status'] == 'COMPLETE_TIME_BUDGET'
    assert status['play_seconds'] == 43200
    assert status['setup_deadline_unix'] == 100000 - 600 + 3600
    assert len([row for row in runtime.calls if row[0] == 'validate']) == 2
    report = json.loads((runtime.workspace / 'results/report.json').read_text())
    assert report['engineering_preflight']['excluded_from_scored_play_budget']
    assert report['preparation']['excluded_from_scored_play_budget']


@pytest.mark.parametrize('field,value', [('status','FAIL'), ('workers_stopped',False),
    ('admission_gate_passed',False), ('artifact_directory',''), ('artifact_manifest_sha256','')])
def test_preparation_failure_never_starts_qualification_or_play(runtime, monkeypatch, field, value):
    runtime.preparation[field] = value
    monkeypatch.setitem(sys.modules, 'hunl_escher.preflop_search_preflight',
        SimpleNamespace(run_preflight=lambda *a, **k: pytest.fail('No qualification')))
    monkeypatch.setitem(sys.modules, 'hunl_escher.preflop_search_evaluate',
        SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail('No play')))
    status = cloud.run_worker(runtime.workspace, 'gs://test/source', 'gs://test/output')
    assert status['status'] == 'PREPARATION_QUALITY_GATE_FAILED'
    assert not status['evaluation_started']


@pytest.mark.parametrize('field,value', [('status','FAIL'), ('workers_stopped',False),
    ('admission_gate_passed',False), ('artifact_directory','other'), ('artifact_manifest_sha256','b'*64),
    ('configurations',{}), ('selected_layout',dict(workers=3,threads=8))])
def test_qualification_must_match_frozen_artifact_and_both_configurations(runtime, monkeypatch, field, value):
    runtime.qualification[field] = value
    monkeypatch.setitem(sys.modules, 'hunl_escher.preflop_search_evaluate',
        SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail('No play')))
    status = cloud.run_worker(runtime.workspace, 'gs://test/source', 'gs://test/output')
    assert status['status'] == 'QUALITY_GATE_FAILED'
    report = json.loads((runtime.workspace / 'results/report.json').read_text())
    assert report['completed_hands'] == 0 and not report['play_started']


def test_expired_setup_never_downloads(runtime):
    runtime.clock[0] += 3600
    status = cloud.run_worker(runtime.workspace, 'gs://test/source', 'gs://test/output')
    assert status['status'] == 'INCOMPLETE_SETUP_TIME_LIMIT' and not runtime.calls


def test_preparation_overrun_never_silently_borrows_play_budget(runtime, monkeypatch):
    def prepare(*args, **kwargs):
        runtime.clock[0] += 14431
        return runtime.preparation
    monkeypatch.setitem(sys.modules, 'hunl_escher.preflop_preparation',
        SimpleNamespace(prepare=prepare, validate_artifact=lambda *a, **k: None))
    monkeypatch.setitem(sys.modules, 'hunl_escher.preflop_search_evaluate',
        SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail('No play')))
    status = cloud.run_worker(runtime.workspace, 'gs://test/source', 'gs://test/output')
    assert status['status'] == 'PREPARATION_QUALITY_GATE_FAILED'


def test_qualification_overrun_never_shortens_play(runtime, monkeypatch):
    def preflight(*a, **k):
        runtime.clock[0] += 20000
        return runtime.qualification
    monkeypatch.setitem(sys.modules, 'hunl_escher.preflop_search_preflight', SimpleNamespace(run_preflight=preflight))
    monkeypatch.setitem(sys.modules, 'hunl_escher.preflop_search_evaluate',
        SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail('No play')))
    status = cloud.run_worker(runtime.workspace, 'gs://test/source', 'gs://test/output')
    assert status['status'] == 'QUALITY_GATE_FAILED'


@pytest.mark.parametrize('seconds', [57600,64800,70000])
def test_fixed_task_cap_rejects_mutation_before_cloud(tmp_path, seconds):
    with pytest.raises(ValueError, match='19h total task'):
        cloud.run_worker(tmp_path, 'gs://a', 'gs://b', task_max_seconds=seconds)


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
    from hunl_escher.preflop_search_evaluate import default_configurations
    from dataclasses import asdict
    from hunl_escher.preflop_search import PreflopSearchConfig
    from hunl_escher.combined_balanced_flop_search import CombinedBalancedFlopConfig
    configs = cloud.policy_configurations()
    assert configs == default_configurations(threads=12)
    assert asdict(PreflopSearchConfig(**configs["preflop"])) == configs["preflop"]
    assert asdict(CombinedBalancedFlopConfig(**configs["balanced_flop"])) == configs["balanced_flop"]
    for arm in ("preflop", "balanced_flop"):
        assert configs[arm]["solver_threads"] == 12
        assert configs[arm]["late_iterations"] == 1048576
        assert configs[arm]["batch_size"] == 48
        assert configs[arm]["turn_min_iterations"] == 64
        assert configs[arm]["late_average_delay"] == 16
        assert configs[arm]["late_prior_iterations"] == 64
    assert configs["balanced_flop"]["parallel_rollout_workers"] == 10
    assert configs["balanced_flop"]["early_buckets"] == 16
    assert configs["preflop"]["early_buckets"] == 16
    assert configs["preflop"]["preflop_buckets"] == 169
    for key, value in configs["balanced_flop"].items():
        assert configs["preflop"][key] == value


@pytest.mark.parametrize("threads", [8, 16, 24])
def test_unsupported_match_width_is_rejected(threads):
    with pytest.raises(ValueError, match="twelve-thread"):
        cloud.policy_configurations(threads)


@pytest.mark.parametrize("layout", [dict(workers=4, threads=6), dict(workers=3, threads=8), dict(workers=3, threads=12), None])
def test_unqualified_layout_never_starts_play(runtime, monkeypatch, layout):
    result = dict(status="PASS", workers_stopped=True, admission_gate_passed=True,
                  selected_layout=layout, configurations=cloud.policy_configurations())
    monkeypatch.setitem(sys.modules, "hunl_escher.preflop_search_preflight", SimpleNamespace(run_preflight=lambda *a, **k: result))
    monkeypatch.setitem(sys.modules, "hunl_escher.preflop_search_evaluate", SimpleNamespace(run_evaluation=lambda *a, **k: pytest.fail("No play")))
    assert cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")["status"] == "QUALITY_GATE_FAILED"


@pytest.mark.parametrize("stopped", [False, None, 1])
def test_completion_requires_explicit_verified_shutdown(runtime, monkeypatch, stopped):
    monkeypatch.setitem(sys.modules, "hunl_escher.preflop_search_evaluate",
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
    monkeypatch.setitem(sys.modules, "hunl_escher.preflop_search_evaluate", SimpleNamespace(run_evaluation=evaluate))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert stages == ["OFFLINE_PREPARATION", "PRESERVING_PREPARATION_ARTIFACT", "ENGINEERING_PREFLIGHT", "INITIALIZING_MATCH_WORKERS", "PLAYING", "COMPLETE_TIME_BUDGET"]
    assert status["play_started"] is True


def test_frozen_artifact_uploads_are_create_only_verified_and_manifest_last(tmp_path, monkeypatch):
    import hashlib
    files = {}
    for name in ('priors.json', 'payoffs.json', 'validation.json'):
        payload = json.dumps(dict(name=name)).encode()
        (tmp_path / name).write_bytes(payload)
        files[name] = hashlib.sha256(payload).hexdigest()
    manifest = dict(files=files, status='PASS')
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    digest = hashlib.sha256((tmp_path / 'manifest.json').read_bytes()).hexdigest()
    calls, remote = [], {}
    def run(command, **kwargs):
        calls.append(command)
        assert 0 < kwargs['timeout'] <= 300
        if command[2] == 'cp':
            assert command[3] == '--if-generation-match=0'
            remote[command[5]] = Path(command[4]).read_bytes()
            return SimpleNamespace(stdout=b'')
        return SimpleNamespace(stdout=remote[command[3]])
    monkeypatch.setattr(cloud.subprocess, 'run', run)
    report = cloud.publish_preparation_artifact(tmp_path, 'gs://bucket/run', manifest, digest)
    assert report['status'] == 'VERIFIED' and report['manifest_uploaded_last']
    assert calls[-2][-1] == 'gs://bucket/run/preparation-artifact/manifest.json'
    assert calls[-1][-1] == calls[-2][-1]
    assert len(calls) == 8
    assert not {'priors.json', 'payoffs.json', 'validation.json', 'manifest.json'} & set(cloud.DOWNLOAD_FILES)


def test_artifact_remote_checksum_failure_never_publishes_manifest(tmp_path, monkeypatch):
    import hashlib
    payload = b'{}'
    sha = hashlib.sha256(payload).hexdigest()
    manifest = dict(files={name:sha for name in ('priors.json','payoffs.json','validation.json')})
    for name in manifest['files']:
        (tmp_path / name).write_bytes(payload)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=b'corrupt')
    monkeypatch.setattr(cloud.subprocess, 'run', run)
    with pytest.raises(ValueError, match='checksum mismatch'):
        cloud.publish_preparation_artifact(tmp_path, 'gs://bucket/run', manifest, 'a'*64)
    assert len(calls) == 2
    assert not any(command[-1].endswith('manifest.json') for command in calls)
