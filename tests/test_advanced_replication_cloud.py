"""No-cloud checks of isolation, bounded execution and complete publication."""
import json
from pathlib import Path
import subprocess

import pytest

from experiments.p368_advanced_replication import cloud, protocol


RUN_URI = cloud.DESTINATION_PREFIX + "hunl-p368-replication-test"


def test_snapshot_only_publishes_allowlist_and_complete_journal_records(tmp_path):
    source, target = tmp_path / "source", tmp_path / "snapshot"
    source.mkdir()
    for name in cloud.ANALYTICS_FILES:
        (source / name).write_bytes(b'{"complete":true}\n')
    (source / "pairs.jsonl").write_bytes(b'{"group_id":1}\n{"partial":')
    for name in ("P368.pkl", "continuation.json", "source.tar.gz", "batch-run.log"):
        (source / name).write_bytes(b"private input")
    cloud.snapshot_analytics(source, target)
    assert {p.name for p in target.iterdir()} == set(cloud.ANALYTICS_FILES)
    assert (target / "pairs.jsonl").read_bytes() == b'{"group_id":1}\n'


def test_snapshot_rejects_analytical_symlinks(tmp_path):
    (tmp_path / "pairs.jsonl").symlink_to(tmp_path / "absent")
    with pytest.raises(ValueError, match="symbolic"):
        cloud.snapshot_analytics(tmp_path, tmp_path / "snapshot")


def input_fixture(monkeypatch):
    record = dict(sha256=protocol.POLICY_SHA256, outer_iteration=17331, active_seconds=1325360.7,
        metrics=dict(policy_validation=dict(group_sampling="objective_mass", policy_sampling_seed=[20261115, 17331])))
    training = dict(status="TRAINING_COMPLETE", smoke=False, final_recovery_verified=True,
                    checkpoints={"P368": record})
    marker = dict(record, label="P368")
    contents = {"continuation.json": json.dumps(training).encode(),
                "P368.json": json.dumps(marker).encode(), "P368.pkl": b"never deserialize"}
    inputs = {name: dict(protocol.INPUTS[name], bytes=len(body)) for name, body in contents.items()}
    monkeypatch.setattr(protocol, "INPUTS", inputs)
    monkeypatch.setattr(protocol, "sha256", lambda path: inputs[Path(path).name]["sha256"])
    return contents


def test_only_three_staged_praxis_inputs_are_downloaded_and_verified(tmp_path, monkeypatch):
    contents = input_fixture(monkeypatch)
    calls = []
    def copy(*args, **kwargs):
        calls.append(args)
        Path(args[2]).write_bytes(contents[args[1].rsplit("/", 1)[1]])
    monkeypatch.setattr(cloud, "storage", copy)
    checkpoint, metadata = cloud.download_policy(RUN_URI, tmp_path / "policy")
    assert checkpoint.name == "P368.pkl"
    assert [c[1] for c in calls] == [RUN_URI + "/inputs/" + n for n in contents]
    assert metadata["source_uri"] == protocol.SOURCE_URI
    assert metadata["staged_input_uri"] == RUN_URI + "/inputs"
    assert metadata["policy_sampling_seed"] == [20261115, 17331]


@pytest.mark.parametrize("name", ["continuation.json", "P368.json", "P368.pkl"])
def test_any_staged_size_or_checksum_mismatch_stops_before_metadata(tmp_path, monkeypatch, name):
    contents = input_fixture(monkeypatch)
    monkeypatch.setattr(cloud, "storage", lambda *args, **kwargs:
        Path(args[2]).write_bytes(contents[args[1].rsplit("/", 1)[1]]))
    monkeypatch.setattr(protocol, "sha256", lambda path:
        "bad" if Path(path).name == name else protocol.INPUTS[Path(path).name]["sha256"])
    monkeypatch.setattr(cloud, "validate_training_metadata", lambda *args:
        pytest.fail("Identity validation must wait for all checksum checks"))
    with pytest.raises(ValueError, match="checksum mismatch"):
        cloud.download_policy(RUN_URI, tmp_path / "policy")


def test_training_metadata_rejects_wrong_sampling_and_production_state(monkeypatch):
    contents = input_fixture(monkeypatch)
    training = json.loads(contents["continuation.json"])
    marker = json.loads(contents["P368.json"])
    marker["metrics"]["policy_validation"]["group_sampling"] = "uniform"
    with pytest.raises(ValueError, match="objective_mass"):
        cloud.validate_training_metadata(training, marker)
    training["smoke"] = True
    with pytest.raises(ValueError, match="production"):
        cloud.validate_training_metadata(training, marker)


def test_runtime_version_check_uses_metadata_without_importing_solver(monkeypatch):
    monkeypatch.setattr(cloud.platform, "python_version", lambda: protocol.RUNTIME_VERSIONS["python"])
    monkeypatch.setattr(cloud.importlib.metadata, "version", lambda name: protocol.RUNTIME_VERSIONS[name])
    assert cloud.validate_runtime_versions() == protocol.RUNTIME_VERSIONS
    monkeypatch.setattr(cloud.platform, "python_version", lambda: "3.12.2")
    with pytest.raises(ValueError, match="Runtime versions"):
        cloud.validate_runtime_versions()


@pytest.mark.parametrize("raw", [None, "-1", "4", "01", "1.0"])
def test_only_four_valid_batch_task_indices_are_allowed(monkeypatch, raw):
    if raw is None:
        monkeypatch.delenv("BATCH_TASK_INDEX", raising=False)
    else:
        monkeypatch.setenv("BATCH_TASK_INDEX", raw)
    with pytest.raises(ValueError, match="BATCH_TASK_INDEX"):
        cloud.shard_index_from_environment()


def test_output_uri_cannot_overwrite_source_or_other_prefix():
    assert cloud.validate_output_uri(RUN_URI + "/") == RUN_URI
    for uri in (protocol.SOURCE_URI, cloud.DESTINATION_PREFIX, RUN_URI + "/shards/0"):
        with pytest.raises(ValueError):
            cloud.validate_output_uri(uri)


def test_publication_uploads_status_last_and_reports_failures(tmp_path, monkeypatch):
    uploaded = []
    def transfer(*args, **kwargs):
        uploaded.append(args)
    monkeypatch.setattr(cloud, "storage", transfer)
    with pytest.raises(RuntimeError, match="intentional"):
        with cloud.publication(tmp_path / "worker", RUN_URI, shard_index=2) as (output, status, stage):
            (output / "pairs.jsonl").write_text('{"group_id":16000}\n')
            raise RuntimeError("intentional")
    assert uploaded[-1][0] == "cp"
    assert uploaded[-1][-1] == RUN_URI + "/cloud_status.json"
    status = json.loads((tmp_path / "worker/results/cloud_status.json").read_text())
    assert status["status"] == "FAILED" and status["shard_index"] == 2


def test_final_publication_failure_cannot_return_success(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args)
    monkeypatch.setattr(cloud, "storage", fail)
    with pytest.raises(subprocess.CalledProcessError):
        with cloud.publication(tmp_path / "worker", RUN_URI) as (output, status, stage):
            stage("COMPLETE")
    status = json.loads((tmp_path / "worker/results/cloud_status.json").read_text())
    assert status["status"] == "PUBLICATION_FAILED"


def test_evaluator_timeout_terminates_entire_process_group(monkeypatch):
    calls, killed = [], []
    class Process:
        pid = 1234
        def wait(self, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                raise subprocess.TimeoutExpired("evaluator", timeout)
            return -15
    def start(command, **kwargs):
        assert command[1:3] == ["-m", "experiments.p368_advanced_replication.evaluate"]
        assert kwargs["start_new_session"] is True
        assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
        assert kwargs["env"]["MKL_NUM_THREADS"] == "1"
        return Process()
    monkeypatch.setattr(cloud.subprocess, "Popen", start)
    monkeypatch.setattr(cloud.os, "killpg", lambda pid, signum: killed.append((pid, signum)))
    with pytest.raises(subprocess.TimeoutExpired):
        cloud.run_evaluator(["run"], timeout=17)
    assert killed == [(1234, cloud.signal.SIGTERM)]


def test_failed_shard_stops_wait_without_waiting_for_full_task_budget(tmp_path, monkeypatch):
    calls = []
    def download(uri, index, destination, deadline):
        calls.append(index)
        return dict(status="FAILED") if index == 2 else None
    monkeypatch.setattr(cloud, "_download_shard", download)
    monkeypatch.setattr(cloud.time, "sleep", lambda _: pytest.fail("Known failure must not wait"))
    terminal = cloud.collect_shards(RUN_URI, tmp_path, cloud.time.time() + 1000)
    assert terminal == {2: dict(status="FAILED")}
    assert calls == [0, 1, 2, 3]


def test_complete_status_download_rejects_another_protocol(tmp_path, monkeypatch):
    def copy(*args, **kwargs):
        Path(args[2]).write_text(json.dumps(dict(status="COMPLETE", protocol_fingerprint="wrong",
                                               shard_index=1, experiment=protocol.EXPERIMENT)))
    monkeypatch.setattr(cloud, "storage", copy)
    with pytest.raises(ValueError, match="does not belong"):
        cloud._download_shard(RUN_URI, 1, tmp_path / "shard", cloud.time.time() + 100)


def test_complete_shard_retries_failed_mandatory_download_without_using_stale_copy(tmp_path, monkeypatch):
    destination = tmp_path / "shards/1"
    destination.mkdir(parents=True)
    (destination / "pairs.jsonl").write_text("stale journal\n")
    journal_attempts = 0
    status = dict(status="COMPLETE", protocol_fingerprint=protocol.fingerprint(),
        shard_index=1, experiment=protocol.EXPERIMENT, output_uri=RUN_URI + "/shards/1")
    def copy(*args, **kwargs):
        nonlocal journal_attempts
        target = Path(args[2])
        if target.name == "cloud_status.json":
            target.write_text(json.dumps(status))
        elif target.name == "pairs.jsonl":
            journal_attempts += 1
            if journal_attempts == 1:
                assert not target.exists()
                raise subprocess.CalledProcessError(1, args)
            target.write_text("fresh journal\n")
        else:
            target.write_text("{}\n")
    monkeypatch.setattr(cloud, "storage", copy)
    deadline = cloud.time.time() + 100
    assert cloud._download_shard(RUN_URI, 1, destination, deadline) is None
    assert not (destination / "pairs.jsonl").exists()
    assert cloud._download_shard(RUN_URI, 1, destination, deadline) == status
    assert journal_attempts == 2
    assert (destination / "pairs.jsonl").read_text() == "fresh journal\n"


def test_complete_shard_status_cannot_be_copied_from_another_run(tmp_path, monkeypatch):
    calls = []
    def copy(*args, **kwargs):
        calls.append(args)
        Path(args[2]).write_text(json.dumps(dict(status="COMPLETE",
            protocol_fingerprint=protocol.fingerprint(), shard_index=1,
            experiment=protocol.EXPERIMENT, output_uri=RUN_URI + "-other/shards/1")))
    monkeypatch.setattr(cloud, "storage", copy)
    with pytest.raises(ValueError, match="does not belong"):
        cloud._download_shard(RUN_URI, 1, tmp_path / "shard", cloud.time.time() + 100)
    assert len(calls) == 1


def stub_worker(monkeypatch, index):
    monkeypatch.setenv("BATCH_TASK_INDEX", str(index))
    monkeypatch.setenv("ADVANCED_REPLICATION_TASK_STARTED_UNIX", str(cloud.time.time()))
    monkeypatch.setattr(cloud, "storage", lambda *args, **kwargs: None)
    monkeypatch.setattr(cloud, "validate_runtime_versions", lambda: protocol.RUNTIME_VERSIONS)
    monkeypatch.setattr(protocol, "extract_reference", lambda p: p.mkdir())
    monkeypatch.setattr(protocol, "verify_reference", lambda p: dict(verified_files=95))
    monkeypatch.setattr(cloud, "download_policy", lambda uri, p, **kwargs: (p / "P368.pkl", dict(status="VERIFIED")))


def test_nonzero_shard_uses_disjoint_output_and_never_aggregates(tmp_path, monkeypatch):
    stub_worker(monkeypatch, 3)
    seen = []
    def run(arguments, *, timeout):
        seen.append((arguments, timeout))
        output = Path(arguments[arguments.index("--output") + 1])
        protocol.write_json(output / "report.json", dict(status="COMPLETE", completed_groups=8000))
        return 0
    monkeypatch.setattr(cloud, "run_evaluator", run)
    monkeypatch.setattr(cloud, "aggregate_run", lambda *args: pytest.fail("Only shard zero aggregates"))
    result = cloud.run_worker(tmp_path / "worker", RUN_URI)
    assert result["status"] == "COMPLETE"
    assert result["output_uri"] == RUN_URI + "/shards/3"
    arguments, timeout = seen[0]
    assert arguments[arguments.index("--shard-index") + 1] == 3
    assert 0 < timeout <= protocol.EVALUATION_MAX_SECONDS + 60


def test_shard_zero_publishes_completion_before_waiting_for_others(tmp_path, monkeypatch):
    stub_worker(monkeypatch, 0)
    uploaded = []
    monkeypatch.setattr(cloud, "storage", lambda *args, **kwargs: uploaded.append(args))
    def run(arguments, *, timeout):
        output = Path(arguments[arguments.index("--output") + 1])
        protocol.write_json(output / "report.json", dict(status="COMPLETE"))
        return 0
    def aggregate(workspace, uri, reference, deadline):
        assert uploaded[-1][-1] == RUN_URI + "/shards/0/cloud_status.json"
        assert json.loads((workspace / "shard/results/cloud_status.json").read_text())["status"] == "COMPLETE"
        return dict(status="COMPLETE")
    monkeypatch.setattr(cloud, "run_evaluator", run)
    monkeypatch.setattr(cloud, "aggregate_run", aggregate)
    assert cloud.run_worker(tmp_path / "worker", RUN_URI)["status"] == "COMPLETE"


def test_nonzero_evaluator_exit_invalidates_complete_report(tmp_path, monkeypatch):
    stub_worker(monkeypatch, 1)
    def run(arguments, *, timeout):
        output = Path(arguments[arguments.index("--output") + 1])
        protocol.write_json(output / "report.json", dict(status="COMPLETE", result=dict(confirmatory=True)))
        return 1
    monkeypatch.setattr(cloud, "run_evaluator", run)
    result = cloud.run_worker(tmp_path / "worker", RUN_URI)
    report = json.loads((tmp_path / "worker/shard/results/report.json").read_text())
    assert result["status"] != "COMPLETE" and report["status"] != "COMPLETE"
    assert report["result"]["confirmatory"] is False


def test_aggregate_never_accepts_complete_report_with_missing_shard(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "storage", lambda *args, **kwargs: None)
    monkeypatch.setattr(cloud, "collect_shards", lambda *args: {0: dict(status="COMPLETE")})
    reference = tmp_path / "reference"
    reference.mkdir()
    for i in range(protocol.SHARD_COUNT):
        directory = tmp_path / "worker/downloaded/shards" / str(i)
        directory.mkdir(parents=True)
        for name in ("design.json", "report.json", "pairs.jsonl"):
            (directory / name).write_text("{}\n")
    def run(arguments, *, timeout):
        output = Path(arguments[arguments.index("--output") + 1])
        protocol.write_json(output / "report.json", dict(status="COMPLETE", result=dict(confirmatory=True)))
        return 0
    monkeypatch.setattr(cloud, "run_evaluator", run)
    result = cloud.aggregate_run(tmp_path / "worker", RUN_URI, reference,
                                 cloud.time.time() + protocol.TASK_MAX_SECONDS)
    report = json.loads((tmp_path / "worker/aggregate/results/report.json").read_text())
    assert result["status"] == report["status"] == "INCOMPLETE"
    assert report["result"]["confirmatory"] is False


def test_missing_aggregate_files_publish_incomplete_report_without_fabricated_score(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "storage", lambda *args, **kwargs: None)
    monkeypatch.setattr(cloud, "collect_shards", lambda *args: {1: dict(status="FAILED")})
    monkeypatch.setattr(cloud, "run_evaluator", lambda *args, **kwargs:
        pytest.fail("Missing shard files cannot enter statistical aggregation"))
    reference = tmp_path / "reference"
    reference.mkdir()
    status = cloud.aggregate_run(tmp_path / "worker", RUN_URI, reference,
                                 cloud.time.time() + protocol.TASK_MAX_SECONDS)
    report = json.loads((tmp_path / "worker/aggregate/results/report.json").read_text())
    assert status["status"] == report["status"] == "INCOMPLETE"
    assert report["confirmatory"] is False and "result" not in report
    assert len(report["missing_analytical_files"]) == 12


def test_main_returns_nonzero_for_incomplete_work(monkeypatch):
    monkeypatch.setattr(cloud, "run_worker", lambda **kwargs: dict(status="INCOMPLETE"))
    with pytest.raises(SystemExit) as error:
        cloud.main(["--workspace", "/tmp/unused", "--output-uri", RUN_URI])
    assert error.value.code == 1
