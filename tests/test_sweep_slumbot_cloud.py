"""Bounded setup, analytical publication, truthful partial completion."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from hunl_escher import sweep_slumbot_cloud as cloud


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    clock, calls = [100000.], []

    @contextmanager
    def publication(workspace, uri, *, variant="combined"):
        calls.append(("variant", variant))
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = {}
        yield output, status, lambda value: status.update(status=value)

    monkeypatch.setattr(cloud, "publication", publication)
    monkeypatch.setattr(cloud.time, "time", lambda: clock[0])
    monkeypatch.setenv("SWEEP_SLUMBOT_TASK_STARTED_UNIX", str(clock[0] - 3600))
    monkeypatch.setattr(cloud.config, "verify_tested_sources", lambda *a: dict(status="VERIFIED", fixture=True))
    monkeypatch.setattr(cloud.config, "verify_source_integrity", lambda: dict(status="VERIFIED", fixture=True))

    def download(source, root, **kwargs):
        calls.append(("download", kwargs["download_uri"]))
        clock[0] += 120
        return Path(root) / "P368.pkl", {"policy_sha256": "fixture"}

    monkeypatch.setattr(cloud, "download_policy", download)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: calls.append(("torch", n))))
    return SimpleNamespace(clock=clock, calls=calls, workspace=tmp_path / "worker")


def install_benchmark(monkeypatch, callback):
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_slumbot", SimpleNamespace(run_benchmark=callback))


def test_fixed_budget_and_four_workers_reach_runner(runtime, monkeypatch):
    def benchmark(experiment, output, **kwargs):
        assert experiment == runtime.workspace / "policy"
        assert output == runtime.workspace / "results/benchmark"
        assert kwargs == dict(variant="river_sweep", max_seconds=64800, workers=4, setup_deadline_unix=107200., hard_deadline_unix=171100.)
        assert runtime.calls == [("variant", "river_sweep"), ("download", "gs://test/output/inputs"), ("torch", 1)]
        return dict(status="INCOMPLETE_TIME_LIMIT", completed_confirmation_hands=1234, workers_stopped=True)
    install_benchmark(monkeypatch, benchmark)
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="river_sweep")
    assert status["status"] == "INCOMPLETE_TIME_LIMIT"
    assert status["benchmark"]["completed_confirmation_hands"] == 1234
    assert status["benchmark"]["workers_stopped"]
    assert status["machine"] == "c4-highcpu-48" and status["machine_vcpus"] == 48
    assert status["cpu_milli"] == 48000 and status["memory_mib"] == 90000
    assert status["workers"] == 4 and status["native_threads_per_worker"] == 12
    assert status["total_native_threads"] == 48 and status["cpu_affinity_mode"] == "disjoint_12_vcpu_per_worker"
    assert status["benchmark_max_seconds"] == 64800 and status["task_max_seconds"] == 75600
    assert status["publication_reserve_seconds"] == 900
    verification = json.loads((runtime.workspace / "results/tested_source_verification.json").read_text())
    assert verification["status"] == "VERIFIED"


def test_provider_failure_reaches_cloud_status(runtime, monkeypatch):
    failure = dict(operation="new_hand", category="http_status", http_status=503,
                   worker_id=0, ordinal=5449, ambiguous=True, retried=False)
    unresolved = [dict(worker_id=0, ordinal=5449, hand_id=None)]
    install_benchmark(monkeypatch, lambda *a, **kw: dict(
        status="INCOMPLETE_PROVIDER_ERROR", workers_stopped=True,
        error_type="AmbiguousOutcome", provider_failure=failure, unresolved_hands=unresolved))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="river_sweep")
    assert status["status"] == "INCOMPLETE_PROVIDER_ERROR"
    assert status["benchmark"]["provider_failure"] == failure
    assert status["benchmark"]["unresolved_hands"] == unresolved


@pytest.mark.parametrize("study", ["slumbot", "slumbot-c4"])
def test_range_dcfr_worker_stages_model_before_private_play(runtime, monkeypatch, study):
    from hunl_escher import range_dcfr_followup as cfg
    monkeypatch.setenv("HUNL_RANGE_DCFR_SLUMBOT", study)
    uri = cfg.ROOT + cfg.RUNS[study]
    other = "slumbot" if study == "slumbot-c4" else "slumbot-c4"
    with pytest.raises(ValueError, match="dedicated"):
        cloud.run_worker(runtime.workspace, "gs://test/source", cfg.ROOT + cfg.RUNS[other], variant="range_dcfr")
    calls = []
    monkeypatch.setattr(cfg, "download_inputs", lambda study, destination, path:
                        calls.append((study, destination, path)))
    def benchmark(experiment, output, **kwargs):
        assert calls == [(study, uri, experiment)]
        assert kwargs["workers"] == 4 and kwargs["variant"] == "range_dcfr"
        return dict(status="COMPLETE", completed_confirmation_hands=4000, workers_stopped=True)
    install_benchmark(monkeypatch, benchmark)
    status = cloud.run_worker(runtime.workspace, "gs://test/source", uri, variant="range_dcfr")
    assert status["machine"] == cfg.SLUMBOT_PROFILES[study]["machine"]
    assert status["memory_mib"] == cfg.SLUMBOT_PROFILES[study]["memory_mib"]
    assert status["design"]["worker_seeds"][0] == cloud.config.action_seed("range_dcfr")
    assert status["benchmark"]["completed_confirmation_hands"] == 4000
    assert "cumulative_analysis" not in status
    assert "model.npz" in status["source_verification"]["range_dcfr_inputs"]


@pytest.mark.parametrize("extension", [cloud.config.dcfr.N4D_EXTENSION, cloud.config.v2.GENERAL_EXTENSION,
                                       cloud.config.v2.SPECIALIST_EXTENSION, *cloud.config.v2.FINAL_PAIR])
@pytest.mark.parametrize("status", ["COMPLETE", "COMPLETE_WITH_DISCARDS", "INCOMPLETE_TIME_LIMIT"])
def test_n4d_extension_settled_hands_and_pooled_report(runtime, monkeypatch, status, extension):
    from hunl_escher import range_dcfr_followup as v1
    from hunl_escher import sweep_slumbot_analysis as analysis
    v2 = extension in cloud.config.v2.EXTENSIONS
    cfg = cloud.config.v2 if v2 else v1
    reference = cfg.EXTENSIONS[extension] if v2 else "slumbot"
    final = extension in cloud.config.v2.FINAL_PAIR
    target = 4000 if final else 8000
    fresh = 11 if status == "INCOMPLETE_TIME_LIMIT" else target
    history = cfg.history_files(extension) if v2 else cfg.N4D_HISTORY
    code = cfg.FROZEN if v2 else cfg.N4D_SLUMBOT_FILES
    if final:
        code = cfg.FINAL_FROZEN
    source = cfg.P368_URI if v2 else "gs://test/source"
    monkeypatch.setenv("HUNL_RANGE_DCFR_SLUMBOT", extension)
    uri = v1.ROOT + cfg.RUNS[extension]

    def cohort(study, count, result, discarded):
        report = cloud.config.experiment_design("range_dcfr", range_study=study)
        scores = [1 if i % 2 else -2 for i in range(count)]
        gaps = [{"ordinal": 0}] if discarded else []
        report.update(workers_stopped=True, status=result, fresh_hand_attempts=count+len(gaps),
            unresolved_hands=gaps, discarded_hands=gaps, raw={"main": scores},
            total_winnings_bb=sum(scores), completed_confirmation_hands=count, completed_pilot_hands=0,
            source_manifest_sha256=v1.benchmark_profile(368)["manifest_sha256"],
            implementation_sha256=code, smoke=False)
        hands = "".join(json.dumps(dict(event="hand_result", ordinal=i+len(gaps),
            worker_id=i%4, session_hand_id=i//4+1, raw_bb=score))+"\n" for i, score in enumerate(scores))
        return {"report.json": json.dumps(report).encode(), "hand_results.jsonl": hands.encode()}

    prior_count = 8000 if v2 else 4000
    original = cohort(reference, prior_count, "COMPLETE", False)
    expected = [cfg.RUNS[reference]]
    if final:
        second = cfg.SECOND_SAMPLE[extension]
        original.update({"second_"+name: data for name, data in cohort(second, 8000, "COMPLETE", False).items()})
        prior_count += 8000
        expected.append(cfg.RUNS[second])
    for name, data in original.items():
        monkeypatch.setitem(history[name], "size", len(data))
        monkeypatch.setitem(history[name], "sha256", hashlib.sha256(data).hexdigest())

    def storage(command, source, target):
        assert command == "cp" and source == uri + "/inputs/history/" + target.name
        target.write_bytes(original[target.name])

    monkeypatch.setattr(cloud, "storage", storage)
    monkeypatch.setattr(cfg, "download_inputs", lambda *args: None)
    discarded = int(status != "COMPLETE")
    new = cohort(extension, fresh, status, discarded)

    def benchmark(experiment, output, **kwargs):
        assert kwargs["max_seconds"] == 36 * 3600
        assert kwargs["hard_deadline_unix"] == 100000 - 3600 + 141300 - 900
        assert cloud.config.experiment_design(kwargs["variant"])["total_hand_cap"] == target
        output.mkdir()
        for name, data in new.items():
            (output/name).write_bytes(data)
        return json.loads(new["report.json"])

    install_benchmark(monkeypatch, benchmark)
    with pytest.raises(ValueError, match="task cap"):
        cloud.run_worker(runtime.workspace, source, uri, variant="range_dcfr", task_max_seconds=75600)
    result = cloud.run_worker(runtime.workspace, source, uri, variant="range_dcfr", task_max_seconds=141300)
    assert result["status"] == status
    assert result["historical_source_verification"]["reference_run"] == cfg.RUNS[reference]
    pooled = result["cumulative_analysis"]
    assert pooled["planned_hands"] == prior_count + target and pooled["completed_hands"] == fresh + prior_count
    assert pooled["historical_hands"] == prior_count and pooled["new_hands"] == fresh
    assert pooled["attempts"] == fresh + prior_count + discarded and pooled["unresolved_attempts"] == discarded
    assert pooled["estimate"]["observations"] == [fresh + prior_count] and not pooled["estimate"]["confirmatory"]
    assert pooled["total_winnings_bb"] == -prior_count/2 + json.loads(new["report.json"])["total_winnings_bb"]
    assert [c["name"] for c in pooled["cohorts"]] == expected + [cfg.RUNS[extension]]
    assert pooled["status"] == ("COMPLETE" if fresh == target else "INCOMPLETE_EXTENSION")
    directory = runtime.workspace / "results/benchmark"
    assert (directory/"report.json").read_bytes() == new["report.json"]
    assert (directory/"cumulative_report.json").is_file()
    tampered = dict(json.loads(new["report.json"]), machine="c4-highcpu-48")
    (directory/"report.json").write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="machine"):
        analysis.write_n4d_dcfr_report(directory, runtime.workspace / "history", extension=extension)
    if v2:
        tampered = dict(json.loads(new["report.json"]), slumbot_calibration=reference != cfg.SPECIALIST)
        (directory/"report.json").write_text(json.dumps(tampered))
        with pytest.raises(ValueError, match="slumbot_calibration"):
            analysis.write_n4d_dcfr_report(directory, runtime.workspace / "history", extension=extension)


@pytest.mark.parametrize("extension", [cloud.config.dcfr.N4D_EXTENSION, cloud.config.v2.GENERAL_EXTENSION,
                                       cloud.config.v2.SPECIALIST_EXTENSION, *cloud.config.v2.FINAL_PAIR])
def test_n4d_extension_checks_history_before_play(runtime, monkeypatch, extension):
    from hunl_escher import range_dcfr_followup as cfg
    v2 = extension in cloud.config.v2.EXTENSIONS
    name = (cloud.config.v2 if v2 else cfg).RUNS[extension]
    source = cloud.config.v2.P368_URI if v2 else "gs://test/source"
    monkeypatch.setenv("HUNL_RANGE_DCFR_SLUMBOT", extension)
    monkeypatch.setattr(cloud, "storage", lambda command, uri, path: path.write_bytes(b"changed"))
    install_benchmark(monkeypatch, lambda *args, **kwargs: pytest.fail("No play on corrupt history"))
    with pytest.raises(ValueError, match="checksum/size mismatch"):
        cloud.run_worker(runtime.workspace, source, cfg.ROOT + name, variant="range_dcfr")
    assert runtime.calls == [("variant", "range_dcfr")]


def test_delayed_setup_reduces_allowance_and_keeps_publication_reserve(runtime, monkeypatch):
    monkeypatch.setenv("SWEEP_SLUMBOT_TASK_STARTED_UNIX", str(runtime.clock[0] - 2.9 * 3600))
    observed = []
    install_benchmark(monkeypatch, lambda *a, **kw: observed.append(kw) or dict(status="INCOMPLETE_TIME_LIMIT", workers_stopped=True))
    cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="river_sweep")
    assert observed[0]["max_seconds"] == pytest.approx(18.1 * 3600 - 120 - 900)
    assert observed[0]["hard_deadline_unix"] == 164260.
    assert observed[0]["setup_deadline_unix"] == 100360.


def test_expired_setup_skips_source_and_policy(runtime, monkeypatch):
    runtime.clock[0] += 100000
    monkeypatch.setattr(cloud.config, "verify_tested_sources", lambda *a: pytest.fail("No source processing after cap"))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="river_sweep")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT" and runtime.calls == [("variant", "river_sweep")]


def test_download_exhaustion_skips_benchmark(runtime, monkeypatch):
    monkeypatch.setenv("SWEEP_SLUMBOT_TASK_STARTED_UNIX", str(runtime.clock[0] - cloud.SETUP_MAX_SECONDS + 100))
    install_benchmark(monkeypatch, lambda *a, **k: pytest.fail("No live play after setup cap"))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="river_sweep")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert len(runtime.calls) == 2


def test_changed_tested_sources_prevent_model_download(runtime, monkeypatch):
    def changed(*args):
        raise ValueError("Tested compiled-search source changed")
    monkeypatch.setattr(cloud.config, "verify_tested_sources", changed)
    with pytest.raises(ValueError, match="source changed"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="river_sweep")
    assert runtime.calls == [("variant", "river_sweep")]


@pytest.mark.parametrize("kwargs", [dict(workers=3), dict(threads=8), dict(task_max_seconds=86400)])
def test_resource_changes_fail_before_download(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("No download"))
    with pytest.raises(ValueError, match="four workers"):
        cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output", **kwargs)


@pytest.mark.parametrize("timestamp", ["nan", "inf", "200000"])
def test_invalid_start_timestamp_rejected(runtime, monkeypatch, timestamp):
    monkeypatch.setenv("SWEEP_SLUMBOT_TASK_STARTED_UNIX", timestamp)
    with pytest.raises(ValueError, match="timestamp"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="river_sweep")
    assert not runtime.calls


@pytest.mark.parametrize("protected", cloud.PROTECTED_OUTPUT_URIS)
def test_protected_runs_and_ancestors_cannot_be_written(protected):
    for output in (protected, protected + "/nested", protected.rsplit("/", 1)[0]):
        with pytest.raises(ValueError, match="protected prior"):
            cloud.validate_destination("gs://source/model", output)


def test_snapshot_and_download_exclude_weights_logs_and_private_audit(tmp_path):
    output, snapshot = tmp_path / "results", tmp_path / "snapshot"
    output.mkdir()
    for name in (*cloud.ANALYTICS_FILES, *cloud.AUDIT_FILES):
        path = output / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text('{"complete":true}\n')
    (output / "benchmark/hand_results.jsonl").write_text('{"complete":true}\n{"partial":')
    for name in ("P368.pkl", "source.tar.gz", "batch-run.log", "token.json"):
        (output / name).write_text("excluded")
    cloud.snapshot_results(output, snapshot)
    names = {str(path.relative_to(snapshot)) for path in snapshot.rglob("*") if path.is_file()}
    assert names == set(cloud.ANALYTICS_FILES + cloud.AUDIT_FILES)
    assert (snapshot / "benchmark/hand_results.jsonl").read_text() == '{"complete":true}\n'
    assert "benchmark/backend_verification.json" in cloud.DOWNLOAD_FILES
    assert not set(cloud.AUDIT_FILES) & set(cloud.DOWNLOAD_FILES)
    assert not {"batch-run.log", "P368.pkl", "token.json"} & set(cloud.DOWNLOAD_FILES)


def test_snapshot_rejects_symlinked_parent(tmp_path):
    output = tmp_path / "results"
    output.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (output / "benchmark").symlink_to(elsewhere, target_is_directory=True)
    (elsewhere / "report.json").write_text('{}\n')
    with pytest.raises(ValueError, match="symbolic links"):
        cloud.snapshot_results(output, tmp_path / "snapshot")


def test_publication_completion_marker_follows_reports(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cloud, "storage", lambda *args: calls.append(args))
    with cloud.publication(tmp_path / "worker", "gs://test/output") as (output, status, stage):
        cloud.write_json(output / "benchmark/report.json", {"status": "COMPLETE", "completed_confirmation_hands": 4000})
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
            cloud.write_json(output / "benchmark/report.json", {"status": "COMPLETE", "completed_confirmation_hands": 4000})
            stage("COMPLETE")
    report = json.loads((output / "benchmark/report.json").read_text())
    marker = json.loads((output / "cloud_status.json").read_text())
    assert report["status"] == marker["status"] == "FAILED_PUBLICATION"
    assert report["benchmark_status"] == "COMPLETE" and report["completed_confirmation_hands"] == 4000
    assert len(calls) == 2 and calls[-1][0] == "cp"


def test_setup_exception_publishes_explicit_zero_hand_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "storage", lambda *a: None)
    with pytest.raises(ValueError):
        with cloud.publication(tmp_path / "worker", "gs://test/output"):
            raise ValueError("fixture setup failure")
    report = json.loads((tmp_path / "worker/results/benchmark/report.json").read_text())
    assert report["status"] == "FAILED" and report["completed_confirmation_hands"] == 0
    assert report["workers_stopped"] and not report["play_started"]


@pytest.mark.parametrize("report", [None, {}, {"status": None}])
def test_missing_completion_status_rejected(runtime, monkeypatch, report):
    install_benchmark(monkeypatch, lambda *a, **k: report)
    with pytest.raises(ValueError, match="explicit completion status"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="river_sweep")


def test_history_download_reads_only_two_staged_analytical_files(tmp_path, monkeypatch):
    payloads = {"report.json": b'{"status":"COMPLETE"}\n',
                "hand_results.jsonl": b'{"score":1}\n'}
    monkeypatch.setattr(cloud.config, "HISTORICAL_FILES", {
        name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()})
    monkeypatch.setattr(cloud.config, "HISTORICAL_SIZES", {
        name: len(data) for name, data in payloads.items()})
    calls = []

    def storage(command, uri, path):
        calls.append((command, uri))
        Path(path).write_bytes(payloads[Path(path).name])

    monkeypatch.setattr(cloud, "storage", storage)
    root, verification = cloud.download_history(tmp_path / "history", "gs://test/new")
    assert calls == [("cp", "gs://test/new/inputs/history/" + name) for name in payloads]
    assert verification["status"] == "VERIFIED"
    assert set(verification["files"]) == set(payloads)
    assert all(row["source_uri"].startswith(cloud.config.HISTORICAL_OUTPUT_URI)
               for row in verification["files"].values())
    (root / "report.json").write_text("changed")
    with pytest.raises(FileExistsError):
        cloud.download_history(root, "gs://test/new")


def test_historical_hash_mismatch_cannot_reach_live_play(runtime, monkeypatch):
    monkeypatch.setattr(cloud, "storage", lambda command, uri, path: Path(path).write_bytes(b"corrupt"))
    install_benchmark(monkeypatch, lambda *a, **k: pytest.fail("No live play on corrupt history"))
    with pytest.raises(ValueError, match="checksum/size mismatch"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="combined")
    assert runtime.calls == [("variant", "combined")]


def install_history_and_analysis(monkeypatch, callback):
    def download(root, uri, *, dcfr_extension=None):
        assert dcfr_extension is None
        root = Path(root)
        root.mkdir(parents=True)
        return root, dict(status="VERIFIED", fixture=True)
    monkeypatch.setattr(cloud, "download_history", download)
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_slumbot_analysis",
                        SimpleNamespace(write_cumulative_report=callback))


def test_combined_aggregates_only_after_workers_stop_and_carries_memory(runtime, monkeypatch):
    report = dict(status="COMPLETE", workers_stopped=True,
        completed_confirmation_hands=4000, memory_use={"sampled_peak_rss_bytes": 123456})
    calls = []
    install_history_and_analysis(monkeypatch,
        lambda *args: calls.append(args) or dict(status="COMPLETE", total_hands=8000))
    install_benchmark(monkeypatch, lambda *a, **kw: report)
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="combined")
    assert calls == [(runtime.workspace / "results/benchmark",
                      runtime.workspace / "history/report.json",
                      runtime.workspace / "history/hand_results.jsonl")]
    assert status["status"] == "COMPLETE"
    assert status["cumulative_analysis"]["total_hands"] == 8000
    assert status["benchmark"]["memory_use"] == report["memory_use"]


def test_partial_combined_result_remains_partial_after_cumulative_analysis(runtime, monkeypatch):
    install_history_and_analysis(monkeypatch, lambda *args: dict(status="INCOMPLETE_EXTENSION", total_hands=4100))
    install_benchmark(monkeypatch, lambda *a, **kw: dict(status="INCOMPLETE_TIME_LIMIT",
        workers_stopped=True, completed_confirmation_hands=100))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="combined")
    assert status["status"] == "INCOMPLETE_TIME_LIMIT"
    assert status["benchmark"]["completed_confirmation_hands"] == 100
    assert status["cumulative_analysis"]["status"] == "INCOMPLETE_EXTENSION"


def test_cumulative_failure_preserves_primary_result_and_fails_overall_task(runtime, monkeypatch):
    def broken(*args):
        raise ValueError("fixture incompatible history")
    install_history_and_analysis(monkeypatch, broken)
    install_benchmark(monkeypatch, lambda *a, **kw: dict(status="COMPLETE",
        workers_stopped=True, completed_confirmation_hands=4000, estimate={"mean": 1.5}))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="combined")
    saved = json.loads((runtime.workspace / "results/benchmark/report.json").read_text())
    assert status["status"] == saved["status"] == "FAILED_ANALYSIS"
    assert saved["benchmark_status"] == "COMPLETE"
    assert saved["estimate"] == {"mean": 1.5} and saved["completed_confirmation_hands"] == 4000


@pytest.mark.parametrize("cumulative", [None, {}, {"status": "FAILED"}])
def test_invalid_cumulative_return_cannot_publish_complete(runtime, monkeypatch, cumulative):
    install_history_and_analysis(monkeypatch, lambda *a: cumulative)
    install_benchmark(monkeypatch, lambda *a, **kw: dict(status="COMPLETE",
        workers_stopped=True, completed_confirmation_hands=4000))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="combined")
    assert status["status"] == "FAILED_ANALYSIS"


def test_sweep_only_never_reads_history_or_pools(runtime, monkeypatch):
    monkeypatch.setattr(cloud, "download_history", lambda *a: pytest.fail("No combined history for sweep-only"))
    monkeypatch.setitem(sys.modules, "hunl_escher.sweep_slumbot_analysis", SimpleNamespace(
        write_cumulative_report=lambda *a: pytest.fail("Never pool unlike agents")))
    install_benchmark(monkeypatch, lambda *a, **kw: dict(status="COMPLETE", workers_stopped=True))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="river_sweep")
    assert status["status"] == "COMPLETE" and "cumulative_analysis" not in status


def test_unverified_worker_shutdown_cannot_be_complete_or_pooled(runtime, monkeypatch):
    install_history_and_analysis(monkeypatch, lambda *a: pytest.fail("Do not aggregate while workers may run"))
    install_benchmark(monkeypatch, lambda *a, **kw: dict(status="COMPLETE", workers_stopped=False))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="combined")
    assert status["status"] == "FAILED_WORKER_STOP"


def test_source_integrity_failure_precedes_model_or_history_reads(runtime, monkeypatch):
    def broken():
        raise ValueError("Archived runtime source changed")
    monkeypatch.setattr(cloud.config, "verify_source_integrity", broken)
    monkeypatch.setattr(cloud, "download_history", lambda *a: pytest.fail("No reads with unverified sources"))
    with pytest.raises(ValueError, match="source changed"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="combined")
    assert runtime.calls == [("variant", "combined")]


def test_settled_target_with_discards_exits_successfully(runtime, monkeypatch):
    install_benchmark(monkeypatch, lambda *a, **kw: dict(
        status="COMPLETE_WITH_DISCARDS", workers_stopped=True,
        completed_confirmation_hands=4000, fresh_hand_attempts=4001,
        discarded_hand_count=1, discarded_hands=[dict(ordinal=7)]))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output", variant="river_sweep")
    assert status["status"] == "COMPLETE_WITH_DISCARDS"
    assert status["benchmark"]["discarded_hand_count"] == 1
    assert status["benchmark"]["discarded_hands"] == [dict(ordinal=7)]
    monkeypatch.setattr(cloud, "run_worker", lambda **kw: status)
    cloud.main(["--variant", "river_sweep", "--workspace", str(runtime.workspace),
                "--source-uri", "gs://test/source", "--output-uri", "gs://test/output"])
