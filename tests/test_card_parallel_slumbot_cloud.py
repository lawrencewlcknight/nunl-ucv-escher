"""Bounded setup, analytical publication, truthful partial completion."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from hunl_escher import card_parallel_slumbot_cloud as cloud


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    clock, calls = [100000.], []

    @contextmanager
    def publication(workspace, uri):
        output = Path(workspace) / "results"
        output.mkdir(parents=True)
        status = {}
        yield output, status, lambda value: status.update(status=value)

    monkeypatch.setattr(cloud, "publication", publication)
    monkeypatch.setattr(cloud.time, "time", lambda: clock[0])
    monkeypatch.setenv("CARD_PARALLEL_SLUMBOT_TASK_STARTED_UNIX", str(clock[0] - 3600))
    monkeypatch.setattr(cloud.config, "verify_source_integrity", lambda: dict(status="VERIFIED", fixture=True))
    monkeypatch.setattr(cloud.config, "verify_tested_sources", lambda: dict(status="VERIFIED", fixture=True))

    def download(source, root, **kwargs):
        calls.append(("download", kwargs["download_uri"]))
        clock[0] += 120
        return Path(root) / "P368.pkl", {"policy_sha256": "fixture"}

    monkeypatch.setattr(cloud, "download_policy", download)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda n: calls.append(("torch", n))))
    return SimpleNamespace(clock=clock, calls=calls, workspace=tmp_path / "worker")


def install_benchmark(monkeypatch, callback):
    monkeypatch.setitem(sys.modules, "hunl_escher.card_parallel_slumbot", SimpleNamespace(run_benchmark=callback))


def test_fixed_budget_and_three_workers_reach_runner(runtime, monkeypatch):
    def benchmark(experiment, output, **kwargs):
        assert experiment == runtime.workspace / "policy"
        assert output == runtime.workspace / "results/benchmark"
        assert kwargs == dict(max_seconds=86400, workers=3, setup_deadline_unix=107200., hard_deadline_unix=193600.)
        assert runtime.calls == [("download", "gs://test/output/inputs"), ("torch", 1)]
        return dict(status="INCOMPLETE_TIME_LIMIT", completed_confirmation_hands=1234, workers_stopped=True)
    install_benchmark(monkeypatch, benchmark)
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_TIME_LIMIT"
    assert status["benchmark"]["completed_confirmation_hands"] == 1234
    assert status["benchmark"]["workers_stopped"]
    assert status["machine"] == "c4-standard-48" and status["machine_vcpus"] == 48
    assert status["cpu_milli"] == 48000 and status["memory_mib"] == 180000
    assert status["workers"] == 3 and status["native_threads_per_worker"] == 16
    assert status["total_native_threads"] == 48 and status["cpu_affinity_mode"] == "disjoint_16_vcpu_per_worker"
    assert status["benchmark_max_seconds"] == 86400 and status["task_max_seconds"] == 100800
    assert status["publication_reserve_seconds"] == 3600
    verification = json.loads((runtime.workspace / "results/tested_source_verification.json").read_text())
    assert verification["status"] == "VERIFIED"


def test_delayed_setup_reduces_allowance_and_keeps_publication_reserve(runtime, monkeypatch):
    monkeypatch.setenv("CARD_PARALLEL_SLUMBOT_TASK_STARTED_UNIX", str(runtime.clock[0] - 2.9 * 3600))
    observed = []
    install_benchmark(monkeypatch, lambda *a, **kw: observed.append(kw) or dict(status="INCOMPLETE_TIME_LIMIT"))
    cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert observed[0]["max_seconds"] == 24 * 3600
    assert observed[0]["hard_deadline_unix"] == 186760.
    assert observed[0]["setup_deadline_unix"] == 100360.


def test_expired_setup_skips_source_and_policy(runtime, monkeypatch):
    runtime.clock[0] += 100000
    monkeypatch.setattr(cloud.config, "verify_tested_sources", lambda: pytest.fail("No source processing after cap"))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT" and not runtime.calls


def test_download_exhaustion_skips_benchmark(runtime, monkeypatch):
    monkeypatch.setenv("CARD_PARALLEL_SLUMBOT_TASK_STARTED_UNIX", str(runtime.clock[0] - cloud.SETUP_MAX_SECONDS + 100))
    install_benchmark(monkeypatch, lambda *a, **k: pytest.fail("No live play after setup cap"))
    status = cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT"
    assert len(runtime.calls) == 1


def test_changed_tested_sources_prevent_model_download(runtime, monkeypatch):
    def changed():
        raise ValueError("Tested compiled-search source changed")
    monkeypatch.setattr(cloud.config, "verify_tested_sources", changed)
    with pytest.raises(ValueError, match="source changed"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert not runtime.calls


@pytest.mark.parametrize("kwargs", [dict(workers=4), dict(threads=8), dict(task_max_seconds=86400)])
def test_resource_changes_fail_before_download(tmp_path, monkeypatch, kwargs):
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **k: pytest.fail("No download"))
    with pytest.raises(ValueError, match="three workers"):
        cloud.run_worker(tmp_path / "worker", "gs://test/source", "gs://test/output", **kwargs)


@pytest.mark.parametrize("timestamp", ["nan", "inf", "200000"])
def test_invalid_start_timestamp_rejected(runtime, monkeypatch, timestamp):
    monkeypatch.setenv("CARD_PARALLEL_SLUMBOT_TASK_STARTED_UNIX", timestamp)
    with pytest.raises(ValueError, match="timestamp"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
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
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")


def test_changed_new_source_prevents_download(runtime, monkeypatch):
    def changed():
        raise ValueError("Archived runtime source changed")
    monkeypatch.setattr(cloud.config, "verify_source_integrity", changed)
    with pytest.raises(ValueError, match="source changed"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    assert not runtime.calls


@pytest.mark.parametrize("change", [dict(completed_confirmation_hands=3999),
    dict(completed_pilot_hands=1), dict(workers_stopped=False),
    dict(unresolved_hand_attempts=[{"hand":4000}])])
def test_complete_report_requires_full_sample_and_stopped_workers(runtime, monkeypatch, change):
    report = dict(status="COMPLETE", completed_confirmation_hands=4000,
                  completed_pilot_hands=0, workers_stopped=True)
    report.update(change)
    install_benchmark(monkeypatch, lambda *a, **kw: report)
    with pytest.raises(ValueError, match="requires all 4000"):
        cloud.run_worker(runtime.workspace, "gs://test/source", "gs://test/output")
    persisted = json.loads((runtime.workspace / "results/benchmark/report.json").read_text())
    assert persisted["status"] == "FAILED_INVALID_COMPLETION"


@pytest.fixture
def launcher(monkeypatch):
    import importlib.util
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    spec = importlib.util.spec_from_file_location("card_parallel_launcher", root / "tools/launch_card_parallel_slumbot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_config_fixed_deployment_and_scaling_are_separate():
    config = cloud.config
    for threads in (12,16):
        row = config.search_configuration(threads)
        assert row["solver_threads"] == threads and row["card_workers"] == 4
        assert row["fixed_turn_mixture"] == .875 and row["fixed_river_mixture"] == 1.
        assert row["batch_size"] == 48 and row["late_iterations"] == 1048576
    with pytest.raises(ValueError):
        config.search_configuration(8)
    design = config.experiment_design()
    assert design["pilot_hands"] == 0 and design["confirmation_hands"] == 4000
    assert design["preflight_design"]["threads"] == [12,16]
    assert design["preflight_design"]["concurrent_positions"] == 3
    assert not design["throughput_gate_enabled"]
    assert design["private_slumbot_session"] and design["anonymous_session"]


def test_bundle_pins_budget_resources_source_and_no_live_submission(tmp_path, monkeypatch, launcher):
    import tarfile
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Offline preparation called cloud"))
    output = tmp_path / "bundle"
    plan = launcher.build_bundle(output)
    assert launcher.validate_prepared(output) == plan
    assert plan["job_name"] == "hunl-p368-card-parallel-slumbot-20261219"
    assert plan["project"] == "praxis-citron-391817" and plan["region"] == "us-central1"
    assert plan["workers"] == 3 and plan["native_threads_per_worker"] == 16
    assert plan["card_workers"] == 4 and plan["total_native_threads"] == 48
    assert plan["fixed_turn_mixture"] == .875 and plan["fixed_river_mixture"] == 1.
    assert plan["task_max_seconds"] == 100800 and plan["benchmark_max_seconds"] == 86400
    assert plan["setup_max_seconds"] == 10800 and plan["publication_reserve_seconds"] == 3600
    assert plan["decision_soft_limit_seconds"] == 60 and plan["decision_watchdog_seconds"] == 75
    assert plan["scored_play_estimate_hours"] == [13,15]
    assert not plan["runtime_estimate_validated"] and not plan["throughput_gate_enabled"]
    assert plan["policy_class"] == "CardParallelSearchPolicy"
    assert plan["solver_class"] == "CardParallelRangeSearch"
    assert plan["global_max_http_in_flight"] == 1 and plan["automatic_game_request_retries"] == 0
    assert plan["total_hands"] == 4000 and plan["pilot_hands"] == 0
    task_group, = json.loads((output / "job.json").read_text())["taskGroups"]
    task = task_group["taskSpec"]
    assert task_group["taskCount"] == task_group["parallelism"] == 1
    assert task["maxRunDuration"] == "100800s" and task["maxRetryCount"] == 0
    assert task["computeResource"] == dict(cpuMilli=48000, memoryMib=180000)
    script = (output / "run.sh").read_text()
    assert script.index("CARD_PARALLEL_SLUMBOT_TASK_STARTED_UNIX") < script.index("apt-get")
    assert "timeout --signal=TERM --kill-after=15s 100785s" in script
    assert "--workers 3 --threads 16 --task-max-seconds 100800" in script
    assert "CARD_PARALLEL_SETUP_REMAINING=$((10800 - $(date +%s) + CARD_PARALLEL_SLUMBOT_TASK_STARTED_UNIX))" in script
    assert "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in script
    assert {"P368.pkl","benchmark/hands.jsonl","batch-run.log"}.isdisjoint(plan["download_files"])
    assert "new_source_verification.json" in plan["download_files"]
    with tarfile.open(output / "source.tar.gz") as archive:
        names=archive.getnames()
        manifest=json.loads(archive.extractfile("source_integrity.json").read())
    assert set(manifest["files"]) == set(names)-{"source_integrity.json"}
    assert "hunl_escher/card_parallel_kernel.cpp" in names
    assert not any(name.startswith("outputs/") or name.endswith((".pkl",".so",".dylib",".env")) for name in names)


def test_preparation_is_stdlib_only_and_shell_valid(tmp_path):
    import subprocess
    root=Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable,"-S",str(root/"tools/launch_card_parallel_slumbot.py"),
                    "--output",str(tmp_path/"bundle")],check=True,capture_output=True)
    subprocess.run(["bash","-n",str(tmp_path/"bundle/run.sh")],check=True)


@pytest.mark.parametrize("field,value",[("workers",4),("native_threads_per_worker",12),
    ("total_hands",8000),("pilot_hands",100),("machine","c4-standard-24"),
    ("fixed_turn_mixture",.9),("fixed_river_mixture",.9),("task_max_seconds",75600),
    ("throughput_gate_enabled",True),("project","other-project"),("card_workers",8)])
def test_mutated_plan_fails_before_any_cloud_call(tmp_path,monkeypatch,launcher,field,value):
    output=tmp_path/"bundle"
    plan=launcher.build_bundle(output)
    plan[field]=value
    plan["plan_sha256"]=launcher.plan_digest(plan)
    (output/"launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(launcher.subprocess,"run",lambda *a,**kw:pytest.fail("Cloud called for invalid plan"))
    with pytest.raises(ValueError,match="pinned card-parallel"):
        launcher.submit_prepared(output)


@pytest.mark.parametrize("filename",["source.tar.gz","job.json","run.sh","launch.json"])
def test_modified_bundle_rejected_before_cloud(tmp_path,monkeypatch,launcher,filename):
    output=tmp_path/"bundle"
    launcher.build_bundle(output)
    with (output/filename).open("ab") as file:
        file.write(b"changed")
    monkeypatch.setattr(launcher.subprocess,"run",lambda *a,**kw:pytest.fail("Cloud called for changed bundle"))
    with pytest.raises((ValueError,json.JSONDecodeError)):
        launcher.submit_prepared(output)


def test_archive_new_source_tamper_rejected(tmp_path,launcher):
    import io,tarfile
    output=tmp_path/"bundle"
    launcher.build_bundle(output)
    with tarfile.open(output/"source.tar.gz") as archive:
        contents=[(member,archive.extractfile(member).read()) for member in archive.getmembers()]
    with tarfile.open(output/"source.tar.gz","w:gz") as archive:
        for member,data in contents:
            if member.name=="hunl_escher/card_parallel_slumbot.py":
                data+=b"\n# changed\n"
                member.size=len(data)
            archive.addfile(member,io.BytesIO(data))
    with pytest.raises(ValueError,match="integrity mismatch"):
        launcher.verify_source_archive(output/"source.tar.gz")


def test_runtime_manifest_validates_every_source_and_detects_change(tmp_path,launcher):
    import tarfile
    output=tmp_path/"bundle"
    launcher.build_bundle(output)
    runtime=tmp_path/"runtime"
    runtime.mkdir()
    with tarfile.open(output/"source.tar.gz") as archive:
        archive.extractall(runtime,filter="data")
    assert cloud.config.verify_source_integrity(runtime)["status"]=="VERIFIED"
    (runtime/"hunl_escher/card_parallel_slumbot.py").write_text("changed")
    with pytest.raises(ValueError,match="runtime source changed"):
        cloud.config.verify_source_integrity(runtime)


def test_create_only_commands_and_duplicate_guard(tmp_path,monkeypatch,launcher):
    output=tmp_path/"bundle"
    plan=launcher.build_bundle(output)
    commands=plan["commands"]
    assert all(cmd[:4]==["gcloud","storage","cp","--if-generation-match=0"] for cmd in commands[:-1])
    assert commands[-1][:4]==["gcloud","batch","jobs","submit"]
    for cmd,(name,record) in zip(commands[1:4],launcher.SOURCE_OBJECTS.items()):
        assert cmd[4]==plan["source_uri"]+"/"+name+"#"+record["generation"]
    monkeypatch.setattr(launcher,"verify_remote_manifest",lambda p:None)
    monkeypatch.setattr(launcher,"verify_empty_prefix",lambda p:pytest.fail("Duplicate must stop first"))
    calls=[]
    def run(command,**kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([dict(name="projects/p/locations/r/jobs/"+plan["job_name"])]))
    monkeypatch.setattr(launcher.subprocess,"run",run)
    with pytest.raises(ValueError,match="already exists"):
        launcher.submit_prepared(output)
    assert len(calls)==1


def test_nonempty_destination_and_existing_local_bundle_are_protected(tmp_path,monkeypatch,launcher):
    output=tmp_path/"bundle"
    launcher.build_bundle(output)
    with pytest.raises(FileExistsError):
        launcher.build_bundle(output)
    monkeypatch.setattr(launcher,"verify_remote_manifest",lambda p:None)
    monkeypatch.setattr(launcher.subprocess,"run",lambda *a,**k:SimpleNamespace(stdout="[]"))
    def fail(plan): raise ValueError("prefix already contains objects")
    monkeypatch.setattr(launcher,"verify_empty_prefix",fail)
    with pytest.raises(ValueError,match="prefix already"):
        launcher.submit_prepared(output)


def test_submit_cannot_mix_prepare_flags(launcher):
    with pytest.raises(SystemExit):
        launcher.main(["--submit-prepared","bundle","--run-name","other"])
