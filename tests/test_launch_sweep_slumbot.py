"""Portable historical sources, immutable variants and guarded submission."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    spec = importlib.util.spec_from_file_location("sweep_launcher", root / "tools/launch_sweep_slumbot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("variant", ["combined", "river_sweep"])
def test_offline_bundle_and_runtime_contract(tmp_path, monkeypatch, launcher, variant):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Offline preparation called cloud"))
    directory = tmp_path / variant
    plan = launcher.build_bundle(directory, variant=variant)
    assert launcher.validate_prepared(directory) == plan
    assert plan["job_name"] == launcher.config.RUN_NAMES[variant]
    assert plan["variant"] == variant
    assert plan["project"] == "praxis-citron-391817" and plan["region"] == "us-central1"
    assert plan["output_bucket"] == "gs://praxis-citron-391817-fhp-escher-results"
    assert plan["bucket_location"] == "EUROPE-WEST1" and plan["bucket_location_type"] == "region"
    assert plan["workers"] == 4 and plan["native_threads_per_worker"] == 12
    assert plan["total_native_threads"] == 48 and plan["memory_mib"] == 90000
    assert plan["total_hands"] == 4000 and plan["pilot_hands"] == 0
    assert plan["search_configuration"] == launcher.config.reference.search_configuration()
    assert plan["action_seed"] == (36821101 if variant == "combined" else 36821201)
    assert plan["decision_soft_limit_seconds"] == 60 and plan["decision_watchdog_seconds"] == 75
    assert plan["setup_max_seconds"] == 10800 and plan["benchmark_max_seconds"] == 64800
    assert plan["task_max_seconds"] == 75600 and plan["publication_reserve_seconds"] == 900
    assert plan["global_max_http_in_flight"] == 1 and plan["minimum_request_interval_seconds"] == .5
    assert not plan["throughput_gate_enabled"] and not plan["automatic_launch"]
    assert plan["historical_objects"] == (launcher.HISTORY_OBJECTS if variant == "combined" else {})
    assert ("benchmark/cumulative_report.json" in plan["download_files"]) == (variant == "combined")
    assert ("historical_source_verification.json" in plan["download_files"]) == (variant == "combined")
    assert "source_integrity_verification.json" in plan["download_files"]
    assert {"benchmark/hands.jsonl", "P368.pkl", "source.tar.gz", "batch-run.log"}.isdisjoint(plan["download_files"])
    job = json.loads((directory / "job.json").read_text())
    task_group, = job["taskGroups"]
    task = task_group["taskSpec"]
    assert task_group["taskCount"] == task_group["parallelism"] == task_group["taskCountPerNode"] == 1
    assert task["maxRunDuration"] == "75600s" and task["maxRetryCount"] == 0
    assert task["computeResource"] == dict(cpuMilli=48000, memoryMib=90000)
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == "c4-highcpu-48" and policy["provisioningModel"] == "STANDARD"
    assert job["allocationPolicy"]["location"] == {"allowedLocations": ["regions/us-central1"]}
    script = (directory / "run.sh").read_text()
    assert "--variant " + variant in script
    assert "--workers 4 --threads 12 --task-max-seconds 75600" in script
    assert script.index("SWEEP_SLUMBOT_TASK_STARTED_UNIX") < script.index("apt-get")
    assert 'timeout --signal=TERM --kill-after=15s "$((SWEEP_SETUP_REMAINING - 15))s"' in script
    assert "timeout --signal=TERM --kill-after=15s 75585s /bin/bash" in script
    assert "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in script


def test_archive_uses_portable_original_sources_without_changing_working_tree(tmp_path, launcher):
    repo = Path(launcher.__file__).resolve().parents[1]
    originals = {name: (repo / "hunl_escher" / name).read_bytes() for name in launcher.FROZEN_FILES}
    launcher.build_bundle(tmp_path / "bundle", variant="combined")
    with tarfile.open(tmp_path / "bundle/source.tar.gz") as archive:
        manifest = json.loads(archive.extractfile(launcher.SOURCE_MANIFEST_NAME).read())
        assert set(manifest["files"]) == set(archive.getnames()) - {launcher.SOURCE_MANIFEST_NAME}
        for name, expected in launcher.config.TESTED_SOURCE_HASHES.items():
            contents = archive.extractfile("hunl_escher/" + name).read()
            assert hashlib.sha256(contents).hexdigest() == expected
        for name in launcher.FROZEN_FILES:
            assert archive.extractfile("hunl_escher/" + name).read() == (launcher.FROZEN_OVERLAY / name).read_bytes()
        assert not any(name.startswith("outputs/") or name.endswith((".pkl", ".so", ".log", ".env"))
                       for name in archive.getnames())
    for name, contents in originals.items():
        assert (repo / "hunl_escher" / name).read_bytes() == contents


def test_extracted_archive_passes_runtime_source_checks_without_site_packages(tmp_path, launcher):
    launcher.build_bundle(tmp_path / "bundle", variant="combined")
    extracted = tmp_path / "runtime"
    with tarfile.open(tmp_path / "bundle/source.tar.gz") as archive:
        archive.extractall(extracted, filter="data")
    result = subprocess.run([sys.executable, "-S", "-c",
        "from hunl_escher import sweep_slumbot_config as c; "
        "assert c.verify_tested_sources()['status'] == 'VERIFIED'; "
        "assert c.verify_source_integrity()['status'] == 'VERIFIED'"],
        cwd=extracted, check=True, capture_output=True, text=True)
    assert not result.stdout


@pytest.mark.parametrize("variant", ["combined", "river_sweep"])
def test_preparation_is_stdlib_only_and_shell_is_valid(tmp_path, variant):
    repo = Path(__file__).resolve().parents[1]
    directory = tmp_path / variant
    subprocess.run([sys.executable, "-S", str(repo / "tools/launch_sweep_slumbot.py"),
                    "--variant", variant, "--output", str(directory)], check=True, capture_output=True)
    subprocess.run(["bash", "-n", str(directory / "run.sh")], check=True)


@pytest.mark.parametrize("field,value", [
    ("variant", "river_sweep"), ("workers", 3), ("machine", "c4-standard-48"),
    ("memory_mib", 180000), ("project", "clever-overview-399515"), ("region", "europe-west1"),
    ("bucket_location", "US"), ("total_hands", 8000), ("pilot_hands", 1),
    ("decision_soft_limit_seconds", 30), ("decision_watchdog_seconds", 90),
    ("throughput_gate_enabled", True), ("max_retry_count", 1), ("action_seed", 36818101),
])
def test_changed_contract_fails_before_cloud(tmp_path, launcher, monkeypatch, field, value):
    directory = tmp_path / "bundle"
    plan = launcher.build_bundle(directory, variant="combined")
    plan[field] = value
    plan["plan_sha256"] = launcher.plan_digest(plan)
    (directory / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Changed plan called cloud"))
    with pytest.raises(ValueError, match="pinned sweep Slumbot"):
        launcher.submit_prepared(directory)


@pytest.mark.parametrize("filename", ["source.tar.gz", "job.json", "run.sh", "launch.json"])
def test_changed_prepared_files_rejected(tmp_path, launcher, monkeypatch, filename):
    directory = tmp_path / "bundle"
    launcher.build_bundle(directory, variant="river_sweep")
    if filename == "launch.json":
        plan = json.loads((directory / filename).read_text())
        plan["cleanup"] += "changed"
        (directory / filename).write_text(json.dumps(plan))
    else:
        with (directory / filename).open("ab") as handle:
            handle.write(b"changed")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Changed bundle called cloud"))
    with pytest.raises(ValueError, match="changed|differs"):
        launcher.submit_prepared(directory)


def test_frozen_overlay_tampering_is_rejected_before_bundle_creation(tmp_path, launcher, monkeypatch):
    overlay = tmp_path / "overlay"
    shutil.copytree(launcher.FROZEN_OVERLAY, overlay)
    with (overlay / "combined_kernel.cpp").open("ab") as handle:
        handle.write(b"changed")
    monkeypatch.setattr(launcher, "FROZEN_OVERLAY", overlay)
    with pytest.raises(ValueError, match="historical solver source changed"):
        launcher.build_bundle(tmp_path / "bundle", variant="combined")
    assert not (tmp_path / "bundle").exists()


@pytest.mark.parametrize("member_name,match", [
    ("hunl_escher/combined_kernel.cpp", "frozen sweep Slumbot dependency"),
    ("hunl_escher/sweep_slumbot.py", "integrity mismatch"),
])
def test_modified_archive_contents_rejected(tmp_path, launcher, member_name, match):
    directory = tmp_path / "bundle"
    launcher.build_bundle(directory, variant="combined")
    path = directory / "source.tar.gz"
    with tarfile.open(path) as archive:
        members = [(member, archive.extractfile(member).read()) for member in archive.getmembers()]
    with tarfile.open(path, "w:gz") as archive:
        for member, contents in members:
            if member.name == member_name:
                contents += b"\n# changed\n"
                member.size = len(contents)
            archive.addfile(member, io.BytesIO(contents))
    with pytest.raises(ValueError, match=match):
        launcher.verify_source_archive(path)


@pytest.mark.parametrize("variant", ["combined", "river_sweep"])
def test_only_explicit_create_only_generation_pinned_staging(tmp_path, launcher, variant):
    plan = launcher.build_bundle(tmp_path / "bundle", variant=variant)
    commands = launcher.submission_commands(tmp_path / "bundle", plan)
    assert commands[-1][:4] == ["gcloud", "batch", "jobs", "submit"]
    assert all(command[:4] == ["gcloud", "storage", "cp", "--if-generation-match=0"] for command in commands[:-1])
    history = [command for command in commands if "/inputs/history/" in command[-1]]
    assert len(history) == (2 if variant == "combined" else 0)
    for command, (name, pin) in zip(history, launcher.HISTORY_OBJECTS.items()):
        assert command[4] == pin["uri"] + "#" + pin["generation"]
        assert command[5] == plan["uri"] + "/inputs/history/" + name
    assert all(command[-1].startswith(plan["uri"] + "/") for command in commands[:-1])


@pytest.mark.parametrize("metadata", [dict(location="US", location_type="multi-region"),
    dict(location="US-CENTRAL1", location_type="region"), dict(location="EUROPE-WEST1", location_type="dual-region")])
def test_wrong_bucket_location_stops_before_writes(tmp_path, launcher, monkeypatch, metadata):
    directory = tmp_path / "bundle"
    launcher.build_bundle(directory, variant="river_sweep")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([] if "jobs" in command else metadata))
    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda *a: pytest.fail("Invalid bucket reached prefix check"))
    with pytest.raises(ValueError, match="regional EUROPE-WEST1"):
        launcher.submit_prepared(directory)
    assert len(calls) == 2 and calls[-1][:4] == ["gcloud", "storage", "buckets", "describe"]


def test_duplicate_job_stops_before_storage(tmp_path, launcher, monkeypatch):
    directory = tmp_path / "bundle"
    plan = launcher.build_bundle(directory, variant="combined")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([{"name": "projects/p/locations/r/jobs/" + plan["job_name"]}]))
    monkeypatch.setattr(launcher.subprocess, "run", run)
    with pytest.raises(ValueError, match="already exists"):
        launcher.submit_prepared(directory)
    assert len(calls) == 1


@pytest.mark.parametrize("state", ["QUEUED", "SCHEDULED", "RUNNING", "DELETION_IN_PROGRESS", None])
def test_active_peer_family_blocks_submission_before_storage(tmp_path, launcher, monkeypatch, state):
    directory = tmp_path / "bundle"
    launcher.build_bundle(directory, variant="river_sweep")
    peer = "hunl-p368-combined-slumbot-extension-20261221"
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([{"name": "projects/p/locations/r/jobs/" + peer,
                                                   "status": {"state": state}}]))
    monkeypatch.setattr(launcher.subprocess, "run", run)
    with pytest.raises(ValueError, match="Run these jobs sequentially"):
        launcher.submit_prepared(directory)
    assert len(calls) == 1


@pytest.mark.parametrize("state", ["SUCCEEDED", "FAILED", "DELETED"])
def test_terminal_peer_allows_next_experiment(tmp_path, launcher, monkeypatch, state):
    directory = tmp_path / "bundle"
    plan = launcher.build_bundle(directory, variant="river_sweep")
    peer = "hunl-p368-combined-slumbot-extension-20261221"
    for name in ("verify_bucket_location", "verify_empty_prefix", "verify_remote_manifest", "verify_remote_history"):
        monkeypatch.setattr(launcher, name, lambda p: None)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([{"name": "projects/p/locations/r/jobs/" + peer,
                                                   "status": {"state": state}}]))
    monkeypatch.setattr(launcher.subprocess, "run", run)
    assert launcher.submit_prepared(directory) == plan
    assert calls[1:] == plan["commands"]


def test_changed_history_stops_before_any_upload(tmp_path, launcher, monkeypatch):
    directory = tmp_path / "bundle"
    launcher.build_bundle(directory, variant="combined")
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout="[]" if "jobs" in command else b"altered history")
    monkeypatch.setattr(launcher.subprocess, "run", run)
    monkeypatch.setattr(launcher, "verify_bucket_location", lambda p: None)
    monkeypatch.setattr(launcher, "verify_empty_prefix", lambda p: None)
    monkeypatch.setattr(launcher, "verify_remote_manifest", lambda p: None)
    with pytest.raises(ValueError, match="historical result identity changed"):
        launcher.submit_prepared(directory)
    assert all("cp" not in command and "submit" not in command for command in calls)


def test_validated_submit_commands_follow_all_read_only_guards(tmp_path, launcher, monkeypatch):
    directory = tmp_path / "bundle"
    plan = launcher.build_bundle(directory, variant="river_sweep")
    calls = []
    for name in ("verify_bucket_location", "verify_empty_prefix", "verify_remote_manifest", "verify_remote_history"):
        monkeypatch.setattr(launcher, name, lambda p, name=name: calls.append(name))
    monkeypatch.setattr(launcher.subprocess, "run", lambda command, **kw: calls.append(command) or SimpleNamespace(stdout="[]"))
    assert launcher.submit_prepared(directory) == plan
    assert calls[1:5] == ["verify_bucket_location", "verify_empty_prefix", "verify_remote_manifest", "verify_remote_history"]
    assert calls[5:] == plan["commands"]


def test_existing_bundle_is_not_overwritten(tmp_path, launcher):
    directory = tmp_path / "bundle"
    launcher.build_bundle(directory, variant="combined")
    before = (directory / "launch.json").read_bytes()
    with pytest.raises(FileExistsError):
        launcher.build_bundle(directory, variant="combined")
    assert (directory / "launch.json").read_bytes() == before


@pytest.mark.parametrize("argv", [[], ["--submit-prepared", "bundle", "--variant", "combined"]])
def test_cli_requires_explicit_variant_or_submit_only(launcher, argv):
    with pytest.raises(SystemExit):
        launcher.main(argv)


@pytest.mark.parametrize("profile,hands,files", [("16k", 8000, 4), ("resume-2550", 2550, 6)])
def test_combined_followup_bundle(tmp_path, monkeypatch, profile, hands, files):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setenv("HUNL_COMBINED_EXTENSION", profile)
    cmd = [sys.executable, "-S", "tools/launch_sweep_slumbot.py", "--variant",
           "combined", "--output", str(tmp_path / "followup")]
    plan = json.loads(subprocess.check_output(cmd, cwd=root))
    assert plan["total_hands"] == plan["benchmark_design"]["confirmation_hands"] == hands
    assert plan["cumulative_target_hands"] == 16000
    job = json.loads((tmp_path / "followup" / "job.json").read_text())
    policy = job["allocationPolicy"]["instances"][0]["policy"]
    assert policy["machineType"] == plan["machine"] == "n4d-custom-48-32768"
    resources = job["taskGroups"][0]["taskSpec"]["computeResource"]
    assert resources == dict(cpuMilli=48000, memoryMib=28672)
    assert plan["memory_mib"] == 28672
    assert len(plan["historical_objects"]) == files
    assert len({obj["uri"] for obj in plan["historical_objects"].values()}) == files
    assert plan["task_max_seconds"] >= (plan["benchmark_max_seconds"]
        + plan["setup_max_seconds"] + plan["publication_reserve_seconds"])
    design = plan["benchmark_design"]
    assert not set(design["worker_seeds"]).intersection(design["historical_worker_seeds"])
    assert design["throughput_optimizations"] and design["policy_class"] == "CombinedSearchPolicy"
    script = (tmp_path / "followup" / "run.sh").read_text()
    assert f"env HUNL_COMBINED_EXTENSION={profile} python -m hunl_escher.sweep_slumbot_cloud" in script
    if profile == "resume-2550":
        assert plan["job_name"] == design["interrupted_run"] + "-r2"
        assert plan["benchmark_max_seconds"] == 12 * 3600
        assert design["prior_attempts"] + hands == design["extension_attempt_cap"] == 8000
        assert design["prior_settled"] + hands == 7996
        assert plan["max_retry_count"] == plan["automatic_game_request_retries"] == 0
        assert plan["uri"].removesuffix("-r2") in plan["protected_output_uris"]
        assert plan["historical_objects"]["partial_report.json"]["uri"].startswith(
            plan["uri"].removesuffix("-r2") + "/benchmark/")
    subprocess.run(["bash", "-n", str(tmp_path / "followup" / "run.sh")], check=True)
