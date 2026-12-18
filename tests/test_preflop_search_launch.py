"""Offline immutable preparation and explicit, create-only bounded submission."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    spec = importlib.util.spec_from_file_location("preflop_search_launcher", root / "tools/launch_preflop_search.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_old_checker_bundle_cannot_be_submitted_even_with_valid_plan_digest(tmp_path, monkeypatch, launcher):
    plan = launcher.build_bundle(tmp_path / "bundle")
    plan.pop("preflight_revision")
    plan.pop("blueprint_reference_comparison")
    plan["plan_sha256"] = launcher.plan_digest(plan)
    (tmp_path / "bundle" / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("No cloud call for stale checker"))
    with pytest.raises(ValueError):
        launcher.submit_prepared(tmp_path / "bundle")


def test_offline_bundle_pins_fresh_study_and_exact_resources(tmp_path, monkeypatch, launcher):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Preparation must remain offline"))
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    assert launcher.validate_prepared(root) == plan
    assert plan["job_name"] == "hunl-p368-preflop-search-20261218"
    assert plan["project"] == "praxis-citron-391817" and plan["region"] == "us-central1"
    assert plan["evaluation_design"] == dict(workers=2, threads=12, pilot_groups=0,
        play_seconds=43200, fixed_hand_target=None, seed=20261224, alpha=.05)
    assert plan["total_hands"] is None and plan["fresh_groups"] is None
    assert not plan["historical_results_pooled"] and plan["pilot_groups"] == 0
    assert plan["common_late_iteration_ceiling"] == 1048576
    assert plan["previous_parallel_late_iteration_ceiling"] == 65536
    assert plan["runtime_revision"] == 1
    assert plan["native_verification_required"] == ["sweep", "flop", "balanced_continuations", "preflop_continuations"]
    assert plan["task_max_seconds"] == 68400 and plan["scored_play_seconds"] == 43200
    assert plan["setup_max_seconds"] == 3600
    assert plan["preflight_max_seconds"] == 2700
    assert plan["worker_initialization_max_seconds"] == 1800
    assert plan["finalization_reserve_seconds"] == 1800
    assert plan["publication_reserve_seconds"] == 900
    assert plan["play_starts_after_all_workers_ready"]
    assert plan["admission_gate_passed_required"]
    assert plan["candidate_minimum_full_sweeps"] == 64
    assert plan["control_minimum_full_sweeps"] == 64
    assert plan["common_minimum_learning_updates"] == 64
    assert plan["candidate_policy"] == "PreflopSearchPolicy"
    assert plan["control_policy"] == "CombinedBalancedFlopPolicy"
    assert plan["candidate_arm"] == "preflop" and plan["control_arm"] == "balanced_flop"
    assert plan["isolated_component"] == "preflop search"
    assert plan["matched_turn_and_river_solver"]
    assert plan["fixed_layout"] == dict(workers=2, threads=12)
    assert plan["workers"] == 2 and plan["native_threads_per_worker"] == 12
    assert plan["candidate_rollout_workers_per_match"] == 10
    assert plan["rollout_workers_share_match_cpu_set"]
    assert plan["rollout_descendants_stopped_required"]
    assert not plan["continuation_model_matches_live_late_search"]
    assert set(plan["configurations_by_threads"]) == {"12"}
    arms = plan["configurations_by_threads"]["12"]
    for key, value in arms["balanced_flop"].items():
        assert arms["preflop"][key] == value
    assert arms["preflop"]["preflop_buckets"] == 169
    assert plan["preparation_max_seconds"] == 14400
    assert plan["resident_rollout_children_per_match"] == 20
    assert arms["balanced_flop"]["early_buckets"] == 16
    assert arms["balanced_flop"]["parallel_rollout_workers"] == 10
    assert plan["common_public_cards_per_sweep"] == 48
    assert plan["common_updates_per_complete_sweep"] == 1
    assert plan["retained_late_average_delay"] == 16
    assert plan["retained_blueprint_prior_iterations"] == 64
    assert not plan["admission_threshold_is_convergence_guarantee"]
    assert not any(plan[key] for key in ("automatic_launch", "automatic_extension", "automatic_monitor"))
    assert plan["automatic_summary"] and plan["verified_worker_shutdown_required"]
    assert plan["plan_sha256"] == launcher.plan_digest(plan)
    assert plan["source_sha256"] == launcher.digest(root / "source.tar.gz")
    task_group, = json.loads((root / "job.json").read_text())["taskGroups"]
    assert task_group["taskCount"] == task_group["parallelism"] == task_group["taskCountPerNode"] == 1
    task = task_group["taskSpec"]
    assert task["maxRunDuration"] == "68400s" and task["maxRetryCount"] == 0
    assert task["computeResource"] == dict(cpuMilli=24000, memoryMib=84000)
    job = json.loads((root / "job.json").read_text())
    allocation = job["allocationPolicy"]
    policy = allocation["instances"][0]["policy"]
    assert policy["machineType"] == "c4-standard-24" and policy["bootDisk"]["sizeGb"] == 100
    assert policy["provisioningModel"] == "STANDARD"
    assert allocation["location"] == {"allowedLocations": ["regions/us-central1"]}
    script = (root / "run.sh").read_text()
    assert "hunl_escher.preflop_search_cloud" in script
    assert "hunl_escher.parallel_search_cloud " not in script
    assert script.index("PREFLOP_SEARCH_TASK_STARTED_UNIX") < script.index("apt-get")
    assert "timeout --signal=TERM --kill-after=15s 68385s /bin/bash" in script
    assert "--task-max-seconds 68400" in script
    assert "--workers" not in script and "--threads" not in script
    assert "build-essential" in script and "DPkg::Lock::Timeout=600" in script
    assert "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in script
    assert {"progress.json", "progress.jsonl", "batch-run.log", "P368.pkl", "pooled.jsonl"}.isdisjoint(plan["download_files"])
    assert {"report.json", "summary.md", "engineering_preflight.json", "preparation_report.json"}.issubset(plan["download_files"])
    with tarfile.open(root / "source.tar.gz") as archive:
        names = archive.getnames()
    for name in ("preflop_search.py", "preflop_search_config.py", "preflop_preparation.py", "preflop_rollouts.py", "combined_balanced_flop_search.py", "combined_search.py", "combined_range_search.py", "preflop_search_preflight.py",
                 "preflop_search_evaluate.py", "preflop_search_cloud.py", "combined_affinity.py",
                 "combined_kernel.cpp", "parallel_kernel.cpp", "throughput_kernel.cpp",
                 "balanced_flop_search.py", "balanced_flop_rollouts.py", "flop_kernel.cpp"):
        assert "hunl_escher/" + name in names
    assert not any(name.startswith("outputs/") or name.endswith((".pkl", ".so", ".dylib", ".env")) for name in names)


def test_cpp_and_header_allowlist(tmp_path, launcher):
    repository = tmp_path / "source"
    repository.mkdir()
    for name in ("pyproject.toml", "README.md"):
        (repository / name).write_text("fixture")
    package = repository / "hunl_escher"
    package.mkdir()
    allowed = ("kernel.cpp", "kernel.h", "kernel.hpp", "binding.py")
    for name in (*allowed, "secret.env", "model.pkl", "built.so"):
        (package / name).write_text("fixture")
    archive = tmp_path / "source.tar.gz"
    launcher.source_archive(repository, archive)
    with tarfile.open(archive) as packed:
        assert set(packed.getnames()) == {"pyproject.toml", "README.md", *("hunl_escher/" + name for name in allowed)}


def test_preparation_without_site_packages_and_valid_shell(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-S", str(root / "tools/launch_preflop_search.py"),
        "--output", str(tmp_path / "bundle")], check=True, capture_output=True, text=True)
    subprocess.run(["bash", "-n", str(tmp_path / "bundle/run.sh")], check=True)


@pytest.mark.parametrize("field,value", [
    ("total_hands", 4000), ("task_max_seconds", 64800), ("workers", 4),
    ("native_threads_per_worker", 8), ("memory_mib", 200000), ("max_retry_count", 1),
    ("decision_soft_limit_seconds", 75), ("decision_watchdog_seconds", 90),
    ("expected_policy_sha256", "0" * 64), ("historical_results_pooled", True),
    ("common_late_iteration_ceiling", 65536), ("project", "other-project"),
    ("candidate_minimum_full_sweeps", 11), ("retained_blueprint_prior_iterations", 0),
    ("admission_gate_passed_required", False), ("scored_play_seconds", 39600),
    ("play_starts_after_all_workers_ready", False), ("runtime_revision", 2),
    ("candidate_arm", "sweep"), ("rollout_descendants_stopped_required", False),
])
def test_modified_fixed_contract_fails_before_cloud(tmp_path, monkeypatch, launcher, field, value):
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    plan[field] = value
    plan["plan_sha256"] = launcher.plan_digest(plan)
    (root / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Invalid plan called cloud"))
    with pytest.raises(ValueError, match="pinned 12h-play"):
        launcher.submit_prepared(root)


@pytest.mark.parametrize("filename", ["source.tar.gz", "job.json", "run.sh", "launch.json"])
def test_changed_prepared_files_fail_before_cloud(tmp_path, monkeypatch, launcher, filename):
    root = tmp_path / "bundle"
    launcher.build_bundle(root)
    if filename == "launch.json":
        plan = json.loads((root / filename).read_text())
        plan["cleanup"] += "changed"
        (root / filename).write_text(json.dumps(plan))
    else:
        with (root / filename).open("ab") as handle:
            handle.write(b"changed")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Changed bundle called cloud"))
    with pytest.raises(ValueError, match="changed|differs"):
        launcher.submit_prepared(root)


def test_source_archive_requires_candidate_and_control_kernels(tmp_path, launcher):
    archive = tmp_path / "incomplete.tar.gz"
    with tarfile.open(archive, "w:gz"):
        pass
    with pytest.raises(ValueError, match="missing preflop-search"):
        launcher.verify_source_archive(archive)


@pytest.mark.parametrize("run", ["hunl-p368-parallel-advanced-search-20261216", "hunl-p368-parallel-advanced-4000-20261216", "hunl-p368-throughput-search-20261216", "hunl-p368-flop-rollout-search-20261217"])
def test_protected_prior_run_rejected_without_local_mutation(tmp_path, launcher, run):
    with pytest.raises(ValueError, match="protected prior"):
        launcher.build_bundle(tmp_path / "bundle", run_name=run)
    assert not (tmp_path / "bundle").exists()


def test_existing_local_bundle_is_never_overwritten(tmp_path, launcher):
    root = tmp_path / "bundle"
    launcher.build_bundle(root)
    before = (root / "launch.json").read_bytes()
    with pytest.raises(FileExistsError):
        launcher.build_bundle(root)
    assert (root / "launch.json").read_bytes() == before


def test_staging_is_generation_pinned_and_create_only(tmp_path, launcher):
    plan = launcher.build_bundle(tmp_path / "bundle")
    commands = launcher.submission_commands(tmp_path / "bundle", plan)
    assert commands[-1][:4] == ["gcloud", "batch", "jobs", "submit"]
    assert all(command[:4] == ["gcloud", "storage", "cp", "--if-generation-match=0"] for command in commands[:-1])
    for command, (name, record) in zip(commands[1:4], launcher.SOURCE_OBJECTS.items()):
        assert command[4] == plan["source_uri"] + "/" + name + "#" + record["generation"]
        assert command[5] == plan["uri"] + "/inputs/" + name
    assert all(command[-1].startswith(plan["uri"] + "/") for command in commands[:-1])


def test_duplicate_job_fails_before_staging(tmp_path, monkeypatch, launcher):
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    monkeypatch.setattr(launcher, "verify_remote_manifest", lambda plan: None)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([{"name": "projects/p/jobs/" + plan["job_name"]}]))
    monkeypatch.setattr(launcher.subprocess, "run", run)
    with pytest.raises(ValueError, match="already exists"):
        launcher.submit_prepared(root)
    assert len(calls) == 1 and calls[0][:4] == ["gcloud", "batch", "jobs", "list"]


def test_remote_manifest_and_existing_prefix_fail_closed(tmp_path, monkeypatch, launcher):
    plan = launcher.build_bundle(tmp_path / "bundle")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"wrong manifest"))
    with pytest.raises(ValueError, match="differs from pinned"):
        launcher.verify_remote_manifest(plan)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0, stdout="existing", stderr=""))
    with pytest.raises(ValueError, match="already contains"):
        launcher.verify_empty_prefix(plan)
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="", stderr="Access denied"))
    with pytest.raises(RuntimeError, match="Cannot verify"):
        launcher.verify_empty_prefix(plan)
