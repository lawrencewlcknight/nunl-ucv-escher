"""The continuation is a new bounded job with pinned, read-only prior results."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "tools"))
    spec = importlib.util.spec_from_file_location("extension_launcher", root / "tools/launch_parallel_search_extension.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.protocol, "verify_prior_files", lambda root: {})
    return module


def test_fixed_extension_builds_offline_and_keeps_original_resource_caps(tmp_path, monkeypatch, launcher):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Offline preparation called cloud"))
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    assert plan["prior_groups"] == 864 and plan["new_groups"] == 1136
    assert plan["total_groups"] == 2000 and plan["total_hands"] == 4000
    assert plan["evaluation_design"] == dict(workers=3, threads=16, pilot_groups=0,
        main_groups=1136, group_start=864, seed=20261216, alpha=.05)
    assert plan["configurations"] == launcher.original.fixed_contract()["configurations"]
    assert plan["extension_chosen_after_initial_results"] and not plan["confirmatory"]
    assert launcher.validate_prepared(root) == plan
    job = json.loads((root / "job.json").read_text())
    group, = job["taskGroups"]
    assert group["taskCount"] == group["parallelism"] == 1
    assert group["taskSpec"]["maxRunDuration"] == "43200s"
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert group["taskSpec"]["computeResource"] == dict(cpuMilli=48000, memoryMib=168000)
    script = (root / "run.sh").read_text()
    assert "hunl_escher.parallel_search_extension_cloud" in script
    assert "hunl_escher.parallel_search_cloud " not in script
    assert "timeout --signal=TERM --kill-after=15s 43185s" in script
    assert "--workers 3 --threads 16 --task-max-seconds 43200" in script
    assert "pooled.jsonl" in plan["download_files"]
    assert "prior/main.jsonl" in plan["download_files"]
    assert "progress.jsonl" not in plan["download_files"]


def test_prepared_shell_is_valid(tmp_path, launcher):
    launcher.build_bundle(tmp_path / "bundle")
    subprocess.run(["bash", "-n", str(tmp_path / "bundle/run.sh")], check=True)


@pytest.mark.parametrize("field,value", [
    ("evaluation_design", dict(workers=3, threads=16, pilot_groups=0,
        main_groups=1136, group_start=0, seed=20261216, alpha=.05)),
    ("total_hands", 4002), ("task_max_seconds", 86400), ("confirmatory", True),
])
def test_modified_extension_plan_fails_before_cloud(tmp_path, monkeypatch, launcher, field, value):
    root = tmp_path / "bundle"
    plan = launcher.build_bundle(root)
    plan[field] = value
    plan["plan_sha256"] = launcher.original.plan_digest(plan)
    (root / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Invalid plan called cloud"))
    with pytest.raises(ValueError, match="fixed 4000-hand"):
        launcher.submit_prepared(root)


def test_prior_run_cannot_be_used_as_destination(tmp_path, launcher):
    with pytest.raises(ValueError, match="must not overlap"):
        launcher.build_bundle(tmp_path / "bundle", run_name=launcher.protocol.PRIOR_RUN)
    assert not (tmp_path / "bundle").exists()


def test_prior_staging_uses_generation_pins_and_create_only_new_prefix(tmp_path, launcher):
    plan = launcher.build_bundle(tmp_path / "bundle")
    commands = launcher.submission_commands(tmp_path / "bundle", plan)
    assert commands[-1][:4] == ["gcloud", "batch", "jobs", "submit"]
    copies = [c for c in commands if "/prior_inputs/" in c[-1]]
    assert len(copies) == 3
    for command, (name, metadata) in zip(copies, launcher.protocol.PRIOR_FILES.items()):
        assert command[:4] == ["gcloud", "storage", "cp", "--if-generation-match=0"]
        assert command[4] == launcher.protocol.PRIOR_URI + "/" + name + "#" + metadata["generation"]
        assert command[5] == plan["uri"] + "/prior_inputs/" + name
    assert all(c[-1].startswith(plan["uri"] + "/") for c in commands[:-1])


def test_remote_prior_mismatch_fails_closed(monkeypatch, launcher):
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=b"wrong"))
    with pytest.raises(ValueError, match="prior analytics differ"):
        launcher.verify_remote_prior()


def test_existing_extension_job_is_not_submitted_twice(tmp_path, monkeypatch, launcher):
    directory = tmp_path / "bundle"
    plan = launcher.build_bundle(directory)
    monkeypatch.setattr(launcher.original, "verify_remote_manifest", lambda plan: None)
    monkeypatch.setattr(launcher, "verify_remote_prior", lambda: None)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([{"name": "projects/p/jobs/" + plan["job_name"]}]))
    monkeypatch.setattr(launcher.subprocess, "run", run)
    with pytest.raises(ValueError, match="already exists"):
        launcher.submit_prepared(directory)
    assert len(calls) == 1 and calls[0][:4] == ["gcloud", "batch", "jobs", "list"]


def test_source_archive_tampering_is_detected(tmp_path, monkeypatch, launcher):
    root = tmp_path / "bundle"
    launcher.build_bundle(root)
    with (root / "source.tar.gz").open("ab") as handle:
        handle.write(b"changed")
    monkeypatch.setattr(launcher.subprocess, "run", lambda *a, **k: pytest.fail("Invalid archive called cloud"))
    with pytest.raises(ValueError, match="bundle changed"):
        launcher.submit_prepared(root)
