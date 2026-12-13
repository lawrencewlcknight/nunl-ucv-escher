"""Immutable source isolation, four-VM placement, and explicit-only submission."""
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from experiments.p368_advanced_replication import protocol


def launcher():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("replication_launcher", root / "tools/launch_advanced_replication.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def test_original_archive_and_disjoint_global_ids(tmp_path):
    files = protocol.reference_files()
    assert len(files) == 95
    assert files["hunl_escher/advanced_search.py"] == protocol.REFERENCE_SEARCH_SHA256
    root = protocol.extract_reference(tmp_path / "reference")
    assert protocol.verify_reference(root)["verified_files"] == 95
    assert [i for shard in range(4) for i in protocol.group_ids(shard)] == list(range(32000))
    assert protocol.SEED != 20261206 and protocol.SEARCH_CONFIG["max_decision_seconds"] == 60
    assert protocol.specification()["pilot_groups"] == 0
    assert not protocol.specification()["historical_results_pooled"]
    (root / "hunl_escher/advanced_search.py").write_text("changed solver")
    with pytest.raises(ValueError, match="changed or missing"):
        protocol.verify_reference(root)


def test_reference_rejects_current_imports_and_unexpected_modules(tmp_path, monkeypatch):
    root = protocol.extract_reference(tmp_path / "reference")
    monkeypatch.setitem(sys.modules, "hunl_escher", SimpleNamespace(__file__="/tmp/new/hunl_escher/__init__.py"))
    with pytest.raises(RuntimeError, match="already imported"):
        protocol.activate_reference(root)
    (root / "hunl_escher/extra.py").write_text("unexpected=True")
    with pytest.raises(ValueError, match="Unexpected Python"):
        protocol.verify_reference(root)


def test_bundle_is_offline_and_pins_four_independent_vms(tmp_path, monkeypatch):
    mod = launcher()
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **k: pytest.fail("Offline preparation made a cloud call"))
    output = tmp_path / "prepared"
    plan = mod.build_bundle(output, run_name="hunl-p368-original-replication-test")
    assert mod.validate_prepared(output) == plan
    assert plan["project"] == "praxis-citron-391817" and plan["region"] == "us-central1"
    assert plan["concurrent_workers"] == 64
    job = json.loads((output / "job.json").read_text())
    group = job["taskGroups"][0]
    assert (group["taskCount"], group["parallelism"], group["taskCountPerNode"]) == (4, 4, 1)
    assert group["taskSpec"]["computeResource"] == dict(cpuMilli=16000, memoryMib=56000)
    assert group["taskSpec"]["maxRunDuration"] == "100800s"
    assert group["taskSpec"]["maxRetryCount"] == 0
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "c4-standard-16"
    assert job["allocationPolicy"]["location"]["allowedLocations"] == ["regions/us-central1"]
    assert job["allocationPolicy"]["serviceAccount"]["email"] == mod.SERVICE_ACCOUNT
    script = (output / "run.sh").read_text()
    assert '"${REPLICATION_SHARD_URI}/"' in script
    assert f"{plan['uri']}/source.tar.gz" in script
    assert "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1" in script
    assert "BATCH_TASK_INDEX" in script and "python -m experiments.p368_advanced_replication.cloud" in script
    assert plan["sources"] == protocol.INPUTS
    assert sum(record["bytes"] for record in plan["sources"].values()) == 1352568
    with tarfile.open(output / "source.tar.gz") as archive:
        names = archive.getnames()
        original = archive.extractfile("hunl_escher/advanced_search.py").read()
        assert mod.hashlib.sha256(original).hexdigest() == protocol.REFERENCE_SEARCH_SHA256
        assert "DEADLINE_FINALIZATION_REVISION" not in original.decode()
    assert not any(name.endswith((".pkl", ".pt", ".log")) or name.startswith("outputs/") for name in names)
    assert not any(name.endswith((".pkl", ".pt", ".log", ".tar.gz")) for name in plan["download_files"])
    assert not any(name.endswith("progress.jsonl") for name in plan["download_files"])
    before = (output / "launch.json").read_bytes()
    with pytest.raises(FileExistsError):
        mod.build_bundle(output, run_name=plan["job_name"])
    assert (output / "launch.json").read_bytes() == before


def test_generated_bootstrap_is_valid_bash(tmp_path):
    mod = launcher()
    mod.build_bundle(tmp_path / "bundle", run_name="hunl-replication-syntax")
    subprocess.run(["bash", "-n", str(tmp_path / "bundle/run.sh")], check=True)


@pytest.mark.parametrize("key,value", [("project", "old-project"), ("region", "europe-west1"),
    ("parallelism", 1), ("concurrent_workers", 16), ("task_max_seconds", 999999),
    ("machine", "c4-standard-4"), ("max_retry_count", 1)])
def test_rehashed_contract_changes_cannot_submit(tmp_path, monkeypatch, key, value):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-replication-contract")
    plan[key] = value
    plan["plan_sha256"] = mod.plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan))
    monkeypatch.setattr(mod, "verify_cloud_destination", lambda _: pytest.fail("Invalid bundle reached cloud"))
    with pytest.raises(ValueError, match="fixed protocol"):
        mod.submit_prepared(output)


@pytest.mark.parametrize("filename", ["source.tar.gz", "job.json", "run.sh", "launch.json"])
def test_mutated_bundle_rejected_before_cloud(tmp_path, monkeypatch, filename):
    mod = launcher()
    output = tmp_path / "bundle"
    mod.build_bundle(output, run_name="hunl-replication-tamper")
    (output / filename).write_bytes(b"changed")
    monkeypatch.setattr(mod, "verify_cloud_destination", lambda _: pytest.fail("Invalid bundle reached cloud"))
    with pytest.raises((ValueError, json.JSONDecodeError)):
        mod.submit_prepared(output)


def test_rehashed_wrong_solver_still_rejected(tmp_path):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-replication-wrong-solver")
    source = output / "source.tar.gz"
    with tarfile.open(source) as archive:
        entries = [(member, archive.extractfile(member).read()) for member in archive.getmembers()]
    with tarfile.open(source, "w:gz") as archive:
        for member, data in entries:
            if member.name == "hunl_escher/advanced_search.py":
                data = b"this is the newer implementation"
                member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    plan["source_sha256"] = protocol.sha256(source)
    job, script = mod.make_job(plan)
    (output / "job.json").write_text(mod._json(job))
    (output / "run.sh").write_text(script)
    plan["job_sha256"] = protocol.sha256(output / "job.json")
    plan["plan_sha256"] = mod.plan_digest(plan)
    (output / "launch.json").write_text(mod._json(plan))
    with pytest.raises(ValueError, match="Archived source/harness changed"):
        mod.validate_prepared(output)


def test_submit_stages_only_generation_pinned_inputs_then_four_task_job(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    plan = mod.build_bundle(output, run_name="hunl-replication-submit")
    calls = []
    monkeypatch.setattr(mod, "verify_cloud_destination", lambda p: calls.append(["preflight"]))
    monkeypatch.setattr(mod.subprocess, "run", lambda command, **kwargs:
        calls.append(command) or SimpleNamespace(returncode=0))
    mod.submit_prepared(output)
    assert calls[0] == ["preflight"]
    assert calls[1][-1] == plan["uri"] + "/launch.json"
    for command, (name, record) in zip(calls[2:5], protocol.INPUTS.items()):
        assert command == ["gcloud", "storage", "cp", "--if-generation-match=0",
            record["uri"] + "#" + record["generation"], plan["uri"] + "/inputs/" + name]
    assert calls[-1] == ["gcloud", "batch", "jobs", "submit", plan["job_name"],
        "--project", mod.PROJECT, "--location", mod.REGION, "--config", str(output / "job.json")]
    assert len(calls) == 8


def test_reserved_prefix_stops_submission(tmp_path, monkeypatch):
    mod = launcher()
    output = tmp_path / "bundle"
    mod.build_bundle(output, run_name="hunl-replication-existing")
    monkeypatch.setattr(mod, "verify_cloud_destination", lambda _: None)
    calls = []
    def fail(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)
    monkeypatch.setattr(mod.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        mod.submit_prepared(output)
    assert len(calls) == 1 and calls[0][-1].endswith("/launch.json")


def test_prepared_cli_rejects_overrides(tmp_path):
    with pytest.raises(SystemExit):
        launcher().main(["--submit-prepared", str(tmp_path), "--run-name", "different"])
