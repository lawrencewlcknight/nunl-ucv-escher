"""The analytics downloader cannot broaden the run prefix or reuse stale data."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest


def downloader():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "tools"))
    try:
        spec = importlib.util.spec_from_file_location("replication_downloader",
            root / "tools/download_advanced_replication_results.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


@pytest.fixture
def fixture(tmp_path):
    mod = downloader()
    plan = mod.launcher._fixed_fields("hunl-replication-download-test")
    plan["source_sha256"] = "a" * 64
    plan["plan_sha256"] = mod.launcher.plan_digest(plan)
    launch = tmp_path / "launch.json"
    launch.write_text(json.dumps(plan))
    return mod, plan, launch


class Cloud:
    def __init__(self, uri, objects, *, extras=(), failures=()):
        self.uri, self.objects = uri, objects
        self.extras, self.failures, self.calls = extras, set(failures), []

    def __call__(self, command, **kwargs):
        self.calls.append(command)
        assert kwargs["check"] and kwargs["timeout"] == 120
        assert command[:2] == ["gcloud", "storage"]
        if command[2] == "ls":
            assert command[3] == self.uri + "/**"
            return SimpleNamespace(stdout="\n".join(
                [self.uri + "/" + name for name in self.objects] + list(self.extras)) + "\n")
        assert command[2] == "cp"
        name = command[3][len(self.uri) + 1:]
        assert command[3] == self.uri + "/" + name
        if name in self.failures:
            Path(command[4]).write_text("interrupted partial copy")
            raise subprocess.CalledProcessError(1, command)
        Path(command[4]).write_bytes(self.objects[name])
        return SimpleNamespace(stdout="")


def complete_objects(mod, plan):
    return {name: (b'{"group_id":0}\n' if name.endswith(".jsonl")
                   else json.dumps({"status": "COMPLETE"}).encode())
            for name in mod.required_files()}


def test_one_listing_and_only_exact_analytics_copies_without_source_bundle(tmp_path, fixture):
    mod, plan, launch = fixture
    objects = complete_objects(mod, plan)
    objects.update({"launch.json": launch.read_bytes(), "inputs/P368.pkl": b"model",
                    "source.tar.gz": b"archive", "batch-run.log": b"log"})
    cloud = Cloud(plan["uri"], objects, extras=[
        plan["uri"] + "-other/report.json", plan["uri"] + "/../report.json",
        plan["uri"] + "/shards/4/report.json", "gs://other-bucket/report.json"])
    output = tmp_path / "results"
    result = mod.download(launch, output, command_runner=cloud)
    assert result["status"] == "COMPLETE" and result["analysis_inputs_complete"]
    assert result["reported_experiment_complete"]
    assert result["missing_required_files"] == []
    assert len([call for call in cloud.calls if call[2] == "ls"]) == 1
    copies = [call[3][len(plan["uri"]) + 1:] for call in cloud.calls if call[2] == "cp"]
    assert set(copies) == set(mod.required_files()) | {"launch.json"}
    assert not any(name.endswith((".pkl", ".tar.gz", ".log")) for name in copies)
    assert not (output / "inputs").exists()
    assert not (tmp_path / "source.tar.gz").exists()  # No prepared bundle needed.
    assert json.loads((output / "download_manifest.json").read_text()) == result
    assert result["files"]["report.json"]["sha256"] == mod.protocol.sha256(output / "report.json")


def test_missing_current_object_does_not_reuse_old_complete_report(tmp_path, fixture):
    mod, plan, launch = fixture
    objects = complete_objects(mod, plan)
    output = tmp_path / "results"
    mod.download(launch, output, command_runner=Cloud(plan["uri"], objects))
    previous = (output / "report.json").read_bytes()
    del objects["report.json"]
    result = mod.download(launch, output, command_runner=Cloud(plan["uri"], objects))
    assert result["status"] == "PARTIAL"
    assert result["missing_required_files"] == ["report.json"]
    assert result["preserved_stale_local_files"] == ["report.json"]
    assert not result["analysis_inputs_complete"] and not result["reported_experiment_complete"]
    assert "report.json" not in result["reported_statuses"]
    assert (output / "report.json").read_bytes() == previous


def test_failed_transfer_preserves_existing_file_and_does_not_count_as_fresh(tmp_path, fixture):
    mod, plan, launch = fixture
    output = tmp_path / "results"
    output.mkdir()
    (output / "report.json").write_text('{"status":"COMPLETE","old":true}')
    before = (output / "report.json").read_bytes()
    cloud = Cloud(plan["uri"], complete_objects(mod, plan), failures=["report.json"])
    result = mod.download(launch, output, command_runner=cloud)
    assert result["status"] == "PARTIAL" and "report.json" in result["failed_files"]
    assert "report.json" not in result["downloaded_files"]
    assert (output / "report.json").read_bytes() == before
    assert not list(output.glob(".analytics-download-*"))


def test_incomplete_experiment_is_distinct_from_complete_analytics_transfer(tmp_path, fixture):
    mod, plan, launch = fixture
    objects = complete_objects(mod, plan)
    objects["report.json"] = b'{"status":"INCOMPLETE"}'
    result = mod.download(launch, tmp_path / "results", command_runner=Cloud(plan["uri"], objects))
    assert result["status"] == "COMPLETE" and result["analysis_inputs_complete"]
    assert not result["reported_experiment_complete"]
    assert result["reported_statuses"]["report.json"] == "INCOMPLETE"


@pytest.mark.parametrize("mutation", ["digest", "prefix", "allowlist"])
def test_invalid_launch_fails_before_any_cloud_call_or_output(tmp_path, fixture, mutation):
    mod, plan, launch = fixture
    if mutation == "digest":
        plan["plan_sha256"] = "b" * 64
    elif mutation == "prefix":
        plan["uri"] = "gs://different-bucket/hunl/" + plan["job_name"]
        plan["plan_sha256"] = mod.launcher.plan_digest(plan)
    else:
        plan["download_files"].append("inputs/P368.pkl")
        plan["plan_sha256"] = mod.launcher.plan_digest(plan)
    launch.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        mod.download(launch, tmp_path / "results", command_runner=lambda *a, **k: pytest.fail("Cloud called"))
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("location", ["root", "ancestor", "artifact", "shard", "manifest"])
def test_symlink_destinations_rejected_before_cloud(tmp_path, fixture, location):
    mod, plan, launch = fixture
    outside = tmp_path / "outside"
    outside.mkdir()
    output = tmp_path / "results"
    if location == "root":
        output.symlink_to(outside, target_is_directory=True)
    elif location == "ancestor":
        output.symlink_to(outside, target_is_directory=True)
        output = output / "nested"
    else:
        output.mkdir()
        if location == "shard":
            (output / "shards").symlink_to(outside, target_is_directory=True)
        else:
            (output / ("report.json" if location == "artifact" else "download_manifest.json")).symlink_to(outside / "file")
    with pytest.raises(ValueError, match="symbolic links"):
        mod.download(launch, output, command_runner=lambda *a, **k: pytest.fail("Cloud called"))
    assert list(outside.iterdir()) == []


def test_path_traversal_and_different_run_directory_rejected(tmp_path, fixture):
    mod, plan, launch = fixture
    with pytest.raises(ValueError, match="parent traversal"):
        mod.download(launch, tmp_path / "results/../escape", command_runner=lambda *a, **k: pytest.fail("Cloud called"))
    output = tmp_path / "results"
    output.mkdir()
    (output / "download_manifest.json").write_text(json.dumps(dict(plan_sha256="old", uri=plan["uri"])))
    with pytest.raises(ValueError, match="different saved launch"):
        mod.download(launch, output, command_runner=lambda *a, **k: pytest.fail("Cloud called"))


def test_listing_failure_reports_failure_without_copying_or_reusing_stale_files(tmp_path, fixture):
    mod, plan, launch = fixture
    output = tmp_path / "results"
    output.mkdir()
    (output / "report.json").write_text('{"status":"COMPLETE"}')
    calls = []
    def fail(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command)
    result = mod.download(launch, output, command_runner=fail)
    assert len(calls) == 1 and calls[0][2] == "ls"
    assert result["status"] == "FAILED" and result["listing_error"]
    assert set(result["missing_required_files"]) == set(mod.required_files())
    assert result["preserved_stale_local_files"] == ["report.json"]
    assert not result["analysis_inputs_complete"]


def test_remote_launch_mismatch_and_invalid_reports_cannot_claim_readiness(tmp_path, fixture):
    mod, plan, launch = fixture
    objects = complete_objects(mod, plan)
    other = dict(plan, source_sha256="c" * 64)
    other["plan_sha256"] = mod.launcher.plan_digest(other)
    objects["launch.json"] = json.dumps(other).encode()
    objects["report.json"] = b"not valid JSON"
    result = mod.download(launch, tmp_path / "results", command_runner=Cloud(plan["uri"], objects))
    assert result["status"] == "PARTIAL"
    assert "launch.json" in result["integrity_errors"]
    assert result["invalid_status_files"] == ["report.json"]
    assert not result["analysis_inputs_complete"] and not result["reported_experiment_complete"]
