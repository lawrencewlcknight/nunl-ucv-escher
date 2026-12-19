"""Round-robin source identity, budget and final-publication boundaries."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from hunl_escher import checkpoint_round_robin_cloud as cloud


URI = cloud.BUCKET + "/hunl-p200-p368-round-robin-test"


def test_analytical_allowlist_excludes_journal_models_and_logs(tmp_path):
    output, snapshot = tmp_path / "out", tmp_path / "snapshot"
    output.mkdir()
    snapshot.mkdir()
    for name in (*cloud.ANALYTICS_FILES, "paired_scores.jsonl", "policy.pkl", "batch-run.log", "source.tar.gz"):
        (output / name).write_text("data")
    cloud.snapshot_analytics(output, snapshot)
    assert {path.name for path in snapshot.iterdir()} == set(cloud.ANALYTICS_FILES)
    assert {"paired_scores.jsonl", "progress.json", "policy.pkl", "batch-run.log", "source.tar.gz"}.isdisjoint(cloud.DOWNLOAD_FILES)
    assert {"report.json", "comparison_report.md", "winrate_matrix.json", "league_table.json", "completion.json"}.issubset(cloud.DOWNLOAD_FILES)


def test_analytical_symlink_rejected(tmp_path):
    output, snapshot = tmp_path / "out", tmp_path / "snapshot"
    output.mkdir()
    snapshot.mkdir()
    outside = tmp_path / "model.pkl"
    outside.write_text("private weight bytes")
    (output / "report.json").symlink_to(outside)
    with pytest.raises(ValueError, match="symbolic"):
        cloud.snapshot_analytics(output, snapshot)


@pytest.mark.parametrize("uri", ["gs://clever-overview-399515-fhp-escher-results/hunl/source",
    cloud.BUCKET, cloud.BUCKET + "/hunl-p368-slumbot-old", URI + "/inputs", URI + "/../other"])
def test_protected_or_malformed_destination_rejected(uri):
    with pytest.raises(ValueError):
        cloud.validate_destination(uri)


def test_all_source_bytes_verified_before_metadata_validation(tmp_path, monkeypatch):
    contents = {"P200/policy.pkl": b"a", "P200/marker.json": b"{}"}
    pins = {name: dict(uri="gs://old/" + name, generation="1", size=len(data),
                      sha256=sha256(data).hexdigest()) for name, data in contents.items()}
    monkeypatch.setattr(cloud, "file_pins", lambda: pins)
    downloaded = []

    def copy(*arguments, **kwargs):
        target = Path(arguments[-1])
        relative = "/".join(target.parts[-2:])
        target.write_bytes(contents[relative])
        downloaded.append(relative)

    def verify(root):
        assert set(downloaded) == set(contents)
        return {"P200": {}}, {"verified": True}

    monkeypatch.setattr(cloud, "storage", copy)
    monkeypatch.setattr(cloud, "verify_inputs", verify)
    result = cloud.download_inputs(tmp_path / "inputs", URI + "/inputs", setup_deadline=cloud.time.time() + 10)
    assert result["status"] == "VERIFIED" and result["policy_labels"] == ["P200"]


def test_source_tampering_never_reaches_validator(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud, "file_pins", lambda: {
        "P200/policy.pkl": dict(size=1, sha256=sha256(b"a").hexdigest())})
    monkeypatch.setattr(cloud, "storage", lambda *args, **kwargs: Path(args[-1]).write_bytes(b"x"))
    monkeypatch.setattr(cloud, "verify_inputs", lambda *args: pytest.fail("Unverified model must not reach validation"))
    with pytest.raises(ValueError, match="checksum"):
        cloud.download_inputs(tmp_path / "inputs", URI + "/inputs", setup_deadline=cloud.time.time() + 10)


def test_final_journal_precedes_completion_receipt(tmp_path, monkeypatch):
    copies = []
    monkeypatch.setattr(cloud, "storage", lambda *args, **kwargs: copies.append(args))
    with cloud.publication(tmp_path / "worker", URI) as (out, status, stage):
        cloud.write_json(out / "report.json", {"status": "COMPLETE"})
        (out / "paired_scores.jsonl").write_text('{"group_id": 0}\n')
        status.update(workers_stopped=True, source_preserved=True)
        stage("COMPLETE")
    assert copies[0][0] == "cp" and str(copies[0][-1]).endswith("paired_scores.jsonl")
    assert copies[-1][-1] == URI + "/completion.json"
    receipt = json.loads((tmp_path / "worker/results/completion.json").read_text())
    assert receipt["final_publication_complete"]
    assert receipt["status"] == "COMPLETE" and receipt["workers_stopped"]
    assert "paired_scores.jsonl" in {row["name"] for row in receipt["artifacts"]}


def test_journal_upload_failure_cannot_publish_success_receipt(tmp_path, monkeypatch):
    copies = []

    def transfer(*args, **kwargs):
        copies.append(args)
        if str(args[-1]).endswith("paired_scores.jsonl"):
            raise TimeoutError("bounded transfer expired")

    monkeypatch.setattr(cloud, "storage", transfer)
    with pytest.raises(TimeoutError):
        with cloud.publication(tmp_path / "worker", URI) as (out, status, stage):
            cloud.write_json(out / "report.json", {"status": "COMPLETE"})
            (out / "paired_scores.jsonl").write_text("{}\n")
            stage("COMPLETE")
    assert not any(str(args[-1]).endswith("completion.json") for args in copies)
    report = json.loads((tmp_path / "worker/results/report.json").read_text())
    assert report["status"] == "FAILED_PUBLICATION" and report["evaluation_status"] == "COMPLETE"


def setup_worker(monkeypatch, report):
    calls = []
    monkeypatch.setattr(cloud, "storage", lambda *a, **k: None)
    monkeypatch.setattr(cloud, "download_inputs", lambda *a, **k: {"status": "VERIFIED"})

    def evaluate(inputs, output, **kwargs):
        calls.append(kwargs)
        return dict(report)

    monkeypatch.setitem(sys.modules, "hunl_escher.checkpoint_round_robin", SimpleNamespace(run_evaluation=evaluate))
    return calls


def test_production_budget_deducts_setup_and_never_uses_smoke(tmp_path, monkeypatch):
    calls = setup_worker(monkeypatch, dict(status="COMPLETE", workers_stopped=True, source_preserved=True))
    monkeypatch.setenv("CHECKPOINT_ROUND_ROBIN_TASK_STARTED_UNIX", "1000")
    monkeypatch.setattr(cloud.time, "time", lambda: 4500.)
    status = cloud.run_worker(tmp_path / "worker", URI)
    assert status["status"] == "COMPLETE"
    assert calls == [dict(workers=16, max_seconds=50400, smoke=False, initialization_max_seconds=100.)]
    assert status["evaluation_clock_starts_after_all_workers_ready"]
    assert status["target_hands"] == 56_000_000


def test_setup_exhaustion_does_not_start_shortened_evaluation(tmp_path, monkeypatch):
    calls = setup_worker(monkeypatch, dict(status="COMPLETE", workers_stopped=True, source_preserved=True))
    monkeypatch.setenv("CHECKPOINT_ROUND_ROBIN_TASK_STARTED_UNIX", "1000")
    monkeypatch.setattr(cloud.time, "time", lambda: 4600.)
    status = cloud.run_worker(tmp_path / "worker", URI)
    assert status["status"] == "INCOMPLETE_SETUP_TIME_LIMIT" and not calls


@pytest.mark.parametrize("field, expected", [("workers_stopped", "FAILED_WORKER_STOP"),
                                           ("source_preserved", "FAILED_SOURCE_PRESERVATION")])
def test_explicit_shutdown_and_source_checks_required(tmp_path, monkeypatch, field, expected):
    report = dict(status="COMPLETE", workers_stopped=True, source_preserved=True)
    report[field] = False
    setup_worker(monkeypatch, report)
    status = cloud.run_worker(tmp_path / "worker", URI)
    assert status["status"] == expected
    receipt = json.loads((tmp_path / "worker/results/completion.json").read_text())
    assert receipt[field] is False
