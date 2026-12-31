"""Exercise the one-shot v3 cloud handoff without calling Google Cloud."""
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import range_v3_handoff as handoff

launch = handoff.launch
UID = "original-uid"
PIN = "12000:1799000000000000:123456:"+"1"*64


@pytest.fixture
def plan(monkeypatch, tmp_path):
    original = dict(launch.contract(), source_sha256="a"*64)
    original["plan_sha256"] = launch.base.plan_digest(original)
    monkeypatch.setattr(launch, "ROOT", tmp_path)
    monkeypatch.setattr(launch, "remote", Mock(return_value=original))
    monkeypatch.setattr(launch, "verify", Mock())
    monkeypatch.setattr(launch.base, "digest", Mock(return_value=original["source_sha256"]))
    monkeypatch.setattr(launch.archive, "verify_bucket_location", Mock())
    monkeypatch.setattr(launch.base, "verify_remote_manifest", Mock())
    monkeypatch.setattr(launch, "qualified_pin", Mock(return_value=PIN))
    monkeypatch.setattr(launch, "prepare", Mock(return_value=dict(launch.contract(PIN),
                        source_sha256=original["source_sha256"])))
    monkeypatch.setattr(launch, "start", Mock(return_value="SUBMITTED"))
    monkeypatch.setattr(handoff, "record", Mock())
    monkeypatch.setattr(handoff, "tool_archive", Mock(return_value="dGVzdA=="))
    monkeypatch.setattr(handoff.time, "sleep", Mock())
    return original


def row(plan, state="RUNNING", name=handoff.TRAIN, uid=UID):
    return dict(name=handoff.job_name(plan, name), uid=uid, status=dict(state=state))


def test_bounded_controller(plan):
    job = handoff.controller_job(plan, UID, "dGVzdA==")
    allocation = job["allocationPolicy"]
    assert allocation["instances"][0]["policy"]["machineType"] == "e2-small"
    assert allocation["location"]["allowedLocations"] == ["regions/us-central1"]
    spec = job["taskGroups"][0]["taskSpec"]
    assert spec["maxRetryCount"] == 0 and spec["maxRunDuration"] == "259200s"
    script = spec["runnables"][0]["container"]["commands"][1]
    assert spec["runnables"][0]["container"]["imageUri"] == handoff.batch_runtime.PYTHON_IMAGE
    assert script.index("gnupg python3") < script.index("gcloud storage cp") < script.index("exec /usr/bin/python3")
    assert plan["source_sha256"] in script and plan["plan_sha256"] in script and UID in script
    assert "sha256sum -c -" in script and "--start" not in script
    subprocess.run(["bash", "-n", "-c", script], check=True)


def test_attach_once_then_no_duplicate(plan, monkeypatch):
    monkeypatch.setattr(handoff, "describe", Mock(return_value=row(plan)))
    monkeypatch.setattr(subprocess, "run", Mock())
    controller = row(plan, "QUEUED", handoff.CONTROLLER)
    controller["labels"] = {"training-uid": UID, "plan": plan["plan_sha256"][:48]}
    launch.remote.side_effect = [plan, [], plan, [controller], plan, [row(plan, "RUNNING", handoff.MATCH)]]
    for _ in range(3):
        handoff.attach(plan)
    subprocess.run.assert_called_once()
    assert subprocess.run.call_args.args[0][4] == handoff.CONTROLLER
    launch.start.assert_not_called()


def test_attach_fails_closed(plan, monkeypatch):
    monkeypatch.setattr(handoff, "describe", Mock(return_value=row(plan)))
    monkeypatch.setattr(subprocess, "run", Mock())
    launch.remote.side_effect = [dict(plan, source_sha256="c"*64), plan, [row(plan, "FAILED", handoff.CONTROLLER)]]
    with pytest.raises(ValueError, match="plan differs"):
        handoff.attach(plan)
    with pytest.raises(ValueError, match="stopped handoff"):
        handoff.attach(plan)
    subprocess.run.assert_not_called()
    launch.start.assert_not_called()


def test_wait_qualify_and_submit_once(plan, monkeypatch):
    transient = subprocess.TimeoutExpired("gcloud", 120)
    monkeypatch.setattr(handoff, "describe", Mock(side_effect=[
        row(plan), transient, row(plan, "SUCCEEDED")]))
    launch.qualified_pin.side_effect = [transient, PIN]
    handoff.run(UID, plan["plan_sha256"])
    assert [c.args[2] for c in handoff.record.call_args_list] == [
        "WAITING", "QUALIFIED", "MATCH_SUBMITTED"]
    launch.prepare.assert_called_once_with(launch.ROOT/"outputs", PIN)
    launch.start.assert_called_once_with(launch.prepare.return_value)
    match = launch.start.call_args.args[0]
    assert match["job_name"] == handoff.MATCH and match["total_hands"] == 8000
    assert match["private_slumbot_session"] and match["automatic_launch"]


@pytest.mark.parametrize("failure", ["replaced", "failed", "unqualified", "plan", "source", "match"])
def test_never_launch_on_invalid_or_failed_run(plan, monkeypatch, failure):
    job = row(plan, "SUCCEEDED")
    monkeypatch.setattr(handoff, "describe", Mock(return_value=job))
    if failure == "replaced":
        job["uid"] = "new-uid"
    elif failure == "failed":
        job["status"]["state"] = "FAILED"
    elif failure == "unqualified":
        launch.qualified_pin.side_effect = ValueError("Rejected")
    elif failure == "plan":
        plan["total_hands"] += 1
    elif failure == "source":
        launch.base.digest.return_value = "b"*64
    elif failure == "match":
        launch.prepare.return_value["source_sha256"] = "c"*64
    with pytest.raises((ValueError, RuntimeError)):
        handoff.run(UID, plan["plan_sha256"])
    launch.start.assert_not_called()


def test_no_blind_retry_after_submission_timeout(plan, monkeypatch):
    monkeypatch.setattr(handoff, "describe", Mock(return_value=row(plan, "SUCCEEDED")))
    launch.start.side_effect = subprocess.TimeoutExpired("gcloud", 300)
    with pytest.raises(subprocess.TimeoutExpired):
        handoff.run(UID, plan["plan_sha256"])
    launch.start.assert_called_once()

def test_different_active_controller_blocks_submission(plan, monkeypatch):
    monkeypatch.setattr(handoff, "describe", Mock(return_value=row(plan)))
    monkeypatch.setattr(subprocess, "run", Mock())
    launch.remote.side_effect = [plan, [row(plan, "RUNNING", handoff.TRAIN+"-handoff")]]
    with pytest.raises(ValueError, match="already active"):
        handoff.attach(plan)
    subprocess.run.assert_not_called()
