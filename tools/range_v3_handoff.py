"""A bounded, single-use Batch controller for an already submitted v3 training job."""
from __future__ import annotations

import base64
import io
import json
import re
import shlex
import subprocess
import sys
import tarfile
import time

import batch_runtime
import launch_range_v3 as launch
from hunl_escher.range_v3_profile import MATCH, TRAIN

CONTROLLER = TRAIN + "-handoff-r2"
LIMIT = 72*3600
TOOLS = ("batch_runtime", "launch_parallel_search", "launch_full_root_search",
         "launch_sweep_slumbot", "launch_range_dcfr_search", "launch_range_v3", "range_v3_handoff")
ACTIVE = ("QUEUED", "SCHEDULED", "RUNNING")
TRANSIENT = (subprocess.SubprocessError, json.JSONDecodeError)


def retry_io(operation, *args):
    """Only for reads and idempotent status writes. Never retry job creation."""
    for delay in (15, 30, 60):
        try:
            return operation(*args)
        except TRANSIENT:
            print(f"Cloud read or status write failed, retrying in {delay}s", flush=True)
            time.sleep(delay)
    return operation(*args)


def job_name(plan, name):
    return f"projects/{plan['project']}/locations/{plan['region']}/jobs/{name}"


def describe(plan, name):
    return launch.remote("batch", "jobs", "describe", name, "--project", plan["project"],
                         "--location", plan["region"], "--format=json")


def verify_training(plan, uid, row):
    if row["name"] != job_name(plan, TRAIN) or row["uid"] != uid:
        raise ValueError("Training job identity changed")
    state = row["status"]["state"]
    if state not in (*ACTIVE, "SUCCEEDED"):
        raise RuntimeError(f"Training {state}. No Slumbot submission.")
    return state


def tool_archive():
    """Only committed launcher dependencies. The policy comes from the training archive."""
    paths = [f"tools/{name}.py" for name in TOOLS]
    data = subprocess.check_output(["git", "archive", "--format=tar.gz", "HEAD", "--", *paths],
                                   cwd=launch.ROOT)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        if {entry.name for entry in archive if entry.isfile()} != set(paths):
            raise ValueError("The committed handoff tools are incomplete")
    return base64.b64encode(data).decode("ascii")


def controller_job(plan, uid, tools):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,63}", uid):
        raise ValueError("Invalid Batch UID")
    for key in ("source_sha256", "plan_sha256"):
        if not re.fullmatch("[a-f0-9]{64}", plan[key]):
            raise ValueError("Invalid training hash")
    if plan["uri"] != launch.v2.v1.ROOT+TRAIN:
        raise ValueError("Unexpected training location")
    # An inline archive avoids an extra writable code location. Never execute a
    # command from a storage object. Validate the archived training source first.
    # Use the same pinned Debian image and system Python as the working trainer.
    # No neural runtime, compiler or model data is needed on this VM.
    script = f"""set -euo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${{PATH:+:$PATH}}"
export CLOUDSDK_CORE_DISABLE_PROMPTS=1 CLOUDSDK_CORE_PROJECT={plan['project']}
export DEBIAN_FRONTEND=noninteractive CLOUDSDK_PYTHON=/usr/bin/python3
apt=(apt-get -o DPkg::Lock::Timeout=600 -o APT::Update::Error-Mode=any -o Acquire::Retries=3 -qq)
"${{apt[@]}}" update
"${{apt[@]}}" install -y ca-certificates curl gnupg python3
curl --fail --retry 3 https://packages.cloud.google.com/apt/doc/apt-key.gpg | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
echo 'deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main' > /etc/apt/sources.list.d/google-cloud-sdk.list
chmod 0644 /usr/share/keyrings/cloud.google.gpg /etc/apt/sources.list.d/google-cloud-sdk.list
"${{apt[@]}}" update
"${{apt[@]}}" install -y google-cloud-cli
umask 077
mkdir -p /workspace/handoff/outputs/cloud-{TRAIN}
cd /workspace/handoff
archive=outputs/cloud-{TRAIN}/source.tar.gz
gcloud storage cp {shlex.quote(plan['uri']+'/source.tar.gz')} "$archive"
echo "{plan['source_sha256']}  $archive" | sha256sum -c -
tar -xzf "$archive"
echo {shlex.quote(tools)} | base64 -d | tar -xzf -
exec /usr/bin/python3 -u -S tools/range_v3_handoff.py {uid} {plan['plan_sha256']}
"""
    if len(script.encode()) > 100000:
        raise ValueError("Handoff script exceeds safe command size")
    job = launch.base.job_spec(script, plan["service_account"], boot_disk_gb=30,
        max_run_seconds=LIMIT, labels={"purpose": "range-v3-handoff", "training-uid": uid.lower(),
                                      "plan": plan["plan_sha256"][:48]})
    spec = job["taskGroups"][0]["taskSpec"]
    spec["computeResource"] = dict(cpuMilli=1000, memoryMib=1500)
    spec["runnables"][0]["container"] = dict(
        imageUri=batch_runtime.PYTHON_IMAGE, entrypoint="/bin/bash", commands=["-c", script])
    allocation = job["allocationPolicy"]
    allocation["location"] = {"allowedLocations": ["regions/"+plan["region"]]}
    vm = allocation["instances"][0]["policy"]
    vm["machineType"] = "e2-small"
    vm["bootDisk"]["type"] = "pd-balanced"
    return job


def attach(plan):
    """Submit once. In particular, never submit a second training run here."""
    launch.archive.verify_bucket_location(plan)
    training = describe(plan, TRAIN)
    uid = training["uid"]
    verify_training(plan, uid, training)
    if launch.remote("storage", "cat", plan["uri"]+"/launch.json") != plan:
        raise ValueError("Existing training plan differs from this checkout")
    jobs = launch.remote("batch", "jobs", "list", "--project", plan["project"],
                         "--location", plan["region"], "--format=json")
    for job in jobs:
        if job["name"] == job_name(plan, MATCH):
            print(MATCH, job["status"]["state"], "already exists. No submission.")
            return
    for job in jobs:
        if (job["name"].startswith(job_name(plan, TRAIN+"-handoff"))
                and job["name"] != job_name(plan, CONTROLLER)
                and job["status"]["state"] in ACTIVE):
            raise ValueError("Another handoff is already active")
    for job in jobs:
        if job["name"] == job_name(plan, CONTROLLER):
            labels = job.get("labels", {})
            if (labels.get("training-uid") != uid.lower() or labels.get("plan") != plan["plan_sha256"][:48]
                    or job["status"]["state"] not in ACTIVE):
                raise ValueError("Unexpected or stopped handoff. Inspect the existing controller.")
            print(CONTROLLER, job["status"]["state"], "already attached.")
            return
    if training["status"]["state"] == "SUCCEEDED":
        launch.start(launch.prepare(launch.ROOT/"outputs", launch.qualified_pin(plan)))
        return
    job = controller_job(plan, uid, tool_archive())
    folder = launch.ROOT/"outputs"/("cloud-"+CONTROLLER)
    folder.mkdir(parents=True, exist_ok=True)
    spec = folder/"job.json"
    spec.write_text(json.dumps(job, indent=2)+"\n")
    subprocess.run(["gcloud", "batch", "jobs", "submit", CONTROLLER,
                    "--project", plan["project"], "--location", plan["region"],
                    "--config", str(spec), "--format=value(name)"], check=True, timeout=300)
    print("Submitted", CONTROLLER, "for", uid, flush=True)


def record(plan, uid, status, **extra):
    data = dict(training_uid=uid, training=TRAIN, match=MATCH, status=status,
                plan_sha256=plan["plan_sha256"], timestamp=time.time(), **extra)
    print(json.dumps(data), flush=True)
    retry_io(write_status, json.dumps(data).encode())


def write_status(data):
    subprocess.run(["gcloud", "storage", "cp", "-", launch.v2.v1.ROOT+CONTROLLER+"/status.json"],
                   input=data, check=True, timeout=120)


def run(uid, digest):
    """Cloud entry point. Only the frozen controller calls the private match launcher."""
    spec = launch.contract()
    plan = retry_io(launch.remote, "storage", "cat", spec["uri"]+"/launch.json")
    if (plan["plan_sha256"] != digest or launch.base.plan_digest(plan) != digest or
            any(plan.get(k) != value for k, value in spec.items())):
        raise ValueError("Training contract mismatch")
    root = launch.ROOT/"outputs"
    archive = root/("cloud-"+TRAIN)/"source.tar.gz"
    if launch.base.digest(archive) != plan["source_sha256"]:
        raise ValueError("Training source mismatch")
    launch.verify(archive)
    retry_io(launch.archive.verify_bucket_location, plan)
    retry_io(launch.base.verify_remote_manifest, plan)
    stop = time.monotonic()+LIMIT-900
    heartbeat = 0.
    while True:
        if time.monotonic() >= stop:
            raise TimeoutError("Controller budget exhausted before launch")
        try:
            state = verify_training(plan, uid, describe(plan, TRAIN))
        except TRANSIENT:
            print("Retrying training status read.", flush=True)
        else:
            if state == "SUCCEEDED":
                break
            if time.monotonic() >= heartbeat:
                record(plan, uid, "WAITING", training_state=state)
                heartbeat = time.monotonic()+1800
        time.sleep(180)

    # Training may exit successfully and still REJECT the fitted range model.
    # Also bind to the immutable model generation, size and SHA-256.
    pin = retry_io(launch.qualified_pin, plan)
    match = launch.prepare(root, pin)
    if match["source_sha256"] != plan["source_sha256"]:
        raise ValueError("Match source differs from training")
    record(plan, uid, "QUALIFIED", model_pin=pin)
    result = launch.start(match)
    record(plan, uid, "MATCH_SUBMITTED", match_state=result, model_pin=pin)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Use launch_range_v3.py --start or --attach")
    try:
        run(*sys.argv[1:])
    except Exception as error:
        try:
            record(dict(plan_sha256=sys.argv[2]), sys.argv[1], "STOPPED", error=type(error).__name__)
        finally:
            raise
