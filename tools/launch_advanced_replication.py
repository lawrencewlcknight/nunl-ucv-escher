#!/usr/bin/env python3
"""Prepare the fixed 64,000-hand original-search replication in Praxis.

Preparation is offline. Only --submit-prepared or --execute stages inputs and
starts paid compute. The four VMs are released by Batch after their tasks exit.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from experiments.p368_advanced_replication import protocol
from experiments.p368_advanced_replication.cloud import ANALYTICS_FILES
from batch_runtime import bootstrap, job_spec

PROJECT = "praxis-citron-391817"
REGION = "us-central1"
BUCKET = "gs://praxis-citron-391817-fhp-escher-results/hunl"
SERVICE_ACCOUNT = "494844078624-compute@developer.gserviceaccount.com"
PACKAGE = "experiments/p368_advanced_replication"
HARNESS_FILES = ("experiments/__init__.py", *(PACKAGE + "/" + name for name in (
    "__init__.py", "protocol.py", "evaluate.py", "cloud.py",
    "reference-source.tar.gz", "reference-manifest.json")))


def _json(value):
    return json.dumps(value, indent=2, allow_nan=False) + "\n"


def plan_digest(plan):
    return hashlib.sha256(json.dumps({k: v for k, v in plan.items() if k != "plan_sha256"},
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def download_files():
    # Keep the raw pair evidence, but not the verbose operational event log.
    files = tuple(name for name in ANALYTICS_FILES if name != "progress.jsonl")
    return ["launch.json", *files,
            *(f"shards/{index}/{name}" for index in range(protocol.SHARD_COUNT) for name in files)]


def _fixed_fields(run_name):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,61}[a-z0-9]", run_name):
        raise ValueError("Use a fresh lowercase Batch job name of 2 to 63 characters")
    return dict(experiment=protocol.EXPERIMENT, runtime_revision=protocol.REVISION,
        project=PROJECT, region=REGION, bucket=BUCKET, service_account=SERVICE_ACCOUNT,
        job_name=run_name, uri=BUCKET + "/" + run_name,
        machine="c4-standard-16", task_count=4, parallelism=4, task_count_per_node=1,
        cpu_milli=16000, memory_mib=56000, disk_gb=100, workers_per_task=16,
        concurrent_workers=64, torch_threads=1, max_retry_count=0,
        task_max_seconds=protocol.TASK_MAX_SECONDS,
        evaluation_max_seconds=protocol.EVALUATION_MAX_SECONDS,
        publication_interval_seconds=120,
        protocol=protocol.specification(), protocol_fingerprint=protocol.fingerprint(),
        sources={name: dict(record) for name, record in protocol.INPUTS.items()},
        original_source_sha256=protocol.REFERENCE_SHA256,
        download_files=download_files(),
        interpretation="Single predeclared original-advanced-search vs frozen-P368 comparison, 32000 fresh duplicate pairs, complete-sample two-sided 95% Student interval. No pilot, old-data pooling or significance stopping.",
        cleanup="Batch releases all four VMs and boot disks. Results persist in Praxis storage. No chat automation or automatic task retry.")


def validate_plan(plan):
    if not isinstance(plan, dict):
        raise ValueError("Expected an immutable launch plan")
    for name, expected in _fixed_fields(plan.get("job_name", "")).items():
        if plan.get(name) != expected:
            raise ValueError("Prepared replication differs from the fixed protocol: " + name)
    if not re.fullmatch(r"[a-f0-9]{64}", plan.get("source_sha256", "")):
        raise ValueError("Prepared source archive SHA-256 is required")


def make_job(plan):
    validate_plan(plan)
    command = ["python", "-m", "experiments.p368_advanced_replication.cloud",
               "--workspace", "/workspace/advanced-replication", "--output-uri", plan["uri"]]
    script = bootstrap(command, plan["uri"], plan["source_sha256"], parallel=False)
    # Source is shared; exit logs and bootstrap failures belong to individual
    # tasks. Reusing the unmodified single-task destination would race writes.
    publication = ("gcloud storage cp /workspace/batch-run.log /workspace/batch-exit.json "
                   + shlex.quote(plan["uri"] + "/") + " && break")
    if script.count(publication) != 1:
        raise ValueError("Bootstrap exit-publication destination changed unexpectedly")
    script = script.replace(publication,
        'gcloud storage cp /workspace/batch-run.log /workspace/batch-exit.json '
        '"${REPLICATION_SHARD_URI}/" && break', 1)
    script = ("set -Eeuo pipefail\n"
              'export ADVANCED_REPLICATION_TASK_STARTED_UNIX="$(date +%s)"\n'
              'case "${BATCH_TASK_INDEX:?Missing Batch task index}" in 0|1|2|3) ;; *) exit 2 ;; esac\n'
              f'export REPLICATION_SHARD_URI="{plan["uri"]}/shards/${{BATCH_TASK_INDEX}}"\n'
              "umask 077\n" + script)
    job = job_spec(script, SERVICE_ACCOUNT, boot_disk_gb=100,
        max_run_seconds=protocol.TASK_MAX_SECONDS,
        labels={"purpose": "hunl-p368-original-replication", "protocol": "fixed-64000"})
    group = job["taskGroups"][0]
    group.update(taskCount=4, parallelism=4, taskCountPerNode=1)
    group["taskSpec"]["computeResource"] = dict(cpuMilli=16000, memoryMib=56000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-16"
    job["allocationPolicy"]["location"] = dict(allowedLocations=["regions/us-central1"])
    return job, script


def source_archive(destination):
    """Original runtime plus a thin new harness; never today's hunl_escher."""
    protocol.reference_files()
    hashes = {}
    with tarfile.open(destination, "w:gz") as output:
        with tarfile.open(protocol.REFERENCE_ARCHIVE, "r:gz") as original:
            for member in original.getmembers():
                data = original.extractfile(member).read()
                output.addfile(member, io.BytesIO(data))
        for name in HARNESS_FILES:
            path = REPO / name
            if not path.is_file() or path.is_symlink():
                raise ValueError("Missing/nonregular replication harness file: " + name)
            hashes[name] = protocol.sha256(path)
            output.add(path, arcname=name, recursive=False)
    return hashes


def build_bundle(output, *, run_name):
    plan = _fixed_fields(run_name)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan["harness_sha256"] = source_archive(output / "source.tar.gz")
    plan["source_sha256"] = protocol.sha256(output / "source.tar.gz")
    job, script = make_job(plan)
    (output / "job.json").write_text(_json(job))
    (output / "run.sh").write_text(script)
    plan["job_sha256"] = protocol.sha256(output / "job.json")
    plan["plan_sha256"] = plan_digest(plan)
    (output / "launch.json").write_text(_json(plan))
    return plan


def validate_prepared(output):
    output = Path(output).resolve()
    plan = json.loads((output / "launch.json").read_text())
    if plan.get("plan_sha256") != plan_digest(plan):
        raise ValueError("Prepared launch plan changed")
    validate_plan(plan)
    if protocol.sha256(output / "source.tar.gz") != plan["source_sha256"]:
        raise ValueError("Prepared source archive changed")
    original = protocol.reference_files()
    hashes = plan.get("harness_sha256", {})
    if set(hashes) != set(HARNESS_FILES):
        raise ValueError("Unexpected replication harness file list")
    with tarfile.open(output / "source.tar.gz") as archive:
        members = archive.getmembers()
        if (len(members) != len(original) + len(HARNESS_FILES)
                or set(m.name for m in members) != set(original) | set(HARNESS_FILES)):
            raise ValueError("Source bundle must contain only original runtime and replication harness")
        for member in members:
            expected = original.get(member.name, hashes.get(member.name))
            if not member.isfile() or hashlib.sha256(archive.extractfile(member).read()).hexdigest() != expected:
                raise ValueError("Archived source/harness changed: " + member.name)
        if hashes[PACKAGE + "/reference-source.tar.gz"] != protocol.REFERENCE_SHA256:
            raise ValueError("Wrong nested reference archive")
    job, script = make_job(plan)
    if (protocol.sha256(output / "job.json") != plan["job_sha256"]
            or json.loads((output / "job.json").read_text()) != job
            or (output / "run.sh").read_text() != script):
        raise ValueError("Prepared Batch job/script differs from the bounded four-VM experiment")
    return plan


def _cloud_json(command):
    result = subprocess.run([*command, "--format=json"], check=True, text=True,
                            capture_output=True, timeout=120)
    return json.loads(result.stdout)


def verify_cloud_destination(plan):
    """Read-only preflight. Never create buckets, enable APIs or change IAM."""
    project = _cloud_json(["gcloud", "projects", "describe", PROJECT])
    if (project.get("projectId") != PROJECT or project.get("lifecycleState") != "ACTIVE"
            or str(project.get("projectNumber")) != "494844078624"):
        raise ValueError("Praxis project identity/status differs from the confirmed destination")
    services = _cloud_json(["gcloud", "services", "list", "--enabled", "--project", PROJECT])
    enabled = {service.get("config", {}).get("name") for service in services}
    missing = {"batch.googleapis.com", "compute.googleapis.com", "logging.googleapis.com"} - enabled
    if missing:
        raise ValueError("Required Praxis APIs are not enabled: " + ", ".join(sorted(missing)))
    bucket = _cloud_json(["gcloud", "storage", "buckets", "describe",
                         "gs://" + plan["uri"][5:].split("/")[0], "--raw", "--project", PROJECT])
    if str(bucket.get("project_number", bucket.get("projectNumber"))) != "494844078624":
        raise ValueError("Destination bucket does not belong to Praxis")
    print("Batch compute: us-central1. Existing Praxis storage: " + str(bucket.get("location")) + ".")
    account = _cloud_json(["gcloud", "iam", "service-accounts", "describe", SERVICE_ACCOUNT,
                           "--project", PROJECT])
    if (account.get("email") != SERVICE_ACCOUNT or account.get("projectId") != PROJECT
            or account.get("disabled", False)):
        raise ValueError("Praxis runtime service account is unavailable")
    jobs = _cloud_json(["gcloud", "batch", "jobs", "list", "--project", PROJECT,
                       "--location", REGION, "--filter", "name:" + plan["job_name"]])
    if any(job.get("name", "").rsplit("/", 1)[-1] == plan["job_name"] for job in jobs):
        raise ValueError("Batch job already exists; do not duplicate the experiment")
    for record in plan["sources"].values():
        source = record["uri"] + "#" + record["generation"]
        info = _cloud_json(["gcloud", "storage", "objects", "describe", source])
        if str(info.get("generation")) != record["generation"] or int(info.get("size", -1)) != record["bytes"]:
            raise ValueError("Pinned P368 source generation/size is unavailable")


def submit_prepared(output):
    output = Path(output).resolve()
    plan = validate_prepared(output)
    verify_cloud_destination(plan)
    # Reservation is create-only, even if an earlier attempt failed halfway
    # through staging. The user can prepare a fresh run; no silent reruns.
    subprocess.run(["gcloud", "storage", "cp", "--if-generation-match=0",
                    str(output / "launch.json"), plan["uri"] + "/launch.json"], check=True)
    for name, record in plan["sources"].items():
        subprocess.run(["gcloud", "storage", "cp", "--if-generation-match=0",
            record["uri"] + "#" + record["generation"], plan["uri"] + "/inputs/" + name], check=True)
    for name in ("source.tar.gz", "job.json"):
        subprocess.run(["gcloud", "storage", "cp", "--if-generation-match=0",
                        str(output / name), plan["uri"] + "/" + name], check=True)
    subprocess.run(["gcloud", "batch", "jobs", "submit", plan["job_name"], "--project", PROJECT,
                    "--location", REGION, "--config", str(output / "job.json")], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-name")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--submit-prepared", type=Path)
    action.add_argument("--check-cloud", type=Path)
    action.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.submit_prepared or args.check_cloud:
        if args.output or args.run_name:
            parser.error("Prepared actions accept only the prepared bundle directory")
        if args.submit_prepared:
            submit_prepared(args.submit_prepared)
        else:
            verify_cloud_destination(validate_prepared(args.check_cloud))
    else:
        if not args.output or not args.run_name:
            parser.error("Preparation requires --output and --run-name")
        plan = build_bundle(args.output, run_name=args.run_name)
        print(_json(plan))
        if args.execute:
            submit_prepared(args.output)


if __name__ == "__main__":
    main()
