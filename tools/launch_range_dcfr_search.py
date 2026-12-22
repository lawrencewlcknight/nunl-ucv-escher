#!/usr/bin/env python3
"""Prepare a 2,400-hand range/DCFR screen offline. Submit only with --submit-prepared."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tarfile

import launch_parallel_search as base
import launch_full_root_search as archive
from hunl_escher import range_dcfr_cloud as cloud

DEFAULT_RUN_NAME = "hunl-p368-range-dcfr-search-20261222"
DEFAULT_OUTPUT = Path("outputs") / ("cloud-" + DEFAULT_RUN_NAME)


def fixed_contract():
    plan = base.fixed_contract()
    plan.update(experiment=cloud.EXPERIMENT, runtime_revision=1, project=base.DEFAULT_PROJECT,
        service_account=base.DEFAULT_SERVICE_ACCOUNT, region=base.DEFAULT_REGION,
        output_bucket=archive.OUTPUT_BUCKET, bucket_location=archive.BUCKET_LOCATION,
        machine="c4-highcpu-24", cpu_milli=24000, memory_mib=44000, physical_memory_gib=48,
        workers=2, native_threads_per_worker=12, task_max_seconds=cloud.TASK_SECONDS,
        publication_reserve_seconds=cloud.RESERVE, publication_interval_seconds=None,
        publication_frequency="8 solver audits or 32 teacher positions or 32 duplicate pairs",
        task_budget_includes="Single attempt including bootstrap, audits, teacher, training, play and publication",
        evaluation_design=cloud.design(), configurations={
            name: dict(archive.cloud.policy_configurations()['combined'], seed=cloud.design()['seed'])
            for name in ("combined", "range_dcfr")},
        training="auxiliary likelihood network only", slumbot=False, automatic_launch=False,
        total_hands=2400, fresh_groups=1200, pilot_groups=0, download_files=list(cloud.ANALYTICS))
    return plan


def validate_plan(plan):
    if any(plan.get(k) != v for k, v in fixed_contract().items()):
        raise ValueError("Prepared range/DCFR contract changed")
    base.validate_plan(archive.original_plan(plan))
    if (plan['uri'] != base.DEFAULT_BUCKET + "/" + plan["job_name"]
            or not plan["uri"].startswith(cloud.PREFIX)):
        raise ValueError("Use a new range/DCFR experiment prefix")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.range_dcfr_cloud", "--workspace", "/workspace/range-dcfr",
              "--source-uri", plan["source_uri"], "--output-uri", plan["uri"]]
    runtime = base.bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log /workspace/batch-exit.json",
                              "timeout 45s gcloud storage cp /workspace/batch-exit.json")
    script = ("set -Eeuo pipefail\n"
              'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
              'export RANGE_DCFR_STARTED="$(date +%s)"\numask 077\n'
              f"timeout --signal=TERM --kill-after=15s {cloud.TASK_SECONDS-30}s "
              "/bin/bash -s <<'RANGE_DCFR_RUNTIME'\n" + runtime + "RANGE_DCFR_RUNTIME\n")
    job = base.job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=cloud.TASK_SECONDS, labels={"purpose": "hunl-p368-range-dcfr-search"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(
        cpuMilli=plan["cpu_milli"], memoryMib=plan["memory_mib"])
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = plan["machine"]
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def verify_archive(path):
    archive.verify_source_archive(path)
    with tarfile.open(path) as bundle:
        for module in ("cloud", "search", "model", "evaluate"):
            bundle.getmember("hunl_escher/range_dcfr_" + module + ".py")
        if b"hunl_combined_set_dcfr" not in bundle.extractfile("hunl_escher/combined_kernel.cpp").read():
            raise ValueError("Missing native DCFR implementation")


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name, uri=base.DEFAULT_BUCKET+"/"+run_name,
                source_sha256="0"*64)
    validate_plan(plan)
    directory = Path(output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    path = directory/"source.tar.gz"
    archive.source_archive(Path(__file__).resolve().parents[1], path)
    verify_archive(path)
    plan["source_sha256"] = base.digest(path)
    job, script = make_job(plan)
    (directory/"run.sh").write_text(script)
    (directory/"job.json").write_text(json.dumps(job, indent=2)+"\n")
    plan["job_sha256"] = base.digest(directory/"job.json")
    plan["commands"] = base.submission_commands(directory, plan)
    plan["plan_sha256"] = base.plan_digest(plan)
    (directory/"launch.json").write_text(json.dumps(plan, indent=2)+"\n")
    return plan


def validate_prepared(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory/"launch.json").read_text())
    validate_plan(plan)
    if (base.plan_digest(plan) != plan["plan_sha256"]
            or base.digest(directory/"source.tar.gz") != plan["source_sha256"]
            or base.digest(directory/"job.json") != plan["job_sha256"]
            or base.submission_commands(directory, plan) != plan["commands"]):
        raise ValueError("Prepared bundle changed")
    verify_archive(directory/"source.tar.gz")
    job, script = make_job(plan)
    if job != json.loads((directory/"job.json").read_text()) or script != (directory/"run.sh").read_text():
        raise ValueError("Job differs from fixed configuration")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    archive.verify_bucket_location(plan)
    base.verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].split("/")[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Duplicate Batch job")
    base.verify_empty_prefix(plan)
    for command in plan["commands"]:
        subprocess.run(command, check=True, timeout=300)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--submit-prepared", type=Path)
    args = parser.parse_args()
    if args.submit_prepared:
        if args.run_name or args.output:
            parser.error("Submission accepts only --submit-prepared")
        plan = submit_prepared(args.submit_prepared)
    else:
        name = args.run_name or DEFAULT_RUN_NAME
        plan = build_bundle(args.output or Path("outputs")/("cloud-"+name), run_name=name)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
