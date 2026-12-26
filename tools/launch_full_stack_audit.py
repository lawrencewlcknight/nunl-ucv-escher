#!/usr/bin/env python3
"""Prepare the private offline P368 audit. Only --submit-prepared creates a Batch job."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

import launch_parallel_search as base
import launch_full_root_search as archive
from hunl_escher import full_stack_cloud as cloud

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path("outputs") / ("cloud-" + cloud.RUN)


def fixed_contract():
    plan = base.fixed_contract()
    plan.update(experiment=cloud.design()["experiment"], project=base.DEFAULT_PROJECT,
        service_account=base.DEFAULT_SERVICE_ACCOUNT, region=base.DEFAULT_REGION, job_name=cloud.RUN,
        uri=cloud.reference.ROOT + cloud.RUN, output_bucket=archive.OUTPUT_BUCKET,
        bucket_location=archive.BUCKET_LOCATION, bucket_location_type="region",
        machine="c4-highcpu-24", cpu_milli=24000, memory_mib=44000, physical_memory_gib=48,
        workers=2, native_threads_per_worker=12, task_max_seconds=cloud.TASK_SECONDS,
        publication_reserve_seconds=cloud.RESERVE, publication_interval_seconds=None,
        publication_frequency="After census, every eight replayed hands and at shutdown",
        task_budget_includes="Bootstrap, historical reconciliation, replay, shutdown and publication",
        evaluation_design=cloud.design(), configurations=dict(combined=cloud.inputs()["search_config"],
            range_dcfr=cloud.reference.search_configuration()), total_hands=16000, replay_hands=129,
        training=False, slumbot=False, automatic_launch=False, download_files=list(cloud.ANALYTICS))
    if plan["expected_policy_sha256"] != cloud.inputs()["policy_sha256"]:
        raise ValueError("Source policy differs from historical P368")
    return plan


def validate_plan(plan):
    if any(plan.get(k) != v for k, v in fixed_contract().items()):
        raise ValueError("Offline audit contract changed")
    base.validate_plan(archive.original_plan(plan))
    archive.cloud.validate_destination(plan["source_uri"], plan["uri"])


def source_archive(repository, path):
    # Bundle both native implementations under separate paths.
    original = repository / "experiments/frozen" / cloud.ORIGINAL.removeprefix("hunl-p368-")
    with tempfile.TemporaryDirectory() as tmp:
        common = Path(tmp) / "common.tar.gz"
        archive.source_archive(repository, common)
        with tarfile.open(common) as src, tarfile.open(path, "w:gz") as dest:
            manifest = json.loads(src.extractfile(archive.SOURCE_MANIFEST_NAME).read())
            for member in src:
                if member.name != archive.SOURCE_MANIFEST_NAME:
                    dest.addfile(member, src.extractfile(member))
            def add(name, contents):
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(contents), 0o600
                dest.addfile(info, io.BytesIO(contents))
            for name, digest in cloud.FROZEN.items():
                target = "hunl_escher/_audit_original/" + name
                if target in manifest["files"]:
                    raise ValueError("Duplicate original backend")
                add(target, (original/name).read_bytes())
                manifest["files"][target] = digest
            add(archive.SOURCE_MANIFEST_NAME, json.dumps(manifest, sort_keys=True).encode())


def verify_source_archive(path):
    archive.verify_source_archive(path)
    with tarfile.open(path) as src:
        manifest = json.loads(src.extractfile(archive.SOURCE_MANIFEST_NAME).read())["files"]
        expected = dict(cloud.reference.FROZEN)
        expected.update({"_audit_original/"+k: v for k, v in cloud.FROZEN.items()})
        for name in ("cloud.py", "replay.py", "values.py", "history.py", "report.py", "inputs.json"):
            file = "full_stack_" + name
            expected[file] = base.digest(REPO/"hunl_escher"/file)
        # The two previously prepared audits predate the C4 Slumbot profile.
        # Keep their original predictor pin only for those exact archives.
        if base.digest(path) in {
            "a11dbe39ea9658f1d858fb3f96a138720e49ae33ace5d0c6c0ace7c089053b2e",
            "f559de22abf5f6fc56c42654ed387f4d8318a38fa95920abf179e7af76ade7e8",
        }:
            expected["range_dcfr_followup.py"] = "e28fe61aa7856370a9d6282aead92ee54e09dd13801dd6403b880aee6b05a895"
        else:
            expected["range_dcfr_followup.py"] = base.digest(REPO/"hunl_escher/range_dcfr_followup.py")
        if any(manifest.get("hunl_escher/"+k) != v for k, v in expected.items()):
            raise ValueError("Invalid audit source or predictor backend")


def submission_commands(directory, plan):
    common = base.submission_commands(directory, plan)
    copies = [["gcloud", "storage", "cp", "--if-generation-match=0", pin["uri"] + "#" + pin["generation"],
               plan["uri"] + "/inputs/audit/" + name] for name, pin in cloud.pins().items()]
    return common[:-1] + copies + common[-1:]


def match_script(plan, worker):
    runtime = base.bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log /workspace/batch-exit.json",
                              "timeout 45s gcloud storage cp /workspace/batch-exit.json")
    return ("set -Eeuo pipefail\n"
              'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
              'export FULL_STACK_STARTED="$(date +%s)"\numask 077\nexport OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1\n'
              f"timeout --signal=TERM --kill-after=15s {plan['task_max_seconds']-30}s "
              "/bin/bash -s <<'FULL_STACK_RUNTIME'\n" + runtime + "FULL_STACK_RUNTIME\n")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.full_stack_cloud", "--workspace", "/workspace/audit",
              "--source-uri", plan["source_uri"], "--output-uri", plan["uri"]]
    script = match_script(plan, worker)
    job = base.job_spec(script, plan["service_account"], boot_disk_gb=plan["disk_gb"],
        max_run_seconds=plan["task_max_seconds"], labels={"purpose": "hunl-p368-full-stack-audit"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(
        cpuMilli=plan["cpu_milli"], memoryMib=plan["memory_mib"])
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = plan["machine"]
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def build_bundle(output=DEFAULT_OUTPUT):
    plan = dict(fixed_contract(), source_sha256="0"*64)
    validate_plan(plan)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_archive(Path(__file__).resolve().parents[1], output / "source.tar.gz")
    verify_source_archive(output / "source.tar.gz")
    plan["source_sha256"] = base.digest(output / "source.tar.gz")
    job, script = make_job(plan)
    (output / "run.sh").write_text(script)
    (output / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    plan["job_sha256"] = base.digest(output / "job.json")
    plan["commands"] = submission_commands(output, plan)
    plan["plan_sha256"] = base.plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def validate_prepared(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "launch.json").read_text())
    validate_plan(plan)
    if plan.get("plan_sha256") != base.plan_digest(plan):
        raise ValueError("Prepared full-stack audit plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if base.digest(directory / name) != plan.get(key):
            raise ValueError("Prepared full-stack audit bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded full-stack audit configuration")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    archive.verify_bucket_location(plan)
    archive.verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate full-stack audit run")
    archive.verify_empty_prefix(plan)
    for command in submission_commands(directory, plan):
        subprocess.run(command, check=True, timeout=300)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    options.add_argument("--submit-prepared", type=Path)
    args = parser.parse_args()
    plan = submit_prepared(args.submit_prepared) if args.submit_prepared else build_bundle(args.output)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
