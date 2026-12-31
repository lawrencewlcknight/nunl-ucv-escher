#!/usr/bin/env python3
"""Prepare locally by default. --start submits training, waits, then submits a qualified match."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import time

import launch_range_dcfr_search as common
from hunl_escher import range_v3_cloud as train
from hunl_escher import range_v3_profile as profile

base, archive, v2 = common.base, common.archive, common.live_v2
ROOT = Path(__file__).resolve().parents[1]


def contract(pin=None):
    plan = common.fixed_contract(v2.GENERAL)
    name = profile.MATCH if pin else profile.TRAIN
    plan.update(job_name=name, experiment=name, uri=v2.v1.ROOT+name, runtime_revision=4)
    if pin:
        record = profile.model_pin(pin)
        plan.update(study=profile.PROFILE, model_pin=pin,
                    evaluation_design=profile.match_design(plan["evaluation_design"], record))
        plan["reference_inputs"]["v3.npz"] = record
    else:
        for field in ("hand_assignment", "budget_unit", "benchmark_max_seconds",
                      "private_slumbot_session", "setup_max_seconds"):
            plan.pop(field)
        plan.update(study="range-v3-train", training=True, slumbot=False, total_hands=0,
            task_max_seconds=train.HOURS*3600, publication_interval_seconds=None,
            publication_frequency="128 records and stage boundaries", evaluation_design=train.design(),
            task_budget_includes="Setup, target generation, fitting, validation and publication",
            download_files=list(train.ANALYTICS))
    return plan


def make_job(plan):
    module = "sweep_slumbot_cloud" if plan["slumbot"] else "range_v3_cloud"
    worker = ["python", "-m", "hunl_escher."+module, "--workspace", "/workspace/v3",
              "--source-uri", plan["source_uri"], "--output-uri", plan["uri"]]
    if plan["slumbot"]:
        worker = ["env", "HUNL_RANGE_DCFR_SLUMBOT="+profile.PROFILE,
                  "HUNL_V3_MODEL_PIN="+plan["model_pin"], *worker, "--variant", "range_dcfr",
                  "--workers", "4", "--threads", "12", "--task-max-seconds", str(plan["task_max_seconds"])]
        script = common.benchmark_script(plan, worker, upload_log=False)
    else:
        script = common.match_script(plan, worker)
    job = base.job_spec(script, plan["service_account"], boot_disk_gb=plan["disk_gb"],
                        max_run_seconds=plan["task_max_seconds"], labels={"purpose": plan["study"]})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(
        cpuMilli=plan["cpu_milli"], memoryMib=plan["memory_mib"])
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = plan["machine"]
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/"+plan["region"]]}
    return job, script


def committed_archive(path):
    """Do not upload unrelated uncommitted edits, API files or local outputs."""
    with tempfile.TemporaryDirectory() as tmp:
        # On macOS /var/folders is an alias of /private/var/folders.
        tmp = Path(tmp).resolve()
        target = tmp/"head.tar"
        subprocess.run(["git", "archive", "-o", str(target), "HEAD", "pyproject.toml",
            "README.md", "hunl_escher", "unbiased_escher", "adaptive_escher", "vr_deep_cfr"],
            check=True, cwd=ROOT)
        with tarfile.open(target) as bundle:
            for member in bundle:
                if not member.isfile():
                    continue
                dest = tmp/member.name
                if tmp not in dest.resolve().parents:
                    raise ValueError("Unsafe source path")
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(bundle.extractfile(member).read())
        archive.source_archive(tmp, path)


def verify(path):
    common.verify_archive(path, v2.GENERAL)
    with tarfile.open(path) as bundle:
        for part in ("cloud", "study", "model", "policy", "profile"):
            bundle.getmember("hunl_escher/range_v3_"+part+".py")


def expected(directory, pin=None, *, destination=None):
    source = directory/"source.tar.gz"
    verify(source)
    plan = dict(contract(pin), source_sha256=base.digest(source))
    job, script = make_job(plan)
    plan["commands"] = common.submission_commands(destination or directory, plan)
    plan["plan_sha256"] = base.plan_digest(plan)
    return plan, job, script


def prepare(root, pin=None):
    directory = (Path(root)/("cloud-"+(profile.MATCH if pin else profile.TRAIN))).resolve()
    source = directory/"source.tar.gz"
    original = directory.parent/("cloud-"+profile.TRAIN)/"source.tar.gz"
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        # Leave no half-built launch directory if local preparation fails.
        with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
            bundle = Path(tmp)/"prepared"
            bundle.mkdir()
            if pin:
                shutil.copyfile(original, bundle/source.name)
            else:
                committed_archive(bundle/source.name)
            plan, job, script = expected(bundle, pin, destination=directory)
            (bundle/"run.sh").write_text(script)
            (bundle/"job.json").write_text(json.dumps(job, indent=2)+"\n")
            (bundle/"launch.json").write_text(json.dumps(plan, indent=2)+"\n")
            bundle.rename(directory)
    plan, job, script = expected(directory, pin)
    if (json.loads((directory/"launch.json").read_text()) != plan
            or json.loads((directory/"job.json").read_text()) != job
            or (directory/"run.sh").read_text() != script
            or (pin and base.digest(original) != plan["source_sha256"])):
        raise ValueError("Prepared v3 contract, archived source or job changed")
    return plan


def remote(*args):
    raw = subprocess.run(["gcloud", *args], check=True, capture_output=True, text=True, timeout=120)
    return json.loads(raw.stdout)


def state(plan):
    jobs = remote("batch", "jobs", "list", "--project", plan["project"],
                  "--location", plan["region"], "--format=json")
    for row in jobs:
        if row["name"].split("/")[-1] == plan["job_name"]:
            if remote("storage", "cat", plan["uri"]+"/launch.json") != plan:
                raise ValueError("Existing Batch job has a different launch contract")
            return row["status"]["state"]
    return None


def start(plan):
    existing = state(plan)
    if existing:
        if existing not in ("QUEUED", "SCHEDULED", "RUNNING", "SUCCEEDED"):
            raise RuntimeError(f"{plan['job_name']} is {existing}. Automatic retries disabled.")
        print(plan["job_name"], existing, flush=True)
        return existing
    common.check_submission(plan)
    for command in plan["commands"]:
        subprocess.run(command, check=True, timeout=300)
    print("Submitted", plan["job_name"], flush=True)
    return "SUBMITTED"


def wait(plan, current):
    while current != "SUCCEEDED":
        if current not in ("SUBMITTED", "QUEUED", "SCHEDULED", "RUNNING"):
            raise RuntimeError(f"Training {current}. No Slumbot submission.")
        time.sleep(180)
        try:
            row = remote("batch", "jobs", "describe", plan["job_name"], "--project",
                         plan["project"], "--location", plan["region"], "--format=json")
        except (subprocess.SubprocessError, json.JSONDecodeError):
            print("Training state unavailable. Retrying the read in three minutes.", flush=True)
            continue
        new = row["status"]["state"]
        if new != current:
            print(plan["job_name"], new, flush=True)
        current = new


def qualified_pin(plan):
    report = remote("storage", "cat", plan["uri"]+"/report.json")
    n = report.get("selected_checkpoint")
    result = report.get("test", {})
    if (report.get("experiment") != profile.TRAIN or report.get("status") != "QUALIFIED"
            or report.get("passed") is not True or report.get("workers_stopped") is not True
            or report.get("full_targets") != train.FULL or report.get("style_targets") != train.CHEAP
            or report.get("heldout_targets") != len(train.TUNE)+len(train.TEST)
            or report.get("teachers") != train.design()["full_search_teachers"]
            or report.get("strata") != train.design()["training_strata"]
            or report.get("checkpoints") != list(profile.CHECKPOINTS) or n not in profile.CHECKPOINTS
            or result.get("positions") != len(train.TEST) or not result.get("coverage", 0) > 0
            or not 0 <= result["v3_js"] <= result["general_js"]):
        raise ValueError("Training incomplete or v3 failed validation. No live submission.")
    record = report["artifacts"][f"v3-{n}.npz"]
    obj = remote("storage", "objects", "describe", plan["uri"]+f"/artifacts/v3-{n}.npz", "--format=json")
    if record != report["model"] or int(obj["size"]) != record["size"]:
        raise ValueError("Published v3 model does not match the training report")
    return f"{n}:{obj['generation']}:{record['size']}:{record['sha256']}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--start", action="store_true", help="Submit or reattach, then launch after validation")
    group.add_argument("--train-only", action="store_true", help="Submit training and exit")
    args = parser.parse_args()
    root = ROOT/"outputs"
    plan = prepare(root)
    print(plan["job_name"], plan["machine"], plan["uri"], flush=True)
    if not (args.start or args.train_only):
        print("Prepared locally. No cloud changes.")
        return
    current = start(plan)
    if args.start:
        wait(plan, current)
        start(prepare(root, qualified_pin(plan)))


if __name__ == "__main__":
    main()
