#!/usr/bin/env python3
"""Prepare all three bundles locally. Only --submit starts paid Google Batch work."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess

import launch_range_dcfr_search as launch

ROOT = Path("outputs") / ("cloud-" + launch.recovery.RUN)
STUDIES = ("v2-recovery", "multi-range", "continual")


def bundles(root):
    """Never replace a local bundle or rebind an existing child to a different parent."""
    result = []
    binding = None
    for study in STUDIES:
        directory = root/study
        plan = (launch.validate_prepared(directory) if directory.exists()
                else launch.build_bundle(directory, study=study, recovered_v2=binding))
        if plan["study"] != study or plan.get("recovered_v2") != binding:
            raise ValueError(f"Unexpected bundle or recovery dependency in {directory}")
        if binding is None:
            binding = [plan["plan_sha256"], plan["source_sha256"]]
        result.append((directory, plan))
    return result


def submitted(plan):
    """Reattach only to the exact submission. Never retry a failed Batch task."""
    raw = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
                          "--location", plan["region"], "--format=json"],
                         capture_output=True, check=True, timeout=120).stdout
    for job in json.loads(raw):
        if job["name"].rsplit("/", 1)[-1] != plan["job_name"]:
            continue
        remote = subprocess.run(["gcloud", "storage", "cat", plan["uri"] + "/launch.json"],
                                capture_output=True, check=True, timeout=120).stdout
        if json.loads(remote) != plan:
            raise ValueError(f"Conflicting remote plan for {plan['job_name']}")
        state = job["status"]["state"]
        if state not in {"QUEUED", "SCHEDULED", "RUNNING", "SUCCEEDED"}:
            raise RuntimeError(f"{plan['job_name']} is {state}. No automatic retries.")
        return state
    return None


def submit(jobs):
    for directory, plan in jobs:
        if launch.validate_prepared(directory) != plan:
            raise ValueError("Local bundle changed during recovery")
        state = submitted(plan)
        if state is None:
            launch.submit_prepared(directory, wait_for_v2=plan["study"] != "v2-recovery")
            state = "submitted"
        print(plan["job_name"], state, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true",
                        help="Submit or reattach to recovery, then submit both studies after verified success")
    args = parser.parse_args()
    jobs = bundles(ROOT)
    for directory, plan in jobs:
        print("Validated", plan["job_name"], "in", directory, flush=True)
    if args.submit:
        submit(jobs)
    else:
        print("Local preparation only. Use --submit to launch.")


if __name__ == "__main__":
    main()
