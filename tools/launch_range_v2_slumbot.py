#!/usr/bin/env python3
"""Prepare both 8,000-hand Slumbot matches. Only --submit starts Google Batch."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import tarfile
import time

import launch_range_dcfr_search as launch
from launch_range_v2_recovery import submitted
from hunl_escher import range_v2_slumbot as cfg


def bundles(root):
    """Freeze both jobs before the first deal, and reuse unchanged local plans."""
    jobs = []
    manifests = []
    for study in (cfg.GENERAL, cfg.SPECIALIST):
        directory = root / ("cloud-" + cfg.RUNS[study])
        plan = (launch.validate_prepared(directory) if directory.exists()
                else launch.build_bundle(directory, study=study))
        if plan["study"] != study:
            raise ValueError(f"Unexpected plan in {directory}")
        with tarfile.open(directory / "source.tar.gz") as bundle:
            manifests.append(bundle.extractfile(launch.archive.SOURCE_MANIFEST_NAME).read())
        jobs.append((directory, plan))
    if manifests[0] != manifests[1]:
        raise ValueError("Both Slumbot matches must use identical runtime source files")
    return jobs


def wait_for_general(plan):
    """Wait locally, spending no Batch resources on the second job while idle."""
    end = time.monotonic() + 48 * 3600
    previous = None
    while True:
        state = subprocess.run(["gcloud", "batch", "jobs", "describe", plan["job_name"],
            "--project", plan["project"], "--location", plan["region"], "--format=value(status.state)"],
            check=True, capture_output=True, text=True, timeout=120).stdout.strip()
        if state == "SUCCEEDED":
            break
        if state not in {"QUEUED", "SCHEDULED", "RUNNING"}:
            raise RuntimeError(f"General match state {state!r}. Specialist submission stopped.")
        if time.monotonic() >= end:
            raise TimeoutError("Local wait expired. Repeat --submit to reattach.")
        if state != previous:
            print("General match", state, "Waiting locally for completion.", flush=True)
            previous = state
        time.sleep(300)
    result = subprocess.run(["gcloud", "storage", "cat", plan["uri"] + "/benchmark/report.json"],
                            capture_output=True, check=True, timeout=120)
    report = json.loads(result.stdout)
    if (report.get("status") not in {"COMPLETE", "COMPLETE_WITH_DISCARDS"}
            or report.get("experiment") != plan["job_name"]
            or report.get("completed_confirmation_hands") != cfg.HANDS
            or report.get("workers_stopped") is not True):
        raise RuntimeError("Unverified general match. Specialist submission stopped.")


def submit(jobs):
    for directory, plan in jobs:
        if launch.validate_prepared(directory) != plan:
            raise ValueError("Local match bundle changed while waiting")
        state = submitted(plan)
        if state is None:
            launch.submit_prepared(directory)
            state = "submitted"
        print(plan["job_name"], state, flush=True)
        if plan["study"] == cfg.GENERAL:
            wait_for_general(plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true",
                        help="Start or reattach to the general match, wait locally, then start the specialist")
    args = parser.parse_args()
    jobs = bundles(Path("outputs"))
    for directory, plan in jobs:
        print("Validated", plan["job_name"], "in", directory, flush=True)
    if args.submit:
        submit(jobs)
    else:
        print("Prepared locally. Use --submit to launch both in sequence.")


if __name__ == "__main__":
    main()
