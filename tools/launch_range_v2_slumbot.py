#!/usr/bin/env python3
"""Prepare the original or final pair of private v2 Slumbot matches. Only --submit starts Google Batch."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tarfile

import launch_range_dcfr_search as launch
from launch_range_v2_recovery import submitted
from hunl_escher import range_v2_slumbot as cfg


def bundles(root, *, final=False):
    """Freeze both jobs before the first deal, and reuse unchanged local plans."""
    jobs = []
    manifests = []
    for study in (cfg.FINAL_PAIR if final else cfg.ORIGINAL_PAIR):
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


def stage(plan):
    for command in plan["commands"][:-1]:
        subprocess.run(command, check=True, timeout=300)


def start(plan):
    subprocess.run(plan["commands"][-1], check=True, timeout=300)
    print(plan["job_name"], "submitted", flush=True)


def submit(jobs):
    """Check both plans and stage all inputs before issuing concurrent Batch requests."""
    if tuple(plan["study"] for _, plan in jobs) not in (cfg.ORIGINAL_PAIR, cfg.FINAL_PAIR):
        raise ValueError("Expected the general and specialist pair")
    pending = []
    verified_peer = None
    for directory, plan in jobs:
        if launch.validate_prepared(directory) != plan:
            raise ValueError("Local match bundle changed")
        state = submitted(plan)  # Reattach only after checking the exact remote launch.json.
        if state is None:
            pending.append(plan)
        else:
            verified_peer = plan["job_name"]
            print(verified_peer, state, flush=True)
    for plan in pending:
        launch.check_submission(plan, verified_peer=verified_peer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(stage, pending))
        list(pool.map(start, pending))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-4k", action="store_true",
                        help="Add 4,000 settled hands per agent to the verified 16,000 each")
    parser.add_argument("--submit", action="store_true",
                        help="Submit both matches concurrently or reconnect to existing jobs")
    args = parser.parse_args()
    jobs = bundles(Path("outputs"), final=args.final_4k)
    for directory, plan in jobs:
        print("Validated", plan["job_name"], "in", directory, flush=True)
    if args.submit:
        submit(jobs)
    else:
        print("Prepared locally. Use --submit to launch both concurrently.")


if __name__ == "__main__":
    main()
