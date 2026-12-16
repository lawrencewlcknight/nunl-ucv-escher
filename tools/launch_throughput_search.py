#!/usr/bin/env python3
"""Prepare a fresh 2,000-hand P368 throughput comparison; submit only explicitly."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import launch_parallel_search as original
from hunl_escher import throughput_search_cloud as cloud

DEFAULT_RUN_NAME = "hunl-p368-throughput-search-20261216"
DEFAULT_OUTPUT = Path("outputs") / ("cloud-" + DEFAULT_RUN_NAME)
DESTINATION_FIELDS = ("project", "region", "service_account", "job_name", "uri", "source_sha256")
SOURCE_OBJECTS = original.SOURCE_OBJECTS
digest = original.digest
plan_digest = original.plan_digest
source_archive = original.source_archive
verify_remote_manifest = original.verify_remote_manifest
verify_empty_prefix = original.verify_empty_prefix


def fixed_contract():
    fields = original.fixed_contract()
    fields.update(experiment=cloud.EXPERIMENT, runtime_revision=1,
        project=original.DEFAULT_PROJECT, region=original.DEFAULT_REGION,
        service_account=original.DEFAULT_SERVICE_ACCOUNT,
        evaluation_design=dict(cloud.EVALUATION_DESIGN),
        configurations=cloud.policy_configurations(), fresh_groups=1000, total_hands=2000,
        candidate_policy="ThroughputSearchPolicy", control_policy="ParallelSearchPolicy",
        historical_results_pooled=False, pilot_groups=0, exploratory=True,
        common_late_iteration_ceiling=cloud.COMMON_LATE_ITERATIONS,
        previous_parallel_late_iteration_ceiling=65536,
        common_ceiling_rationale="Both arms receive 1048576 rounds to avoid the old 65536 ceiling limiting fast native river decisions; every other search setting is identical.",
        protected_output_uris=list(cloud.PROTECTED_OUTPUT_URIS),
        native_verification_required=["parallel", "throughput"],
        runtime_estimate_hours=[9, 11], provisioning_and_queue_time_additional=True,
        automatic_launch=False, automatic_extension=False, automatic_monitor=False,
        download_files=list(cloud.DOWNLOAD_FILES))
    return fields


def original_plan(plan):
    return dict(original.fixed_contract(), **{key: plan[key] for key in DESTINATION_FIELDS})


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Prepared plan differs from the pinned fresh 2000-hand throughput experiment")
    original.validate_plan(original_plan(plan))
    cloud.validate_destination(plan["source_uri"], plan["uri"])
    if plan["uri"] != original.DEFAULT_BUCKET + "/" + plan["job_name"]:
        raise ValueError("Throughput output must use the fixed Praxis experiment bucket")


def make_job(plan):
    validate_plan(plan)
    job, script = original.make_job(original_plan(plan))
    previous = "hunl_escher.parallel_search_cloud"
    if script.count(previous) != 1:
        raise ValueError("Original bounded worker command changed unexpectedly")
    script = script.replace(previous, "hunl_escher.throughput_search_cloud")
    script = script.replace("/workspace/parallel-search", "/workspace/throughput-search")
    script = script.replace("PARALLEL_SEARCH", "THROUGHPUT_SEARCH")
    job["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["commands"] = ["-c", script]
    job["labels"]["purpose"] = "hunl-p368-throughput-search"
    return job, script


def verify_source_archive(path):
    required = {
        "hunl_escher/throughput_search.py", "hunl_escher/throughput_range_search.py",
        "hunl_escher/throughput_search_evaluate.py", "hunl_escher/throughput_search_cloud.py",
        "hunl_escher/parallel_search.py", "hunl_escher/parallel_range_search.py",
        "hunl_escher/throughput_kernel.cpp", "hunl_escher/parallel_kernel.cpp",
    }
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)) or any(not member.isfile() for member in members):
            raise ValueError("Source archive must contain unique regular files")
        if not required.issubset(names):
            raise ValueError("Source archive is missing throughput experiment modules")


def submission_commands(directory, plan):
    return original.submission_commands(directory, plan)


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name,
        uri=original.DEFAULT_BUCKET + "/" + run_name, source_sha256="0" * 64,
        interpretation="Fresh exploratory comparison of 1000 duplicate pairs (2000 hands), seed 20261217, with no pilot or historical pooling. ThroughputSearchPolicy and ParallelSearchPolicy use frozen P368, identical search settings and 60-second decisions. The common round ceiling is raised from 65536 to 1048576. The candidate changes native execution efficiency only. Faster computation does not establish stronger play; partial time-censored results are descriptive.",
        runtime_rationale="One c4-standard-48 runs three matches, each with up to 16 native solver threads and one Torch/BLAS thread. Provisional estimate 9–11 hours plus provisioning/queue time; no speedup or completion guarantee. The 12-hour cap includes setup, dual-backend verification, evaluation and the final 900-second publication reserve.",
        cleanup="Batch releases worker resources after its sole task. No task retries, automatic launch, extension, chat monitor, training or external benchmark. Prior runs are read-only.")
    validate_plan(plan)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_archive(Path(__file__).resolve().parents[1], output / "source.tar.gz")
    verify_source_archive(output / "source.tar.gz")
    plan["source_sha256"] = digest(output / "source.tar.gz")
    job, script = make_job(plan)
    (output / "run.sh").write_text(script)
    (output / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    plan["job_sha256"] = digest(output / "job.json")
    plan["commands"] = submission_commands(output, plan)
    plan["plan_sha256"] = plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def validate_prepared(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "launch.json").read_text())
    validate_plan(plan)
    if plan.get("plan_sha256") != plan_digest(plan):
        raise ValueError("Prepared throughput plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared throughput bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded throughput configuration")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate throughput run")
    verify_empty_prefix(plan)
    for command in submission_commands(directory, plan):
        subprocess.run(command, check=True, timeout=300)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--submit-prepared", type=Path)
    args = vars(parser.parse_args(argv))
    prepared = args.pop("submit_prepared")
    if prepared:
        supplied = {token.split("=", 1)[0] for token in (sys.argv[1:] if argv is None else argv) if token.startswith("--")}
        if supplied != {"--submit-prepared"}:
            parser.error("--submit-prepared cannot be combined with preparation options")
        plan = submit_prepared(prepared)
    else:
        args["output"] = args["output"] or Path("outputs") / ("cloud-" + args["run_name"])
        plan = build_bundle(**args)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
