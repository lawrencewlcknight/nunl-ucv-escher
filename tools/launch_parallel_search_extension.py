#!/usr/bin/env python3
"""Prepare 2,272 additional hands; submit explicitly to reach 4,000 total hands."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import launch_parallel_search as original
from hunl_escher import parallel_search_extension as protocol
from hunl_escher import parallel_search_extension_cloud as cloud

DEFAULT_RUN_NAME = "hunl-p368-parallel-advanced-4000-20261216"
DEFAULT_PRIOR_RESULTS = Path(__file__).resolve().parents[1] / "outputs" / (protocol.PRIOR_RUN + "-results")
DESTINATION_FIELDS = ("project", "region", "service_account", "job_name", "uri", "source_sha256")


def fixed_contract():
    fields = original.fixed_contract()
    fields.update(experiment=protocol.EXPERIMENT, runtime_revision=1,
        evaluation_design=dict(cloud.EVALUATION_DESIGN), prior_run=protocol.PRIOR_RUN,
        prior_uri=protocol.PRIOR_URI, prior_files=protocol.PRIOR_FILES,
        prior_groups=protocol.PRIOR_GROUPS, new_groups=protocol.NEW_GROUPS,
        total_groups=protocol.TOTAL_GROUPS, total_hands=2 * protocol.TOTAL_GROUPS,
        extension_chosen_after_initial_results=True, confirmatory=False,
        reference_manifest_sha256=original.digest(cloud.REFERENCE_MANIFEST),
        task_budget_includes="bootstrap, prior verification, dependencies, policy download, compilation, new hands, aggregation and publication",
        download_files=list(cloud.DOWNLOAD_FILES))
    return fields


def original_plan(plan):
    return dict(original.fixed_contract(), **{key: plan[key] for key in DESTINATION_FIELDS})


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Prepared extension differs from the fixed 4000-hand protocol")
    original.validate_plan(original_plan(plan))
    cloud.validate_destination(plan["source_uri"], plan["uri"])


def make_job(plan):
    validate_plan(plan)
    job, script = original.make_job(original_plan(plan))
    previous = "hunl_escher.parallel_search_cloud"
    if script.count(previous) != 1:
        raise ValueError("Original bounded worker command changed unexpectedly")
    script = script.replace(previous, "hunl_escher.parallel_search_extension_cloud")
    job["taskGroups"][0]["taskSpec"]["runnables"][0]["container"]["commands"] = ["-c", script]
    job["labels"]["purpose"] = "hunl-p368-parallel-extension"
    return job, script


def verify_source_archive(path):
    reference = json.loads(cloud.REFERENCE_MANIFEST.read_text())
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)) or any(not m.isfile() for m in members):
            raise ValueError("Source archive must contain unique regular files")
        for name, expected in reference["files"].items():
            if name not in names or hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected:
                raise ValueError("Archived original agent/runtime source changed: " + name)
        manifest_name = "hunl_escher/parallel_search_extension_reference.json"
        if archive.extractfile(manifest_name).read() != cloud.REFERENCE_MANIFEST.read_bytes():
            raise ValueError("Archived reference manifest changed")


def submission_commands(directory, plan):
    commands = original.submission_commands(directory, plan)
    prior = [["gcloud", "storage", "cp", "--if-generation-match=0",
        protocol.PRIOR_URI + "/" + name + "#" + record["generation"],
        plan["uri"] + "/prior_inputs/" + name] for name, record in protocol.PRIOR_FILES.items()]
    return commands[:-1] + prior + commands[-1:]


def build_bundle(output, *, run_name=DEFAULT_RUN_NAME, prior_results=DEFAULT_PRIOR_RESULTS):
    protocol.verify_prior_files(prior_results)
    cloud.verify_runtime_sources()
    plan = dict(fixed_contract(), project=original.DEFAULT_PROJECT, region=original.DEFAULT_REGION,
        service_account=original.DEFAULT_SERVICE_ACCOUNT, job_name=run_name,
        uri=original.DEFAULT_BUCKET + "/" + run_name, source_sha256="0" * 64,
        interpretation="Add 1136 fresh duplicate pairs (IDs 864–1999) to the verified 864 prior pairs. All 4000 hands form the pooled study. Also report new-only results. Both agents, policy and 60-second allowances are unchanged. The extension was selected after inspection of the first results, so pooled inference remains exploratory; no significance-based stopping or automatic further extension.",
        runtime_rationale="Same c4-standard-48, three matches and 16 native threads each. Observed prior throughput predicts about 8.8 hours of additional play; 12h inclusive cap with 900s publication reserve. Provisioning is additional.",
        cleanup="Batch releases resources. Original run is read-only. No retries, restart, pilot, training, external benchmark or chat automation.")
    validate_plan(plan)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    original.source_archive(Path(__file__).resolve().parents[1], output / "source.tar.gz")
    verify_source_archive(output / "source.tar.gz")
    plan["source_sha256"] = original.digest(output / "source.tar.gz")
    job, script = make_job(plan)
    (output / "run.sh").write_text(script)
    (output / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    plan["job_sha256"] = original.digest(output / "job.json")
    plan["commands"] = submission_commands(output, plan)
    plan["plan_sha256"] = original.plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def validate_prepared(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "launch.json").read_text())
    validate_plan(plan)
    if plan.get("plan_sha256") != original.plan_digest(plan):
        raise ValueError("Prepared extension plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if original.digest(directory / name) != plan.get(key):
            raise ValueError("Prepared extension bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from bounded extension configuration")
    return plan


def verify_remote_prior():
    for name, record in protocol.PRIOR_FILES.items():
        result = subprocess.run(["gcloud", "storage", "cat",
            protocol.PRIOR_URI + "/" + name + "#" + record["generation"]],
            check=True, capture_output=True, timeout=120)
        if len(result.stdout) != record["bytes"] or hashlib.sha256(result.stdout).hexdigest() != record["sha256"]:
            raise ValueError("Remote prior analytics differ from pinned completed run: " + name)


def submit_prepared(directory):
    plan = validate_prepared(directory)
    original.verify_remote_manifest(plan)
    verify_remote_prior()
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate extension")
    original.verify_empty_prefix(plan)
    for command in submission_commands(directory, plan):
        subprocess.run(command, check=True, timeout=300)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--prior-results", type=Path, default=DEFAULT_PRIOR_RESULTS)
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
        if not args["output"]:
            parser.error("Preparing requires --output")
        plan = build_bundle(**args)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
