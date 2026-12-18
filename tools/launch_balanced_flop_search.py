#!/usr/bin/env python3
"""Prepare a fresh 1,000-hand P368 balanced-flop comparison; submit only explicitly."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import shlex
import sys
import tarfile

import launch_parallel_search as original
from hunl_escher import balanced_flop_cloud as cloud

DEFAULT_RUN_NAME = "hunl-p368-balanced-flop-search-20261218-r2"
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
    fields.update(experiment=cloud.EXPERIMENT, runtime_revision=2,
        project=original.DEFAULT_PROJECT, region=original.DEFAULT_REGION,
        service_account=original.DEFAULT_SERVICE_ACCOUNT,
        evaluation_design=dict(cloud.EVALUATION_DESIGN),
        configurations=cloud.policy_configurations(), fresh_groups=500, total_hands=1000,
        machine="c4-standard-24", cpu_milli=24000, memory_mib=84000,
        workers=2, native_threads_per_worker=12, task_max_seconds=cloud.TASK_MAX_SECONDS,
        preflight_max_seconds=cloud.PREFLIGHT_MAX_SECONDS,
        candidate_policy="BalancedFlopSearchPolicy", control_policy="ParallelSearchPolicy",
        historical_results_pooled=False, pilot_groups=0, exploratory=True,
        common_late_iteration_ceiling=cloud.COMMON_LATE_ITERATIONS,
        previous_parallel_late_iteration_ceiling=65536,
        common_ceiling_rationale="Both arms receive 1048576 rounds to avoid the old 65536 ceiling limiting fast native river decisions; the remaining late-street search settings are identical between arms.",
        protected_output_uris=list(cloud.PROTECTED_OUTPUT_URIS),
        native_verification_required=["parallel", "flop", "balanced_rollouts"],
        preflight_pass_required=True, quality_gate_failure_starts_no_play=True,
        runtime_estimate_hours=None, provisioning_and_queue_time_additional=True,
        automatic_launch=False, automatic_extension=False, automatic_monitor=False,
        download_files=list(cloud.DOWNLOAD_FILES))
    return fields


def original_plan(plan):
    return dict(original.fixed_contract(), **{key: plan[key] for key in DESTINATION_FIELDS})


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Prepared plan differs from the pinned fresh 1000-hand balanced-flop experiment")
    original.validate_plan(original_plan(plan))
    cloud.validate_destination(plan["source_uri"], plan["uri"])
    if plan["uri"] != original.DEFAULT_BUCKET + "/" + plan["job_name"]:
        raise ValueError("Flop output must use the fixed Praxis experiment bucket")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.balanced_flop_cloud",
        "--workspace", "/workspace/balanced-flop-search", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"], "--workers", "2", "--threads", "12",
        "--task-max-seconds", str(cloud.TASK_MAX_SECONDS)]
    runtime = original.bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${BALANCED_FLOP_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$BALANCED_FLOP_WORKER_PID\" 2>/dev/null; "
        "wait \"$BALANCED_FLOP_WORKER_PID\"; fi; exit 143' TERM")
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nBALANCED_FLOP_WORKER_PID=$!\nwait "$BALANCED_FLOP_WORKER_PID"\n')
    script = ('set -Eeuo pipefail\n'
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export BALANCED_FLOP_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        "timeout --signal=TERM --kill-after=15s 64785s /bin/bash -s <<'HUNL_BALANCED_FLOP_RUNTIME'\n"
        + runtime + "HUNL_BALANCED_FLOP_RUNTIME\n")
    job = original.job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=cloud.TASK_MAX_SECONDS, labels={"purpose": "hunl-p368-balanced-flop"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=24000, memoryMib=84000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-24"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def verify_source_archive(path):
    required = {
        "hunl_escher/balanced_flop_search.py", "hunl_escher/balanced_flop_rollouts.py",
        "hunl_escher/balanced_flop_buckets.py", "hunl_escher/balanced_flop_admission.py",
        "hunl_escher/balanced_flop_preflight.py", "hunl_escher/balanced_flop_validation.py",
        "hunl_escher/balanced_flop_evaluate.py", "hunl_escher/balanced_flop_cloud.py",
        "hunl_escher/flop_search.py", "hunl_escher/flop_solver.py",
        "hunl_escher/flop_rollouts.py",
        "hunl_escher/flop_kernel.cpp", "hunl_escher/flop_search_preflight.py",
        "hunl_escher/flop_search_evaluate.py", "hunl_escher/flop_search_cloud.py",
        "hunl_escher/throughput_search_evaluate.py",
        "hunl_escher/parallel_search.py", "hunl_escher/parallel_range_search.py",
        "hunl_escher/parallel_kernel.cpp",
    }
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)) or any(not member.isfile() for member in members):
            raise ValueError("Source archive must contain unique regular files")
        if not required.issubset(names):
            raise ValueError("Source archive is missing balanced-flop experiment modules")


def submission_commands(directory, plan):
    return original.submission_commands(directory, plan)


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name,
        uri=original.DEFAULT_BUCKET + "/" + run_name, source_sha256="0" * 64,
        interpretation="Fresh exploratory comparison of 500 duplicate pairs (1000 hands), seed 20261220, with no pilot or historical pooling. BalancedFlopSearchPolicy adds parallel bilateral rollout search, revised private-hand buckets and stricter admission on the flop; ParallelSearchPolicy retains P368 on the flop. Both use identical compiled turn/river search, frozen P368, and 60-second decisions. Both late round ceilings increase from 65536 to 1048576. Candidate decisions spend extra compute on the flop. Partial time-censored samples are descriptive.",
        runtime_rationale="One c4-standard-24 runs two matches, each with 12 native solver threads and one Torch/BLAS thread. No completion-time or parallel-speedup estimate is claimed before measurement on the target hardware; provisioning and queue time are additional. The 18-hour task cap includes setup, compilation, a bounded 15-minute preflight, evaluation and the final 900-second publication reserve. No guarantee all 1000 hands complete.",
        cleanup="Batch releases worker resources after its sole task. No retries, automatic launch, extension, chat monitor, training or external benchmark. Prior runs are read-only.")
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
        raise ValueError("Prepared flop plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared flop bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded flop configuration")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate flop run")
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
