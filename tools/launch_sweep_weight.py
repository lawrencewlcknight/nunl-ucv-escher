#!/usr/bin/env python3
"""Prepare the P368 sweep-count/mixture diagnostic; submit explicitly."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

import launch_parallel_search as original
from hunl_escher import sweep_weight_cloud as cloud

DEFAULT_RUN_NAME = "hunl-p368-sweep-weight-20261218"
DEFAULT_OUTPUT = Path("outputs") / ("cloud-" + DEFAULT_RUN_NAME)
DESTINATION_FIELDS = ("project", "region", "service_account", "job_name", "uri", "source_sha256")
SOURCE_OBJECTS = original.SOURCE_OBJECTS
digest = original.digest
plan_digest = original.plan_digest
source_archive = original.source_archive
verify_remote_manifest = original.verify_remote_manifest
verify_empty_prefix = original.verify_empty_prefix
REQUIRED_SOURCE_FILES = {
    "hunl_escher/sweep_weight_evaluate.py", "hunl_escher/sweep_weight_cloud.py",
    "hunl_escher/sweep_weight_analysis.py", "hunl_escher/sweep_weight_rollouts.py",
    "hunl_escher/combined_range_search.py", "hunl_escher/combined_kernel.cpp",
    "hunl_escher/parallel_range_search.py", "hunl_escher/parallel_kernel.cpp",
    "hunl_escher/throughput_range_search.py", "hunl_escher/throughput_kernel.cpp",
    "hunl_escher/combined_affinity.py",
}


def fixed_contract():
    fields = original.fixed_contract()
    for name in ("decision_soft_limit_seconds", "decision_watchdog_seconds", "configurations"):
        fields.pop(name, None)
    fields.update(experiment=cloud.EXPERIMENT, runtime_revision=1,
        project=original.DEFAULT_PROJECT, region=original.DEFAULT_REGION,
        service_account=original.DEFAULT_SERVICE_ACCOUNT,
        evaluation_design=dict(cloud.DIAGNOSTIC_DESIGN),
        machine="c4-standard-24", cpu_milli=24000, memory_mib=84000,
        workers=2, native_threads_per_worker=12,
        task_max_seconds=cloud.TASK_MAX_SECONDS, setup_max_seconds=cloud.SETUP_MAX_SECONDS,
        diagnostic_max_seconds=cloud.DIAGNOSTIC_MAX_SECONDS,
        finalization_reserve_seconds=cloud.FINALIZATION_RESERVE_SECONDS,
        task_budget_includes="up to 3.5h bootstrap/download, up to 12h diagnostic including backend verification, and 30min shutdown/summary/publication reserve",
        sampling_unit="fixed turn position", live_agent_benchmark=False,
        fixed_work_solver_budgets=True, fixed_mixtures_independent_of_sweep_count=True,
        historical_results_pooled=False, pilot_hands=0,
        protected_output_uris=list(cloud.PROTECTED_OUTPUT_URIS),
        native_verification_required=True, verified_worker_shutdown_required=True,
        automatic_launch=False, automatic_extension=False, automatic_monitor=False,
        download_files=list(cloud.DOWNLOAD_FILES))
    return fields


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Prepared plan differs from the pinned sweep-count/mixture diagnostic")
    original.validate_plan(dict(original.fixed_contract(),
        **{key: plan[key] for key in DESTINATION_FIELDS}))
    cloud.validate_destination(plan["source_uri"], plan["uri"])
    if plan["uri"] != original.DEFAULT_BUCKET + "/" + plan["job_name"]:
        raise ValueError("Diagnostic output must use the fixed Praxis experiment bucket")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.sweep_weight_cloud",
        "--workspace", "/workspace/sweep-weight", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"], "--task-max-seconds", str(cloud.TASK_MAX_SECONDS)]
    runtime = original.bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${SWEEP_WEIGHT_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$SWEEP_WEIGHT_WORKER_PID\" 2>/dev/null; "
        "wait \"$SWEEP_WEIGHT_WORKER_PID\"; fi; exit 143' TERM")
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nSWEEP_WEIGHT_WORKER_PID=$!\nwait "$SWEEP_WEIGHT_WORKER_PID"\n')
    script = ('set -Eeuo pipefail\n'
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export SWEEP_WEIGHT_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        "timeout --signal=TERM --kill-after=15s 57585s /bin/bash -s <<'HUNL_SWEEP_WEIGHT_RUNTIME'\n"
        + runtime + "HUNL_SWEEP_WEIGHT_RUNTIME\n")
    job = original.job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=cloud.TASK_MAX_SECONDS, labels={"purpose": "hunl-p368-sweep-weight"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=24000, memoryMib=84000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-24"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def verify_source_archive(path):
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if (len(names) != len(set(names)) or any(not member.isfile() for member in members)
                or any(Path(name).is_absolute() or ".." in Path(name).parts for name in names)):
            raise ValueError("Source archive must contain unique safe regular files")
        if not REQUIRED_SOURCE_FILES.issubset(names):
            raise ValueError("Source archive is missing sweep-weight diagnostic modules or native kernels")


def submission_commands(directory, plan):
    return original.submission_commands(directory, plan)


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name,
        uri=original.DEFAULT_BUCKET + "/" + run_name, source_sha256="0" * 64,
        interpretation="Controlled diagnostic of the same turn positions and ranges: vary completed full-river sweeps at fixed search/P368 mixture, and vary mixture at fixed completed sweep count. Held-out continuation samples are shared across conditions. Conditional continuation values are not full-game bb/100, a live 60-second agent result, or a Slumbot benchmark. Incomplete fixed-work positions remain explicitly identified.",
        runtime_rationale="One c4-standard-24 uses two independent diagnostic workers with twelve cooperating native threads each. The diagnostic runs for at most twelve hours, including native verification; task cap sixteen hours includes setup and final publication. Queue/provisioning time is additional.",
        cleanup="Stop and verify diagnostic workers, summarize complete and incomplete positions, upload analytical allowlist, then exit. Google Batch releases the VM. No training, external benchmark, retries, automatic extension or chat monitor. Frozen P368 and prior results remain read-only.")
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
        raise ValueError("Prepared sweep-weight plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared sweep-weight bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded sweep-weight diagnostic")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate diagnostic")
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
