#!/usr/bin/env python3
"""Prepare the fixed P368 advanced-search Slumbot benchmark; submission is explicit."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hunl_escher.benchmark_sources import benchmark_profile
from hunl_escher.advanced_slumbot import (DECISION_FINISH_RESERVE_SECONDS,
    DECISION_LIMIT_SECONDS, experiment_design)
from hunl_escher.advanced_slumbot_cloud import (ANALYTICS_FILES, AUDIT_FILES,
    BENCHMARK_DESIGN, EXPERIMENT, PUBLICATION_RESERVE_SECONDS, search_configuration)
from batch_runtime import bootstrap, job_spec
from launch_learning_check import source_archive

RUNTIME_REVISION = 3
BATCH_PATH = 'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan_digest(plan):
    payload = {key: value for key, value in plan.items() if key != "plan_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def fixed_contract():
    profile = benchmark_profile(368)
    return dict(experiment=EXPERIMENT, runtime_revision=RUNTIME_REVISION,
        policy_hours=368, source_uri=profile["uri"],
        expected_manifest_sha256=profile["manifest_sha256"], expected_policy_sha256=profile["policy_sha256"],
        machine="c4-standard-4", cpu_milli=4000, memory_mib=14000, workers=1, torch_threads=1,
        disk_gb=50, provisioning_model="STANDARD", max_retry_count=0,
        publication_interval_seconds=120, publication_reserve_seconds=PUBLICATION_RESERVE_SECONDS,
        benchmark_max_hours=96, task_max_hours=100,
        decision_limit_seconds=DECISION_LIMIT_SECONDS,
        decision_finish_reserve_seconds=DECISION_FINISH_RESERVE_SECONDS,
        benchmark_design=dict(BENCHMARK_DESIGN), policy_design=experiment_design(),
        search_configuration=search_configuration(),
        download_files=list(ANALYTICS_FILES), cloud_audit_files=list(AUDIT_FILES))


def validate_plan(plan):
    required = fixed_contract()
    if any(plan.get(key) != value for key, value in required.items()):
        raise ValueError("Prepared plan does not describe the pinned P368 advanced-Slumbot benchmark")
    if (not re.fullmatch(r"[a-z][a-z0-9-]{0,61}[a-z0-9]", plan.get("job_name", ""))
            or not re.fullmatch(r"[a-z]+-[a-z]+[0-9]+", plan.get("region", ""))
            or not re.fullmatch(r"[a-z][a-z0-9-]{4,62}", plan.get("project", ""))
            or not re.fullmatch(r"[a-zA-Z0-9._-]+@[a-zA-Z0-9.-]+\.iam\.gserviceaccount\.com", plan.get("service_account", ""))):
        raise ValueError("Invalid Batch destination or service account")
    uri, source = plan.get("uri", ""), required["source_uri"]
    if (not re.fullmatch(r"gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_./-]+)?", uri)
            or uri.rsplit("/", 1)[-1] != plan["job_name"]
            or any(part in (".", "..", "") for part in uri[5:].split("/"))
            or uri == source or uri.startswith(source + "/") or source.startswith(uri + "/")):
        raise ValueError("Use a separate valid Cloud Storage prefix matching the job name")
    if not re.fullmatch(r"[a-f0-9]{64}", plan.get("source_sha256", "")):
        raise ValueError("Source archive SHA-256 is required")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.advanced_slumbot_cloud",
        "--workspace", "/workspace/advanced-slumbot", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"], "--workers", "1", "--max-hours", "96", "--task-max-hours", "100"]
    runtime = bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    # Keep the shared pinned runtime; add safeguards required for this long,
    # single-session benchmark without changing other experiments' launchers.
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${ADVANCED_SLUMBOT_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$ADVANCED_SLUMBOT_WORKER_PID\" 2>/dev/null; "
        "wait \"$ADVANCED_SLUMBOT_WORKER_PID\"; fi; exit 143' TERM")
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nADVANCED_SLUMBOT_WORKER_PID=$!\nwait "$ADVANCED_SLUMBOT_WORKER_PID"\n')
    script = (BATCH_PATH + '\nexport ADVANCED_SLUMBOT_TASK_STARTED_UNIX="$(date +%s)"\n'
              + "umask 077\n" + runtime)
    job = job_spec(script, plan["service_account"], boot_disk_gb=50,
        max_run_seconds=100 * 3600, labels={"purpose": "hunl-p368-advanced-slumbot"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=4000, memoryMib=14000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-4"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def submission_commands(directory, plan):
    directory = Path(directory).resolve()
    commands = [["gcloud", "storage", "cp", "--if-generation-match=0",
                 str(directory / name), plan["uri"] + "/" + name]
                for name in ("launch.json", "source.tar.gz", "job.json")]
    commands.append(["gcloud", "batch", "jobs", "submit", plan["job_name"],
        "--project", plan["project"], "--location", plan["region"],
        "--config", str(directory / "job.json")])
    return commands


def build_bundle(output, *, run_name, project="clever-overview-399515", region="europe-west1",
                 bucket="gs://clever-overview-399515-fhp-escher-results/hunl",
                 service_account="fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com"):
    plan = dict(**fixed_contract(), project=project, region=region, service_account=service_account,
        job_name=run_name, uri=bucket.rstrip("/") + "/" + run_name, source_sha256="0" * 64,
        interpretation="Fixed 8000-hand private anonymous Slumbot benchmark of frozen P368 with advanced turn/river search, a 30-second cooperative blueprint-fallback deadline and 45-second total decision stop threshold. Raw bb/100 and two-sided 95% interval. Historical P368 comparison is descriptive, not paired causal evidence.",
        runtime_rationale="A prior 60-second-search configuration measured 22.4 seconds per hand, about 50 CPU hours for 8000 hands before HTTP overhead. This 30-second-search configuration has not been timed at scale; retain the 96h benchmark cap inside a 100h task cap without assuming linear speedup.",
        cleanup="Batch releases worker resources. Private reports and audit journal persist in Cloud Storage. No automatic retries or chat monitor.")
    validate_plan(plan)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    source_archive(Path(__file__).resolve().parents[1], output / "source.tar.gz")
    plan["source_sha256"] = digest(output / "source.tar.gz")
    job, script = make_job(plan)
    (output / "run.sh").write_text(script)
    (output / "job.json").write_text(json.dumps(job, indent=2) + "\n")
    plan["job_sha256"] = digest(output / "job.json")
    plan["commands"] = submission_commands(output, plan)
    plan["plan_sha256"] = plan_digest(plan)
    (output / "launch.json").write_text(json.dumps(plan, indent=2) + "\n")
    return plan


def verify_remote_manifest(plan):
    result = subprocess.run(["gcloud", "storage", "cat", plan["source_uri"] + "/continuation.json"],
        check=True, capture_output=True, timeout=60)
    if hashlib.sha256(result.stdout).hexdigest() != plan["expected_manifest_sha256"]:
        raise ValueError("Remote training manifest differs from pinned P368; no job submitted")


def verify_empty_prefix(plan):
    result = subprocess.run(["gcloud", "storage", "ls", plan["uri"] + "/**"],
        capture_output=True, text=True, timeout=120)
    if result.returncode == 0:
        if result.stdout.strip():
            raise ValueError("Cloud output prefix already contains objects; do not overwrite a run")
        return
    if result.returncode == 1 and re.search(r"One or more URLs matched no objects|No URLs matched", result.stderr or ""):
        return
    raise RuntimeError("Cannot verify that the Cloud output prefix is empty; no job submitted")


def submit_prepared(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory / "launch.json").read_text())
    validate_plan(plan)
    if plan.get("plan_sha256") != plan_digest(plan):
        raise ValueError("Prepared launch plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared bundle changed: " + name)
    expected_job, expected_script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != expected_job or (directory / "run.sh").read_text() != expected_script:
        raise ValueError("Prepared job differs from the bounded advanced-Slumbot configuration")
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"],
        check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate")
    verify_empty_prefix(plan)
    # The first conditional create reserves the prefix before source/job upload;
    # a competing launch with the same destination cannot overwrite this run.
    for command in submission_commands(directory, plan):
        subprocess.run(command, check=True, timeout=300)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--project", default="clever-overview-399515")
    parser.add_argument("--region", default="europe-west1")
    parser.add_argument("--bucket", default="gs://clever-overview-399515-fhp-escher-results/hunl")
    parser.add_argument("--service-account", default="fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com")
    parser.add_argument("--submit-prepared", type=Path)
    args = vars(parser.parse_args(argv))
    prepared = args.pop("submit_prepared")
    if prepared:
        supplied = {token.split("=", 1)[0] for token in
                    (sys.argv[1:] if argv is None else argv) if token.startswith("--")}
        if supplied != {"--submit-prepared"}:
            parser.error("--submit-prepared cannot be combined with build options")
        plan = submit_prepared(prepared)
    else:
        if not args["run_name"] or not args["output"]:
            parser.error("Preparing requires --run-name and --output")
        plan = build_bundle(**args)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
