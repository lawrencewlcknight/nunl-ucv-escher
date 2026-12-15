#!/usr/bin/env python3
"""Prepare four corrected-60s P368 search workers versus GTO Wizard on one VM."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

if not (3, 10) <= sys.version_info[:2] < (3, 13):
    raise SystemExit(
        "This launcher requires Python 3.10-3.12; running Python "
        + ".".join(str(part) for part in sys.version_info[:3])
        + " at " + sys.executable + ". "
        "Invoke the supported environment's Python by its full path; "
        "a shell alias can override Conda activation."
    )

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hunl_escher import advanced_gtow as benchmark
from hunl_escher.benchmark_sources import benchmark_profile
from hunl_escher.advanced_gtow_cloud import (ANALYTICS_FILES, AUDIT_FILES,
    BENCHMARK_DESIGN, EXPERIMENT, PUBLICATION_RESERVE_SECONDS)
from batch_runtime import bootstrap, job_spec
from launch_learning_check import source_archive
from launch_advanced_slumbot import (BATCH_PATH, digest, plan_digest,
    submission_commands as base_submission_commands, verify_empty_prefix, verify_remote_manifest)

RUNTIME_REVISION = 2
DEFAULT_RUN_NAME = "hunl-p368-advanced-gtow-parallel-20261214"
DEFAULT_PROJECT = "praxis-citron-391817"
DEFAULT_REGION = "us-central1"
DEFAULT_BUCKET = "gs://praxis-citron-391817-fhp-escher-results/hunl"
DEFAULT_SERVICE_ACCOUNT = "494844078624-compute@developer.gserviceaccount.com"

# The submitting account stages these immutable inference inputs in Praxis.
# Runtime workers need access only to their own experiment's bucket.
SOURCE_OBJECTS = {
    "continuation.json": dict(generation="1796436101746613", bytes=111824),
    "P368.json": dict(generation="1796436099948527", bytes=7064),
    "P368.pkl": dict(generation="1796436099295666", bytes=1233680),
}


def fixed_contract():
    profile = benchmark_profile(368)
    return dict(experiment=EXPERIMENT, runtime_revision=RUNTIME_REVISION,
        policy_hours=368, source_uri=profile["uri"],
        expected_manifest_sha256=profile["manifest_sha256"], expected_policy_sha256=profile["policy_sha256"],
        source_objects={name: dict(record) for name, record in SOURCE_OBJECTS.items()},
        runtime_input_location="experiment_output_prefix/inputs",
        machine="c4-standard-16", cpu_milli=16000, memory_mib=56000, workers=4,
        hands_per_worker=2000,
        torch_threads_per_worker=1, disk_gb=50, provisioning_model="STANDARD", max_retry_count=0,
        publication_interval_seconds=120, publication_reserve_seconds=PUBLICATION_RESERVE_SECONDS,
        benchmark_max_hours=96, task_max_hours=100,
        decision_soft_limit_seconds=benchmark.DECISION_SOFT_LIMIT_SECONDS,
        decision_watchdog_seconds=benchmark.DECISION_LIMIT_SECONDS,
        benchmark_design=dict(BENCHMARK_DESIGN), policy_design=benchmark.experiment_design(),
        search_configuration=benchmark.search_configuration(),
        download_files=list(ANALYTICS_FILES), cloud_audit_files=list(AUDIT_FILES))


def validate_plan(plan):
    required = fixed_contract()
    if any(plan.get(key) != value for key, value in required.items()):
        raise ValueError("Prepared plan does not describe the pinned P368 advanced-GTO benchmark")
    if (not re.fullmatch(r"[a-z][a-z0-9-]{0,61}[a-z0-9]", plan.get("job_name", ""))
            or not re.fullmatch(r"[a-z]+-[a-z]+[0-9]+", plan.get("region", ""))
            or not re.fullmatch(r"[a-z][a-z0-9-]{4,62}", plan.get("project", ""))
            or not re.fullmatch(r"[a-zA-Z0-9._-]+@[a-zA-Z0-9.-]+\.gserviceaccount\.com", plan.get("service_account", ""))):
        raise ValueError("Invalid Batch destination or service account")
    if (not re.fullmatch(r"[a-z][a-z0-9-]{4,62}", plan.get("secret_project", ""))
            or not re.fullmatch(r"[a-zA-Z0-9_-]{1,255}", plan.get("gto_secret", ""))):
        raise ValueError("Use a Secret Manager project and secret name, never an API key")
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
    worker = ["python", "-m", "hunl_escher.advanced_gtow_cloud",
        "--workspace", "/workspace/advanced-gtow", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"], "--secret-project", plan["secret_project"],
        "--gto-secret", plan["gto_secret"], "--max-hours", "96", "--task-max-hours", "100"]
    runtime = bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python -m pip install --no-cache-dir .", "python -m pip install --no-cache-dir '.[api]'")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${ADVANCED_GTOW_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$ADVANCED_GTOW_WORKER_PID\" 2>/dev/null; "
        "wait \"$ADVANCED_GTOW_WORKER_PID\"; fi; exit 143' TERM")
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nADVANCED_GTOW_WORKER_PID=$!\nwait "$ADVANCED_GTOW_WORKER_PID"\n')
    script = (BATCH_PATH + '\nexport ADVANCED_GTOW_TASK_STARTED_UNIX="$(date +%s)"\n'
              + "umask 077\n" + runtime)
    job = job_spec(script, plan["service_account"], boot_disk_gb=50,
        max_run_seconds=100 * 3600, labels={"purpose": "hunl-p368-advanced-gtow"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=16000, memoryMib=56000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-16"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def submission_commands(directory, plan):
    commands = base_submission_commands(directory, plan)
    staged = [["gcloud", "storage", "cp", "--if-generation-match=0",
        plan["source_uri"] + "/" + name + "#" + record["generation"],
        plan["uri"] + "/inputs/" + name]
        for name, record in plan["source_objects"].items()]
    # Reserve a fresh prefix first. A failed input copy must never submit paid
    # compute; never overwrite another run or require cross-project model-bucket IAM.
    return commands[:1] + staged + commands[1:]


def build_bundle(output, *, run_name=DEFAULT_RUN_NAME, project=DEFAULT_PROJECT,
                 region=DEFAULT_REGION, bucket=DEFAULT_BUCKET, service_account=DEFAULT_SERVICE_ACCOUNT,
                 secret_project="clever-overview-399515", gto_secret="gtowizard-benchmark-api-key"):
    plan = dict(**fixed_contract(), project=project, region=region, service_account=service_account,
        secret_project=secret_project, gto_secret=gto_secret,
        job_name=run_name, uri=bucket.rstrip("/") + "/" + run_name, source_sha256="0" * 64,
        interpretation="Fixed 8000-hand GTO Wizard benchmark of frozen P368 with corrected 60-second advanced turn/river search. Four isolated hand/search contexts play 2000 hands each; at most four HTTP requests are in flight, one per worker, with globally paced request starts. No pilot. Per-hand AIVAT bb/100 is primary; raw bb/100 is secondary, each with a two-sided 95% interval. Prior policies and account aggregate scores are excluded. This is an absolute benchmark, not a paired improvement or exploitability test.",
        runtime_rationale="Four single-thread search subprocesses on one c4-standard-16, with 2000 hands per worker. Planning estimate 12-24 hours from the corrected parallel Slumbot run; GTO trajectories, API latency and quota availability are unmeasured. Keep 96h benchmark and 100h task caps as bounds, not a completion estimate.",
        credentials="Read the named Secret Manager secret at runtime using the Batch service account. Cross-project secret access must already be granted; the launcher never copies keys or changes IAM. Search subprocesses receive no provider key.",
        cleanup="Batch releases worker resources. Reports and audit journal persist in Cloud Storage. No automatic retries or chat monitor.")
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
        raise ValueError("Prepared job differs from the bounded advanced-GTO configuration")
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"],
        check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate")
    verify_empty_prefix(plan)
    for command in submission_commands(directory, plan):
        subprocess.run(command, check=True, timeout=300)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--project", default=DEFAULT_PROJECT)
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--service-account", default=DEFAULT_SERVICE_ACCOUNT)
    parser.add_argument("--secret-project", default="clever-overview-399515")
    parser.add_argument("--gto-secret", default="gtowizard-benchmark-api-key")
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
        if args["output"] is None:
            args["output"] = Path("outputs") / ("cloud-" + args["run_name"])
        plan = build_bundle(**args)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
