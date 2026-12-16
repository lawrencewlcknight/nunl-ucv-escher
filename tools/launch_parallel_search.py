#!/usr/bin/env python3
"""Prepare the 12-hour exploratory P368 parallel-search job; submit explicitly."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hunl_escher.benchmark_sources import benchmark_profile
from hunl_escher.parallel_search_cloud import (ANALYTICS_FILES, EVALUATION_DESIGN, EXPERIMENT,
    PUBLICATION_INTERVAL, PUBLICATION_RESERVE_SECONDS, TASK_MAX_SECONDS, policy_configurations)
from batch_runtime import bootstrap, job_spec

RUNTIME_REVISION = 2
DEFAULT_RUN_NAME = "hunl-p368-parallel-advanced-search-20261216"
DEFAULT_PROJECT = "praxis-citron-391817"
DEFAULT_REGION = "us-central1"
DEFAULT_BUCKET = "gs://praxis-citron-391817-fhp-escher-results/hunl"
DEFAULT_SERVICE_ACCOUNT = "494844078624-compute@developer.gserviceaccount.com"
SOURCE_OBJECTS = {
    "continuation.json": dict(generation="1796436101746613", bytes=111824),
    "P368.json": dict(generation="1796436099948527", bytes=7064),
    "P368.pkl": dict(generation="1796436099295666", bytes=1233680),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan_digest(plan):
    payload = {key: value for key, value in plan.items() if key != "plan_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def source_archive(repository, destination):
    """Allowlist source and native kernels; exclude weights, logs and credentials."""
    repository = Path(repository)
    with tarfile.open(destination, "w:gz") as archive:
        for name in ("pyproject.toml", "README.md"):
            archive.add(repository / name, arcname=name, recursive=False)
        for package in ("hunl_escher", "unbiased_escher", "adaptive_escher", "vr_deep_cfr"):
            for path in sorted((repository / package).rglob("*")):
                if path.is_file() and not path.is_symlink() and path.suffix in (".py", ".json", ".cpp", ".h", ".hpp"):
                    archive.add(path, arcname=str(path.relative_to(repository)), recursive=False)


def fixed_contract():
    profile = benchmark_profile(368)
    return dict(experiment=EXPERIMENT, runtime_revision=RUNTIME_REVISION,
        policy_hours=368, source_uri=profile["uri"],
        expected_manifest_sha256=profile["manifest_sha256"], expected_policy_sha256=profile["policy_sha256"],
        source_objects={name: dict(record) for name, record in SOURCE_OBJECTS.items()},
        runtime_input_location="experiment_output_prefix/inputs",
        machine="c4-standard-48", cpu_milli=48000, memory_mib=168000,
        workers=3, native_threads_per_worker=16, torch_threads_per_worker=1,
        disk_gb=100, provisioning_model="STANDARD", max_retry_count=0,
        task_max_seconds=TASK_MAX_SECONDS, publication_interval_seconds=PUBLICATION_INTERVAL,
        publication_reserve_seconds=PUBLICATION_RESERVE_SECONDS,
        task_budget_includes="bootstrap, dependencies, policy download, compilation, verification, main evaluation and publication",
        decision_soft_limit_seconds=60, decision_watchdog_seconds=75,
        evaluation_design=dict(EVALUATION_DESIGN), configurations=policy_configurations(),
        download_files=list(ANALYTICS_FILES))


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Prepared plan does not describe the pinned 12h parallel-search experiment")
    if (not re.fullmatch(r"[a-z][a-z0-9-]{0,61}[a-z0-9]", plan.get("job_name", ""))
            or not re.fullmatch(r"[a-z]+-[a-z]+[0-9]+", plan.get("region", ""))
            or not re.fullmatch(r"[a-z][a-z0-9-]{4,62}", plan.get("project", ""))
            or not re.fullmatch(r"[a-zA-Z0-9._-]+@[a-zA-Z0-9.-]+\.gserviceaccount\.com", plan.get("service_account", ""))):
        raise ValueError("Invalid Batch destination or service account")
    uri, source = plan.get("uri", ""), plan["source_uri"]
    if (not re.fullmatch(r"gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_./-]+)?", uri)
            or uri.rsplit("/", 1)[-1] != plan["job_name"]
            or any(part in (".", "..", "") for part in uri[5:].split("/"))
            or uri == source or uri.startswith(source + "/") or source.startswith(uri + "/")):
        raise ValueError("Use a separate valid Cloud Storage prefix matching the job name")
    if not re.fullmatch(r"[a-f0-9]{64}", plan.get("source_sha256", "")):
        raise ValueError("Source archive SHA-256 is required")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.parallel_search_cloud",
        "--workspace", "/workspace/parallel-search", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"], "--workers", "3", "--threads", "16",
        "--task-max-seconds", str(TASK_MAX_SECONDS)]
    runtime = bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${PARALLEL_SEARCH_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$PARALLEL_SEARCH_WORKER_PID\" 2>/dev/null; "
        "wait \"$PARALLEL_SEARCH_WORKER_PID\"; fi; exit 143' TERM")
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nPARALLEL_SEARCH_WORKER_PID=$!\nwait "$PARALLEL_SEARCH_WORKER_PID"\n')
    # Timestamp precedes package installation and model download: no hidden +setup allowance.
    script = ('set -Eeuo pipefail\n'
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export PARALLEL_SEARCH_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        # Independent process-group kill also bounds hung apt/pip/native setup.
        # TERM + 15s KILL grace stays inside the 43,200s Batch hard limit.
        "timeout --signal=TERM --kill-after=15s 43185s /bin/bash -s <<'HUNL_PARALLEL_SEARCH_RUNTIME'\n"
        + runtime + "HUNL_PARALLEL_SEARCH_RUNTIME\n")
    job = job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=TASK_MAX_SECONDS, labels={"purpose": "hunl-p368-parallel-search"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=48000, memoryMib=168000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-48"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def submission_commands(directory, plan):
    directory = Path(directory).resolve()
    commands = [["gcloud", "storage", "cp", "--if-generation-match=0",
                 str(directory / "launch.json"), plan["uri"] + "/launch.json"]]
    commands += [["gcloud", "storage", "cp", "--if-generation-match=0",
        plan["source_uri"] + "/" + name + "#" + record["generation"],
        plan["uri"] + "/inputs/" + name] for name, record in plan["source_objects"].items()]
    commands += [["gcloud", "storage", "cp", "--if-generation-match=0",
        str(directory / name), plan["uri"] + "/" + name] for name in ("source.tar.gz", "job.json")]
    commands.append(["gcloud", "batch", "jobs", "submit", plan["job_name"],
        "--project", plan["project"], "--location", plan["region"],
        "--config", str(directory / "job.json")])
    return commands


def build_bundle(output, *, run_name=DEFAULT_RUN_NAME, project=DEFAULT_PROJECT,
                 region=DEFAULT_REGION, bucket=DEFAULT_BUCKET, service_account=DEFAULT_SERVICE_ACCOUNT):
    plan = dict(**fixed_contract(), project=project, region=region, service_account=service_account,
        job_name=run_name, uri=bucket.rstrip("/") + "/" + run_name, source_sha256="0" * 64,
        interpretation="Exploratory fixed 864 duplicate-pair (1728-hand) comparison of P368 parallel compiled search versus corrected original advanced search. Both have 60-second decisions. There is no pilot phase: all hands belong to the main study, and every complete pair contributes to its estimate. Completed pairs, partial work and all incompleteness are reported; partial samples are descriptive only. This is neither an external Slumbot test nor an exploitability guarantee.",
        runtime_rationale="One c4-standard-48 runs three concurrent matches with up to 16 cooperating native solver threads each; Torch and BLAS remain single-threaded. 12 hours includes setup and verification. Evaluation stops 900 seconds before the hard task limit to publish results. Provisioning delay is additional.",
        cleanup="Batch releases worker resources. Analytical results persist in private Cloud Storage. No automatic retries, automatic extension or chat monitor.")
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
    generation = plan["source_objects"]["continuation.json"]["generation"]
    result = subprocess.run(["gcloud", "storage", "cat", plan["source_uri"] + "/continuation.json#" + generation],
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
        raise ValueError("Prepared job differs from the bounded parallel-search configuration")
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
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
