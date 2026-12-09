#!/usr/bin/env python3
"""Prepare the direct P368 persistent-search experiment; submission is explicit."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hunl_escher.benchmark_sources import benchmark_profile
from hunl_escher.persistent_search_cloud import ANALYTICS_FILES, EVALUATION_DESIGN, EXPERIMENT
from hunl_escher.persistent_search_evaluate import default_configurations
from batch_runtime import bootstrap, job_spec
import tarfile

def source_archive(repository, destination):
    """Allowlisted source plus native kernels; never weights, logs or credentials."""
    with tarfile.open(destination, "w:gz") as archive:
        for name in ("pyproject.toml", "README.md"):
            archive.add(repository / name, arcname=name, recursive=False)
        for package in ("hunl_escher", "unbiased_escher", "adaptive_escher", "vr_deep_cfr"):
            for path in sorted((repository / package).rglob("*")):
                if path.is_file() and not path.is_symlink() and path.suffix in (".py", ".json", ".cpp", ".h", ".hpp"):
                    archive.add(path, arcname=str(path.relative_to(repository)), recursive=False)

RUNTIME_REVISION = 1


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan_digest(plan):
    payload = {key: value for key, value in plan.items() if key != "plan_sha256"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def validate_plan(plan):
    profile = benchmark_profile(368)
    required = dict(experiment=EXPERIMENT, runtime_revision=RUNTIME_REVISION,
        policy_hours=368, source_uri=profile["uri"],
        expected_manifest_sha256=profile["manifest_sha256"], expected_policy_sha256=profile["policy_sha256"],
        machine="c4-standard-16", cpu_milli=16000, memory_mib=56000, workers=4, torch_threads=4, native_threads=4,
        disk_gb=100, max_retry_count=0, publication_interval_seconds=120,
        evaluation_max_hours=24, task_max_hours=28, evaluation_design=EVALUATION_DESIGN,
        configurations=default_configurations(),
        download_files=list(ANALYTICS_FILES))
    if any(plan.get(key) != value for key, value in required.items()):
        raise ValueError("Prepared plan does not describe the pinned P368 persistent-search comparison")
    if (not re.fullmatch(r"[a-z][a-z0-9-]{0,61}[a-z0-9]", plan.get("job_name", ""))
            or not re.fullmatch(r"[a-z]+-[a-z]+[0-9]+", plan.get("region", ""))
            or not re.fullmatch(r"[a-z][a-z0-9-]{4,62}", plan.get("project", ""))
            or not re.fullmatch(r"[a-zA-Z0-9._-]+@[a-zA-Z0-9.-]+\.iam\.gserviceaccount\.com", plan.get("service_account", ""))):
        raise ValueError("Invalid Batch destination or service account")
    uri = plan.get("uri", "")
    if (not re.fullmatch(r"gs://[a-z0-9][a-z0-9._-]+(?:/[a-zA-Z0-9_./-]+)?", uri)
            or uri.rsplit("/", 1)[-1] != plan["job_name"]
            or uri == profile["uri"] or uri.startswith(profile["uri"] + "/")
            or profile["uri"].startswith(uri + "/")):
        raise ValueError("Use a separate valid Cloud Storage prefix matching the job name")
    if not re.fullmatch(r"[a-f0-9]{64}", plan.get("source_sha256", "")):
        raise ValueError("Source archive SHA-256 is required")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.persistent_search_cloud",
        "--workspace", "/workspace/persistent-search", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"], "--workers", "4", "--threads", "4", "--max-hours", "24", "--task-max-hours", "28"]
    script = ('export PERSISTENT_SEARCH_TASK_STARTED_UNIX="$(date +%s)"\numask 077\n'
              + bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False))
    script = script.replace("python3-venv procps", "python3-venv procps build-essential")
    script = script.replace("OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1",
                            "OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4")
    job = job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=28 * 3600, labels={"purpose": "hunl-p368-persistent-search"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=16000, memoryMib=56000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-16"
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
    profile = benchmark_profile(368)
    plan = dict(experiment=EXPERIMENT, runtime_revision=RUNTIME_REVISION,
        policy_hours=368, source_uri=profile["uri"],
        expected_manifest_sha256=profile["manifest_sha256"], expected_policy_sha256=profile["policy_sha256"],
        machine="c4-standard-16", cpu_milli=16000, memory_mib=56000, workers=4, torch_threads=4, native_threads=4,
        disk_gb=100, max_retry_count=0, publication_interval_seconds=120,
        task_max_hours=28, evaluation_max_hours=24, evaluation_design=dict(EVALUATION_DESIGN),
        configurations=default_configurations(),
        project=project, region=region, service_account=service_account, job_name=run_name,
        uri=bucket.rstrip("/") + "/" + run_name, source_sha256="0" * 64,
        download_files=list(ANALYTICS_FILES),
        interpretation="Direct full HUNL duplicate-deal bb/100: P368 persistent richer late-street search against P368 advanced search with shared deadline correction and off-menu likelihood model. Both use frozen P368 preflop/flop, 30-second search allowance and 45-second hard decision guard. One primary 95% confidence interval; four processes with four compute threads each. Improvement is empirical.",
        cleanup="Batch releases worker resources. Reports persist in Cloud Storage; no automatic task reruns.")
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
        raise ValueError("Prepared job differs from the bounded persistent-search configuration")
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"],
        check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate")
    for command in submission_commands(directory, plan):
        subprocess.run(command, check=True)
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
    parser.add_argument("--execute", action="store_true")
    args = vars(parser.parse_args(argv))
    prepared, execute = args.pop("submit_prepared"), args.pop("execute")
    if prepared:
        supplied_options = {token.split("=", 1)[0] for token in
                            (sys.argv[1:] if argv is None else argv) if token.startswith("--")}
        if supplied_options != {"--submit-prepared"}:
            parser.error("--submit-prepared cannot be combined with build options or --execute")
        plan = submit_prepared(prepared)
    else:
        if not args["run_name"] or not args["output"]:
            parser.error("Preparing requires --run-name and --output")
        plan = build_bundle(**args)
        if execute:
            submit_prepared(args["output"])
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
