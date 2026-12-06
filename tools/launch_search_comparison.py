#!/usr/bin/env python3
"""Prepare a bounded P368 search comparison; submission is explicit."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hunl_escher.benchmark_sources import benchmark_profile
from hunl_escher.search_comparison_cloud import DOWNLOAD_FILES, EVALUATION_DESIGN
from batch_runtime import bootstrap, job_spec
from launch_learning_check import source_archive

EXPERIMENT = "hunl_p368_search_comparison_v1"
BILATERAL_EXPERIMENT = "hunl_p368_bilateral_search_comparison_v1"
RUNTIME_REVISION = 2
# Keep obsolete-bundle rejection independent of the search runtime imports.
BELIEF_POLICY_REVISION = 2


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration(value=None, continuation_players=None):
    from hunl_escher.modicum import ModicumConfig
    if isinstance(value, ModicumConfig):
        value = asdict(value)
    value = dict(value or {})
    if continuation_players is not None:
        if "continuation_players" in value and value["continuation_players"] != continuation_players:
            raise ValueError("--continuation-players conflicts with the search configuration")
        value["continuation_players"] = continuation_players
    return asdict(ModicumConfig(**value))


def validate_plan(plan):
    if plan.get("runtime_revision") != RUNTIME_REVISION:
        raise ValueError(
            "This prepared search bundle uses the affected APT bootstrap. "
            "Prepare a fresh bundle with a new run name and output directory; "
            "do not resubmit or overwrite the failed bundle.")
    if plan.get("belief_policy_revision") != BELIEF_POLICY_REVISION:
        raise ValueError(
            "This prepared search bundle predates committed-policy range bookkeeping. "
            "Prepare a fresh bundle with a new run name and output directory; "
            "the bootstrap-only r1 bundles do not contain the range fix.")
    profile = benchmark_profile(368)
    stored_config = plan.get("search_config")
    if not isinstance(stored_config, dict):
        raise ValueError("Search configuration must be a complete validated ModicumConfig")
    expanded_config = configuration(stored_config)
    bilateral = expanded_config["continuation_players"] == "both"
    if expanded_config != stored_config:
        raise ValueError("Search configuration must contain the complete validated ModicumConfig")
    required = dict(experiment=BILATERAL_EXPERIMENT if bilateral else EXPERIMENT,
        policy_hours=368, source_uri=profile["uri"],
        expected_manifest_sha256=profile["manifest_sha256"], expected_policy_sha256=profile["policy_sha256"],
        machine="c4-standard-16", memory_mib=60000, workers=16, torch_threads=1,
        disk_gb=50, max_retry_count=0, publication_interval_seconds=120,
        evaluation_design=EVALUATION_DESIGN, download_files=list(DOWNLOAD_FILES))
    if any(plan.get(key) != value for key, value in required.items()):
        raise ValueError("Prepared plan does not describe the pinned search comparison")
    if plan.get("task_max_hours") not in (8, 24) or plan.get("evaluation_max_hours") != plan["task_max_hours"] - 2:
        raise ValueError("Task cap must be 8h or 24h with two hours reserved")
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
    worker = ["python", "-m", "hunl_escher.search_comparison_cloud",
        "--workspace", "/workspace/search-comparison", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"], "--workers", "16",
        "--max-seconds", str(plan["evaluation_max_hours"] * 3600),
        "--task-max-seconds", str(plan["task_max_hours"] * 3600),
        "--config-json", json.dumps(plan["search_config"], sort_keys=True, separators=(",", ":"))]
    script = ('export SEARCH_TASK_STARTED_UNIX="$(date +%s)"\numask 077\n'
              + bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False))
    job = job_spec(script, plan["service_account"], boot_disk_gb=plan["disk_gb"],
        max_run_seconds=plan["task_max_hours"] * 3600,
        labels={"purpose": "hunl-p368-bilateral-search" if plan["experiment"] == BILATERAL_EXPERIMENT
                else "hunl-p368-search-comparison", "belief-policy-revision": str(BELIEF_POLICY_REVISION)})
    task = job["taskGroups"][0]["taskSpec"]
    task["computeResource"]["memoryMib"] = 60000
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-16"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def submission_commands(directory, plan):
    # Never execute command arrays stored in a locally editable manifest.
    directory = Path(directory).resolve()
    commands = [["gcloud", "storage", "cp", "--if-generation-match=0",
                 str(directory / name), plan["uri"] + "/" + name]
                for name in ("launch.json", "source.tar.gz", "job.json")]
    commands.append(["gcloud", "batch", "jobs", "submit", plan["job_name"],
        "--project", plan["project"], "--location", plan["region"],
        "--config", str(directory / "job.json")])
    return commands


def build_bundle(output, *, run_name, max_hours=24, config=None, continuation_players=None,
                 project="clever-overview-399515", region="europe-west1",
                 bucket="gs://clever-overview-399515-fhp-escher-results/hunl",
                 service_account="fhp-escher-runner@clever-overview-399515.iam.gserviceaccount.com"):
    profile = benchmark_profile(368)
    search_config = configuration(config, continuation_players)
    bilateral = search_config["continuation_players"] == "both"
    plan = dict(experiment=BILATERAL_EXPERIMENT if bilateral else EXPERIMENT,
        runtime_revision=RUNTIME_REVISION,
        belief_policy_revision=BELIEF_POLICY_REVISION,
        policy_hours=368, source_uri=profile["uri"],
        expected_manifest_sha256=profile["manifest_sha256"], expected_policy_sha256=profile["policy_sha256"],
        machine="c4-standard-16", memory_mib=60000, workers=16, torch_threads=1,
        disk_gb=50, max_retry_count=0, publication_interval_seconds=120,
        task_max_hours=max_hours, evaluation_max_hours=max_hours - 2,
        evaluation_design=dict(EVALUATION_DESIGN), search_config=search_config,
        project=project, region=region, service_account=service_account, job_name=run_name,
        uri=bucket.rstrip("/") + "/" + run_name, source_sha256="0" * 64,
        download_files=list(DOWNLOAD_FILES),
        interpretation=("Both-player continuation search versus the unchanged P368 blueprint. "
                        if bilateral else "Opponent-only continuation search versus the unchanged P368 blueprint. ")
            + "Paper-derived neural rollout search; not an exact Modicum or Pluribus reproduction. Improvement is an empirical question.",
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
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared bundle changed: " + name)
    expected_job, expected_script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != expected_job or (directory / "run.sh").read_text() != expected_script:
        raise ValueError("Prepared job differs from the bounded comparison configuration")
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"],
        check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate")
    # The immutable launch object reserves the prefix before any source upload.
    for command in submission_commands(directory, plan):
        subprocess.run(command, check=True)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-hours", type=int, choices=(8, 24), default=24)
    parser.add_argument("--config", type=Path, help="Optional complete or partial ModicumConfig JSON")
    parser.add_argument("--continuation-players", choices=("opponent", "both"),
        help="Who chooses a hidden continuation at the depth boundary; default: opponent")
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
        if args["config"]:
            args["config"] = json.loads(args["config"].read_text())
        plan = build_bundle(**args)
        if execute:
            submit_prepared(args["output"])
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
