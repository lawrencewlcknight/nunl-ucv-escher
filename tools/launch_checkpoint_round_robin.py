#!/usr/bin/env python3
"""Prepare the P200--P368 policy round robin; cloud submission is explicit."""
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
from hunl_escher import checkpoint_round_robin_cloud as cloud
from hunl_escher import checkpoint_round_robin_contract as contract
from hunl_escher.checkpoint_round_robin_sources import file_pins, load_sources
from batch_runtime import bootstrap, job_spec
from launch_parallel_search import source_archive, plan_digest, digest, verify_empty_prefix

DEFAULT_RUN_NAME = contract.RUN_NAME
DEFAULT_OUTPUT = Path("outputs") / ("cloud-" + DEFAULT_RUN_NAME)
DEFAULT_PROJECT = "praxis-citron-391817"
DEFAULT_REGION = "us-central1"
DEFAULT_SERVICE_ACCOUNT = "494844078624-compute@developer.gserviceaccount.com"


def fixed_contract():
    return dict(experiment=contract.EXPERIMENT_ID, runtime_revision=1,
        project=DEFAULT_PROJECT, region=DEFAULT_REGION,
        service_account=DEFAULT_SERVICE_ACCOUNT, machine="c4-standard-16",
        cpu_milli=16000, memory_mib=54000, disk_gb=100,
        provisioning_model="STANDARD", max_retry_count=0,
        workers=contract.WORKERS, torch_threads_per_worker=1,
        labels=list(contract.LABELS), matchups=[list(row) for row in contract.MATCHUPS],
        target_groups=contract.TARGET_GROUPS,
        target_pairs_per_matchup=contract.TARGET_GROUPS,
        total_hands=contract.TARGET_GROUPS * contract.HANDS_PER_GROUP,
        seed=contract.DEAL_SEED, pilot_groups=0, training=False, search=False,
        slumbot=False, policy_type="frozen_average_policy",
        common_deals_across_matchups=True, seat_swapped_duplicate_pairs=True,
        score_dependent_stopping=False, adaptive_matchup_selection=False,
        family_alpha=contract.FAMILY_ALPHA,
        source_objects=file_pins(), source_contract=load_sources(),
        runtime_input_location="experiment_output_prefix/inputs/<label>/<file>",
        task_max_seconds=contract.TASK_SECONDS, setup_max_seconds=contract.SETUP_SECONDS,
        initialization_max_seconds=contract.INITIALIZATION_SECONDS,
        evaluation_max_seconds=contract.EVALUATION_SECONDS,
        finalization_reserve_seconds=contract.FINALIZATION_SECONDS,
        setup_includes_worker_initialization=True,
        play_clock_starts_after_all_workers_ready=True,
        publication_interval_seconds=cloud.PUBLICATION_INTERVAL,
        partial_comparisons_explicit=True, verified_worker_shutdown_required=True,
        download_files=list(cloud.DOWNLOAD_FILES),
        raw_pair_journal_in_cloud=cloud.RAW_JOURNAL,
        raw_pair_journal_in_default_download=False,
        automatic_launch=False, automatic_extension=False, automatic_monitor=False)


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Plan differs from the fixed P200--P368 policy round robin")
    name = plan.get("job_name", "")
    if not re.fullmatch(r"hunl-p200-p368-round-robin-[a-z0-9][a-z0-9-]*", name) or len(name) > 63 or name.endswith("-"):
        raise ValueError("Invalid round-robin job name")
    cloud.validate_destination(plan.get("uri"))
    if plan["uri"] != cloud.BUCKET + "/" + name:
        raise ValueError("Output prefix must match the dedicated Batch job name")
    if not re.fullmatch(r"[0-9a-f]{64}", plan.get("source_sha256", "")):
        raise ValueError("Prepared source digest is required")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.checkpoint_round_robin_cloud",
        "--workspace", "/workspace/checkpoint-round-robin", "--output-uri", plan["uri"],
        "--task-max-seconds", str(contract.TASK_SECONDS)]
    runtime = bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${ROUND_ROBIN_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$ROUND_ROBIN_WORKER_PID\" 2>/dev/null; "
        "wait \"$ROUND_ROBIN_WORKER_PID\"; fi; exit 143' TERM")
    # Bound package/bootstrap work independently. It executes in a child shell;
    # restore its venv and directory before invoking the evaluator in this shell.
    # The common task timestamp includes this setup, and Python spends only the
    # remaining setup allowance on input validation and worker initialization.
    setup_start = runtime.index("apt-get ")
    setup_end = runtime.index(shlex.join(worker) + "\n", setup_start)
    setup_body = runtime[setup_start:setup_end]
    runtime = (runtime[:setup_start]
        + 'ROUND_ROBIN_BOOTSTRAP_REMAINING=$((3600 - $(date +%s) + CHECKPOINT_ROUND_ROBIN_TASK_STARTED_UNIX - 15))\n'
        + '[ "$ROUND_ROBIN_BOOTSTRAP_REMAINING" -gt 0 ]\n'
        + 'timeout --signal=TERM --kill-after=15s "${ROUND_ROBIN_BOOTSTRAP_REMAINING}s" /bin/bash -s <<\'HUNL_ROUND_ROBIN_BOOTSTRAP\'\n'
        + "set -Eeuo pipefail\n" + setup_body
        + "HUNL_ROUND_ROBIN_BOOTSTRAP\n"
        + 'export PATH="/workspace/venv/bin:$PATH"\n'
        + "cd /workspace/coordinator\n" + runtime[setup_end:])
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nROUND_ROBIN_WORKER_PID=$!\nwait "$ROUND_ROBIN_WORKER_PID"\n')
    script = ("set -Eeuo pipefail\n"
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export CHECKPOINT_ROUND_ROBIN_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        "timeout --signal=TERM --kill-after=15s 57585s /bin/bash -s <<'HUNL_CHECKPOINT_ROUND_ROBIN_RUNTIME'\n"
        + runtime + "HUNL_CHECKPOINT_ROUND_ROBIN_RUNTIME\n")
    job = job_spec(script, plan["service_account"], boot_disk_gb=plan["disk_gb"],
        max_run_seconds=contract.TASK_SECONDS, labels={"purpose": "hunl-checkpoint-round-robin"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=16000, memoryMib=54000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-16"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + DEFAULT_REGION]}
    return job, script


def verify_source_archive(path):
    required = {
        "pyproject.toml", "README.md", "hunl_escher/checkpoint_round_robin.py",
        "hunl_escher/checkpoint_round_robin_contract.py",
        "hunl_escher/checkpoint_round_robin_stats.py",
        "hunl_escher/checkpoint_round_robin_sources.py",
        "hunl_escher/data/checkpoint_round_robin_sources.json",
        "hunl_escher/checkpoint_round_robin_cloud.py",
        "hunl_escher/game.py", "hunl_escher/play.py", "hunl_escher/checkpointing.py",
    }
    packages = {"hunl_escher", "unbiased_escher", "adaptive_escher", "vr_deep_cfr"}
    suffixes = {".py", ".json", ".cpp", ".h", ".hpp"}
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)) or any(not member.isfile() for member in members):
            raise ValueError("Source archive must contain unique regular files")
        for name in names:
            parsed = Path(name)
            if (not parsed.parts or parsed.is_absolute() or any(part in (".", "..") for part in parsed.parts)
                    or name != parsed.as_posix()
                    or (name not in ("pyproject.toml", "README.md")
                        and (parsed.parts[0] not in packages or parsed.suffix not in suffixes))):
                raise ValueError("Source archive contains a path outside the source allowlist")
        if not required.issubset(names):
            raise ValueError("Source archive is missing round-robin implementation or source provenance")


def submission_commands(directory, plan):
    directory = Path(directory).resolve()
    commands = [["gcloud", "storage", "cp", "--if-generation-match=0",
                 str(directory / "launch.json"), plan["uri"] + "/launch.json"]]
    commands.extend(["gcloud", "storage", "cp", "--if-generation-match=0",
        pin["uri"] + "#" + pin["generation"], plan["uri"] + "/inputs/" + relative]
        for relative, pin in plan["source_objects"].items())
    commands.extend(["gcloud", "storage", "cp", "--if-generation-match=0",
        str(directory / name), plan["uri"] + "/" + name] for name in ("source.tar.gz", "job.json"))
    commands.append(["gcloud", "batch", "jobs", "submit", plan["job_name"],
        "--project", plan["project"], "--location", plan["region"],
        "--config", str(directory / "job.json")])
    return commands


def verify_remote_sources(plan):
    """Read original immutable bytes before staging; never deserialize remotely."""
    seen = set()
    for pin in plan["source_objects"].values():
        identity = pin["uri"] + "#" + pin["generation"]
        if identity in seen:
            continue
        seen.add(identity)
        result = subprocess.run(["gcloud", "storage", "cat", identity], check=True,
            capture_output=True, timeout=120)
        if len(result.stdout) != pin["size"] or hashlib.sha256(result.stdout).hexdigest() != pin["sha256"]:
            raise ValueError("Original generation-pinned checkpoint/provenance identity changed; no job submitted")


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name, uri=cloud.BUCKET + "/" + run_name,
        source_sha256="0" * 64,
        interpretation="Eight frozen average policies P200, P224, P248, P272, P296, P320, P344 and P368; all 28 matchups; one million common deal groups with seats swapped in every matchup, totaling 56 million hands. No search, training, pilot, score-dependent stopping or historical pooling. Shared-deal statistical dependence is retained for league and ranking uncertainty. Incomplete comparisons are explicitly identified.",
        runtime_rationale="One c4-standard-16 with sixteen single-threaded evaluation processes. Up to one hour for bootstrap, downloads and all worker initialization; fourteen hours of scoring at most; one hour for worker shutdown, analysis and publication, within the sixteen-hour task cap. Queue and provisioning time are additional.",
        cleanup="Stop and verify evaluation workers, retain the pair journal and small analytical reports in private Cloud Storage, and exit. Google Batch releases its worker. No automatic retry, extension, monitor, or changes to source checkpoints and prior runs.")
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
        raise ValueError("Prepared round-robin launch plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared round-robin bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded round-robin configuration")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate round robin")
    verify_empty_prefix(plan)
    verify_remote_sources(plan)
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
