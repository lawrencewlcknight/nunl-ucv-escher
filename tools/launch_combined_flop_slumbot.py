#!/usr/bin/env python3
"""Prepare the combined-plus-balanced-flop P368 agent's private Slumbot job."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

import launch_parallel_search as original
from batch_runtime import bootstrap, job_spec
from hunl_escher import combined_flop_slumbot_cloud as cloud
from hunl_escher import combined_flop_slumbot_config as config

DEFAULT_RUN_NAME = "hunl-p368-combined-flop-slumbot-20261218"
DEFAULT_OUTPUT = Path("outputs") / ("cloud-" + DEFAULT_RUN_NAME)
SOURCE_OBJECTS = original.SOURCE_OBJECTS
DESTINATION_FIELDS = ("project", "region", "service_account", "job_name", "uri", "source_sha256")
digest = original.digest
plan_digest = original.plan_digest
source_archive = original.source_archive
verify_remote_manifest = original.verify_remote_manifest
verify_empty_prefix = original.verify_empty_prefix


def fixed_contract():
    fields = original.fixed_contract()
    fields.pop("evaluation_design")
    fields.pop("configurations")
    fields.update(experiment=cloud.EXPERIMENT, runtime_revision=1,
        preflight_revision=2,
        blueprint_reference_comparison="normalized_reference_against_unmodified_played_row",
        project=original.DEFAULT_PROJECT, region=original.DEFAULT_REGION,
        service_account=original.DEFAULT_SERVICE_ACCOUNT,
        machine=config.MACHINE_TYPE, machine_vcpus=config.MACHINE_VCPUS,
        cpu_milli=config.CPU_MILLI, memory_mib=config.MEMORY_MIB,
        cpu_affinity_mode=config.CPU_AFFINITY_MODE,
        workers=config.WORKERS, native_threads_per_worker=config.SOLVER_THREADS,
        total_native_threads=config.WORKERS * config.SOLVER_THREADS,
        benchmark_design=config.experiment_design(), search_configuration=config.search_configuration(),
        tested_source_verification=config.verify_tested_sources(),
        policy_class="CombinedBalancedFlopPolicy", solver_class="CombinedRangeSearch",
        total_hands=config.TOTAL_HANDS, pilot_hands=0,
        hand_assignment="atomic global queue; no fixed per-worker quotas or replacements",
        benchmark_max_seconds=config.BENCHMARK_SECONDS, task_max_seconds=cloud.TASK_MAX_SECONDS,
        setup_max_seconds=cloud.SETUP_MAX_SECONDS,
        publication_reserve_seconds=cloud.PUBLICATION_RESERVE_SECONDS,
        decision_soft_limit_seconds=config.DECISION_SOFT_LIMIT_SECONDS,
        decision_watchdog_seconds=config.DECISION_LIMIT_SECONDS,
        protected_output_uris=list(cloud.PROTECTED_OUTPUT_URIS),
        native_verification_required=True, private_slumbot_session=True,
        throughput_gate_enabled=False, reference_rate_comparison="diagnostic_only",
        anonymous_session=True, global_max_http_in_flight=1,
        minimum_request_interval_seconds=.5, automatic_game_request_retries=0,
        runtime_estimate_hours=None, scored_play_estimate_hours=None,
        runtime_estimate_validated=False,
        runtime_estimate_caveat="Unknown until measured: balanced flop adds near-60-second decisions and parallel continuation work. The prior combined-agent 9–11h play estimate does not transfer. Four non-overlapping 12-vCPU teams and the original 18h play/21h task caps remain; historical late-street throughput comparisons are diagnostic only. A capped partial sample is reported explicitly.",
        provisioning_and_queue_time_additional=True,
        automatic_launch=False, automatic_extension=False, automatic_monitor=False,
        task_budget_includes="bootstrap, dependencies, policy download, compilation, verification, Slumbot play and publication",
        download_files=list(cloud.DOWNLOAD_FILES), private_audit_files=list(cloud.AUDIT_FILES))
    return fields


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Prepared plan differs from the pinned combined 4000-hand Slumbot experiment")
    original.validate_plan(dict(original.fixed_contract(), **{key: plan[key] for key in DESTINATION_FIELDS}))
    cloud.validate_destination(plan["source_uri"], plan["uri"])
    if plan["uri"] != original.DEFAULT_BUCKET + "/" + plan["job_name"]:
        raise ValueError("Combined balanced-flop Slumbot output must use the fixed Praxis experiment bucket")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.combined_flop_slumbot_cloud",
        "--workspace", "/workspace/combined-flop-slumbot", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"], "--workers", str(config.WORKERS),
        "--threads", str(config.SOLVER_THREADS), "--task-max-seconds", str(cloud.TASK_MAX_SECONDS)]
    runtime = bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${COMBINED_FLOP_SLUMBOT_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$COMBINED_FLOP_SLUMBOT_WORKER_PID\" 2>/dev/null; "
        "wait \"$COMBINED_FLOP_SLUMBOT_WORKER_PID\"; fi; exit 143' TERM")
    setup_start = runtime.index("apt-get -o")
    setup_end = runtime.index(shlex.join(worker) + "\n")
    setup = runtime[setup_start:setup_end]
    # Bound package installation as well as the Python-side setup/preflight.
    # Keep the publication/log exit trap in the parent shell. A timed-out setup
    # process group is killed and never reaches the live benchmark command.
    runtime = (runtime[:setup_start]
        + f'COMBINED_FLOP_SETUP_REMAINING=$(({cloud.SETUP_MAX_SECONDS} - $(date +%s) + COMBINED_FLOP_SLUMBOT_TASK_STARTED_UNIX))\n'
        + 'if [ "$COMBINED_FLOP_SETUP_REMAINING" -le 15 ]; then exit 124; fi\n'
        + 'timeout --signal=TERM --kill-after=15s "$((COMBINED_FLOP_SETUP_REMAINING - 15))s" /bin/bash -s <<\'HUNL_COMBINED_FLOP_SLUMBOT_SETUP\'\n'
        + 'set -Eeuo pipefail\n' + setup + 'HUNL_COMBINED_FLOP_SLUMBOT_SETUP\n'
        + 'export PATH="/workspace/venv/bin:$PATH"\ncd /workspace/coordinator\n'
        + runtime[setup_end:])
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nCOMBINED_FLOP_SLUMBOT_WORKER_PID=$!\nwait "$COMBINED_FLOP_SLUMBOT_WORKER_PID"\n')
    script = ('set -Eeuo pipefail\n'
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export COMBINED_FLOP_SLUMBOT_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        f"timeout --signal=TERM --kill-after=15s {cloud.TASK_MAX_SECONDS - 15}s /bin/bash -s <<'HUNL_COMBINED_FLOP_SLUMBOT_RUNTIME'\n"
        + runtime + "HUNL_COMBINED_FLOP_SLUMBOT_RUNTIME\n")
    job = job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=cloud.TASK_MAX_SECONDS, labels={"purpose": "hunl-p368-combined-flop-slumbot"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=config.CPU_MILLI, memoryMib=config.MEMORY_MIB)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = config.MACHINE_TYPE
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def verify_source_archive(path):
    required = {
        "hunl_escher/combined_flop_slumbot.py", "hunl_escher/combined_flop_slumbot_cloud.py",
        "hunl_escher/combined_flop_slumbot_config.py", "hunl_escher/combined_flop_slumbot_policy.py",
        "hunl_escher/combined_balanced_flop_search.py",
        "hunl_escher/balanced_flop_search.py", "hunl_escher/balanced_flop_rollouts.py",
        "hunl_escher/balanced_flop_admission.py", "hunl_escher/balanced_flop_buckets.py",
        "hunl_escher/flop_solver.py", "hunl_escher/flop_kernel.cpp",
        "hunl_escher/combined_flop_slumbot_preflight.py", "hunl_escher/combined_search.py",
        "hunl_escher/combined_range_search.py", "hunl_escher/combined_kernel.cpp",
        "hunl_escher/parallel_search.py", "hunl_escher/parallel_range_search.py",
        "hunl_escher/parallel_kernel.cpp", "hunl_escher/range_search.py",
    }
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)) or any(not member.isfile() for member in members):
            raise ValueError("Source archive must contain unique regular files")
        if not required.issubset(names):
            raise ValueError("Source archive is missing combined balanced-flop Slumbot experiment modules")
        for name, expected in config.TESTED_SOURCE_HASHES.items():
            packed = archive.extractfile("hunl_escher/" + name)
            if packed is None or hashlib.sha256(packed.read()).hexdigest() != expected:
                raise ValueError("Source archive changed a tested combined-search implementation: " + name)


def submission_commands(directory, plan):
    return original.submission_commands(directory, plan)


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name,
        uri=original.DEFAULT_BUCKET + "/" + run_name, source_sha256="0" * 64,
        interpretation="Private fixed-sample benchmark of frozen P368 with the exact CombinedBalancedFlopPolicy candidate prepared in hunl-p368-sweep-isolation-20261218 revision 2 against Slumbot: 4000 fresh main hands, no pilot, no retries, four anonymous sessions. The 1048576-round ceiling, throughput optimisation, coordinated 48-card river sweep and 60-second inclusive decision budget remain unchanged. Balanced flop keeps the tested support/stability admission and P368 continuation portfolio; it does not evaluate nested combined search. The reference comparison is prepared, not a measured performance result. Incomplete samples and unpaired historical comparisons are identified explicitly.",
        runtime_rationale="Four simultaneous hands each use a disjoint 12-vCPU team on one c4-standard-48. Each candidate session owns ten single-threaded continuation workers on the same affinity set; their work occurs on flop, separately from the turn/river native team. A shared atomic hand queue avoids static quota tails; Torch/BLAS remain single-threaded and serialized paced HTTP requests preserve private sessions. Concurrent offline preflight gates correctness, deadlines, affinity and complete supported updates. Historical late-street rates are diagnostic only. Balanced flop adds decision work, so no validated completion estimate is inherited from the original combined benchmark. Setup cap 3h; scored play cap 18h; inclusive task cap 21h, retaining 900 seconds for publication. Partial samples are summarized without extra hands or automatic extension.",
        cleanup="Batch releases worker resources after its sole task. Private analytical results and token-free action audits persist in Cloud Storage. No training, automatic task retries, automatic launch, extension, chat monitor or public leaderboard registration.")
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
        raise ValueError("Prepared combined balanced-flop Slumbot plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared combined balanced-flop Slumbot bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded combined balanced-flop Slumbot configuration")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate combined balanced-flop Slumbot run")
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
