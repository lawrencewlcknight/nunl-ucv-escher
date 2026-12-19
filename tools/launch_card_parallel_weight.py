#!/usr/bin/env python3
"""Prepare twelve hours of paired card-parallel turn-mixture play on one c4-standard-48."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import shlex
import sys
import tarfile

import launch_parallel_search as original
from hunl_escher import card_parallel_weight_cloud as cloud

DEFAULT_RUN_NAME = "hunl-p368-card-parallel-weight-20261219"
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
    fields.update(experiment=cloud.EXPERIMENT, runtime_revision=1,
        project=original.DEFAULT_PROJECT, region=original.DEFAULT_REGION,
        service_account=original.DEFAULT_SERVICE_ACCOUNT,
        evaluation_design=dict(cloud.EVALUATION_DESIGN),
        configurations=cloud.policy_configurations(), fresh_groups=None, total_hands=None,
        machine="c4-standard-48", cpu_milli=48000, memory_mib=168000,
        workers=3, native_threads_per_worker=16, card_workers=4,
        selected_layout=dict(workers=3, threads=16),
        allocation_selected_before_play=True, allocation_selection_uses_poker_scores=False,
        task_max_seconds=cloud.TASK_MAX_SECONDS, setup_max_seconds=cloud.SETUP_MAX_SECONDS,
        preflight_max_seconds=cloud.PREFLIGHT_MAX_SECONDS,
        worker_initialization_max_seconds=cloud.WORKER_INITIALIZATION_MAX_SECONDS,
        setup_includes_worker_initialization=True,
        scored_play_seconds=cloud.PLAY_SECONDS, play_starts_after_all_workers_ready=True,
        finalization_reserve_seconds=cloud.FINALIZATION_RESERVE_SECONDS,
        task_budget_includes="up to 3h setup including engineering qualification and up to 30min worker initialization; exactly 12h scored play; 1h shutdown, summary and publication reserve",
        candidate_policy="CardParallelWeightPolicy", control_policy="CardParallelWeightPolicy",
        candidate_arm="sweep_dependent", control_arm="fixed",
        sole_config_difference="turn_weighting", candidate_turn_mixture="N/(N+64)",
        control_turn_mixture=.875, fixed_river_mixture=1.,
        candidate_work_unit="completed coordinated 48-card two-seat turn sweeps",
        historical_results_pooled=False, pilot_groups=0, exploratory=True,
        time_censored_completed_pairs_descriptive=True,
        common_late_iteration_ceiling=cloud.COMMON_LATE_ITERATIONS,
        common_ceiling_rationale="Both agents receive 1048576 iterations so the same 60-second inclusive decision limit determines their computational allowance.",
        protected_output_uris=list(cloud.PROTECTED_OUTPUT_URIS),
        native_verification_required=["card_parallel"],
        preflight_pass_required=True, admission_gate_passed_required=True,
        quality_gate_failure_starts_no_play=True,
        candidate_minimum_full_sweeps=64, control_minimum_full_sweeps=64,
        public_cards_per_sweep=48, updates_per_complete_sweep=1,
        sweep_profile_frozen=True, incomplete_sweeps_discarded=True,
        retained_late_average_delay=16, retained_blueprint_prior_iterations=64,
        admission_threshold_is_convergence_guarantee=False,
        unchanged_early_policy="frozen P368 preflop and flop",
        cpu_affinity="topology-aware disjoint match allocations; same allocation for both arms",
        assignment="persistent match workers with dynamic whole-duplicate-pair assignment",
        clock_limit_stops_inflight_play=True, no_new_hands_after_deadline=True,
        automatic_summary=True, verified_worker_shutdown_required=True,
        provisioning_and_queue_time_additional=True,
        automatic_launch=False, automatic_extension=False, automatic_monitor=False,
        training=False, slumbot=False, automatic_job_retries=False,
        idempotent_storage_retry_budget_seconds=120,
        private_analytical_outputs_preserved=True,
        download_files=list(cloud.DOWNLOAD_FILES))
    return fields


def original_plan(plan):
    return dict(original.fixed_contract(), **{key: plan[key] for key in DESTINATION_FIELDS})


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Prepared plan differs from the pinned 12h-play card-parallel-weight experiment")
    original.validate_plan(original_plan(plan))
    cloud.validate_destination(plan["source_uri"], plan["uri"])
    if plan["uri"] != original.DEFAULT_BUCKET + "/" + plan["job_name"]:
        raise ValueError("Card-parallel-weight output must use the fixed Praxis experiment bucket")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.card_parallel_weight_cloud",
        "--workspace", "/workspace/card-parallel-weight", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"],
        "--task-max-seconds", str(cloud.TASK_MAX_SECONDS)]
    runtime = original.bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${CARD_PARALLEL_WEIGHT_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$CARD_PARALLEL_WEIGHT_WORKER_PID\" 2>/dev/null; "
        "wait \"$CARD_PARALLEL_WEIGHT_WORKER_PID\"; fi; exit 143' TERM")
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nCARD_PARALLEL_WEIGHT_WORKER_PID=$!\nwait "$CARD_PARALLEL_WEIGHT_WORKER_PID"\n')
    script = ('set -Eeuo pipefail\n'
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export CARD_PARALLEL_WEIGHT_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        "timeout --signal=TERM --kill-after=15s 57585s /bin/bash -s <<'HUNL_CARD_PARALLEL_WEIGHT_RUNTIME'\n"
        + runtime + "HUNL_CARD_PARALLEL_WEIGHT_RUNTIME\n")
    job = original.job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=cloud.TASK_MAX_SECONDS, labels={"purpose": "hunl-p368-card-parallel-weight"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=48000, memoryMib=168000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-48"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def verify_source_archive(path):
    required = {
        "pyproject.toml", "README.md",
        "hunl_escher/card_parallel_weight_search.py",
        "hunl_escher/card_parallel_weight_preflight.py",
        "hunl_escher/card_parallel_weight_evaluate.py",
        "hunl_escher/card_parallel_weight_cloud.py",
        "hunl_escher/card_parallel_search.py", "hunl_escher/card_parallel_range_search.py",
        "hunl_escher/card_parallel_kernel.cpp", "hunl_escher/combined_search.py",
        "hunl_escher/combined_range_search.py", "hunl_escher/combined_affinity.py",
        "hunl_escher/parallel_search.py", "hunl_escher/parallel_range_search.py",
        "hunl_escher/parallel_kernel.cpp", "hunl_escher/throughput_range_search.py",
        "hunl_escher/throughput_kernel.cpp", "hunl_escher/combined_kernel.cpp",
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
            raise ValueError("Source archive is missing card-parallel-weight experiment modules")


def submission_commands(directory, plan):
    return original.submission_commands(directory, plan)


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name,
        uri=original.DEFAULT_BUCKET + "/" + run_name, source_sha256="0" * 64,
        interpretation="Fresh paired fixed-time comparison: candidate turn weight N/(N+64), where N is complete coordinated 48-card sweeps, versus control fixed turn weight 0.875. Both use CardParallelWeightConfig, differing only in turn_weighting, and fixed river weight 1.0. Twelve hours of scored play begins only after qualification and all match workers are ready. Complete duplicate pairs contribute to the main estimate; incomplete work is recorded. No pilot, fixed hand target, historical pooling or score-dependent stopping. Time-censored completed-pair estimates and intervals are descriptive.",
        runtime_rationale="One c4-standard-48 runs three paired matches with sixteen native threads and four card contexts each. The 16-hour cap includes up to three hours for all bootstrap, verification, qualification and worker initialization; twelve hours scored play; one hour for shutdown, summary and publication. Initialization receives at most thirty minutes and the remaining setup allowance. Setup exhaustion never shortens play. Queue/provisioning time is additional.",
        cleanup="At the play deadline cancel in-flight play, stop and verify workers, summarize complete and incomplete samples, publish allowlisted private analytics, then exit. Google Batch releases the sole worker VM. No job retries, automatic extension, chat monitor, training or Slumbot. Prior runs and frozen P368 remain read-only.")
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
        raise ValueError("Prepared card-parallel-weight plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared card-parallel-weight bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded card-parallel-weight configuration")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate card-parallel-weight run")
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
