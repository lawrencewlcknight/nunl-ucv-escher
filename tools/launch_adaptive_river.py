#!/usr/bin/env python3
"""Prepare a fresh 1,000-hand P368 adaptive-river comparison; submit only explicitly."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import shlex
import sys
import tarfile

import launch_parallel_search as original
from hunl_escher import adaptive_river_cloud as cloud

DEFAULT_RUN_NAME = "hunl-p368-adaptive-river-search-20261217"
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
        configurations=cloud.policy_configurations(), fresh_groups=500, total_hands=1000,
        machine="c4-standard-24", cpu_milli=24000, memory_mib=84000,
        workers=2, native_threads_per_worker=12, task_max_seconds=cloud.TASK_MAX_SECONDS,
        preflight_max_seconds=cloud.PREFLIGHT_MAX_SECONDS,
        task_budget_includes="bootstrap, dependencies, policy download, compilation, verification, engineering preflight, main evaluation and publication",
        candidate_policy="AdaptiveRiverSearchPolicy", control_policy="AdaptiveRiverSearchPolicy(adaptive_enabled=False)",
        historical_results_pooled=False, pilot_groups=0, exploratory=True,
        common_late_iteration_ceiling=cloud.COMMON_LATE_ITERATIONS,
        previous_parallel_late_iteration_ceiling=65536,
        common_ceiling_rationale="Both arms receive 1048576 rounds to avoid the old 65536 ceiling limiting fast native decisions. The candidate alone adds incremental river stopping checks. Turn allowances, sampling and admission are unchanged.",
        protected_output_uris=list(cloud.PROTECTED_OUTPUT_URIS),
        native_verification_required=["parallel"],
        preflight_pass_required=True, admission_gate_passed_required=True,
        quality_gate_failure_starts_no_play=True,
        adaptive_first_check_iterations=1024, adaptive_check_growth=2,
        adaptive_absolute_nash_conv_bb=.01, adaptive_max_root_total_variation=.01,
        adaptive_consecutive_qualified_comparisons=2,
        stopping_checks_deployed_root_mixture=True,
        stopping_checks_all_plausible_private_holdings=True,
        stopping_depends_on_actual_private_hand=False,
        certificate_root_action_support="All legal root actions; omitted search actions receive P368 continuations for diagnostic best responses only",
        current_river_certificate_is_full_game_guarantee=False,
        turn_budget_reallocated=False, turn_minimum_sampled_updates=512,
        common_turn_probe_seconds=[10., 20., 40.],
        public_cards_per_turn_update=1, incomplete_updates_discarded=True,
        retained_late_average_delay=16, retained_blueprint_prior_iterations=64,
        stopping_thresholds_are_predeclared_engineering_choices=True,
        engineering_target_river_compute_reduction=.5,
        runtime_estimate_hours=[8, 10], provisioning_and_queue_time_additional=True,
        automatic_launch=False, automatic_extension=False, automatic_monitor=False,
        download_files=list(cloud.DOWNLOAD_FILES))
    return fields


def original_plan(plan):
    return dict(original.fixed_contract(), **{key: plan[key] for key in DESTINATION_FIELDS})


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Prepared plan differs from the pinned fresh 1000-hand adaptive-river experiment")
    original.validate_plan(original_plan(plan))
    cloud.validate_destination(plan["source_uri"], plan["uri"])
    if plan["uri"] != original.DEFAULT_BUCKET + "/" + plan["job_name"]:
        raise ValueError("Adaptive-river output must use the fixed Praxis experiment bucket")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.adaptive_river_cloud",
        "--workspace", "/workspace/adaptive-river-search", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"], "--workers", "2", "--threads", "12",
        "--task-max-seconds", str(cloud.TASK_MAX_SECONDS)]
    runtime = original.bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${ADAPTIVE_RIVER_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$ADAPTIVE_RIVER_WORKER_PID\" 2>/dev/null; "
        "wait \"$ADAPTIVE_RIVER_WORKER_PID\"; fi; exit 143' TERM")
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nADAPTIVE_RIVER_WORKER_PID=$!\nwait "$ADAPTIVE_RIVER_WORKER_PID"\n')
    script = ('set -Eeuo pipefail\n'
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export ADAPTIVE_RIVER_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        "timeout --signal=TERM --kill-after=15s 43185s /bin/bash -s <<'HUNL_ADAPTIVE_RIVER_RUNTIME'\n"
        + runtime + "HUNL_ADAPTIVE_RIVER_RUNTIME\n")
    job = original.job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=cloud.TASK_MAX_SECONDS, labels={"purpose": "hunl-p368-adaptive-river-search"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=24000, memoryMib=84000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-24"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def verify_source_archive(path):
    required = {
        "hunl_escher/adaptive_river_search.py",
        "hunl_escher/adaptive_river_certificate.py",
        "hunl_escher/adaptive_river_preflight.py", "hunl_escher/adaptive_river_evaluate.py",
        "hunl_escher/adaptive_river_cloud.py",
        "hunl_escher/parallel_search.py", "hunl_escher/parallel_range_search.py",
        "hunl_escher/parallel_kernel.cpp",
    }
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)) or any(not member.isfile() for member in members):
            raise ValueError("Source archive must contain unique regular files")
        if not required.issubset(names):
            raise ValueError("Source archive is missing adaptive-river experiment modules")


def submission_commands(directory, plan):
    return original.submission_commands(directory, plan)


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name,
        uri=original.DEFAULT_BUCKET + "/" + run_name, source_sha256="0" * 64,
        interpretation="Fresh exploratory comparison of 500 duplicate pairs (1000 hands), seed 20261221, with no pilot or historical pooling. AdaptiveRiverSearchPolicy checks river solves at geometric iteration checkpoints, stopping only after two qualified consecutive policy-change comparisons across plausible holdings and an absolute restricted-game certificate at most 0.01 bb for the deployed root mixture. The control disables adaptive stopping in the same instrumented policy and uses its full allowance unless the shared iteration ceiling binds. Both retain frozen P368 preflop/flop, identical sampled turn updates and turn admission, 60-second decisions and a common 1048576 late-iteration ceiling. Saved river compute is not reassigned to earlier turns. Average delay 16 and blueprint prior 64 are unchanged. This tests efficiency and strength, not full-game convergence or equivalence. Partial time-censored samples are descriptive.",
        runtime_rationale="One c4-standard-24 runs two matches, each with 12 native solver threads and one Torch/BLAS thread. Provisional estimate 8–10 hours plus provisioning/queue time, subject to measured search throughput and preflight gates. The 12-hour task cap includes setup, compilation, a bounded 30-minute preflight, evaluation and the final 900-second publication reserve. No guarantee all 1000 hands complete.",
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
        raise ValueError("Prepared adaptive-river plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared adaptive-river bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded adaptive-river configuration")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate adaptive-river run")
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
