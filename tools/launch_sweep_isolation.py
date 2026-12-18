#!/usr/bin/env python3
"""Prepare twelve hours of combined search versus added balanced flop search."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import shlex
import sys
import tarfile

import launch_parallel_search as original
from hunl_escher import sweep_isolation_cloud as cloud

DEFAULT_RUN_NAME = "hunl-p368-sweep-isolation-20261218"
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
    fields.update(experiment=cloud.EXPERIMENT, runtime_revision=2,
        preflight_revision=3,
        blueprint_reference_comparison="normalized_reference_against_unmodified_played_row",
        project=original.DEFAULT_PROJECT, region=original.DEFAULT_REGION,
        service_account=original.DEFAULT_SERVICE_ACCOUNT,
        evaluation_design=dict(cloud.EVALUATION_DESIGN),
        configurations_by_threads={"12": cloud.policy_configurations(12)},
        configurations=cloud.policy_configurations(12), fresh_groups=None, total_hands=None,
        machine="c4-standard-24", cpu_milli=24000, memory_mib=84000,
        workers=2, native_threads_per_worker=12,
        fixed_layout=dict(workers=2, threads=12),
        candidate_rollout_workers_per_match=10,
        rollout_workers_share_match_cpu_set=True,
        allocation_selected_before_play=True, allocation_selection_uses_poker_scores=False,
        task_max_seconds=cloud.TASK_MAX_SECONDS, setup_max_seconds=cloud.SETUP_MAX_SECONDS,
        preflight_max_seconds=cloud.PREFLIGHT_MAX_SECONDS,
        worker_initialization_max_seconds=cloud.WORKER_INITIALIZATION_MAX_SECONDS,
        scored_play_seconds=cloud.PLAY_SECONDS, play_starts_after_all_workers_ready=True,
        finalization_reserve_seconds=cloud.FINALIZATION_RESERVE_SECONDS,
        task_budget_includes="up to 3h setup including bounded engineering qualification, up to 30min worker initialization, exactly 12h scored play, and 30min shutdown, summary and publication reserve",
        candidate_policy="CombinedBalancedFlopPolicy", control_policy="CombinedSearchPolicy",
        candidate_arm="balanced_flop", control_arm="combined",
        shared_solver="CombinedRangeSearch resident throughput engine",
        isolated_component="balanced flop search",
        historical_results_pooled=False, pilot_groups=0, exploratory=True,
        time_censored_completed_pairs_descriptive=True,
        common_late_iteration_ceiling=cloud.COMMON_LATE_ITERATIONS,
        previous_parallel_late_iteration_ceiling=65536,
        common_ceiling_rationale="Both agents receive 1048576 iterations so 60-second decisions, including finalization, determine the computational allowance instead of the old 65536 ceiling.",
        protected_output_uris=list(cloud.PROTECTED_OUTPUT_URIS),
        native_verification_required=["sweep", "flop", "balanced_continuations"],
        preflight_pass_required=True, admission_gate_passed_required=True,
        quality_gate_failure_starts_no_play=True,
        candidate_minimum_full_sweeps=64, control_minimum_full_sweeps=64,
        common_minimum_learning_updates=64,
        admission_rationale="Both arms retain the combined solver's 64-complete-sweep admission and board-coverage gates. Candidate flop deployment additionally requires the tested branch-support, effective-sample-size and strategy-stability checks; failure preserves P368. These are not convergence guarantees.",
        common_public_cards_per_sweep=48, common_updates_per_complete_sweep=1,
        sweep_profile_frozen=True, incomplete_sweeps_discarded=True,
        retained_late_average_delay=16, retained_blueprint_prior_iterations=64,
        admission_threshold_is_convergence_guarantee=False,
        shared_optimizations=["resident learning tables", "persistent native worker team",
            "live/staging buffer switch instead of full-array commit copies",
            "coalesced dispatch and work-dependent task granularity"],
        candidate_only_change="tested balanced flop search, with parallel continuations, stratified private-hand sampling, potential-aware buckets and branch-specific support/stability admission",
        matched_turn_and_river_solver=True, matched_river_solver=True,
        unchanged_early_policy="frozen P368 preflop; control also uses P368 on flop",
        continuation_model="Four continuation choices: P368 plus fold-, call- and raise-biased policies, without nested combined turn/river search",
        continuation_model_matches_live_late_search=False,
        cpu_affinity="topology-aware disjoint match allocations; same allocation for both agents",
        assignment="persistent match workers with dynamic whole-duplicate-pair assignment",
        clock_limit_stops_inflight_play=True, rollout_descendants_stopped_required=True,
        no_new_hands_after_deadline=True,
        automatic_summary=True, verified_worker_shutdown_required=True,
        provisioning_and_queue_time_additional=True,
        automatic_launch=False, automatic_extension=False, automatic_monitor=False,
        download_files=list(cloud.DOWNLOAD_FILES))
    return fields


def original_plan(plan):
    return dict(original.fixed_contract(), **{key: plan[key] for key in DESTINATION_FIELDS})


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Prepared plan differs from the pinned 12h-play sweep-isolation experiment")
    original.validate_plan(original_plan(plan))
    cloud.validate_destination(plan["source_uri"], plan["uri"])
    if plan["uri"] != original.DEFAULT_BUCKET + "/" + plan["job_name"]:
        raise ValueError("Sweep-isolation output must use the fixed Praxis experiment bucket")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.sweep_isolation_cloud",
        "--workspace", "/workspace/sweep-isolation", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"],
        "--task-max-seconds", str(cloud.TASK_MAX_SECONDS)]
    runtime = original.bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${SWEEP_ISOLATION_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$SWEEP_ISOLATION_WORKER_PID\" 2>/dev/null; "
        "wait \"$SWEEP_ISOLATION_WORKER_PID\"; fi; exit 143' TERM")
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nSWEEP_ISOLATION_WORKER_PID=$!\nwait "$SWEEP_ISOLATION_WORKER_PID"\n')
    script = ('set -Eeuo pipefail\n'
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export SWEEP_ISOLATION_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        "timeout --signal=TERM --kill-after=15s 57585s /bin/bash -s <<'HUNL_SWEEP_ISOLATION_RUNTIME'\n"
        + runtime + "HUNL_SWEEP_ISOLATION_RUNTIME\n")
    job = original.job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=cloud.TASK_MAX_SECONDS, labels={"purpose": "hunl-p368-sweep-isolation"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=24000, memoryMib=84000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-24"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def verify_source_archive(path):
    required = {
        "hunl_escher/combined_balanced_flop_search.py", "hunl_escher/combined_search.py",
        "hunl_escher/combined_range_search.py",
        "hunl_escher/sweep_isolation_preflight.py", "hunl_escher/sweep_isolation_evaluate.py",
        "hunl_escher/sweep_isolation_cloud.py",
        "hunl_escher/parallel_search.py", "hunl_escher/parallel_range_search.py",
        "hunl_escher/parallel_kernel.cpp",
        "hunl_escher/throughput_range_search.py", "hunl_escher/throughput_kernel.cpp",
        "hunl_escher/combined_kernel.cpp", "hunl_escher/combined_affinity.py",
        "hunl_escher/balanced_flop_search.py", "hunl_escher/balanced_flop_rollouts.py",
        "hunl_escher/balanced_flop_admission.py", "hunl_escher/balanced_flop_buckets.py",
        "hunl_escher/balanced_flop_validation.py", "hunl_escher/balanced_flop_evaluate.py",
        "hunl_escher/balanced_flop_cloud.py", "hunl_escher/flop_search_cloud.py",
        "hunl_escher/flop_search.py", "hunl_escher/flop_rollouts.py",
        "hunl_escher/flop_solver.py", "hunl_escher/flop_kernel.cpp",
    }
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if len(names) != len(set(names)) or any(not member.isfile() for member in members):
            raise ValueError("Source archive must contain unique regular files")
        if not required.issubset(names):
            raise ValueError("Source archive is missing sweep-isolation experiment modules")


def submission_commands(directory, plan):
    return original.submission_commands(directory, plan)


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name,
        uri=original.DEFAULT_BUCKET + "/" + run_name, source_sha256="0" * 64,
        interpretation="Amended fresh fixed-time study, runtime revision 2: twelve hours of scored play begins only after engineering qualification and all match workers are ready. Both agents use frozen P368 with advanced search, the compiled parallel throughput-optimised solver and coordinated 48-river sweeps. Only the candidate adds the tested balanced flop search; the control plays P368 on flop. Preflop, live turn/river engine and settings, 60-second decision budget including finalization, and 1048576 late iteration ceiling remain matched. Candidate rollout continuations have four choices: P368 plus fold-, call- and raise-biased policies, not nested combined search, so their values approximate the deployed late-street policy. All complete seat-swapped duplicate pairs enter the main estimate, with no pilot, fixed hand target, historical pooling or score-dependent stopping. Partial pairs are recorded separately. Timed completed-pair confidence intervals are descriptive because hand duration can affect inclusion.",
        runtime_rationale="One c4-standard-24 runs two matches with twelve native threads each on disjoint CPU sets. Each candidate has ten persistent rollout worker processes sharing its match CPU set; flop rollout work and native late-street solving occur at different decisions. The fixed layout preserves the tested balanced-flop allocation. A 16-hour task cap includes up to three hours of bootstrap/verification/preflight, up to thirty minutes worker initialization, twelve hours play, and thirty minutes for shutdown, summary and publication. Setup failure never silently shortens the requested play window. Queue/provisioning time is additional.",
        cleanup="At the play deadline cancel in-flight play, stop and verify match workers and all rollout descendants, summarize complete and incomplete samples, upload allowlisted analytics, then exit. Google Batch releases the sole worker VM. No retries, automatic extension, chat monitor, training or external benchmark. Prior runs and frozen P368 remain read-only.")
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
        raise ValueError("Prepared sweep-isolation plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared sweep-isolation bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded sweep-isolation configuration")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate sweep-isolation run")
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
