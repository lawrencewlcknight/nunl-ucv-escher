#!/usr/bin/env python3
"""Prepare twelve hours of combined balanced-flop search versus added preflop search."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import shlex
import sys
import tarfile

import launch_parallel_search as original
from hunl_escher import preflop_search_cloud as cloud

DEFAULT_RUN_NAME = "hunl-p368-preflop-search-20261218"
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
        preflight_revision=1, preparation_revision=1,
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
        resident_rollout_pools_per_match=2, rollout_pools_execute_sequentially=True,
        resident_rollout_children_per_match=20,
        preflop_certified_strategy_reuse="identical public history, actor, legal menu and normalized exact-combination beliefs for both players within 1e-12",
        offline_learning_counts_as_live_learning=False,
        preparation_is_blueprint_or_neural_training=False,
        actual_play_opponent_model="frozen P368 plus committed search likelihoods",
        allocation_selected_before_play=True, allocation_selection_uses_poker_scores=False,
        task_max_seconds=cloud.TASK_MAX_SECONDS, setup_max_seconds=cloud.SETUP_MAX_SECONDS,
        preflight_max_seconds=cloud.PREFLIGHT_MAX_SECONDS,
        preparation_max_seconds=cloud.PREPARATION_MAX_SECONDS,
        preparation_artifact_publication_max_seconds=cloud.ARTIFACT_PUBLICATION_MAX_SECONDS,
        preparation_artifact_publication="create-only manifest-declared files, verified SHA256, manifest last, excluded from analytical downloads",
        preparation_required_before_scoring=True, frozen_preparation_artifact_required=True,
        offline_preparation_has_separate_budget=True,
        auxiliary_preparation_is_scored_hand_data=False,
        worker_initialization_max_seconds=cloud.WORKER_INITIALIZATION_MAX_SECONDS,
        scored_play_seconds=cloud.PLAY_SECONDS, play_starts_after_all_workers_ready=True,
        finalization_reserve_seconds=cloud.FINALIZATION_RESERVE_SECONDS,
        task_budget_includes="up to 1h setup, up to 4h offline preparation, 45min engineering qualification, up to 30min worker initialization, exactly 12h scored play, 30min shutdown/summary/publication, and 15min bounded preparation-artifact publication",
        candidate_policy="PreflopSearchPolicy", control_policy="CombinedBalancedFlopPolicy",
        candidate_arm="preflop", control_arm="balanced_flop",
        shared_solver="CombinedRangeSearch resident throughput engine",
        isolated_component="preflop search",
        historical_results_pooled=False, pilot_groups=0, exploratory=True,
        time_censored_completed_pairs_descriptive=True,
        common_late_iteration_ceiling=cloud.COMMON_LATE_ITERATIONS,
        previous_parallel_late_iteration_ceiling=65536,
        common_ceiling_rationale="Both agents receive 1048576 iterations so 60-second decisions, including finalization, determine the computational allowance instead of the old 65536 ceiling.",
        protected_output_uris=list(cloud.PROTECTED_OUTPUT_URIS),
        native_verification_required=["sweep", "flop", "balanced_continuations", "preflop_continuations"],
        preflight_pass_required=True, admission_gate_passed_required=True,
        quality_gate_failure_starts_no_play=True,
        candidate_minimum_full_sweeps=64, control_minimum_full_sweeps=64,
        common_minimum_learning_updates=64,
        admission_rationale="Both arms retain the combined solver's 64-complete-sweep admission and board-coverage gates. Both arms retain balanced flop deployment gates; candidate preflop deployment additionally requires the tested branch-support, effective-sample-size and strategy-stability checks; failure preserves P368. These are not convergence guarantees.",
        common_public_cards_per_sweep=48, common_updates_per_complete_sweep=1,
        sweep_profile_frozen=True, incomplete_sweeps_discarded=True,
        retained_late_average_delay=16, retained_blueprint_prior_iterations=64,
        admission_threshold_is_convergence_guarantee=False,
        shared_optimizations=["resident learning tables", "persistent native worker team",
            "live/staging buffer switch instead of full-array commit copies",
            "coalesced dispatch and work-dependent task granularity"],
        candidate_only_change="preflop current-round search with 169 starting-hand classes, exact-combination ranges/blockers, reusable validated continuation estimates, parallel fresh rollouts and conservative support/stability admission",
        matched_turn_and_river_solver=True, matched_river_solver=True,
        unchanged_early_policy="control frozen P368 preflop; both arms identical balanced flop",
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
        raise ValueError("Prepared plan differs from the pinned 12h-play preflop-search experiment")
    original.validate_plan(original_plan(plan))
    cloud.validate_destination(plan["source_uri"], plan["uri"])
    if plan["uri"] != original.DEFAULT_BUCKET + "/" + plan["job_name"]:
        raise ValueError("Preflop-search output must use the fixed Praxis experiment bucket")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.preflop_search_cloud",
        "--workspace", "/workspace/preflop-search", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"],
        "--task-max-seconds", str(cloud.TASK_MAX_SECONDS)]
    runtime = original.bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${PREFLOP_SEARCH_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$PREFLOP_SEARCH_WORKER_PID\" 2>/dev/null; "
        "wait \"$PREFLOP_SEARCH_WORKER_PID\"; fi; exit 143' TERM")
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nPREFLOP_SEARCH_WORKER_PID=$!\nwait "$PREFLOP_SEARCH_WORKER_PID"\n')
    script = ('set -Eeuo pipefail\n'
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export PREFLOP_SEARCH_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        "timeout --signal=TERM --kill-after=15s 68385s /bin/bash -s <<'HUNL_PREFLOP_SEARCH_RUNTIME'\n"
        + runtime + "HUNL_PREFLOP_SEARCH_RUNTIME\n")
    job = original.job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=cloud.TASK_MAX_SECONDS, labels={"purpose": "hunl-p368-preflop-search"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=24000, memoryMib=84000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-24"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def verify_source_archive(path):
    required = {
        "hunl_escher/combined_balanced_flop_search.py", "hunl_escher/combined_search.py",
        "hunl_escher/combined_range_search.py",
        "hunl_escher/preflop_search_preflight.py", "hunl_escher/preflop_search_evaluate.py",
        "hunl_escher/preflop_search_cloud.py",
        "hunl_escher/preflop_search.py", "hunl_escher/preflop_search_config.py",
        "hunl_escher/preflop_preparation.py", "hunl_escher/preflop_rollouts.py",
        "hunl_escher/preflop_artifacts.py", "hunl_escher/preflop_validation.py",
        "hunl_escher/preflop_equity.py", "hunl_escher/data/preflop_equity_v1.json",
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
            raise ValueError("Source archive is missing preflop-search experiment modules")


def submission_commands(directory, plan):
    return original.submission_commands(directory, plan)


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name,
        uri=original.DEFAULT_BUCKET + "/" + run_name, source_sha256="0" * 64,
        interpretation="Fresh fixed-time study: twelve hours of scored play begins only after bounded offline preparation, engineering qualification and all match workers are ready. Both agents use frozen P368 with balanced flop search, advanced search, the compiled parallel throughput-optimised solver and coordinated 48-river sweeps. Only the candidate adds current-round preflop search. The exact deployed postflop algorithms and settings, 60-second inclusive decision budget, and 1048576 late iteration ceiling remain matched. Complete certified preflop strategies may be reused only at identical public histories, actors, legal menus and exact beliefs. Offline warm priors/payoff cache are frozen before independent quality checks; no scored outcomes train the preparation. Four hidden continuation choices (P368 plus fold/call/raise biases) approximate rather than exactly reproduce the deployed postflop policy. All complete seat-swapped duplicate pairs enter the main estimate; no pilot, fixed hand target, historical pooling or score-dependent stopping. Partial pairs are recorded separately. Timed completed-pair confidence intervals are descriptive because hand duration can affect inclusion.",
        runtime_rationale="One c4-standard-24 runs two matches with twelve native threads each on disjoint CPU sets. Each match has separate ten-child preflop and ten-child flop pools; only the current street's pool is active, and late-street native search runs at different decisions. Idle pools retain memory without adding CPU allocation. A 19-hour task cap includes one hour bootstrap/verification, four hours bounded offline preparation, 45 minutes engineering preflight, thirty minutes worker initialization, twelve hours play, thirty minutes shutdown/summary/publication and fifteen minutes bounded preparation-artifact publication. Setup or qualification failure never silently shortens the requested play window. Queue/provisioning time is additional.",
        cleanup="At the play deadline cancel in-flight play, stop and verify match workers and all rollout descendants, summarize complete and incomplete samples, upload allowlisted analytics, then exit. Google Batch releases the sole worker VM. No retries, automatic extension, chat monitor, blueprint training or external benchmark. Only the bounded auxiliary preflop preparation is new learning. Prior runs and frozen P368 remain read-only.")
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
        raise ValueError("Prepared preflop-search plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared preflop-search bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded preflop-search configuration")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate preflop-search run")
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
