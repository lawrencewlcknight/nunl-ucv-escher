#!/usr/bin/env python3
"""Prepare twenty-four hours of expanded-tree search versus combined search on c4-standard-24."""
from __future__ import annotations

import argparse
import json
import hashlib
import io
from pathlib import Path
import subprocess
import shlex
import sys
import tarfile

import launch_parallel_search as original
from hunl_escher import expanded_tree_cloud as cloud

DEFAULT_RUN_NAME = "hunl-p368-expanded-tree-search-20261221"
DEFAULT_OUTPUT = Path("outputs") / ("cloud-" + DEFAULT_RUN_NAME)
DESTINATION_FIELDS = ("project", "region", "service_account", "job_name", "uri", "source_sha256")
SOURCE_OBJECTS = original.SOURCE_OBJECTS
digest = original.digest
plan_digest = original.plan_digest
SOURCE_MANIFEST_NAME = "source_integrity.json"
OUTPUT_BUCKET = "gs://praxis-citron-391817-fhp-escher-results"
BUCKET_LOCATION = "EUROPE-WEST1"
verify_remote_manifest = original.verify_remote_manifest
verify_empty_prefix = original.verify_empty_prefix


def fixed_contract():
    fields = original.fixed_contract()
    fields.update(experiment=cloud.EXPERIMENT, runtime_revision=1,
        project=original.DEFAULT_PROJECT, region=original.DEFAULT_REGION,
        service_account=original.DEFAULT_SERVICE_ACCOUNT,
        output_bucket=OUTPUT_BUCKET, bucket_location=BUCKET_LOCATION,
        bucket_location_type="region", bucket_location_verified_at_submission=True,
        evaluation_design=dict(cloud.EVALUATION_DESIGN),
        configurations=cloud.policy_configurations(), fresh_groups=None, total_hands=None,
        machine="c4-standard-24", cpu_milli=24000, memory_mib=84000,
        physical_memory_gib=90, workers=2, native_threads_per_worker=12,
        selected_layout=dict(workers=2, threads=12),
        allocation_selected_before_play=True, allocation_selection_uses_poker_scores=False,
        task_max_seconds=cloud.TASK_MAX_SECONDS, setup_max_seconds=cloud.SETUP_MAX_SECONDS,
        preflight_max_seconds=cloud.PREFLIGHT_MAX_SECONDS,
        worker_initialization_max_seconds=cloud.WORKER_INITIALIZATION_MAX_SECONDS,
        setup_includes_worker_initialization=True,
        scored_play_seconds=cloud.PLAY_SECONDS, play_starts_after_all_workers_ready=True,
        finalization_reserve_seconds=cloud.FINALIZATION_RESERVE_SECONDS,
        task_budget_includes="up to 3h setup including engineering qualification and up to 30min worker initialization; exactly 24h scored play; 1h shutdown, summary and publication reserve",
        candidate_policy="ExpandedTreeSearchPolicy", control_policy="CombinedSearchPolicy",
        candidate_arm="expanded_tree", control_arm="combined",
        treatment="Expand every distinct legal canonical P368 action throughout turn and river below the existing two-raise cap, plus a longer candidate allowance and larger per-solver memory cap",
        complete_action_coverage_required=True, incomplete_action_coverage_fallback="full P368",
        action_coverage_scope="every expanded decision node for all compatible private holdings, subject to unchanged two-raise cap",
        all_canonical_p368_actions_below_raise_cap=True, future_tree_complete=False,
        arbitrary_chip_bets_enumerated=False, unlimited_raises=False,
        future_river_policy_initialization="unchanged uniform initialization",
        raise_cap_semantics="at most two aggressive actions (bets or raises) from the searched root per street, resetting on a future street; cap-boundary nodes retain fold/check-call only",
        candidate_finalization_reserve_seconds=15.,
        candidate_finalization_reserve_inside_decision_allowance=True,
        decision_soft_limit_seconds={"expanded_tree":300., "combined":60.},
        decision_watchdog_seconds={"expanded_tree":330., "combined":75.},
        per_solver_memory_gib={"expanded_tree":32, "combined":16},
        comparison_scope="deployable agent comparison: tree size, decision allowance and memory allowance differ; not an isolated action-menu or matched-compute causal test",
        planning_hand_estimate=1200, planning_hand_range=[900,1500],
        hand_estimate_is_guarantee=False,
        shared_turn_mixture="N/(N+64)", retained_river_certificate_behavior=True,
        candidate_work_unit="completed coordinated 48-card two-seat turn sweeps",
        historical_results_pooled=False, pilot_groups=0, exploratory=True,
        time_censored_completed_pairs_descriptive=True,
        common_late_iteration_ceiling=cloud.COMMON_LATE_ITERATIONS,
        protected_output_uris=list(cloud.PROTECTED_OUTPUT_URIS),
        native_verification_required=["combined", "expanded_tree"],
        preflight_pass_required=True, admission_gate_passed_required=True,
        throughput_gate_enabled=False, quality_gate_failure_starts_no_play=True,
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
        source_integrity_manifest=SOURCE_MANIFEST_NAME,
        download_files=list(cloud.DOWNLOAD_FILES))
    return fields


def original_plan(plan):
    return dict(original.fixed_contract(), **{key: plan[key] for key in DESTINATION_FIELDS})


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Prepared plan differs from the pinned 24h-play expanded-tree-search experiment")
    original.validate_plan(original_plan(plan))
    cloud.validate_destination(plan["source_uri"], plan["uri"])
    if not plan["job_name"].startswith("hunl-p368-expanded-tree-search-"):
        raise ValueError("Expanded-tree-search jobs require their own experiment name prefix")
    if plan["uri"] != original.DEFAULT_BUCKET + "/" + plan["job_name"]:
        raise ValueError("Expanded-tree-search output must use the fixed Praxis experiment bucket")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.expanded_tree_cloud",
        "--workspace", "/workspace/expanded-tree-search", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"],
        "--task-max-seconds", str(cloud.TASK_MAX_SECONDS)]
    runtime = original.bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log /workspace/batch-exit.json",
        "timeout 60s gcloud storage cp /workspace/batch-exit.json")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${EXPANDED_TREE_SEARCH_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$EXPANDED_TREE_SEARCH_WORKER_PID\" 2>/dev/null; "
        "wait \"$EXPANDED_TREE_SEARCH_WORKER_PID\"; fi; exit 143' TERM")
    # Bound apt/pip/download/native setup itself, not merely later admission.
    # A child shell isolates the timeout's process group. Re-establish only
    # its intended environment/cwd changes before starting the Python worker;
    # the worker still measures the original setup deadline, including init.
    setup_start = runtime.index("apt-get ")
    setup_end = runtime.index(shlex.join(worker) + "\n")
    setup = runtime[setup_start:setup_end]
    bounded_setup = (
        'EXPANDED_TREE_SETUP_REMAINING=$((EXPANDED_TREE_SEARCH_TASK_STARTED_UNIX + '
        + str(cloud.SETUP_MAX_SECONDS) + ' - $(date +%s)))\n'
        'if [ "$EXPANDED_TREE_SETUP_REMAINING" -le 15 ]; then exit 124; fi\n'
        'timeout --signal=TERM --kill-after=15s "$((EXPANDED_TREE_SETUP_REMAINING - 15))s" '
        "/bin/bash -s <<'HUNL_EXPANDED_TREE_SETUP'\n"
        'set -Eeuo pipefail\n' + setup + "HUNL_EXPANDED_TREE_SETUP\n"
        'export PATH="/workspace/venv/bin:$PATH"\n'
        'cd /workspace/coordinator\n')
    runtime = runtime[:setup_start] + bounded_setup + runtime[setup_end:]
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nEXPANDED_TREE_SEARCH_WORKER_PID=$!\nwait "$EXPANDED_TREE_SEARCH_WORKER_PID"\n')
    script = ('set -Eeuo pipefail\n'
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export EXPANDED_TREE_SEARCH_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        "timeout --signal=TERM --kill-after=15s 100785s /bin/bash -s <<'HUNL_EXPANDED_TREE_SEARCH_RUNTIME'\n"
        + runtime + "HUNL_EXPANDED_TREE_SEARCH_RUNTIME\n")
    job = original.job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=cloud.TASK_MAX_SECONDS, labels={"purpose": "hunl-p368-expanded-tree-search"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=24000, memoryMib=84000)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "c4-standard-24"
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def source_archive(repository, destination):
    """Allowlist source and bind exact bytes in an embedded integrity manifest."""
    repository, records = Path(repository), {}
    with tarfile.open(destination, "w:gz") as archive:
        paths = [repository / name for name in ("pyproject.toml", "README.md")]
        for package in ("hunl_escher", "unbiased_escher", "adaptive_escher", "vr_deep_cfr"):
            paths.extend(path for path in sorted((repository / package).rglob("*"))
                if path.is_file() and not path.is_symlink()
                and path.suffix in (".py", ".json", ".cpp", ".h", ".hpp"))
        for path in paths:
            if path.is_symlink():
                raise ValueError("Source archive cannot include symbolic links")
            name, contents = path.relative_to(repository).as_posix(), path.read_bytes()
            records[name] = hashlib.sha256(contents).hexdigest()
            info = archive.gettarinfo(str(path), arcname=name)
            archive.addfile(info, io.BytesIO(contents))
        encoded = (json.dumps(dict(schema="hunl-runtime-source-integrity-v1", files=records),
            sort_keys=True, indent=2) + "\n").encode()
        info = tarfile.TarInfo(SOURCE_MANIFEST_NAME)
        info.size, info.mode = len(encoded), 0o600
        archive.addfile(info, io.BytesIO(encoded))


def verify_source_archive(path):
    required = {
        "pyproject.toml", "README.md", SOURCE_MANIFEST_NAME,
        "hunl_escher/expanded_tree_search.py", "hunl_escher/expanded_tree_range_search.py",
        "hunl_escher/expanded_tree_preflight.py", "hunl_escher/expanded_tree_evaluate.py",
        "hunl_escher/expanded_tree_cloud.py", "hunl_escher/combined_search.py",
        "hunl_escher/combined_range_search.py", "hunl_escher/combined_affinity.py",
        "hunl_escher/combined_kernel.cpp", "hunl_escher/parallel_search.py",
        "hunl_escher/parallel_range_search.py", "hunl_escher/parallel_kernel.cpp",
        "hunl_escher/range_search.py", "hunl_escher/river_sweep_range_search.py",
        "hunl_escher/throughput_search_evaluate.py",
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
                    or (name not in ("pyproject.toml", "README.md", SOURCE_MANIFEST_NAME)
                        and (parsed.parts[0] not in packages or parsed.suffix not in suffixes))):
                raise ValueError("Source archive contains a path outside the source allowlist")
        if not required.issubset(names):
            raise ValueError("Source archive is missing expanded-tree-search experiment modules")
        manifest = json.loads(archive.extractfile(SOURCE_MANIFEST_NAME).read())
        if (manifest.get("schema") != "hunl-runtime-source-integrity-v1"
                or set(manifest.get("files", {})) != set(names) - {SOURCE_MANIFEST_NAME}):
            raise ValueError("Source archive integrity manifest has incomplete coverage")
        for name, expected in manifest["files"].items():
            if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected:
                raise ValueError("Source archive integrity mismatch: " + name)


def submission_commands(directory, plan):
    return original.submission_commands(directory, plan)


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name,
        uri=original.DEFAULT_BUCKET + "/" + run_name, source_sha256="0" * 64,
        interpretation="Fresh paired fixed-time comparison: expanded canonical P368 menus at every turn/river decision node below the unchanged two-raise cap versus current combined throughput-plus-river-sweeps. Candidate has 300 seconds and 32 GiB solver accounting cap; control has 60 seconds and 16 GiB. Both retain dynamic deployment, river certificates, uniform future-policy initialization and frozen preflop/flop P368. This tests the complete candidate, not the isolated causal effect of menu expansion. Twenty-four hours of scoring starts after qualification and all match workers are ready. Complete duplicate pairs contribute, incomplete work is recorded. No pilot, fixed hand target, historical pooling or score-dependent stopping; time-censored intervals are descriptive.",
        runtime_rationale="One c4-standard-24 runs two paired matches with twelve native threads each and 90 GiB physical RAM (84,000 MiB Batch allocation). Candidate and control solve sequentially within each match, so the two candidate solver accounting caps total at most 64 GiB; Python/native overhead is additional and measured. The 28-hour cap includes up to three hours setup, twenty-four hours scored play, and one hour shutdown, summary and publication. Initialization receives at most thirty minutes and the remaining setup allowance. Setup exhaustion never shortens play. Queue/provisioning time is additional. About 1200 hands, with a provisional 900–1500 range, is a planning estimate only.",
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
        raise ValueError("Prepared expanded-tree-search plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared expanded-tree-search bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded expanded-tree-search configuration")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def verify_bucket_location(plan):
    result = subprocess.run(["gcloud", "storage", "buckets", "describe", plan["output_bucket"],
        "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    metadata = json.loads(result.stdout)
    if (metadata.get("location", "").upper() != BUCKET_LOCATION or
            metadata.get("location_type", metadata.get("locationType", "")).lower() != "region"):
        raise ValueError("Output bucket must be regional EUROPE-WEST1; no objects staged or job submitted")
    return metadata


def submit_prepared(directory):
    plan = validate_prepared(directory)
    verify_bucket_location(plan)
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate expanded-tree-search run")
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
