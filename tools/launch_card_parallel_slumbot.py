#!/usr/bin/env python3
"""Prepare card-parallel P368 search's private 4,000-hand Slumbot job."""
from __future__ import annotations

import argparse
import hashlib
import json
import io
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

import launch_parallel_search as original
from batch_runtime import bootstrap, job_spec
from hunl_escher import card_parallel_slumbot_cloud as cloud
from hunl_escher import card_parallel_slumbot_config as config

DEFAULT_RUN_NAME = "hunl-p368-card-parallel-slumbot-20261219"
DEFAULT_OUTPUT = Path("outputs") / ("cloud-" + DEFAULT_RUN_NAME)
SOURCE_OBJECTS = original.SOURCE_OBJECTS
DESTINATION_FIELDS = ("project", "region", "service_account", "job_name", "uri", "source_sha256")
digest = original.digest
plan_digest = original.plan_digest
verify_remote_manifest = original.verify_remote_manifest
verify_empty_prefix = original.verify_empty_prefix


def fixed_contract():
    fields = original.fixed_contract()
    fields.pop("evaluation_design")
    fields.pop("configurations")
    fields.update(experiment=cloud.EXPERIMENT, runtime_revision=1,
        project=original.DEFAULT_PROJECT, region=original.DEFAULT_REGION,
        service_account=original.DEFAULT_SERVICE_ACCOUNT,
        machine=config.MACHINE_TYPE, machine_vcpus=config.MACHINE_VCPUS,
        cpu_milli=config.CPU_MILLI, memory_mib=config.MEMORY_MIB,
        cpu_affinity_mode=config.CPU_AFFINITY_MODE,
        workers=config.WORKERS, native_threads_per_worker=config.SOLVER_THREADS,
        card_workers=config.CARD_WORKERS,
        fixed_turn_mixture=config.FIXED_TURN_MIXTURE, fixed_river_mixture=config.FIXED_RIVER_MIXTURE,
        total_native_threads=config.WORKERS * config.SOLVER_THREADS,
        benchmark_design=config.experiment_design(), search_configuration=config.search_configuration(),
        tested_source_verification=config.verify_tested_sources(),
        policy_class="CardParallelSearchPolicy", solver_class="CardParallelRangeSearch",
        total_hands=config.TOTAL_HANDS, pilot_hands=0,
        hand_assignment="atomic global queue; no fixed per-worker quotas or replacements",
        benchmark_max_seconds=config.BENCHMARK_SECONDS, task_max_seconds=cloud.TASK_MAX_SECONDS,
        setup_max_seconds=cloud.SETUP_MAX_SECONDS,
        publication_reserve_seconds=cloud.PUBLICATION_RESERVE_SECONDS,
        decision_soft_limit_seconds=config.DECISION_SOFT_LIMIT_SECONDS,
        decision_watchdog_seconds=config.DECISION_LIMIT_SECONDS,
        protected_output_uris=list(cloud.PROTECTED_OUTPUT_URIS),
        native_verification_required=True, private_slumbot_session=True,
        source_integrity_manifest=config.SOURCE_MANIFEST_NAME,
        scaling_comparison=dict(threads=[12,16], concurrent_positions=3, seconds=60, order="AB/BA", admission="correctness_only"),
        throughput_gate_enabled=False, reference_rate_comparison="diagnostic_only",
        anonymous_session=True, global_max_http_in_flight=1,
        minimum_request_interval_seconds=.5, automatic_game_request_retries=0,
        runtime_estimate_hours=[14, 17], scored_play_estimate_hours=[13, 15],
        runtime_estimate_validated=False,
        runtime_estimate_caveat="Unvalidated planning estimate: the previous 4000-hand four-session run took approximately 9.5h, giving about 12.7h at three sessions before changed trajectories and setup. Card-parallel throughput and 12-versus-16-vCPU scaling are reporting-only; live layout and fixed mixture do not adapt to results.",
        provisioning_and_queue_time_additional=True,
        automatic_launch=False, automatic_extension=False, automatic_monitor=False,
        task_budget_includes="bootstrap, dependencies, policy download, compilation, verification, Slumbot play and publication",
        download_files=list(cloud.DOWNLOAD_FILES), private_audit_files=list(cloud.AUDIT_FILES))
    return fields


def validate_plan(plan):
    if any(plan.get(key) != value for key, value in fixed_contract().items()):
        raise ValueError("Prepared plan differs from the pinned card-parallel 4000-hand Slumbot experiment")
    original.validate_plan(dict(original.fixed_contract(), **{key: plan[key] for key in DESTINATION_FIELDS}))
    cloud.validate_destination(plan["source_uri"], plan["uri"])
    if plan["uri"] != original.DEFAULT_BUCKET + "/" + plan["job_name"]:
        raise ValueError("Card-parallel Slumbot output must use the fixed Praxis experiment bucket")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.card_parallel_slumbot_cloud",
        "--workspace", "/workspace/card-parallel-slumbot", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"], "--workers", str(config.WORKERS),
        "--threads", str(config.SOLVER_THREADS), "--task-max-seconds", str(cloud.TASK_MAX_SECONDS)]
    runtime = bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log", "timeout 60s gcloud storage cp /workspace/batch-run.log")
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${CARD_PARALLEL_SLUMBOT_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$CARD_PARALLEL_SLUMBOT_WORKER_PID\" 2>/dev/null; "
        "wait \"$CARD_PARALLEL_SLUMBOT_WORKER_PID\"; fi; exit 143' TERM")
    setup_start = runtime.index("apt-get -o")
    setup_end = runtime.index(shlex.join(worker) + "\n")
    setup = runtime[setup_start:setup_end]
    # Bound package installation as well as the Python-side setup/preflight.
    # Keep the publication/log exit trap in the parent shell. A timed-out setup
    # process group is killed and never reaches the live benchmark command.
    runtime = (runtime[:setup_start]
        + f'CARD_PARALLEL_SETUP_REMAINING=$(({cloud.SETUP_MAX_SECONDS} - $(date +%s) + CARD_PARALLEL_SLUMBOT_TASK_STARTED_UNIX))\n'
        + 'if [ "$CARD_PARALLEL_SETUP_REMAINING" -le 15 ]; then exit 124; fi\n'
        + 'timeout --signal=TERM --kill-after=15s "$((CARD_PARALLEL_SETUP_REMAINING - 15))s" /bin/bash -s <<\'HUNL_CARD_PARALLEL_SLUMBOT_SETUP\'\n'
        + 'set -Eeuo pipefail\n' + setup + 'HUNL_CARD_PARALLEL_SLUMBOT_SETUP\n'
        + 'export PATH="/workspace/venv/bin:$PATH"\ncd /workspace/coordinator\n'
        + runtime[setup_end:])
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nCARD_PARALLEL_SLUMBOT_WORKER_PID=$!\nwait "$CARD_PARALLEL_SLUMBOT_WORKER_PID"\n')
    script = ('set -Eeuo pipefail\n'
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export CARD_PARALLEL_SLUMBOT_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        f"timeout --signal=TERM --kill-after=15s {cloud.TASK_MAX_SECONDS - 15}s /bin/bash -s <<'HUNL_CARD_PARALLEL_SLUMBOT_RUNTIME'\n"
        + runtime + "HUNL_CARD_PARALLEL_SLUMBOT_RUNTIME\n")
    job = job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=cloud.TASK_MAX_SECONDS, labels={"purpose": "hunl-p368-card-parallel-slumbot"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=config.CPU_MILLI, memoryMib=config.MEMORY_MIB)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = config.MACHINE_TYPE
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def source_archive(repository, output):
    """Archive only source files and bind their exact bytes in a manifest."""
    repository = Path(repository)
    records = {}
    with tarfile.open(output, "w:gz") as archive:
        paths = [repository / name for name in ("pyproject.toml", "README.md")]
        for package in ("hunl_escher", "unbiased_escher", "adaptive_escher", "vr_deep_cfr"):
            paths.extend(path for path in sorted((repository / package).rglob("*"))
                         if path.is_file() and not path.is_symlink()
                         and path.suffix in (".py", ".json", ".cpp", ".h", ".hpp"))
        for path in paths:
            name = str(path.relative_to(repository))
            contents = path.read_bytes()
            records[name] = hashlib.sha256(contents).hexdigest()
            info = archive.gettarinfo(str(path), arcname=name)
            info.size = len(contents)
            archive.addfile(info, io.BytesIO(contents))
        encoded = (json.dumps(dict(schema="hunl-runtime-source-integrity-v1", files=records),
                              indent=2, sort_keys=True) + "\n").encode()
        info = tarfile.TarInfo(config.SOURCE_MANIFEST_NAME)
        info.size = len(encoded)
        info.mode = 0o600
        archive.addfile(info, io.BytesIO(encoded))


def verify_source_archive(path):
    required = {
        "hunl_escher/card_parallel_slumbot.py", "hunl_escher/card_parallel_slumbot_cloud.py",
        "hunl_escher/card_parallel_slumbot_config.py", "hunl_escher/card_parallel_slumbot_policy.py",
        "hunl_escher/card_parallel_slumbot_preflight.py", "hunl_escher/card_parallel_search.py",
        "hunl_escher/card_parallel_range_search.py", "hunl_escher/card_parallel_kernel.cpp",
        "hunl_escher/combined_search.py", "hunl_escher/combined_range_search.py",
        "hunl_escher/combined_kernel.cpp", "hunl_escher/combined_affinity.py",
        "hunl_escher/parallel_kernel.cpp", "hunl_escher/range_search.py",
        config.SOURCE_MANIFEST_NAME,
    }
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if (len(names) != len(set(names)) or any(not member.isfile() for member in members)
                or any(Path(name).is_absolute() or ".." in Path(name).parts for name in names)):
            raise ValueError("Source archive must contain unique safe regular files")
        if not required.issubset(names):
            raise ValueError("Source archive is missing card-parallel Slumbot experiment modules")
        for name, expected in config.TESTED_SOURCE_HASHES.items():
            packed = archive.extractfile("hunl_escher/" + name)
            if packed is None or hashlib.sha256(packed.read()).hexdigest() != expected:
                raise ValueError("Source archive changed a frozen card-parallel dependency: " + name)
        manifest = json.loads(archive.extractfile(config.SOURCE_MANIFEST_NAME).read())
        if (manifest.get("schema") != "hunl-runtime-source-integrity-v1"
                or set(manifest.get("files", {})) != set(names) - {config.SOURCE_MANIFEST_NAME}):
            raise ValueError("Source archive integrity manifest has incomplete coverage")
        for name, expected in manifest["files"].items():
            if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected:
                raise ValueError("Source archive integrity mismatch: " + name)


def submission_commands(directory, plan):
    return original.submission_commands(directory, plan)


def build_bundle(output=DEFAULT_OUTPUT, *, run_name=DEFAULT_RUN_NAME):
    plan = dict(fixed_contract(), job_name=run_name,
        uri=original.DEFAULT_BUCKET + "/" + run_name, source_sha256="0" * 64,
        interpretation="Private 4000-hand benchmark of frozen P368 with CardParallelSearchPolicy against Slumbot: zero pilot, three anonymous sessions, existing preflop/flop blueprint, compiled throughput solver with concurrent ordered 48-card river sweeps. Accepted turn candidates use fixed search mixture .875 and river candidates 1.0; conservative fallback remains. Historical Slumbot comparisons are unpaired and cannot isolate card parallelism from the mixture change. Offline identical-position 12/16-vCPU scaling does not select the live layout.",
        runtime_rationale="Three concurrent hands each receive a disjoint topology-aware 16-vCPU team on one c4-standard-48. Four concurrent card jobs share each team's fixed thread budget. Fixed-position AB/BA scaling compares 12 and 16 threads with three concurrent positions and 60-second deadlines; correctness and cancellation gate play, throughput does not. An atomic hand queue avoids static tails; Torch/BLAS stay single-threaded and HTTP is serialized/paced. Estimated scored play 13–15h, roughly 14–17h overall excluding scheduling; full sustained CPU utilization is not assumed. Setup cap3h + scoring cap24h + publication reserve1h = task cap28h.",
        cleanup="Batch releases worker resources after one task. Private analytical results and token-free audits persist in Cloud Storage. No training, task retries, automatic launch/extension, chat monitor or public leaderboard registration.")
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
        raise ValueError("Prepared card-parallel Slumbot plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared card-parallel Slumbot bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded card-parallel Slumbot configuration")
    if plan.get("commands") != submission_commands(directory, plan):
        raise ValueError("Prepared submission commands changed")
    return plan


def submit_prepared(directory):
    plan = validate_prepared(directory)
    verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in json.loads(result.stdout)):
        raise ValueError("Batch job already exists; do not submit a duplicate card-parallel Slumbot run")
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
