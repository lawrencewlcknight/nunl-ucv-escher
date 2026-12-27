#!/usr/bin/env python3
"""Prepare either frozen combined or sweep-only private P368 Slumbot benchmark."""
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
from hunl_escher import sweep_slumbot_cloud as cloud
from hunl_escher import sweep_slumbot_config as config

DEFAULT_RUN_NAMES = dict(config.RUN_NAMES)
BUCKET_LOCATION = "EUROPE-WEST1"
OUTPUT_BUCKET = "gs://praxis-citron-391817-fhp-escher-results"
OUTPUT_PREFIX = OUTPUT_BUCKET + "/hunl"
SOURCE_OBJECTS = original.SOURCE_OBJECTS
SOURCE_MANIFEST_NAME = "source_integrity.json"
FROZEN_ARCHIVE_SHA256 = "58a6a4920d30761e5d8a252b5ca7defe22b2b988edfdf8a36e9e5168816b269f"
FROZEN_OVERLAY = Path(__file__).resolve().parents[1] / "experiments/frozen/combined-slumbot-20261218-r2"
FROZEN_FILES = ("combined_range_search.py", "combined_kernel.cpp", "combined_search_evaluate.py")
HISTORY_OBJECTS = {name: dict(uri=config.HISTORY_SOURCES[name],
    generation=str(config.HISTORICAL_GENERATIONS[name]),
    size=config.HISTORICAL_SIZES[name], sha256=checksum)
    for name, checksum in config.HISTORICAL_FILES.items()}
DESTINATION_FIELDS = ("project", "region", "service_account", "job_name", "uri", "source_sha256")
digest = original.digest
plan_digest = original.plan_digest
verify_remote_manifest = original.verify_remote_manifest
verify_empty_prefix = original.verify_empty_prefix


def download_files(variant):
    config.validate_variant(variant)
    combined_only = {"historical_source_verification.json", "benchmark/cumulative_report.json"}
    return [name for name in cloud.DOWNLOAD_FILES
            if variant == "combined" or name not in combined_only]


def frozen_source_verification(repository=None):
    """Verify portable historical overlays without editing working-tree modules."""
    repository = Path(__file__).resolve().parents[1] if repository is None else Path(repository)
    manifest = json.loads((FROZEN_OVERLAY / "manifest.json").read_text())
    if (manifest.get("schema") != "hunl-frozen-source-overlay-v1"
            or manifest.get("source_archive_sha256") != FROZEN_ARCHIVE_SHA256
            or manifest.get("reference_run") != config.REFERENCE_RUN
            or set(manifest.get("files", {})) != set(FROZEN_FILES)):
        raise ValueError("Frozen historical source-overlay provenance changed")
    actual = {}
    for name, expected in config.TESTED_SOURCE_HASHES.items():
        source = FROZEN_OVERLAY / name if name in FROZEN_FILES else repository / "hunl_escher" / name
        if source.is_symlink():
            raise ValueError("Frozen source cannot be a symbolic link: " + name)
        contents = source.read_bytes()
        actual[name] = hashlib.sha256(contents).hexdigest()
        if actual[name] != expected:
            raise ValueError("Frozen historical solver source changed: " + name)
        if name in FROZEN_FILES and manifest["files"][name] != dict(
                sha256=expected, size=len(contents), archive_member="hunl_escher/" + name):
            raise ValueError("Frozen source-overlay manifest changed: " + name)
    return dict(status="VERIFIED", reference_run=config.REFERENCE_RUN,
                reference_source_archive_sha256=FROZEN_ARCHIVE_SHA256,
                source_overlays=list(FROZEN_FILES), implementation_sha256=actual)


def fixed_contract(variant):
    variant = config.validate_variant(variant)
    fields = original.fixed_contract()
    fields.pop("evaluation_design")
    fields.pop("configurations")
    design = config.experiment_design(variant)
    fields.update(experiment=cloud.EXPERIMENT, runtime_revision=1, variant=variant,
        project=original.DEFAULT_PROJECT, region=original.DEFAULT_REGION,
        service_account=original.DEFAULT_SERVICE_ACCOUNT,
        output_bucket=OUTPUT_BUCKET, bucket_location=BUCKET_LOCATION,
        bucket_location_type="region", bucket_location_verified_at_submission=True,
        machine=config.MACHINE_TYPE, machine_vcpus=config.MACHINE_VCPUS,
        cpu_milli=config.CPU_MILLI, memory_mib=config.MEMORY_MIB,
        cpu_affinity_mode=config.CPU_AFFINITY_MODE,
        workers=config.WORKERS, native_threads_per_worker=config.SOLVER_THREADS,
        total_native_threads=config.WORKERS * config.SOLVER_THREADS,
        benchmark_design=design, search_configuration=config.search_configuration(variant),
        tested_source_verification=frozen_source_verification(),
        policy_class=design["policy_class"], solver_class=design["solver_class"],
        total_hands=config.TOTAL_HANDS, pilot_hands=0,
        hand_assignment="global settled-hand target with fresh deals after discards",
        benchmark_max_seconds=config.BENCHMARK_SECONDS, task_max_seconds=cloud.TASK_MAX_SECONDS,
        setup_max_seconds=cloud.SETUP_MAX_SECONDS,
        publication_reserve_seconds=cloud.PUBLICATION_RESERVE_SECONDS,
        decision_soft_limit_seconds=config.DECISION_SOFT_LIMIT_SECONDS,
        decision_watchdog_seconds=config.DECISION_LIMIT_SECONDS,
        protected_output_uris=list(cloud.PROTECTED_OUTPUT_URIS),
        native_verification_required=True, private_slumbot_session=True,
        source_integrity_manifest=SOURCE_MANIFEST_NAME,
        frozen_overlay_source_archive_sha256=FROZEN_ARCHIVE_SHA256,
        throughput_gate_enabled=False, reference_rate_comparison="diagnostic_only",
        anonymous_session=True, global_max_http_in_flight=1,
        minimum_request_interval_seconds=.5, automatic_game_request_retries=0,
        action_seed=config.action_seed(variant),
        historical_objects=HISTORY_OBJECTS if variant == "combined" else {},
        cumulative_target_hands=(16000 if config.EXTEND_16K else 8000) if variant == "combined" else None,
        cumulative_history_is_separate_from_fresh_sample=True,
        runtime_estimate_hours=[10,12], runtime_estimate_validated=False,
        runtime_estimate_caveat="Unvalidated estimate from the previous 9.5-hour combined run; sweep-only throughput and highcpu memory bandwidth may change duration. Both jobs use the same four-by-twelve layout and 60-second decision allowance.",
        sequencing="Run jobs sequentially; HTTP pacing is global within each job, not between independent jobs",
        provisioning_and_queue_time_additional=True,
        automatic_launch=False, automatic_extension=False, automatic_monitor=False,
        task_budget_includes="bootstrap, dependencies, policy download, compilation, verification, Slumbot play and publication",
        download_files=download_files(variant), private_audit_files=list(cloud.AUDIT_FILES))
    if config.EXTEND_16K:
        fields.update(runtime_estimate_hours=[18, 24],
                      runtime_estimate_caveat="Extrapolated from the previous 4000-hand C4 run. N4D throughput may differ. Queue and setup are additional.")
    if config.RESUME_16K:
        fields.update(runtime_estimate_hours=[1, 2],
                      runtime_estimate_caveat="5446 hands took 12.4 hours on this N4D layout. Queue, setup and publication are additional.")
    if config.C4_RETURN:
        fields.update(cumulative_target_hands=20000, runtime_estimate_hours=[9, 11],
            runtime_estimate_caveat="The previous C4 highcpu match took about 9.3 hours of scoring. Queue, setup and publication are additional.",
            hardware_reference=config.FIRST_EXTENSION, benchmark_wrapper_sha256=config.c4.WRAPPERS,
            historical_solver_archive_sha256=config.c4.SOURCE_SHA256)
        if (fields["expected_policy_sha256"] != config.c4.PIN["policy_sha256"]
                or fields["setup_max_seconds"] != 10800 or fields["benchmark_max_seconds"] != 64800
                or fields["task_max_seconds"] != 75600):
            raise ValueError("C4 checkpoint or time limits differ from the reference")
    return fields


def validate_plan(plan):
    variant = config.validate_variant(plan.get("variant"))
    expected = fixed_contract(variant)
    # Earlier prepared bundles already contain the pinned evaluator in their source.
    # They predate the need to restore it from the archive during preparation.
    if (not config.EXTENSION_PROFILE and plan.get("tested_source_verification", {}).get("source_overlays")
            == list(FROZEN_FILES[:-1])):
        expected["tested_source_verification"]["source_overlays"] = list(FROZEN_FILES[:-1])
    if any(plan.get(key) != value for key, value in expected.items()):
        raise ValueError("Prepared plan differs from the pinned sweep Slumbot experiment")
    original.validate_plan(dict(original.fixed_contract(), **{key: plan[key] for key in DESTINATION_FIELDS}))
    cloud.validate_destination(plan["source_uri"], plan["uri"])
    if plan["uri"] != OUTPUT_PREFIX + "/" + plan["job_name"]:
        raise ValueError("Sweep Slumbot output must use the fixed regional Praxis experiment bucket")
    stem = "hunl-p368-combined-slumbot-extension-" if variant == "combined" else "hunl-p368-river-sweep-slumbot-"
    if config.EXTENSION_PROFILE and plan["job_name"] != DEFAULT_RUN_NAMES["combined"]:
        raise ValueError("The follow-up has a dedicated job and output prefix")
    if not config.C4_RETURN and "-c4-return-" in plan["job_name"]:
        raise ValueError("The C4 return requires HUNL_COMBINED_EXTENSION=c4-return")
    if not config.RESUME_16K and plan["job_name"] == config.INTERRUPTED_RUN + "-r3":
        raise ValueError("The continuation requires HUNL_COMBINED_EXTENSION=resume-496")
    if not plan["job_name"].startswith(stem):
        raise ValueError("Job name must identify the selected sweep Slumbot variant")


def make_job(plan):
    validate_plan(plan)
    worker = ["python", "-m", "hunl_escher.sweep_slumbot_cloud",
        "--workspace", "/workspace/sweep-slumbot", "--source-uri", plan["source_uri"],
        "--output-uri", plan["uri"], "--variant", plan["variant"], "--workers", str(config.WORKERS),
        "--threads", str(config.SOLVER_THREADS), "--task-max-seconds", str(cloud.TASK_MAX_SECONDS)]
    if config.EXTENSION_PROFILE:
        worker = ["env", "HUNL_COMBINED_EXTENSION=" + config.EXTENSION_PROFILE, *worker]
    script = benchmark_script(plan, worker)
    job = job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=cloud.TASK_MAX_SECONDS, labels={"purpose": "hunl-p368-sweep-slumbot"})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(cpuMilli=config.CPU_MILLI, memoryMib=config.MEMORY_MIB)
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = config.MACHINE_TYPE
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def benchmark_script(plan, worker, *, upload_log=True):
    """Bound installation and forward termination to the live coordinator."""
    runtime = bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("for attempt in 1 2 3 4;", "for attempt in 1 2;")
    runtime = runtime.replace('[ "$attempt" = 4 ]', '[ "$attempt" = 2 ]')
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log",
        "timeout 60s gcloud storage cp" + (" /workspace/batch-run.log" if upload_log else ""))
    runtime = runtime.replace("trap 'exit 143' TERM",
        "trap 'set +e; if [ -n \"${SWEEP_SLUMBOT_WORKER_PID:-}\" ]; then "
        "kill -TERM \"$SWEEP_SLUMBOT_WORKER_PID\" 2>/dev/null; "
        "wait \"$SWEEP_SLUMBOT_WORKER_PID\"; fi; exit 143' TERM")
    setup_start = runtime.index("apt-get -o")
    setup_end = runtime.index(shlex.join(worker) + "\n")
    setup = runtime[setup_start:setup_end]
    # Bound package installation as well as the Python-side setup/preflight.
    # Keep the publication/log exit trap in the parent shell. A timed-out setup
    # process group is killed and never reaches the live benchmark command.
    runtime = (runtime[:setup_start]
        + f'SWEEP_SETUP_REMAINING=$(({cloud.SETUP_MAX_SECONDS} - $(date +%s) + SWEEP_SLUMBOT_TASK_STARTED_UNIX))\n'
        + 'if [ "$SWEEP_SETUP_REMAINING" -le 15 ]; then exit 124; fi\n'
        + 'timeout --signal=TERM --kill-after=15s "$((SWEEP_SETUP_REMAINING - 15))s" /bin/bash -s <<\'HUNL_SWEEP_SLUMBOT_SETUP\'\n'
        + 'set -Eeuo pipefail\n' + setup + 'HUNL_SWEEP_SLUMBOT_SETUP\n'
        + 'export PATH="/workspace/venv/bin:$PATH"\ncd /workspace/coordinator\n'
        + runtime[setup_end:])
    runtime = runtime.replace(shlex.join(worker) + "\n", shlex.join(worker)
        + ' &\nSWEEP_SLUMBOT_WORKER_PID=$!\nwait "$SWEEP_SLUMBOT_WORKER_PID"\n')
    script = ('set -Eeuo pipefail\n'
        'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
        'export SWEEP_SLUMBOT_TASK_STARTED_UNIX="$(date +%s)"\n'
        "umask 077\n"
        f"timeout --signal=TERM --kill-after=15s {plan['task_max_seconds'] - 15}s /bin/bash -s <<'HUNL_SWEEP_SLUMBOT_RUNTIME'\n"
        + runtime + "HUNL_SWEEP_SLUMBOT_RUNTIME\n")
    return script


def source_archive(repository, output):
    """Archive only source files and bind their exact bytes in a manifest."""
    repository = Path(repository)
    frozen_source_verification(repository)
    records = {}
    with tarfile.open(output, "w:gz") as archive:
        paths = [repository / name for name in ("pyproject.toml", "README.md")]
        for package in ("hunl_escher", "unbiased_escher", "adaptive_escher", "vr_deep_cfr"):
            paths.extend(path for path in sorted((repository / package).rglob("*"))
                         if path.is_file() and not path.is_symlink()
                         and path.suffix in (".py", ".json", ".cpp", ".h", ".hpp"))
        for path in paths:
            name = str(path.relative_to(repository))
            frozen_name = name.removeprefix("hunl_escher/") if name.startswith("hunl_escher/") else None
            contents = ((FROZEN_OVERLAY / frozen_name).read_bytes()
                        if frozen_name in FROZEN_FILES else path.read_bytes())
            if config.C4_RETURN and frozen_name in config.c4.WRAPPERS:
                contents = (repository / "experiments/frozen/combined-slumbot-extension-20261221" / frozen_name).read_bytes()
            records[name] = hashlib.sha256(contents).hexdigest()
            info = archive.gettarinfo(str(path), arcname=name)
            info.size = len(contents)
            archive.addfile(info, io.BytesIO(contents))
        encoded = (json.dumps(dict(schema="hunl-runtime-source-integrity-v1", files=records),
                              indent=2, sort_keys=True) + "\n").encode()
        info = tarfile.TarInfo(SOURCE_MANIFEST_NAME)
        info.size = len(encoded)
        info.mode = 0o600
        archive.addfile(info, io.BytesIO(encoded))


def verify_source_archive(path):
    required = {
        "hunl_escher/sweep_slumbot.py", "hunl_escher/sweep_slumbot_cloud.py",
        "hunl_escher/sweep_slumbot_config.py", "hunl_escher/sweep_slumbot_policy.py",
        "hunl_escher/sweep_slumbot_preflight.py", "hunl_escher/sweep_slumbot_analysis.py",
        "hunl_escher/sweep_slumbot_memory.py", "hunl_escher/card_parallel_slumbot_config.py",
        "hunl_escher/combined_search.py", "hunl_escher/combined_range_search.py",
        "hunl_escher/combined_kernel.cpp", "hunl_escher/combined_affinity.py",
        "hunl_escher/river_sweep_search.py", "hunl_escher/river_sweep_range_search.py",
        "hunl_escher/parallel_kernel.cpp", "hunl_escher/range_search.py",
        SOURCE_MANIFEST_NAME,
    }
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        names = [member.name for member in members]
        if (len(names) != len(set(names)) or any(not member.isfile() for member in members)
                or any(Path(name).is_absolute() or ".." in Path(name).parts for name in names)):
            raise ValueError("Source archive must contain unique safe regular files")
        if not required.issubset(names):
            raise ValueError("Source archive is missing sweep Slumbot experiment modules")
        if config.C4_RETURN:
            for name, expected in config.c4.PINNED_FILES.items():
                if name not in names or hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected:
                    raise ValueError("C4 reference file differs: " + name)
            if "hunl_escher/c4_slumbot.py" not in names:
                raise ValueError("Missing C4 comparison module")
        for name, expected in config.TESTED_SOURCE_HASHES.items():
            packed = archive.extractfile("hunl_escher/" + name)
            if packed is None or hashlib.sha256(packed.read()).hexdigest() != expected:
                raise ValueError("Source archive changed a frozen sweep Slumbot dependency: " + name)
        manifest = json.loads(archive.extractfile(SOURCE_MANIFEST_NAME).read())
        if (manifest.get("schema") != "hunl-runtime-source-integrity-v1"
                or set(manifest.get("files", {})) != set(names) - {SOURCE_MANIFEST_NAME}):
            raise ValueError("Source archive integrity manifest has incomplete coverage")
        for name, expected in manifest["files"].items():
            if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != expected:
                raise ValueError("Source archive integrity mismatch: " + name)


def submission_commands(directory, plan):
    commands = original.submission_commands(directory, plan)
    staged = [["gcloud", "storage", "cp", "--if-generation-match=0",
               pin["uri"] + "#" + pin["generation"], plan["uri"] + "/inputs/history/" + name]
              for name, pin in plan["historical_objects"].items()]
    return commands[:-1] + staged + commands[-1:]


def build_bundle(output=None, *, variant, run_name=None):
    variant = config.validate_variant(variant)
    run_name = run_name or DEFAULT_RUN_NAMES[variant]
    output = Path(output) if output is not None else Path("outputs") / ("cloud-" + run_name)
    plan = dict(fixed_contract(variant), job_name=run_name,
        uri=OUTPUT_PREFIX + "/" + run_name, source_sha256="0" * 64,
        interpretation="Private 4,000-hand Slumbot benchmark with no pilot. The combined variant replicates the original r2 search and separately reports its cumulative history; river_sweep removes only the throughput-optimized kernels. Both retain the original sweep-dependent mixture, P368 on preflop/flop, full 48-card river sweeps, four-by-twelve CPU allocation and 60-second allowance. Cross-run comparisons are unpaired and the opponent version is unverified.",
        runtime_rationale="One c4-highcpu-48 provides 48 vCPUs and 96 GiB physical memory; Batch requests 90000 MiB for four concurrent private hands with 12 disjoint vCPUs each. Scoring samples total process and cgroup memory. Estimate 10–12 hours per job, with a 3-hour setup cap, 18-hour scoring cap and 21-hour task cap including a 900-second publication reserve. Run jobs sequentially to preserve aggregate API pacing. Throughput is reported without an admission threshold.",
        cleanup="Batch releases worker resources after one task. Private analytical results and token-free audits remain in Storage. No training, retries, auto launch/extension, chat monitor or leaderboard registration.")
    if config.EXTEND_16K:
        plan.update(interpretation="8000 fresh combined P368 hands against Slumbot. Report 16000 hands descriptively across three cohorts.",
                    runtime_rationale=f"Four 12-vCPU workers share {config.MEMORY_MIB} MiB on one {config.MACHINE_TYPE}. Allow 3h setup, {config.BENCHMARK_SECONDS // 3600}h play and 15 min publication.")
    if config.RESUME_16K:
        plan["interpretation"] = ("Add 496 settled hands to the 7504 already scored. "
                                  "Report 16000 settled hands across five cohorts.")
    if config.C4_RETURN:
        plan.update(interpretation="4000 fresh private hands on the original C4 highcpu layout. Compare separately with N4D and the earlier C4 highcpu match. Hardware effects remain confounded with time and deals.",
                    runtime_rationale="Allow 9–11 hours for play plus setup, queue and publication. Original 21-hour task cap applies.")
    validate_plan(plan)
    output = output.resolve()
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
        raise ValueError("Prepared sweep Slumbot plan changed")
    for name, key in (("source.tar.gz", "source_sha256"), ("job.json", "job_sha256")):
        if digest(directory / name) != plan.get(key):
            raise ValueError("Prepared sweep Slumbot bundle changed: " + name)
    verify_source_archive(directory / "source.tar.gz")
    job, script = make_job(plan)
    if json.loads((directory / "job.json").read_text()) != job or (directory / "run.sh").read_text() != script:
        raise ValueError("Prepared job differs from the bounded sweep Slumbot configuration")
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


def verify_remote_history(plan):
    for name, pin in plan["historical_objects"].items():
        result = subprocess.run(["gcloud", "storage", "cat", pin["uri"] + "#" + pin["generation"]],
                                check=True, capture_output=True, timeout=120)
        if len(result.stdout) != pin["size"] or hashlib.sha256(result.stdout).hexdigest() != pin["sha256"]:
            raise ValueError("Pinned historical result identity changed; no objects staged or job submitted")
        if config.RESUME_16K and name.removesuffix("report.json") in config.INTERRUPTED:
            config.validate_interrupted_report(json.loads(result.stdout), name.removesuffix("report.json"))


def submit_prepared(directory):
    plan = validate_prepared(directory)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    jobs = json.loads(result.stdout)
    if any(row["name"].rsplit("/", 1)[-1] == plan["job_name"] for row in jobs):
        raise ValueError("Batch job already exists; do not submit a duplicate sweep Slumbot run")
    for row in jobs:
        name = row["name"].rsplit("/", 1)[-1]
        if ("slumbot" in name.lower()
                and row.get("status", {}).get("state") not in {"SUCCEEDED", "FAILED", "DELETED"}):
            raise ValueError("Another Slumbot experiment is active: " + name
                + ". Run these jobs sequentially to preserve aggregate API pacing")
    verify_bucket_location(plan)
    verify_empty_prefix(plan)
    verify_remote_manifest(plan)
    verify_remote_history(plan)
    for command in submission_commands(directory, plan):
        subprocess.run(command, check=True, timeout=300)
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=config.VARIANTS)
    parser.add_argument("--run-name")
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
        if args["variant"] is None:
            parser.error("Preparation requires --variant combined or --variant river_sweep")
        plan = build_bundle(**args)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
