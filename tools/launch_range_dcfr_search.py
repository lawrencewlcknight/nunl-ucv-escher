#!/usr/bin/env python3
"""Prepare the range/DCFR screen or a frozen follow-up. Only --submit-prepared launches."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import time

import launch_parallel_search as base
import launch_full_root_search as archive
from launch_sweep_slumbot import benchmark_script
from hunl_escher import range_dcfr_cloud as cloud
from hunl_escher import range_dcfr_extension as extension
from hunl_escher import range_dcfr_followup as followup
from hunl_escher import range_v2_cloud as v2
from hunl_escher import range_v2_recovery as recovery
from hunl_escher import multi_range_cloud as multi
from hunl_escher import continual_cloud as continual
from hunl_escher import offline_preflop_cloud as offline
from hunl_escher import sweep_slumbot_cloud as slumbot
from hunl_escher import range_v2_slumbot as live_v2

DEFAULT_RUN_NAME = "hunl-p368-range-dcfr-search-20261222"
DEFAULT_OUTPUT = Path("outputs") / ("cloud-" + DEFAULT_RUN_NAME)


V2_STUDIES = {"multi-range": multi, "continual": continual}


def fixed_contract(study="screen", recovered_v2=None):
    if recovered_v2 is not None and study not in V2_STUDIES:
        raise ValueError("Only the paired follow-ups can depend on recovered v2")
    if study in live_v2.RUNS:
        # Start with the private standalone contract, never the pooled N4D extension.
        plan = fixed_contract("slumbot")
        design = slumbot.config.experiment_design("range_dcfr", range_study=study)
        play, task = slumbot.config.time_limits("range_dcfr", range_study=study)
        plan.update(study=study, experiment=design["experiment"], runtime_revision=3,
            source_uri=live_v2.P368_URI,
            source_objects={k: dict(v) for k, v in live_v2.P368_OBJECTS.items()},
            bucket_location_verified_at_submission=True,
            evaluation_design=design, total_hands=design["total_hand_cap"],
            benchmark_max_seconds=play, task_max_seconds=task,
            reference_inputs=live_v2.pins(study), publication_reserve_seconds=slumbot.PUBLICATION_RESERVE_SECONDS)
        if study in live_v2.EXTENSIONS:
            parent = live_v2.EXTENSIONS[study]
            original = slumbot.config.experiment_design("range_dcfr", range_study=parent)
            digest = hashlib.sha256(json.dumps(original, sort_keys=True, separators=(",", ":")).encode())
            allowed = {"experiment", "worker_seeds", "interpretation", "historical_pooling",
                       "reference_slumbot_run", "historical_hands", "cumulative_hands"}
            if study in live_v2.FINAL_PAIR:
                allowed.update(("reference_slumbot_extension", "confirmation_hands", "total_hand_cap"))
                if (design["reference_slumbot_extension"] != live_v2.RUNS[live_v2.SECOND_SAMPLE[study]]
                        or design["historical_hands"] != 16000 or design["cumulative_hands"] != 20000
                        or design["total_hand_cap"] != 4000 or design["confirmation_hands"] != 4000
                        or set(design["worker_seeds"]).intersection(range(live_v2.v3.SEED, live_v2.v3.SEED+4))):
                    raise ValueError("Invalid final Range/DCFR v2 sample")
            if (digest.hexdigest() != live_v2.ORIGINAL_DESIGN_SHA256[parent]
                    or any(original.get(k) != design.get(k) for k in (original.keys() | design.keys()) - allowed)
                    or design["reference_slumbot_run"] != live_v2.RUNS[parent]
                    or any(set(design["worker_seeds"]).intersection(range(first, first + 4))
                           for other, first in live_v2.SEEDS.items() if other != study)):
                raise ValueError("Range/DCFR v2 extension differs from the original agent or reuses seeds")
            plan.update(historical_objects=live_v2.history_files(study),
                        cumulative_hands=design["cumulative_hands"], comparison=design["interpretation"],
                        download_files=list(slumbot.DOWNLOAD_FILES))
        return plan
    if study == "v2-recovery":
        plan = fixed_contract("v2")
        plan.update(study=study, runtime_revision=3, training=False,
            fresh_groups=len(recovery.MISSING), recovery=recovery.provenance(),
            task_budget_includes="Setup, pinned model reload, remaining pairs and publication",
            publication_frequency="32 duplicate pairs plus stage boundaries and final",
            reference_inputs=recovery.pins())
        return plan
    if study in V2_STUDIES:
        module = V2_STUDIES[study]
        plan = fixed_contract("screen")
        design = module.design()
        if recovered_v2 is not None:
            design.update(multi.dependency(recovered_v2))
            plan["recovered_v2"] = recovered_v2
        settings = dict(plan["configurations"]["range_dcfr"], seed=design["seed"])
        plan.update(study=study, experiment=design["experiment"], runtime_revision=1,
            bucket_location_type="region", bucket_location_verified_at_submission=True,
            task_max_seconds=module.TASK_SECONDS, evaluation_design=design,
            configurations={name: dict(settings) for name in (design["candidate"], "control")},
            publication_frequency="8 turn positions plus stage boundaries and final",
            task_budget_includes="Bootstrap, verification, reach survey, paired evaluation and publication",
            training=False, pilot_hands=0, total_hands=None, fresh_groups=module.TARGET,
            download_files=list(module.ANALYTICS), reference_inputs=followup.pins("slumbot"))
        return plan
    if study == "offline-preflop":
        plan = fixed_contract("screen")
        design = offline.design()
        settings = plan["configurations"]["range_dcfr"]
        plan.update(study=study, experiment=design["experiment"], runtime_revision=1,
            bucket_location_type="region", bucket_location_verified_at_submission=True,
            task_max_seconds=offline.TASK_SECONDS, evaluation_design=design,
            configurations={name: dict(settings) for name in ("offline", "v1")},
            publication_frequency="32 teacher positions, 64 payoff chunks or 32 duplicate pairs",
            task_budget_includes="Setup, continuation estimates, solving, validation, paired play and publication",
            training="Offline continuation approximation and preflop DCFR only", pilot_hands=0,
            total_hands=design["hands"], fresh_groups=design["paired_deals"],
            download_files=list(offline.ANALYTICS), reference_inputs=followup.pins("slumbot"))
        return plan
    if study == "v2":
        plan = fixed_contract("screen")
        design = v2.design()
        settings = plan["configurations"]["range_dcfr"]
        plan.update(study=study, experiment=design["experiment"], runtime_revision=2,
            bucket_location_type="region", bucket_location_verified_at_submission=True,
            task_max_seconds=v2.TASK_SECONDS, evaluation_design=design,
            configurations={name: dict(settings) for name in ("general", "v1")},
            publication_frequency="100 teacher deals, 500 archived hands or 32 duplicate pairs",
            task_budget_includes="Setup, teacher play, fitting, offline calibration, paired play and publication",
            training="General range model and private calibration only", pilot_hands=0,
            total_hands=design["hands"], fresh_groups=design["paired_deals"],
            download_files=list(v2.ANALYTICS), reference_inputs=v2.pins())
        return plan
    plan = base.fixed_contract()
    if study != "screen":
        live = study in followup.SLUMBOT_PROFILES
        if live and slumbot.config.EXTENSION_PROFILE:
            raise ValueError("Unset HUNL_COMBINED_EXTENSION before preparing range/DCFR Slumbot")
        design = (slumbot.config.experiment_design("range_dcfr", range_study=study)
                  if live else followup.design(study))
        files = list(slumbot.DOWNLOAD_FILES if live else extension.ANALYTICS)
        if live:
            play_seconds, task_seconds = slumbot.config.time_limits("range_dcfr", range_study=study)
            if study != followup.N4D_EXTENSION:
                files.remove("historical_source_verification.json")
                files.remove("benchmark/cumulative_report.json")
        plan.update(study=study, experiment=design["experiment"], runtime_revision=2 if live else 1,
            project=base.DEFAULT_PROJECT, region=base.DEFAULT_REGION,
            service_account=base.DEFAULT_SERVICE_ACCOUNT, output_bucket=archive.OUTPUT_BUCKET,
            bucket_location=archive.BUCKET_LOCATION, bucket_location_type="region",
            machine=design["machine"] if live else "c4-highcpu-24",
            cpu_milli=48000 if live else 24000, memory_mib=design["memory_mib"] if live else 44000,
            physical_memory_gib=followup.SLUMBOT_PROFILES[study]["physical_memory_gib"] if live else 48,
            workers=design["workers"], native_threads_per_worker=12,
            task_max_seconds=task_seconds if live else extension.TASK_SECONDS,
            publication_interval_seconds=slumbot.PUBLICATION_INTERVAL if live else None,
            publication_frequency="periodic plus final" if live else "64 complete duplicate pairs plus final",
            task_budget_includes="Bootstrap, source and model checks, play, shutdown and publication",
            evaluation_design=design, configurations={arm: design["search_config"] for arm in
                (("range_dcfr",) if live else ("range_dcfr", "combined"))},
            training=False, slumbot=live, pilot_hands=0, automatic_launch=False,
            total_hands=design["total_hand_cap"] if live else design["fresh_hands"],
            download_files=files, reference_inputs=followup.pins(study))
        if live:
            if (design.get("budget_unit") != "settled_hands"
                    or design["confirmation_hands"] != plan["total_hands"]):
                raise ValueError("Range/DCFR Slumbot must target the specified settled hands")
            plan.update(hand_assignment=design["assignment"], budget_unit=design["budget_unit"],
                        benchmark_max_seconds=play_seconds,
                        setup_max_seconds=slumbot.SETUP_MAX_SECONDS, private_slumbot_session=True)
            if study in ("slumbot-c4", followup.N4D_EXTENSION):
                # Check the archived N4D contract, then allow only study-specific changes.
                original = slumbot.config.experiment_design("range_dcfr", range_study="slumbot")
                comparable = {k: v for k, v in original.items() if k not in
                              ("machine", "memory_mib", "experiment", "worker_seeds")}
                digest = hashlib.sha256(json.dumps(comparable, sort_keys=True,
                                                    separators=(",", ":")).encode()).hexdigest()
                allowed = {"experiment", "worker_seeds"}
                if study == "slumbot-c4":
                    allowed.update(("machine", "memory_mib"))
                else:
                    allowed.update(("confirmation_hands", "total_hand_cap", "historical_pooling",
                                    "historical_hands", "cumulative_hands", "reference_slumbot_run", "interpretation"))
                if (digest != "84be12acac76df849aa054f966e9859d0dcd38f073fe98b0a602d9273c9c72c4"
                        or any(original.get(k) != design.get(k) for k in (original.keys() | design.keys()) - allowed)
                        or set(original["worker_seeds"]).intersection(design["worker_seeds"])):
                    raise ValueError("Range/DCFR settings differ from the N4D benchmark or reuse seeds")
                plan.update(hardware_reference=followup.RUNS["slumbot"],
                            reference_archive_sha256="37b8d13ebbfbc25b868a73d8a64ea371a2c47713dcf957b69df566de768c3476")
                if study == followup.N4D_EXTENSION:
                    plan.update(historical_objects=followup.N4D_HISTORY,
                                cumulative_hands=design["cumulative_hands"],
                                publication_reserve_seconds=slumbot.PUBLICATION_RESERVE_SECONDS,
                                comparison=design["interpretation"])
                else:
                    plan["comparison"] = "Independent 4000-hand C4 sample versus the N4D Range/DCFR sample"
        else:
            plan.update(cumulative_hands=design["cumulative_hands"], fresh_groups=design["fresh_pairs"])
        return plan
    plan.update(experiment=cloud.EXPERIMENT, runtime_revision=1, project=base.DEFAULT_PROJECT,
        service_account=base.DEFAULT_SERVICE_ACCOUNT, region=base.DEFAULT_REGION,
        output_bucket=archive.OUTPUT_BUCKET, bucket_location=archive.BUCKET_LOCATION,
        machine="c4-highcpu-24", cpu_milli=24000, memory_mib=44000, physical_memory_gib=48,
        workers=2, native_threads_per_worker=12, task_max_seconds=cloud.TASK_SECONDS,
        publication_reserve_seconds=cloud.RESERVE, publication_interval_seconds=None,
        publication_frequency="8 solver audits or 32 teacher positions or 32 duplicate pairs",
        task_budget_includes="Single attempt including bootstrap, audits, teacher, training, play and publication",
        evaluation_design=cloud.design(), configurations={
            name: dict(archive.cloud.policy_configurations()['combined'], seed=cloud.design()['seed'])
            for name in ("combined", "range_dcfr")},
        training="auxiliary likelihood network only", slumbot=False, automatic_launch=False,
        total_hands=2400, fresh_groups=1200, pilot_groups=0, download_files=list(cloud.ANALYTICS))
    return plan


def validate_plan(plan):
    study = plan.get("study", "screen")
    if any(plan.get(k) != v for k, v in fixed_contract(study, plan.get("recovered_v2")).items()):
        raise ValueError("Prepared range/DCFR contract changed")
    if study in live_v2.ORIGINAL_PAIR and ("historical_objects" in plan or "cumulative_hands" in plan):
        raise ValueError("The two v2 matches use only fresh hands")
    base.validate_plan(archive.original_plan(plan))
    if study != "screen":
        expected = {"v2": v2.RUN, "v2-recovery": recovery.RUN, "offline-preflop": offline.RUN,
                    "multi-range": multi.RUN, "continual": continual.RUN,
                    **followup.RUNS, **live_v2.RUNS}[study]
        if plan["job_name"] != expected or plan["uri"] != followup.ROOT + expected:
            raise ValueError("Use the dedicated range/DCFR follow-up job name and destination")
        return
    if (plan['uri'] != base.DEFAULT_BUCKET + "/" + plan["job_name"]
            or not plan["uri"].startswith(cloud.PREFIX)):
        raise ValueError("Use a new range/DCFR experiment prefix")


def match_script(plan, worker):
    runtime = base.bootstrap(worker, plan["uri"], plan["source_sha256"], parallel=False)
    runtime = runtime.replace("python3-venv procps", "python3-venv procps build-essential")
    runtime = runtime.replace("apt-get ", "apt-get -o DPkg::Lock::Timeout=600 ")
    runtime = runtime.replace("gcloud storage cp /workspace/batch-run.log /workspace/batch-exit.json",
                              "timeout 45s gcloud storage cp /workspace/batch-exit.json")
    return ("set -Eeuo pipefail\n"
              'export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"\n'
              'export RANGE_DCFR_STARTED="$(date +%s)"\numask 077\n'
              f"timeout --signal=TERM --kill-after=15s {plan['task_max_seconds']-30}s "
              "/bin/bash -s <<'RANGE_DCFR_RUNTIME'\n" + runtime + "RANGE_DCFR_RUNTIME\n")


def make_job(plan):
    validate_plan(plan)
    study = plan.get("study", "screen")
    module = ("sweep_slumbot_cloud" if plan["slumbot"] else
              {"screen": "range_dcfr_cloud", "extension": "range_dcfr_extension",
               "v2": "range_v2_cloud", "v2-recovery": "range_v2_cloud",
               "offline-preflop": "offline_preflop_cloud",
               "multi-range": "multi_range_cloud", "continual": "continual_cloud"}[study])
    worker = ["python", "-m", "hunl_escher." + module, "--workspace", "/workspace/range-dcfr",
              "--source-uri", plan["source_uri"], "--output-uri", plan["uri"]]
    if study == "v2-recovery":
        worker.append("--recover")
    if plan.get("recovered_v2"):
        worker.extend(["--recovered-v2", *plan["recovered_v2"]])
    if plan["slumbot"]:
        if study != "slumbot":
            worker = ["env", "HUNL_RANGE_DCFR_SLUMBOT=" + study, *worker]
        worker.extend(["--variant", "range_dcfr", "--workers", str(plan["workers"]),
                       "--threads", str(plan["native_threads_per_worker"]),
                       "--task-max-seconds", str(plan["task_max_seconds"])])
        script = benchmark_script(plan, worker, upload_log=False)
    else:
        script = match_script(plan, worker)
    job = base.job_spec(script, plan["service_account"], boot_disk_gb=100,
        max_run_seconds=plan["task_max_seconds"], labels={"purpose": "hunl-p368-range-dcfr-" +
            ("search" if study == "screen" else study)})
    job["taskGroups"][0]["taskSpec"]["computeResource"] = dict(
        cpuMilli=plan["cpu_milli"], memoryMib=plan["memory_mib"])
    job["allocationPolicy"]["instances"][0]["policy"]["machineType"] = plan["machine"]
    job["allocationPolicy"]["location"] = {"allowedLocations": ["regions/" + plan["region"]]}
    return job, script


def verify_archive(path, study="screen"):
    archive.verify_source_archive(path)
    with tarfile.open(path) as bundle:
        for module in ("cloud", "search", "model", "evaluate"):
            bundle.getmember("hunl_escher/range_dcfr_" + module + ".py")
        if b"hunl_combined_set_dcfr" not in bundle.extractfile("hunl_escher/combined_kernel.cpp").read():
            raise ValueError("Missing native DCFR implementation")
        if study != "screen":
            bundle.getmember("hunl_escher/range_dcfr_followup.py")
            if study in V2_STUDIES:
                for module in ("cloud", "search", "value", "analysis", "study", "checks"):
                    bundle.getmember("hunl_escher/multi_range_" + module + ".py")
                bundle.getmember("hunl_escher/multi_range_kernel.cpp")
                if study == "continual":
                    for module in ("cloud", "search", "analysis", "study", "checks"):
                        bundle.getmember("hunl_escher/continual_" + module + ".py")
                    bundle.getmember("hunl_escher/continual_kernel.cpp")
            elif study == "offline-preflop":
                for module in ("preflop", "continuation", "rollouts", "preflop_cloud", "preflop_evaluate"):
                    bundle.getmember("hunl_escher/offline_" + module + ".py")
            elif study in ("v2", "v2-recovery"):
                for module in ("cloud", "model", "study", "private"):
                    bundle.getmember("hunl_escher/range_v2_" + module + ".py")
            else:
                bundle.getmember("hunl_escher/range_dcfr_extension.py" if study == "extension"
                                 else "hunl_escher/sweep_slumbot_cloud.py")
            frozen = dict(followup.FROZEN)
            if study in live_v2.RUNS:
                bundle.getmember("hunl_escher/range_v2_slumbot_policy.py")
                bundle.getmember("hunl_escher/range_v2_slumbot.py")
                frozen.update(live_v2.FINAL_FROZEN if study in live_v2.FINAL_PAIR else live_v2.FROZEN)
            if study in V2_STUDIES or study == "v2-recovery":
                frozen.update(multi.V2_FILES)
            if study in ("slumbot-c4", followup.N4D_EXTENSION):
                frozen.update(followup.N4D_SLUMBOT_FILES)
            for name, digest in frozen.items():
                actual = hashlib.sha256(bundle.extractfile("hunl_escher/" + name).read()).hexdigest()
                # Bundles prepared before the Specialist extension have the original
                # profile loader. It cannot select calibration for the new run name.
                if (name == "range_v2_slumbot_policy.py" and study not in (*live_v2.FINAL_PAIR, live_v2.SPECIALIST_EXTENSION)
                        and actual == live_v2.LEGACY_LOADER_SHA256):
                    continue
                # Prepared v2 bundles from before the opt-in v3 adapter.
                if (name == "sweep_slumbot_policy.py" and study in live_v2.MODELS and
                        actual == live_v2.V2_ADAPTER_SHA256):
                    continue
                if actual != digest:
                    raise ValueError("Frozen range/DCFR source mismatch: " + name)


def submission_commands(directory, plan):
    commands = base.submission_commands(directory, plan)
    study = plan.get("study", "screen")
    if study == "screen":
        return commands
    # Copy exact historical generations server-side. No weights are downloaded locally.
    sources = [["gcloud", "storage", "cp", "--if-generation-match=0",
                pin["uri"] + "#" + pin["generation"], plan["uri"] + "/inputs/range-dcfr/" + name]
               for name, pin in plan["reference_inputs"].items()]
    history = [["gcloud", "storage", "cp", "--if-generation-match=0",
                pin["uri"] + "#" + pin["generation"], plan["uri"] + "/inputs/history/" + name]
               for name, pin in plan.get("historical_objects", {}).items()]
    return commands[:-1] + sources + history + commands[-1:]


def build_bundle(output=None, *, run_name=None, study="screen", recovered_v2=None):
    run_name = run_name or {"screen": DEFAULT_RUN_NAME, "v2": v2.RUN, "v2-recovery": recovery.RUN,
                            "offline-preflop": offline.RUN, "multi-range": multi.RUN, "continual": continual.RUN, **followup.RUNS, **live_v2.RUNS}[study]
    output = output or Path("outputs")/("cloud-"+run_name)
    plan = dict(fixed_contract(study, recovered_v2), job_name=run_name, uri=base.DEFAULT_BUCKET+"/"+run_name,
                source_sha256="0"*64)
    validate_plan(plan)
    directory = Path(output).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    path = directory/"source.tar.gz"
    repository = Path(__file__).resolve().parents[1]
    # Keep pre-v2 replications byte-identical to their original adapters.
    overrides = {}
    if study in followup.SLUMBOT_PROFILES:
        frozen = repository / "experiments/frozen/range-dcfr-slumbot-20261226"
        overrides = {"hunl_escher/" + name: frozen / name for name in
                     ("sweep_slumbot_policy.py", "sweep_slumbot_preflight.py")}
    if study in live_v2.FINAL_PAIR:
        frozen = repository / "experiments/frozen/range-dcfr-v2-slumbot-20261230"
        overrides["hunl_escher/sweep_slumbot_policy.py"] = frozen / "sweep_slumbot_policy.py"
    archive.source_archive(repository, path, overrides=overrides)
    verify_archive(path, study)
    plan["source_sha256"] = base.digest(path)
    job, script = make_job(plan)
    (directory/"run.sh").write_text(script)
    (directory/"job.json").write_text(json.dumps(job, indent=2)+"\n")
    plan["job_sha256"] = base.digest(directory/"job.json")
    plan["commands"] = submission_commands(directory, plan)
    plan["plan_sha256"] = base.plan_digest(plan)
    (directory/"launch.json").write_text(json.dumps(plan, indent=2)+"\n")
    return plan


def validate_prepared(directory):
    directory = Path(directory).resolve()
    plan = json.loads((directory/"launch.json").read_text())
    validate_plan(plan)
    if (base.plan_digest(plan) != plan["plan_sha256"]
            or base.digest(directory/"source.tar.gz") != plan["source_sha256"]
            or base.digest(directory/"job.json") != plan["job_sha256"]
            or submission_commands(directory, plan) != plan["commands"]):
        raise ValueError("Prepared bundle changed")
    verify_archive(directory/"source.tar.gz", plan.get("study", "screen"))
    job, script = make_job(plan)
    if job != json.loads((directory/"job.json").read_text()) or script != (directory/"run.sh").read_text():
        raise ValueError("Job differs from fixed configuration")
    return plan


def await_v2(plan, wait):
    run = plan["evaluation_design"]["source"]
    end = time.monotonic()+50*3600
    previous = None
    while True:
        state = subprocess.run(["gcloud", "batch", "jobs", "describe", run,
            "--project", plan["project"], "--location", plan["region"], "--format=value(status.state)"],
            check=True, capture_output=True, text=True, timeout=120).stdout.strip()
        if state == "SUCCEEDED":
            return
        if state not in {"QUEUED", "SCHEDULED", "RUNNING"}:
            raise RuntimeError(f"{run} state {state!r} cannot supply a verified general model")
        if not wait:
            raise RuntimeError(f"v2 is {state}. Use --wait-for-v2 to wait locally before submission.")
        if state != previous:
            print(f"{run} is {state}. Waiting locally before staging this job.", file=sys.stderr)
            previous = state
        if time.monotonic() >= end:
            raise TimeoutError("Local v2 wait expired without staging the new job")
        time.sleep(300)


def resolve_v2(recovered_v2=None):
    """Read small records only, then pin the model to one exact GCS generation."""
    records, receipt = {}, {}
    for name, uri in multi.dependency(recovered_v2)["source_inputs"].items():
        meta = json.loads(subprocess.run(["gcloud", "storage", "objects", "describe", uri,
            "--format=json"], check=True, capture_output=True, timeout=120).stdout)
        generation, size = str(meta["generation"]), int(meta["size"])
        if not generation.isdigit() or size <= 0:
            raise ValueError("Invalid object metadata for "+name)
        receipt[name] = dict(uri=uri, generation=generation, size=size)
        if name in multi.RECORDS:
            if size > 8*1024*1024:
                raise ValueError("Oversize v2 record")
            raw = subprocess.run(["gcloud", "storage", "cat", uri+"#"+generation],
                                 check=True, capture_output=True, timeout=120).stdout
            if len(raw) != size:
                raise ValueError("Truncated v2 record")
            records[name] = json.loads(raw)
            receipt[name]["sha256"] = hashlib.sha256(raw).hexdigest()
    model = multi.check_records(records, recovered_v2)
    if recovered_v2 and receipt["validation.json"]["sha256"] != recovery.FILES["validation.json"][2]:
        raise ValueError("Recovered calibration record changed")
    if receipt["general.npz"]["size"] != model["bytes"]:
        raise ValueError("General model and manifest disagree")
    receipt["general.npz"]["sha256"] = model["sha256"]
    return receipt


def check_submission(plan, *, verified_peer=None, general_extension_dir=None):
    """Run read-only checks. An extension overlap requires an exact matching remote plan."""
    if general_extension_dir is not None and plan.get("study") != live_v2.SPECIALIST_EXTENSION:
        raise ValueError("Only the Specialist extension may run alongside the General extension")
    archive.verify_bucket_location(plan)
    base.verify_remote_manifest(plan)
    result = subprocess.run(["gcloud", "batch", "jobs", "list", "--project", plan["project"],
        "--location", plan["region"], "--format=json"], check=True, capture_output=True, text=True, timeout=120)
    for row in json.loads(result.stdout):
        name = row["name"].split("/")[-1]
        if name == plan["job_name"]:
            raise ValueError("Duplicate Batch job")
        if (plan["slumbot"] and "slumbot" in name
                and row.get("status", {}).get("state") not in {"SUCCEEDED", "FAILED", "DELETED"}):
            pair = live_v2.FINAL_PAIR if plan.get("study") in live_v2.FINAL_PAIR else live_v2.ORIGINAL_PAIR
            if (name == verified_peer and plan.get("study") in pair
                    and name in (live_v2.RUNS[s] for s in pair)
                    and row["status"]["state"] in {"QUEUED", "SCHEDULED", "RUNNING"}):
                continue
            if (general_extension_dir is not None and name == live_v2.RUNS[live_v2.GENERAL_EXTENSION]
                    and row["status"]["state"] in {"QUEUED", "SCHEDULED", "RUNNING"}):
                peer = validate_prepared(general_extension_dir)
                if peer["study"] != live_v2.GENERAL_EXTENSION or peer["job_name"] != name:
                    raise ValueError("Expected the prepared General extension")
                remote = subprocess.run(["gcloud", "storage", "cat", peer["uri"] + "/launch.json"],
                                        check=True, capture_output=True, text=True, timeout=120)
                if json.loads(remote.stdout) != peer:
                    raise ValueError("Conflicting remote General extension plan")
                continue
            raise ValueError("Slumbot job still active: " + name)
    base.verify_empty_prefix(plan)
    if "study" in plan:
        pins = [*plan["reference_inputs"].values(), *plan.get("historical_objects", {}).values()]
        if plan["study"] in live_v2.RUNS:
            pins.extend(dict(uri=plan["source_uri"] + "/" + name, generation=obj["generation"],
                             size=obj["bytes"]) for name, obj in plan["source_objects"].items())
        for pin in pins:
            result = subprocess.run(["gcloud", "storage", "objects", "describe",
                pin["uri"] + "#" + pin["generation"], "--format=json"],
                check=True, capture_output=True, text=True, timeout=120)
            metadata = json.loads(result.stdout)
            if str(metadata["generation"]) != pin["generation"] or int(metadata["size"]) != pin["size"]:
                raise ValueError("Pinned range/DCFR input changed before staging")


def submit_prepared(directory, *, wait_for_v2=False, alongside_general_extension=False):
    plan = validate_prepared(directory)
    requires_v2 = plan.get("study") in V2_STUDIES
    if wait_for_v2 and not requires_v2:
        raise ValueError("--wait-for-v2 applies only to multi-range and continual studies")
    if requires_v2:
        await_v2(plan, wait_for_v2)
        if validate_prepared(directory) != plan:
            raise ValueError("Prepared bundle changed during the v2 wait")
    if alongside_general_extension:
        peer = Path(directory).resolve().parent / ("cloud-" + live_v2.RUNS[live_v2.GENERAL_EXTENSION])
        check_submission(plan, general_extension_dir=peer)
    else:
        check_submission(plan)
    receipt = resolve_v2(plan.get("recovered_v2")) if requires_v2 else None
    for command in plan["commands"][:-1]:
        subprocess.run(command, check=True, timeout=300)
    if requires_v2:
        prefix = plan["uri"]+"/inputs/v2/"
        copy = ["gcloud", "storage", "cp", "--if-generation-match=0"]
        for name, pin in receipt.items():
            subprocess.run([*copy, pin["uri"]+"#"+pin["generation"], prefix+name], check=True, timeout=300)
        subprocess.run([*copy, "-", prefix+"receipt.json"], input=json.dumps(receipt).encode(),
                       check=True, timeout=120)
    subprocess.run(plan["commands"][-1], check=True, timeout=300)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=("screen", "v2", "offline-preflop", *V2_STUDIES, *followup.RUNS, *live_v2.RUNS))
    parser.add_argument("--wait-for-v2", action="store_true",
                        help="Wait locally up to 50 hours for v2 before submitting multi-range or continual")
    parser.add_argument("--run-name")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--submit-prepared", type=Path)
    parser.add_argument("--alongside-general-extension", action="store_true",
                        help="Permit only the verified existing General extension alongside the Specialist extension")
    args = parser.parse_args()
    if args.alongside_general_extension and not args.submit_prepared:
        parser.error("--alongside-general-extension requires --submit-prepared")
    if args.submit_prepared:
        if args.run_name or args.output or args.study:
            parser.error("Submission accepts only --submit-prepared")
        plan = submit_prepared(args.submit_prepared, wait_for_v2=args.wait_for_v2,
                               alongside_general_extension=args.alongside_general_extension)
    else:
        if args.wait_for_v2:
            parser.error("--wait-for-v2 requires --submit-prepared")
        plan = build_bundle(args.output, run_name=args.run_name, study=args.study or "screen")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
