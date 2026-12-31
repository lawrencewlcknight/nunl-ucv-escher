"""Bounded private Slumbot replications with identical sweep settings.

Preparation imports only the standard library. Live play requires verified P368,
the tested solver sources and the compiled kernel's numerical reference checks.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import tempfile
import threading
import time

from . import sweep_slumbot_config as config
from . import parallel_search_cloud as base

EXPERIMENT = config.EXPERIMENT
TASK_MAX_SECONDS = config.TASK_MAX_SECONDS
PUBLICATION_RESERVE_SECONDS = config.PUBLICATION_RESERVE_SECONDS
SETUP_MAX_SECONDS = config.SETUP_MAX_SECONDS
PUBLICATION_INTERVAL = base.PUBLICATION_INTERVAL
PUBLISHER_JOIN_SECONDS = base.PUBLISHER_JOIN_SECONDS
ANALYTICS_FILES = (
    "benchmark/design.json", "benchmark/report.json", "benchmark/hand_results.jsonl",
    "benchmark/decision_times.jsonl", "cloud_status.json", "source_verification.json",
    "benchmark/backend_verification.json", "tested_source_verification.json",
    "benchmark/resource_preflight.json", "historical_source_verification.json",
    "benchmark/cumulative_report.json", "source_integrity_verification.json",
)
AUDIT_FILES = ("benchmark/hands.jsonl",)
DOWNLOAD_FILES = ANALYTICS_FILES
PROTECTED_OUTPUT_URIS = (
    config.HISTORICAL_OUTPUT_URI,
    *((config.c4.ROOT + c["run"] for c in config.c4.COHORTS[1:]) if config.C4_RETURN else ()),
    *((config.FIRST_EXTENSION_URI,) if config.EXTEND_16K else ()),
    *((config.INTERRUPTED_URI, config.INTERRUPTED_URI + "-r2") if config.RESUME_16K else ()),
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-combined-slumbot-20261218",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-combined-search-20261218",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-compiled-slumbot-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-parallel-advanced-search-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-throughput-search-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-advanced-slumbot-parallel-20261213",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-advanced-slumbot-fixed-20261213",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-river-sweep-search-20261217",
)
write_json = base.write_json
storage = base.storage
download_policy = base.download_policy


def download_history(root, output_uri, *, dcfr_extension=None):
    """Read only the staged, checksum-pinned analytical historical inputs.

    The launcher stages generation-pinned originals. The worker independently
    validates the exact bytes before any live hands are requested. Historical
    source objects are never destinations, and are never re-downloaded as logs
    or model artifacts.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    verified = {}
    if dcfr_extension in config.v2.EXTENSIONS:
        parent = config.v2.EXTENSIONS[dcfr_extension]
        reference_run = config.v2.RUNS[parent]
        pins = config.v2.history_files(dcfr_extension)
    elif dcfr_extension == config.dcfr.N4D_EXTENSION:
        reference_run = config.dcfr.RUNS["slumbot"]
        pins = config.dcfr.N4D_HISTORY
    elif dcfr_extension is not None:
        raise ValueError("Unknown Range/DCFR extension")
    else:
        reference_run = config.FIRST_EXTENSION if config.C4_RETURN else config.REFERENCE_RUN
        pins = {name: dict(sha256=digest, size=config.HISTORICAL_SIZES[name],
                           uri=config.HISTORY_SOURCES[name], generation=config.HISTORICAL_GENERATIONS[name])
                for name, digest in config.HISTORICAL_FILES.items()}
    for name, pin in pins.items():
        path = root / name
        staged_uri = output_uri.rstrip("/") + "/inputs/history/" + name
        storage("cp", staged_uri, path)
        size = path.stat().st_size
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != pin["sha256"] or size != pin["size"]:
            raise ValueError("Historical analytical input checksum/size mismatch: " + name)
        if config.RESUME_16K and name.removesuffix("report.json") in config.INTERRUPTED:
            config.validate_interrupted_report(json.loads(path.read_text()), name.removesuffix("report.json"))
        verified[name] = dict(sha256=actual, size=size, staged_uri=staged_uri,
            source_uri=pin["uri"], source_generation=pin["generation"])
    return root, dict(status="VERIFIED", reference_run=reference_run,
        files=verified, verified_unix=time.time(),
        scope="Historical analytical inputs only; immutable source bytes preserved")


def validate_destination(source_uri, output_uri):
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    if config.C4_RETURN and output_uri != config.c4.ROOT + config.c4.RUN:
        raise ValueError("C4 return requires its dedicated output prefix")
    for protected in (source_uri, *PROTECTED_OUTPUT_URIS):
        if (output_uri == protected or output_uri.startswith(protected + "/")
                or protected.startswith(output_uri + "/")):
            raise ValueError("Sweep Slumbot output must not overlap P368 or a protected prior run")


def snapshot_results(output, snapshot):
    """Publish fixed analytics and token-free audit journals; omit partial lines."""
    output, snapshot = Path(output), Path(snapshot)
    paths = sorted((name for name in (*ANALYTICS_FILES, *AUDIT_FILES) if name.endswith(".json")),
                   key=lambda name: (name != "cloud_status.json", name))
    paths += [name for name in (*ANALYTICS_FILES, *AUDIT_FILES) if name.endswith(".jsonl")]
    for name in paths:
        source, target = output / name, snapshot / name
        if any(path.is_symlink() for path in (source, *source.parents)
               if path == output or output in path.parents):
            raise ValueError("Published result paths must not be symbolic links")
        if not source.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as reader, target.open("wb") as writer:
            remaining, last_newline = os.fstat(reader.fileno()).st_size, 0
            while remaining:
                chunk = reader.read(min(remaining, 1024 * 1024))
                if not chunk:
                    break
                offset = chunk.rfind(b"\n")
                if offset >= 0:
                    last_newline = writer.tell() + offset + 1
                writer.write(chunk)
                remaining -= len(chunk)
            if source.suffix == ".jsonl":
                writer.truncate(last_newline)


def ensure_setup_report(output, status):
    variant = config.validate_variant(status.get("variant", "combined"))
    directory = Path(output) / "benchmark"
    if (directory / "report.json").exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "design.json").exists():
        write_json(directory / "design.json", config.experiment_design(variant))
    entered = bool(status.get("benchmark_entered", False))
    write_json(directory / "report.json", dict(experiment=status.get("experiment", EXPERIMENT),
        status=status["status"], variant=variant, play_started=None if entered else False, completed_pilot_hands=0,
        completed_confirmation_hands=None if entered else 0,
        fresh_hand_attempts=None if entered else 0,
        workers=config.WORKERS, workers_stopped=None if entered else True, estimate=None,
        reason=("Benchmark entered but no final report was produced; journals may contain completed or unresolved hands."
                if entered else "Benchmark did not start; no live hands were requested."),
        error_type=status.get("error_type")))


@contextmanager
def publication(workspace, output_uri, *, variant="combined", interval=PUBLICATION_INTERVAL):
    variant = config.validate_variant(variant)
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=False)
    output = root / "results"
    output.mkdir()
    status = dict(status="PREPARING", experiment=config.experiment_design(variant)["experiment"],
                  variant=variant, output_uri=output_uri,
                  publication_interval_seconds=interval)
    stop = threading.Event()

    def stage(value):
        status.update(status=value, updated_unix=time.time())
        write_json(output / "cloud_status.json", status)

    def sync():
        with tempfile.TemporaryDirectory(prefix="sweep-slumbot-results-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_results(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic sweep-Slumbot publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="sweep-slumbot-publisher")
    publisher.start()
    try:
        yield output, status, stage
    except BaseException as exc:
        status["error_type"] = type(exc).__name__
        stage("INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED")
        raise
    finally:
        stop.set()
        publisher.join(timeout=PUBLISHER_JOIN_SECONDS)
        try:
            if publisher.is_alive():
                raise TimeoutError("Publisher exceeded its bounded transfer budget")
            ensure_setup_report(output, status)
            sync()
        except Exception as exc:
            status.update(benchmark_status=status.get("status"),
                          publication_error_type=type(exc).__name__)
            stage("FAILED_PUBLICATION")
            ensure_setup_report(output, status)
            report_path = output / "benchmark/report.json"
            report = json.loads(report_path.read_text())
            report.update(benchmark_status=report.get("status"), status="FAILED_PUBLICATION",
                          publication_error_type=type(exc).__name__)
            write_json(report_path, report)
            if not publisher.is_alive():
                try:
                    storage("cp", output / "cloud_status.json", output_uri + "/cloud_status.json")
                except Exception:
                    pass
            raise


def run_worker(workspace, source_uri, output_uri, *, variant="combined", workers=config.WORKERS,
               threads=config.SOLVER_THREADS, task_max_seconds=None):
    variant = config.validate_variant(variant)
    benchmark_seconds, task_limit = config.time_limits(variant)
    if task_max_seconds is None:
        task_max_seconds = task_limit
    if (workers != config.WORKERS or threads != config.SOLVER_THREADS
            or task_max_seconds != task_limit):
        raise ValueError("Pinned sweep Slumbot requires four workers, 12 native threads and the configured task cap")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    validate_destination(source_uri, output_uri)
    design = config.experiment_design(variant)
    dcfr_extension = None
    training_uri = source_uri
    if variant == "range_dcfr":
        study = config.dcfr_study()
        if study == config.dcfr.N4D_EXTENSION or study in config.v2.EXTENSIONS:
            dcfr_extension = study
        inputs = config.v2 if study in config.v2.RUNS else config.dcfr
        if inputs is config.v2:
            if source_uri != config.v2.P368_URI:
                raise ValueError("Expected the verified P368 benchmark copy")
            # Separate the original training identity from the migrated GCS
            # generation. The frozen loader reads only the job's staged inputs.
            training_uri = base.benchmark_profile(368)["uri"]
        if output_uri != config.dcfr.ROOT + inputs.RUNS[study]:
            raise ValueError("Only the dedicated range/DCFR Slumbot destination is allowed")
    started = float(os.environ.get("SWEEP_SLUMBOT_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    deadline = started + task_max_seconds - PUBLICATION_RESERVE_SECONDS
    setup_deadline = started + SETUP_MAX_SECONDS
    with publication(workspace, output_uri, variant=variant) as (output, status, stage):
        status.update(task_started_unix=started, task_max_seconds=task_max_seconds,
            benchmark_max_seconds=benchmark_seconds,
            setup_max_seconds=SETUP_MAX_SECONDS, setup_deadline_unix=setup_deadline,
            publication_reserve_seconds=PUBLICATION_RESERVE_SECONDS,
            machine=design["machine"], machine_vcpus=config.MACHINE_VCPUS,
            cpu_milli=config.CPU_MILLI, memory_mib=design["memory_mib"],
            cpu_affinity_mode=config.CPU_AFFINITY_MODE,
            total_native_threads=workers * threads,
            workers=workers, native_threads_per_worker=threads, torch_threads_per_worker=1,
            design=design)

        def expired():
            if time.time() >= min(setup_deadline, deadline):
                stage("INCOMPLETE_SETUP_TIME_LIMIT")
                return True
            return False

        if expired():
            return status
        integrity = config.verify_source_integrity()
        write_json(output / "source_integrity_verification.json", integrity)
        provenance = config.verify_tested_sources(variant)
        write_json(output / "tested_source_verification.json", provenance)
        historical = None
        if variant == "combined" or dcfr_extension:
            historical, history_verification = download_history(
                Path(workspace) / "history", output_uri, dcfr_extension=dcfr_extension)
            write_json(output / "historical_source_verification.json", history_verification)
            status["historical_source_verification"] = history_verification
            if expired():
                return status
        checkpoint, metadata = download_policy(training_uri, Path(workspace) / "policy",
                                                download_uri=output_uri + "/inputs")
        verification = dict(metadata, status="VERIFIED", verified_unix=time.time())
        if variant == "range_dcfr":
            verification["staging_source_uri"] = source_uri
            inputs.download_inputs(study, output_uri, checkpoint.parent)
            verification["range_dcfr_inputs"] = inputs.pins(study)
        write_json(output / "source_verification.json", verification)
        status["source_verification"] = verification
        if expired():
            return status
        import torch
        from .sweep_slumbot import run_benchmark
        torch.set_num_threads(1)
        if expired():
            return status
        remaining = min(benchmark_seconds, deadline - time.time())
        status["benchmark_entered"] = True
        stage("BENCHMARK")
        # Offline qualification precedes anonymous sessions. The runner enforces
        # both the setup deadline and the inclusive publication-safe task deadline.
        report = run_benchmark(checkpoint.parent, output / "benchmark",
            variant=variant, max_seconds=remaining, workers=workers,
            setup_deadline_unix=setup_deadline, hard_deadline_unix=deadline)
        if not isinstance(report, dict) or not isinstance(report.get("status"), str):
            raise ValueError("Sweep Slumbot must return an explicit completion status")
        if report.get("workers_stopped") is not True:
            report.update(benchmark_status=report["status"], status="FAILED_WORKER_STOP",
                reason="Search process shutdown was not verified.")
            write_json(output / "benchmark/report.json", report)
        if historical is not None and report.get("workers_stopped") is True:
            try:
                if dcfr_extension:
                    from .sweep_slumbot_analysis import write_n4d_dcfr_report
                    cumulative = write_n4d_dcfr_report(output / "benchmark", historical,
                                                       extension=dcfr_extension)
                elif config.C4_RETURN:
                    cumulative = config.c4.compare(output / "benchmark", historical)
                else:
                    from .sweep_slumbot_analysis import write_cumulative_report
                    cumulative = write_cumulative_report(output / "benchmark",
                        historical / "report.json", historical / "hand_results.jsonl")
                if (not isinstance(cumulative, dict)
                        or cumulative.get("status") not in ("COMPLETE", "INCOMPLETE_EXTENSION")):
                    raise ValueError("Cumulative analysis did not return a valid completion status")
                status["cumulative_analysis"] = {
                    key: cumulative[key] for key in (
                        "status", "completed_hands", "historical_hands", "new_hands",
                        "primary_comparison", "fresh_minus_n4d", "fresh_minus_prior_highcpu",
                        "total_hands", "planned_hands", "total_winnings_bb", "estimate",
                        "attempts", "unresolved_attempts", "discard_warning",
                        "cohorts", "incomplete_sample_warning", "resumed_extension")
                    if key in cumulative}
            except Exception as exc:
                # Preserve the fresh benchmark and its primary estimate. The
                # required additional analysis failed, so the cloud task must
                # not publish overall COMPLETE despite successful live play.
                report.update(benchmark_status=report["status"], status="FAILED_ANALYSIS",
                    analysis_error_type=type(exc).__name__)
                write_json(output / "benchmark/report.json", report)
                status["analysis_error_type"] = type(exc).__name__
        status["benchmark"] = {key: report[key] for key in (
            "status", "completed_confirmation_hands", "completed_pilot_hands", "fresh_hand_attempts",
            "unresolved_hand_attempt", "unresolved_hand_attempts", "unresolved_hands",
            "remaining_settled_hands", "discard_warning",
            "provider_failure", "discarded_hand_count", "discarded_hands", "sessions_started",
            "workers", "workers_stopped",
            "search_diagnostics", "decision_timing", "completed_decision_timing", "estimate",
            "raw_estimate", "wall_seconds", "total_winnings_bb", "error_type", "reason",
            "diagnostics_incomplete", "incomplete_sample_warning", "memory_use") if key in report}
        stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=(*config.VARIANTS, "range_dcfr"), required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--workers", type=int, default=config.WORKERS)
    parser.add_argument("--threads", type=int, default=config.SOLVER_THREADS)
    parser.add_argument("--task-max-seconds", type=int)
    args = vars(parser.parse_args(argv))

    def hard_stop(signum, frame):
        os._exit(143)

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.alarm(PUBLICATION_RESERVE_SECONDS)
        raise KeyboardInterrupt("Batch sweep-Slumbot benchmark terminated")

    previous_alarm = signal.signal(signal.SIGALRM, hard_stop)
    previous_term = signal.signal(signal.SIGTERM, terminate)
    try:
        status = run_worker(**args)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGALRM, previous_alarm)
    if status["status"] not in ("COMPLETE", "COMPLETE_WITH_DISCARDS"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
