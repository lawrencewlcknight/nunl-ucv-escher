"""Bounded private Slumbot benchmark of the tested compiled P368 solver.

Preparation imports only the standard library. Live play requires verified P368,
the tested solver sources and the compiled kernel's numerical reference checks.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import signal
import tempfile
import threading
import time

from . import compiled_slumbot_config as config
from . import parallel_search_cloud as base

EXPERIMENT = config.EXPERIMENT
TASK_MAX_SECONDS = config.TASK_MAX_SECONDS
PUBLICATION_RESERVE_SECONDS = config.PUBLICATION_RESERVE_SECONDS
PUBLICATION_INTERVAL = base.PUBLICATION_INTERVAL
PUBLISHER_JOIN_SECONDS = base.PUBLISHER_JOIN_SECONDS
ANALYTICS_FILES = (
    "benchmark/design.json", "benchmark/report.json", "benchmark/hand_results.jsonl",
    "benchmark/decision_times.jsonl", "cloud_status.json", "source_verification.json",
    "benchmark/backend_verification.json", "tested_source_verification.json",
)
AUDIT_FILES = ("benchmark/hands.jsonl",)
DOWNLOAD_FILES = ANALYTICS_FILES
PROTECTED_OUTPUT_URIS = (
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-parallel-advanced-search-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-throughput-search-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-advanced-slumbot-parallel-20261213",
)
write_json = base.write_json
storage = base.storage
download_policy = base.download_policy


def validate_destination(source_uri, output_uri):
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    for protected in (source_uri, *PROTECTED_OUTPUT_URIS):
        if (output_uri == protected or output_uri.startswith(protected + "/")
                or protected.startswith(output_uri + "/")):
            raise ValueError("Compiled Slumbot output must not overlap P368 or a protected prior run")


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
    directory = Path(output) / "benchmark"
    if (directory / "report.json").exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "design.json").exists():
        write_json(directory / "design.json", config.experiment_design())
    write_json(directory / "report.json", dict(experiment=EXPERIMENT,
        status=status["status"], play_started=False, completed_pilot_hands=0,
        completed_confirmation_hands=0, fresh_hand_attempts=0,
        workers=config.WORKERS, workers_stopped=True, estimate=None,
        reason="Benchmark did not start; no live hands were requested.",
        error_type=status.get("error_type")))


@contextmanager
def publication(workspace, output_uri, *, interval=PUBLICATION_INTERVAL):
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=False)
    output = root / "results"
    output.mkdir()
    status = dict(status="PREPARING", experiment=EXPERIMENT, output_uri=output_uri,
                  publication_interval_seconds=interval)
    stop = threading.Event()

    def stage(value):
        status.update(status=value, updated_unix=time.time())
        write_json(output / "cloud_status.json", status)

    def sync():
        with tempfile.TemporaryDirectory(prefix="compiled-slumbot-results-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_results(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic compiled-Slumbot publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="compiled-slumbot-publisher")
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


def run_worker(workspace, source_uri, output_uri, *, workers=config.WORKERS,
               threads=config.SOLVER_THREADS, task_max_seconds=TASK_MAX_SECONDS):
    if (workers != config.WORKERS or threads != config.SOLVER_THREADS
            or task_max_seconds != TASK_MAX_SECONDS):
        raise ValueError("Pinned compiled Slumbot requires three workers, 16 native threads and a 26h total cap")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    validate_destination(source_uri, output_uri)
    started = float(os.environ.get("COMPILED_SLUMBOT_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    deadline = started + task_max_seconds - PUBLICATION_RESERVE_SECONDS
    with publication(workspace, output_uri) as (output, status, stage):
        status.update(task_started_unix=started, task_max_seconds=task_max_seconds,
            benchmark_max_seconds=config.BENCHMARK_SECONDS,
            publication_reserve_seconds=PUBLICATION_RESERVE_SECONDS,
            machine=config.MACHINE_TYPE, machine_vcpus=config.MACHINE_VCPUS,
            cpu_milli=config.CPU_MILLI, memory_mib=config.MEMORY_MIB,
            cpu_affinity_mode=config.CPU_AFFINITY_MODE,
            total_native_threads=workers * threads,
            workers=workers, native_threads_per_worker=threads, torch_threads_per_worker=1,
            design=config.experiment_design())

        def expired():
            if time.time() >= deadline:
                stage("INCOMPLETE_SETUP_TIME_LIMIT")
                return True
            return False

        if expired():
            return status
        provenance = config.verify_tested_sources()
        write_json(output / "tested_source_verification.json", provenance)
        checkpoint, metadata = download_policy(source_uri, Path(workspace) / "policy",
                                                download_uri=output_uri + "/inputs")
        verification = dict(metadata, status="VERIFIED", verified_unix=time.time())
        write_json(output / "source_verification.json", verification)
        status["source_verification"] = verification
        if expired():
            return status
        import torch
        from .compiled_slumbot import run_benchmark
        torch.set_num_threads(1)
        if expired():
            return status
        remaining = min(config.BENCHMARK_SECONDS, deadline - time.time())
        stage("BENCHMARK")
        # The runner verifies/warm-compiles the kernel before creating sessions.
        # Its preflight belongs to this same bounded benchmark allowance.
        report = run_benchmark(checkpoint.parent, output / "benchmark",
                               max_seconds=remaining, workers=workers)
        if not isinstance(report, dict) or not isinstance(report.get("status"), str):
            raise ValueError("Compiled Slumbot must return an explicit completion status")
        status["benchmark"] = {key: report[key] for key in (
            "status", "completed_confirmation_hands", "completed_pilot_hands", "fresh_hand_attempts",
            "unresolved_hand_attempt", "unresolved_hand_attempts", "workers", "workers_stopped",
            "search_diagnostics", "decision_timing", "completed_decision_timing", "estimate",
            "raw_estimate", "wall_seconds", "total_winnings_bb", "error_type", "reason",
            "diagnostics_incomplete", "incomplete_sample_warning") if key in report}
        stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--workers", type=int, default=config.WORKERS)
    parser.add_argument("--threads", type=int, default=config.SOLVER_THREADS)
    parser.add_argument("--task-max-seconds", type=int, default=TASK_MAX_SECONDS)
    args = vars(parser.parse_args(argv))

    def hard_stop(signum, frame):
        os._exit(143)

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.alarm(PUBLICATION_RESERVE_SECONDS)
        raise KeyboardInterrupt("Batch compiled-Slumbot benchmark terminated")

    previous_alarm = signal.signal(signal.SIGALRM, hard_stop)
    previous_term = signal.signal(signal.SIGTERM, terminate)
    try:
        status = run_worker(**args)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGALRM, previous_alarm)
    if status["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
