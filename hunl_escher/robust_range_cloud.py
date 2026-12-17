"""Bounded private randomized Slumbot comparison of opponent-range inference.

Preparation is standard-library-only. No HTTP play starts until source, native
and range-inference correctness checks pass. The inclusive task cap is 16 hours.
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

from . import robust_range_config as config
from . import parallel_search_cloud as base

EXPERIMENT = config.EXPERIMENT
TASK_MAX_SECONDS = config.TASK_MAX_SECONDS
PUBLICATION_RESERVE_SECONDS = config.PUBLICATION_RESERVE_SECONDS
PREFLIGHT_MAX_SECONDS = config.PREFLIGHT_MAX_SECONDS
PUBLICATION_INTERVAL = base.PUBLICATION_INTERVAL
TRANSFER_SECONDS = 90
PUBLISHER_JOIN_SECONDS = 2 * TRANSFER_SECONDS + 10
ANALYTICS_FILES = (
    "benchmark/design.json", "benchmark/report.json", "benchmark/hand_results.jsonl",
    "benchmark/decision_times.jsonl", "cloud_status.json", "source_verification.json",
    "benchmark/backend_verification.json", "implementation_verification.json",
    "engineering_preflight.json",
    "benchmark/summary.json", "benchmark/summary.md", "benchmark/diagnostics_by_arm.json",
)
AUDIT_FILES = ("benchmark/hands.jsonl",)
DOWNLOAD_FILES = ANALYTICS_FILES
PROTECTED_OUTPUT_URIS = (
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-parallel-advanced-search-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-throughput-search-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-advanced-slumbot-parallel-20261213",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-compiled-slumbot-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-river-sweep-search-20261217",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-flop-rollout-search-20261217",
)
write_json = base.write_json
download_policy = base.download_policy


def storage(*args):
    # Bound two periodic transfers, two final transfers and an error marker
    # within the publication reserve after normal HTTP/worker cleanup.
    return base.run_transfer(["gcloud", "storage", *map(str, args)], timeout=TRANSFER_SECONDS)


def validate_destination(source_uri, output_uri):
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    for protected in (source_uri, *PROTECTED_OUTPUT_URIS):
        if (output_uri == protected or output_uri.startswith(protected + "/")
                or protected.startswith(output_uri + "/")):
            raise ValueError("Robust-range Slumbot output must not overlap P368 or a protected prior run")


def snapshot_results(output, snapshot):
    """Publish fixed analytics and token-free audit journals; omit partial lines."""
    output, snapshot = Path(output), Path(snapshot)
    paths = sorted((name for name in (*ANALYTICS_FILES, *AUDIT_FILES) if not name.endswith(".jsonl")),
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
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "design.json").exists():
        write_json(directory / "design.json", config.experiment_design())
    if (directory / "report.json").exists():
        return
    entered = status.get("benchmark_started", False)
    write_json(directory / "report.json", dict(experiment=EXPERIMENT,
        status=status["status"], play_started=None if entered else False,
        completed_pilot_hands=0, completed_hands=None if entered else 0,
        completed_confirmation_hands=None if entered else 0,
        fresh_hand_attempts=None if entered else 0,
        workers=config.WORKERS, workers_stopped=status.get("workers_stopped", True),
        estimate=None, reason=("Benchmark entered but did not produce a final report; completed and partial work may be present in journals."
            if entered else "Benchmark did not start; no live hands were requested."),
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

    def sync(*, final=False):
        with tempfile.TemporaryDirectory(prefix="robust-range-slumbot-results-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_results(output, snapshot)
            # A periodic publisher must never emit final success: a later
            # final transfer or verified worker shutdown may still fail.
            marker = snapshot / "cloud_status.json"
            marker_status = json.loads(marker.read_text())
            if not final and marker_status.get("status") == "COMPLETE":
                marker_status.update(status="FINALIZING", benchmark_status="COMPLETE")
                write_json(marker, marker_status)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic robust-range Slumbot publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="robust-range-slumbot-publisher")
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
            sync(final=True)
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
        raise ValueError("Pinned robust-range experiment requires two workers, 12 native threads and a 16h total cap")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    validate_destination(source_uri, output_uri)
    started = float(os.environ.get("ROBUST_RANGE_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    deadline = started + task_max_seconds - PUBLICATION_RESERVE_SECONDS
    with publication(workspace, output_uri) as (output, status, stage):
        status.update(task_started_unix=started, task_max_seconds=task_max_seconds,
            benchmark_deadline_unix=deadline, preflight_max_seconds=PREFLIGHT_MAX_SECONDS,
            publication_reserve_seconds=PUBLICATION_RESERVE_SECONDS,
            machine=config.MACHINE_TYPE, machine_vcpus=config.MACHINE_VCPUS,
            cpu_milli=config.CPU_MILLI, memory_mib=config.MEMORY_MIB,
            total_native_threads=workers * threads, benchmark_started=False, workers_stopped=True,
            workers=workers, native_threads_per_worker=threads, torch_threads_per_worker=1,
            design=config.experiment_design())

        def expired():
            if time.time() >= deadline:
                stage("INCOMPLETE_SETUP_TIME_LIMIT")
                return True
            return False

        if expired():
            return status
        provenance = config.verify_sources()
        if not isinstance(provenance, dict) or provenance.get("status") != "VERIFIED":
            raise ValueError("Implementation source verification did not pass")
        write_json(output / "implementation_verification.json", provenance)
        checkpoint, metadata = download_policy(source_uri, Path(workspace) / "policy",
                                                download_uri=output_uri + "/inputs")
        verification = dict(metadata, status="VERIFIED", verified_unix=time.time())
        write_json(output / "source_verification.json", verification)
        status["source_verification"] = verification
        if expired():
            return status
        import torch
        from .robust_range_preflight import run_preflight
        from .robust_range_slumbot import run_benchmark
        torch.set_num_threads(1)
        if expired():
            return status
        status["workers_stopped"] = False
        stage("ENGINEERING_PREFLIGHT")
        preflight = run_preflight(checkpoint, output,
            max_seconds=min(PREFLIGHT_MAX_SECONDS, deadline - time.time()))
        if not isinstance(preflight, dict):
            raise ValueError("Engineering preflight must return an explicit report")
        status["workers_stopped"] = preflight.get("workers_stopped") is True
        preflight.update(included_in_total_task_budget=True,
            configured_preflight_max_seconds=PREFLIGHT_MAX_SECONDS)
        write_json(output / "engineering_preflight.json", preflight)
        if (preflight.get("status") != "PASS" or preflight.get("workers_stopped") is not True
                or preflight.get("checks_passed") is not True):
            status["preflight"] = preflight
            stage("QUALITY_GATE_FAILED")
            write_json(output / "benchmark/report.json", dict(experiment=EXPERIMENT,
                status="QUALITY_GATE_FAILED", play_started=False, completed_pilot_hands=0,
                completed_hands=0, completed_confirmation_hands=0, fresh_hand_attempts=0,
                workers=workers, workers_stopped=preflight.get("workers_stopped", False),
                estimate=None, reason="Source/native/range preflight failed; no Slumbot hands were requested.",
                engineering_preflight=preflight))
            return status
        if expired():
            return status
        status["benchmark_started"] = True
        status["workers_stopped"] = False
        stage("BENCHMARK")
        report = run_benchmark(checkpoint.parent, output / "benchmark",
                               max_seconds=deadline - time.time(), workers=workers)
        if not isinstance(report, dict) or not isinstance(report.get("status"), str):
            raise ValueError("Robust-range Slumbot must return an explicit completion status")
        status["workers_stopped"] = report.get("workers_stopped") is True
        if not status["workers_stopped"]:
            report.update(benchmark_status=report["status"], status="FAILED_WORKER_STOP",
                workers_stopped=False, reason="Slumbot worker shutdown was not verified.")
        report["engineering_preflight"] = preflight
        write_json(output / "benchmark/report.json", report)
        status["benchmark"] = {key: report[key] for key in (
            "status", "completed_hands", "completed_confirmation_hands", "completed_pilot_hands",
            "fresh_hand_attempts", "unresolved_hand_attempt", "unresolved_hand_attempts", "workers",
            "workers_stopped", "arms", "comparison", "estimate", "wall_seconds", "error_type", "reason",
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
        raise KeyboardInterrupt("Batch robust-range Slumbot benchmark terminated")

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
