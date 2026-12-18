"""Bounded Batch wrapper for the fixed-position sweep-count/mixture diagnostic.

Preparation imports only the standard library. This experiment estimates
conditional continuation values; it is not a 60-second live-agent benchmark.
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

from . import parallel_search_cloud as base

EXPERIMENT = "hunl_p368_sweep_weight_diagnostic_v1"
TASK_MAX_SECONDS = 16 * 3600
SETUP_MAX_SECONDS = 12600
DIAGNOSTIC_MAX_SECONDS = 12 * 3600
FINALIZATION_RESERVE_SECONDS = 1800
PUBLICATION_INTERVAL = base.PUBLICATION_INTERVAL
PUBLICATION_RESERVE_SECONDS = base.PUBLICATION_RESERVE_SECONDS
PUBLISHER_JOIN_SECONDS = base.PUBLISHER_JOIN_SECONDS
DIAGNOSTIC_DESIGN = dict(positions=48, sweep_budgets=[64, 128, 512],
    mixtures=[0., .5, 2 / 3, .875, 1.], samples=4096, seed=20261228,
    position_max_seconds=900.)
ANALYTICS_FILES = ("experiment.json", "positions.json", "measurements.jsonl",
    "summary.json", "summary.md", "cloud_status.json", "source_verification.json",
    "backend_verification.json")
DOWNLOAD_FILES = ANALYTICS_FILES
PROTECTED_OUTPUT_URIS = tuple(
    "gs://praxis-citron-391817-fhp-escher-results/hunl/" + name for name in (
        "hunl-p368-combined-search-20261218", "hunl-p368-river-sweep-search-20261217",
        "hunl-p368-throughput-search-20261216", "hunl-p368-parallel-advanced-search-20261216"))
write_json = base.write_json
storage = base.storage
download_policy = base.download_policy


def validate_destination(source_uri, output_uri):
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    for protected in (source_uri, *PROTECTED_OUTPUT_URIS):
        if (output_uri == protected or output_uri.startswith(protected + "/")
                or protected.startswith(output_uri + "/")):
            raise ValueError("Diagnostic output must not overlap P368 or a protected prior run")


def snapshot_analytics(output, snapshot):
    """Copy only analytical outputs and only complete journal records."""
    output, snapshot = Path(output), Path(snapshot)
    for name in ANALYTICS_FILES:
        source, target = output / name, snapshot / name
        if source.is_symlink():
            raise ValueError("Analytics files must not be symbolic links")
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


def ensure_summary(output, status):
    path = Path(output) / "summary.json"
    if not path.exists():
        entered = status.get("evaluation_started", False)
        write_json(path, dict(experiment=EXPERIMENT, status=status["status"],
            evaluation_started=entered, complete_factorial_positions=None if entered else 0,
            workers_stopped=status.get("workers_stopped", True), estimates=None,
            reason=("Diagnostic did not return a final summary; published measurements may contain partial work."
                    if entered else "Diagnostic did not start."),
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
        with tempfile.TemporaryDirectory(prefix="sweep-weight-analytics-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_analytics(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic diagnostic publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="sweep-weight-publisher")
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
            ensure_summary(output, status)
            sync()
        except Exception as exc:
            status.update(evaluation_status=status.get("status"),
                          publication_error_type=type(exc).__name__)
            stage("FAILED_PUBLICATION")
            ensure_summary(output, status)
            summary_path = output / "summary.json"
            summary = json.loads(summary_path.read_text())
            summary.update(evaluation_status=summary.get("status"), status="FAILED_PUBLICATION",
                           publication_error_type=type(exc).__name__)
            write_json(summary_path, summary)
            narrative = output / "summary.md"
            previous = narrative.read_text() if narrative.is_file() else ""
            narrative.write_text("# Final publication failed\n\n"
                "**FAILED_PUBLICATION**: final analytical-file delivery was not verified. "
                "Any results below describe computation only.\n\n" + previous)
            if not publisher.is_alive():
                try:
                    storage("cp", output / "cloud_status.json", output_uri + "/cloud_status.json")
                except Exception:
                    pass
            raise


def run_worker(workspace, source_uri, output_uri, *, task_max_seconds=TASK_MAX_SECONDS):
    if task_max_seconds != TASK_MAX_SECONDS:
        raise ValueError("Pinned diagnostic requires a 16h task cap and 12h diagnostic cap")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    validate_destination(source_uri, output_uri)
    started = float(os.environ.get("SWEEP_WEIGHT_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    setup_deadline = started + SETUP_MAX_SECONDS
    with publication(workspace, output_uri) as (output, status, stage):
        status.update(task_started_unix=started, task_max_seconds=task_max_seconds,
            setup_deadline_unix=setup_deadline, setup_max_seconds=SETUP_MAX_SECONDS,
            diagnostic_max_seconds=DIAGNOSTIC_MAX_SECONDS,
            finalization_reserve_seconds=FINALIZATION_RESERVE_SECONDS,
            publication_reserve_seconds=PUBLICATION_RESERVE_SECONDS,
            workers=2, native_threads=12, torch_threads=1,
            diagnostic_design=DIAGNOSTIC_DESIGN,
            live_agent_benchmark=False, historical_results_pooled=False,
            evaluation_started=False, workers_stopped=True)

        def expired():
            if time.time() >= setup_deadline:
                stage("INCOMPLETE_SETUP_TIME_LIMIT")
                return True
            return False

        if expired():
            return status
        checkpoint, metadata = download_policy(source_uri, Path(workspace) / "policy",
                                                download_uri=output_uri + "/inputs")
        verification = dict(metadata, status="VERIFIED", verified_unix=time.time())
        write_json(output / "source_verification.json", verification)
        status["source_verification"] = verification
        if expired():
            return status
        import torch
        from .sweep_weight_evaluate import run_experiment
        torch.set_num_threads(1)
        if expired():
            return status
        status.update(evaluation_started=True, workers_stopped=False)
        stage("EVALUATING")
        report = run_experiment(checkpoint, output, workers=2, threads=12,
            max_seconds=DIAGNOSTIC_MAX_SECONDS, source_metadata=verification)
        if not isinstance(report, dict) or report.get("status") not in ("COMPLETE", "INCOMPLETE", "FAILED"):
            raise ValueError("Diagnostic must return an explicit COMPLETE, INCOMPLETE or FAILED status")
        status["workers_stopped"] = report.get("workers_stopped") is True
        if not status["workers_stopped"]:
            report.update(evaluation_status=report["status"], status="FAILED_WORKER_STOP",
                workers_stopped=False, reason="Diagnostic worker shutdown was not verified.")
        write_json(output / "summary.json", report)
        status["evaluation"] = {key: report[key] for key in (
            "status", "complete_factorial_positions", "incomplete_position_ids", "workers_stopped",
            "error", "error_type", "reason") if key in report}
        stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--task-max-seconds", type=int, default=TASK_MAX_SECONDS)
    args = vars(parser.parse_args(argv))

    def hard_stop(signum, frame):
        os._exit(143)

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.alarm(PUBLICATION_RESERVE_SECONDS)
        raise KeyboardInterrupt("Batch sweep-weight diagnostic terminated")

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
