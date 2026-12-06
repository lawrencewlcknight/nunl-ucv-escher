"""Bounded Google Batch worker for the frozen P368 river-search diagnostic."""
import argparse
from contextlib import contextmanager
import math
import os
from pathlib import Path
import signal
import tempfile
import threading
import time

from .search_comparison_cloud import download_policy
from .storage_transfer import run_transfer
from .train import write_json

EXPERIMENT = "hunl_p368_river_search_diagnostic_v1"
PUBLICATION_INTERVAL = 120
PUBLICATION_RESERVE_SECONDS = 900
ANALYTICS_FILES = (
    "experiment.json", "positions.json", "measurements.jsonl", "summary.json",
    "summary.md", "cloud_status.json", "source_verification.json",
)
DIAGNOSTIC_DESIGN = dict(
    positions=16, seeds=[1729, 2718, 31415], sampled_budgets=[256, 1024, 4096],
    reference_budgets=[256, 2048, 8192], seed=20261206,
)


def storage(*args):
    return run_transfer(["gcloud", "storage", *map(str, args)], timeout=120)


def snapshot_analytics(output, snapshot):
    """Copy only analysis files, retaining complete journal records only."""
    output, snapshot = Path(output), Path(snapshot)
    for name in ANALYTICS_FILES:
        source, target = output / name, snapshot / name
        if not source.is_file():
            continue
        if source.is_symlink():
            raise ValueError("Analytics files must not be symbolic links")
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as reader, target.open("wb") as writer:
            remaining = os.fstat(reader.fileno()).st_size
            last_newline = 0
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
        status["status"] = value
        status["updated_unix"] = time.time()
        write_json(output / "cloud_status.json", status)

    def sync():
        with tempfile.TemporaryDirectory(prefix="river-analytics-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_analytics(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic river analysis publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="river-analytics-publisher")
    publisher.start()
    try:
        yield output, status, stage
    except BaseException as exc:
        status["error_type"] = type(exc).__name__
        stage("INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED")
        raise
    finally:
        stop.set()
        publisher.join()
        sync()


def run_worker(workspace, source_uri, output_uri, *, workers=8, max_hours=6., task_max_hours=8.):
    if workers != 8 or max_hours != 6 or task_max_hours != 8:
        raise ValueError("Pinned river diagnostic requires eight workers, 6h evaluation and 8h task caps")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    if (source_uri == output_uri or source_uri.startswith(output_uri + "/")
            or output_uri.startswith(source_uri + "/")):
        raise ValueError("Use a separate river diagnostic output prefix")
    started = float(os.environ.get("RIVER_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    with publication(workspace, output_uri) as (output, status, stage):
        checkpoint, metadata = download_policy(source_uri, Path(workspace) / "policy")
        verification = dict(metadata, status="VERIFIED", verified_unix=time.time())
        write_json(output / "source_verification.json", verification)
        status.update(source_verification=verification, workers=workers, torch_threads=1,
                      task_max_hours=task_max_hours, evaluation_max_hours=max_hours,
                      design=DIAGNOSTIC_DESIGN)
        remaining = min(max_hours * 3600, started + task_max_hours * 3600
                        - time.time() - PUBLICATION_RESERVE_SECONDS)
        if remaining <= 0:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
        else:
            import torch
            from .river_experiment import run_experiment
            torch.set_num_threads(1)
            stage("EVALUATING")
            report = run_experiment(checkpoint, output, positions=DIAGNOSTIC_DESIGN["positions"],
                seeds=tuple(DIAGNOSTIC_DESIGN["seeds"]),
                sampled_budgets=tuple(DIAGNOSTIC_DESIGN["sampled_budgets"]),
                reference_budgets=tuple(DIAGNOSTIC_DESIGN["reference_budgets"]),
                workers=workers, max_hours=remaining / 3600, seed=DIAGNOSTIC_DESIGN["seed"])
            if not isinstance(report, dict) or not isinstance(report.get("status"), str):
                raise ValueError("River diagnostic must return an explicit completion status")
            status["evaluation"] = {key: report[key] for key in
                ("status", "completed_positions", "planned_positions", "measurements",
                 "incomplete_positions", "reason", "error_type") if key in report}
            status["evaluation"]["failed_positions"] = len(report.get("failed_positions", []))
            stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-hours", type=float, default=6.)
    parser.add_argument("--task-max-hours", type=float, default=8.)
    args = vars(parser.parse_args(argv))

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt("Batch river diagnostic terminated")

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        status = run_worker(**args)
    finally:
        signal.signal(signal.SIGTERM, previous)
    if status["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
