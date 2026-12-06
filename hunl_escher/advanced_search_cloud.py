"""Bounded Google Batch worker for the matched P368 advanced-search comparison."""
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

EXPERIMENT = "hunl_p368_advanced_search_matched_v1"
PUBLICATION_INTERVAL = 120
PUBLICATION_RESERVE_SECONDS = 900
ANALYTICS_FILES = (
    "design.json", "plan.json", "pilot.json", "pilot.jsonl",
    "confirmatory.json", "confirmatory.jsonl", "progress.json", "progress.jsonl",
    "report.json", "cloud_status.json", "source_verification.json",
)
EVALUATION_DESIGN = dict(
    pilot_groups=16, minimum=1000, maximum=10000, seed=20261206,
    effect_bb100=2., family_alpha=.05, power=.8,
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
        with tempfile.TemporaryDirectory(prefix="advanced-search-analytics-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_analytics(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic advanced-search analysis publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="advanced-search-analytics-publisher")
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


def run_worker(workspace, source_uri, output_uri, *, workers=16, max_hours=24., task_max_hours=28.):
    if workers != 16 or max_hours != 24 or task_max_hours != 28:
        raise ValueError("Pinned advanced-search comparison requires 16 workers, 24h evaluation and 28h task caps")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    if (source_uri == output_uri or source_uri.startswith(output_uri + "/")
            or output_uri.startswith(source_uri + "/")):
        raise ValueError("Use a separate advanced-search output prefix")
    started = float(os.environ.get("ADVANCED_SEARCH_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    with publication(workspace, output_uri) as (output, status, stage):
        checkpoint, metadata = download_policy(source_uri, Path(workspace) / "policy")
        verification = dict(metadata, status="VERIFIED", verified_unix=time.time())
        write_json(output / "source_verification.json", verification)
        status.update(source_verification=verification, workers=workers, torch_threads=1,
                      task_max_hours=task_max_hours, evaluation_max_hours=max_hours,
                      design=EVALUATION_DESIGN)
        remaining = min(max_hours * 3600, started + task_max_hours * 3600
                        - time.time() - PUBLICATION_RESERVE_SECONDS)
        if remaining <= 0:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
        else:
            import torch
            from .advanced_search_evaluate import run_evaluation
            torch.set_num_threads(1)
            stage("EVALUATING")
            report = run_evaluation(checkpoint, output, workers=workers,
                max_seconds=remaining, source_metadata=verification, **EVALUATION_DESIGN)
            if not isinstance(report, dict) or not isinstance(report.get("status"), str):
                raise ValueError("Advanced-search evaluation must return an explicit completion status")
            status["evaluation"] = {key: report[key] for key in
                ("status", "completed_groups", "completed_hands", "missing_groups",
                 "workers_stopped", "power_limited", "error") if key in report}
            stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-hours", type=float, default=24.)
    parser.add_argument("--task-max-hours", type=float, default=28.)
    args = vars(parser.parse_args(argv))

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt("Batch advanced-search evaluation terminated")

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        status = run_worker(**args)
    finally:
        signal.signal(signal.SIGTERM, previous)
    if status["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
