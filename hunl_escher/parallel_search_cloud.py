"""Twelve-hour Batch worker for the fixed, exploratory parallel-search match.

Keep module imports lightweight: offline bundle preparation must not load
OpenSpiel, Torch, a checkpoint, or a native compiler.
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

from .benchmark_sources import benchmark_profile
from .storage_transfer import run_transfer

EXPERIMENT = "hunl_p368_parallel_advanced_search_exploratory_v1"
TASK_MAX_SECONDS = 12 * 3600
PUBLICATION_INTERVAL = 120
PUBLICATION_RESERVE_SECONDS = 900
PUBLISHER_JOIN_SECONDS = 250
EVALUATION_DESIGN = dict(workers=3, threads=16, pilot_groups=64,
                         main_groups=800, seed=20261216, alpha=.05)
ANALYTICS_FILES = (
    "design.json", "plan.json", "pilot.json", "pilot.jsonl", "main.json", "main.jsonl",
    "progress.json", "progress.jsonl", "report.json", "cloud_status.json",
    "source_verification.json", "backend_verification.json",
)


def policy_configurations():
    """JSON contract mirrored by the dataclasses and checked in integration tests."""
    control = dict(seed=20261216, max_decision_seconds=60., early_search_enabled=False,
        early_iterations=32768, early_buckets=128, early_rollouts=3, early_min_updates=16,
        early_prior_updates=64, early_max_mixture=.8, early_min_opponent_coverage=.5,
        range_floor=1e-6, policy_cache_size=100000, max_nodes_per_iteration=100000,
        late_iterations=4096, late_min_iterations=64, turn_min_iterations=512,
        late_average_delay=16, late_max_raises=2, late_max_nodes=32768,
        late_prior_iterations=64, late_max_mixture=1., late_min_board_samples=48,
        turn_min_updates_per_board=4, river_certificate_tolerance_bb=.01)
    candidate = dict(control, solver_threads=16, batch_size=1,
        max_memory_bytes=16 * 1024 ** 3, late_iterations=65536, late_max_nodes=2147483647)
    return {"parallel": candidate, "advanced": control}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def storage(*args):
    return run_transfer(["gcloud", "storage", *map(str, args)], timeout=120)


def download_policy(source_uri, root, *, download_uri):
    """Check JSON provenance and immutable checksums before loading any weights."""
    profile = benchmark_profile(368)
    if source_uri.rstrip("/") != profile["uri"]:
        raise ValueError("Source URI differs from pinned P368")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    for name, expected in (("continuation.json", profile["manifest_sha256"]), ("P368.json", None)):
        storage("cp", download_uri.rstrip("/") + "/" + name, root / name)
        if expected and hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError("P368 artifact checksum mismatch: " + name)
    # Reuse the production final-reload / objective_mass / marker validator.
    # This import deliberately occurs only in the fully installed worker.
    from .search_comparison_cloud import validate_training_metadata
    metadata = validate_training_metadata(json.loads((root / "continuation.json").read_text()),
        json.loads((root / "P368.json").read_text()), profile)
    checkpoint = root / "P368.pkl"
    storage("cp", download_uri.rstrip("/") + "/P368.pkl", checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != profile["policy_sha256"]:
        raise ValueError("P368 artifact checksum mismatch: P368.pkl")
    return checkpoint, dict(metadata, download_uri=download_uri, final_recovery_verified=True)


def snapshot_analytics(output, snapshot):
    """Allowlist only small analytical files; truncate incomplete journal tails."""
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


def ensure_setup_report(output, status):
    if (Path(output) / "report.json").exists():
        return
    write_json(Path(output) / "report.json", dict(experiment=EXPERIMENT,
        status=status["status"], play_started=False, exploratory=True,
        completed_pilot_groups=0, completed_main_groups=0, completed_hands=0,
        workers_stopped=True, estimate=None, reason="Evaluation did not start.",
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
        with tempfile.TemporaryDirectory(prefix="parallel-search-analytics-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_analytics(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            # Completion marker follows analytical files, never precedes them.
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic analytics publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="parallel-search-publisher")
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
        if publisher.is_alive():
            raise TimeoutError("Periodic publisher exceeded its bounded transfer budget")
        ensure_setup_report(output, status)
        sync()


def run_worker(workspace, source_uri, output_uri, *, workers=3, threads=16,
               task_max_seconds=TASK_MAX_SECONDS):
    if workers != 3 or threads != 16 or task_max_seconds != TASK_MAX_SECONDS:
        raise ValueError("Pinned experiment requires three matches, 16 native threads and a 12h total task cap")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    if (source_uri == output_uri or source_uri.startswith(output_uri + "/")
            or output_uri.startswith(source_uri + "/")):
        raise ValueError("Use a separate experiment output prefix")
    started = float(os.environ.get("PARALLEL_SEARCH_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    evaluation_deadline = started + task_max_seconds - PUBLICATION_RESERVE_SECONDS
    with publication(workspace, output_uri) as (output, status, stage):
        status.update(task_started_unix=started, task_max_seconds=task_max_seconds,
            evaluation_deadline_unix=evaluation_deadline,
            publication_reserve_seconds=PUBLICATION_RESERVE_SECONDS,
            workers=workers, native_threads=threads, torch_threads=1,
            evaluation_design=dict(EVALUATION_DESIGN))
        if time.time() >= evaluation_deadline:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
            return status
        checkpoint, metadata = download_policy(source_uri, Path(workspace) / "policy",
                                                download_uri=output_uri + "/inputs")
        verification = dict(metadata, status="VERIFIED", verified_unix=time.time())
        write_json(output / "source_verification.json", verification)
        status["source_verification"] = verification
        if time.time() >= evaluation_deadline:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
            return status
        import torch
        from .parallel_range_search import warmup_compiled, verify_backend
        from .parallel_search_evaluate import run_evaluation
        torch.set_num_threads(1)
        stage("VERIFYING_NATIVE_BACKEND")
        backend = warmup_compiled()
        checks = verify_backend()
        if not isinstance(checks, dict) or checks.get("status") != "VERIFIED":
            raise ValueError("Native backend did not pass the required reference verification")
        write_json(output / "backend_verification.json", dict(metadata=backend,
            verification=checks, native_threads=threads, torch_threads=1,
            verified_unix=time.time(), compilation_outside_decision_clock=True))
        remaining = evaluation_deadline - time.time()
        if remaining <= 0:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
            return status
        stage("EVALUATING")
        report = run_evaluation(checkpoint, output, max_seconds=remaining,
            configurations=policy_configurations(),
            source_metadata=verification, **EVALUATION_DESIGN)
        if not isinstance(report, dict) or not isinstance(report.get("status"), str):
            raise ValueError("Evaluation must return an explicit completion status")
        status["evaluation"] = {key: report[key] for key in
            ("status", "completed_groups", "completed_pilot_groups", "completed_main_groups",
             "completed_hands", "missing_groups", "workers_stopped", "exploratory",
             "error_type", "reason") if key in report}
        stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--task-max-seconds", type=int, default=TASK_MAX_SECONDS)
    args = vars(parser.parse_args(argv))

    def hard_stop(signum, frame):
        os._exit(143)

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.alarm(PUBLICATION_RESERVE_SECONDS)
        raise KeyboardInterrupt("Batch parallel-search experiment terminated")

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
