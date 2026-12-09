"""Bounded, inference-only Google Batch worker for P368 search against Slumbot."""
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

from .advanced_slumbot import (DECISION_FINISH_RESERVE_SECONDS, DECISION_LIMIT_SECONDS,
    EXPERIMENT, empty_decision_timing,
    experiment_design, search_configuration)
from .benchmark_sources import benchmark_profile
from .p128_benchmark_cloud import download_policy
from .storage_transfer import run_transfer
from .train import write_json

PUBLICATION_INTERVAL = 120
PUBLICATION_RESERVE_SECONDS = 900
TRANSFER_TIMEOUT_SECONDS = 120
PUBLISHER_JOIN_SECONDS = 250
ANALYTICS_FILES = (
    "benchmark/design.json", "benchmark/report.json", "benchmark/hand_results.jsonl",
    "benchmark/decision_times.jsonl",
    "cloud_status.json", "source_verification.json",
)
# Retain the durable action audit in the private cloud prefix, separately from
# the small analysis download set. It must never include model/source files.
AUDIT_FILES = ("benchmark/hands.jsonl",)
BENCHMARK_DESIGN = dict(provider="slumbot", policy_hours=368,
    pilot_hands=0, confirmation_hands=8000, total_hand_cap=8000,
    run_seed=3687901, main_action_seed=3687902, private_slumbot_session=True, anonymous_session=True,
    session_count=1, request_timeout_seconds=180, minimum_request_interval_seconds=.5)


def storage(*args):
    return run_transfer(["gcloud", "storage", *map(str, args)],
                        timeout=TRANSFER_TIMEOUT_SECONDS)


def snapshot_results(output, snapshot):
    """Copy fixed reports and complete prefixes of allowed durable journals."""
    output, snapshot = Path(output), Path(snapshot)
    paths = sorted((name for name in ANALYTICS_FILES + AUDIT_FILES if name.endswith(".json")),
                   key=lambda name: (name != "cloud_status.json", name))
    paths += [name for name in ANALYTICS_FILES + AUDIT_FILES if name.endswith(".jsonl")]
    for name in paths:
        source, target = output / name, snapshot / name
        if any(path.is_symlink() for path in (source, *source.parents)
               if path == output or output in path.parents):
            raise ValueError("Published result paths must not be symbolic links")
        if not source.is_file():
            continue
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


def ensure_setup_report(output, status):
    """A setup failure must leave an explicit zero-play report, not silence."""
    benchmark = Path(output) / "benchmark"
    if (benchmark / "report.json").exists():
        return
    benchmark.mkdir(parents=True, exist_ok=True)
    if not (benchmark / "design.json").exists():
        write_json(benchmark / "design.json", {**experiment_design(),
            **BENCHMARK_DESIGN, "search_configuration": search_configuration()})
    report = dict(experiment=EXPERIMENT, status=status["status"], play_started=False,
        completed_pilot_hands=0, completed_confirmation_hands=0, fresh_hand_attempts=0,
        search_diagnostics={}, decision_timing=empty_decision_timing(),
        completed_decision_timing=empty_decision_timing(), estimate=None,
        reason="Benchmark did not start; no live hands were requested.")
    if "error_type" in status:
        report["error_type"] = status["error_type"]
    write_json(benchmark / "report.json", report)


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
        with tempfile.TemporaryDirectory(prefix="advanced-slumbot-results-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_results(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            # Status is the completion marker and is copied only after reports.
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic advanced-Slumbot publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="advanced-slumbot-publisher")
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
            # Do not race an old snapshot against the mandatory final marker.
            raise TimeoutError("Periodic publisher exceeded its bounded transfer budget")
        ensure_setup_report(output, status)
        sync()


def run_worker(workspace, source_uri, output_uri, *, workers=1, max_hours=96., task_max_hours=100.):
    if workers != 1 or max_hours != 96 or task_max_hours != 100:
        raise ValueError("Pinned advanced Slumbot requires one worker, 96h benchmark and 100h task caps")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    if (source_uri == output_uri or source_uri.startswith(output_uri + "/")
            or output_uri.startswith(source_uri + "/")):
        raise ValueError("Use a separate advanced-Slumbot output prefix")
    started = float(os.environ.get("ADVANCED_SLUMBOT_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    profile = benchmark_profile(368)
    with publication(workspace, output_uri) as (output, status, stage):
        status.update(workers=workers, torch_threads=1, task_max_hours=task_max_hours,
            benchmark_max_hours=max_hours, design=BENCHMARK_DESIGN,
            decision_limit_seconds=DECISION_LIMIT_SECONDS,
            decision_finish_reserve_seconds=DECISION_FINISH_RESERVE_SECONDS,
            search_configuration=search_configuration())
        root = download_policy(source_uri, Path(workspace) / "policy", policy_hours=368)
        verification = dict(status="VERIFIED", verified_unix=time.time(),
            source_uri=source_uri, policy_hours=368, policy=profile["label"],
            outer_iteration=profile["iteration"], policy_sha256=profile["policy_sha256"],
            manifest_sha256=profile["manifest_sha256"])
        write_json(output / "source_verification.json", verification)
        status["source_verification"] = verification
        remaining = min(max_hours * 3600, started + task_max_hours * 3600
                        - time.time() - PUBLICATION_RESERVE_SECONDS)
        if remaining <= 0:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
        else:
            import torch
            from .advanced_slumbot import run_benchmark
            torch.set_num_threads(1)
            stage("BENCHMARK")
            report = run_benchmark(root, output / "benchmark", max_seconds=remaining)
            if not isinstance(report, dict) or not isinstance(report.get("status"), str):
                raise ValueError("Advanced Slumbot must return an explicit completion status")
            status["benchmark"] = {key: report[key] for key in
                ("status", "completed_confirmation_hands", "completed_pilot_hands",
                 "fresh_hand_attempts", "unresolved_hand_attempt", "search_diagnostics",
                 "search_diagnostics_scope", "completed_search_diagnostics", "decision_timing",
                 "completed_decision_timing", "estimate", "error_type", "reason")
                if key in report}
            print(json.dumps(dict(phase="benchmark", **status["benchmark"])), flush=True)
            stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-hours", type=float, default=96.)
    parser.add_argument("--task-max-hours", type=float, default=100.)
    args = vars(parser.parse_args(argv))

    def hard_stop(signum, frame):
        os._exit(143)

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        # Bound search/journal unwind plus final publication even if a library
        # gets stuck. Ordinary transfers each have their own smaller deadline.
        signal.alarm(PUBLICATION_RESERVE_SECONDS)
        raise KeyboardInterrupt("Batch advanced-Slumbot benchmark terminated")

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
