"""Twenty-four hours of scored play for expanded turn/river trees against the current combined solver.

Keep imports standard-library-only so preparation works with ``python -S``.
The existing parallel experiment and its publication destination stay untouched.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import hashlib
import math
import os
from pathlib import Path
import signal
import tempfile
import threading
import time

from . import parallel_search_cloud as base

EXPERIMENT = "hunl_p368_expanded_tree_timed_24h_v1"
TASK_MAX_SECONDS = 28 * 3600
SETUP_MAX_SECONDS = 3 * 3600
PREFLIGHT_MAX_SECONDS = 7200
WORKER_INITIALIZATION_MAX_SECONDS = 1800
PLAY_SECONDS = 24 * 3600
FINALIZATION_RESERVE_SECONDS = 3600
PUBLICATION_INTERVAL = base.PUBLICATION_INTERVAL
PUBLICATION_RESERVE_SECONDS = base.PUBLICATION_RESERVE_SECONDS
PUBLISHER_JOIN_SECONDS = base.PUBLISHER_JOIN_SECONDS
SEED = 20270101
COMMON_LATE_ITERATIONS = 1048576
EVALUATION_DESIGN = dict(workers=2, threads=12, pilot_groups=0,
    play_seconds=PLAY_SECONDS, fixed_hand_target=None, seed=SEED, alpha=.05)
PROTECTED_OUTPUT_URIS = tuple(
    "gs://praxis-citron-391817-fhp-escher-results/hunl/" + name for name in (
        "hunl-p368-parallel-advanced-search-20261216",
        "hunl-p368-parallel-advanced-4000-20261216",
        "hunl-p368-throughput-search-20261216",
        "hunl-p368-flop-rollout-search-20261217",
        "hunl-p368-river-sweep-search-20261217",
        "hunl-p368-balanced-flop-search-20261218",
        "hunl-p368-combined-search-20261218",
        "hunl-p368-combined-slumbot-20261218",
        "hunl-p368-combined-slumbot-20261218-r2",
        "hunl-p368-card-parallel-slumbot-20261219",
        "hunl-p368-sweep-weight-20261218",
        "hunl-p368-full-root-search-20261221"))
ANALYTICS_FILES = (
    "report.json", "main.json", "main.jsonl", "design.json", "plan.json",
    "summary.md", "engineering_preflight.json", "preflight.json",
    "source_verification.json", "backend_verification.json", "cloud_status.json",
    "progress.json", "progress.jsonl", "source_integrity_verification.json",
)
DOWNLOAD_FILES = tuple(name for name in ANALYTICS_FILES
                      if name not in ("progress.json", "progress.jsonl"))
write_json = base.write_json
storage = base.storage
download_policy = base.download_policy


def policy_configurations(threads=12):
    """Mirror both runtime dataclasses without loading poker/neural packages."""
    if type(threads) is not int or threads != 12:
        raise ValueError("This experiment requires exactly twelve native threads per match")
    common = dict(base.policy_configurations()["parallel"], seed=SEED,
        solver_threads=threads, late_iterations=COMMON_LATE_ITERATIONS,
        batch_size=48, turn_min_iterations=64)
    return dict(expanded_tree=dict(common, max_decision_seconds=300.,
        max_memory_bytes=32 * 1024**3), combined=dict(common))


def verify_source_integrity(repository=None):
    """Verify every prepared runtime file before loading the frozen checkpoint."""
    repository = Path(__file__).resolve().parents[1] if repository is None else Path(repository)
    manifest_path = repository / "source_integrity.json"
    if manifest_path.is_symlink():
        raise ValueError("Source manifest must not be a symbolic link")
    manifest = json.loads(manifest_path.read_text())
    records = manifest.get("files", {})
    if manifest.get("schema") != "hunl-runtime-source-integrity-v1" or not records:
        raise ValueError("Missing or invalid archived source manifest")
    for name, expected in records.items():
        relative = Path(name)
        if (relative.is_absolute() or any(part in (".", "..") for part in relative.parts)
                or name != relative.as_posix() or name == "source_integrity.json"
                or not isinstance(expected, str) or len(expected) != 64):
            raise ValueError("Invalid archived source manifest entry")
        source = repository / relative
        if (not source.is_file() or any(item.is_symlink() for item in (source, *source.parents)
                if item == repository or repository in item.parents)):
            raise ValueError("Missing or unsafe archived runtime file: " + name)
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Archived runtime source changed: " + name)
    return dict(status="VERIFIED", verified_file_count=len(records),
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        implementation_sha256=records)


def validate_destination(source_uri, output_uri):
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    for protected in (source_uri, *PROTECTED_OUTPUT_URIS):
        if (output_uri == protected or output_uri.startswith(protected + "/")
                or protected.startswith(output_uri + "/")):
            raise ValueError("Expanded-tree-search output must not overlap P368 or a protected prior run")


def snapshot_analytics(output, snapshot):
    """Publish only allowlisted analytics and newline-complete journal records."""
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
    path = Path(output) / "report.json"
    if not path.exists():
        entered = status.get("evaluation_started", False)
        write_json(path, dict(experiment=EXPERIMENT, status=status["status"],
            evaluation_started=entered, play_started=None if entered else False,
            exploratory=True, historical_results_pooled=False,
            completed_main_groups=None if entered else 0,
            completed_hands=None if entered else 0,
            workers_stopped=status.get("workers_stopped", True),
            estimate=None, reason=("Evaluation did not produce a final report; completed and partial work may be present in the published journals."
                                   if entered else "Evaluation did not start."),
            error_type=status.get("error_type")))


@contextmanager
def publication(workspace, output_uri, *, interval=PUBLICATION_INTERVAL):
    """Publish allowlisted snapshots with the original bounded transfer helper.

A completion marker follows data. Final publication failure changes the local
report/status, attempts a bounded failure marker, and always fails the worker.
"""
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
        with tempfile.TemporaryDirectory(prefix="expanded-tree-search-analytics-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_analytics(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic expanded-tree-search publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="expanded-tree-search-publisher")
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
            status.update(evaluation_status=status.get("status"),
                          publication_error_type=type(exc).__name__)
            stage("FAILED_PUBLICATION")
            ensure_setup_report(output, status)
            report_path = output / "report.json"
            report = json.loads(report_path.read_text())
            report.update(evaluation_status=report.get("status"), status="FAILED_PUBLICATION",
                          publication_error_type=type(exc).__name__)
            write_json(report_path, report)
            summary_path = output / "summary.md"
            previous_summary = summary_path.read_text() if summary_path.is_file() else ""
            summary_path.write_text("# Final publication failed\n\n"
                "**FAILED_PUBLICATION**: delivery of the final analytical files was not verified. "
                "The evaluation status below describes computed results only; the run did not "
                "complete its publication step.\n\n" + previous_summary)
            if not publisher.is_alive():
                try:
                    storage("cp", output / "cloud_status.json", output_uri + "/cloud_status.json")
                except Exception:
                    pass
            raise


def run_worker(workspace, source_uri, output_uri, *, task_max_seconds=TASK_MAX_SECONDS):
    if task_max_seconds != TASK_MAX_SECONDS:
        raise ValueError("Pinned expanded-tree-search experiment requires a 28h total task cap and 24h scored play")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    validate_destination(source_uri, output_uri)
    started = float(os.environ.get("EXPANDED_TREE_SEARCH_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    setup_deadline = started + SETUP_MAX_SECONDS
    with publication(workspace, output_uri) as (output, status, stage):
        status.update(task_started_unix=started, task_max_seconds=task_max_seconds,
            setup_deadline_unix=setup_deadline, setup_max_seconds=SETUP_MAX_SECONDS,
            play_seconds=PLAY_SECONDS, play_clock_starts_after_worker_initialization=True,
            worker_initialization_max_seconds=WORKER_INITIALIZATION_MAX_SECONDS,
            setup_includes_worker_initialization=True,
            finalization_reserve_seconds=FINALIZATION_RESERVE_SECONDS,
            publication_reserve_seconds=PUBLICATION_RESERVE_SECONDS,
            torch_threads=1, evaluation_design=dict(EVALUATION_DESIGN),
            historical_results_pooled=False, admission_gate_passed_required=True,
            evaluation_started=False, workers_stopped=True)

        def expired():
            if time.time() >= setup_deadline:
                stage("INCOMPLETE_SETUP_TIME_LIMIT")
                return True
            return False

        if expired():
            return status
        integrity = verify_source_integrity()
        write_json(output / "source_integrity_verification.json", integrity)
        checkpoint, metadata = download_policy(source_uri, Path(workspace) / "policy",
                                                download_uri=output_uri + "/inputs")
        verification = dict(metadata, status="VERIFIED", verified_unix=time.time())
        write_json(output / "source_verification.json", verification)
        status["source_verification"] = verification
        if expired():
            return status
        import torch
        from .expanded_tree_preflight import run_preflight
        from .expanded_tree_evaluate import run_evaluation
        torch.set_num_threads(1)
        if expired():
            return status
        status["workers_stopped"] = False
        stage("ENGINEERING_PREFLIGHT")
        preflight = run_preflight(checkpoint, output,
            max_seconds=min(PREFLIGHT_MAX_SECONDS, setup_deadline - time.time()))
        if not isinstance(preflight, dict):
            raise ValueError("Engineering preflight must return an explicit report")
        status["workers_stopped"] = preflight.get("workers_stopped") is True
        preflight.update(included_in_total_task_budget=True,
            excluded_from_scored_play_budget=True, compilation_outside_decision_clock=True,
            configured_preflight_max_seconds=PREFLIGHT_MAX_SECONDS)
        write_json(output / "engineering_preflight.json", preflight)
        if isinstance(preflight.get("backend_verification"), dict):
            write_json(output / "backend_verification.json", preflight["backend_verification"])
        layout = preflight.get("selected_layout")
        configurations = preflight.get("configurations")
        valid_layout = layout == dict(workers=2, threads=12)
        valid_config = valid_layout and configurations == policy_configurations(layout["threads"])
        if (preflight.get("status") != "PASS"
                or preflight.get("workers_stopped") is not True
                or preflight.get("admission_gate_passed") is not True
                or not valid_config):
            status["preflight"] = preflight
            stage("QUALITY_GATE_FAILED")
            write_json(output / "report.json", dict(experiment=EXPERIMENT,
                status="QUALITY_GATE_FAILED", play_started=False, exploratory=True,
                historical_results_pooled=False, completed_main_groups=0,
                completed_hands=0, workers_stopped=preflight.get("workers_stopped") is True,
                estimate=None, reason="Engineering and allocation qualification did not pass; no scored hands were played.",
                engineering_preflight=preflight))
            return status
        if expired():
            return status
        status.update(workers=layout["workers"], native_threads=layout["threads"],
            configurations=configurations, workers_stopped=False, evaluation_started=True)
        stage("INITIALIZING_MATCH_WORKERS")
        report = run_evaluation(checkpoint, output, qualification=preflight,
            source_metadata=verification, seed=SEED, initialization_max_seconds=
                min(WORKER_INITIALIZATION_MAX_SECONDS, setup_deadline - time.time()))
        if not isinstance(report, dict) or not isinstance(report.get("status"), str):
            raise ValueError("Evaluation must return an explicit completion status")
        status["workers_stopped"] = report.get("workers_stopped") is True
        if not status["workers_stopped"]:
            report.update(evaluation_status=report["status"], status="FAILED_WORKER_STOP",
                workers_stopped=False, reason="Match worker shutdown was not verified.")
        report["engineering_preflight"] = preflight
        write_json(output / "report.json", report)
        status["evaluation"] = {key: report[key] for key in (
            "status", "completed_groups", "completed_main_groups", "completed_hands",
            "incomplete_groups", "workers_stopped", "exploratory", "error_type", "reason") if key in report}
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
        raise KeyboardInterrupt("Batch expanded-tree-search experiment terminated")

    previous_alarm = signal.signal(signal.SIGALRM, hard_stop)
    previous_term = signal.signal(signal.SIGTERM, terminate)
    try:
        status = run_worker(**args)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGALRM, previous_alarm)
    if status["status"] != "COMPLETE_TIME_BUDGET":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
