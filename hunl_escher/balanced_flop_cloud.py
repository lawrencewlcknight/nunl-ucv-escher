"""Bounded, fresh 1,000-hand balanced flop rollout comparison using frozen P368.

Keep imports standard-library-only so preparation works with ``python -S``.
The existing parallel experiment and its publication destination stay untouched.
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

EXPERIMENT = "hunl_p368_balanced_flop_search_fresh_1000_v1"
TASK_MAX_SECONDS = 18 * 3600
PREFLIGHT_MAX_SECONDS = 900
PUBLICATION_INTERVAL = base.PUBLICATION_INTERVAL
PUBLICATION_RESERVE_SECONDS = base.PUBLICATION_RESERVE_SECONDS
PUBLISHER_JOIN_SECONDS = base.PUBLISHER_JOIN_SECONDS
SEED = 20261220
COMMON_LATE_ITERATIONS = 1048576
EVALUATION_DESIGN = dict(workers=2, threads=12, pilot_groups=0,
    main_groups=500, seed=SEED, alpha=.05)
PROTECTED_OUTPUT_URIS = (
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-parallel-advanced-search-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-parallel-advanced-4000-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-throughput-search-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-flop-rollout-search-20261217",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-river-sweep-search-20261217",
)
ANALYTICS_FILES = (*base.ANALYTICS_FILES, "engineering_preflight.json")
DOWNLOAD_FILES = tuple(name for name in ANALYTICS_FILES
                      if name not in ("progress.json", "progress.jsonl"))
write_json = base.write_json
storage = base.storage
download_policy = base.download_policy


def policy_configurations():
    """Mirror runtime dataclasses without importing neural or poker packages."""
    common = dict(base.policy_configurations()["parallel"], seed=SEED,
                  solver_threads=12, late_iterations=COMMON_LATE_ITERATIONS)
    from .flop_search_cloud import policy_configurations as original_flop
    candidate = dict(original_flop()["flop"], seed=SEED, parallel_rollout_workers=10, flop_rollouts=2,
        early_buckets=16, flop_public_blueprint_floor=.5, flop_checkcall_proposal_mass=0.,
        flop_branch_min_reach=.02, flop_branch_min_coverage=.7, flop_branch_min_ess=8.,
        flop_stability_interval=8, flop_stability_window=3, flop_stability_tolerance=.12,
        flop_finalize_seconds=2.)
    return {"balanced_flop": candidate, "parallel": dict(common)}


def validate_destination(source_uri, output_uri):
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    for protected in (source_uri, *PROTECTED_OUTPUT_URIS):
        if (output_uri == protected or output_uri.startswith(protected + "/")
                or protected.startswith(output_uri + "/")):
            raise ValueError("Balanced-flop output must not overlap P368 or a protected prior run")


def snapshot_analytics(output, snapshot):
    """Reuse the bounded, newline-safe original snapshot; add one JSON record."""
    base.snapshot_analytics(output, snapshot)
    source, target = Path(output) / "engineering_preflight.json", Path(snapshot) / "engineering_preflight.json"
    if source.is_symlink():
        raise ValueError("Analytics files must not be symbolic links")
    if source.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())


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
        with tempfile.TemporaryDirectory(prefix="balanced-flop-analytics-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_analytics(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic balanced-flop publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="balanced-flop-publisher")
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
            if not publisher.is_alive():
                try:
                    storage("cp", output / "cloud_status.json", output_uri + "/cloud_status.json")
                except Exception:
                    pass
            raise


def run_worker(workspace, source_uri, output_uri, *, workers=2, threads=12,
               task_max_seconds=TASK_MAX_SECONDS):
    if workers != 2 or threads != 12 or task_max_seconds != TASK_MAX_SECONDS:
        raise ValueError("Pinned balanced-flop experiment requires two matches, 12 native threads and an 18h total cap")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    validate_destination(source_uri, output_uri)
    started = float(os.environ.get("BALANCED_FLOP_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    deadline = started + task_max_seconds - PUBLICATION_RESERVE_SECONDS
    with publication(workspace, output_uri) as (output, status, stage):
        status.update(task_started_unix=started, task_max_seconds=task_max_seconds,
            evaluation_deadline_unix=deadline,
            publication_reserve_seconds=PUBLICATION_RESERVE_SECONDS,
            workers=workers, native_threads=threads, torch_threads=1,
            evaluation_design=dict(EVALUATION_DESIGN), historical_results_pooled=False,
            configurations=policy_configurations(),
            admission_gate_passed_required=True, evaluation_started=False,
            workers_stopped=True)

        def expired():
            if time.time() >= deadline:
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
        from .balanced_flop_preflight import run_preflight
        from .balanced_flop_evaluate import run_evaluation
        torch.set_num_threads(1)
        if expired():
            return status
        status["workers_stopped"] = False
        stage("ENGINEERING_PREFLIGHT")
        preflight = run_preflight(checkpoint, output,
            max_seconds=min(PREFLIGHT_MAX_SECONDS, deadline - time.time()),
            solver_threads=threads, configurations=policy_configurations())
        if not isinstance(preflight, dict):
            raise ValueError("Engineering preflight must return an explicit report")
        status["workers_stopped"] = preflight.get("workers_stopped") is True
        preflight.update(included_in_total_task_budget=True,
            compilation_outside_decision_clock=True,
            configured_preflight_max_seconds=PREFLIGHT_MAX_SECONDS)
        write_json(output / "engineering_preflight.json", preflight)
        if (preflight.get("status") != "PASS"
                or preflight.get("workers_stopped") is not True
                or preflight.get("admission_gate_passed") is not True):
            status["preflight"] = preflight
            stage("QUALITY_GATE_FAILED")
            write_json(output / "report.json", dict(experiment=EXPERIMENT,
                status="QUALITY_GATE_FAILED", play_started=False, exploratory=True,
                historical_results_pooled=False, completed_main_groups=0,
                completed_hands=0, workers_stopped=preflight.get("workers_stopped", False),
                estimate=None, reason="Engineering preflight did not pass; no scored hands were played.",
                engineering_preflight=preflight))
            return status
        if expired():
            return status
        status["workers_stopped"] = False
        status["evaluation_started"] = True
        stage("EVALUATING")
        report = run_evaluation(checkpoint, output, max_seconds=deadline - time.time(),
            configurations=policy_configurations(), source_metadata=verification,
            **EVALUATION_DESIGN)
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
            "missing_groups", "workers_stopped", "exploratory", "error_type", "reason") if key in report}
        stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--task-max-seconds", type=int, default=TASK_MAX_SECONDS)
    args = vars(parser.parse_args(argv))

    def hard_stop(signum, frame):
        os._exit(143)

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.alarm(PUBLICATION_RESERVE_SECONDS)
        raise KeyboardInterrupt("Batch balanced-flop-search experiment terminated")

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
