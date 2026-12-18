"""Bounded offline preparation and twelve hours testing added preflop search.

Keep imports standard-library-only so preparation works with ``python -S``.
The existing parallel experiment and its publication destination stay untouched.
"""
from __future__ import annotations

import argparse
import hashlib
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import threading
import time

from . import parallel_search_cloud as base

EXPERIMENT = "hunl_p368_preflop_search_timed_12h_v1"
TASK_MAX_SECONDS = 19 * 3600
SETUP_MAX_SECONDS = 3600
PREPARATION_MAX_SECONDS = 4 * 3600
PREFLIGHT_MAX_SECONDS = 2700
WORKER_INITIALIZATION_MAX_SECONDS = 1800
PLAY_SECONDS = 12 * 3600
FINALIZATION_RESERVE_SECONDS = 1800
ARTIFACT_PUBLICATION_MAX_SECONDS = 900
PUBLICATION_INTERVAL = base.PUBLICATION_INTERVAL
PUBLICATION_RESERVE_SECONDS = base.PUBLICATION_RESERVE_SECONDS
PUBLISHER_JOIN_SECONDS = base.PUBLISHER_JOIN_SECONDS
SEED = 20261224
COMMON_LATE_ITERATIONS = 1048576
EVALUATION_DESIGN = dict(workers=2, threads=12, pilot_groups=0,
    play_seconds=PLAY_SECONDS, fixed_hand_target=None, seed=SEED, alpha=.05)
PROTECTED_OUTPUT_URIS = (
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-parallel-advanced-search-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-parallel-advanced-4000-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-throughput-search-20261216",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-flop-rollout-search-20261217",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-river-sweep-search-20261217",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-balanced-flop-search-20261218",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-balanced-flop-search-20261218-r2",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-combined-search-20261218",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-combined-slumbot-20261218-r2",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-sweep-isolation-20261218-r2",
    "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-combined-flop-slumbot-20261218-r2",
)
ANALYTICS_FILES = (*base.ANALYTICS_FILES, "engineering_preflight.json", "preparation_report.json", "summary.md")
DOWNLOAD_FILES = tuple(name for name in ANALYTICS_FILES
                      if name not in ("progress.json", "progress.jsonl"))
write_json = base.write_json
storage = base.storage
download_policy = base.download_policy


def policy_configurations(threads=12, artifact_directory=""):
    """Mirror runtime dataclasses without importing neural or poker packages."""
    if threads != 12:
        raise ValueError("The experiment fixes two twelve-thread match allocations")
    from .balanced_flop_cloud import policy_configurations as balanced_configurations
    from .preflop_search_config import PREFLOP_DEFAULTS
    shared = dict(balanced_configurations()["balanced_flop"], seed=SEED,
        solver_threads=threads, late_iterations=COMMON_LATE_ITERATIONS,
        batch_size=48, turn_min_iterations=64)
    candidate = dict(shared, **PREFLOP_DEFAULTS)
    candidate["preflop_artifact_directory"] = str(artifact_directory)
    return {"preflop": candidate, "balanced_flop": shared}


def publish_preparation_artifact(directory, output_uri, manifest, expected_sha, *,
                                 max_seconds=ARTIFACT_PUBLICATION_MAX_SECONDS):
    """Create-only reproduction files; verify data before publishing manifest."""
    directory = Path(directory)
    allowed = {"priors.json", "payoffs.json", "validation.json"}
    if set(manifest.get("files", {})) != allowed:
        raise ValueError("Preparation manifest contains an unexpected artifact file")
    prefix = output_uri.rstrip("/") + "/preparation-artifact"
    deadline = time.monotonic() + max_seconds
    records = []
    for name in sorted(allowed) + ["manifest.json"]:
        source = directory / name
        expected = expected_sha if name == "manifest.json" else manifest["files"][name]
        if source.is_symlink() or not source.is_file():
            raise ValueError("Preparation upload requires regular manifest-declared files")
        payload = source.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("Preparation file changed before publication: " + name)
        uri = prefix + "/" + name
        def budget():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Preparation publication exceeded its separate allowance")
            return min(300., remaining)
        subprocess.run(["gcloud", "storage", "cp", "--if-generation-match=0", str(source), uri],
            check=True, timeout=budget(), capture_output=True)
        verified = subprocess.run(["gcloud", "storage", "cat", uri], check=True,
            timeout=budget(), capture_output=True).stdout
        if hashlib.sha256(verified).hexdigest() != expected:
            raise ValueError("Cloud preparation checksum mismatch: " + name)
        records.append(dict(name=name, sha256=expected, cloud_verified=True))
    return dict(status="VERIFIED", uri=prefix, files=records,
        manifest_uploaded_last=True, create_only=True,
        excluded_from_analytical_downloads=True)


def validate_destination(source_uri, output_uri):
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    for protected in (source_uri, *PROTECTED_OUTPUT_URIS):
        if (output_uri == protected or output_uri.startswith(protected + "/")
                or protected.startswith(output_uri + "/")):
            raise ValueError("Preflop-search output must not overlap P368 or a protected prior run")


def snapshot_analytics(output, snapshot):
    """Reuse the bounded, newline-safe original snapshot; add one JSON record."""
    base.snapshot_analytics(output, snapshot)
    for name in ("engineering_preflight.json", "preparation_report.json", "summary.md"):
        source, target = Path(output) / name, Path(snapshot) / name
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
        with tempfile.TemporaryDirectory(prefix="preflop-search-analytics-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_analytics(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic preflop-search publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="preflop-search-publisher")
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
        raise ValueError("Pinned preflop-search experiment requires a 19h total task cap and 12h scored play")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    validate_destination(source_uri, output_uri)
    started = float(os.environ.get("PREFLOP_SEARCH_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    setup_deadline = started + SETUP_MAX_SECONDS
    with publication(workspace, output_uri) as (output, status, stage):
        status.update(task_started_unix=started, task_max_seconds=task_max_seconds,
            setup_deadline_unix=setup_deadline, setup_max_seconds=SETUP_MAX_SECONDS,
            preparation_max_seconds=PREPARATION_MAX_SECONDS,
            preflight_max_seconds=PREFLIGHT_MAX_SECONDS,
            play_seconds=PLAY_SECONDS, play_clock_starts_after_worker_initialization=True,
            worker_initialization_max_seconds=WORKER_INITIALIZATION_MAX_SECONDS,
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
        checkpoint, metadata = download_policy(source_uri, Path(workspace) / "policy",
                                                download_uri=output_uri + "/inputs")
        verification = dict(metadata, status="VERIFIED", verified_unix=time.time())
        write_json(output / "source_verification.json", verification)
        status["source_verification"] = verification
        if expired():
            return status
        import torch
        from .preflop_search_preflight import run_preflight
        from .preflop_preparation import prepare, validate_artifact
        from .preflop_search_evaluate import run_evaluation
        torch.set_num_threads(1)
        if expired():
            return status
        status["workers_stopped"] = False
        stage("OFFLINE_PREPARATION")
        preparation_started = time.time()
        preparation = prepare(checkpoint, Path(workspace) / "preparation",
            max_seconds=PREPARATION_MAX_SECONDS)
        if not isinstance(preparation, dict):
            raise ValueError("Offline preparation must return an explicit report")
        preparation = dict(preparation, included_in_total_task_budget=True,
            excluded_from_scored_play_budget=True,
            configured_max_seconds=PREPARATION_MAX_SECONDS,
            observed_seconds=time.time() - preparation_started)
        write_json(output / "preparation_report.json", preparation)
        status["workers_stopped"] = preparation.get("workers_stopped") is True
        artifact_directory = preparation.get("artifact_directory")
        artifact_sha = preparation.get("artifact_manifest_sha256")
        if (preparation.get("status") != "PASS"
                or preparation.get("admission_gate_passed") is not True
                or preparation.get("workers_stopped") is not True
                or not artifact_directory or not artifact_sha
                or time.time() - preparation_started > PREPARATION_MAX_SECONDS + 30):
            status["preparation"] = preparation
            stage("PREPARATION_QUALITY_GATE_FAILED")
            return status
        manifest = validate_artifact(artifact_directory,
            checkpoint_hash=metadata["policy_sha256"], expected_manifest_sha256=artifact_sha)
        stage("PRESERVING_PREPARATION_ARTIFACT")
        publication_result = publish_preparation_artifact(artifact_directory, output_uri,
            manifest, artifact_sha)
        preparation["artifact_publication"] = publication_result
        write_json(output / "preparation_report.json", preparation)
        status["artifact_publication"] = publication_result
        # Setup, preparation and qualification have independent caps. A slow
        # preparatory phase must never borrow time from the 12-hour play clock.
        remaining = started + TASK_MAX_SECONDS - time.time()
        required = (PREFLIGHT_MAX_SECONDS + WORKER_INITIALIZATION_MAX_SECONDS
                    + PLAY_SECONDS + FINALIZATION_RESERVE_SECONDS)
        if remaining < required:
            stage("INCOMPLETE_PREPLAY_TIME_LIMIT")
            return status
        status["workers_stopped"] = False
        stage("ENGINEERING_PREFLIGHT")
        qualification_started = time.time()
        preflight = run_preflight(checkpoint, output, max_seconds=PREFLIGHT_MAX_SECONDS,
            artifact_directory=artifact_directory)
        if not isinstance(preflight, dict):
            raise ValueError("Engineering preflight must return an explicit report")
        status["workers_stopped"] = preflight.get("workers_stopped") is True
        preflight.update(observed_seconds=time.time() - qualification_started,
            included_in_total_task_budget=True,
            excluded_from_scored_play_budget=True, compilation_outside_decision_clock=True,
            configured_preflight_max_seconds=PREFLIGHT_MAX_SECONDS)
        write_json(output / "engineering_preflight.json", preflight)
        layout = preflight.get("selected_layout")
        configurations = preflight.get("configurations")
        valid_layout = layout == dict(workers=2, threads=12)
        valid_config = valid_layout and configurations == policy_configurations(
            layout["threads"], artifact_directory=artifact_directory)
        valid_artifact = (preflight.get("artifact_directory") == artifact_directory
            and preflight.get("artifact_manifest_sha256") == artifact_sha)
        if (preflight.get("status") != "PASS"
                or preflight.get("workers_stopped") is not True
                or preflight.get("admission_gate_passed") is not True
                or not valid_config or not valid_artifact
                or time.time() - qualification_started > PREFLIGHT_MAX_SECONDS + 30):
            status["preflight"] = preflight
            stage("QUALITY_GATE_FAILED")
            write_json(output / "report.json", dict(experiment=EXPERIMENT,
                status="QUALITY_GATE_FAILED", play_started=False, exploratory=True,
                historical_results_pooled=False, completed_main_groups=0,
                completed_hands=0, workers_stopped=preflight.get("workers_stopped") is True,
                estimate=None, reason="Engineering and allocation qualification did not pass; no scored hands were played.",
                engineering_preflight=preflight))
            return status
        if started + TASK_MAX_SECONDS - time.time() < (WORKER_INITIALIZATION_MAX_SECONDS
                + PLAY_SECONDS + FINALIZATION_RESERVE_SECONDS):
            stage("INCOMPLETE_PREPLAY_TIME_LIMIT")
            return status
        validate_artifact(artifact_directory,
            checkpoint_hash=metadata["policy_sha256"], expected_manifest_sha256=artifact_sha)
        status.update(workers=layout["workers"], native_threads=layout["threads"],
            configurations=configurations, workers_stopped=False, evaluation_started=True)
        stage("INITIALIZING_MATCH_WORKERS")
        def play_started(timing):
            status.update(timing, play_started=True)
            stage("PLAYING")
        report = run_evaluation(checkpoint, output, qualification=preflight,
            source_metadata=verification, seed=SEED, on_play_start=play_started)
        if not isinstance(report, dict) or not isinstance(report.get("status"), str):
            raise ValueError("Evaluation must return an explicit completion status")
        status["workers_stopped"] = report.get("workers_stopped") is True
        if not status["workers_stopped"]:
            report.update(evaluation_status=report["status"], status="FAILED_WORKER_STOP",
                workers_stopped=False, reason="Match worker shutdown was not verified.")
        report["engineering_preflight"] = preflight
        report["preparation"] = preparation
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
        raise KeyboardInterrupt("Batch preflop-search experiment terminated")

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
