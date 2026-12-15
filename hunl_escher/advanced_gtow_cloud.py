"""Bounded four-worker Batch task for P368 advanced search versus GTO Wizard.

The API key is read in the benchmark parent and passed directly to its HTTP
clients. It is never stored in the environment, search subprocesses or reports.
"""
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

from . import advanced_gtow as benchmark
from .advanced_slumbot_cloud import (ANALYTICS_FILES, AUDIT_FILES, PUBLICATION_INTERVAL,
    PUBLICATION_RESERVE_SECONDS, PUBLISHER_JOIN_SECONDS, snapshot_results, storage)
from .api import GTOWizardClient
from .benchmark_sources import benchmark_profile
from .gtow_p32_cloud import read_secret
from .p128_benchmark_cloud import download_policy
from .train import write_json

EXPERIMENT = benchmark.EXPERIMENT
DEFAULT_SECRET_PROJECT = "clever-overview-399515"
DEFAULT_GTO_SECRET = "gtowizard-benchmark-api-key"
BENCHMARK_DESIGN = dict(provider="gtow", policy_hours=368, pilot_hands=0,
    confirmation_hands=8000, total_hand_cap=8000, session_count=4,
    search_workers=4, hands_per_worker=2000, torch_threads_per_worker=1,
    max_concurrent_http_requests=4, max_concurrent_http_requests_per_worker=1,
    request_timeout_seconds=180, minimum_request_interval_seconds=.5,
    request_interval_scope="global_request_start", uncertain_post_retries=0,
    decision_soft_limit_seconds=benchmark.DECISION_SOFT_LIMIT_SECONDS,
    decision_limit_seconds=benchmark.DECISION_LIMIT_SECONDS)


def ensure_setup_report(output, status):
    """Publish an explicit zero-play outcome when setup prevents the benchmark."""
    directory = Path(output) / "benchmark"
    if (directory / "report.json").exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    if not (directory / "design.json").exists():
        write_json(directory / "design.json", {**benchmark.experiment_design(),
            **BENCHMARK_DESIGN, "search_configuration": benchmark.search_configuration()})
    report = dict(experiment=EXPERIMENT, status=status["status"], play_started=False,
        completed_pilot_hands=0, completed_confirmation_hands=0, fresh_hand_attempts=0,
        search_diagnostics={}, decision_timing=benchmark.empty_decision_timing(),
        completed_decision_timing=benchmark.empty_decision_timing(), estimate=None,
        workers=4, hands_per_worker=2000, worker_summary=[], workers_stopped=True,
        reason="Benchmark did not start; no live hands were requested.")
    if "error_type" in status:
        report["error_type"] = status["error_type"]
    write_json(directory / "report.json", report)


@contextmanager
def publication(workspace, output_uri, *, interval=PUBLICATION_INTERVAL):
    """Periodically publish an allowlist; final status follows all final reports."""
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
        with tempfile.TemporaryDirectory(prefix="advanced-gtow-results-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_results(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic advanced-GTO-Wizard publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="advanced-gtow-publisher")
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


@contextmanager
def credential_free_environment():
    """Keep even an inherited API key out of every spawned process; restore it."""
    previous = os.environ.pop("GTO_WIZARD_API_KEY", None)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("GTO_WIZARD_API_KEY", None)
        else:
            os.environ["GTO_WIZARD_API_KEY"] = previous


def run_worker(workspace, source_uri, output_uri, *, secret_project=DEFAULT_SECRET_PROJECT,
               gto_secret=DEFAULT_GTO_SECRET, max_hours=96., task_max_hours=100.):
    if max_hours != 96 or task_max_hours != 100:
        raise ValueError("Pinned advanced GTO Wizard requires 96h benchmark and 100h task caps")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    profile = benchmark_profile(368)
    if source_uri != profile["uri"]:
        raise ValueError("Source URI differs from pinned P368 benchmark")
    if (source_uri == output_uri or source_uri.startswith(output_uri + "/")
            or output_uri.startswith(source_uri + "/")):
        raise ValueError("Use a separate advanced-GTO-Wizard output prefix")
    if not output_uri.startswith("gs://") or not output_uri[5:].strip("/"):
        raise ValueError("Output must be a Google Cloud Storage prefix")
    if not secret_project or not gto_secret:
        raise ValueError("Secret Manager project and secret name are required")
    started = float(os.environ.get("ADVANCED_GTOW_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")

    def remaining_budget():
        return min(max_hours * 3600, started + task_max_hours * 3600
                   - time.time() - PUBLICATION_RESERVE_SECONDS)

    # Enclose publication too: its gcloud subprocesses must not inherit a key.
    with credential_free_environment(), publication(workspace, output_uri) as (output, status, stage):
        status.update(workers=4, hands_per_worker=2000, torch_threads_per_worker=1, task_max_hours=task_max_hours,
            benchmark_max_hours=max_hours, design=BENCHMARK_DESIGN,
            policy_design=benchmark.experiment_design(), secret_project=secret_project,
            decision_soft_limit_seconds=benchmark.DECISION_SOFT_LIMIT_SECONDS,
            decision_limit_seconds=benchmark.DECISION_LIMIT_SECONDS,
            search_configuration=benchmark.search_configuration())
        if remaining_budget() <= 0:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
            return status
        download_uri = output_uri + "/inputs"
        root = download_policy(source_uri, Path(workspace) / "policy", policy_hours=368,
                               download_uri=download_uri)
        verification = dict(status="VERIFIED", verified_unix=time.time(),
            source_uri=source_uri, download_uri=download_uri,
            policy_hours=368, policy=profile["label"], outer_iteration=profile["iteration"],
            policy_sha256=profile["policy_sha256"], manifest_sha256=profile["manifest_sha256"])
        write_json(output / "source_verification.json", verification)
        status["source_verification"] = verification
        if remaining_budget() <= 0:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
            return status
        # This helper deliberately discards stdout/stderr on every failure.
        key = read_secret(secret_project, gto_secret)

        def client_factory(provider, action_menu):
            if provider != "gtow":
                raise ValueError("Expected the GTO Wizard benchmark provider")
            return GTOWizardClient(api_key=key, action_menu=action_menu)

        remaining = remaining_budget()
        if remaining <= 0:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
        else:
            import torch
            torch.set_num_threads(1)
            stage("BENCHMARK")
            try:
                # The benchmark owns child shutdown on every return/error path.
                report = benchmark.run_benchmark(root, output / "benchmark",
                    max_seconds=remaining, client_factory=client_factory)
            except Exception:
                # Do not print an unforeseen client exception that might contain
                # headers or a server body. The durable report carries its type.
                raise RuntimeError("GTO Wizard benchmark failed; inspect sanitized reports") from None
            if not isinstance(report, dict) or not isinstance(report.get("status"), str):
                raise ValueError("Advanced GTO Wizard must return an explicit completion status")
            if report.get("workers_stopped") is not True:
                report.update(status="INCOMPLETE_WORKER_SHUTDOWN",
                    reason="Search subprocess shutdown was not confirmed")
                write_json(output / "benchmark/report.json", report)
                raise RuntimeError("Search subprocess shutdown was not confirmed")
            status["benchmark"] = {name: report[name] for name in
                ("status", "completed_confirmation_hands", "completed_pilot_hands",
                 "fresh_hand_attempts", "unresolved_hand_attempt", "search_diagnostics",
                 "search_diagnostics_scope", "completed_search_diagnostics", "decision_timing",
                 "completed_decision_timing", "estimate", "raw_estimate", "error_type", "reason",
                 "workers_stopped", "wall_seconds", "total_winnings_bb", "http_timing",
                 "workers", "hands_per_worker", "worker_summary", "worker_progress",
                 "unresolved_hand_attempts", "unresolved_hands", "coordinator_timing", "issued_new_hands",
                 "incomplete_sample_warning", "diagnostics_incomplete") if name in report}
            # Avoid echoing provider-controlled reason strings in process logs.
            print(json.dumps(dict(phase="benchmark", status=report["status"],
                completed_confirmation_hands=report.get("completed_confirmation_hands", 0),
                workers_stopped=True)), flush=True)
            stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--secret-project", default=DEFAULT_SECRET_PROJECT)
    parser.add_argument("--gto-secret", default=DEFAULT_GTO_SECRET)
    parser.add_argument("--max-hours", type=float, default=96.)
    parser.add_argument("--task-max-hours", type=float, default=100.)
    args = vars(parser.parse_args(argv))

    def hard_stop(signum, frame):
        os._exit(143)

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.alarm(PUBLICATION_RESERVE_SECONDS)
        raise KeyboardInterrupt("Batch advanced-GTO-Wizard benchmark terminated")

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
