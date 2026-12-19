"""Bounded Batch worker for the frozen P200--P368 average-policy round robin.

Imports stay standard-library-only: preparing a job must not deserialize models.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import tempfile
import threading
import time

from . import checkpoint_round_robin_contract as contract
from .checkpoint_round_robin_sources import file_pins, load_sources, verify_inputs
from .storage_transfer import run_transfer

EXPERIMENT = contract.EXPERIMENT_ID
TASK_MAX_SECONDS = contract.TASK_SECONDS
SETUP_MAX_SECONDS = contract.SETUP_SECONDS
EVALUATION_SECONDS = contract.EVALUATION_SECONDS
FINALIZATION_SECONDS = contract.FINALIZATION_SECONDS
PUBLICATION_INTERVAL = 300
PUBLICATION_TIMEOUT = 120
JOURNAL_PUBLICATION_TIMEOUT = 1800
PUBLISHER_JOIN_SECONDS = 250
BUCKET = "gs://praxis-citron-391817-fhp-escher-results/hunl"
ANALYTICS_FILES = (
    "manifest.json", "plan.json", "report.json", "comparison_report.md",
    "winrate_matrix.json", "league_table.json", "progress.json",
    "source_verification.json", "cloud_status.json",
)
DOWNLOAD_FILES = tuple(name for name in ANALYTICS_FILES if name != "progress.json") + ("completion.json",)
RAW_JOURNAL = "paired_scores.jsonl"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def storage(*arguments, timeout=PUBLICATION_TIMEOUT):
    return run_transfer(["gcloud", "storage", *map(str, arguments)], timeout=timeout)


def validate_destination(output_uri):
    if (not isinstance(output_uri, str)
            or not re.fullmatch(re.escape(BUCKET) + r"/hunl-p200-p368-round-robin-[a-z0-9-]+", output_uri)):
        raise ValueError("Use a dedicated P200--P368 round-robin destination in the Praxis bucket")
    for item in file_pins().values():
        source = item["uri"]
        if source == output_uri or source.startswith(output_uri + "/") or output_uri.startswith(source + "/"):
            raise ValueError("Output must not overlap any frozen checkpoint or provenance object")


def download_inputs(root, input_uri, *, setup_deadline):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    for relative, pin in file_pins().items():
        remaining = setup_deadline - time.time()
        if remaining <= 0:
            raise TimeoutError("Setup budget expired while downloading frozen policies")
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        storage("cp", input_uri + "/" + relative, target, timeout=min(PUBLICATION_TIMEOUT, remaining))
        if (target.is_symlink() or target.stat().st_size != pin["size"] or digest(target) != pin["sha256"]):
            raise ValueError("Frozen source checksum or size mismatch: " + relative)
    # Every serialized file has passed its byte identity checks before this
    # metadata validator, and before the evaluator may deserialize a policy.
    specs, sources = verify_inputs(root)
    return dict(status="VERIFIED", all_source_objects_verified=True,
                original_sources_preserved=True, source_metadata=sources,
                pinned_objects=file_pins(), input_uri=input_uri,
                policy_labels=list(specs), verified_unix=time.time())


def snapshot_analytics(output, target):
    """Only small explicit reports; neither models nor the large pair journal."""
    output, target = Path(output), Path(target)
    for name in ANALYTICS_FILES:
        source = output / name
        if source.is_symlink():
            raise ValueError("Analytical output must not be a symbolic link")
        if source.is_file():
            shutil.copyfile(source, target / name)


def ensure_report(output, status):
    path = Path(output) / "report.json"
    if not path.exists():
        write_json(path, dict(experiment=EXPERIMENT, status=status["status"],
            evaluation_started=status.get("evaluation_started", False),
            completed_groups=0 if not status.get("evaluation_started") else None,
            workers_stopped=status.get("workers_stopped", True),
            source_preserved=status.get("source_preserved"), error_type=status.get("error_type"),
            reason="Evaluation did not produce its final report; inspect progress and any preserved paired scores."))


@contextmanager
def publication(workspace, output_uri, *, interval=PUBLICATION_INTERVAL):
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=False)
    output = root / "results"
    output.mkdir()
    stop = threading.Event()
    status = dict(status="PREPARING", experiment=EXPERIMENT, output_uri=output_uri,
                  evaluation_started=False, workers_stopped=True)

    def stage(value):
        status.update(status=value, updated_unix=time.time())
        write_json(output / "cloud_status.json", status)

    def sync_small():
        with tempfile.TemporaryDirectory(prefix="round-robin-reports-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_analytics(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync_small()
            except Exception as exc:
                print("Round-robin analytical snapshot failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="round-robin-publisher")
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
                raise TimeoutError("Periodic publication did not stop within its bounded transfer allowance")
            ensure_report(output, status)
            # A completion receipt is sent only after the final journal and
            # all reports. The large journal is never in the download allowlist.
            journal = output / RAW_JOURNAL
            if journal.is_symlink():
                raise ValueError("Pair journal must not be a symbolic link")
            published = []
            if journal.is_file():
                storage("cp", journal, output_uri + "/" + RAW_JOURNAL,
                        timeout=JOURNAL_PUBLICATION_TIMEOUT)
                published.append(dict(name=RAW_JOURNAL, bytes=journal.stat().st_size, sha256=digest(journal)))
            sync_small()
            for name in ANALYTICS_FILES:
                path = output / name
                if path.is_file():
                    published.append(dict(name=name, bytes=path.stat().st_size, sha256=digest(path)))
            receipt = dict(experiment=EXPERIMENT, status=status["status"],
                final_publication_complete=True, workers_stopped=status.get("workers_stopped") is True,
                source_preserved=status.get("source_preserved"), artifacts=published, created_unix=time.time())
            write_json(output / "completion.json", receipt)
            storage("cp", output / "completion.json", output_uri + "/completion.json")
        except Exception as exc:
            status.update(evaluation_status=status.get("status"), publication_error_type=type(exc).__name__)
            stage("FAILED_PUBLICATION")
            ensure_report(output, status)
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


def run_worker(workspace, output_uri, *, task_max_seconds=TASK_MAX_SECONDS):
    validate_destination(output_uri)
    if task_max_seconds != TASK_MAX_SECONDS:
        raise ValueError("Round robin has a fixed 16-hour total task cap")
    started = float(os.environ.get("CHECKPOINT_ROUND_ROBIN_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    setup_deadline = started + SETUP_MAX_SECONDS
    with publication(workspace, output_uri) as (output, status, stage):
        status.update(task_started_unix=started, task_max_seconds=TASK_MAX_SECONDS,
            setup_deadline_unix=setup_deadline, setup_includes_worker_initialization=True,
            evaluation_max_seconds=EVALUATION_SECONDS, finalization_reserve_seconds=FINALIZATION_SECONDS,
            evaluation_clock_starts_after_all_workers_ready=True, workers=contract.WORKERS,
            torch_threads_per_worker=1, target_groups=contract.TARGET_GROUPS,
            target_hands=contract.TARGET_GROUPS * contract.HANDS_PER_GROUP,
            pilot_groups=0, training=False, search=False, slumbot=False)
        if time.time() >= setup_deadline:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
            return status
        try:
            verification = download_inputs(Path(workspace) / "inputs", output_uri + "/inputs",
                                           setup_deadline=setup_deadline)
        except TimeoutError:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
            return status
        write_json(output / "source_verification.json", verification)
        status["source_preserved"] = True
        remaining = setup_deadline - time.time()
        if remaining <= 0:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
            return status
        from .checkpoint_round_robin import run_evaluation
        remaining = setup_deadline - time.time()
        if remaining <= 0:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
            return status
        status.update(evaluation_started=True, workers_stopped=False)
        stage("INITIALIZING_EVALUATION_WORKERS")
        report = run_evaluation(Path(workspace) / "inputs", output,
            workers=contract.WORKERS, max_seconds=EVALUATION_SECONDS, smoke=False,
            initialization_max_seconds=min(contract.INITIALIZATION_SECONDS, remaining))
        if not isinstance(report, dict) or not isinstance(report.get("status"), str):
            raise ValueError("Evaluator must return a report with an explicit status")
        status["workers_stopped"] = report.get("workers_stopped") is True
        status["source_preserved"] = report.get("source_preserved") is True
        if not status["workers_stopped"]:
            report.update(evaluation_status=report["status"], status="FAILED_WORKER_STOP")
        if report.get("source_preserved") is not True:
            report.update(evaluation_status=report["status"], status="FAILED_SOURCE_PRESERVATION")
        write_json(output / "report.json", report)
        status["evaluation"] = {key: report[key] for key in (
            "status", "completed_groups", "completed_hands", "workers_stopped", "source_preserved") if key in report}
        stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--task-max-seconds", default=TASK_MAX_SECONDS, type=int)
    args = vars(parser.parse_args(argv))

    def hard_stop(signum, frame):
        os._exit(143)

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.alarm(FINALIZATION_SECONDS - 30)
        raise KeyboardInterrupt("Round-robin Batch task terminated")

    old_alarm = signal.signal(signal.SIGALRM, hard_stop)
    old_term = signal.signal(signal.SIGTERM, terminate)
    try:
        status = run_worker(**args)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_alarm)
        signal.signal(signal.SIGTERM, old_term)
    if status["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
