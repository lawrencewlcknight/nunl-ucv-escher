"""Bounded Batch continuation to 2,000 duplicate pairs, preserving the first run."""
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

from . import parallel_search_cloud as base
from . import parallel_search_extension as protocol

TASK_MAX_SECONDS = base.TASK_MAX_SECONDS
EVALUATION_DESIGN = dict(workers=3, threads=16, pilot_groups=0,
    main_groups=protocol.NEW_GROUPS, group_start=protocol.PRIOR_GROUPS,
    seed=protocol.SEED, alpha=.05)
REFERENCE_MANIFEST = Path(__file__).with_name("parallel_search_extension_reference.json")
ANALYTICS_FILES = (*base.ANALYTICS_FILES, "extension_design.json", "prior_verification.json",
    "reference_verification.json", "pooled.json", "pooled.jsonl",
    *("prior/" + name for name in protocol.PRIOR_FILES))
DOWNLOAD_FILES = tuple(name for name in ANALYTICS_FILES if name not in ("progress.json", "progress.jsonl"))


def verify_runtime_sources(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    manifest = json.loads(REFERENCE_MANIFEST.read_text())
    for name, expected in manifest["files"].items():
        path = root / name
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Original agent/runtime source changed: " + name)
    return dict(status="VERIFIED", reference_run=manifest["reference_run"],
        original_source_sha256=manifest["source_sha256"], files_verified=len(manifest["files"]),
        scope=manifest["scope"])


def validate_destination(source_uri, output_uri):
    for protected in (source_uri.rstrip("/"), protocol.PRIOR_URI):
        if (output_uri == protected or output_uri.startswith(protected + "/")
                or protected.startswith(output_uri + "/")):
            raise ValueError("Extension output must not overlap the prior run or P368 source")


def snapshot_analytics(output, snapshot):
    output, snapshot = Path(output), Path(snapshot)
    for name in ANALYTICS_FILES:
        source, target = output / name, snapshot / name
        if source.is_symlink() or source.parent.is_symlink():
            raise ValueError("Analytics paths must not be symbolic links")
        if not source.is_file():
            continue
        data = source.read_bytes()
        if source.suffix == ".jsonl":
            data = data[:data.rfind(b"\n") + 1]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


@contextmanager
def publication(workspace, output_uri):
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=False)
    output = root / "results"
    output.mkdir()
    status = dict(status="PREPARING", experiment=protocol.EXPERIMENT, output_uri=output_uri,
        prior_run=protocol.PRIOR_RUN, publication_interval_seconds=base.PUBLICATION_INTERVAL)
    stop = threading.Event()

    def stage(value):
        status.update(status=value, updated_unix=time.time())
        base.write_json(output / "cloud_status.json", status)

    def sync():
        with tempfile.TemporaryDirectory(prefix="extension-analytics-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_analytics(output, snapshot)
            base.storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            base.storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(base.PUBLICATION_INTERVAL):
            try:
                sync()
            except Exception as exc:
                print("Periodic extension publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="extension-publisher")
    publisher.start()
    try:
        yield output, status, stage
    except BaseException as exc:
        status["error_type"] = type(exc).__name__
        stage("INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED")
        raise
    finally:
        stop.set()
        publisher.join(timeout=base.PUBLISHER_JOIN_SECONDS)
        if publisher.is_alive():
            raise TimeoutError("Extension publisher exceeded its bounded transfer budget")
        if not (output / "report.json").exists():
            base.write_json(output / "report.json", dict(experiment=protocol.EXPERIMENT,
                status=status["status"], play_started=False, exploratory=True,
                completed_groups=0, completed_hands=0, workers_stopped=True,
                error_type=status.get("error_type"), reason="Extension evaluation did not start."))
        sync()


def run_worker(workspace, source_uri, output_uri, *, workers=3, threads=16,
               task_max_seconds=TASK_MAX_SECONDS):
    if workers != 3 or threads != 16 or task_max_seconds != TASK_MAX_SECONDS:
        raise ValueError("Extension requires three matches, 16 native threads and the 12h cap")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    validate_destination(source_uri, output_uri)
    started = float(os.environ.get("PARALLEL_SEARCH_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    deadline = started + task_max_seconds - base.PUBLICATION_RESERVE_SECONDS
    with publication(workspace, output_uri) as (output, status, stage):
        status.update(task_started_unix=started, task_max_seconds=task_max_seconds,
            evaluation_deadline_unix=deadline, publication_reserve_seconds=base.PUBLICATION_RESERVE_SECONDS,
            evaluation_design=EVALUATION_DESIGN, total_target_hands=2 * protocol.TOTAL_GROUPS)
        base.write_json(output / "extension_design.json", dict(experiment=protocol.EXPERIMENT,
            prior_uri=protocol.PRIOR_URI, prior_files=protocol.PRIOR_FILES,
            evaluation_design=EVALUATION_DESIGN, pooled_target_groups=protocol.TOTAL_GROUPS,
            extension_chosen_after_initial_results=True, confirmatory=False))

        def expired():
            if time.time() >= deadline:
                stage("INCOMPLETE_SETUP_TIME_LIMIT")
                return True
            return False

        if expired():
            return status
        base.write_json(output / "reference_verification.json", verify_runtime_sources())
        prior = output / "prior"
        prior.mkdir()
        for name in protocol.PRIOR_FILES:
            if expired():
                return status
            base.storage("cp", output_uri + "/prior_inputs/" + name, prior / name)
        verified = protocol.validate_prior(prior)
        base.write_json(output / "prior_verification.json", dict(status="VERIFIED",
            prior_uri=protocol.PRIOR_URI, files=verified["files"],
            completed_groups=protocol.PRIOR_GROUPS, source_of_rows="immutable completed prior run"))
        if expired():
            return status
        checkpoint, metadata = base.download_policy(source_uri, Path(workspace) / "policy",
            download_uri=output_uri + "/inputs")
        verification = dict(metadata, status="VERIFIED", verified_unix=time.time())
        base.write_json(output / "source_verification.json", verification)
        if expired():
            return status
        import torch
        from .parallel_range_search import warmup_compiled, verify_backend
        from .parallel_search_evaluate import run_evaluation
        torch.set_num_threads(1)
        stage("VERIFYING_NATIVE_BACKEND")
        backend, checks = warmup_compiled(), verify_backend()
        if not isinstance(checks, dict) or checks.get("status") != "VERIFIED":
            raise ValueError("Native backend did not pass reference verification")
        base.write_json(output / "backend_verification.json", dict(metadata=backend,
            verification=checks, native_threads=threads, torch_threads=1,
            compilation_outside_decision_clock=True))
        if expired():
            return status
        stage("EVALUATING")
        report = run_evaluation(checkpoint, output, max_seconds=deadline - time.time(),
            configurations=base.policy_configurations(), source_metadata=verification,
            **EVALUATION_DESIGN)
        status["evaluation"] = {key: report[key] for key in (
            "status", "completed_groups", "completed_hands", "missing_groups", "workers_stopped")}
        stage("AGGREGATING")
        pooled = protocol.aggregate(prior, output, output)
        status["pooled"] = {key: pooled[key] for key in (
            "status", "completed_groups", "completed_hands", "workers_stopped")}
        stage("COMPLETE" if report["status"] == pooled["status"] == "COMPLETE" else "INCOMPLETE_EXTENSION")
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--task-max-seconds", type=int, default=TASK_MAX_SECONDS)

    def hard_stop(signum, frame):
        os._exit(143)

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.alarm(base.PUBLICATION_RESERVE_SECONDS)
        raise KeyboardInterrupt("Batch extension terminated")

    previous_alarm = signal.signal(signal.SIGALRM, hard_stop)
    previous_term = signal.signal(signal.SIGTERM, terminate)
    try:
        status = run_worker(**vars(parser.parse_args(argv)))
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGTERM, previous_term)
        signal.signal(signal.SIGALRM, previous_alarm)
    if status["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
