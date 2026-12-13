"""Bounded four-shard Batch execution of the frozen December 6 policy.

Runtime reads only staged inputs from its new Praxis run prefix. Shard zero
publishes the pooled result after all four workers publish terminal snapshots.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import threading
import time

from . import protocol

PUBLICATION_INTERVAL = 120
POLL_INTERVAL = 30
DESTINATION_PREFIX = "gs://praxis-citron-391817-fhp-escher-results/hunl/"
ANALYTICS_FILES = (
    "design.json", "report.json", "pairs.jsonl", "progress.json",
    "progress.jsonl", "partial.json", "source_verification.json",
    "reference_verification.json", "cloud_status.json",
)
SHARD_ANALYTICS_FILES = ANALYTICS_FILES
ROOT_ANALYTICS_FILES = ANALYTICS_FILES
RUNNING_STATUSES = {"PREPARING", "EVALUATING", "WAITING_FOR_SHARDS", "AGGREGATING"}


def storage(*args, timeout=120):
    """A bounded transfer; no recursive reads of checkpoint or training data."""
    return subprocess.run(["gcloud", "storage", *map(str, args)], check=True,
                          timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def validate_output_uri(value):
    value = value.rstrip("/")
    if not value.startswith(DESTINATION_PREFIX):
        raise ValueError("Replication output must use the Praxis HUNL bucket")
    name = value[len(DESTINATION_PREFIX):]
    if not name or "/" in name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in name):
        raise ValueError("Use one fresh run name directly below the Praxis HUNL prefix")
    return value


def shard_index_from_environment():
    raw = os.environ.get("BATCH_TASK_INDEX")
    if raw not in tuple(str(i) for i in range(protocol.SHARD_COUNT)):
        raise ValueError("BATCH_TASK_INDEX must identify one of the four shards")
    return int(raw)


def validate_training_metadata(training, marker):
    """Same identity checks as the archived search wrapper, before unpickling."""
    if (training.get("status") != "TRAINING_COMPLETE" or training.get("smoke") is not False
            or training.get("final_recovery_verified") is not True):
        raise ValueError("Requires completed production P368 and verified final reload")
    saved = training["checkpoints"]["P368"]
    for record in (saved, marker):
        if record.get("sha256") != protocol.POLICY_SHA256 or record.get("outer_iteration") != 17331:
            raise ValueError("P368 policy identity differs from the pinned source")
        validation = record["metrics"]["policy_validation"]
        if (validation.get("group_sampling") != "objective_mass"
                or validation.get("policy_sampling_seed") != [20261115, 17331]):
            raise ValueError("P368 requires corrected objective_mass grouping and seed")
    if marker.get("label") != "P368" or marker.get("active_seconds") != saved.get("active_seconds"):
        raise ValueError("P368 marker differs from completed training record")
    return dict(status="VERIFIED", policy="P368", policy_sha256=protocol.POLICY_SHA256,
        source_manifest_sha256=protocol.MANIFEST_SHA256, source_uri=protocol.SOURCE_URI,
        outer_iteration=17331, training_seed=20261115, group_sampling="objective_mass",
        policy_sampling_seed=[20261115, 17331], verified_unix=time.time())


def download_policy(output_uri, root, *, deadline=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    for name in ("continuation.json", "P368.json", "P368.pkl"):
        remaining = 120 if deadline is None else deadline - time.time()
        if remaining <= 0:
            raise TimeoutError("Task budget exhausted while staging policy inputs")
        storage("cp", output_uri + "/inputs/" + name, root / name, timeout=min(120, remaining))
    for name in ("continuation.json", "P368.json", "P368.pkl"):
        path, pinned = root / name, protocol.INPUTS[name]
        if path.stat().st_size != pinned["bytes"] or protocol.sha256(path) != pinned["sha256"]:
            raise ValueError("Staged P368 artifact size/checksum mismatch: " + name)
    metadata = validate_training_metadata(json.loads((root / "continuation.json").read_text()),
                                          json.loads((root / "P368.json").read_text()))
    checkpoint = root / "P368.pkl"
    metadata["staged_input_uri"] = output_uri + "/inputs"
    return checkpoint, metadata


def validate_runtime_versions():
    actual = {"python": platform.python_version()}
    for distribution in ("torch", "numpy", "scipy", "open_spiel"):
        actual[distribution] = importlib.metadata.version(distribution)
    if actual != protocol.RUNTIME_VERSIONS:
        raise ValueError("Runtime versions differ from the frozen replication protocol: " + repr(actual))
    return actual


def snapshot_analytics(output, snapshot):
    """Allowlisted immutable JSON snapshots and complete journal lines only."""
    output, snapshot = Path(output), Path(snapshot)
    snapshot.mkdir(parents=True, exist_ok=True)
    # Read status first. A concurrent final transition can never label older
    # journal contents COMPLETE; publication also serializes stage and snapshot.
    for name in ("cloud_status.json", *[n for n in ANALYTICS_FILES if n != "cloud_status.json"]):
        source, target = output / name, snapshot / name
        if source.is_symlink():
            raise ValueError("Analytics files must not be symbolic links")
        if not source.is_file():
            continue
        with source.open("rb") as reader, target.open("wb") as writer:
            remaining = os.fstat(reader.fileno()).st_size
            last_newline = 0
            while remaining:
                block = reader.read(min(remaining, 1024 * 1024))
                if not block:
                    break
                newline = block.rfind(b"\n")
                if newline >= 0:
                    last_newline = writer.tell() + newline + 1
                writer.write(block)
                remaining -= len(block)
            if source.suffix == ".jsonl":
                writer.truncate(last_newline)


@contextmanager
def publication(workspace, output_uri, *, shard_index=None, interval=PUBLICATION_INTERVAL):
    root = Path(workspace)
    root.mkdir(parents=True, exist_ok=False)
    output = root / "results"
    output.mkdir()
    status = dict(status="PREPARING", experiment=protocol.EXPERIMENT,
        protocol_fingerprint=protocol.fingerprint(), output_uri=output_uri,
        shard_index=shard_index, publication_interval_seconds=interval)
    stop, lock = threading.Event(), threading.RLock()

    def stage(value):
        with lock:
            status.update(status=value, updated_unix=time.time())
            protocol.write_json(output / "cloud_status.json", status)

    def sync():
        with tempfile.TemporaryDirectory(prefix="analytics-", dir=root) as directory:
            snapshot = Path(directory)
            with lock:
                snapshot_analytics(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic analytical publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="replication-analytics-publisher")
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
        try:
            sync()
        except BaseException:
            stage("PUBLICATION_FAILED")
            try:
                storage("cp", output / "cloud_status.json", output_uri + "/cloud_status.json", timeout=60)
            except Exception:
                pass
            raise


def run_evaluator(arguments, *, timeout):
    """Kill the complete evaluator process group if its bounded run fails."""
    command = [sys.executable, "-m", "experiments.p368_advanced_replication.evaluate", *map(str, arguments)]
    environment = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    process = subprocess.Popen(command, env=environment, start_new_session=True)
    try:
        return process.wait(timeout=timeout)
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
        raise


def _read_report(output):
    report = json.loads((Path(output) / "report.json").read_text())
    if not isinstance(report, dict) or not isinstance(report.get("status"), str):
        raise ValueError("Evaluator must write an explicit report status")
    return report


def _terminal_stage(report, exit_code):
    return report["status"] if exit_code == 0 or report["status"] != "COMPLETE" else "EVALUATION_ERROR"


def invalidate_report(output, report, reason):
    """Never leave a confirmatory report when the surrounding job failed."""
    def descriptive(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key == "confirmatory":
                    value[key] = False
                elif key == "inference_label":
                    value[key] = "DESCRIPTIVE_INCOMPLETE"
                else:
                    descriptive(child)
        elif isinstance(value, list):
            for child in value:
                descriptive(child)
    descriptive(report)
    report.update(status="INCOMPLETE", confirmatory=False, cloud_incomplete_reason=reason)
    protocol.write_json(Path(output) / "report.json", report)


def _download_shard(output_uri, index, destination, deadline):
    """A terminal cloud status is the commit marker for its analytical snapshot."""
    destination.mkdir(parents=True, exist_ok=True)
    uri = f"{output_uri}/shards/{index}"
    remaining = deadline - time.time()
    if remaining <= 0:
        return None
    try:
        storage("cp", uri + "/cloud_status.json", destination / "cloud_status.json",
                timeout=min(60, remaining))
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    status = json.loads((destination / "cloud_status.json").read_text())
    if (status.get("protocol_fingerprint") != protocol.fingerprint()
            or status.get("shard_index") != index or status.get("experiment") != protocol.EXPERIMENT
            or (status.get("status") == "COMPLETE" and status.get("output_uri") != uri)):
        raise ValueError("Shard status does not belong to this replication")
    if status.get("status") in RUNNING_STATUSES:
        return None
    mandatory = {"design.json", "report.json", "pairs.jsonl"}
    downloaded = set()
    for name in ANALYTICS_FILES:
        if name == "cloud_status.json":
            continue
        remaining = deadline - time.time()
        if remaining <= 0:
            return None
        target = destination / name
        if name in mandatory:
            # An earlier attempt may have left an old or partial copy. Only a
            # successful transfer in this attempt can satisfy terminal input.
            target.unlink(missing_ok=True)
        try:
            storage("cp", uri + "/" + name, target, timeout=min(60, remaining))
            if name in mandatory and target.is_file() and not target.is_symlink():
                downloaded.add(name)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            # A failed shard may never have produced every analytical file.
            # The aggregator validates mandatory files and full coverage.
            continue
    if status.get("status") == "COMPLETE" and downloaded != mandatory:
        return None
    return status


def collect_shards(output_uri, root, deadline):
    root = Path(root)
    terminal = {}
    while len(terminal) < protocol.SHARD_COUNT and time.time() < deadline:
        for index in range(protocol.SHARD_COUNT):
            if index not in terminal:
                status = _download_shard(output_uri, index, root / "shards" / str(index), deadline)
                if status is not None:
                    terminal[index] = status
        if any(s["status"] != "COMPLETE" for s in terminal.values()):
            break
        if len(terminal) < protocol.SHARD_COUNT:
            time.sleep(min(POLL_INTERVAL, max(0., deadline - time.time())))
    return terminal


def aggregate_run(workspace, output_uri, reference_root, task_deadline):
    with publication(Path(workspace) / "aggregate", output_uri) as (output, status, stage):
        stage("WAITING_FOR_SHARDS")
        input_root = Path(workspace) / "downloaded"
        work_deadline = task_deadline - protocol.PUBLICATION_RESERVE_SECONDS
        terminal = collect_shards(output_uri, input_root, work_deadline - 120)
        status["shards"] = {str(i): s["status"] for i, s in terminal.items()}
        missing = [f"shards/{i}/{name}" for i in range(protocol.SHARD_COUNT)
                   for name in ("design.json", "report.json", "pairs.jsonl")
                   if not (input_root / "shards" / str(i) / name).is_file()]
        if not reference_root.is_dir() or time.time() >= work_deadline or missing:
            protocol.write_json(output / "report.json", dict(status="INCOMPLETE",
                experiment=protocol.EXPERIMENT, protocol_fingerprint=protocol.fingerprint(),
                reason="Aggregation inputs, reference setup or task budget incomplete",
                confirmatory=False, inference_label="DESCRIPTIVE_INCOMPLETE",
                terminal_shards=status["shards"], missing_analytical_files=missing))
            stage("INCOMPLETE")
        else:
            stage("AGGREGATING")
            try:
                code = run_evaluator(["aggregate", "--reference-root", reference_root,
                    "--input-root", input_root, "--output", output],
                    timeout=max(1., work_deadline - time.time()))
                report = _read_report(output)
            except Exception as exc:
                code = 1
                report = dict(status="EVALUATION_ERROR", experiment=protocol.EXPERIMENT,
                    protocol_fingerprint=protocol.fingerprint(), confirmatory=False,
                    inference_label="DESCRIPTIVE_INCOMPLETE", error_type=type(exc).__name__,
                    reason="Pooled aggregation did not produce a verified report")
                protocol.write_json(output / "report.json", report)
            final = _terminal_stage(report, code)
            if (len(terminal) != protocol.SHARD_COUNT
                    or any(s["status"] != "COMPLETE" for s in terminal.values())):
                if report["status"] == "COMPLETE":
                    invalidate_report(output, report, "All four published COMPLETE shards are required")
                final = "INCOMPLETE" if final == "COMPLETE" else final
            if code != 0 and report["status"] == "COMPLETE":
                invalidate_report(output, report, "Aggregator subprocess exited unsuccessfully")
            stage(final)
    return status


def run_worker(workspace, output_uri):
    output_uri = validate_output_uri(output_uri)
    index = shard_index_from_environment()
    started = float(os.environ.get("ADVANCED_REPLICATION_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started <= 0 or started > time.time() + 1:
        raise ValueError("Invalid Batch bootstrap start timestamp")
    task_deadline = started + protocol.TASK_MAX_SECONDS
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=False)
    reference_root = workspace.parent / "reference"
    shard_error = None
    try:
        with publication(workspace / "shard", f"{output_uri}/shards/{index}", shard_index=index) as (output, status, stage):
            status["runtime_versions"] = validate_runtime_versions()
            if reference_root.exists():
                reference = protocol.verify_reference(reference_root)
            else:
                protocol.extract_reference(reference_root)
                reference = protocol.verify_reference(reference_root)
            protocol.write_json(output / "reference_verification.json", reference)
            checkpoint, metadata = download_policy(output_uri, workspace / "policy",
                deadline=task_deadline - protocol.PUBLICATION_RESERVE_SECONDS - 60)
            protocol.write_json(output / "source_verification.json", metadata)
            status.update(workers=protocol.WORKERS, torch_threads=1,
                source_verification=metadata, reference_verification=reference,
                evaluation_max_seconds=protocol.EVALUATION_MAX_SECONDS,
                task_max_seconds=protocol.TASK_MAX_SECONDS)
            remaining = min(protocol.EVALUATION_MAX_SECONDS,
                task_deadline - time.time() - protocol.PUBLICATION_RESERVE_SECONDS - 60)
            if remaining <= 0:
                stage("INCOMPLETE_SETUP_TIME_LIMIT")
            else:
                stage("EVALUATING")
                code = run_evaluator(["run", "--reference-root", reference_root,
                    "--checkpoint", checkpoint, "--output", output,
                    "--shard-index", index, "--max-seconds", remaining], timeout=remaining + 60)
                report = _read_report(output)
                if code != 0 and report["status"] == "COMPLETE":
                    invalidate_report(output, report, "Evaluator subprocess exited unsuccessfully")
                status["evaluation"] = {key: report[key] for key in
                    ("status", "completed_groups", "completed_hands", "workers_stopped") if key in report}
                stage(_terminal_stage(report, code))
    except Exception as exc:
        shard_error = exc
        status = dict(status="FAILED", error_type=type(exc).__name__)
    if index == 0:
        aggregate = aggregate_run(workspace, output_uri, reference_root, task_deadline)
        if shard_error is not None:
            raise shard_error
        return aggregate
    if shard_error is not None:
        raise shard_error
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output-uri", required=True)
    args = vars(parser.parse_args(argv))

    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt("Batch replication terminated")

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        status = run_worker(**args)
    finally:
        signal.signal(signal.SIGTERM, previous)
    if status["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
