"""Pinned P368 inference-only search comparison and analytics-only publication."""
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

from .benchmark_sources import benchmark_profile
from .checkpointing import sha256_file
from .storage_transfer import run_transfer
from .train import write_json

PUBLICATION_INTERVAL = 120
PUBLICATION_RESERVE_SECONDS = 900
ANALYTICS_FILES = (
    "cloud_status.json", "source_metadata.json", "evaluation/design.json",
    "evaluation/pilot.json", "evaluation/plan.json", "evaluation/confirmatory.json",
    "evaluation/report.json", "evaluation/pilot.jsonl", "evaluation/confirmatory.jsonl",
    "evaluation/progress.json", "evaluation/progress.jsonl",
)
DOWNLOAD_FILES = ("launch.json", "cloud_status.json", "source_metadata.json",
                  "evaluation/design.json", "evaluation/pilot.json", "evaluation/plan.json",
                  "evaluation/confirmatory.json", "evaluation/report.json", "evaluation/progress.json")
EVALUATION_DESIGN = dict(pilot_groups=16, minimum=1000, maximum=20000,
                         effect_bb100=2.0, alpha=0.05, power=0.8, seed=582019)


def storage(*args):
    return run_transfer(["gcloud", "storage", *map(str, args)], timeout=120)


def validate_training_metadata(training, marker, profile):
    """Validate JSON metadata before any executable checkpoint deserialization."""
    if (training.get("status") != "TRAINING_COMPLETE" or training.get("smoke") is not False
            or training.get("final_recovery_verified") is not True):
        raise ValueError("Requires completed production P368 with verified final reload")
    saved = training["checkpoints"]["P368"]
    for record in (saved, marker):
        if (record.get("sha256") != profile["policy_sha256"]
                or record.get("outer_iteration") != profile["iteration"]):
            raise ValueError("P368 policy identity differs from the pinned source")
        validation = record["metrics"]["policy_validation"]
        if (validation.get("group_sampling") != "objective_mass"
                or validation.get("policy_sampling_seed") != [profile["seed"], profile["iteration"]]):
            raise ValueError("P368 requires corrected objective_mass grouping and seed")
    if marker.get("label") != "P368" or marker.get("active_seconds") != saved.get("active_seconds"):
        raise ValueError("P368 marker differs from the completed training record")
    return dict(policy="P368", policy_sha256=profile["policy_sha256"],
                source_manifest_sha256=profile["manifest_sha256"], source_uri=profile["uri"],
                outer_iteration=profile["iteration"], training_seed=profile["seed"],
                group_sampling="objective_mass", policy_sampling_seed=[profile["seed"], profile["iteration"]])


def download_policy(source_uri, root):
    profile = benchmark_profile(368)
    if source_uri.rstrip("/") != profile["uri"]:
        raise ValueError("Source URI differs from pinned P368")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    for name, digest in (("continuation.json", profile["manifest_sha256"]), ("P368.json", None)):
        storage("cp", source_uri.rstrip("/") + "/" + name, root / name)
        if digest is not None and sha256_file(root / name) != digest:
            raise ValueError("P368 artifact checksum mismatch: " + name)
    metadata = validate_training_metadata(json.loads((root / "continuation.json").read_text()),
                                          json.loads((root / "P368.json").read_text()), profile)
    checkpoint = root / "P368.pkl"
    storage("cp", source_uri.rstrip("/") + "/P368.pkl", checkpoint)
    if sha256_file(checkpoint) != profile["policy_sha256"]:
        raise ValueError("P368 artifact checksum mismatch: P368.pkl")
    return checkpoint, metadata


def snapshot_analytics(output, snapshot):
    """Explicit allowlist excludes policy weights, recovery states and source."""
    output, snapshot = Path(output), Path(snapshot)
    for name in ANALYTICS_FILES:
        source, target = output / name, snapshot / name
        if not source.is_file():
            continue
        if source.is_symlink():
            raise ValueError("Analytics files must not be symbolic links")
        target.parent.mkdir(parents=True, exist_ok=True)
        # Reports are atomically replaced; journal snapshots include complete lines only.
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
    root.mkdir(parents=True, exist_ok=False)  # Reusing a VM directory cannot rerun a match.
    output = root / "results"
    output.mkdir()
    status = dict(status="PREPARING", output_uri=output_uri, publication_interval_seconds=interval)
    stop = threading.Event()

    def stage(value):
        status["status"] = value
        write_json(output / "cloud_status.json", status)

    def sync():
        with tempfile.TemporaryDirectory(prefix="analytics-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_analytics(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")

    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic analytics publication failed: " + type(exc).__name__, flush=True)

    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="search-analytics-publisher")
    publisher.start()
    try:
        yield output, status, stage
    except BaseException as exc:
        status["error_type"] = type(exc).__name__
        stage("INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED")
        raise
    finally:
        stop.set()
        publisher.join()  # Each in-flight transfer has its own bounded timeout.
        sync()  # A failed final publication must fail the Batch task.


def run_worker(workspace, source_uri, output_uri, config, *, workers=16,
               max_seconds=22 * 3600, task_max_seconds=24 * 3600):
    if workers != 16 or task_max_seconds not in (8 * 3600, 24 * 3600):
        raise ValueError("Pinned comparison requires 16 workers and an 8h or 24h task cap")
    if not math.isfinite(max_seconds) or not 0 < max_seconds <= task_max_seconds - 2 * 3600:
        raise ValueError("Evaluation must reserve at least two hours within the task cap")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    if (source_uri == output_uri or source_uri.startswith(output_uri + "/")
            or output_uri.startswith(source_uri + "/")):
        raise ValueError("Use a separate comparison output prefix")
    started = float(os.environ.get("SEARCH_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    with publication(workspace, output_uri) as (output, status, stage):
        checkpoint, metadata = download_policy(source_uri, Path(workspace) / "policy")
        write_json(output / "source_metadata.json", metadata)
        status.update(source_metadata=metadata, workers=workers, torch_threads=1,
                      task_max_seconds=task_max_seconds, evaluation_max_seconds=max_seconds)
        remaining = min(max_seconds, started + task_max_seconds - time.time() - PUBLICATION_RESERVE_SECONDS)
        if remaining <= 0:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
        else:
            import torch
            from .modicum import ModicumConfig
            from .search_evaluate import comparison_description, run_evaluation
            torch.set_num_threads(1)
            parsed_config = config if isinstance(config, ModicumConfig) else ModicumConfig(**config)
            status["comparison"] = comparison_description(parsed_config)
            stage("EVALUATING")
            report = run_evaluation(checkpoint, output / "evaluation", config=parsed_config,
                workers=workers, max_seconds=remaining, source_metadata=metadata, **EVALUATION_DESIGN)
            status["evaluation"] = {key: report[key] for key in
                ("status", "inference_label", "error_type", "reason") if key in report}
            stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--config-json", type=json.loads, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max-seconds", type=float, default=22 * 3600)
    parser.add_argument("--task-max-seconds", type=int, default=24 * 3600)
    args = vars(parser.parse_args(argv))
    args["config"] = args.pop("config_json")
    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt("Batch comparison terminated")
    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        status = run_worker(**args)
    finally:
        signal.signal(signal.SIGTERM, previous)
    if status["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
