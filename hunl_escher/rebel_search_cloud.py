"""Offline public-belief learning, independent validation and gated HUNL evaluation."""
from contextlib import contextmanager
from dataclasses import asdict
import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import signal
import tempfile
import threading
import time

from .search_comparison_cloud import download_policy
from .storage_transfer import run_transfer
from .train import write_json

EXPERIMENT = "hunl_p368_rebel_pbs_search_v1"
PUBLICATION_INTERVAL = 120
PUBLICATION_RESERVE_SECONDS = 900
ANALYTICS_FILES = (
    "cloud_status.json", "source_verification.json", "backend_verification.json",
    "learned_manifest.json", "report.json",
    "training/training_design.json", "training/training_report.json",
    "training/curriculum_report.jsonl", "training/teacher_report.jsonl",
    "training/selfplay_report.jsonl", "training/value_validation.json",
    "training/policy_validation.json", "training/rollout_validation.json",
    "training/support_report.json",
    "evaluation/design.json", "evaluation/plan.json", "evaluation/pilot.json",
    "evaluation/pilot.jsonl", "evaluation/confirmatory.json", "evaluation/confirmatory.jsonl",
    "evaluation/progress.json", "evaluation/report.json",
)
EVALUATION_DESIGN = dict(pilot_groups=16, minimum=500, maximum=10000,
    seed=20261211, effect_bb100=2., alpha=.05, power=.8)


def training_configuration():
    from .rebel_training import RebelTrainingConfig
    return json.loads(json.dumps(asdict(RebelTrainingConfig())))


def storage(*args):
    return run_transfer(["gcloud", "storage", *map(str, args)], timeout=120)


def snapshot_analytics(output, snapshot):
    output, snapshot = Path(output), Path(snapshot)
    names = sorted(ANALYTICS_FILES, key=lambda n: (n != "cloud_status.json", n.endswith(".jsonl"), n))
    for name in names:
        source, target = output / name, snapshot / name
        if any(p.is_symlink() for p in (source, *source.parents)
               if p == output or output in p.parents):
            raise ValueError("Analytics paths must not be symbolic links")
        if not source.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as reader, target.open("wb") as writer:
            remaining, last_newline = os.fstat(reader.fileno()).st_size, 0
            while remaining:
                chunk = reader.read(min(remaining, 1024 * 1024))
                if not chunk:
                    break
                index = chunk.rfind(b"\n")
                if index >= 0:
                    last_newline = writer.tell() + index + 1
                writer.write(chunk)
                remaining -= len(chunk)
            if source.suffix == ".jsonl":
                writer.truncate(last_newline)


def publish_learned(artifacts, output_uri, blueprint_sha256):
    """Upload only integrity-checked manifest entries to a separate model prefix."""
    artifacts = Path(artifacts)
    if artifacts.is_symlink() or (artifacts / "manifest.json").is_symlink():
        raise ValueError("Learned artifacts must not be symbolic links")
    manifest = json.loads((artifacts / "manifest.json").read_text())
    if manifest.get("quality_gate_passed") is not True or manifest.get("blueprint_sha256") != blueprint_sha256:
        raise ValueError("Learned artifact gate or frozen blueprint identity differs")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Learned manifest has no artifact files")
    verified = []
    for name, expected in files.items():
        path = PurePosixPath(name)
        if (path.is_absolute() or not path.parts or any(p in (".", "..", "") for p in path.parts)
                or str(path) != name or name == "manifest.json" or "\\" in name):
            raise ValueError("Unsafe learned artifact path")
        source = artifacts / path
        if any(p.is_symlink() for p in (source, *source.parents)
               if p == artifacts or artifacts in p.parents):
            raise ValueError("Learned artifacts must not be symbolic links")
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError("Learned artifact checksum differs")
        verified.append((source, name))
    # Verify every entry before the first upload; the manifest is the last marker.
    for source, name in verified:
        storage("cp", source, output_uri + "/learned/" + name)
    storage("cp", artifacts / "manifest.json", output_uri + "/learned/manifest.json")
    return manifest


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
        if value == "EVALUATING":
            status["evaluation_started"] = True
        write_json(output / "cloud_status.json", status)
    def sync():
        with tempfile.TemporaryDirectory(prefix="rebel-analytics-", dir=root) as directory:
            snapshot = Path(directory)
            snapshot_analytics(output, snapshot)
            storage("rsync", "--recursive", "--exclude", r"^cloud_status\.json$", snapshot, output_uri)
            storage("cp", snapshot / "cloud_status.json", output_uri + "/cloud_status.json")
    def loop():
        while not stop.wait(interval):
            try:
                sync()
            except Exception as exc:
                print("Periodic rebel publication failed: " + type(exc).__name__, flush=True)
    stage("PREPARING")
    publisher = threading.Thread(target=loop, daemon=True, name="rebel-analytics-publisher")
    publisher.start()
    try:
        yield output, status, stage
    except BaseException as exc:
        status["error_type"] = type(exc).__name__
        stage("INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED")
        raise
    finally:
        stop.set()
        publisher.join(timeout=250)
        if publisher.is_alive():
            raise TimeoutError("Periodic publisher exceeded transfer deadline")
        if not (output / "report.json").exists():
            partial_path = output / "evaluation/report.json"
            partial = json.loads(partial_path.read_text()) if partial_path.is_file() else {}
            write_json(output / "report.json", dict(partial, status=status["status"],
                evaluation_started=bool(status.get("evaluation_started") or partial),
                evaluation_status=partial.get("status"), error_type=status.get("error_type"),
                reason="Pipeline ended before a final pipeline report was available."))
        sync()


def run_worker(workspace, source_uri, output_uri, *, workers=4, threads=4,
               training_hours=96., max_hours=24., task_max_hours=124.):
    if (workers, threads, training_hours, max_hours, task_max_hours) != (4, 4, 96, 24, 124):
        raise ValueError("Pinned rebel experiment requires four workers/four threads and 96h/24h/124h caps")
    source_uri, output_uri = source_uri.rstrip("/"), output_uri.rstrip("/")
    if source_uri == output_uri or source_uri.startswith(output_uri + "/") or output_uri.startswith(source_uri + "/"):
        raise ValueError("Use a separate rebel experiment prefix")
    started = float(os.environ.get("REBEL_SEARCH_TASK_STARTED_UNIX", time.time()))
    if not math.isfinite(started) or started > time.time() + 1:
        raise ValueError("Invalid Batch task start timestamp")
    def remaining():
        return started + task_max_hours * 3600 - time.time() - PUBLICATION_RESERVE_SECONDS
    with publication(workspace, output_uri) as (output, status, stage):
        checkpoint, metadata = download_policy(source_uri, Path(workspace) / "policy")
        verification = dict(metadata, status="VERIFIED", verified_unix=time.time())
        write_json(output / "source_verification.json", verification)
        status.update(source_verification=verification, workers=workers, torch_threads=threads,
            training_max_hours=training_hours, evaluation_max_hours=max_hours, task_max_hours=task_max_hours,
            evaluation_design=EVALUATION_DESIGN, training_configuration=training_configuration())
        import torch
        from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload, sha256_file
        from .game import load_hunl_game
        from .persistent_range_search import warmup_compiled
        from .rebel_training import RebelTrainingConfig, train_rebel, load_validated_artifacts
        from .rebel_search_evaluate import run_evaluation
        torch.set_num_threads(threads)
        backend = warmup_compiled()
        write_json(output / "backend_verification.json", dict(metadata=backend,
            native_threads=threads, torch_threads=threads, verified_unix=time.time(),
            compilation_outside_decision_clock=True))
        training_seconds = min(training_hours * 3600, remaining() - max_hours * 3600)
        if training_seconds <= 0:
            stage("INCOMPLETE_SETUP_TIME_LIMIT")
            return status
        payload = load_checkpoint_payload(checkpoint)
        game = load_hunl_game(payload["game"]["action_menu"])
        blueprint = LoadedHUNLPolicy(game, checkpoint)
        stage("TRAINING_AND_VALIDATING")
        def training_progress(value):
            status["training_progress"] = value
            stage("TRAINING_AND_VALIDATING")
        training = train_rebel(game, blueprint, output / "training",
            RebelTrainingConfig(**training_configuration()), time.monotonic() + training_seconds,
            progress=training_progress)
        status["training"] = training
        if training.get("status") != "READY" or training.get("quality_gate", {}).get("passed") is not True:
            result_status = ("INCOMPLETE_TRAINING_TIME_LIMIT"
                if training.get("status") == "INCOMPLETE_TRAINING_TIME_LIMIT" else "QUALITY_GATE_FAILED")
            stage(result_status)
            write_json(output / "report.json", dict(status=result_status,
                evaluation_started=False, training=training, inference_caveat="No head-to-head evaluation was run."))
            return status
        artifacts = output / "training/artifacts"
        load_validated_artifacts(artifacts, blueprint)
        manifest = publish_learned(artifacts, output_uri, sha256_file(checkpoint))
        write_json(output / "learned_manifest.json", manifest)
        evaluation_seconds = min(max_hours * 3600, remaining())
        if evaluation_seconds <= 0:
            stage("INCOMPLETE_TRAINING_TIME_LIMIT")
            return status
        stage("EVALUATING")
        report = run_evaluation(checkpoint, artifacts, output / "evaluation", workers=workers,
            threads=threads, max_seconds=evaluation_seconds, source_metadata=verification, **EVALUATION_DESIGN)
        if not isinstance(report, dict) or not isinstance(report.get("status"), str):
            raise ValueError("Rebel evaluation must return explicit status")
        write_json(output / "report.json", dict(report, training=training, evaluation_started=True))
        status["evaluation"] = {k: report[k] for k in ("status", "completed_groups", "completed_hands",
            "missing_groups", "workers_stopped", "power_limited", "error") if k in report}
        stage(report["status"])
    return status


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--output-uri", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--training-hours", type=float, default=96.)
    parser.add_argument("--max-hours", type=float, default=24.)
    parser.add_argument("--task-max-hours", type=float, default=124.)
    args = vars(parser.parse_args(argv))
    def hard_stop(signum, frame):
        os._exit(143)
    def terminate(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.alarm(PUBLICATION_RESERVE_SECONDS)
        raise KeyboardInterrupt("Rebel pipeline terminated")
    alarm, term = signal.signal(signal.SIGALRM, hard_stop), signal.signal(signal.SIGTERM, terminate)
    try:
        status = run_worker(**args)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, alarm)
        signal.signal(signal.SIGTERM, term)
    if status["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
