"""One bounded, on-demand Batch task. No cloud writes during bundle preparation."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import re
import signal
import time
import traceback
import zipfile

from .benchmark_sources import benchmark_profile
from .full_root_cloud import verify_source_integrity
from .parallel_search_cloud import download_policy, storage, write_json

EXPERIMENT = "hunl_p368_range_dcfr_v1"
PREFIX = "gs://praxis-citron-391817-fhp-escher-results/hunl/hunl-p368-range-dcfr-search-"
TASK_SECONDS = 40*3600
RESERVE = 900
ANALYTICS = ("design.json", "report.json", "summary.md", "solver_audit.json",
             "teacher.jsonl", "validation.json", "main.jsonl", "artifacts.json",
             "source_verification.json", "cloud_status.json")


def design():
    return dict(experiment=EXPERIMENT, audit_positions=32, max_nashconv_ratio=1.1,
                teacher="CombinedSearchPolicy", turn_positions=1536, river_positions=512,
                model_training_fraction=.8, calibration_fraction=.1, validation_fraction=.1,
                large_pot_bb=20, maximum_large_pot_js_ratio=1.05, minimum_js_reduction=.10,
                require_positive_dealt_and_expected_log_gain=True, seed=20270104, epochs=24,
                candidate="RangeDCFRPolicy", control="CombinedSearchPolicy",
                dcfr=[1.5, 0, 2], delay=16, min_sweeps=64, cards_per_sweep=48,
                deployment="N/(N+64)", early="frozen P368", river="Combined CFR+",
                paired_deals=1200, hands=2400, pilot=0, threads=12, workers=2,
                decision_seconds=60, watchdog_seconds=75, reserve_seconds=RESERVE,
                automatic_extension=False, historical_pooling=False)


def _worker(pipe, cpus, checkpoint, stage, assets, deadline):
    try:
        from .combined_affinity import apply_cpu_set
        from .full_root_evaluate import _initialize
        from .range_dcfr_evaluate import audit_position, match, teacher_position
        from .range_dcfr_model import Predictor
        apply_cpu_set(cpus)
        game, policy = _initialize(checkpoint, None)
        model = Predictor.load(assets / "model.npz") if stage == "main" else None
        while True:
            index = pipe.recv()
            if index is None:
                break
            if stage == "audit":
                row = audit_position(game, policy, index, deadline)
            elif stage == "teacher":
                row = teacher_position(game, policy, index, assets, deadline)
            else:
                row = match(game, policy, model, index, deadline)
            pipe.send(("row", row))
    except TimeoutError as exc:
        pipe.send(("timeout", str(exc)))
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def parallel(stage, count, checkpoint, assets, deadline, consume, report, *, first_id=0, worker=None,
             single_cpu_workers=False, indices=None, teams_count=2):
    from .combined_affinity import allocate_cpu_sets
    from .sweep_weight_evaluate import _stop
    context = mp.get_context("spawn")
    processes, channels, active = [], [], {}
    work = range(first_id, first_id + count) if indices is None else tuple(indices)
    if indices is not None and (first_id or len(work) != count or len(set(work)) != count
                                or any(type(i) is not int or i < 0 for i in work)):
        raise ValueError("Invalid explicit work indices")
    report["workers_stopped"] = False
    cursor = 0
    try:
        teams = allocate_cpu_sets(teams_count, 12)
        if single_cpu_workers:
            teams = [[cpu] for team in teams for cpu in team]
        if count < len(teams):
            raise ValueError("Every worker requires work")
        for cpus in teams:
            parent, child = context.Pipe()
            process = context.Process(target=worker or _worker, args=(child, cpus, checkpoint, stage, assets, deadline))
            process.start()
            processes.append(process)
            child.close()
            channels.append(parent)
            parent.send(work[cursor])
            active[parent] = work[cursor]
            cursor += 1
        while active:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("Experiment work budget exhausted")
            for pipe in wait(list(active), timeout=min(10., left)):
                event, record = pipe.recv()
                if event == "timeout":
                    raise TimeoutError(record)
                if event != "row":
                    raise RuntimeError(record)
                index = active.pop(pipe)
                if record.get("index", record.get("group_id")) != index:
                    raise RuntimeError("Unexpected worker index")
                if cursor < count and time.monotonic() < deadline:
                    active[pipe] = work[cursor]
                    pipe.send(work[cursor])
                    cursor += 1
                consume(record)
                if record.get("error"):
                    raise RuntimeError(record["error"])
        if cursor != count:
            raise TimeoutError("Partial stage")
    finally:
        report["interrupted_stage"] = stage if active else None
        report["interrupted_indices"] = sorted(active.values())
        for pipe in channels:
            try:
                pipe.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        report["workers_stopped"] = _stop(processes)
        for pipe in channels:
            pipe.close()
        if not report["workers_stopped"]:
            raise RuntimeError("Could not verify child shutdown")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_study(output, assets, checkpoint, deadline, report, publish, save_artifact):
    """The coordinator alone publishes files and decides whether to advance."""
    import torch
    from .range_dcfr_evaluate import AUDIT_SIZE, PAIRS, audit_result, summarize
    from .range_dcfr_model import Example, POSITIONS, Predictor, train

    torch.set_num_threads(1)
    output, assets = Path(output), Path(assets)
    audit, teachers, pairs = [], [], []
    manifest = dict(policy_sha256=_sha(checkpoint), files={})

    def artifact(path):
        save_artifact(path)
        manifest["files"][path.name] = dict(sha256=_sha(path), bytes=path.stat().st_size)
        write_json(output/"artifacts.json", manifest)

    def journal(name, row):
        with (output/name).open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")

    def on_audit(row):
        audit.append(row)
        write_json(output/"solver_audit.json", audit_result(audit))
        if len(audit) % 8 == 0:
            publish("AUDIT", len(audit))

    def on_example(row):
        teachers.append(row)
        journal("teacher.jsonl", row)
        if len(teachers) % 32 == 0:
            # Completion order may differ from dispatch order. Every file in
            # this shard is closed, uniquely identified and ready for reuse.
            path = assets / f"examples-{len(teachers)//32:03}.zip"
            with zipfile.ZipFile(path, "w") as archive:
                for e in teachers[-32:]:
                    name = f"{e['index']:04}.npz"
                    archive.write(assets/name, name)
            artifact(path)
            publish("TEACHER", len(teachers))

    def on_pair(row):
        pairs.append(row)
        journal("main.jsonl", row)
        if len(pairs) % 32 == 0:
            publish("MAIN", len(pairs))

    try:
        publish("AUDIT", 0)
        parallel("audit", AUDIT_SIZE, checkpoint, assets, deadline, on_audit, report)
        audit_summary = audit_result(audit)
        report["solver_gate"] = {k: v for k, v in audit_summary.items() if k != "positions"}
        if not audit_summary["passed"]:
            return "STOPPED_SOLVER_GATE"

        publish("TEACHER", 0)
        parallel("teacher", POSITIONS, checkpoint, assets, deadline, on_example, report)
        if (sorted(e["index"] for e in teachers) != list(range(POSITIONS))
                or sum(e["street"] == 2 for e in teachers) != 1536
                or sum(e["street"] == 3 for e in teachers) != 512):
            raise RuntimeError("Incomplete teacher sample")
        publish("TRAINING", 0)
        examples = [Example.load(assets/f"{i:04}.npz") for i in range(POSITIONS)]
        model, validation = train(examples, deadline)
        write_json(output/"validation.json", validation)
        report["model_gate"] = {k: validation[k] for k in
            ("passed", "overall", "large_pots", "validation_positions", "weight")}
        model.save(assets/"model.npz")
        restored = Predictor.load(assets/"model.npz")
        example = examples[validation["positions"][0]["index"]]
        inputs = example.pbs, example.prior
        if not (model.predict(*inputs)[0] == restored.predict(*inputs)[0]).all():
            raise ValueError("Frozen model failed round-trip verification")
        artifact(assets/"model.npz")
        del examples
        if not validation["passed"]:
            return "STOPPED_RANGE_GATE"

        if time.monotonic() >= deadline:
            raise TimeoutError("No remaining match budget")
        publish("MAIN", 0)
        parallel("main", PAIRS, checkpoint, assets, deadline, on_pair, report)
        return "COMPLETE" if sum(r["complete"] for r in pairs) == PAIRS else "INCOMPLETE"
    finally:
        report.update(summarize(pairs))
        report["teacher_positions"] = len(teachers)
        report["teacher_applied"] = sum(r["applied"] for r in teachers)


def markdown(report):
    lines = ["# P368 range model and discounted turn search",
             f"Status **{report['status']}**. Completed {report.get('completed_pairs',0):,} of 1,200 pairs "
             f"({report.get('completed_hands',0):,} of 2,400 hands)."]
    result = report.get("result")
    if result:
        lo, hi = result["interval"]
        lines.append(f"Candidate against Combined **{result['bb_per_100']:+.2f} bb/100**, "
                     f"descriptive 95% paired interval [{lo:+.2f}, {hi:+.2f}]. "
                     f"The candidate won a net {report['candidate_total_bb']:+.2f} bb.")
    if report.get("excluded_unpaired_hands"):
        lines.append(f"Excluded {report['excluded_unpaired_hands']} unpaired hands.")
    if "solver_gate" in report:
        gate = report["solver_gate"]
        outcome = "passed" if gate["passed"] else "failed"
        means = gate["mean_nashconv_bb"]
        lines.append(f"The solver check {outcome} with {gate['matched']} of 32 matched positions.")
        if means:
            lines.append(f"Mean restricted turn NashConv was {means['range_dcfr']:.4f} bb "
                         f"with DCFR and {means['combined']:.4f} bb with Combined.")
    if "model_gate" in report:
        gate = report["model_gate"]
        outcome = "passed" if gate["passed"] else "failed"
        metrics = gate["overall"]
        lines.append(f"The range check {outcome} on {gate['validation_positions']} held-out positions. "
                     f"The auxiliary model received {gate['weight']:.1%} weight where supported. "
                     f"Mean Jensen–Shannon divergence was {metrics['learned_js']:.5f} nats "
                     f"against {metrics['baseline_js']:.5f} for P368. "
                     f"The mean log-probability gain on dealt holdings was {metrics['dealt_log_gain']:+.5f}.")
    if report.get("range_updates"):
        audit = report["range_audit"]
        lines.append(f"Across {report['range_updates']} opponent updates during paired play, mean "
                     f"range divergence was {audit['learned_js']:.5f} nats with the new model "
                     f"against {audit['baseline_js']:.5f} with P368.")
    for arm, streets in report.get("engineering", {}).items():
        if 2 in streets:
            turn = streets[2]
            lines.append(f"{arm} averaged {turn['mean_sweeps']:.1f} sweeps per turn decision "
                         f"and deployed search on {turn['applied']} of {turn['decisions']} decisions.")
    lines += ["Only complete seat-swapped pairs enter the estimate. Incomplete samples may "
              "favour shorter hands. This exploratory comparison evaluates both changes together.",
              "The solver audit covers only the restricted betting game. "
              "The range audit uses a simulated search opponent.", ""]
    return "\n\n".join(lines)


def run_worker(workspace, source_uri, output_uri):
    if (not re.fullmatch(re.escape(PREFIX)+r"[a-z0-9][a-z0-9-]*", output_uri)
            or source_uri != benchmark_profile(368)["uri"]):
        raise ValueError("Unpinned source or destination")
    start = int(os.environ["RANGE_DCFR_STARTED"])
    elapsed = time.time()-start
    if elapsed < 0 or elapsed >= TASK_SECONDS-RESERVE:
        raise TimeoutError("Invalid or exhausted task clock")
    deadline = time.monotonic() + TASK_SECONDS-RESERVE-elapsed
    root = Path(workspace)
    output, assets = root/"analytics", root/"artifacts"
    output.mkdir(parents=True, exist_ok=False)
    assets.mkdir()
    report = dict(experiment=EXPERIMENT, workers_stopped=True, status="PREPARING", started_unix=start)
    write_json(output/"design.json", design())

    def publish(stage, count):
        report.update(stage=stage, stage_records=count, elapsed_seconds=time.time()-start)
        write_json(output/"report.json", report)
        storage("rsync", "--recursive", output, output_uri)
        marker = root/"cloud_status.json"
        write_json(marker, dict(status=report["status"], stage=stage, stage_records=count,
                                workers_stopped=report["workers_stopped"], updated_unix=time.time()))
        storage("cp", marker, output_uri+"/cloud_status.json")

    def save(path):
        storage("cp", path, output_uri+"/artifacts/"+path.name)

    try:
        verification = verify_source_integrity()
        checkpoint, metadata = download_policy(source_uri, root/"inputs", download_uri=output_uri+"/inputs")
        write_json(output/"source_verification.json", dict(archive=verification, policy=metadata))
        report["status"] = "RUNNING"
        report["status"] = run_study(output, assets, checkpoint, deadline, report, publish, save)
    except TimeoutError as exc:
        report.update(status="INCOMPLETE_TIMEOUT", reason=str(exc))
    except BaseException as exc:
        report.update(status="FAILED", error_type=type(exc).__name__, reason=str(exc))
        raise
    finally:
        (output/"summary.md").write_text(markdown(report))
        publish(report["status"], report.get("completed_pairs", 0))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("workspace", "source-uri", "output-uri"):
        parser.add_argument("--"+flag, required=True)
    def interrupt(signum, frame):
        raise KeyboardInterrupt("Batch task terminated")
    signal.signal(signal.SIGTERM, interrupt)
    run_worker(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
