"""Single-task Range/DCFR v2 study. Importable from the stdlib-only launcher."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import traceback

from . import range_dcfr_followup as cfg
from .benchmark_sources import benchmark_profile
from .full_root_cloud import verify_source_integrity
from .parallel_search_cloud import download_policy, storage, write_json
from .range_dcfr_cloud import parallel, RESERVE

RUN = "hunl-p368-range-dcfr-v2-20261227"
TASK_SECONDS = 48*3600
DEALS = 4800
PAIRS = 1200
ANALYTICS = ("design.json", "report.json", "summary.md", "validation.json", "private_validation.json",
             "main.jsonl", "artifacts.json", "source_verification.json", "cloud_status.json")


def pins():
    return {
        **cfg.pins("slumbot"),
        "n4d.jsonl": dict(uri=cfg.ROOT + cfg.RUNS["slumbot"] + "/benchmark/hands.jsonl",
            generation="1798348361142685", size=14136119,
            sha256="17cf8ce98eb944758359fe2167d9446634bcf8d8f6d497247a976076941c6a47"),
        "c4.jsonl": dict(uri=cfg.ROOT + cfg.RUNS["slumbot-c4"] + "/benchmark/hands.jsonl",
            generation="1798364639874180", size=14350688,
            sha256="ca5f375fadeb1ffb75a863f996330dcd873016b59e35e628eca53a19afc12c87"),
    }


def design():
    return dict(experiment="hunl_p368_range_dcfr_v2", candidate="general", control="v1",
                reference=cfg.REFERENCE, early="P368 unchanged", range_streets=[0, 1, 2, 3],
                teacher_deals=DEALS, teacher_seed=20270127, teacher_split="deal mod 10, 0-7 fit, 8 tune, 9 test",
                teacher_styles=["p368", "tight", "loose", "aggressive", "combined", "range_dcfr"],
                teacher_search="original 60-second Combined and Range/DCFR settings", epochs=16,
                likelihood="conditional style mixture with public range pooling and calibrated shrinkage",
                private_fit="original N4D ordinals 0-3199", private_tune="original N4D ordinals 3200-3999",
                private_test="original C4 all 4000", private_metric="marginal log evidence per hand",
                live_slumbot=False, historical_pooling=False, automatic_extension=False,
                paired_deals=PAIRS, hands=2*PAIRS, pilot=0, deal_seed=20270128,
                primary="general minus v1 in bb/100, 95% Student interval over seat-swapped pairs",
                workers=2, threads=12, decision_seconds=60, watchdog_seconds=75,
                turn="48-card sweeps, DCFR 1.5/0/2", river="CFR+", reserve_seconds=RESERVE)


def _worker(pipe, cpus, checkpoint, stage, assets, deadline):
    try:
        from .combined_affinity import apply_cpu_set
        apply_cpu_set(cpus)
        from .full_root_evaluate import _initialize
        game, blueprint = _initialize(checkpoint, None)
        from .range_v2_model import PredictorV2
        from .range_v2_study import trajectory, match
        v1 = cfg.load_predictor(assets/"model.npz")
        if stage == "main":
            general = PredictorV2.load(assets/"general.npz", v1)
        elif stage != "teacher":
            raise ValueError("Invalid v2 stage")
        while True:
            index = pipe.recv()
            if index is None:
                break
            row = (trajectory(game, blueprint, v1, index, assets, deadline) if stage == "teacher"
                   else match(game, blueprint, general, index, deadline))
            pipe.send(("row", row))
    except TimeoutError as exc:
        pipe.send(("timeout", str(exc)))
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def stage_inputs(directory, uri):
    if uri != cfg.ROOT + RUN:
        raise ValueError("Unexpected v2 staging prefix")
    for name, pin in pins().items():
        path = directory/name
        storage("cp", uri+"/inputs/range-dcfr/"+name, path)
        if (path.is_symlink() or path.stat().st_size != pin["size"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]):
            raise ValueError("Invalid staged reference " + name)
    cfg.verify_reference(directory)


def summary(report):
    text = ["# P368 Range/DCFR v2", "", report["status"], "",
            f"Scored {report['completed_pairs']} of {PAIRS} duplicate pairs.",
            "Only complete seat swaps contribute to the general model comparison."]
    if "recovery" in report:
        text.append(f"Recovered {len(report['recovery']['retained_ids'])} pairs and scored "
                    f"{report['new_pairs']} additional pairs using the original frozen models.")
    if report.get("result"):
        r = report["result"]
        low, high = r["interval"]
        text += ["", f"General v2 versus v1 returned {r['bb_per_100']:+.2f} bb/100 "
                 f"with a 95% interval of [{low:+.2f}, {high:+.2f}]."]
        if report["completed_pairs"] < PAIRS:
            text.append("The sample is incomplete and the interval is descriptive.")
    if "private_gain" in report:
        text += ["", "The separate private model changed held-out log likelihood by "
                 f"{report['private_gain']:+.5f} nats per hand. No live Slumbot hands were played."]
    return "\n".join(text)+"\n"


def run_worker(workspace, source_uri, output_uri, *, recover=False):
    from . import range_v2_recovery as recovery
    if source_uri != benchmark_profile(368)["uri"] or output_uri != cfg.ROOT + (recovery.RUN if recover else RUN):
        raise ValueError("Unpinned v2 source or destination")
    started = int(os.environ["RANGE_DCFR_STARTED"])
    elapsed = time.time()-started
    if not 0 <= elapsed < TASK_SECONDS-RESERVE:
        raise TimeoutError("Invalid Batch clock or expired task")
    deadline = time.monotonic()+TASK_SECONDS-RESERVE-elapsed
    root = Path(workspace)
    output = root/"analytics"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"design.json", design())
    report = dict(experiment=design()["experiment"], status="PREPARING", stage="PREPARING", started_unix=started,
                  workers_stopped=True, target_pairs=PAIRS, completed_pairs=0, completed_hands=0,
                  teacher_deals=0, teacher_positions=0, live_slumbot_hands=0)
    deals, pairs, artifacts = [], [], {}

    def publish(stage=None):
        if stage:
            report.update(stage=stage, status="RUNNING")
        report["elapsed_seconds"] = time.time()-started
        write_json(output/"report.json", report)
        storage("rsync", "--recursive", output, output_uri)
        marker = root/"cloud_status.json"
        write_json(marker, {k: report[k] for k in ("status", "stage", "workers_stopped", "teacher_deals",
                                                   "completed_pairs", "elapsed_seconds")})
        storage("cp", marker, output_uri+"/cloud_status.json")

    def teacher(row):
        deals.append(row)
        report["teacher_deals"] += 1
        report["teacher_positions"] += len(row["records"])
        if len(deals) % 100 == 0:
            publish()

    def progress(cohort, count):
        report["encoded_"+cohort.split(".")[0]] = count
        publish()

    def save(path):
        artifacts[path.name] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        storage("cp", path, output_uri+"/artifacts/"+path.name)
        write_json(output/"artifacts.json", artifacts)

    def consume(row, *, retained=False):
        pairs.append(row)
        with (output/"main.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
        if row["complete"]:
            report["completed_pairs"] += 1
            report["completed_hands"] += 2
            if recover and not retained:
                report["new_pairs"] += 1
        if len(pairs) % 32 == 0:
            publish()

    try:
        integrity = verify_source_integrity()
        reference = cfg.verify_sources()
        checkpoint, meta = download_policy(source_uri, root/"inputs", download_uri=output_uri+"/inputs")
        assets = checkpoint.parent
        from .full_root_evaluate import _initialize
        game, blueprint = _initialize(checkpoint, None)
        write_json(output/"source_verification.json",
                   dict(archive=integrity, policy=meta, frozen=reference,
                        inputs=recovery.pins() if recover else pins()))
        from .range_v2_study import train_general, summarize_match
        if recover:
            publish("RESTORE")
            parent, retained = recovery.restore(assets, output, output_uri)
            report.update({k: parent[k] for k in ("teacher_deals", "teacher_positions",
                                                  "private_gain", "encoded_n4d", "encoded_c4")})
            report.update(recovery=recovery.provenance(), new_pairs=0)
            for name in recovery.manifest():
                save(assets/name)
            if artifacts != recovery.manifest():
                raise ValueError("Recovered weights changed")
            for row in retained:
                consume(row, retained=True)
            indices = recovery.MISSING
        else:
            from .range_v2_private import private_study
            stage_inputs(assets, output_uri)
            publish("TEACHER")
            parallel("teacher", DEALS, checkpoint, assets, deadline, teacher, report, worker=_worker)
            if sorted(d["index"] for d in deals) != list(range(DEALS)):
                raise ValueError("Incomplete or repeated teacher deal")
            publish("TRAINING")
            general, validation = train_general(assets, deals, cfg.load_predictor(assets/"model.npz"), deadline)
            write_json(output/"validation.json", validation)
            save(assets/"general.npz")
            publish("PRIVATE_CALIBRATION")
            private = private_study(assets, game, blueprint, general, deadline, progress)
            write_json(output/"private_validation.json", private)
            report["private_gain"] = private["mean_gain_nats_per_hand"]
            save(assets/"private.npz")
            indices = range(PAIRS)
        publish("MAIN")
        parallel("main", len(indices), checkpoint, assets, deadline, consume, report,
                 worker=_worker, indices=indices)
        if recover:
            recovery.validate_rows(pairs, range(PAIRS))
        report["status"] = ("COMPLETE" if report["completed_pairs"] == PAIRS
                            and report["workers_stopped"] else "INCOMPLETE")
        if report["status"] == "COMPLETE":
            report["stage"] = "COMPLETE"
    except TimeoutError as exc:
        report.update(status="INCOMPLETE_TIMEOUT", reason=str(exc))
    except BaseException as exc:
        report.update(status="FAILED", error_type=type(exc).__name__)
        raise
    finally:
        try:
            if pairs:
                report.update(summarize_match(pairs, PAIRS))
            (output/"summary.md").write_text(summary(report))
        except Exception:
            report["status"] = "FAILED_ANALYSIS"
            raise
        finally:
            publish()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover", action="store_true")
    for name in ("workspace", "source-uri", "output-uri"):
        parser.add_argument("--"+name, required=True)

    def interrupt(*_):
        raise KeyboardInterrupt("Batch task terminated")

    signal.signal(signal.SIGTERM, interrupt)
    if run_worker(**vars(parser.parse_args()))["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
