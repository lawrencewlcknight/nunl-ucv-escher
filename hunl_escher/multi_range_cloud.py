"""One read-only comparison of robust search with the frozen general v2 agent."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import time
import traceback

from . import range_dcfr_followup as cfg, range_v2_cloud as v2, range_v2_recovery as recovery
from .benchmark_sources import benchmark_profile
from .full_root_cloud import verify_source_integrity
from .parallel_search_cloud import download_policy, storage, write_json
from .range_dcfr_cloud import parallel, RESERVE

RUN = "hunl-p368-multi-range-dcfr-20261227"
TASK_SECONDS = 16*3600
TARGET = 128
CHUNKS = 64
ANALYTICS = ("design.json", "report.json", "summary.md", "preflight.json", "reach.jsonl",
             "positions.jsonl", "source_verification.json", "cloud_status.json")
V2_FILES = {
    "range_v2_model.py": "e9697c4e3825c498ac92ba0131620bbba6354e88d2822f27e1a4a7bdc96ed1af",
    "range_v2_study.py": "a36129b5a6920f3fe6b7e378b32ec3f84886e0428927881ea32f61d6ec91713f",
    "range_v2_cloud.py": "ae1fd12314f03ff7238205280750ee9b16ca0024fdb5a11c523eac28d34a423a",
    "range_v2_recovery.py": "8f234ee9d5ef6b2ab90b6328e39a42da6a3357443c7a9895eccd735b0a10426e",
}
V2_SOURCE = recovery.ORIGINAL_SOURCE
V2_PLAN = recovery.ORIGINAL_PLAN
RECORDS = ("launch.json", "report.json", "cloud_status.json", "validation.json", "artifacts.json")
INPUTS = {name: cfg.ROOT+v2.RUN+"/"+name for name in RECORDS}
INPUTS["general.npz"] = cfg.ROOT+v2.RUN+"/artifacts/general.npz"


def dependency(recovered_v2=None):
    """Bind both follow-ups to the exact recovery bundle prepared with them."""
    if recovered_v2 is None:
        return dict(source=v2.RUN, source_sha256=V2_SOURCE, plan_sha256=V2_PLAN, source_inputs=INPUTS)
    if (not isinstance(recovered_v2, list) or len(recovered_v2) != 2 or
            not all(re.fullmatch("[0-9a-f]{64}", h) for h in recovered_v2)):
        raise ValueError("Expected the recovered v2 plan and source digests")
    return dict(source=recovery.RUN, plan_sha256=recovered_v2[0], source_sha256=recovered_v2[1],
                source_inputs={k: uri.replace(v2.RUN, recovery.RUN) for k, uri in INPUTS.items()})


def design():
    return dict(experiment="hunl_p368_multi_range_dcfr", candidate="robust", control="general v2",
                **dependency(),
                seed=36832901, seed_rule="seed + 2*index for both agents, plus one for search opponent",
                positions=TARGET, rivals=["v1", "v2", "aggressive", "conservative"], seats=[0, 1],
                reach_chunks=CHUNKS, reach_deals_per_chunk=512, early="unchanged P368",
                scenarios=["central", "conservative", "aggressive", "blueprint"], risk=.20,
                turn="48-card sweeps, DCFR 1.5/0/2", river="CFR+ with central certificate",
                decision_seconds=60, watchdog_seconds=75, workers=2, threads=12,
                primary="robust minus general v2 in bb/100 dealt, equal opponent and seat weights",
                inference="paired shared public paths, independent reach survey, approximate 95% t interval",
                target_gain_bb100=2, followup_power=.80, followup_gain_bb100=5,
                large_pot_bb=20, high_disagreement_tv=.10,
                live_slumbot=False, pilot=0, automatic_extension=False, reserve_seconds=RESERVE)


def check_records(records, recovered_v2=None):
    """Bind v2 provenance, completion, calibration and model. Never select by match score."""
    plan, report, marker, validation, artifacts = (records[k] for k in RECORDS)
    payload = {k: v for k, v in plan.items() if k != "plan_sha256"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                       allow_nan=False).encode()).hexdigest()
    dep = dependency(recovered_v2)
    if (plan["job_name"] != dep["source"] or plan["uri"] != cfg.ROOT+dep["source"]
            or plan["source_sha256"] != dep["source_sha256"]
            or plan["plan_sha256"] != dep["plan_sha256"] or digest != dep["plan_sha256"]):
        raise ValueError("Unexpected v2 source plan")
    if recovered_v2 and (plan.get("study") != "v2-recovery" or plan.get("training") is not False
            or plan.get("reference_inputs") != recovery.pins() or artifacts != recovery.manifest()
            or report.get("recovery") != recovery.provenance()
            or report.get("new_pairs") != len(recovery.MISSING) or report.get("completed_hands") != 2*v2.PAIRS
            or report.get("unscored_pairs") != 0 or report.get("partial_pairs") != 0):
        raise ValueError("Incomplete or mismatched v2 recovery")
    if (report["experiment"] != v2.design()["experiment"] or
            any(r["status"] != "COMPLETE" or r["workers_stopped"] is not True
                or r["completed_pairs"] != v2.PAIRS or r["teacher_deals"] != v2.DEALS
                for r in (report, marker))):
        raise ValueError("Incomplete general v2 run")
    test = validation["held_out"]["overall"]
    weights = validation["tuning"]["weights"]
    if (test["positions"] <= 0 or len(weights) != 16 or any(len(row) != 2 for row in weights)
            or not all(0 <= w <= 1 for row in weights for w in row)
            or not any(w for row in weights for w in row)
            or not all(math.isfinite(test[k]) for k in
                       ("baseline_js", "learned_js", "expected_log_gain", "dealt_log_gain"))
            or min(test["baseline_js"], test["learned_js"]) < 0):
        raise ValueError("Missing or invalid v2 calibration and validation")
    model = artifacts["general.npz"]
    sha = model["sha256"]
    if model["bytes"] <= 0 or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
        raise ValueError("Invalid v2 model digest")
    return model


def stage_inputs(assets, uri, *, run=RUN, recovered_v2=None):
    if uri != cfg.ROOT+run:
        raise ValueError("Unexpected study destination")
    for name in cfg.pins("slumbot"):
        storage("cp", uri+"/inputs/range-dcfr/"+name, assets/name)
    cfg.verify_reference(assets)
    root = assets/"v2"
    root.mkdir()
    prefix = uri+"/inputs/v2/"
    storage("cp", prefix+"receipt.json", root/"receipt.json")
    receipt = json.loads((root/"receipt.json").read_text())
    inputs = dependency(recovered_v2)["source_inputs"]
    if receipt.keys() != inputs.keys():
        raise ValueError("Unexpected v2 objects")
    for name, source in inputs.items():
        pin = receipt[name]
        path = root/name
        storage("cp", prefix+name, path)
        if (source != pin["uri"] or not pin["generation"].isdigit() or path.is_symlink()
                or path.stat().st_size != pin["size"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]):
            raise ValueError("Invalid staged v2 input "+name)
    records = {name: json.loads((root/name).read_text()) for name in RECORDS}
    model = check_records(records, recovered_v2)
    if recovered_v2 and receipt["validation.json"]["sha256"] != recovery.FILES["validation.json"][2]:
        raise ValueError("Recovered calibration record changed")
    if (model["sha256"] != receipt["general.npz"]["sha256"]
            or model["bytes"] != receipt["general.npz"]["size"]):
        raise ValueError("Model does not match the v2 artifact manifest")
    from .range_v2_model import PredictorV2
    predictor = PredictorV2.load(root/"general.npz", cfg.load_predictor(assets/"model.npz"))
    if predictor.weights.tolist() != records["validation.json"]["tuning"]["weights"]:
        raise ValueError("Staged calibration differs from published general model")
    return receipt, predictor


def _worker(pipe, cpus, checkpoint, stage, assets, deadline, *, continual=False):
    try:
        from .combined_affinity import apply_cpu_set
        apply_cpu_set(cpus)
        from .full_root_evaluate import _initialize
        game, blueprint = _initialize(checkpoint, None)
        if continual:
            from .continual_search import library
            from .continual_study import position, survey
        else:
            from .multi_range_search import library
            from .multi_range_study import position, survey
        from .range_v2_model import PredictorV2
        if stage == "positions":
            library()
            model = PredictorV2.load(assets/"v2/general.npz", cfg.load_predictor(assets/"model.npz"))
        elif stage != "reach":
            raise ValueError("Unknown study stage")
        while True:
            index = pipe.recv()
            if index is None:
                break
            row = (survey(game, blueprint, index, deadline) if stage == "reach" else
                   position(game, blueprint, model, index, deadline))
            pipe.send(("row", row))
    except TimeoutError as exc:
        pipe.send(("timeout", str(exc)))
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def run_worker(workspace, source_uri, output_uri, *, continual=False, recovered_v2=None):
    if continual:
        from . import continual_cloud as experiment
        run, worker, spec = experiment.RUN, experiment.worker, experiment.design()
    else:
        run, worker, spec = RUN, _worker, design()
    spec.update(dependency(recovered_v2))
    target, chunks = spec["positions"], spec["reach_chunks"]
    if source_uri != benchmark_profile(368)["uri"] or output_uri != cfg.ROOT+run:
        raise ValueError("Unpinned source or destination")
    started = int(os.environ["RANGE_DCFR_STARTED"])
    elapsed = time.time()-started
    if not 0 <= elapsed < TASK_SECONDS-RESERVE:
        raise TimeoutError("Invalid Batch clock or expired task")
    deadline = time.monotonic()+TASK_SECONDS-RESERVE-elapsed
    root = Path(workspace)
    output = root/"analytics"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"design.json", spec)
    report = dict(experiment=spec["experiment"], status="RUNNING", stage="PREPARING",
                  workers_stopped=True, started_unix=started, target=target, positions=0,
                  reach_deals=0, live_slumbot_hands=0)
    reach, rows = [], []

    def publish():
        report["elapsed_seconds"] = time.time()-started
        write_json(output/"report.json", report)
        storage("rsync", "--recursive", output, output_uri)
        marker = root/"cloud_status.json"
        write_json(marker, {k: report[k] for k in ("status", "stage", "workers_stopped",
                                                   "positions", "reach_deals", "elapsed_seconds")})
        storage("cp", marker, output_uri+"/cloud_status.json")

    def consume(row):
        stage = report["stage"]
        with (output/(stage+".jsonl")).open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
        if stage == "reach":
            reach.append(row)
            report["reach_deals"] += row["trials"]
        else:
            rows.append(row)
            report["positions"] = len(rows)
            if len(rows) % 8 == 0:
                publish()

    try:
        integrity = verify_source_integrity()
        reference = cfg.verify_sources()
        checkpoint, meta = download_policy(source_uri, root/"inputs", download_uri=output_uri+"/inputs")
        assets = checkpoint.parent
        from .full_root_evaluate import _initialize
        game, blueprint = _initialize(checkpoint, None)
        options = {"run": run} if continual else {}
        if recovered_v2:
            options["recovered_v2"] = recovered_v2
        receipt, predictor = stage_inputs(assets, output_uri, **options)
        write_json(output/"source_verification.json", dict(archive=integrity, policy=meta,
                   frozen=reference, inputs=cfg.pins("slumbot"), v2=receipt))
        if continual:
            from .continual_checks import check_model, preflight
        else:
            from .multi_range_checks import check_model, preflight
        checks = preflight()
        checks["staged_model"] = check_model(game, blueprint, predictor)
        write_json(output/"preflight.json", checks)
        del game, blueprint, predictor
        for stage, count in (("reach", chunks), ("positions", target)):
            report["stage"] = stage
            publish()
            parallel(stage, count, checkpoint, assets, deadline, consume, report, worker=worker,
                     single_cpu_workers=stage == "reach")
            if not report["workers_stopped"]:
                raise RuntimeError("Worker shutdown unconfirmed")
        if (len(reach) != chunks or len(rows) != target
                or any(r["trials"] != spec["reach_deals_per_chunk"] for r in reach)):
            raise ValueError("Incomplete study")
        report.update(status="COMPLETE", stage="COMPLETE")
    except TimeoutError as exc:
        report.update(status="INCOMPLETE_TIMEOUT", reason=str(exc))
    except BaseException as exc:
        report.update(status="FAILED", error_type=type(exc).__name__)
        raise
    finally:
        try:
            if continual:
                from .continual_analysis import summarize, summary
            else:
                from .multi_range_analysis import summarize, summary
            report.update(summarize(rows, reach, target, chunks))
            if report["status"] != "COMPLETE" and report["result"]:
                report["result"]["conclusion"] = "incomplete"
            (output/"summary.md").write_text(summary(report))
        except Exception:
            report["status"] = "FAILED_ANALYSIS"
            raise
        finally:
            publish()
    return report


def main(*, continual=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovered-v2", nargs=2, metavar=("PLAN_SHA256", "SOURCE_SHA256"))
    for name in ("workspace", "source-uri", "output-uri"):
        parser.add_argument("--"+name, required=True)

    def interrupt(*_):
        raise KeyboardInterrupt("Batch task terminated")

    signal.signal(signal.SIGTERM, interrupt)
    if run_worker(**vars(parser.parse_args()), continual=continual)["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
