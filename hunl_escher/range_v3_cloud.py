"""Generate full-search public targets, fit residuals and publish a qualified model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import traceback

from . import range_dcfr_followup as v1
from . import range_v2_slumbot as v2
from .benchmark_sources import benchmark_profile
from .full_root_cloud import verify_source_integrity
from .parallel_search_cloud import download_policy, storage, write_json
from .range_dcfr_cloud import parallel
from .range_v3_profile import CHECKPOINTS, TRAIN

HOURS = 64
RESERVE = 900
FULL = 12000
CHEAP = 8000
POOL = range(10000, 14000)
STYLES = range(20000, 20000+CHEAP)
TUNE = range(30000, 30256)
TEST = range(40000, 40256)
ANALYTICS = ("design.json", "report.json", "targets.jsonl", "validation.json",
             "artifacts.json", "source_verification.json", "cloud_status.json")


def design():
    return dict(experiment=TRAIN, candidate="RangeV3Policy", frozen_reference=v2.V2_RUN,
        full_search_training=FULL, extra_style_targets=CHEAP, calibration_positions=len(TUNE),
        test_positions=len(TEST), checkpoints=list(CHECKPOINTS), ensemble_size=5,
        full_search_teachers=dict(combined=4000, range_dcfr=4000, general=4000),
        training_strata={"large_pot": 3000, "river_overbet": 3000, "turn_overbet": 2000,
                         "raise": 2000, "active": 2000}, disagreement_pool=len(POOL),
        teacher_config=v1.search_configuration(), model_inputs=v2.pins(v2.GENERAL),
        slumbot_calibration=False, live_hands=0, pilot=0, workers=4, threads=12,
        large_bet="Any shove or raise increment at least 75% of the pot after calling",
        objective="Reach-weighted action log loss plus twice conditional holding log loss on large bets",
        test_gate="Expected large-bet posterior JS no worse than General v2, positive coverage")


def _worker(pipe, cpus, checkpoint, stage, assets, deadline):
    try:
        from .combined_affinity import apply_cpu_set
        from .full_root_evaluate import _initialize
        apply_cpu_set(cpus)
        game, blueprint = _initialize(checkpoint, None)
        from .range_v2_slumbot_policy import load_inputs
        from .range_v3_model import Ensemble
        from .range_v3_study import example, stratum
        models = load_inputs(game, checkpoint, v2.GENERAL)
        ensemble = Ensemble.load(assets/"v3-6000.npz") if stage == "pool" else None
        while True:
            index = pipe.recv()
            if index is None:
                break
            kind = "natural" if index in TUNE or index in TEST else stratum(index)
            result = example(game, blueprint, models, assets, index, kind, deadline,
                             style=index in STYLES, ensemble=ensemble)
            pipe.send(("row", result))
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def train(checkpoint, assets, output, deadline, report, publish, save):
    import torch
    from .range_v3_study import fit, evaluate, active_indices, Ensemble

    torch.set_num_threads(4)
    full, chosen, pool = [], [], []
    teachers, strata = Counter(), Counter()
    seen = set()
    validation = {}

    def stage(name, indices):
        report.update(stage=name, stage_completed=0, stage_size=len(indices))
        publish()

        def collect(row):
            if name == "pool":
                pool.append(row)
            else:
                if row["prefix"] in seen:
                    raise ValueError("Duplicate public prefix across training or evaluation")
                seen.add(row["prefix"])
                if name in ("full", "active"):
                    full.append(row["index"])
                    teachers[row["teacher"]] += 1
                    strata["active" if name == "active" else row["kind"]] += 1
                    report.update(full_targets=len(full), teachers=dict(teachers), strata=dict(strata))
                elif name == "style":
                    report["style_targets"] += 1
                elif name == "heldout":
                    report["heldout_targets"] += 1
            report["stage_completed"] += 1
            with (output/"targets.jsonl").open("a") as journal:
                journal.write(json.dumps(dict(stage=name, **row), allow_nan=False)+"\n")
            if report["stage_completed"] % 128 == 0:
                publish()

        parallel(name, len(indices), checkpoint, assets, deadline, collect, report,
                 indices=indices, worker=_worker, teams_count=4)
        publish()

    stage("heldout", [*TUNE, *TEST])
    stage("style", STYLES)
    for size in CHECKPOINTS:
        stage("full", range(len(full), min(10000, size)))
        if size == FULL:
            stage("pool", POOL)
            stage("active", active_indices(pool))
        if len(full) != size:
            raise ValueError("Incomplete v3 training checkpoint")
        report.update(stage=f"fit-{size}")
        publish()
        model = fit(assets, [*sorted(full), *STYLES], deadline)
        scores = evaluate(assets, TUNE, model, deadline)
        best = min(scores, key=lambda row: row["v3_js"])
        model.weight = best["weight"]
        validation[str(size)] = scores
        write_json(output/"validation.json", validation)
        path = assets/f"v3-{size}.npz"
        model.save(path)
        save(path)
        chosen.append((best["v3_js"], size))
        report["checkpoints"] = [n for _, n in chosen]
        publish()

    if (dict(teachers) != design()["full_search_teachers"] or
            dict(strata) != design()["training_strata"] or report["style_targets"] != CHEAP
            or report["heldout_targets"] != len(TUNE)+len(TEST)):
        raise ValueError("Training target quota mismatch")
    _, size = min(chosen)
    model = Ensemble.load(assets/f"v3-{size}.npz")
    test, = evaluate(assets, TEST, model, deadline, grid=(model.weight,))
    passed = test["coverage"] > 0 and test["v3_js"] <= test["general_js"]
    report.update(selected_checkpoint=size, test=test, passed=passed)
    write_json(output/"validation.json", dict(calibration=validation, selected=size, test=test, passed=passed))
    if not passed:
        return "REJECTED"
    report["model"] = report["artifacts"][f"v3-{size}.npz"]
    return "QUALIFIED"


def run_worker(workspace, source_uri, output_uri):
    if source_uri != v2.P368_URI or output_uri != v1.ROOT + TRAIN:
        raise ValueError("Unexpected v3 inputs or destination")
    start = int(os.environ["RANGE_DCFR_STARTED"])
    elapsed = time.time()-start
    if not 0 <= elapsed < HOURS*3600-RESERVE:
        raise TimeoutError("Invalid v3 task clock")
    deadline = time.monotonic() + HOURS*3600-RESERVE-elapsed
    root = Path(workspace)
    output, assets = root/"analytics", root/"artifacts"
    output.mkdir(parents=True, exist_ok=False)
    assets.mkdir()
    report = dict(experiment=TRAIN, status="RUNNING", stage="setup", workers_stopped=True,
                  full_targets=0, style_targets=0, heldout_targets=0, artifacts={},
                  started_unix=start, passed=False)
    write_json(output/"design.json", design())

    def publish():
        report["elapsed_seconds"] = time.time()-start
        write_json(output/"report.json", report)
        storage("rsync", "--recursive", output, output_uri)
        marker = root/"cloud_status.json"
        write_json(marker, {k: report[k] for k in ("status", "stage", "workers_stopped",
            "elapsed_seconds", "full_targets", "style_targets", "heldout_targets")})
        storage("cp", marker, output_uri+"/cloud_status.json")

    def save(path):
        storage("cp", "--if-generation-match=0", path, output_uri+"/artifacts/"+path.name)
        report["artifacts"][path.name] = dict(size=path.stat().st_size,
                                            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        write_json(output/"artifacts.json", report["artifacts"])

    try:
        integrity = verify_source_integrity()
        v1.verify_sources()
        v2.verify_sources()
        checkpoint, meta = download_policy(benchmark_profile(368)["uri"], root/"inputs",
                                           download_uri=output_uri+"/inputs")
        for name, pin in v2.pins(v2.GENERAL).items():
            path = checkpoint.parent/name
            storage("cp", output_uri+"/inputs/range-dcfr/"+name, path)
            v2.verify_file(path, pin)
        v1.verify_reference(checkpoint.parent)
        write_json(output/"source_verification.json", dict(policy=meta, archive=integrity))
        report["status"] = train(checkpoint, assets, output, deadline, report, publish, save)
        report["stage"] = "complete"
    except BaseException as error:
        report.update(status="FAILED", reason=str(error), error_type=type(error).__name__)
        raise
    finally:
        publish()


def main():
    parser = argparse.ArgumentParser()
    for arg in ("workspace", "source-uri", "output-uri"):
        parser.add_argument("--"+arg, required=True)

    def stop(*_):
        raise KeyboardInterrupt("Batch stopped")
    signal.signal(signal.SIGTERM, stop)
    run_worker(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
