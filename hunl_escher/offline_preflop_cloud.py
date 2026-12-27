"""Precompute, freeze and evaluate a P368 preflop strategy in one bounded Batch task."""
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

RUN = "hunl-p368-offline-preflop-dcfr-20261227"
TASK_SECONDS = 24*3600
SEED = 36827121
PAIRS = 600
PHASES = ((3000, 10000), (3000, 20000), (4000, 70000))
POSITIONS = 128
BOARDS = 4
ALL_IN = 4096
WIDTH = 128
ANALYTICS = ("design.json", "report.json", "summary.md", "validation.json", "teacher.jsonl",
             "strategy.csv", "strategy.svg", "main.jsonl", "artifacts.json", "source_verification.json",
             "cloud_status.json")


def design():
    return dict(experiment="hunl_p368_offline_preflop_dcfr", candidate="offline", control="v1",
                reference=cfg.REFERENCE, preflop="169 classes, exact joint blocker counts, two raises then fold/call/jam",
                off_tree="Interpolate 2-5 bb opens in log size if legal, otherwise P368",
                postflop="Frozen P368 flop and original Range/DCFR v1 turn/river for both",
                dcfr=[1.5, 0, 2], iterations=[list(p) for p in PHASES], audit_interval=1000,
                target_nashconv_bb=.002, target_tv=.002, seed=SEED, deal_seed=SEED+1,
                teachers_per_refresh=POSITIONS, teacher_split="Whole positions mod 8, 0-5 fit, 6 tune, 7 check",
                all_in_samples_per_distinct_matchup=ALL_IN, boards_per_cell_per_refresh=BOARDS,
                holdout_boards_per_cell=1, rollout_workers=24, workers=2, threads=12,
                teacher_epochs=24, teacher_positions=len(PHASES)*POSITIONS,
                price_model="P368 plus validated late-street correction, cumulative residuals over refreshes",
                paired_deals=PAIRS, hands=PAIRS*2, pilot=0, decision_seconds=60, watchdog_seconds=75,
                primary="Offline candidate net bb/100, 95% Student interval across seat-swapped pairs",
                live_slumbot=False, historical_pooling=False, automatic_extension=False,
                task_seconds=TASK_SECONDS, reserve_seconds=RESERVE)


def cells_for(stage):
    import numpy as np
    from .offline_preflop import N
    if stage == "showdown":
        i, j = np.triu_indices(N, 1)
        return i*N+j
    if stage in {f"rollout-{i}" for i in range(len(PHASES)+1)}:
        return np.arange(N*N)
    raise ValueError("Invalid payoff stage")


def _worker(pipe, cpus, checkpoint, stage, assets, deadline):
    try:
        from .combined_affinity import apply_cpu_set
        apply_cpu_set(cpus)
        from .offline_preflop import Tree, check
        from .offline_rollouts import rollout_batch, showdown_batch
        from .offline_continuation import Correction, range_features, teacher
        if stage != "showdown":
            from .full_root_evaluate import _initialize
            game, blueprint = _initialize(checkpoint, None)
            tree = Tree(game)
            profile = tree.load(assets/"preflop.npz")
        if stage in ("teacher", "main"):
            from .offline_preflop_evaluate import match
            v1 = cfg.load_predictor(assets/"model.npz")
        else:
            cells = cells_for(stage)
            if stage != "showdown":
                phase = int(stage.split("-")[1])
                desc = range_features(tree, profile)[2]
                path = assets/"continuation.npz"
                model = Correction.load(path) if path.exists() else (None, 0.)
        while True:
            index = pipe.recv()
            if index is None:
                break
            check(deadline)
            if stage == "teacher":
                row = teacher(game, blueprint, v1, tree, profile, index, assets, deadline)
            elif stage == "main":
                row = match(game, blueprint, v1, tree, profile, index, deadline)
            else:
                chunk = cells[index*WIDTH:(index+1)*WIDTH]
                if stage == "showdown":
                    values = showdown_batch(chunk, index, ALL_IN, deadline)
                else:
                    values = rollout_batch(game, blueprint, model, tree, desc, chunk, phase,
                                           index, 1 if phase == len(PHASES) else BOARDS, deadline)
                row = dict(index=index, values=values)
            pipe.send(("row", row))
    except TimeoutError as exc:
        pipe.send(("timeout", str(exc)))
    except BaseException:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def collect(stage, tree, checkpoint, assets, deadline, report, publish):
    """Disjoint deterministic chunks. Reject duplicate, missing or malformed results."""
    import numpy as np
    from .offline_preflop import N
    cells = cells_for(stage)
    chunks = (len(cells)+WIDTH-1)//WIDTH
    shape = () if stage == "showdown" else (len(tree.paths),)
    result = np.full((*shape, N*N), np.nan)
    report.update(payoff_chunks=0, target_chunks=chunks)
    publish(stage)

    def accept(row):
        start = row["index"]*WIDTH
        indexes = cells[start:start+WIDTH]
        values = row["values"]
        if (not len(indexes) or values.shape != (*shape, len(indexes))
                or not np.isnan(result[..., indexes]).all() or not np.isfinite(values).all()):
            raise ValueError("Invalid or duplicate payoff chunk")
        result[..., indexes] = values
        report["payoff_chunks"] += 1
        if report["payoff_chunks"] % 64 == 0:
            publish()

    parallel(stage, chunks, checkpoint, assets, deadline, accept, report,
             worker=_worker, single_cpu_workers=True)
    if report["payoff_chunks"] != chunks or not np.isfinite(result[..., cells]).all():
        raise ValueError("Incomplete payoff matrix")
    result = result.reshape(*shape, N, N)
    if stage == "showdown":
        upper = np.triu(result, 1)
        result = upper-upper.T
    return result


def prepare(game, blueprint, checkpoint, assets, output, deadline, report, publish, save):
    import numpy as np
    from .offline_continuation import fit
    from .offline_preflop import Tree, GameValues, solve
    from .offline_preflop_evaluate import export_strategy
    from .offline_rollouts import payoffs, holdout_audit

    tree = Tree(game)
    initial, original = tree.blueprint(blueprint)
    profile = initial
    signs = collect("showdown", tree, checkpoint, assets, deadline, report, publish)
    residual = None
    validation = dict(refreshes=[], flop_paths=[list(path) for path in tree.paths],
                      flop_contribution_bb=tree.flop_bb.tolist())
    seen = set()

    def accept(row):
        if row["index"] in seen:
            raise ValueError("Duplicate teacher position")
        seen.add(row["index"])
        with (output/"teacher.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False)+"\n")
        report["teacher_positions"] = len(seen)
        report["teacher_applied"] += int(row["applied"])
        if len(seen) % 32 == 0:
            publish()

    for phase, (minimum, maximum) in enumerate(PHASES):
        tree.save(assets/"preflop.npz", profile)
        report["refresh"] = phase+1
        publish("TEACHER")
        parallel("teacher", POSITIONS, checkpoint, assets, deadline, accept, report,
                 first_id=phase*POSITIONS, worker=_worker)
        count = (phase+1)*POSITIONS
        if seen != set(range(count)):
            raise ValueError("Incomplete teacher phase")
        publish("FITTING")
        fit_result = fit(assets, count, deadline, epochs=design()["teacher_epochs"])
        if fit_result["accepted"]:
            report["active_correction_refresh"] = phase+1
        record = dict(correction=fit_result, active_correction_refresh=report["active_correction_refresh"])
        validation["refreshes"].append(record)
        write_json(output/"validation.json", validation)
        if phase == len(PHASES)-1 and not report["active_correction_refresh"]:
            raise ValueError("No continuation correction passed held-out validation")
        new = collect(f"rollout-{phase}", tree, checkpoint, assets, deadline, report, publish)
        residual = new if residual is None else (phase*residual+new)/(phase+1)
        flop = payoffs(tree, signs, residual, BOARDS*(phase+1))
        values = GameValues(tree, signs, flop)
        record["before"] = values.audit(profile)
        publish("SOLVING")
        profile, checks = solve(values, profile, minimum, maximum, deadline)
        record["checks"] = checks
        record["reached_targets"] = (checks[-1]["nashconv_bb"] <= design()["target_nashconv_bb"]
                                     and checks[-1]["reach_weighted_tv"] <= design()["target_tv"])
        report["dcfr_iterations"] += checks[-1]["iterations"]
        write_json(output/"validation.json", validation)

    tree.save(assets/"preflop.npz", profile)
    profile = tree.load(assets/"preflop.npz")
    # Freeze before fresh boards. Never select a policy on these or on main hands.
    np.savez(assets/"values.npz", signs=signs, flop=flop, original=original)
    for name in ("preflop.npz", "values.npz", "continuation.npz"):
        save(assets/name)
    export_strategy(output, values, profile, original)
    held = collect(f"rollout-{len(PHASES)}", tree, checkpoint, assets, deadline, report, publish)
    validation["holdout"] = holdout_audit(tree, profile, initial, signs, flop, held)
    validation["final_restricted_game"] = values.audit(profile)
    validation["initial_restricted_game"] = values.audit(initial)
    # Aggregate in physical combo frequencies, not equally over the 169 classes.
    for path, name in (((), "button_open"), ((200,), "big_blind_vs_min_raise")):
        j = tree.lookup[path]
        mass = tree.joint.sum(1)
        validation[name] = dict(native_actions=tree.nodes[tree.decision[j]].view.native_actions,
                                p368=(mass @ original[j]).tolist(), offline=(mass @ profile[j]).tolist(),
                                mean_total_variation=float(mass @ np.abs(profile[j]-original[j]).sum(1)/2))
    write_json(output/"validation.json", validation)
    report["final_restricted_nashconv_bb"] = validation["final_restricted_game"]["nashconv_bb"]


def summary(report):
    lines = ["# Offline preflop DCFR versus Range/DCFR v1", "", report["status"], "",
             f"Completed {report['completed_pairs']} of {PAIRS} seat-swapped pairs.",
             "Only complete pairs contribute to the result."]
    if report.get("result"):
        r = report["result"]
        low, high = r["interval"]
        lines += ["", f"The candidate earned {r['bb_per_100']:+.2f} bb/100 "
                  f"with a 95% paired interval of [{low:+.2f}, {high:+.2f}]."]
        if report["completed_pairs"] < PAIRS:
            lines.append("The sample is incomplete and the interval is descriptive.")
    if "final_restricted_nashconv_bb" in report:
        lines += ["", f"Restricted preflop NashConv was {report['final_restricted_nashconv_bb']:.5f} bb "
                  "under estimated continuation values. This gives no full-game exploitability bound."]
    return "\n".join(lines)+"\n"


def run_worker(workspace, source_uri, output_uri):
    if source_uri != benchmark_profile(368)["uri"] or output_uri != cfg.ROOT + RUN:
        raise ValueError("Unpinned preflop source or destination")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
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
                  teacher_applied=0, dcfr_iterations=0, active_correction_refresh=0,
                  teacher_positions=0, live_slumbot_hands=0, stage_seconds={})
    pairs, artifacts = [], {}
    last_stage, last_tick = "PREPARING", time.monotonic()-elapsed

    def publish(stage=None):
        nonlocal last_stage, last_tick
        now = time.monotonic()
        durations = report["stage_seconds"]
        durations[last_stage] = durations.get(last_stage, 0.)+now-last_tick
        last_stage, last_tick = stage or last_stage, now
        if stage:
            report.update(stage=stage, status="RUNNING")
        report["elapsed_seconds"] = time.time()-started
        write_json(output/"report.json", report)
        storage("rsync", "--recursive", output, output_uri)
        marker = root/"cloud_status.json"
        write_json(marker, {k: report[k] for k in ("status", "stage", "workers_stopped", "teacher_positions",
                                                   "completed_pairs", "elapsed_seconds")})
        storage("cp", marker, output_uri+"/cloud_status.json")

    def save(path):
        artifacts[path.name] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        storage("cp", path, output_uri+"/artifacts/"+path.name)
        write_json(output/"artifacts.json", artifacts)

    def consume(row):
        pairs.append(row)
        with (output/"main.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")
        if row["complete"]:
            report["completed_pairs"] += 1
            report["completed_hands"] += 2
        if len(pairs) % 32 == 0:
            publish()

    try:
        integrity = verify_source_integrity()
        reference = cfg.verify_sources()
        checkpoint, meta = download_policy(source_uri, root/"inputs", download_uri=output_uri+"/inputs")
        assets = checkpoint.parent
        from .full_root_evaluate import _initialize
        game, blueprint = _initialize(checkpoint, None)
        for name in cfg.pins("slumbot"):
            storage("cp", output_uri+"/inputs/range-dcfr/"+name, assets/name)
        cfg.verify_reference(assets)
        write_json(output/"source_verification.json",
                   dict(archive=integrity, policy=meta, frozen=reference, inputs=cfg.pins("slumbot")))
        from .offline_preflop_evaluate import summarize_match
        prepare(game, blueprint, checkpoint, assets, output, deadline, report, publish, save)
        publish("MAIN")
        parallel("main", PAIRS, checkpoint, assets, deadline, consume, report, worker=_worker)
        report["status"] = ("COMPLETE" if report["completed_pairs"] == PAIRS
                            and report["workers_stopped"] else "INCOMPLETE")
        if report["status"] == "COMPLETE":
            report["stage"] = "COMPLETE"
    except TimeoutError as exc:
        report.update(status="INCOMPLETE_TIMEOUT", reason=str(exc))
    except BaseException as exc:
        report.update(status="FAILED", error_type=type(exc).__name__, reason=str(exc)[:2000])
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
    for name in ("workspace", "source-uri", "output-uri"):
        parser.add_argument("--"+name, required=True)

    def interrupt(*_):
        raise KeyboardInterrupt("Batch task terminated")

    signal.signal(signal.SIGTERM, interrupt)
    if run_worker(**vars(parser.parse_args()))["status"] != "COMPLETE":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
