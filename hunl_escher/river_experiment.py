"""Controlled, terminal river search diagnostics on a frozen blueprint.

The unit of analysis is a public river position, not a dealt hand or a whole
HUNL game. Private holdings are integrated exactly for scoring. Repeated
MCCFR seeds measure solver noise, and are averaged *within* each position
before forming descriptive confidence intervals across independent positions.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import time

import numpy as np
from scipy.stats import t


RANGE_MODES = ("exact_history", "card_only")
SAMPLED_ARMS = ("sampled_legacy", "sampled_preserve_blueprint")
DEFAULT_SEEDS = (1729, 2718, 31415)
DEFAULT_SAMPLED_BUDGETS = (256, 1024, 4096)
DEFAULT_REFERENCE_BUDGETS = (256, 2048, 8192)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _nodes(root):
    yield root
    for child in root.children.values():
        yield from _nodes(child)


def score_profile(game, strategies):
    """Exact paired gains, replacing only one player's blueprint at a time."""
    from .river_solver import evaluate, nash_conv
    blueprint_value = evaluate(game)
    seat0 = {node.key: strategies[node.key] for node in _nodes(game.root)
             if node.player == 0}
    seat1 = {node.key: strategies[node.key] for node in _nodes(game.root)
             if node.player == 1}
    # Missing entries use the blueprint. Thus these are two separate matches,
    # each against the same fixed projected P368, not self-play improvement.
    value0, value1 = evaluate(game, seat0), evaluate(game, seat1)
    return dict(
        blueprint_seat0_value_bb=blueprint_value,
        search_seat0_value_bb=value0,
        search_seat1_utility_bb=-value1,
        gain_seat0_bb=value0 - blueprint_value,
        gain_seat1_bb=blueprint_value - value1,
        gain_bb_per_position=(value0 - value1) / 2,
        nash_conv_bb=nash_conv(game, strategies),
    )


def evaluate_position(position, *, position_id, seeds=DEFAULT_SEEDS,
                      sampled_budgets=DEFAULT_SAMPLED_BUDGETS,
                      reference_budgets=DEFAULT_REFERENCE_BUDGETS,
                      deadline=math.inf, emit=None):
    """Run predetermined arms; stream each completed budget before continuing.

    Policies are retained only in this worker's memory. Both range conditions
    are scored under the same exact-history joint distribution. Budgets are
    cumulative; the same seed's solver resumes between checkpoints.
    """
    from .river_solver import FullTreeCFR, SampledCFR, RiverGame, evaluate, nash_conv
    rows = []

    def publish(row):
        row = dict(position_id=position_id, **row)
        rows.append(row)
        if emit:
            emit("measurement", row)

    game = position.game
    if time.monotonic() >= deadline:
        return rows
    publish(dict(arm="blueprint", range_mode="exact_history", seed=None,
                 budget=0, completed_budget=True, gain_bb_per_position=0.,
                 gain_seat0_bb=0., gain_seat1_bb=0.,
                 blueprint_seat0_value_bb=evaluate(game),
                 nash_conv_bb=nash_conv(game), solve_seconds=0.))
    # Rotate the predetermined arm ordering between positions. A wall cap is
    # still reported as incomplete; rotation is not a cure for missingness.
    jobs = [(arm, mode, seed, sampled_budgets)
            for seed in seeds for mode in RANGE_MODES for arm in SAMPLED_ARMS]
    jobs += [("full_tree_reference", mode, None, reference_budgets)
             for mode in RANGE_MODES]
    offset = position_id % len(jobs)
    jobs = jobs[offset:] + jobs[:offset]
    for arm, mode, solver_seed, budgets in jobs:
        if time.monotonic() >= deadline:
            break
        model = (game if mode == "exact_history" else
                 RiverGame(game.root, position.card_only_joint))
        solver = (FullTreeCFR(model) if solver_seed is None else
                  SampledCFR(model, seed=solver_seed,
                      preserve_blueprint_until_regret_update=(
                          arm == "sampled_preserve_blueprint")))
        previous, solve_seconds = 0, 0.
        for budget in budgets:
            if time.monotonic() >= deadline:
                break
            if emit:
                emit("progress", dict(position_id=position_id, arm=arm,
                     range_mode=mode, seed=solver_seed, budget=budget))
            started = time.monotonic()
            diagnostics = solver.advance(budget - previous,
                deadline=None if deadline == math.inf else deadline)
            solve_seconds += time.monotonic() - started
            # The public solver contract reports total completed iterations.
            completed = int(diagnostics["iterations"])
            if time.monotonic() >= deadline:
                if emit:
                    emit("progress", dict(position_id=position_id, arm=arm,
                         range_mode=mode, seed=solver_seed, budget=budget,
                         completed_iterations=completed, diagnostics=diagnostics,
                         scoring_unavailable=True))
                break
            scoring_started = time.monotonic()
            strategies = solver.policies()
            scores = score_profile(game, strategies)
            modeled_gap = (scores["nash_conv_bb"] if mode == "exact_history"
                           else nash_conv(model, strategies))
            publish(dict(arm=arm, range_mode=mode, seed=solver_seed,
                         budget=budget, completed_budget=completed == budget,
                         completed_iterations=completed, diagnostics=diagnostics,
                         solve_seconds=solve_seconds,
                         scoring_seconds=time.monotonic() - scoring_started,
                         model_nash_conv_bb=modeled_gap, **scores))
            previous = completed
            if completed != budget:
                break
    return rows


def _interval(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    if not n:
        return dict(positions=0, mean=None, ci95=None, standard_error=None)
    mean = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(n)) if n > 1 else None
    half = float(t.ppf(.975, n - 1)) * se if se is not None else None
    return dict(positions=n, mean=mean,
                ci95=None if half is None else [mean - half, mean + half],
                standard_error=se)


def summarize(rows, position_records, design, *, status):
    """No pseudo-replication: only complete seed sets enter each position cell."""
    grouped = defaultdict(dict)
    for row in rows:
        if row.get("completed_budget"):
            key = (row["arm"], row["range_mode"], row["budget"], row["position_id"])
            if row["seed"] in grouped[key]:
                raise ValueError("Duplicate measurement identity")
            grouped[key][row["seed"]] = row
    position_cells = {}
    for key, seed_rows in grouped.items():
        expected = set(design["seeds"]) if key[0] in SAMPLED_ARMS else {None}
        if set(seed_rows) != expected:
            continue
        position_cells[key] = {
            metric: float(np.mean([row[metric] for row in seed_rows.values()]))
            for metric in ("gain_bb_per_position", "nash_conv_bb", "solve_seconds")}
    cell_keys = [("blueprint", "exact_history", 0)]
    cell_keys += [(arm, mode, budget) for arm in SAMPLED_ARMS for mode in RANGE_MODES
                  for budget in design["sampled_budgets"]]
    cell_keys += [("full_tree_reference", mode, budget) for mode in RANGE_MODES
                  for budget in design["reference_budgets"]]
    cells = []
    for key in cell_keys:
        measurements = [row for k, row in position_cells.items() if k[:3] == key]
        cells.append(dict(arm=key[0], range_mode=key[1], budget=key[2],
            gain_bb_per_position=_interval([v["gain_bb_per_position"] for v in measurements]),
            nash_conv_bb=_interval([v["nash_conv_bb"] for v in measurements]),
            mean_solve_seconds=(float(np.mean([v["solve_seconds"] for v in measurements]))
                                if measurements else None),
            planned_positions=design["positions"],
            complete=len(measurements) == design["positions"]))
    contrasts = []
    for mode in RANGE_MODES:
        for budget in design["sampled_budgets"]:
            pairs = []
            for position_id in range(design["positions"]):
                newer = position_cells.get((SAMPLED_ARMS[1], mode, budget, position_id))
                older = position_cells.get((SAMPLED_ARMS[0], mode, budget, position_id))
                if newer is not None and older is not None:
                    pairs.append(newer["gain_bb_per_position"] - older["gain_bb_per_position"])
            contrasts.append(dict(contrast="preserve_minus_legacy", range_mode=mode,
                budget=budget, gain_difference_bb_per_position=_interval(pairs)))
    for arm in (*SAMPLED_ARMS, "full_tree_reference"):
        budgets = (design["reference_budgets"] if arm == "full_tree_reference"
                   else design["sampled_budgets"])
        for budget in budgets:
            pairs = []
            for position_id in range(design["positions"]):
                exact = position_cells.get((arm, "exact_history", budget, position_id))
                misspecified = position_cells.get((arm, "card_only", budget, position_id))
                if exact is not None and misspecified is not None:
                    pairs.append(exact["gain_bb_per_position"] - misspecified["gain_bb_per_position"])
            contrasts.append(dict(contrast="exact_history_minus_card_only", arm=arm,
                budget=budget, gain_difference_bb_per_position=_interval(pairs)))
    return dict(status=status, units="big blinds per selected river position",
        planned_positions=design["positions"],
        completed_positions=sum(p.get("status") == "COMPLETE" for p in position_records),
        failed_positions=[p for p in position_records if p.get("status") == "FAILED"],
        incomplete_positions=[p["position_id"] for p in position_records
                              if p.get("status") not in ("COMPLETE", "FAILED")],
        measurements=len(rows), cells=cells, paired_contrasts=contrasts,
        interpretation=("Positive gain means replacing the blueprint in one seat improves "
            "its exact conditional value against the unchanged projected blueprint; average "
            "the two seat gains. All scoring uses exact-history ranges. NashConv applies only "
            "to this restricted river game, not full HUNL. The full-tree reference is an "
            "iterative solver whose residual NashConv must be checked, not assumed zero."),
        inference=("Descriptive unadjusted 95% Student-t intervals over independent public "
            "positions, after averaging all planned solver seeds within each position. "
            "No claim of guaranteed power or whole-game improvement. Incomplete cells may "
            "select easier positions; partial seed sets are excluded. Multiple arms and "
            "budgets are diagnostic, not independent confirmatory significance tests."))


def render_summary(report):
    lines = ["# P368 terminal river-search diagnostic", "",
             f"Status: **{report['status']}**. Completed positions: "
             f"{report['completed_positions']}/{report['planned_positions']}.", "",
             report["interpretation"], "", report["inference"], "",
             "| Arm | Ranges | Iterations | Positions | Gain, bb/river position (95% CI) | NashConv, bb |",
             "| --- | --- | ---: | ---: | --- | ---: |"]
    for cell in report["cells"]:
        gain = cell["gain_bb_per_position"]
        interval = gain["ci95"]
        rendered = f"{gain['mean']:+.4f}" if gain["mean"] is not None else "unavailable"
        if interval:
            rendered += f" [{interval[0]:+.4f}, {interval[1]:+.4f}]"
        gap = cell['nash_conv_bb']['mean']
        gap_text = "unavailable" if gap is None else f"{gap:.5f}"
        lines.append(f"| {cell['arm']} | {cell['range_mode']} | {cell['budget']} | "
                     f"{gain['positions']} | {rendered} | {gap_text} |")
    lines += ["", "Inspect paired_contrasts in summary.json for within-position differences.", ""]
    return "\n".join(lines)


_blueprint = _game = _events = _worker_error = None


def _initialize_worker(checkpoint_path, events):
    global _blueprint, _game, _events, _worker_error
    _events, _worker_error = events, None
    try:
        import torch
        from .checkpointing import LoadedHUNLPolicy
        from .game import load_hunl_game
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        _game = load_hunl_game()
        _blueprint = LoadedHUNLPolicy(_game, checkpoint_path)
    except Exception as exc:
        # Raising in Pool's initializer causes unbounded replacement spawning.
        _worker_error = f"{type(exc).__name__}: {exc}"


def _worker_position(task):
    from .river_positions import sample_position, PositionBudgetExpired
    position_id, design, deadline = task
    record = dict(position_id=position_id, status="STARTED")
    def emit(event, row):
        _events.put((event, row))
    emit("position", record)
    try:
        if _worker_error:
            raise RuntimeError(_worker_error)
        position = sample_position(_blueprint, seed=design["seed"],
            position_index=position_id, deadline=deadline, game=_game)
        record.update(metadata=position.metadata, status="SOLVING")
        emit("position", dict(record))
        rows = evaluate_position(position, position_id=position_id,
            seeds=tuple(design["seeds"]), sampled_budgets=tuple(design["sampled_budgets"]),
            reference_budgets=tuple(design["reference_budgets"]), deadline=deadline, emit=emit)
        expected = (1 + len(SAMPLED_ARMS) * len(RANGE_MODES) * len(design["seeds"]) *
                    len(design["sampled_budgets"]) + len(RANGE_MODES) * len(design["reference_budgets"]))
        complete = len(rows) == expected and all(row["completed_budget"] for row in rows)
        record.update(status="COMPLETE" if complete else "INCOMPLETE",
                      expected_measurements=expected, measurements=len(rows))
    except PositionBudgetExpired as exc:
        record.update(status="INCOMPLETE", error=str(exc))
    except Exception as exc:
        record.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
    emit("position", record)
    return record


def _positive_sequence(values, name):
    values = tuple(values)
    if (not values or any(type(v) is not int or v <= 0 for v in values)
            or tuple(sorted(set(values))) != values):
        raise ValueError(name + " must contain strictly increasing positive integers")
    return values


def expected_keys(design):
    keys = {("blueprint", "exact_history", None, 0)}
    keys.update((arm, mode, seed, budget) for arm in SAMPLED_ARMS for mode in RANGE_MODES
                for seed in design["seeds"] for budget in design["sampled_budgets"])
    keys.update(("full_tree_reference", mode, None, budget) for mode in RANGE_MODES
                for budget in design["reference_budgets"])
    return keys


def run_experiment(checkpoint_path, output, *, positions=16, seeds=DEFAULT_SEEDS,
                   sampled_budgets=DEFAULT_SAMPLED_BUDGETS,
                   reference_budgets=DEFAULT_REFERENCE_BUDGETS,
                   workers=8, max_hours=6., seed=20261206):
    from .checkpointing import sha256_file
    if (type(positions) is not int or positions < 1 or type(workers) is not int or workers < 1
            or type(seed) is not int or seed < 0 or not math.isfinite(max_hours) or max_hours <= 0):
        raise ValueError("Invalid experiment limits")
    seeds = _positive_sequence(seeds, "seeds")
    sampled_budgets = _positive_sequence(sampled_budgets, "sampled_budgets")
    reference_budgets = _positive_sequence(reference_budgets, "reference_budgets")
    checkpoint_path, output = Path(checkpoint_path).resolve(), Path(output)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in
           ("experiment.json", "measurements.jsonl", "positions.json", "summary.json")):
        raise FileExistsError("Use a new results directory; experiment results are immutable")
    started = time.monotonic()
    design = dict(version=1, status="RUNNING", positions=positions, seeds=list(seeds),
        sampled_budgets=list(sampled_budgets), reference_budgets=list(reference_budgets),
        workers=workers, max_hours=max_hours, seed=seed, frozen_blueprint=True,
        policy_sha256=sha256_file(checkpoint_path),
        created_utc=datetime.now(timezone.utc).isoformat(),
        arms=["blueprint", *SAMPLED_ARMS, "full_tree_reference"], range_modes=list(RANGE_MODES),
        action_menu=["fold", "check_call", "half_pot", "pot", "all_in"], max_raises=2,
        max_tree_nodes=256, terminal_payoffs_only=True,
        selection="First playable river in independent blueprint self-play hands; "
                  "reject pre-river folds/all-ins and roots lacking meaningful action choices.",
        range_control="Exact blueprint history likelihoods with card blockers versus card-only "
                      "ranges; both score under the exact-history distribution. Card-only is an "
                      "intentional misspecification, not a reproduction of prior search beliefs.",
        stopping="Fixed positions, seeds and cumulative iteration budgets; wall cap yields "
                 "explicit incomplete results. No outcome-based early stopping.")
    write_json(output / "experiment.json", design)
    records = [dict(position_id=i, status="PENDING") for i in range(positions)]
    rows = []
    context = mp.get_context("spawn")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[variable] = "1"
    events = context.Queue()
    pool = None
    status = "RUNNING"
    error = None
    terminal_events = set()
    def persist():
        write_json(output / "positions.json", records)
        report = summarize(rows, records, design, status=status)
        write_json(output / "summary.json", report)
        temporary = output / "summary.md.tmp"
        temporary.write_text(render_summary(report))
        temporary.replace(output / "summary.md")
        return report
    def receive(event, row, journal):
        if event == "measurement":
            rows.append(row)
            journal.write(json.dumps(row, allow_nan=False) + "\n")
            journal.flush()
        elif event == "position":
            records[row["position_id"]] = row
            if row["status"] in ("COMPLETE", "INCOMPLETE", "FAILED"):
                terminal_events.add(row["position_id"])
        elif event == "progress":
            records[row["position_id"]]["progress"] = row
    persist()
    try:
        pool = context.Pool(min(workers, positions), initializer=_initialize_worker,
                            initargs=(str(checkpoint_path), events))
        deadline = started + max_hours * 3600
        pending = {i: pool.apply_async(_worker_position, ((i, design, deadline),))
                   for i in range(positions)}
        pool.close()
        last_persist = time.monotonic()
        with (output / "measurements.jsonl").open("x") as journal:
            while pending and time.monotonic() < deadline:
                try:
                    event, row = events.get(timeout=min(.25, max(.001, deadline - time.monotonic())))
                    receive(event, row, journal)
                except Empty:
                    pass
                for i in [i for i, result in pending.items() if result.ready()]:
                    # Pool results and Queue feeder messages travel separately.
                    # Completion must arrive on the SAME ordered channel as the
                    # measurements before we stop consuming and kill workers.
                    result = pending[i].get()  # Surface a crashed task promptly.
                    if i in terminal_events:
                        records[i] = result
                        pending.pop(i)
                if time.monotonic() - last_persist >= 5:
                    persist()
                    last_persist = time.monotonic()
            # Drain already delivered diagnostics before stopping anything slow.
            while True:
                try:
                    event, row = events.get_nowait()
                    receive(event, row, journal)
                except Empty:
                    break
        status = ("FAILED" if any(r["status"] == "FAILED" for r in records) else
                  "COMPLETE" if all(r["status"] == "COMPLETE" for r in records) else "INCOMPLETE")
    except KeyboardInterrupt:
        status, error = "INCOMPLETE", "Interrupted"
    except Exception as exc:
        status, error = "FAILED", f"{type(exc).__name__}: {exc}"
    finally:
        if pool is not None:
            pool.terminate()
            pool.join()
        events.close()
        events.cancel_join_thread()
        for record in records:
            if record["status"] in ("PENDING", "STARTED", "SOLVING"):
                record["status"] = "INCOMPLETE"
            completed = {(r["arm"], r["range_mode"], r["seed"], r["budget"])
                         for r in rows if r["position_id"] == record["position_id"]
                         and r.get("completed_budget")}
            missing = expected_keys(design) - completed
            record["missing_measurements"] = len(missing)
            if record["status"] == "COMPLETE" and missing:
                record.update(status="INCOMPLETE", error="Missing completed measurement records")
        if status == "COMPLETE" and any(r["status"] != "COMPLETE" for r in records):
            status = "INCOMPLETE"
        design.update(status=status, elapsed_seconds=time.monotonic() - started,
                      workers_stopped=True, error=error)
        write_json(output / "experiment.json", design)
        report = persist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--positions", default=16, type=int)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--max-hours", default=6., type=float)
    args = parser.parse_args()
    report = run_experiment(args.checkpoint, args.output, positions=args.positions,
                            workers=args.workers, max_hours=args.max_hours)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
