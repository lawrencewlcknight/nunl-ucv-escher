"""Bounded, shared-deal tournament of eight frozen HUNL average policies.

Only complete 28-matchup groups enter the analysis. Workers load all policies
once, then stream bounded batches; neither a million Python score objects nor
training state is retained in memory. There is no pilot or score-based stopping.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
from pathlib import Path
import queue
import time

import numpy as np

from .checkpoint_round_robin_contract import (
    BATCH_GROUPS, DEAL_SEED, EVALUATION_SECONDS, EXPERIMENT_ID, HANDS_PER_GROUP,
    INITIALIZATION_SECONDS, LABELS, MATCHUPS, SMOKE_GROUPS, SMOKE_SEED,
    TARGET_GROUPS, WORKERS,
)
from .checkpoint_round_robin_stats import ScoreAccumulator, render


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class InterruptedHand(Exception):
    pass


def deal_cards(seed, group_id):
    """Deal independently of all action RNGs, worker assignment and game paths."""
    return np.random.default_rng(np.random.SeedSequence([seed, group_id, 0])).permutation(52)[:9]


def _expired(deadline, stop):
    return time.monotonic() >= deadline or (stop is not None and stop.is_set())


def play_leg(game, first, second, deck, *, seed, group_id, matchup_id, seat_first,
             deadline=float("inf"), stop=None):
    # Counter-addressed streams do not depend on the order of completed games.
    for identity, agent in enumerate((first, second)):
        agent.rng = np.random.default_rng(np.random.SeedSequence(
            [seed, group_id, 1, matchup_id, seat_first, identity]))
    state, dealt = game.new_initial_state(), 0
    for _ in range(game.max_game_length() + 16):
        if state.is_terminal():
            profits = state.returns()
            if len(profits) != 2 or not np.isfinite(profits).all() or abs(sum(profits)) > 1e-8:
                raise RuntimeError("Invalid or non-zero-sum settlement")
            return float(profits[seat_first]) / 100.0
        if _expired(deadline, stop):
            raise InterruptedHand("Evaluation deadline or shutdown")
        if state.is_chance_node():
            if dealt >= len(deck):
                raise RuntimeError("Engine consumed more than the predealt nine cards")
            state.apply_action(int(deck[dealt]))
            dealt += 1
        else:
            agent = first if state.current_player() == seat_first else second
            # Only the acting player's information is exposed to its policy.
            view = state.decision_view()
            action = agent.choose(view)
            if action not in state.legal_actions():
                raise RuntimeError("Policy selected an illegal action")
            state.apply_action(action)
    raise RuntimeError("Hand exceeded the canonical engine decision bound")


def play_group(game, agents, seed, group_id, *, deadline=float("inf"), stop=None):
    """One shared deck, 28 duplicate pairs. Preserve any unfinished group's audit."""
    deck = deal_cards(seed, group_id)
    legs = [[None, None] for _ in MATCHUPS]
    row = {"group_id": group_id, "legs_bb": legs, "complete": False}
    # Rotate execution, not array/RNG identities, to avoid always leaving the
    # same matchup at the end of a truncated group.
    order = [(group_id + i) % len(MATCHUPS) for i in range(len(MATCHUPS))]
    try:
        for matchup_id in order:
            _, a, b = MATCHUPS[matchup_id]
            for seat_first in (group_id % 2, 1 - group_id % 2):
                legs[matchup_id][seat_first] = play_leg(
                    game, agents[a], agents[b], deck, seed=seed, group_id=group_id,
                    matchup_id=matchup_id, seat_first=seat_first, deadline=deadline, stop=stop)
    except InterruptedHand:
        row["stop_reason"] = "deadline_or_shutdown"
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    else:
        row["complete"] = True
    return row


def _worker(worker_id, specs, commands, results, stop):
    try:
        import torch
        from .game import load_hunl_game
        from .play import Agent
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        agents = {label: Agent(**specs[label]) for label in LABELS}
        if any(agents[label].action_menu != agents[LABELS[0]].action_menu for label in LABELS):
            raise ValueError("All eight policies must have identical action menus")
        game = load_hunl_game(agents[LABELS[0]].action_menu)
        results.put({"kind": "ready", "worker": worker_id})
        while not stop.is_set():
            try:
                task = commands.get(timeout=.2)
            except queue.Empty:
                continue
            if task is None:
                break
            seed, start, count, deadline = task
            rows = []
            partial = None
            for group_id in range(start, start + count):
                if _expired(deadline, stop):
                    break
                row = play_group(game, agents, seed, group_id, deadline=deadline, stop=stop)
                if not row["complete"]:
                    partial = row
                    break
                rows.append(row)
            results.put({"kind": "batch", "worker": worker_id, "start": start,
                         "count": count, "rows": rows, "partial": partial})
            if partial is not None or len(rows) != count:
                break
        results.put({"kind": "stopped", "worker": worker_id})
    except BaseException as exc:
        results.put({"kind": "error", "worker": worker_id,
                     "error": f"{type(exc).__name__}: {exc}"})


class GroupLedger:
    """Exactly-once validation and streaming audit; incomplete groups stay separate."""

    def __init__(self, target, journal):
        self.target, self.journal = target, journal
        self.seen = bytearray(target)
        self.accumulator = ScoreAccumulator()
        self.partial_groups = 0
        self.completed_unscored_hands = 0

    def accept(self, message, assigned):
        start, count = assigned
        rows, partial = message["rows"], message.get("partial")
        if message["start"] != start or message["count"] != count or len(rows) > count:
            raise ValueError("Worker batch does not match its assigned deal interval")
        values = []
        # Validate the entire batch before mutating scores or the journal.
        for offset, row in enumerate(rows):
            group_id = start + offset
            scores = np.asarray(row["legs_bb"], dtype=np.float64)
            if (row["group_id"] != group_id or not row.get("complete") or
                    not 0 <= group_id < self.target or self.seen[group_id] or
                    scores.shape != (len(MATCHUPS), 2) or
                    not np.isfinite(scores).all() or np.any(np.abs(scores) > 200)):
                raise ValueError("Invalid, duplicate or incomplete shared-deal group")
            values.append(scores.mean(axis=1))
        partial_hands = 0
        if partial is not None:
            if (len(rows) >= count or partial["group_id"] != start + len(rows) or
                    partial.get("complete") or len(partial["legs_bb"]) != len(MATCHUPS)):
                raise ValueError("Invalid incomplete-group audit")
            for pair in partial["legs_bb"]:
                if len(pair) != 2:
                    raise ValueError("Invalid incomplete pair")
                for value in pair:
                    if value is not None:
                        if not math.isfinite(value) or abs(value) > 200:
                            raise ValueError("Invalid partial hand payoff")
                        partial_hands += 1
            if partial_hands == HANDS_PER_GROUP:
                raise ValueError("Full groups cannot be labelled partial")
        for row in rows:
            self.journal.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            self.seen[row["group_id"]] = 1
        if values:
            self.accumulator.add_batch(values)
        if partial is not None:
            self.journal.write(json.dumps(partial, separators=(",", ":"), allow_nan=False) + "\n")
            self.partial_groups += 1
            self.completed_unscored_hands += partial_hands
        self.journal.flush()


def stop_workers(processes, stop, *, grace_seconds=5.0):
    """Bounded shutdown even if a child is stuck inside inference or queue I/O."""
    stop.set()
    deadline = time.monotonic() + grace_seconds
    for process in processes:
        if process.pid is not None:
            process.join(max(0., deadline - time.monotonic()))
    terminated = [i for i, process in enumerate(processes) if process.is_alive()]
    for i in terminated:
        processes[i].terminate()
    deadline = time.monotonic() + 3.0
    for i in terminated:
        processes[i].join(max(0., deadline - time.monotonic()))
    killed = [i for i, process in enumerate(processes) if process.is_alive()]
    for i in killed:
        processes[i].kill()
    deadline = time.monotonic() + 3.0
    for i in killed:
        processes[i].join(max(0., deadline - time.monotonic()))
    return {"workers_stopped": all(not p.is_alive() for p in processes),
            "terminated_workers": terminated, "killed_workers": killed,
            "worker_exitcodes": [p.exitcode for p in processes]}


def collect(specs, output, *, target, seed, workers, max_seconds,
            initialization_deadline, worker_target=_worker):
    """Bounded dispatcher. Injectable worker target is for lifecycle tests only."""
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    results = context.Queue(maxsize=2 * workers)
    commands = [context.Queue(maxsize=1) for _ in range(workers)]
    processes = [context.Process(target=worker_target,
                 args=(i, specs, commands[i], results, stop), daemon=True) for i in range(workers)]
    ready, stopped, assigned = set(), set(), {}
    next_group, scoring_started, drain_deadline = 0, None, None
    status, error = "INITIALIZING", None
    started = time.monotonic()
    last_progress = 0.
    output = Path(output)
    with (output / "paired_scores.jsonl").open("x") as journal:
        ledger = GroupLedger(target, journal)
        try:
            for process in processes:
                process.start()
            while True:
                now = time.monotonic()
                if scoring_started is None and now >= initialization_deadline:
                    status = "INITIALIZATION_TIME_LIMIT"
                    break
                if scoring_started is not None and now >= scoring_started + max_seconds and drain_deadline is None:
                    status = "INCOMPLETE_TIME_LIMIT"
                    stop.set()
                    drain_deadline = now + 10.
                if drain_deadline is not None and (now >= drain_deadline or not assigned):
                    break
                if now - last_progress >= 30.:
                    write_json(output / "progress.json", {
                        "status": status, "ready_workers": len(ready),
                        "shared_deal_groups": ledger.accumulator.count,
                        "complete_hands": ledger.accumulator.count * HANDS_PER_GROUP,
                        "target_shared_deal_groups": target,
                        "scoring_seconds": max(0., now - scoring_started) if scoring_started else 0.,
                        "updated_unix": time.time()})
                    last_progress = now
                try:
                    message = results.get(timeout=.2)
                except queue.Empty:
                    failed = [i for i, p in enumerate(processes)
                              if p.exitcode is not None and i not in stopped and
                              (p.exitcode != 0 or i in assigned or scoring_started is None)]
                    if failed:
                        raise RuntimeError(f"Workers exited without a complete result: {failed}")
                    continue
                i, kind = message["worker"], message["kind"]
                if not isinstance(i, int) or not 0 <= i < workers:
                    raise ValueError("Unknown worker identity")
                if kind == "ready":
                    if i in ready or scoring_started is not None:
                        raise ValueError("Duplicate or late worker initialization")
                    ready.add(i)
                    if len(ready) == workers:
                        scoring_started = time.monotonic()
                        status = "EVALUATING"
                elif kind == "batch":
                    if i not in assigned:
                        raise ValueError("Unassigned worker returned scores")
                    interval = assigned[i]
                    ledger.accept(message, interval)
                    del assigned[i]
                    partial = message.get("partial")
                    if partial and partial.get("error"):
                        raise RuntimeError(partial["error"])
                    if len(message["rows"]) != interval[1] and drain_deadline is None:
                        status = "INCOMPLETE_TIME_LIMIT"
                        stop.set()
                        drain_deadline = time.monotonic() + 10.
                    if ledger.accumulator.count == target:
                        status = "COMPLETE"
                        break
                elif kind == "error":
                    raise RuntimeError(f"Worker {i}: {message['error']}")
                elif kind == "stopped":
                    stopped.add(i)
                    if i in assigned:
                        raise RuntimeError("Worker stopped without returning assigned batch")
                else:
                    raise ValueError("Unexpected worker message")
                if scoring_started is not None and drain_deadline is None:
                    for worker_id in sorted(ready - stopped - set(assigned)):
                        if next_group >= target:
                            break
                        count = min(BATCH_GROUPS, target - next_group)
                        assigned[worker_id] = (next_group, count)
                        commands[worker_id].put((seed, next_group, count, scoring_started + max_seconds))
                        next_group += count
        except BaseException as exc:
            status = "EVALUATION_ERROR"
            error = f"{type(exc).__name__}: {exc}"
        finally:
            shutdown = stop_workers(processes, stop)
            for channel in [*commands, results]:
                channel.cancel_join_thread()
                channel.close()
            journal.flush()
            os.fsync(journal.fileno())
        finished = time.monotonic()
        if not shutdown["workers_stopped"]:
            status, error = "EVALUATION_ERROR", "One or more workers could not be stopped"
        summary = {
            "status": status, "error": error, **shutdown,
            "ready_workers": len(ready), "workers": workers,
            "initialization_seconds": (scoring_started or finished) - started,
            "scoring_and_shutdown_seconds": finished - scoring_started if scoring_started else 0.,
            "elapsed_seconds": finished - started,
            "partial_groups": ledger.partial_groups,
            "completed_unscored_hands": ledger.completed_unscored_hands,
            "unreturned_batch_intervals": [list(interval) for interval in assigned.values()],
            "unreturned_hands_upper_bound": sum(n * HANDS_PER_GROUP for _, n in assigned.values()),
            "unique_complete_group_ids": ledger.accumulator.count,
            "balanced_group_requirement": "All 28 two-leg matchups must complete to enter any primary estimate",
        }
        return ledger.accumulator, summary


def run_evaluation(inputs, output, *, workers=WORKERS, max_seconds=EVALUATION_SECONDS,
                   smoke=False, initialization_max_seconds=INITIALIZATION_SECONDS):
    from .checkpoint_round_robin_sources import verify_inputs
    if (isinstance(workers, bool) or not isinstance(workers, int) or
            not 1 <= workers <= WORKERS or (not smoke and workers != WORKERS) or
            not math.isfinite(max_seconds) or not 0 < max_seconds <= EVALUATION_SECONDS or
            not math.isfinite(initialization_max_seconds) or
            not 0 < initialization_max_seconds <= INITIALIZATION_SECONDS):
        raise ValueError("Invalid frozen-design worker or wall limits")
    started = time.monotonic()
    output, inputs = Path(output), Path(inputs)
    if output.resolve() == inputs.resolve() or inputs.resolve() in output.resolve().parents or output.resolve() in inputs.resolve().parents:
        raise ValueError("Input policies and results must be separate directory trees")
    # The cloud wrapper starts publishing setup status before scoring begins.
    # Only its two setup records may pre-exist; never overwrite an earlier run.
    if output.exists() and (output.is_symlink() or not output.is_dir() or any(
            path.name not in {"cloud_status.json", "source_verification.json"} or
            path.is_symlink() or not path.is_file() for path in output.iterdir())):
        raise ValueError("Evaluation output already contains data")
    output.mkdir(parents=True, exist_ok=True)
    seed, target = (SMOKE_SEED, SMOKE_GROUPS) if smoke else (DEAL_SEED, TARGET_GROUPS)
    manifest = dict(experiment_id=EXPERIMENT_ID, labels=list(LABELS),
                    matchups=[list(m) for m in MATCHUPS], seed=seed, smoke=bool(smoke),
                    workers=workers, threads_per_worker=1, target_shared_deal_groups=target,
                    target_hands=target * HANDS_PER_GROUP, pilot_hands=0,
                    search=False, training=False, evaluation_max_seconds=max_seconds,
                    initialization_max_seconds=initialization_max_seconds)
    write_json(output / "manifest.json", manifest)
    write_json(output / "plan.json", {**manifest, "stopping_rule": "Fixed target or wall cap; never interim scores",
               "unit": "All 28 seat-swapped pairs on one shared ordered deal"})
    accumulator, detail, sources = ScoreAccumulator(), {}, None
    source_preserved = False
    thread_environment = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                          "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous_environment = {key: os.environ.get(key) for key in thread_environment}
    try:
        # Also applies before NumPy/Torch import in fresh spawned children.
        for key in thread_environment:
            os.environ[key] = "1"
        specs, sources = verify_inputs(inputs)
        manifest["source_provenance"] = sources
        write_json(output / "manifest.json", manifest)
        accumulator, detail = collect(
            specs, output, target=target, seed=seed, workers=workers,
            max_seconds=max_seconds, initialization_deadline=started + initialization_max_seconds)
        _, final_sources = verify_inputs(inputs)
        source_preserved = final_sources == sources
        if not source_preserved:
            raise RuntimeError("Frozen input provenance changed during evaluation")
    except BaseException as exc:
        detail.update(status="EVALUATION_ERROR", error=f"{type(exc).__name__}: {exc}")
        # No children exist if verification failed before collect.
        detail.setdefault("workers_stopped", True)
    finally:
        for key, previous in previous_environment.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
    complete = detail.get("status") == "COMPLETE" and source_preserved and detail.get("workers_stopped")
    report = {**accumulator.summarize(complete=bool(complete), smoke=smoke),
              **detail, "experiment_id": EXPERIMENT_ID, "smoke": bool(smoke),
              "source_preserved": source_preserved, "seed": seed,
              "requested_shared_deal_groups": target, "total_runtime_seconds": time.monotonic() - started,
              "completed_groups": accumulator.count,
              "completed_hands": accumulator.count * HANDS_PER_GROUP,
              "moments": accumulator.state_dict()}
    render(output, report)
    write_json(output / "progress.json", {"status": report["status"],
               "shared_deal_groups": accumulator.count,
               "complete_hands": accumulator.count * HANDS_PER_GROUP,
               "target_shared_deal_groups": target, "workers_stopped": report["workers_stopped"],
               "updated_unix": time.time()})
    write_json(output / "report.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--max-seconds", type=float, default=EVALUATION_SECONDS)
    parser.add_argument("--initialization-max-seconds", type=float, default=INITIALIZATION_SECONDS)
    parser.add_argument("--smoke", action="store_true")
    args = vars(parser.parse_args(argv))
    report = run_evaluation(**args)
    print(json.dumps({k: report[k] for k in ("status", "shared_deal_groups", "complete_hands", "workers_stopped")}))
    return 0 if report["status"] in ("COMPLETE", "INCOMPLETE_TIME_LIMIT") and report["workers_stopped"] and report["source_preserved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
