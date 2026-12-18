"""Decouple completed full-river sweeps from the deployed root-policy mixture.

Each position is selected before any solve. All factorial cells share its public
history, both ranges and a held-out full-menu continuation payoff panel. Search
checkpoints are cumulative, copied before further learning, and never retrained
for a mixture. Production search and its admission rules are not modified.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import random
import sys
import time

import numpy as np

from .benchmark_sources import benchmark_profile
from .modicum import HANDS, HAND_ARRAY, PublicBeliefs, draw, rebuild_public
from .parallel_search import ParallelBlueprintOracle
from .range_search import HandKernel, RangeSearchLimit
from .search_cfr import SearchBudgetExpired
from .sweep_weight_cloud import DIAGNOSTIC_DESIGN, EXPERIMENT, write_json
from .sweep_weight_analysis import summarize, render_summary
from .sweep_weight_rollouts import evaluate_root_actions, score_root_rows, SweepWeightRolloutExpired


class PositionIncomplete(TimeoutError):
    """A prespecified position or fixed-work checkpoint was not completed."""


@dataclass(frozen=True)
class TurnPosition:
    public: object
    reach: np.ndarray
    metadata: dict


def _hash_array(array):
    value = np.ascontiguousarray(array, dtype="<f8")
    return hashlib.sha256(value.tobytes()).hexdigest()


def _seed(seed, position_id, stream):
    return int(np.random.SeedSequence([seed, position_id, stream]).generate_state(1, dtype=np.uint64)[0])


def _check(deadline):
    if time.monotonic() >= deadline:
        raise PositionIncomplete("Position deadline elapsed; no replacement position is selected")


def sample_turn_position(game, blueprint, *, position_id, seed, deadline, max_attempts=10000):
    """First eligible turn for a prespecified seat, in independent P368 play.

Seats alternate across position IDs. Original private cards are discarded
before beliefs or search are constructed. The exact posterior is under P368
self-play, without the live opponent model's likelihood floor.
"""
    generation_seed = _seed(seed, position_id, 1)
    rng = random.Random(generation_seed)
    oracle = ParallelBlueprintOracle(blueprint, 100000, {})
    oracle.deadline = deadline
    for attempt in range(1, max_attempts + 1):
        _check(deadline)
        state = game.new_initial_state()
        for _ in range(game.max_game_length() + 16):
            _check(deadline)
            if state.is_terminal():
                break
            if state.is_chance_node():
                state.apply_action(draw(rng, dict(state.chance_outcomes())))
                continue
            view = state.decision_view()
            if view.street > 2:
                break
            if (view.street == 2 and view.actor == position_id % 2
                    and view.stacks[view.actor] > 0 and sum(view.legal_mask) >= 2):
                available = tuple(c for c in range(52) if c not in view.board_cards)
                public = rebuild_public(game, view.public_history, view.board_cards,
                                        (available[:2], available[2:4]))
                public_view = public.decision_view()
                _, reach = PublicBeliefs(game, oracle, floor=0.).at(public_view)
                reach *= ~np.isin(HAND_ARRAY, view.board_cards).any(axis=1)
                masses = reach.sum(axis=1)
                if not np.isfinite(reach).all() or (masses <= 0).any():
                    raise ValueError("Invalid exact P368 posterior")
                reach /= masses[:, None]
                kernel = HandKernel(view.board_cards)
                joint_mass = float(reach[0] @ kernel.compatible_mass(reach[1]))
                if joint_mass <= 0:
                    raise ValueError("Posterior has no compatible private deals")
                root = dict(board_cards=list(view.board_cards), public_history=list(view.public_history),
                    actor=view.actor, pot_chips=view.pot, stacks_chips=list(view.stacks),
                    native_actions=list(view.native_actions), legal_mask=list(view.legal_mask))
                public_hash = hashlib.sha256(json.dumps(root, sort_keys=True,
                    separators=(",", ":")).encode()).hexdigest()
                metadata = dict(root, position_id=position_id, generation_seed=generation_seed,
                    generation_attempts=attempt, public_root_sha256=public_hash,
                    ranges_sha256=_hash_array(reach), compatible_joint_mass=joint_mass,
                    range_floor=0., range_model="exact P368 self-play posterior with card blockers",
                    selection="first eligible turn for prespecified alternating actor in independent P368 self-play",
                    original_private_cards_discarded=True)
                reach.flags.writeable = False
                return TurnPosition(public, reach, metadata)
            state.apply_action(draw(rng, oracle.probabilities(view)))
        else:
            raise RuntimeError("Self-play exceeded the engine hand-length bound")
    raise PositionIncomplete("No eligible turn within the fixed generation attempt cap")


def full_root_rows(view, oracle):
    """All legal P368 actions, including those omitted from the search tree."""
    actions = tuple(i for i, flag in enumerate(view.legal_mask) if flag)
    valid = np.flatnonzero(~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
    rows = np.full((len(HANDS), len(actions)), 1. / len(actions))
    predictions = oracle.many([replace(view, hole_cards=HANDS[i]) for i in valid])
    rows[valid] = [[row.get(action, 0.) for action in actions] for row in predictions]
    if not np.isfinite(rows).all() or (rows < 0).any() or (rows.sum(axis=1) <= 0).any():
        raise ValueError("Invalid root blueprint probabilities")
    rows /= rows.sum(axis=1, keepdims=True)
    return actions, rows


def collect_snapshots(solver, budgets, *, deadline, actions, emit=None, valid=None):
    """Complete exactly each cumulative budget; never label a partial sweep."""
    started = time.monotonic()
    valid = np.ones(len(HANDS), dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if valid.shape != (len(HANDS),) or not valid.any():
        raise ValueError("A nonempty global compatible-hand mask is required")
    snapshots, records, previous = {}, {}, 0
    for budget in budgets:
        _check(deadline)
        if type(budget) is not int or budget <= previous:
            raise ValueError("Sweep budgets must be strictly increasing positive integers")
        diagnostic = solver.advance(budget - previous, deadline=deadline)
        observed = diagnostic.get("completed_full_sweeps")
        if (observed != budget or diagnostic.get("iterations") != budget
                or len(diagnostic.get("turn_board_counts", {})) != 48
                or set(diagnostic["turn_board_counts"].values()) != {budget}
                or diagnostic.get("completed_card_evaluations") != 48 * budget
                or diagnostic.get("completed_seat_evaluations") != 96 * budget):
            if diagnostic.get("stopped_reason") == "nonfinite_update":
                raise FloatingPointError("Nonfinite native learning update")
            raise PositionIncomplete(f"Required {budget} complete sweeps; completed {observed}")
        learned = np.array(solver.root_policy(), copy=True)
        if learned.shape != (len(HANDS), len(solver.actions)):
            raise ValueError("Unexpected root policy dimensions")
        if (not np.isfinite(learned).all() or (learned < -1e-12).any()
                or not np.allclose(learned[valid].sum(axis=1), 1., atol=1e-10, rtol=0.)):
            raise ValueError("Invalid learned root probabilities")
        expanded = np.zeros((len(HANDS), len(actions)))
        for column, action in enumerate(solver.actions):
            if action not in actions:
                raise ValueError("Search produced an illegal root action")
            expanded[:, actions.index(action)] = learned[:, column]
        expanded.flags.writeable = False
        snapshots[budget] = expanded
        records[budget] = dict(completed_sweeps=budget, solve_seconds=time.monotonic()-started,
            learned_root_sha256=_hash_array(expanded), solver_diagnostics=diagnostic)
        if emit is not None:
            emit(dict(sweep_budget=budget, **records[budget]))
        previous = budget
    return snapshots, records


def score_factorial(panel, blueprint_rows, snapshots, solve_records, *, position_id, mixtures):
    """Use one paired action-value panel for every complete budget and mixture."""
    prior_values = score_root_rows(panel, blueprint_rows)
    rows = []
    samples = len(prior_values)
    for budget, learned in snapshots.items():
        for mixture in mixtures:
            if not math.isfinite(mixture) or not 0 <= mixture <= 1:
                raise ValueError("Mixture must be within [0,1]")
            mixed = (1.-mixture)*blueprint_rows + mixture*learned
            values = score_root_rows(panel, mixed)
            gains = values - prior_values
            differences = .5*np.abs(mixed-blueprint_rows).sum(axis=1)
            rows.append(dict(position_id=position_id, sweep_budget=budget, mixture=mixture,
                completed_budget=True, samples=samples,
                value_bb_per_position=float(values.mean()), gain_bb_per_position=float(gains.mean()),
                mc_standard_error_bb=float(gains.std(ddof=1)/math.sqrt(samples)) if samples > 1 else 0.,
                root_policy_tv_from_blueprint=float(differences[panel.hand_indices].mean()),
                solve_seconds=solve_records[budget]["solve_seconds"],
                learned_root_sha256=solve_records[budget]["learned_root_sha256"],
                fixed_mixture=True, heldout_draw_sha256=panel.metadata["draw_sha256"],
                actual_root_action_integrated=True))
    return rows


def evaluate_position(game, blueprint, position, *, position_id, design, threads, deadline, emit=None):
    from .combined_range_search import CombinedRangeSearch
    view = position.public.decision_view()
    shared_cache = {}
    oracle = ParallelBlueprintOracle(blueprint, 100000, shared_cache)
    oracle.deadline = deadline
    actions, prior = full_root_rows(view, oracle)
    solver = None
    try:
        solver = CombinedRangeSearch(game, position.public, position.reach, oracle,
            seed=_seed(design["seed"], position_id, 2), max_raises=2, max_nodes=2147483647,
            average_delay=16, deadline=deadline, future_initialization="uniform",
            threads=threads, batch_size=48, max_memory_bytes=16*1024**3, shared_cache=shared_cache)
        snapshots, solve_records = collect_snapshots(solver, design["sweep_budgets"],
            deadline=deadline, actions=actions, emit=emit,
            valid=~np.isin(HAND_ARRAY, view.board_cards).any(axis=1))
    finally:
        if solver is not None:
            solver.close()
        # Root snapshots are copies: release all native/profile storage before
        # held-out play, which cannot read the learned future strategies.
        solver = None
        shared_cache.clear()
    rollout_oracle = ParallelBlueprintOracle(blueprint, 100000, {})
    rollout_oracle.deadline = deadline
    panel = evaluate_root_actions(game, view, position.reach, rollout_oracle,
        samples=design["samples"], seed=_seed(design["seed"], position_id, 3), deadline=deadline)
    if panel.actions != actions:
        raise ValueError("Scoring and blueprint action spaces differ")
    rows = score_factorial(panel, prior, snapshots, solve_records,
                           position_id=position_id, mixtures=design["mixtures"])
    action_values = [dict(action=action, action_name=view.action_menu[action],
        mean_bb=float(panel.values_bb[:, column].mean()),
        mc_standard_error_bb=float(panel.values_bb[:, column].std(ddof=1)/math.sqrt(design["samples"])))
        for column, action in enumerate(actions)]
    return rows, dict(rollouts=panel.metadata, snapshots=solve_records,
                     forced_root_action_values=action_values,
                     blueprint_root_sha256=_hash_array(prior))


def _worker(worker_id, checkpoint, tasks, messages, cpus, threads, design):
    try:
        if hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, cpus)
            if set(os.sched_getaffinity(0)) != set(cpus):
                raise RuntimeError("CPU affinity was not applied")
        import torch
        from .checkpointing import LoadedHUNLPolicy
        from .game import load_hunl_game
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        game = load_hunl_game()
        blueprint = LoadedHUNLPolicy(game, checkpoint)
        messages.put((worker_id, "ready", dict(cpu_affinity=cpus)))
        while True:
            task = tasks.get()
            if task is None:
                break
            position_id, deadline = task
            started = time.monotonic()
            record = dict(position_id=position_id, status="STARTED", worker_id=worker_id)
            messages.put((worker_id, "position", dict(record)))
            try:
                position = sample_turn_position(game, blueprint, position_id=position_id,
                    seed=design["seed"], deadline=deadline)
                record.update(status="SOLVING", metadata=position.metadata)
                messages.put((worker_id, "position", deepcopy(record)))
                def checkpoint_update(value):
                    record.setdefault("completed_checkpoints", {})[str(value["sweep_budget"])] = value
                    messages.put((worker_id, "progress", dict(position_id=position_id, **value)))
                rows, diagnostics = evaluate_position(game, blueprint, position,
                    position_id=position_id, design=design, threads=threads, deadline=deadline,
                    emit=checkpoint_update)
                # Publish the whole factorial in one ordered event. No partial
                # position can enter the paired summary during a hard shutdown.
                messages.put((worker_id, "measurements", rows))
                record.update(status="COMPLETE", diagnostics=diagnostics)
            except (PositionIncomplete, SweepWeightRolloutExpired, SearchBudgetExpired, RangeSearchLimit) as exc:
                record.update(status="INCOMPLETE", reason=f"{type(exc).__name__}: {exc}")
            except Exception as exc:
                record.update(status="FAILED", reason=f"{type(exc).__name__}: {exc}")
            record["elapsed_seconds"] = time.monotonic()-started
            messages.put((worker_id, "finished", record))
    except BaseException as exc:
        messages.put((worker_id, "fatal", dict(error=f"{type(exc).__name__}: {exc}")))


def _verification_worker(connection):
    try:
        from .combined_range_search import verify_backend
        connection.send(dict(verify_backend()))
    except BaseException as exc:
        connection.send(dict(status="FAILED", error=f"{type(exc).__name__}: {exc}"))
    finally:
        connection.close()


def _stop(processes):
    """Bounded joins, then terminate/kill; never falsely assert shutdown."""
    for process in processes:
        process.join(timeout=2.)
    for process in processes:
        if process.is_alive():
            process.terminate()
    for process in processes:
        process.join(timeout=5.)
        if process.is_alive():
            process.kill()
            process.join(timeout=5.)
    return all(not process.is_alive() for process in processes)


def verify_native(context, *, deadline):
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_verification_worker, args=(child,))
    process.start()
    child.close()
    try:
        if not parent.poll(max(0., deadline-time.monotonic())):
            return dict(status="FAILED", error="Native verification deadline elapsed")
        return parent.recv()
    finally:
        parent.close()
        if not _stop([process]):
            raise RuntimeError("Native verification worker did not stop")


def worker_cpu_sets(workers, threads):
    if sys.platform == "linux":
        from .combined_affinity import allocate_cpu_sets
        return allocate_cpu_sets(workers, threads)
    # Non-Linux execution is for local validation, not the pinned Batch job.
    cpus = list(range(os.cpu_count() or 1))
    if len(cpus) < workers*threads:
        raise ValueError("Allocation has fewer CPUs than the requested native teams")
    return [cpus[i*threads:(i+1)*threads] for i in range(workers)]


def run_experiment(checkpoint_path, output, *, workers=2, threads=12, max_seconds=43200,
                   source_metadata=None, design=None):
    """Run the bounded, immutable factorial, with explicit failure completeness."""
    from .checkpointing import sha256_file
    checkpoint_path, output = Path(checkpoint_path).resolve(), Path(output)
    if (type(workers) is not int or workers < 1 or type(threads) is not int or not 1 <= threads <= 16
            or not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("Invalid worker or time allocation")
    actual_hash = sha256_file(checkpoint_path)
    if actual_hash != benchmark_profile(368)["policy_sha256"]:
        raise ValueError("Diagnostic requires the verified frozen P368 checkpoint")
    design = deepcopy(DIAGNOSTIC_DESIGN if design is None else design)
    for key in ("positions", "samples", "seed"):
        if type(design[key]) is not int or design[key] < (0 if key == "seed" else 1):
            raise ValueError("Invalid diagnostic design: " + key)
    if not math.isfinite(design["position_max_seconds"]) or design["position_max_seconds"] <= 0:
        raise ValueError("Invalid position time cap")
    if design["samples"] < 2:
        raise ValueError("At least two held-out deals are required")
    output.mkdir(parents=True, exist_ok=True)
    if any((output/name).exists() for name in ("experiment.json", "positions.json", "measurements.jsonl", "summary.json")):
        raise FileExistsError("Use a fresh analytical output directory")
    cpu_sets = worker_cpu_sets(workers, threads)
    started = time.monotonic()
    deadline = started + max_seconds
    design.update(experiment=EXPERIMENT, workers=workers, solver_threads=threads, max_seconds=max_seconds,
        policy_sha256=actual_hash, source_metadata=source_metadata,
        range_floor=0., deployment="fixed mixture at this root only; all future play is P368",
        root_selection="alternating actor; first eligible turn in independent P368 self-play",
        complete_work_required=True, production_decision_deadline_test=False,
        cpu_sets=cpu_sets, physical_core_affinity_required=sys.platform == "linux",
        created_utc=datetime.now(timezone.utc).isoformat())
    records = [dict(position_id=i, status="PENDING") for i in range(design["positions"])]
    rows, processes, queues = [], [], []
    status, error, stopped = "RUNNING", None, True
    context = mp.get_context("spawn")
    messages = context.Queue()
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"

    def persist():
        write_json(output/"experiment.json", dict(design, status=status,
            workers_stopped=stopped, elapsed_seconds=time.monotonic()-started, error=error))
        write_json(output/"positions.json", records)
        report = summarize(rows, records, design, status=status)
        report.update(workers_stopped=stopped, elapsed_seconds=time.monotonic()-started, error=error)
        write_json(output/"summary.json", report)
        temporary = output/"summary.md.tmp"
        temporary.write_text(render_summary(report))
        temporary.replace(output/"summary.md")
        return report

    persist()  # Validate the full design before starting paid/expensive work.
    try:
        verification = verify_native(context, deadline=min(deadline, time.monotonic()+600.))
        write_json(output/"backend_verification.json", verification)
        if verification.get("status") != "VERIFIED":
            raise RuntimeError("Native fixed-work and cancellation verification failed")
        active, ready, completed, pending_rows = {}, set(), set(), {}
        next_position = 0
        initialization_deadline = min(deadline, time.monotonic()+180.)
        for worker_id in range(workers):
            queue = context.Queue()
            queues.append(queue)
            process = context.Process(target=_worker, args=(worker_id, str(checkpoint_path), queue,
                messages, cpu_sets[worker_id], threads, design))
            process.start()
            processes.append(process)
        stopped = False
        last_persist = time.monotonic()
        with (output/"measurements.jsonl").open("x") as journal:
            while len(completed) < len(records) and time.monotonic() < deadline:
                try:
                    worker_id, event, value = messages.get(timeout=.25)
                except Empty:
                    worker_id, event, value = None, None, None
                if event == "ready":
                    if worker_id in ready:
                        raise RuntimeError("Duplicate worker initialization")
                    if value.get("cpu_affinity") != cpu_sets[worker_id]:
                        raise RuntimeError("Worker CPU allocation differs from the declared plan")
                    ready.add(worker_id)
                elif event == "fatal":
                    raise RuntimeError(value["error"])
                elif event == "position":
                    records[value["position_id"]] = value
                elif event == "progress":
                    records[value["position_id"]]["progress"] = value
                elif event == "measurements":
                    if any(row["position_id"] != active[worker_id][0] for row in value):
                        raise RuntimeError("Measurement does not match assigned position")
                    if worker_id in pending_rows:
                        raise RuntimeError("Duplicate factorial measurement batch")
                    pending_rows[worker_id] = value
                elif event == "finished":
                    position_id = value["position_id"]
                    if active.get(worker_id, (None,))[0] != position_id or position_id in completed:
                        raise RuntimeError("Unexpected or duplicate completed position")
                    batch = pending_rows.pop(worker_id, [])
                    expected = len(design["sweep_budgets"])*len(design["mixtures"])
                    if value["status"] == "COMPLETE" and len(batch) != expected:
                        raise RuntimeError("Completed position lacks its full factorial")
                    if value["status"] != "COMPLETE" and batch:
                        raise RuntimeError("Uncompleted position supplied completed measurements")
                    for row in batch:
                        rows.append(row)
                        journal.write(json.dumps(row, allow_nan=False)+"\n")
                    journal.flush()
                    records[position_id] = value
                    completed.add(position_id)
                    active.pop(worker_id)
                now = time.monotonic()
                if len(ready) < workers and now >= initialization_deadline:
                    raise TimeoutError("Diagnostic workers did not initialize within 180 seconds")
                for wid, process in enumerate(processes):
                    if process.exitcode is not None:
                        raise RuntimeError(f"Diagnostic worker {wid} exited unexpectedly: {process.exitcode}")
                for position_id, hard_deadline in active.values():
                    if now > hard_deadline+10.:
                        raise TimeoutError(f"Position {position_id} exceeded its cancellation grace period")
                for wid in sorted(ready):
                    if wid not in active and next_position < len(records):
                        stop_at = min(deadline, now+design["position_max_seconds"])
                        active[wid] = (next_position, stop_at)
                        queues[wid].put((next_position, stop_at))
                        next_position += 1
                if now-last_persist >= 10.:
                    persist()
                    last_persist = now
        status = ("FAILED" if any(r["status"] == "FAILED" for r in records) else
                  "COMPLETE" if all(r["status"] == "COMPLETE" for r in records) else "INCOMPLETE")
    except (KeyboardInterrupt, TimeoutError) as exc:
        status, error = "INCOMPLETE", f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        status, error = "FAILED", f"{type(exc).__name__}: {exc}"
    finally:
        for queue in queues:
            queue.put(None)
        stopped = _stop(processes)
        if not stopped:
            status, error = "FAILED", "Diagnostic worker shutdown not confirmed"
        messages.close()
        messages.cancel_join_thread()
        for queue in queues:
            queue.close()
            queue.cancel_join_thread()
        for record in records:
            if record["status"] in ("PENDING", "STARTED", "SOLVING"):
                record.update(status="INCOMPLETE", reason="Diagnostic stopped before a complete factorial was returned")
        report = persist()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--max-seconds", type=float, default=43200.)
    args = parser.parse_args(argv)
    report = run_experiment(args.checkpoint, args.output, workers=args.workers,
                            threads=args.threads, max_seconds=args.max_seconds)
    if report["status"] != "COMPLETE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
