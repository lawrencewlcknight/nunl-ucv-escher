"""Fixed duplicate-deal comparison of flop-round and parallel search.

Every scheduled hand belongs to the fixed main study. A completed two-hand pair
is the statistical observation; incomplete time-censored results are descriptive.
Each worker plays one match with 12 cooperating native solver threads,
while its Torch and BLAS pools remain single-threaded.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import resource
import signal
import sys
import time

import numpy as np

from .evaluation_stats import estimate
from .search_evaluate import _sample_action, _write_json

ARMS = ("flop", "parallel")
DECISION_SECONDS = 60.
HARD_DECISION_SECONDS = 75.
DEFAULT_PILOT_GROUPS = 0
DEFAULT_MAIN_GROUPS = 500
DEFAULT_SEED = 20261218
COMMON_ITERATION_CEILING = 1048576
HISTORICAL_ITERATION_CEILING = 65536
INFERENCE_CAVEAT = (
    "Exploratory engineering comparison, not a powered confirmatory trial. Positive bb/100 "
    "means flop-round search beats the existing parallel search control. The independent observation "
    "averages two seat-swapped hands sharing one deal. Every scheduled hand belongs to "
    "the main study, and every completed duplicate pair enters inference. The "
    "fixed main target never changes based on score, variance or throughput. A time-limited "
    "incomplete sample may preferentially contain shorter hands; its interval is descriptive."
)


class DecisionHardLimit(RuntimeError):
    """A decision crossed the independent safety guard; do not play its action."""


@contextmanager
def decision_guard(seconds=HARD_DECISION_SECONDS):
    if not hasattr(signal, "setitimer"):
        raise RuntimeError("Unix decision timers are required")
    previous = signal.getsignal(signal.SIGALRM)
    def expired(signum, frame):
        raise DecisionHardLimit("Decision exceeded 75-second hard guard")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def default_configurations():
    from .parallel_search import ParallelSearchConfig
    from .flop_search import FlopSearchConfig
    common = dict(seed=DEFAULT_SEED, max_decision_seconds=DECISION_SECONDS,
        solver_threads=12, batch_size=1, max_memory_bytes=16 * 1024**3,
        late_iterations=COMMON_ITERATION_CEILING, late_max_nodes=2147483647)
    return json.loads(json.dumps(dict(
        flop=asdict(FlopSearchConfig(**common)),
        parallel=asdict(ParallelSearchConfig(**common)))))


def search_factory(arm, game, blueprint, config, seed):
    if arm == "flop":
        from .flop_search import FlopSearchConfig, FlopSearchPolicy
        return FlopSearchPolicy(game, blueprint, FlopSearchConfig(**dict(config, seed=seed)))
    if arm == "parallel":
        from .parallel_search import ParallelSearchConfig, ParallelSearchPolicy
        return ParallelSearchPolicy(game, blueprint, ParallelSearchConfig(**dict(config, seed=seed)))
    raise ValueError("Unknown search arm")


def _native_policy(policy, view, deadline):
    """Both agents expose the same fixed menu; never round a native bet size."""
    probabilities = policy.action_probabilities_from_view(view, decision_deadline=deadline)
    native = {}
    for action, probability in probabilities.items():
        if (isinstance(action, bool) or not isinstance(action, (int, np.integer))
                or not 0 <= action < len(view.native_actions)):
            raise ValueError("Policy returned an invalid menu action")
        if not math.isfinite(probability) or probability < 0:
            raise ValueError("Policy returned invalid action probabilities")
        value = view.native_actions[action]
        if value is None:
            if probability:
                raise ValueError("Policy assigned mass to an illegal menu action")
            continue
        native[value] = native.get(value, 0.) + probability
    return native


def _is_gauge(key):
    return "peak" in key or ("_backend_" in key and "bytes" in key)


def _merge_diagnostics(target, source):
    """Counters sum, whereas the backend's per-policy memory maxima do not."""
    for key, value in source.items():
        if isinstance(value, dict):
            _merge_diagnostics(target.setdefault(key, {}), value)
        elif isinstance(value, (int, float, np.integer, np.floating)):
            if not math.isfinite(value):
                raise ValueError("Non-finite search diagnostic")
            if _is_gauge(key):
                target[key] = max(target.get(key, 0), value)
            else:
                target[key] = target.get(key, 0) + value


def _diagnostic_delta(before, after):
    """Per-decision counters; memory high-water gauges are never differenced."""
    result = {}
    for key, value in after.items():
        if isinstance(value, dict):
            result[key] = _diagnostic_delta(before.get(key, {}), value)
        elif isinstance(value, (int, float, np.integer, np.floating)):
            result[key] = value if _is_gauge(key) else value - before.get(key, 0)
    return result


def _process_peak_bytes():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def duplicate_group(game, blueprint, configurations, *, seed, phase, group_id,
                    deadline=math.inf, factory=search_factory, clock=time.monotonic,
                    progress=None, guard=decision_guard):
    """Policies receive private DecisionViews, never the underlying dealt state."""
    if phase != "main" or seed < 0 or group_id < 0:
        raise ValueError("Invalid evaluation stream identity")
    streams = np.random.SeedSequence([seed, int(phase == "main"), group_id]).spawn(7)
    deck = np.random.default_rng(streams[0]).permutation(52)[:9]
    order = (0, 1) if group_id % 2 == 0 else (1, 0)
    row = dict(group_id=group_id, phase=phase, complete=False, legs_bb=[], flop_seats=[],
        execution_order=list(order), diagnostics={arm: {} for arm in ARMS},
        decision_seconds={arm: [] for arm in ARMS}, decision_streets={arm: [] for arm in ARMS},
        decision_solver_diagnostics={arm: [] for arm in ARMS},
        decision_cpu_seconds={arm: [] for arm in ARMS}, worker_peak_rss_bytes=_process_peak_bytes())
    for seat in order:
        if clock() >= deadline:
            return row
        policies, dealt = {}, 0
        committed_counts = deepcopy(row["diagnostics"])
        def publish():
            row["diagnostics"] = deepcopy(committed_counts)
            for arm, policy in policies.items():
                _merge_diagnostics(row["diagnostics"][arm], policy.diagnostics())
            row["worker_peak_rss_bytes"] = _process_peak_bytes()
            if progress:
                progress(deepcopy(row))
        try:
            for arm_index, arm in enumerate(ARMS):
                policy_seed = int(streams[1 + 2 * arm_index + seat].generate_state(1, dtype=np.uint64)[0])
                policies[arm] = factory(arm, game, blueprint, configurations[arm], policy_seed)
                policies[arm].reset_hand()
            # Common action uniforms by seat, independent of deals and search.
            action_rngs = [np.random.default_rng(streams[5 + actor]) for actor in (0, 1)]
            state = game.new_initial_state()
            for _ in range(game.max_game_length() + 16):
                if state.is_terminal():
                    break
                if clock() >= deadline:
                    row["partial_leg"] = dict(candidate_seat=seat, dealt_cards=dealt)
                    return row
                if state.is_chance_node():
                    if dealt >= len(deck):
                        raise RuntimeError("Engine requested more than nine deal cards")
                    state.apply_action(int(deck[dealt]))
                    dealt += 1
                    continue
                actor = state.current_player()
                arm = "flop" if actor == seat else "parallel"
                started = clock()
                cpu_started = time.process_time()
                diagnostics_before = deepcopy(policies[arm].diagnostics())
                view = state.decision_view()
                row["active_decision"] = dict(arm=arm, started_monotonic=started,
                    hard_deadline_monotonic=started + HARD_DECISION_SECONDS, street=view.street)
                publish()
                try:
                    with guard(max(1e-9, HARD_DECISION_SECONDS - (clock() - started))):
                        probabilities = _native_policy(policies[arm], view,
                            min(deadline, started + DECISION_SECONDS))
                finally:
                    elapsed = clock() - started
                    row["decision_seconds"][arm].append(elapsed)
                    row["decision_cpu_seconds"][arm].append(time.process_time() - cpu_started)
                    row["decision_streets"][arm].append(view.street)
                    row["decision_solver_diagnostics"][arm].append(
                        _diagnostic_delta(diagnostics_before, policies[arm].diagnostics()))
                    row.pop("active_decision", None)
                if elapsed >= HARD_DECISION_SECONDS:
                    raise DecisionHardLimit(f"{arm} measured decision took {elapsed:.6f}s")
                if clock() >= deadline:
                    row["partial_leg"] = dict(candidate_seat=seat, dealt_cards=dealt)
                    return row
                for native, weight in probabilities.items():
                    if isinstance(native, bool) or not isinstance(native, (int, np.integer)):
                        raise ValueError("Native action IDs must be integers")
                    if weight:
                        state.clone().apply_native_action(int(native))
                action = _sample_action(probabilities, sorted(probabilities), action_rngs[actor])
                state.apply_native_action(action)
                publish()
            if not state.is_terminal():
                raise RuntimeError("Evaluation hand exceeded engine bound")
            returns = state.returns()
            if len(returns) != 2 or not np.isfinite(returns).all() or abs(sum(returns)) > 1e-8:
                raise RuntimeError("Invalid or non-zero-sum settlement")
            row["legs_bb"].append(float(returns[seat]) / 100)
            row["flop_seats"].append(seat)
        except Exception as exc:
            row.update(error=f"{type(exc).__name__}: {exc}",
                       partial_leg=dict(candidate_seat=seat, dealt_cards=dealt))
            return row
        finally:
            publish()
            for policy in policies.values():
                close = getattr(policy, "close", None)
                if close is not None:
                    close()
    row.update(complete=True, mean_bb=float(np.mean(row["legs_bb"])))
    return row


def timing(values):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Decision timings must be finite and nonnegative")
    return dict(count=len(values),
        mean_seconds=float(values.mean()) if len(values) else None,
        median_seconds=float(np.median(values)) if len(values) else None,
        min_seconds=float(values.min()) if len(values) else None,
        max_seconds=float(values.max()) if len(values) else None,
        p95_seconds=float(np.quantile(values, .95)) if len(values) else None,
        p99_seconds=float(np.quantile(values, .99)) if len(values) else None,
        over_30_seconds=int((values > 30).sum()), over_60_seconds=int((values > 60).sum()),
        at_or_over_75_seconds=int((values >= 75).sum()))


def _diagnostics(rows):
    counts = {arm: {} for arm in ARMS}
    per_street_counts = {arm: {str(street): {} for street in range(4)} for arm in ARMS}
    aligned = {arm: [] for arm in ARMS}
    for row in rows:
        for arm in ARMS:
            _merge_diagnostics(counts[arm], row.get("diagnostics", {}).get(arm, {}))
            wall = row.get("decision_seconds", {}).get(arm, [])
            streets = row.get("decision_streets", {}).get(arm, [])
            cpu = row.get("decision_cpu_seconds", {}).get(arm, [])
            solver = row.get("decision_solver_diagnostics", {}).get(arm, [])
            if (len(wall) != len(streets)
                    or (arm in row.get("decision_cpu_seconds", {}) and len(cpu) != len(wall))
                    or (arm in row.get("decision_solver_diagnostics", {}) and len(solver) != len(wall))):
                raise ValueError("Decision wall/CPU/street/solver records must be aligned")
            if any(street not in range(4) for street in streets):
                raise ValueError("Invalid decision street")
            if cpu:
                timing(cpu)  # Validate before summing or reporting CPU/wall ratios.
                aligned[arm].extend(zip(wall, cpu, streets))
            for street, diagnostics in zip(streets, solver):
                _merge_diagnostics(per_street_counts[arm][str(street)], diagnostics)

    def usage(values):
        wall = sum(record[0] for record in values)
        cpu = sum(record[1] for record in values)
        return dict(decisions=len(values), wall_seconds=wall, cpu_seconds=cpu,
            mean_effective_cores_cpu_over_wall=cpu / wall if wall > 0 else None)

    def throughput(arm, diagnostics):
        seconds = diagnostics.get("parallel_solve_seconds", 0.)
        iterations = diagnostics.get("late_completed_iterations", 0)
        samples = diagnostics.get("parallel_public_samples", 0)
        cards = diagnostics.get("parallel_public_card_evaluations", 0)
        return dict(completed_iterations=iterations, solver_wall_seconds=seconds,
            iterations_per_solver_second=iterations / seconds if seconds > 0 else None,
            public_samples=samples, public_card_evaluations=cards,
            public_cards_per_solver_second=cards / seconds if seconds > 0 else None,
            scope="completed solver rounds divided by measured solve wall time; not peak throughput")

    flop_records = [diagnostic for row in rows for street, diagnostic in zip(
        row.get("decision_streets", {}).get("flop", []),
        row.get("decision_solver_diagnostics", {}).get("flop", [])) if street == 1]
    def measured(key):
        values = [record[key] for record in flop_records if key in record]
        return dict(measured_decisions=len(values), missing_decisions=len(flop_records) - len(values),
            mean=float(np.mean(values)) if values else None,
            min=float(min(values)) if values else None, max=float(max(values)) if values else None)
    candidate = counts["flop"]
    attempted = candidate.get("flop_searched_decisions", 0) + candidate.get("flop_fallback_decisions", 0)
    mcse_count = candidate.get("flop_payoff_mcse_count", 0)
    flop_seconds = candidate.get("flop_compute_seconds", 0.)
    quality = dict(attempted_flop_decisions=attempted,
        accepted_flop_decisions=candidate.get("flop_searched_decisions", 0),
        fallback_flop_decisions=candidate.get("flop_fallback_decisions", 0),
        acceptance_fraction=candidate.get("flop_searched_decisions", 0) / attempted if attempted else None,
        reach_mass_coverage={label: measured("flop_" + label + "_coverage_sum")
            for label in ("root", "opponent_response", "continuation_0", "continuation_1")},
        actual_bucket_updates=measured("flop_actual_bucket_updates"),
        completed_batches=candidate.get("flop_completed_batches", 0),
        sampled_private_deals=candidate.get("flop_sampled_private_deals", 0),
        rollout_trajectories=candidate.get("flop_rollouts", 0),
        work_rates=dict(compute_seconds=flop_seconds,
            completed_batches_per_second=candidate.get("flop_completed_batches", 0) / flop_seconds if flop_seconds else None,
            sampled_private_deals_per_second=candidate.get("flop_sampled_private_deals", 0) / flop_seconds if flop_seconds else None,
            rollouts_per_second=candidate.get("flop_rollouts", 0) / flop_seconds if flop_seconds else None,
            scope="Whole flop computation, including tree construction, rollout generation, solver learning and row assembly."),
        payoff_mcse_bb=dict(measured_cells=mcse_count,
            mean=candidate.get("flop_payoff_mcse_sum", 0) / mcse_count if mcse_count else None,
            rms=math.sqrt(max(0., candidate.get("flop_payoff_mcse_squared_sum", 0) / mcse_count)) if mcse_count else None),
        interpretation="Coverage is supported reach mass, not convergence; MCSE describes the independently re-sampled diagnostic subset of continuation payoffs, not all live leaf values or overall policy uncertainty.")

    return dict(search_diagnostics=counts, flop_search_quality=quality,
        decision_cpu_seconds={arm: sum(v for r in rows for v in r.get("decision_cpu_seconds", {}).get(arm, []))
                              for arm in ARMS},
        decision_resource_usage={arm: usage(aligned[arm]) for arm in ARMS},
        decision_resource_usage_by_street={arm: {str(street): usage([
            record for record in aligned[arm] if record[2] == street])
            for street in range(4)} for arm in ARMS},
        cpu_measurement_scope="process CPU includes native solver threads; aligned decision CPU/wall is a mean, never peak utilization",
        worker_cpu_affinity={str(row["worker_id"]): row["worker_cpu_affinity"] for row in rows
                             if "worker_id" in row and "worker_cpu_affinity" in row},
        solver_throughput={arm: throughput(arm, counts[arm]) for arm in ARMS},
        solver_throughput_by_street={arm: {str(street): throughput(arm, per_street_counts[arm][str(street)])
            for street in range(4)} for arm in ARMS},
        peak_worker_rss_bytes=max((r.get("worker_peak_rss_bytes", 0) for r in rows), default=0),
        memory_scope="maximum process high-water RSS, including blueprint and allocator; backend gauges retain maxima",
        decision_timing={arm: timing([v for r in rows for v in r.get("decision_seconds", {}).get(arm, [])])
                         for arm in ARMS},
        decision_timing_by_street={arm: {str(street): timing([v for r in rows for v, s in zip(
            r.get("decision_seconds", {}).get(arm, []), r.get("decision_streets", {}).get(arm, [])) if s == street])
            for street in range(4)} for arm in ARMS})


def summarize(rows, *, complete, alpha=.05):
    if len({r["group_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate group IDs")
    if any(not r["complete"] or len(r["legs_bb"]) != 2 for r in rows):
        raise ValueError("Only complete duplicate groups enter inference")
    result = estimate([sum(r["legs_bb"]) / 2 for r in rows], alpha=alpha, complete=complete) if len(rows) >= 2 else None
    if result:
        result["confirmatory"] = False
        result["exploratory"] = True
    diagnostics = _diagnostics(rows)
    meaningful = (diagnostics["search_diagnostics"]["flop"].get("flop_searched_decisions", 0) > 0
                  and diagnostics["search_diagnostics"]["parallel"].get("searched_decisions", 0) > 0)
    if result and not meaningful:
        result["conclusion"] = "search_comparison_not_demonstrated"
    return dict(completed_groups=len(rows), completed_hands=2 * len(rows), result=result,
        **diagnostics, comparison_meaningful=meaningful, alpha=alpha, inference_caveat=INFERENCE_CAVEAT,
        inference_label="EXPLORATORY_FIXED_SAMPLE" if complete else "DESCRIPTIVE_INCOMPLETE",
        search_coverage_caveat=None if meaningful else "Candidate never applied flop search or control never applied late search in this sample.")


def _initialize(checkpoint, configurations):
    # Set in the parent before spawning too, so NumPy's import cannot create a
    # BLAS pool underneath each match's cooperating native solver threads.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    from .checkpointing import LoadedHUNLPolicy, load_checkpoint_payload
    from .game import load_hunl_game
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    payload = load_checkpoint_payload(checkpoint)
    game = load_hunl_game(payload["game"]["action_menu"])
    from .parallel_range_search import warmup_compiled as warmup_parallel
    from .flop_solver import warmup_compiled as warmup_flop
    warmup_parallel()
    warmup_flop()
    return game, LoadedHUNLPolicy(game, checkpoint)


def _worker_loop(worker_id, tasks, messages, checkpoint, configurations):
    try:
        affinity = _configure_worker_affinity(worker_id, configurations)
        game, blueprint = _initialize(checkpoint, configurations)
        def emit(event, row):
            row.update(worker_id=worker_id, worker_cpu_affinity=affinity)
            messages.put((worker_id, event, row))
        messages.put((worker_id, "ready", None))
        while True:
            task = tasks.get()
            if task is None:
                return
            seed, phase, group_id, deadline = task
            result = duplicate_group(game, blueprint, configurations, seed=seed,
                phase=phase, group_id=group_id, deadline=deadline,
                progress=lambda row: emit("progress", row))
            emit("result", result)
    except BaseException as exc:
        messages.put((worker_id, "error", f"{type(exc).__name__}: {exc}"))


def _configure_worker_affinity(worker_id, configurations):
    """Partition Linux match workers onto disjoint logical CPU sets."""
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        return None
    available = sorted(os.sched_getaffinity(0))
    threads = configurations["parallel"]["solver_threads"]
    selected = available[worker_id * threads:(worker_id + 1) * threads]
    if len(selected) != threads:
        raise RuntimeError("Insufficient CPU affinity for disjoint native match worker allocations")
    os.sched_setaffinity(0, selected)
    if sorted(os.sched_getaffinity(0)) != selected:
        raise RuntimeError("Native match worker CPU affinity was not applied")
    return selected


class HeadToHeadRunner:
    """Dedicated spawn workers; no automatic worker replacement or pair retries."""
    def __init__(self, checkpoint, configurations, workers, seed, threads=12, *, worker_target=_worker_loop):
        context = mp.get_context("spawn")
        self.progress = context.Queue()
        self.queues, self.processes, self.available = {}, {}, set()
        self.workers, self.seed, self.callback, self.closed = workers, seed, None, False
        names = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        old = {name: os.environ.get(name) for name in names}
        try:
            for name in names:
                os.environ[name] = "1"
            for worker_id in range(workers):
                queue = context.Queue()
                process = context.Process(target=worker_target,
                    args=(worker_id, queue, self.progress, str(checkpoint), configurations))
                self.queues[worker_id], self.processes[worker_id] = queue, process
                process.start()
        except BaseException:
            self.close()
            raise
        finally:
            for name, value in old.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

    def collect(self, phase, count, deadline, *, group_start=0):
        if phase != "main":
            raise ValueError("Only main-study pairs are supported")
        _validate_group_start(group_start)
        if type(count) is not int or count < 1:
            raise ValueError("Pair count must be a positive integer")
        started = time.monotonic()
        group_stop = group_start + count
        rows, pending, latest, next_id, error = [], {}, {}, group_start, None
        while (next_id < group_stop or pending) and time.monotonic() < deadline:
            while True:
                try:
                    worker_id, event, value = self.progress.get_nowait()
                except Empty:
                    break
                if event == "ready":
                    self.available.add(worker_id)
                elif event == "error":
                    error = f"Worker {worker_id}: {value}"
                elif worker_id in pending and value["phase"] == phase and value["group_id"] == pending[worker_id]:
                    latest[value["group_id"]] = value
                    if self.callback:
                        self.callback("group_complete" if event == "result" and value["complete"] else "leg_progress", value)
                    if event == "result":
                        if value["complete"]:
                            rows.append(value)
                            latest.pop(value["group_id"], None)
                            pending.pop(worker_id)
                            self.available.add(worker_id)
                        else:
                            error = value.get("error")
                            # Even a clean wall-limit return ends this phase.
                            return self._finish_collection(rows, pending, latest, phase, started, error, stop=True)
            if error:
                break
            for worker_id, process in self.processes.items():
                if process.exitcode is not None:
                    error = f"Worker {worker_id} exited unexpectedly with code {process.exitcode}; no retry"
                    break
            if error:
                break
            now = time.monotonic()
            for row in latest.values():
                active = row.get("active_decision")
                if active and now >= active["hard_deadline_monotonic"]:
                    error = f"DecisionHardLimit: worker group {row['group_id']} exceeded 75 seconds"
                    row.update(error=error, censored_decision=dict(active,
                        observed_seconds=now - active["started_monotonic"]))
                    break
            if error:
                break
            while self.available and next_id < group_stop and time.monotonic() < deadline:
                worker_id = min(self.available)
                self.available.remove(worker_id)
                pending[worker_id] = next_id
                self.queues[worker_id].put((self.seed, phase, next_id, deadline))
                next_id += 1
            if next_id < group_stop or pending:
                time.sleep(min(.01, max(0, deadline - time.monotonic())))
        return self._finish_collection(rows, pending, latest, phase, started, error,
            stop=bool(error or pending or next_id < group_stop))

    def _finish_collection(self, rows, pending, latest, phase, started, error, *, stop):
        partial = [latest.get(group_id, dict(group_id=group_id, phase=phase, complete=False,
            legs_bb=[], progress_unavailable=True)) for group_id in sorted(pending.values())]
        if stop:
            try:
                self.close()
            except Exception as exc:
                error = "; ".join(filter(None, [error, f"Worker shutdown failed: {exc}"]))
        return dict(rows=sorted(rows, key=lambda r: r["group_id"]), partial=partial,
                    seconds=time.monotonic() - started, error=error)

    @property
    def workers_stopped(self):
        return all(process.pid is None or not process.is_alive() for process in self.processes.values())

    def close(self):
        if self.closed:
            return
        failures = []
        for process in self.processes.values():
            try:
                if process.pid is not None and process.is_alive():
                    process.terminate()
            except Exception as exc:
                failures.append(str(exc))
        for process in self.processes.values():
            try:
                if process.pid is not None:
                    process.join(timeout=2)
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=2)
            except Exception as exc:
                failures.append(str(exc))
        if not self.workers_stopped:
            raise RuntimeError("Native match workers remain alive after terminate/kill: " + "; ".join(failures))
        self.closed = True
        for queue in list(self.queues.values()) + [self.progress]:
            queue.close()
            queue.cancel_join_thread()


def _runner_workers_stopped(runner):
    if hasattr(runner, "workers_stopped"):
        return bool(runner.workers_stopped)
    # Test/in-process runners may own no native processes.
    processes = getattr(runner, "processes", None)
    if processes is not None:
        return all(process.pid is None or not process.is_alive() for process in processes.values())
    return bool(getattr(runner, "closed", False))


def _save_collection(output, phase, collection, *, complete=False, alpha=.05):
    with (output / f"{phase}.jsonl").open("x") as handle:
        for row in collection["rows"] + collection.get("partial", []):
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    summary = summarize(collection["rows"], complete=complete, alpha=alpha)
    summary.update(seconds=collection["seconds"], partial_groups=collection.get("partial", []),
        error=collection.get("error"), attempts=_diagnostics(collection["rows"] + collection.get("partial", [])),
        attempt_diagnostics_scope="complete and incomplete pairs; censored native calls have only their last available diagnostics")
    _write_json(output / f"{phase}.json", summary)
    return summary


def _validate_group_start(group_start):
    if type(group_start) is not int or group_start < 0:
        raise ValueError("group_start must be a nonnegative integer")


def _validate(workers, threads, seed, pilot_groups, main_groups, max_seconds, alpha, group_start=0):
    _validate_group_start(group_start)
    if type(pilot_groups) is not int or pilot_groups != 0:
        raise ValueError("This experiment has no pilot phase; all pairs belong to the main study")
    if any(type(v) is not int or v < 1 for v in (workers, threads, main_groups)):
        raise ValueError("Worker, thread and fixed pair counts must be positive integers")
    if type(seed) is not int or seed < 0 or main_groups < 2:
        raise ValueError("Nonnegative seed and at least two main pairs required")
    if not math.isfinite(max_seconds) or max_seconds <= 0 or not 0 < alpha < 1:
        raise ValueError("Invalid evaluation time or confidence level")


def evaluate_with_runner(runner, output, *, identity, configurations, workers=2, threads=12,
                         seed=DEFAULT_SEED, pilot_groups=DEFAULT_PILOT_GROUPS,
                         main_groups=DEFAULT_MAIN_GROUPS, max_seconds=18 * 3600,
                         alpha=.05, source_metadata=None, group_start=0, clock=time.monotonic,
                         _budget_started_at=None):
    from .advanced_search import DEADLINE_FINALIZATION_REVISION
    _validate(workers, threads, seed, pilot_groups, main_groups, max_seconds, alpha, group_start)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("design.json", "report.json", "pilot.jsonl", "main.jsonl")):
        raise FileExistsError("Evaluation analysis already exists; no automatic resume or retry")
    started = clock() if _budget_started_at is None else _budget_started_at
    rows = []
    deadline = started + max_seconds
    plan = dict(planned_groups=main_groups, planned_hands=2 * main_groups, exploratory=True,
        all_hands_main=True,
        sample_adaptation=False, stopping_rule="fixed main target or remaining wall budget; no score-dependent stopping")
    if group_start:
        plan.update(group_start=group_start, group_stop_exclusive=group_start + main_groups)
    ceiling = configurations.get("parallel", {}).get("late_iterations", COMMON_ITERATION_CEILING)
    budget = dict(decision_seconds=DECISION_SECONDS, hard_guard_seconds=HARD_DECISION_SECONDS,
        common_iteration_ceiling=ceiling, historical_parallel_iteration_ceiling=HISTORICAL_ITERATION_CEILING,
        common_ceiling_adjustment="Both arms use the same raised late iteration ceiling so the 60-second allowance determines their work.",
        comparison_scope="candidate searches flop; both arms use the same compiled turn/river implementation and common budgets",
        historical_results_pooled=False, historical_seed=20261216, study_seed=seed)
    design = dict(experiment="hunl_p368_flop_rollout_search_fresh_1000_v1", identity=identity,
        source_metadata=source_metadata, configurations=configurations, workers=workers,
        native_threads_per_worker=threads, torch_threads_per_worker=1, blas_threads_per_worker=1,
        compute_caveat="Matched per-decision limits and CPU allocations; candidate also searches the flop, so total compute per hand is not matched.",
        linux_worker_affinity="disjoint logical CPU sets, one per match, verified before initialization",
        seed=seed, alpha=alpha, max_seconds=max_seconds, plan=plan,
        primary="flop_vs_parallel_direct_bb100", earlier_streets="same frozen P368 preflop; candidate searches flop",
        candidate="bilateral_flop_rollout_search", control="existing_parallel_search",
        budget=budget, historical_results_pooled=False,
        shared_deadline_finalization_revision=DEADLINE_FINALIZATION_REVISION,
        observation="independent_two_hand_duplicate_deal_group",
        decision_limit_seconds=DECISION_SECONDS, hard_guard_seconds=HARD_DECISION_SECONDS,
        native_actions="exact fixed-menu engine bet amounts", inference_caveat=INFERENCE_CAVEAT)
    _write_json(output / "design.json", design)
    _write_json(output / "plan.json", plan)
    def progress(event, row):
        value = dict(event=event, elapsed_seconds=clock() - started, **row)
        _write_json(output / "progress.json", value)
        with (output / "progress.jsonl").open("a") as handle:
            handle.write(json.dumps(value, allow_nan=False) + "\n")
    runner.callback = progress
    report = dict(status="INCOMPLETE_TIME_LIMIT", plan=plan,
        identity=identity, source_metadata=source_metadata, configurations=configurations,
        budget=budget, historical_results_pooled=False, seed=seed,
        missing_groups=main_groups, partial_groups=[])
    try:
        main = (runner.collect("main", main_groups, deadline, group_start=group_start)
                if group_start else runner.collect("main", main_groups, deadline))
        rows = main["rows"]
        try:
            runner.close()
        except Exception as exc:
            main["error"] = "; ".join(filter(None, [main.get("error"), f"Worker shutdown failed: {exc}"]))
        if not _runner_workers_stopped(runner):
            main["error"] = "; ".join(filter(None, [main.get("error"), "Worker shutdown could not be verified"]))
        report.update(missing_groups=main_groups - len(rows), partial_groups=main.get("partial", []),
            status="EVALUATION_ERROR" if main.get("error") else
                "COMPLETE" if len(rows) == main_groups else "INCOMPLETE_TIME_LIMIT")
        if main.get("error"):
            report["error"] = main["error"]
        report["main"] = _save_collection(output, "main", main,
            complete=report["status"] == "COMPLETE", alpha=alpha)
    except Exception as exc:
        report.update(status="EVALUATION_ERROR", error=f"{type(exc).__name__}: {exc}")
    finally:
        try:
            runner.close()
        except Exception as exc:
            report.update(status="EVALUATION_ERROR", error="; ".join(filter(None, [report.get("error"),
                f"Worker shutdown failed: {type(exc).__name__}: {exc}"])))
        stopped = _runner_workers_stopped(runner)
        if not stopped:
            report.update(status="EVALUATION_ERROR", error="; ".join(filter(None, [report.get("error"),
                "Worker shutdown could not be verified; native workers remain active"])))
        report.update(summarize(rows, complete=report["status"] == "COMPLETE", alpha=alpha))
        report.update(elapsed_seconds=clock() - started, max_seconds=max_seconds,
            workers_stopped=stopped, exploratory=True,
            attempt_diagnostics=report.get("main", {}).get("attempts", _diagnostics([])))
        if group_start:
            report.update(group_start=group_start, group_stop_exclusive=group_start + main_groups,
                missing_group_ids=sorted(set(range(group_start, group_start + main_groups))
                                         - {row["group_id"] for row in rows}))
        _write_json(output / "report.json", report)
    return report


def run_evaluation(checkpoint, output, *, configurations=None, workers=2, threads=12,
                   group_start=0, **kwargs):
    # Hashing, imports and synchronous process startup consume the same cloud
    # allowance; a fresh timer hereafter would silently consume publication time.
    budget_started_at = kwargs.get("clock", time.monotonic)()
    from .parallel_search import ParallelSearchConfig
    from .flop_search import FlopSearchConfig
    from .checkpointing import sha256_file
    seed = kwargs.get("seed", DEFAULT_SEED)
    _validate(workers, threads, seed,
        kwargs.get("pilot_groups", DEFAULT_PILOT_GROUPS), kwargs.get("main_groups", DEFAULT_MAIN_GROUPS),
        kwargs.get("max_seconds", 18 * 3600), kwargs.get("alpha", .05), group_start)
    configurations = default_configurations() if configurations is None else configurations
    if set(configurations) != set(ARMS):
        raise ValueError("Flop candidate and parallel control configurations are required")
    configurations = json.loads(json.dumps(dict(
        flop=asdict(FlopSearchConfig(**dict(configurations["flop"], seed=seed))),
        parallel=asdict(ParallelSearchConfig(**dict(configurations["parallel"], seed=seed))))))
    shared_keys = configurations["flop"].keys() & configurations["parallel"].keys()
    if any(configurations["flop"][key] != configurations["parallel"][key] for key in shared_keys):
        raise ValueError("Both arms require identical shared late-search and compute configurations")
    if any(configurations[arm]["solver_threads"] != threads for arm in ARMS):
        raise ValueError("Native threads must equal the per-worker compute allocation")
    if any(configurations[arm]["max_decision_seconds"] != DECISION_SECONDS for arm in ARMS):
        raise ValueError("Both arms require the same 60-second decision allowance")
    if any(configurations[arm]["batch_size"] != 1 or configurations[arm]["early_search_enabled"] for arm in ARMS):
        raise ValueError("Both arms require batch_size=1; inherited early-search switch stays disabled because candidate uses its separate flop engine")
    identity = dict(checkpoint_sha256=sha256_file(checkpoint), frozen=True)
    runner = HeadToHeadRunner(checkpoint, configurations, workers, kwargs.get("seed", DEFAULT_SEED), threads)
    try:
        return evaluate_with_runner(runner, output, identity=identity, configurations=configurations,
                                    workers=workers, threads=threads, group_start=group_start,
                                    _budget_started_at=budget_started_at, **kwargs)
    finally:
        runner.close()
