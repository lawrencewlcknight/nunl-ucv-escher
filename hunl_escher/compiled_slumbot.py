"""Three independent compiled-search processes with one private, serialized Slumbot wire.

The coordinator owns all sessions, hand reservations, HTTP calls and journals.
Search processes receive public DecisionViews only. A failed or timed-out hand
is never replaced. The historical serial benchmark remains independently usable.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from .compiled_slumbot_policy import CompiledSearchAgent
from .compiled_slumbot_config import (EXPERIMENT, WORKERS, TOTAL_HANDS, ACTION_SEED,
    DECISION_SOFT_LIMIT_SECONDS, DECISION_LIMIT_SECONDS, STARTUP_SECONDS,
    REQUEST_TIMEOUT_SECONDS, BENCHMARK_SECONDS, search_configuration,
    experiment_design, worker_targets, verify_tested_sources,
    MACHINE_VCPUS, CPU_AFFINITY_MODE)
from .api import APIError, JSONTransport, SlumbotClient
from .checkpointing import sha256_file
from .evaluation_stats import estimate
from .p128_benchmark import verified_candidate
from .play import Journal
from .remote import ProtocolError
from .train import write_json


def verify_compiled_backend():
    """No live request may precede provenance and numerical verification."""
    from .parallel_range_search import warmup_compiled, verify_backend
    sources = verify_tested_sources()
    compiled = warmup_compiled()
    numeric = verify_backend()
    if numeric.get("status") != "VERIFIED":
        raise ValueError("Compiled search numerical verification failed")
    return dict(status="VERIFIED", tested_sources=sources, compiled=compiled,
                numerical=numeric)


def pin_worker_affinity(index):
    """All three workers share the same 24 logical CPUs before native setup.

    Each worker retains its tested sixteen-thread native pool. Affinity limits
    the machine allocation, not the number of native solver threads.
    """
    if type(index) is not int or not 0 <= index < WORKERS:
        raise ValueError("Invalid compiled-search worker index")
    if not hasattr(os, "sched_getaffinity"):
        return None  # Offline macOS tests; the Linux Batch worker is pinned.
    available = sorted(os.sched_getaffinity(0))
    required = MACHINE_VCPUS
    if len(available) < required:
        raise RuntimeError(f"Compiled Slumbot requires at least {required} available logical CPUs")
    selected = available[:required]
    os.sched_setaffinity(0, selected)
    if set(os.sched_getaffinity(0)) != set(selected):
        raise RuntimeError("Unable to establish the worker CPU allocation")
    return selected


def is_gauge(key):
    return "peak" in key or "bytes" in key


def merge_diagnostics(target, source):
    for key, value in source.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Invalid numeric search diagnostic")
        target[key] = max(target.get(key, 0), value) if is_gauge(key) else target.get(key, 0) + value


def diagnostic_delta(current, baseline):
    return {key: value if is_gauge(key) else value - baseline.get(key, 0.)
            for key, value in current.items()}


def timing_by_street(records):
    return {name: timing_summary([row for row in records if row.get("street") == street])
            for street, name in enumerate(("preflop", "flop", "turn", "river"))}


def timing_summary(records):
    measured = [row for row in records if row.get("elapsed_seconds") is not None]
    samples = np.asarray([row["elapsed_seconds"] for row in measured], dtype=np.float64)
    count = len(samples)
    quantiles = np.quantile(samples, [.5, .95, .99]) if count else [None] * 3
    returned = sum(row["outcome"] == "returned" for row in measured)
    cpu_rows = [row for row in measured if row.get("cpu_seconds") is not None]
    cpu = np.asarray([row["cpu_seconds"] for row in cpu_rows], dtype=np.float64)
    if not np.isfinite(cpu).all() or np.any(cpu < 0):
        raise ValueError("Invalid decision CPU duration")
    cpu_wall = sum(row["elapsed_seconds"] for row in cpu_rows)
    iterations = sum(row.get("completed_solver_iterations", 0) for row in measured)
    solve_seconds = sum(row.get("solver_seconds", 0.) for row in measured)
    return dict(count=count, mean_seconds=float(samples.mean()) if count else None,
        median_seconds=float(quantiles[0]) if count else None,
        min_seconds=float(samples.min()) if count else None,
        max_seconds=float(samples.max()) if count else None,
        returned_count=returned, failed_count=count - returned,
        over_limit_count=sum(row["elapsed_seconds"] >= DECISION_LIMIT_SECONDS for row in measured),
        limit_seconds=DECISION_LIMIT_SECONDS,
        attempt_count=len(records), censored_count=len(records) - count,
        censored_watchdog_count=sum(row.get("censored", False) and row["outcome"] == "watchdog" for row in records),
        p95_seconds=float(quantiles[1]) if count else None,
        p99_seconds=float(quantiles[2]) if count else None,
        cpu_measurement_count=len(cpu_rows), cpu_seconds_total=float(cpu.sum()),
        cpu_seconds_mean=float(cpu.mean()) if len(cpu) else None,
        effective_cores=float(cpu.sum()) / cpu_wall if cpu_wall else None,
        completed_solver_iterations=iterations, solver_seconds=solve_seconds,
        solver_iterations_per_second=iterations / solve_seconds if solve_seconds else None,
        effective_cores_scope="sum of measured process CPU seconds / corresponding decision wall seconds; not peak threads")


def empty_decision_timing():
    return timing_summary([])


def _search_worker(connection, spec, identity, seed, deadline):
    """Persistent policy/beliefs for one session; no network access in workers."""
    agent = None
    try:
        affinity = pin_worker_affinity(seed - ACTION_SEED)
        source_verification = verify_tested_sources()
        from .parallel_range_search import warmup_compiled
        native_backend = warmup_compiled()
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        agent = CompiledSearchAgent(**spec, seed=seed, deadline=deadline,
            search_seconds=DECISION_SOFT_LIMIT_SECONDS,
            decision_limit_seconds=DECISION_LIMIT_SECONDS)
        if agent.checkpoint_hash != identity["policy_sha256"]:
            raise ValueError("Policy changed after verification")
        connection.send(dict(event="ready", policy_sha256=agent.checkpoint_hash,
                             action_menu=agent.action_menu, cpu_affinity=affinity,
                             cpu_affinity_mode=CPU_AFFINITY_MODE if affinity is not None else "unavailable_offline",
                             native_backend=native_backend, tested_source_verification=source_verification))
        while True:
            command = connection.recv()
            if command["cmd"] == "stop":
                break
            if command["cmd"] != "choose":
                raise ValueError("Unknown search command")
            decision_id = command["decision_id"]
            connection.send(dict(event="decision_started", decision_id=decision_id,
                                 started=time.monotonic()))
            records = []
            agent.on_decision = records.append
            action, status, error = None, "returned", None
            try:
                if command["reset"]:
                    agent.reset_hand()
                action = agent.choose(command["view"])
            except Exception as exc:
                error = type(exc).__name__
                status = ("INCOMPLETE_DECISION_TIME_LIMIT" if error == "DecisionTimeLimitExceeded"
                          else "INCOMPLETE_TIME_LIMIT" if isinstance(exc, TimeoutError)
                          else "EVALUATION_ERROR")
            connection.send(dict(event="decision_result", decision_id=decision_id,
                action=action, status=status, error_type=error,
                record=records[-1] if records else None, diagnostics=agent.diagnostics()))
            if status != "returned":
                break
    except EOFError:
        pass
    except BaseException as exc:
        try:
            connection.send(dict(event="worker_error", error_type=type(exc).__name__))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        try:
            if agent is not None and hasattr(agent, "close"):
                agent.close()
        finally:
            connection.close()


@dataclass
class Slot:
    index: int
    pipe: object
    process: object
    target: int
    client: object = None
    phase: str = "starting"
    completed: int = 0
    attempted: int = 0
    state: object = None
    ordinal: int | None = None
    action: int | None = None
    decision_id: int = 0
    decision_count: int = 0
    dispatched: float | None = None
    thinking_since: float | None = None
    hand_started: float | None = None
    diagnostics: dict = field(default_factory=dict)
    hand_baseline: dict = field(default_factory=dict)
    hand_times: list = field(default_factory=list)
    worker_metadata: dict = field(default_factory=dict)


def run_benchmark(experiment, output, *, max_seconds=BENCHMARK_SECONDS, workers=WORKERS,
                  smoke=False, transport=None, _worker_target=None):
    """Run a fixed global sample. Smoke hooks never connect to a live provider."""
    started = time.monotonic()
    if workers != WORKERS or not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("Use three workers and a finite positive time budget")
    deadline = started + max_seconds
    if smoke and transport is None:
        raise ValueError("Smoke requires an injected offline transport")
    if not smoke and (transport is not None or _worker_target is not None):
        raise ValueError("Injected worker/transport requires offline smoke mode")
    spec, identity = verified_candidate(experiment, policy_hours=368, smoke=smoke)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    total = 8 if smoke else TOTAL_HANDS
    targets = worker_targets(total)
    offsets = tuple(sum(targets[:index]) for index in range(workers))
    design = dict(experiment_design(), **identity, policy="P368", provider="slumbot",
        game_name="HUNL 200BB", smoke=smoke, max_seconds=max_seconds,
        primary_metric="raw_bb", fixed_sample=True, alpha=.05,
        interval_unit="independent fresh server hand; all three sessions pooled",
        implementation_sha256={name: sha256_file(Path(__file__).with_name(name)) for name in
            ("compiled_slumbot.py", "compiled_slumbot_config.py", "compiled_slumbot_policy.py",
             "parallel_search.py", "parallel_range_search.py", "parallel_kernel.cpp",
             "advanced_slumbot.py", "advanced_search.py", "range_search.py",
             "slumbot_search_policy.py", "modicum.py", "api.py", "remote.py", "play.py")})
    design.update(confirmation_hands=total, total_hand_cap=total, hands_per_worker=list(targets),
        diagnostic_gauge_scope="peak/bytes values are cumulative per-policy maxima; pooled gauges use max, never sum")
    write_json(output / "design.json", design)
    report = dict(design, status="STARTING", play_started=False, completed_pilot_hands=0,
        completed_confirmation_hands=0, fresh_hand_attempts=0, unresolved_hand_attempt=False,
        opponent_version_verified=False, scores={"pilot": [], "main": []},
        raw={"pilot": [], "main": []}, estimate=None, workers_stopped=False,
        search_diagnostics={}, completed_search_diagnostics={},
        decision_timing=empty_decision_timing(), completed_decision_timing=empty_decision_timing())
    write_json(output / "report.json", report)
    journals = {name: Journal(output / (name + ".jsonl")) for name in
                ("hands", "hand_results", "decision_times")}
    slots, decisions, completed_times, settled = [], [], [], {}
    completed_diagnostics = Counter()
    executor = None
    in_flight = None
    cursor = 0

    def save():
        values = [settled[key] for key in sorted(settled)]
        report.update(completed_confirmation_hands=len(values),
            fresh_hand_attempts=sum(slot.attempted for slot in slots),
            unresolved_hand_attempt=any(slot.attempted != slot.completed for slot in slots),
            unresolved_hands=[dict(worker_id=slot.index, ordinal=slot.ordinal,
                hand_id=slot.state.hand_id if slot.state else None) for slot in slots
                if slot.attempted != slot.completed],
            worker_progress=[dict(worker_id=slot.index, attempted=slot.attempted,
                completed=slot.completed, target=slot.target, phase=slot.phase,
                **slot.worker_metadata) for slot in slots],
            scores={"pilot": [], "main": values}, raw={"pilot": [], "main": values},
            total_winnings_bb=sum(values), wall_seconds=time.monotonic() - started,
            decision_timing=timing_summary(decisions),
            completed_decision_timing=timing_summary(completed_times),
            decision_timing_by_street=timing_by_street(decisions),
            completed_decision_timing_by_street=timing_by_street(completed_times),
            completed_search_diagnostics={key: value for key, value in completed_diagnostics.items()
                                          if not is_gauge(key)},
            completed_search_diagnostic_gauges={key: value for key, value in completed_diagnostics.items()
                                               if is_gauge(key)})
        summed = {}
        for slot in slots:
            merge_diagnostics(summed, slot.diagnostics)
        report["search_diagnostics"] = dict(summed)
        report["search_diagnostic_gauges"] = {key: value for key, value in summed.items() if is_gauge(key)}
        report["diagnostics_incomplete"] = any(row.get("censored") for row in decisions)
        complete = report["status"] == "COMPLETE" and len(values) == total
        report["estimate"] = estimate(values, complete=False) if len(values) >= 2 else None
        report["raw_estimate"] = report["estimate"]
        if report["estimate"] is not None:
            report["estimate"].update(conclusion="descriptive_absolute_benchmark",
                confirmatory=False, full_fixed_sample=complete)
        report["incomplete_sample_warning"] = (None if complete else
            "Incomplete sample; missing or unresolved hands may bias the observed returns.")
        write_json(output / "report.json", report)

    def fail(status, error_type=None):
        if report["status"] in ("STARTING", "MAIN"):
            report["status"] = status
            if error_type:
                report["error_type"] = error_type

    def tags(slot):
        return dict(worker_id=slot.index, ordinal=slot.ordinal,
                    session_hand_id=slot.state.hand_id if slot.state else None)

    def record_decision(slot, record):
        row = dict(record, **tags(slot), decision_id=slot.decision_id)
        decisions.append(row)
        slot.hand_times.append(row)
        journals["decision_times"].write("decision_result", **row)

    def censor(slot, outcome):
        if slot.dispatched is not None:
            record = dict(elapsed_seconds=None, censored=True,
                watchdog_elapsed_seconds=max(0., time.monotonic() -
                    (slot.thinking_since or slot.dispatched)),
                street=slot.state.view.street, outcome=outcome, over_limit=outcome == "watchdog")
            slot.dispatched = slot.thinking_since = None
            record_decision(slot, record)

    def observe(slot, state):
        slot.state = state
        if not state.terminal:
            journals["hands"].write("observation", **tags(slot), **state.log_record())
            slot.phase = "need_decision"
            return
        if state.hand_id != slot.attempted or slot.ordinal in settled:
            raise ProtocolError("Duplicate or unexpected session hand identity")
        raw = float(state.winnings / 100)
        if not math.isfinite(raw):
            raise ProtocolError("Non-finite terminal score")
        delta = diagnostic_delta(slot.diagnostics, slot.hand_baseline)
        # Capture known settlement before any subsequent journal write can fail.
        settled[slot.ordinal] = raw
        slot.completed += 1
        completed_times.extend(slot.hand_times)
        merge_diagnostics(completed_diagnostics, delta)
        slot.phase = "done" if slot.completed == slot.target else "need_hand"
        journals["hands"].write("observation", **tags(slot), **state.log_record())
        journals["hands"].write("hand_complete", **tags(slot), **state.log_record())
        journals["hand_results"].write("hand_result", **tags(slot), hand_id=state.hand_id,
            hero=state.hero, raw_bb=raw, wall_seconds=time.monotonic() - slot.hand_started,
            search_diagnostics={key: value for key, value in delta.items() if not is_gauge(key)},
            search_diagnostic_gauges={key: value for key, value in delta.items() if is_gauge(key)},
            decision_timing=timing_summary(slot.hand_times))
        save()

    def finish_http(future, slot):
        try:
            observe(slot, future.result())
        except APIError as exc:
            fail("INCOMPLETE_PROVIDER_ERROR", type(exc).__name__)
        except TimeoutError as exc:
            fail("INCOMPLETE_TIME_LIMIT", type(exc).__name__)
        except (ProtocolError, ValueError, RuntimeError) as exc:
            fail("EVALUATION_ERROR", type(exc).__name__)

    try:
        if time.monotonic() >= deadline:
            fail("INCOMPLETE_SETUP_TIME_LIMIT")
            return report
        report["backend_verification"] = verify_compiled_backend()
        if not isinstance(report["backend_verification"], dict) or report["backend_verification"].get("status") != "VERIFIED":
            raise ValueError("Compiled native preflight must explicitly report VERIFIED")
        write_json(output / "backend_verification.json", report["backend_verification"])
        save()
        if time.monotonic() >= deadline:
            fail("INCOMPLETE_SETUP_TIME_LIMIT")
            return report
        context = mp.get_context("spawn")
        # Limit native BLAS before child interpreters import NumPy/Torch.
        thread_variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
        previous = {key: os.environ.get(key) for key in thread_variables}
        try:
            for key in thread_variables:
                os.environ[key] = "1"
            for index in range(workers):
                parent, child = context.Pipe()
                process = context.Process(target=_worker_target or _search_worker,
                    args=(child, spec, identity, ACTION_SEED + index, deadline),
                    name=f"slumbot-search-{index}", daemon=True)
                process.start()
                child.close()
                slots.append(Slot(index, parent, process, targets[index]))
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        transport = transport or JSONTransport("https://slumbot.com",
            timeout=REQUEST_TIMEOUT_SECONDS, min_interval=.5)
        transport.deadline = deadline
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="slumbot-wire")
        startup_deadline = min(deadline, time.monotonic() + STARTUP_SECONDS)
        menu = None
        while report["status"] in ("STARTING", "MAIN"):
            now = time.monotonic()
            if now >= deadline:
                fail("INCOMPLETE_TIME_LIMIT")
                break
            if report["status"] == "STARTING" and now >= startup_deadline:
                fail("INCOMPLETE_WORKER_STARTUP_TIMEOUT")
                break
            for slot in slots:
                while slot.pipe.poll():
                    try:
                        message = slot.pipe.recv()
                    except (EOFError, OSError):
                        fail("INCOMPLETE_WORKER_FAILURE", "WorkerEOF")
                        break
                    event = message["event"]
                    if event == "ready" and slot.phase == "starting":
                        if message["policy_sha256"] != identity["policy_sha256"]:
                            raise ValueError("Worker policy hash differs from pinned P368")
                        candidate_menu = tuple(message["action_menu"])
                        if menu is not None and menu != candidate_menu:
                            raise ValueError("Worker policy action menus disagree")
                        menu = candidate_menu
                        slot.worker_metadata = {key: message[key] for key in
                            ("cpu_affinity", "cpu_affinity_mode", "native_backend", "tested_source_verification") if key in message}
                        slot.client = SlumbotClient(action_menu=menu, transport=transport)
                        slot.phase = "need_hand"
                    elif event == "decision_started" and slot.phase == "thinking":
                        if message["decision_id"] != slot.decision_id:
                            raise ValueError("Mismatched worker decision")
                        timestamp = float(message["started"])
                        if not slot.dispatched <= timestamp <= time.monotonic():
                            raise ValueError("Invalid worker decision clock")
                        slot.thinking_since = timestamp
                    elif event == "decision_result" and slot.phase == "thinking":
                        if message["decision_id"] != slot.decision_id or slot.thinking_since is None:
                            raise ValueError("Mismatched or unstarted worker decision")
                        record = message.get("record")
                        watchdog_elapsed = time.monotonic() - slot.thinking_since
                        delta = diagnostic_delta(message["diagnostics"], slot.diagnostics)
                        slot.diagnostics = message["diagnostics"]
                        if record is not None:
                            elapsed = record["elapsed_seconds"]
                            if not math.isfinite(elapsed) or elapsed < 0:
                                raise ValueError("Invalid decision duration")
                            record = dict(record,
                                completed_solver_iterations=delta.get("late_completed_iterations", 0),
                                solver_seconds=delta.get("parallel_solve_seconds", 0.))
                            slot.dispatched = slot.thinking_since = None
                            if watchdog_elapsed >= DECISION_LIMIT_SECONDS and message["status"] == "returned":
                                record = dict(record, outcome="parent_watchdog_rejection",
                                              watchdog_elapsed_seconds=watchdog_elapsed)
                            record_decision(slot, record)
                        else:
                            censor(slot, "worker_error")
                        slot.dispatched = slot.thinking_since = None
                        if message["status"] != "returned":
                            fail(message["status"], message.get("error_type"))
                        elif record is None:
                            fail("EVALUATION_ERROR", "MissingDecisionTiming")
                        elif watchdog_elapsed >= DECISION_LIMIT_SECONDS or record["elapsed_seconds"] >= DECISION_LIMIT_SECONDS:
                            fail("INCOMPLETE_DECISION_TIME_LIMIT")
                        else:
                            slot.action = message["action"]
                            slot.state.action(slot.action)  # Validate before any mutation.
                            slot.phase = "need_action"
                        save()
                    else:
                        fail("INCOMPLETE_WORKER_FAILURE", message.get("error_type", "WorkerProtocolError"))
                        break
                if report["status"] not in ("STARTING", "MAIN"):
                    break
                if not slot.process.is_alive():
                    fail("INCOMPLETE_WORKER_FAILURE", "WorkerExited")
                    break
                if slot.dispatched is not None and now - slot.dispatched >= DECISION_LIMIT_SECONDS:
                    censor(slot, "watchdog")
                    fail("INCOMPLETE_DECISION_TIME_LIMIT")
                    break
            if report["status"] not in ("STARTING", "MAIN"):
                break
            if report["status"] == "STARTING":
                if all(slot.phase == "need_hand" for slot in slots):
                    report["status"] = "MAIN"
                    save()
                else:
                    time.sleep(.01)
                    continue
            if in_flight is not None and in_flight[0].done():
                future, slot = in_flight
                in_flight = None
                finish_http(future, slot)
                if report["status"] != "MAIN":
                    break
            for slot in slots:
                if slot.phase == "need_decision":
                    slot.decision_count += 1
                    if slot.decision_count > 218:
                        raise ProtocolError("Hand exceeded supported decision bound")
                    slot.decision_id += 1
                    journals["hands"].write("decision_start", **tags(slot), decision_id=slot.decision_id)
                    slot.dispatched = time.monotonic()
                    slot.pipe.send(dict(cmd="choose", decision_id=slot.decision_id,
                        reset=slot.decision_count == 1, view=slot.state.view))
                    slot.phase = "thinking"
            if all(slot.phase == "done" for slot in slots):
                report["status"] = "COMPLETE"
                break
            if in_flight is None:
                for offset in range(workers):
                    slot = slots[(cursor + offset) % workers]
                    if slot.phase not in ("need_hand", "need_action"):
                        continue
                    cursor = (slot.index + 1) % workers
                    if slot.phase == "need_hand":
                        if slot.attempted >= slot.target or sum(s.attempted for s in slots) >= total:
                            raise ProtocolError("Global hand budget exhausted")
                        slot.ordinal = offsets[slot.index] + slot.attempted
                        slot.attempted += 1
                        report["play_started"] = True
                        slot.state = None
                        slot.hand_started = time.monotonic()
                        slot.hand_baseline = dict(slot.diagnostics)
                        slot.hand_times = []
                        slot.decision_count = 0
                        journals["hands"].write("request_new_hand", **tags(slot),
                            global_attempt=sum(s.attempted for s in slots))
                        save()  # Durable reservation precedes the mutating POST.
                        operation = slot.client.new_hand
                    else:
                        kind, amount = slot.state.action(slot.action)
                        journals["hands"].write("action_intent", **tags(slot),
                            menu_index=slot.action, action=kind, street_raise_to=amount,
                            observation=asdict(slot.state.view))
                        operation = lambda slot=slot: slot.client.act(slot.action)
                    slot.phase = "http"
                    in_flight = (executor.submit(operation), slot)
                    break
            time.sleep(.005)
    except (KeyboardInterrupt, SystemExit):
        fail("INTERRUPTED")
        raise
    except (ProtocolError, ValueError, RuntimeError, OSError, AssertionError) as exc:
        fail("EVALUATION_ERROR", type(exc).__name__)
    finally:
        cleanup_errors = []
        for slot in slots:
            try:
                censor(slot, "interrupted")
            except Exception as exc:
                cleanup_errors.append(type(exc).__name__)
        # Stop compute immediately, including native code that ignores Python signals.
        for slot in slots:
            if slot.process.is_alive():
                slot.process.terminate()
        for slot in slots:
            slot.process.join(timeout=2)
            if slot.process.is_alive():
                slot.process.kill()
                slot.process.join(timeout=2)
            slot.pipe.close()
        report["workers_stopped"] = all(not slot.process.is_alive() for slot in slots)
        # An already issued POST may settle a hand. Never silently discard it or
        # replay it after another search fails. Transport bounds its wait.
        try:
            if in_flight is not None:
                finish_http(*in_flight)
        except Exception as exc:
            cleanup_errors.append(type(exc).__name__)
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
        if not report["workers_stopped"]:
            report["status"] = "INCOMPLETE_WORKER_SHUTDOWN"
        if cleanup_errors:
            report.update(status="EVALUATION_ERROR", cleanup_error_types=cleanup_errors)
        try:
            save()
        finally:
            for journal in journals.values():
                journal.close()
    return report
