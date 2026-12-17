"""Private randomized two-arm Slumbot study of opponent range robustness.

The parent owns a single serialized network wire. Two search workers each
retain independent control/candidate agents; assignment and reset precede deals.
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

from .robust_range_policy import RobustRangeAgent
from .robust_range_config import (ARMS, WORKERS, SOLVER_THREADS, TOTAL_HANDS,
    BLOCK_SIZE, ACTION_SEED, ASSIGNMENT_SEED, DECISION_SOFT_LIMIT_SECONDS,
    DECISION_LIMIT_SECONDS, STARTUP_SECONDS, REQUEST_TIMEOUT_SECONDS,
    BENCHMARK_SECONDS, experiment_design, worker_targets, verify_sources)
from .compiled_slumbot import (is_gauge, merge_diagnostics, diagnostic_delta,
    timing_summary, timing_by_street, empty_decision_timing)
from .api import APIError, JSONTransport, SlumbotClient
from .evaluation_stats import estimate
from .p128_benchmark import verified_candidate
from .play import Journal
from .remote import ProtocolError
from .train import write_json


def verify_compiled_backend():
    """Use this experiment's provenance, never the historical source manifest."""
    from .parallel_range_search import warmup_compiled, verify_backend
    sources = verify_sources()
    compiled = warmup_compiled()
    numeric = verify_backend()
    if numeric.get("status") != "VERIFIED":
        raise ValueError("Compiled search numerical verification failed")
    return dict(status="VERIFIED", tested_sources=sources, compiled=compiled, numerical=numeric)


def pin_worker_affinity(index):
    if type(index) is not int or not 0 <= index < WORKERS:
        raise ValueError("Invalid worker index")
    if not hasattr(os, "sched_getaffinity"):
        return None
    available = sorted(os.sched_getaffinity(0))
    if len(available) < WORKERS * SOLVER_THREADS:
        raise RuntimeError("Opponent-range experiment requires 24 available logical CPUs")
    selected = available[index * SOLVER_THREADS:(index + 1) * SOLVER_THREADS]
    os.sched_setaffinity(0, selected)
    if set(os.sched_getaffinity(0)) != set(selected):
        raise RuntimeError("Unable to establish disjoint CPU allocation")
    return selected


def arm_schedule(worker, hands, *, block_size=BLOCK_SIZE):
    """Generate allocation independent of cards, rewards, timing and policy RNG."""
    if type(worker) is not int or not 0 <= worker < WORKERS:
        raise ValueError("Invalid session index")
    if type(hands) is not int or type(block_size) is not int or block_size < 2 or block_size % 2 or hands <= 0 or hands % block_size:
        raise ValueError("Hand targets must contain complete even balanced blocks")
    rng = np.random.default_rng(np.random.SeedSequence([ASSIGNMENT_SEED, worker]))
    template = np.asarray([ARMS[0]] * (block_size // 2) + [ARMS[1]] * (block_size // 2))
    return [str(arm) for _ in range(hands // block_size) for arm in rng.permutation(template)]


def comparison_summary(rows, *, block_size=BLOCK_SIZE, complete=False):
    """Block contrasts, with bootstrap resampling separately within sessions.

    Partial blocks are retained in absolute/all-hand descriptive returns, never
    silently treated as balanced blocks in the primary uncertainty calculation.
    """
    by_arm = {arm: [row["raw_bb"] for row in rows if row["arm"] == arm] for arm in ARMS}
    all_difference = (100 * (float(np.mean(by_arm["candidate"])) - float(np.mean(by_arm["control"])))
                      if all(by_arm.values()) else None)
    groups = {}
    for row in rows:
        if row["arm"] not in ARMS or not math.isfinite(row["raw_bb"]):
            raise ValueError("Invalid scored hand")
        groups.setdefault((row["worker_id"], row["block_id"]), []).append(row)
    contrasts, partial = {}, 0
    for (worker, block), group in sorted(groups.items()):
        positions = [row["block_position"] for row in group]
        counts = Counter(row["arm"] for row in group)
        if len(set(positions)) != len(positions) or any(not 0 <= p < block_size for p in positions):
            raise ValueError("Duplicate or invalid block position")
        if len(group) != block_size or any(counts[arm] != block_size // 2 for arm in ARMS):
            partial += 1
            continue
        value = 100 * (float(np.mean([row["raw_bb"] for row in group if row["arm"] == "candidate"])) -
                       float(np.mean([row["raw_bb"] for row in group if row["arm"] == "control"])))
        contrasts.setdefault(worker, []).append(value)
    count = sum(len(values) for values in contrasts.values())
    point = sum(sum(values) for values in contrasts.values()) / count if count else None
    interval = None
    # At least two observed blocks in every represented session are required to
    # estimate within-session variability; a constant sample is not certainty.
    usable = count >= 2 and all(len(values) >= 2 for values in contrasts.values())
    if usable and any(np.var(values) > 0 for values in contrasts.values()):
        rng = np.random.default_rng(ASSIGNMENT_SEED + 9001)
        samples = np.zeros(10000)
        for values in contrasts.values():
            array = np.asarray(values)
            samples += array[rng.integers(0, len(array), size=(len(samples), len(array)))].sum(axis=1)
        interval = [float(v) for v in np.quantile(samples / count, [.025, .975])]
    return dict(all_completed_difference_bb100=all_difference,
        complete_block_difference_bb100=point, interval_95_bb100=interval,
        complete_blocks=count, incomplete_blocks=partial,
        complete_blocks_by_session={str(worker): len(values) for worker, values in contrasts.items()},
        complete_block_hands=count * block_size, omitted_from_block_interval_hands=len(rows) - count * block_size,
        method="percentile bootstrap of balanced block contrasts, stratified by private session; 10000 draws",
        confirmatory=False, full_fixed_sample=bool(complete),
        inference_scope="exploratory_fixed_sample" if complete else "descriptive_incomplete_sample",
        conclusion=("candidate_higher" if interval[0] > 0 else "candidate_lower" if interval[1] < 0 else "inconclusive")
                   if complete and interval is not None else "incomplete_or_insufficient_blocks",
        no_duplicate_deals=True)


def _search_worker(connection, spec, identity, seed, deadline):
    agents = {}
    current_arm = None
    try:
        affinity = pin_worker_affinity(seed - ACTION_SEED)
        source_verification = verify_sources()
        from .parallel_range_search import warmup_compiled
        native_backend = warmup_compiled()
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        for arm in ARMS:
            agents[arm] = RobustRangeAgent(**spec, arm=arm, seed=seed, deadline=deadline,
                search_seconds=DECISION_SOFT_LIMIT_SECONDS, decision_limit_seconds=DECISION_LIMIT_SECONDS)
            if agents[arm].checkpoint_hash != identity["policy_sha256"]:
                raise ValueError("Policy changed after verification")
        connection.send(dict(event="ready", policy_sha256=identity["policy_sha256"],
            action_menu=agents[ARMS[0]].action_menu, cpu_affinity=affinity,
            cpu_affinity_mode="disjoint_12_logical_cpus" if affinity is not None else "unavailable_offline",
            native_backend=native_backend, tested_source_verification=source_verification,
            diagnostics_by_arm={arm: agent.diagnostics() for arm, agent in agents.items()}))
        while True:
            command = connection.recv()
            if command["cmd"] == "stop":
                break
            if command["cmd"] == "reset":
                current_arm = command["arm"]
                if current_arm not in agents:
                    raise ValueError("Invalid assigned arm")
                for agent in agents.values():
                    agent.reset_hand()
                connection.send(dict(event="reset_complete", ordinal=command["ordinal"], arm=current_arm,
                    diagnostics_by_arm={arm: agent.diagnostics() for arm, agent in agents.items()}))
                continue
            if command["cmd"] != "choose" or command.get("arm") != current_arm:
                raise ValueError("Unassigned or inconsistent worker command")
            agent = agents[current_arm]
            decision_id = command["decision_id"]
            connection.send(dict(event="decision_started", decision_id=decision_id, arm=current_arm,
                                 started=time.monotonic()))
            records = []
            agent.on_decision = records.append
            action, status, error = None, "returned", None
            try:
                action = agent.choose(command["view"])
            except Exception as exc:
                error = type(exc).__name__
                status = ("INCOMPLETE_DECISION_TIME_LIMIT" if error == "DecisionTimeLimitExceeded"
                          else "INCOMPLETE_TIME_LIMIT" if isinstance(exc, TimeoutError) else "EVALUATION_ERROR")
            connection.send(dict(event="decision_result", decision_id=decision_id, arm=current_arm,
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
            for agent in agents.values():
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
    arm: str | None = None
    block_id: int | None = None
    block_position: int | None = None
    reset_ordinal: int | None = None
    arm_diagnostics: dict = field(default_factory=lambda: {arm: {} for arm in ARMS})
    reset_started: float | None = None


def run_benchmark(experiment, output, *, max_seconds=BENCHMARK_SECONDS, workers=WORKERS,
                  smoke=False, transport=None, _worker_target=None):
    """Run a fixed global sample. Smoke hooks never connect to a live provider."""
    started = time.monotonic()
    if workers != WORKERS or not math.isfinite(max_seconds) or not 0 < max_seconds <= BENCHMARK_SECONDS:
        raise ValueError("Use two workers and a finite positive time budget")
    deadline = started + max_seconds
    if smoke and transport is None:
        raise ValueError("Smoke requires an injected offline transport")
    if not smoke and (transport is not None or _worker_target is not None):
        raise ValueError("Injected worker/transport requires offline smoke mode")
    spec, identity = verified_candidate(experiment, policy_hours=368, smoke=smoke)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    total = 8 if smoke else TOTAL_HANDS
    block_size = 4 if smoke else BLOCK_SIZE
    schedules = [arm_schedule(index, total // workers, block_size=block_size) for index in range(workers)]
    targets = (total // workers,) * workers if smoke else worker_targets(total)
    offsets = tuple(sum(targets[:index]) for index in range(workers))
    design = dict(experiment_design(), **identity, policy="P368", provider="slumbot",
        game_name="HUNL 200BB", smoke=smoke, max_seconds=max_seconds,
        primary_metric="candidate_minus_control_raw_bb100", fixed_sample=True, alpha=.05,
        interval_unit="randomized complete balanced blocks, stratified by session; no duplicated deals",
        assignment_block_size=block_size,
        source_verification=verify_sources())

    design.update(confirmation_hands=total, total_hand_cap=total, hands_per_worker=list(targets),
        diagnostic_gauge_scope="peak/bytes values are cumulative per-policy maxima; pooled gauges use max, never sum")
    write_json(output / "design.json", design)
    report = dict(design, status="STARTING", play_started=False, completed_pilot_hands=0,
        completed_confirmation_hands=0, fresh_hand_attempts=0, unresolved_hand_attempt=False, arms={},
        opponent_version_verified=False, scores={"pilot": [], "main": []},
        raw={"pilot": [], "main": []}, estimate=None, workers_stopped=False,
        search_diagnostics={}, completed_search_diagnostics={},
        decision_timing=empty_decision_timing(), completed_decision_timing=empty_decision_timing())
    write_json(output / "report.json", report)
    journals = {name: Journal(output / (name + ".jsonl")) for name in
                ("hands", "hand_results", "decision_times")}
    slots, decisions, completed_times, settled = [], [], [], {}
    completed_diagnostics = {arm: Counter() for arm in ARMS}
    executor = None
    in_flight = None
    cursor = 0
    comparison_cache = {}

    def save():
        rows = [settled[key] for key in sorted(settled)]
        values = [row["raw_bb"] for row in rows]
        complete = report["status"] == "COMPLETE" and len(values) == total
        report.update(completed_hands=len(values), completed_confirmation_hands=len(values),
            completed_hand_results=rows,
            fresh_hand_attempts=sum(slot.attempted for slot in slots),
            unresolved_hand_attempt=any(slot.attempted != slot.completed for slot in slots),
            unresolved_hands=[dict(worker_id=slot.index, ordinal=slot.ordinal, arm=slot.arm,
                block_id=slot.block_id, outcome="unresolved", hand_id=slot.state.hand_id if slot.state else None)
                for slot in slots if slot.attempted != slot.completed],
            worker_progress=[dict(worker_id=slot.index, attempted=slot.attempted,
                completed=slot.completed, target=slot.target, phase=slot.phase,
                **slot.worker_metadata) for slot in slots],
            scores={"pilot": [], "main": values}, raw={"pilot": [], "main": values},
            total_winnings_bb=sum(values), wall_seconds=time.monotonic() - started,
            decision_timing=timing_summary(decisions),
            completed_decision_timing=timing_summary(completed_times))
        arms = {}
        for arm in ARMS:
            arm_values = [row["raw_bb"] for row in rows if row["arm"] == arm]
            summed = {}
            for slot in slots:
                merge_diagnostics(summed, slot.arm_diagnostics[arm])
            absolute = estimate(arm_values, complete=False) if len(arm_values) >= 2 else None
            if absolute is not None:
                absolute.update(confirmatory=False, conclusion="descriptive_absolute_benchmark",
                                full_fixed_sample=complete)
            arm_times = [row for row in decisions if row["arm"] == arm]
            arm_completed_times = [row for row in completed_times if row["arm"] == arm]
            arms[arm] = dict(completed_hands=len(arm_values), raw_bb=arm_values,
                total_winnings_bb=sum(arm_values), estimate=absolute,
                decision_timing=timing_summary(arm_times),
                completed_decision_timing=timing_summary(arm_completed_times),
                decision_timing_by_street=timing_by_street(arm_times),
                completed_decision_timing_by_street=timing_by_street(arm_completed_times),
                search_diagnostics={key: value for key, value in summed.items() if not is_gauge(key)},
                search_diagnostic_gauges={key: value for key, value in summed.items() if is_gauge(key)},
                completed_search_diagnostics={key: value for key, value in completed_diagnostics[arm].items()
                                              if not is_gauge(key)},
                completed_search_diagnostic_gauges={key: value for key, value in completed_diagnostics[arm].items()
                                                   if is_gauge(key)})
        report["arms"] = arms
        cache_key = (len(rows), complete)
        if cache_key not in comparison_cache:
            comparison_cache.clear()
            comparison_cache[cache_key] = comparison_summary(rows, block_size=block_size, complete=complete)
        report["comparison"] = comparison_cache[cache_key]
        report["diagnostics_incomplete"] = any(row.get("censored") for row in decisions)
        report["incomplete_sample_warning"] = (None if complete else
            "Incomplete sample; unresolved hands and incomplete randomized blocks may bias observed returns. "
            "All completed returns are retained; complete-block inference is descriptive only.")
        write_json(output / "report.json", report)
        write_json(output / "diagnostics_by_arm.json", arms)
        summary = dict(status=report["status"], completed_hands=len(values),
            requested_hands=total, workers_stopped=report["workers_stopped"],
            comparison=report["comparison"], arms={arm: {key: data[key] for key in
            ("completed_hands", "total_winnings_bb", "estimate", "decision_timing")}
            for arm, data in arms.items()}, incomplete_sample_warning=report["incomplete_sample_warning"])
        write_json(output / "summary.json", summary)
        text = ["# P368 opponent-range robustness versus Slumbot", "",
                f"Status: {report['status']}. Completed {len(values)}/{total} hands; no pilot.", ""]
        for arm, data in arms.items():
            score = data["estimate"]["bb_per_100"] if data["estimate"] else None
            text.append(f"- {arm}: {data['completed_hands']} hands; {score} bb/100.")
        text.extend(["", f"Candidate minus control, all completed hands: {report['comparison']['all_completed_difference_bb100']} bb/100.",
                     f"Complete-block comparison: {report['comparison']['complete_blocks']} blocks; "
                     f"{report['comparison']['complete_block_difference_bb100']} bb/100; "
                     f"95% interval {report['comparison']['interval_95_bb100']}.",
                     "Fresh server deals; this is not a duplicate-deal comparison.",
                     report["incomplete_sample_warning"] or "Full fixed sample; exploratory comparison."])
        (output / "summary.md").write_text("\n".join(text) + "\n")

    def fail(status, error_type=None):
        if report["status"] in ("STARTING", "MAIN"):
            report["status"] = status
            if error_type:
                report["error_type"] = error_type

    def tags(slot):
        return dict(worker_id=slot.index, ordinal=slot.ordinal,
                    session_id=f"private-{slot.index}", arm=slot.arm, block_id=slot.block_id,
                    block_position=slot.block_position,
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
        settled[slot.ordinal] = dict(**tags(slot), raw_bb=raw, outcome="complete")
        slot.completed += 1
        completed_times.extend(slot.hand_times)
        merge_diagnostics(completed_diagnostics[slot.arm], delta)
        slot.phase = "done" if slot.completed == slot.target else "need_hand"
        journals["hands"].write("observation", **tags(slot), **state.log_record())
        journals["hands"].write("hand_complete", **tags(slot), **state.log_record())
        journals["hand_results"].write("hand_result", **tags(slot), hand_id=state.hand_id,
            hero=state.hero, raw_bb=raw, outcome="complete", wall_seconds=time.monotonic() - slot.hand_started,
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
                        if not smoke:
                            affinity = slot.worker_metadata.get("cpu_affinity")
                            if not isinstance(affinity, list) or len(set(affinity)) != SOLVER_THREADS:
                                raise ValueError("Production worker lacks a complete twelve-CPU affinity")
                            if any(set(affinity) & set(other.worker_metadata.get("cpu_affinity") or [])
                                   for other in slots if other is not slot):
                                raise ValueError("Production worker CPU allocations overlap")
                            if message.get("tested_source_verification", {}).get("status") != "VERIFIED":
                                raise ValueError("Production worker did not verify pinned sources")
                        slot.client = SlumbotClient(action_menu=menu, transport=transport)
                        slot.arm_diagnostics = message.get("diagnostics_by_arm", {arm: {} for arm in ARMS})
                        slot.phase = "need_hand"
                    elif event == "reset_complete" and slot.phase == "resetting":
                        if message.get("ordinal") != slot.ordinal or message.get("arm") != slot.arm:
                            raise ValueError("Mismatched hand reset acknowledgement")
                        slot.arm_diagnostics = message["diagnostics_by_arm"]
                        slot.diagnostics = slot.arm_diagnostics[slot.arm]
                        slot.hand_baseline = dict(slot.diagnostics)
                        slot.phase = "need_new_http"
                    elif event == "decision_started" and slot.phase == "thinking":
                        if message["decision_id"] != slot.decision_id or message.get("arm") != slot.arm:
                            raise ValueError("Mismatched worker decision")
                        timestamp = float(message["started"])
                        if not slot.dispatched <= timestamp <= time.monotonic():
                            raise ValueError("Invalid worker decision clock")
                        slot.thinking_since = timestamp
                    elif event == "decision_result" and slot.phase == "thinking":
                        if message["decision_id"] != slot.decision_id or slot.thinking_since is None or message.get("arm") != slot.arm:
                            raise ValueError("Mismatched or unstarted worker decision")
                        record = message.get("record")
                        watchdog_elapsed = time.monotonic() - slot.dispatched
                        delta = diagnostic_delta(message["diagnostics"], slot.diagnostics)
                        slot.diagnostics = message["diagnostics"]
                        slot.arm_diagnostics[slot.arm] = slot.diagnostics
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
                if slot.phase == "resetting" and now - slot.reset_started >= DECISION_LIMIT_SECONDS:
                    fail("INCOMPLETE_WORKER_FAILURE", "HandResetTimeout")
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
                        arm=slot.arm, view=slot.state.view))
                    slot.phase = "thinking"
            if all(slot.phase == "done" for slot in slots):
                report["status"] = "COMPLETE"
                break
            if in_flight is None:
                ready_order = [slots[(cursor + offset) % workers] for offset in range(workers)]
                for slot in ready_order:
                    if slot.phase not in ("need_hand", "need_new_http", "need_action"):
                        continue
                    cursor = (slot.index + 1) % workers
                    if slot.phase == "need_hand":
                        if slot.attempted >= slot.target or sum(s.attempted for s in slots) >= total:
                            raise ProtocolError("Global hand budget exhausted")
                        slot.ordinal = offsets[slot.index] + slot.attempted
                        slot.arm = schedules[slot.index][slot.attempted]
                        slot.block_id, slot.block_position = divmod(slot.attempted, block_size)
                        slot.state = None
                        journals["hands"].write("arm_assigned", **tags(slot))
                        # Reset both policies before any provider request, including
                        # hands that terminate without a decision from our agent.
                        slot.pipe.send(dict(cmd="reset", arm=slot.arm, ordinal=slot.ordinal))
                        slot.reset_ordinal = slot.ordinal
                        slot.reset_started = time.monotonic()
                        slot.phase = "resetting"
                        continue
                    elif slot.phase == "need_new_http":
                        slot.attempted += 1
                        report["play_started"] = True
                        slot.hand_started = time.monotonic()
                        slot.hand_times = []
                        slot.decision_count = 0
                        journals["hands"].write("request_new_hand", **tags(slot),
                            global_attempt=sum(s.attempted for s in slots))
                        save()  # Durable arm-labelled reservation precedes the POST.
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
    except (ProtocolError, ValueError, RuntimeError, OSError, AssertionError, KeyError, TypeError) as exc:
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
