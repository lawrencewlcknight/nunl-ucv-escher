"""Pinned P368 plus corrected 60-second advanced search against GTO Wizard.

Four isolated wire sessions each own a fixed quarter of the fresh-hand sample.
Each persistent credential-free child owns its search and committed beliefs.
Parent supervision rejects late decisions and stops all sessions after failure,
while retaining terminal outcomes from requests already in flight. No training,
pilot, hand replacement, or automatic experiment restart is performed.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
import threading
from urllib.parse import urlencode

from .advanced_search import DEADLINE_FINALIZATION_REVISION, finalization_reserve
from .advanced_slumbot import search_configuration as _search_configuration
from .api import APIError, JSONTransport
from .benchmark import client_for, collect_hand
from .checkpointing import load_checkpoint_payload, sha256_file
from .evaluation_stats import estimate
from .gtow_p32 import DeadlineTransport
from .p128_benchmark import HandBudget, verified_candidate
from .parallel_slumbot import _search_worker, timing_summary as _base_timing_summary
from .play import Journal
from .remote import ProtocolError, parse_gtow
from .slumbot_search_policy import OPPONENT_ACTION_MODEL
from .train import write_json


EXPERIMENT = "hunl_p368_advanced_search_gtow_parallel60_v1"
WORKERS = 4
HANDS_PER_WORKER = 2000
TOTAL_HANDS = 8000
BENCHMARK_SECONDS = 96 * 3600
ACTION_SEED = 36813801
DECISION_SOFT_LIMIT_SECONDS = 60.
DECISION_LIMIT_SECONDS = 75.
STARTUP_SECONDS = 600.
MINIMUM_REQUEST_INTERVAL_SECONDS = .5


def search_configuration():
    return _search_configuration(DECISION_SOFT_LIMIT_SECONDS)


def experiment_design():
    return dict(experiment=EXPERIMENT, policy="P368", provider="gtow",
        policy_variant="advanced_turn_river_search", game_name="HUNL 200BB",
        search_config=search_configuration(), workers=WORKERS, search_workers=WORKERS, torch_threads=1,
        concurrent_hands=WORKERS, session_count=WORKERS, seed=ACTION_SEED,
        worker_seeds=[ACTION_SEED + i for i in range(WORKERS)],
        worker_seed_scope="distinct action-sampling streams; historical search seed remains 20261206",
        hands_per_worker=HANDS_PER_WORKER,
        assignment="fixed disjoint contiguous hand ordinals per worker; no work stealing",
        pilot_hands=0, confirmation_hands=TOTAL_HANDS, total_hand_cap=TOTAL_HANDS,
        fixed_sample=True, alpha=.05, primary_metric="aivat_bb", secondary_metric="raw_bb",
        interval_unit="independent fresh server hand; four sessions pooled",
        sample_cap_basis="predeclared research sample; not a claim about the provider quota",
        automatic_retries=0, decision_soft_limit_seconds=DECISION_SOFT_LIMIT_SECONDS,
        decision_limit_seconds=DECISION_LIMIT_SECONDS,
        decision_finish_reserve_seconds=DECISION_LIMIT_SECONDS - DECISION_SOFT_LIMIT_SECONDS,
        solver_finalization_reserve_max_seconds=finalization_reserve(DECISION_SOFT_LIMIT_SECONDS),
        deadline_finalization_revision=DEADLINE_FINALIZATION_REVISION,
        decision_time_limit_policy="60s cooperative search/finalization deadline with committed P368 fallback; independent parent watchdog rejects unsent decisions at 75s and stops the benchmark",
        decision_timing_scope="individual algorithm attempts, excluding HTTP and journal I/O; censored attempts reported separately",
        completed_decision_timing_scope="decisions in completed, validly scored hands only",
        search_diagnostics_scope="last received cumulative counters, including failed decisions when a worker response is available; censored in-flight work is unavailable and sets diagnostics_incomplete",
        completed_search_diagnostics_scope="completed, validly scored hands only",
        opponent_action_model=OPPONENT_ACTION_MODEL,
        opponent_range_model="frozen P368 with explicit off-menu raise likelihood interpolation; not the GTO Wizard strategy",
        public_history_model="exact native bets; interpolation affects only opponent hand likelihoods",
        request_timeout_seconds=180, minimum_request_interval_seconds=MINIMUM_REQUEST_INTERVAL_SECONDS,
        request_interval_scope="global_request_start", max_concurrent_http_requests=WORKERS,
        max_concurrent_http_requests_per_worker=1,
        fresh_hand_attempt_scope="durable reservations, conservatively including reservations cancelled before HTTP admission; issued_new_hands counts admitted creation requests once",
        transport_retry_policy="bounded provider engine-busy retries of the same request; uncertain mutations are never blindly resent or replaced",
        opponent_version_check_scope="coarse account metadata for the run time window; no per-hand version attestation",
        interpretation="Absolute external benchmark of frozen P368 plus corrected advanced search. Historical checkpoints use different deals and may use different opponent versions; this is not a causal improvement or exploitability test.")


def timing_summary(records):
    """Preserve measured algorithm durations and separately count parent rejects."""
    summary = _base_timing_summary(records)
    summary.update(limit_seconds=DECISION_LIMIT_SECONDS,
        over_limit_count=sum(row.get("elapsed_seconds") is not None and
            (row.get("over_limit", False) or row["elapsed_seconds"] >= DECISION_LIMIT_SECONDS)
            for row in records),
        parent_watchdog_rejection_count=sum(row.get("outcome") == "parent_watchdog_rejection"
                                            for row in records))
    return summary


def empty_decision_timing():
    return timing_summary([])


def timings_by_street(records):
    return {str(street): timing_summary([r for r in records if r.get("street") == street])
            for street in range(4)}


def _credential_free_worker(target, connection, spec, identity, seed, deadline):
    # Also remove defensively within the child; the parent excludes the key
    # before spawn, so module imports in the spawned interpreter never see it.
    os.environ.pop("GTO_WIZARD_API_KEY", None)
    target(connection, spec, identity, seed, deadline)


class SearchWorkerFailure(RuntimeError):
    def __init__(self, status, reason):
        self.status = status
        super().__init__(reason)


class BenchmarkCancelled(RuntimeError):
    """Another worker failed; do not issue a new action or replacement hand."""


class SearchProcessAgent:
    """Inference facade accepted by the existing strict remote-hand runner."""
    def __init__(self, spec, identity, deadline, *, worker_target=None,
                 seed=ACTION_SEED, cancel_event=None):
        if worker_target is None:
            from . import parallel_slumbot
            if (parallel_slumbot.search_configuration() != search_configuration()
                    or parallel_slumbot.DECISION_LIMIT_SECONDS != DECISION_LIMIT_SECONDS):
                raise ValueError("Shared search worker no longer matches the declared GTO experiment")
        self.deadline = deadline
        self.cancel_event = cancel_event
        self.on_decision = None
        self.records, self.hand_records = [], []
        self._diagnostics = {}
        self._reset = True
        self._decision_id = 0
        self._closed = False
        self.checkpoint_hash = identity["policy_sha256"]
        self.action_menu = tuple(load_checkpoint_payload(spec["checkpoint"])["game"]["action_menu"])
        context = mp.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(target=_credential_free_worker, args=(
            worker_target or _search_worker, child, spec, identity, seed, deadline))
        # Spawn imports NumPy before the target runs. Set native thread counts
        # before process creation, rather than relying on Torch's later limits.
        # The provider credential remains exclusively in the parent session.
        credential = os.environ.pop("GTO_WIZARD_API_KEY", None)
        thread_variables = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        previous_threads = {name: os.environ.get(name) for name in thread_variables}
        os.environ.update({name: "1" for name in thread_variables})
        try:
            self.process.start()
        finally:
            if credential is not None:
                os.environ["GTO_WIZARD_API_KEY"] = credential
            for name, value in previous_threads.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            child.close()
        try:
            ready = self._receive(min(deadline, time.monotonic() + STARTUP_SECONDS), startup=True)
            if (ready.get("event") != "ready" or ready.get("policy_sha256") != self.checkpoint_hash
                    or tuple(ready.get("action_menu", ())) != self.action_menu):
                raise SearchWorkerFailure("INCOMPLETE_WORKER_FAILURE", "Search worker identity or action menu mismatch")
        except BaseException:
            self.close()
            raise

    def _receive(self, deadline, *, startup=False):
        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise BenchmarkCancelled("Search cancelled after another worker stopped")
            now = time.monotonic()
            if now >= deadline:
                status = "INCOMPLETE_TIME_LIMIT" if now >= self.deadline else (
                    "INCOMPLETE_WORKER_STARTUP_TIMEOUT" if startup else "INCOMPLETE_DECISION_TIME_LIMIT")
                raise SearchWorkerFailure(status, "Search process exceeded its supervised deadline")
            if self.pipe.poll(min(.02, deadline - now)):
                try:
                    message = self.pipe.recv()
                except (EOFError, OSError):
                    raise SearchWorkerFailure("INCOMPLETE_WORKER_FAILURE", "Search worker closed its channel") from None
                if not isinstance(message, dict):
                    raise SearchWorkerFailure("INCOMPLETE_WORKER_FAILURE", "Malformed search worker message")
                return message
            if not self.process.is_alive():
                raise SearchWorkerFailure("INCOMPLETE_WORKER_FAILURE", "Search worker exited unexpectedly")

    def reset_hand(self):
        self._reset = True
        self.hand_records = []

    def _record(self, row):
        row = dict(row, ordinal=len(self.records))
        self.records.append(row)
        self.hand_records.append(row)
        if self.on_decision is not None:
            self.on_decision(dict(row))

    def choose(self, view):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise BenchmarkCancelled("No new decision after another worker stopped")
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Benchmark wall budget exhausted before inference")
        self._decision_id += 1
        dispatched = time.monotonic()
        limit = min(self.deadline, dispatched + DECISION_LIMIT_SECONDS)
        worker_started = None
        recorded = False
        try:
            self.pipe.send(dict(cmd="choose", decision_id=self._decision_id,
                                reset=self._reset, view=view))
            self._reset = False
            while True:
                message = self._receive(limit)
                if message.get("decision_id") != self._decision_id:
                    raise SearchWorkerFailure("INCOMPLETE_WORKER_FAILURE", "Mismatched worker decision identity")
                if message.get("event") == "decision_started" and worker_started is None:
                    timestamp = message.get("started")
                    if (type(timestamp) not in (int, float) or not math.isfinite(timestamp)
                            or not dispatched <= timestamp <= time.monotonic()):
                        raise SearchWorkerFailure("INCOMPLETE_WORKER_FAILURE", "Invalid worker decision clock")
                    worker_started = timestamp
                    continue
                if message.get("event") != "decision_result" or worker_started is None:
                    raise SearchWorkerFailure("INCOMPLETE_WORKER_FAILURE", "Unstarted or malformed worker result")
                diagnostics = message.get("diagnostics")
                if not isinstance(diagnostics, dict) or any(type(v) not in (int, float) or not math.isfinite(v)
                        for v in diagnostics.values()):
                    raise SearchWorkerFailure("INCOMPLETE_WORKER_FAILURE", "Invalid search diagnostics")
                self._diagnostics = dict(diagnostics)
                row = message.get("record")
                if (not isinstance(row, dict) or type(row.get("elapsed_seconds")) not in (int, float)
                        or not math.isfinite(row["elapsed_seconds"]) or row["elapsed_seconds"] < 0
                        or row.get("street") != view.street):
                    raise SearchWorkerFailure("INCOMPLETE_WORKER_FAILURE", "Missing or invalid decision timing")
                status = message.get("status")
                elapsed = time.monotonic() - dispatched
                late = elapsed >= DECISION_LIMIT_SECONDS or row["elapsed_seconds"] >= DECISION_LIMIT_SECONDS
                if status == "returned" and row.get("outcome") != "returned":
                    raise SearchWorkerFailure("INCOMPLETE_WORKER_FAILURE", "Returned action has failed timing record")
                action = message.get("action")
                illegal = status == "returned" and (type(action) is not int or
                    not 0 <= action < len(view.legal_mask) or not view.legal_mask[action])
                row = dict(row, censored=False, parent_elapsed_seconds=elapsed,
                    over_limit=late, outcome="parent_watchdog_rejection" if late else
                    "illegal_action_rejection" if illegal else row.get("outcome"))
                recorded = True
                self._record(row)
                if late:
                    raise SearchWorkerFailure("INCOMPLETE_DECISION_TIME_LIMIT", "Late action was not submitted")
                if status != "returned":
                    allowed = {"INCOMPLETE_DECISION_TIME_LIMIT", "INCOMPLETE_TIME_LIMIT", "EVALUATION_ERROR"}
                    raise SearchWorkerFailure(status if status in allowed else "INCOMPLETE_WORKER_FAILURE",
                                              "Search worker failed; action was not submitted")
                if time.monotonic() >= self.deadline:
                    raise TimeoutError("Benchmark wall budget exhausted during inference")
                if illegal:
                    raise SearchWorkerFailure("INCOMPLETE_WORKER_FAILURE", "Worker returned an illegal action")
                if self.cancel_event is not None and self.cancel_event.is_set():
                    raise BenchmarkCancelled("Action was not submitted after another worker stopped")
                return action
        except BaseException as exc:
            if not recorded:
                elapsed = time.monotonic() - dispatched
                status = getattr(exc, "status", None)
                self._record(dict(elapsed_seconds=None, street=view.street, censored=True,
                    elapsed_lower_bound_seconds=elapsed,
                    outcome="watchdog" if status == "INCOMPLETE_DECISION_TIME_LIMIT" else
                            "cancelled" if isinstance(exc, BenchmarkCancelled) else "worker_error",
                    over_limit=status == "INCOMPLETE_DECISION_TIME_LIMIT"))
            raise

    def diagnostics(self):
        return dict(self._diagnostics)

    def decision_timing(self):
        return timing_summary(self.records)

    def hand_decision_timing(self):
        return timing_summary(self.hand_records)

    def close(self):
        if not self._closed:
            self._closed = True
            if self.process.is_alive():
                try:
                    self.pipe.send(dict(cmd="stop"))
                except (EOFError, OSError):
                    pass
                self.process.join(timeout=.25)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=2)
            self.pipe.close()
        return not self.process.is_alive()


def _version_snapshot(client, start_date):
    path = "/results?" + urlencode(dict(game_name="HUNL 200BB", start_date=start_date))
    data = client.transport.request("GET", path)
    if not isinstance(data, dict):
        raise ProtocolError("Malformed account results")
    version = data.get("gto_wizard_version")
    if version is not None and (type(version) is not int or version < 1):
        raise ProtocolError("Invalid opponent version")
    # Account scores and any other account fields are never used as samples.
    return dict(gto_wizard_version=version, total_hands=data.get("total_hands"),
                start_date=start_date)


class RequestGate:
    """Globally pace physical request starts without serializing HTTP waits."""
    def __init__(self, stop, deadline, *, minimum_interval=MINIMUM_REQUEST_INTERVAL_SECONDS):
        self.stop, self.deadline, self.minimum_interval = stop, deadline, minimum_interval
        self.lock = threading.Lock()
        self.last_start = None
        self.active = self.peak_active = self.started_requests = 0

    def invoke(self, operation, method, path, body=None, *, on_start=None):
        with self.lock:
            while True:
                now = time.monotonic()
                if now >= self.deadline:
                    raise TimeoutError("Benchmark wall budget exhausted before HTTP")
                if method == "POST" and self.stop.is_set():
                    raise BenchmarkCancelled("No new mutation after another worker stopped")
                delay = 0. if self.last_start is None else self.minimum_interval - (now - self.last_start)
                if delay <= 0:
                    break
                time.sleep(min(.02, delay))
            # Logging precedes admission; its I/O cannot compress the spacing
            # between actual request starts in separate threads.
            undo_admission = on_start(method, path) if on_start is not None else None
            try:
                if time.monotonic() >= self.deadline:
                    raise TimeoutError("Benchmark wall budget exhausted during HTTP admission")
                if method == "POST" and self.stop.is_set():
                    raise BenchmarkCancelled("Mutation cancelled before HTTP admission")
            except BaseException:
                # A durable reservation/intent can survive cancellation, but a
                # request rejected before this boundary was never admitted.
                if callable(undo_admission):
                    undo_admission()
                raise
            self.last_start = time.monotonic()
            self.started_requests += 1
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
        try:
            return operation(method, path, body)
        finally:
            with self.lock:
                self.active -= 1


class CoordinatedTransport:
    """Gate every physical retry of a real transport, or each mock request.

    An in-flight POST is allowed to return after cancellation. Its bounded
    authoritative recovery GET is also allowed. No subsequent POST is admitted.
    """
    def __init__(self, transport, gate, on_start):
        self.transport, self.gate = transport, gate
        self.method = None
        if isinstance(transport, JSONTransport):
            transport.deadline = gate.deadline
            original_once, original_sleep = transport._once, transport.sleep
            # The global gate replaces per-session pacing. A second sleep
            # after admission could otherwise make independent starts bunch.
            transport.min_interval = 0.

            def once(method, path, body):
                return gate.invoke(original_once, method, path, body, on_start=on_start)

            def sleep(seconds):
                # Provider busy backoff is interruptible; recovery GET backoff
                # remains bounded by the transport's experiment deadline.
                remaining = seconds
                while remaining > 0:
                    if self.method == "POST" and gate.stop.is_set():
                        raise BenchmarkCancelled("Provider retry cancelled after another worker stopped")
                    if time.monotonic() >= gate.deadline:
                        raise TimeoutError("Benchmark wall budget exhausted during HTTP backoff")
                    interval = min(.05, remaining)
                    original_sleep(interval)
                    remaining -= interval

            transport._once, transport.sleep = once, sleep
            self._request = transport.request
        else:
            self._request = lambda method, path, body=None: gate.invoke(
                transport.request, method, path, body, on_start=on_start)

    def request(self, method, path, body=None):
        self.method = method
        return self._request(method, path, body)


@dataclass
class WorkerSlot:
    index: int
    target: int
    client: object = None
    agent: object = None
    attempted: int = 0
    issued: int = 0
    completed: int = 0
    ordinal: int | None = None
    hand_id: int | None = None
    phase: str = "starting"
    stopped: bool = True
    issued_ordinals: set = field(default_factory=set)
    completed_diagnostics: dict = field(default_factory=dict)
    completed_records: list = field(default_factory=list)
    values: list = field(default_factory=list)


class OwnedHandClient:
    """Claim fresh hand identity before inference and validate each action."""
    def __init__(self, client, claim, check_owner, stop):
        self.client, self.claim, self.check_owner, self.stop = client, claim, check_owner, stop

    def __getattr__(self, name):
        return getattr(self.client, name)

    def new_hand(self):
        if self.stop.is_set():
            raise BenchmarkCancelled("No replacement hand after cancellation")
        state = self.client.new_hand()
        self.claim(state)
        return state

    def act(self, index):
        self.check_owner()
        if self.stop.is_set():
            raise BenchmarkCancelled("No action after another worker stopped")
        return self.client.act(index)


class LockedJournal:
    def __init__(self, journal, lock, worker_id):
        self.journal, self.lock, self.worker_id = journal, lock, worker_id

    def write(self, event, **data):
        with self.lock:
            self.journal.write(event, worker_id=self.worker_id, **data)


def run_benchmark(experiment, output, *, max_seconds=BENCHMARK_SECONDS,
                  smoke=False, client_factory=None, preflight=False, _worker_target=None,
                  workers=WORKERS):
    if type(workers) is not int or workers != WORKERS:
        raise ValueError("This experiment requires exactly four workers")
    if not math.isfinite(max_seconds) or max_seconds <= 0:
        raise ValueError("Invalid benchmark wall budget")
    if smoke and client_factory is None:
        raise ValueError("Smoke requires an injected offline client")
    if not smoke and _worker_target is not None:
        raise ValueError("Injected workers require offline smoke mode")
    spec, identity = verified_candidate(experiment, policy_hours=368, smoke=smoke)
    if not smoke and client_factory is None and not os.environ.get("GTO_WIZARD_API_KEY"):
        raise ValueError("Set GTO_WIZARD_API_KEY in the environment")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    deadline = started + max_seconds
    start_date = datetime.now(timezone.utc).isoformat()
    total = 8 if smoke else TOTAL_HANDS
    per_worker = total // WORKERS
    menu = tuple(load_checkpoint_payload(spec["checkpoint"])["game"]["action_menu"])
    design = dict(experiment_design(), **identity, smoke=smoke, max_seconds=max_seconds,
                  preflight_only=preflight, start_date=start_date,
                  implementation_sha256={name: sha256_file(Path(__file__).with_name(name)) for name in
                    ("advanced_gtow.py", "parallel_slumbot.py", "advanced_slumbot.py", "advanced_search.py",
                     "range_search.py", "slumbot_search_policy.py", "modicum.py", "api.py", "remote.py",
                     "play.py", "benchmark.py", "p128_benchmark.py", "benchmark_sources.py")})
    design.update(confirmation_hands=total, total_hand_cap=total, hands_per_worker=per_worker)
    write_json(output / "design.json", design)
    report = dict(design, status="STARTING", scores={"pilot": [], "main": []},
        raw={"pilot": [], "main": []}, completed_pilot_hands=0, completed_confirmation_hands=0,
        fresh_hand_attempts=0, issued_new_hands=0, unresolved_hand_attempt=False,
        unresolved_hand_attempts=[], excluded_existing_hand_ids=[], failures=[],
        version_checks=[], opponent_version_verified=False, estimate=None, raw_estimate=None,
        workers_stopped=True, search_diagnostics={}, completed_search_diagnostics={}, diagnostics_incomplete=False,
        decision_timing=empty_decision_timing(), completed_decision_timing=empty_decision_timing(),
        decision_timing_by_street=timings_by_street([]), completed_decision_timing_by_street=timings_by_street([]),
        worker_progress=[], worker_summary=[])
    write_json(output / "report.json", report)
    lock = threading.RLock()
    version_lock = threading.Lock()
    stop = threading.Event()
    gate = RequestGate(stop, deadline, minimum_interval=MINIMUM_REQUEST_INTERVAL_SECONDS)
    slots = [WorkerSlot(index=i, target=per_worker) for i in range(WORKERS)]
    settled, owners, excluded_ids = {}, {}, set()
    journal = results = decision_results = executor = None
    futures = []
    completed_since_version = 0

    def save():
        with lock:
            records = [row for slot in slots if slot.agent is not None for row in list(slot.agent.records)]
            completed_records = [row for slot in slots for row in slot.completed_records]
            search_diagnostics, completed_diagnostics = Counter(), Counter()
            summaries, progress = [], []
            for slot in slots:
                diagnostics = slot.agent.diagnostics() if slot.agent is not None else {}
                search_diagnostics.update(diagnostics)
                completed_diagnostics.update(slot.completed_diagnostics)
                worker_records = list(slot.agent.records) if slot.agent is not None else []
                state = dict(worker_id=slot.index, target_hands=slot.target,
                    attempted=slot.attempted, issued_new_hands=slot.issued, completed=slot.completed,
                    phase=slot.phase, ordinal=slot.ordinal, hand_id=slot.hand_id)
                progress.append(state)
                summaries.append(dict(state, seed=ACTION_SEED + slot.index, stopped=slot.stopped,
                    total_winnings_bb=sum(row[1] for row in slot.values),
                    total_aivat_bb=sum(row[0] for row in slot.values),
                    search_diagnostics=diagnostics, completed_search_diagnostics=dict(slot.completed_diagnostics),
                    decision_timing=timing_summary(worker_records),
                    completed_decision_timing=timing_summary(slot.completed_records),
                    decision_timing_by_street=timings_by_street(worker_records),
                    completed_decision_timing_by_street=timings_by_street(slot.completed_records),
                    diagnostics_incomplete=any(row.get("censored", False) for row in worker_records)))
            values = [settled[ordinal] for ordinal in sorted(settled)]
            report.update(wall_seconds=time.monotonic() - started,
                completed_confirmation_hands=len(values),
                fresh_hand_attempts=sum(slot.attempted for slot in slots),
                issued_new_hands=sum(slot.issued for slot in slots),
                unresolved_hand_attempt=any(slot.attempted != slot.completed for slot in slots),
                unresolved_hand_attempts=[dict(worker_id=slot.index, ordinal=slot.ordinal,
                    hand_id=slot.hand_id, phase=slot.phase,
                    creation_request_admitted=slot.ordinal in slot.issued_ordinals)
                    for slot in slots if slot.attempted != slot.completed],
                scores={"pilot": [], "main": [row[0] for row in values]},
                raw={"pilot": [], "main": [row[1] for row in values]},
                scored_hand_ordinals=sorted(settled),
                total_winnings_bb=sum(row[1] for row in values),
                total_aivat_bb=sum(row[0] for row in values),
                search_diagnostics=dict(search_diagnostics),
                completed_search_diagnostics=dict(completed_diagnostics),
                decision_timing=timing_summary(records),
                decision_timing_by_street=timings_by_street(records),
                completed_decision_timing=timing_summary(completed_records),
                completed_decision_timing_by_street=timings_by_street(completed_records),
                diagnostics_incomplete=any(row.get("censored", False) for row in records),
                worker_progress=progress, worker_summary=summaries,
                # Do not take the request gate lock while holding report lock:
                # its admission journal uses the opposite lock order.
                maximum_concurrent_http_requests_observed=gate.peak_active,
                http_requests_started=gate.started_requests)
            write_json(output / "report.json", report)

    def fail(exc, slot=None):
        with lock:
            if isinstance(exc, BenchmarkCancelled):
                return
            if isinstance(exc, SearchWorkerFailure):
                status = exc.status
            elif isinstance(exc, TimeoutError):
                status = "INCOMPLETE_TIME_LIMIT"
            elif isinstance(exc, APIError):
                status = "INCOMPLETE_PROVIDER_ERROR"
            elif isinstance(exc, (KeyboardInterrupt, SystemExit)):
                status = "INTERRUPTED"
            else:
                status = "EVALUATION_ERROR"
            if isinstance(exc, ProtocolError) and str(exc) == "Opponent engine version changed":
                status = "INVALID_OPPONENT_VERSION_CHANGE"
            failure = dict(worker_id=None if slot is None else slot.index,
                           status=status, error_type=type(exc).__name__)
            if isinstance(exc, (SearchWorkerFailure, ProtocolError, APIError)):
                failure["reason"] = str(exc)
            report["failures"].append(failure)
            if not stop.is_set() or status == "INVALID_OPPONENT_VERSION_CHANGE":
                report.update(status=status, error_type=type(exc).__name__)
                if "reason" in failure:
                    report["reason"] = failure["reason"]
            stop.set()

    def check_owner(slot):
        with lock:
            current = slot.client.current
            if current is None or owners.get(current.hand_id) != (slot.index, slot.ordinal):
                raise ProtocolError("Worker does not own the current GTO hand")

    def claim(slot, state):
        with lock:
            if state.hand_id in excluded_ids or state.hand_id in owners:
                raise ProtocolError("Duplicate or previously excluded hand identity")
            owners[state.hand_id] = (slot.index, slot.ordinal)
            slot.hand_id = state.hand_id

    def request_admitted(slot, method, path):
        if method != "POST":
            return
        with lock:
            if path == "/hands":
                if slot.ordinal is None or slot.attempted == slot.completed:
                    raise ProtocolError("New hand request has no durable reservation")
                if slot.ordinal not in slot.issued_ordinals:
                    ordinal = slot.ordinal
                    journal.write("new_hand_http_intent", worker_id=slot.index, ordinal=ordinal)
                    slot.issued_ordinals.add(ordinal)
                    slot.issued += 1

                    def undo_admission():
                        with lock:
                            slot.issued_ordinals.remove(ordinal)
                            slot.issued -= 1
                    return undo_admission
            elif path.startswith("/hands/") and path.endswith("/act"):
                check_owner(slot)
                if path != f"/hands/{slot.hand_id}/act":
                    raise ProtocolError("Action request addresses another worker's hand")
            else:
                raise ProtocolError("Unsupported GTO mutation")

    def reserve_hand(slot, attempted):
        with lock:
            if stop.is_set():
                raise BenchmarkCancelled("No reservation after another worker stopped")
            if attempted != slot.attempted + 1 or attempted > slot.target or sum(s.attempted for s in slots) >= total:
                raise ProtocolError("Global or per-worker fresh hand budget exhausted")
            slot.attempted = attempted
            slot.ordinal = slot.index * slot.target + attempted - 1
            slot.hand_id = None
            slot.phase = "new_hand"
            journal.write("hand_reserved", worker_id=slot.index, ordinal=slot.ordinal,
                          worker_attempt=attempted, global_attempt=sum(s.attempted for s in slots))
            save()

    def check_version(client, *, force=False):
        nonlocal completed_since_version
        # Only one request uses the account metadata endpoint at once, and only
        # the calling worker's own idle transport is used.
        with version_lock:
            with lock:
                if not force and (stop.is_set() or len(settled) - completed_since_version < 100):
                    return
                captured_count = len(settled)
            snapshot = _version_snapshot(client, start_date)
            with lock:
                snapshot.update(completed_confirmation_hands=captured_count)
                report["version_checks"].append(snapshot)
                completed_since_version = captured_count
                known = {row["gto_wizard_version"] for row in report["version_checks"]
                         if row["gto_wizard_version"] is not None}
                if len(known) > 1:
                    raise ProtocolError("Opponent engine version changed")

    def worker_loop(slot):
        agent, client = slot.agent, slot.client
        worker_journal = LockedJournal(journal, lock, slot.index)
        try:
            for local_ordinal in range(slot.target):
                if stop.is_set():
                    raise BenchmarkCancelled("Worker stopped before its next hand")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Benchmark wall budget exhausted")
                agent.reset_hand()
                before = agent.diagnostics()
                hand_started = time.monotonic()
                ordinal = slot.index * slot.target + local_ordinal
                score, raw = collect_hand(client, agent, worker_journal,
                    "main", "P368_advanced_search", ordinal)
                if not math.isfinite(score) or not math.isfinite(raw):
                    raise ProtocolError("Non-finite terminal score")
                # A terminal POST already in flight remains part of the sample
                # even if a different worker failed while the server computed.
                with lock:
                    check_owner(slot)
                    if ordinal != slot.ordinal or ordinal in settled:
                        raise ProtocolError("Duplicate hand settlement or ordinal")
                    settled[ordinal] = (score, raw)
                    slot.values.append((score, raw))
                    slot.completed += 1
                    slot.completed_records.extend(agent.hand_records)
                    diagnostics = agent.diagnostics()
                    slot.completed_diagnostics = diagnostics
                    delta = {key: value - before.get(key, 0.) for key, value in diagnostics.items()}
                    slot.phase = "done" if slot.completed == slot.target else "between_hands"
                    save()
                    results.write("hand_result", worker_id=slot.index, ordinal=ordinal,
                        hand_id=slot.hand_id, hero=client.current.hero, aivat_bb=score, raw_bb=raw,
                        wall_seconds=time.monotonic() - hand_started, search_diagnostics=delta,
                        decision_timing=agent.hand_decision_timing(),
                        decision_timing_by_street=timings_by_street(agent.hand_records))
                if not stop.is_set():
                    check_version(client)
        except BenchmarkCancelled:
            with lock:
                if slot.phase != "done":
                    slot.phase = "cancelled"
        except BaseException as exc:
            with lock:
                slot.phase = "failed"
            fail(exc, slot)
        finally:
            try:
                slot.stopped = agent.close()
                if not slot.stopped:
                    fail(SearchWorkerFailure("INCOMPLETE_WORKER_SHUTDOWN", "Search worker did not stop"), slot)
            except BaseException as exc:
                slot.stopped = False
                fail(exc, slot)

    try:
        journal = Journal(output / "hands.jsonl")
        results = Journal(output / "hand_results.jsonl")
        decision_results = Journal(output / "decision_times.jsonl")
        raw_clients, transport_ids = [], set()
        for slot in slots[:1] if preflight else slots:
            client = (client_factory or client_for)("gtow", menu)
            if client.provider != "gtow" or any(client is other for other in raw_clients):
                raise ValueError("Expected a distinct GTO Wizard client per worker")
            transport = client.transport
            if isinstance(transport, JSONTransport) and id(transport) in transport_ids:
                raise ValueError("Real GTO transports must be isolated per worker")
            transport_ids.add(id(transport))
            coordinated = CoordinatedTransport(transport, gate,
                lambda method, path, slot=slot: request_admitted(slot, method, path))
            client.transport = DeadlineTransport(coordinated, deadline)
            budget = HandBudget(client, slot.target,
                on_reserve=lambda attempted, slot=slot: reserve_hand(slot, attempted))
            slot.client = OwnedHandClient(budget,
                lambda state, slot=slot: claim(slot, state),
                lambda slot=slot: check_owner(slot), stop)
            raw_clients.append(client)
        # Snapshot unknown prior hands once, before any worker can create a new
        # hand; later recovery reads can legitimately contain other workers.
        pending = slots[0].client._in_progress()
        excluded_ids.update(parse_gtow(p, menu).hand_id for p in pending)
        report["excluded_existing_hand_ids"] = sorted(excluded_ids)
        check_version(slots[0].client, force=True)
        journal.write("policy", **identity, seed=ACTION_SEED, action_menu=list(menu),
                      workers=WORKERS, worker_seeds=design["worker_seeds"])
        if preflight:
            report["status"] = "PREFLIGHT_OK"
            return report
        # Environment sanitization is process-global: finish all sequential
        # spawn operations before starting any hand/HTTP coordinator threads.
        for slot in slots:
            slot.agent = SearchProcessAgent(spec, identity, deadline, worker_target=_worker_target,
                                            seed=ACTION_SEED + slot.index, cancel_event=stop)
            slot.stopped = False
            report["workers_stopped"] = False

            def record_decision(row, slot=slot):
                with lock:
                    slot.phase = "decision"
                    decision_results.write("decision_result", **row, worker_id=slot.index,
                        hand_ordinal=slot.ordinal, hand_id=slot.hand_id)
                    save()
            slot.agent.on_decision = record_decision
            slot.phase = "ready"
        report["status"] = "MAIN"
        save()
        executor = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="gtow-hand")
        futures = [executor.submit(worker_loop, slot) for slot in slots]
        for future in futures:
            future.result()
        if not stop.is_set():
            check_version(slots[0].client, force=True)
            if len(settled) != total or any(slot.completed != slot.target for slot in slots):
                raise ProtocolError("Workers stopped before completing the fixed sample")
            report["status"] = "COMPLETE"
    except BaseException as exc:
        fail(exc)
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
    finally:
        stop.set()
        # Threads finish known in-flight POSTs and cancel any next decision or
        # mutation. Real transport requests and recovery reads are bounded.
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        cleanup_errors = []
        for slot in slots:
            if slot.agent is not None:
                try:
                    slot.stopped = slot.agent.close()
                except BaseException as exc:
                    slot.stopped = False
                    cleanup_errors.append(type(exc).__name__)
        report["workers_stopped"] = all(slot.stopped for slot in slots)
        if not report["workers_stopped"]:
            report["status"] = "INCOMPLETE_WORKER_SHUTDOWN"
        if cleanup_errors:
            report["cleanup_error_types"] = cleanup_errors
        versions = [row["gto_wizard_version"] for row in report["version_checks"]
                    if row["completed_confirmation_hands"] > 0]
        known = {row["gto_wizard_version"] for row in report["version_checks"]
                 if row["gto_wizard_version"] is not None}
        report["opponent_version_verified"] = bool(versions) and None not in versions and len(known) == 1
        report["opponent_version_note"] = "Run-window account metadata only; the API does not attest a version for each hand"
        report["incomplete_sample_warning"] = (None if report["status"] in ("COMPLETE", "PREFLIGHT_OK") else
            "Missing or unfinished hands may bias partial scores; do not treat this as a completed benchmark")
        try:
            save()
            for name, source in (("estimate", "scores"), ("raw_estimate", "raw")):
                values = report[source]["main"]
                if len(values) >= 2:
                    result = estimate(values, complete=False)
                    result.update(conclusion="descriptive_absolute_benchmark", confirmatory=False,
                        full_fixed_sample=report["status"] == "COMPLETE" and len(values) == total)
                    report[name] = result
            write_json(output / "report.json", report)
        finally:
            for handle in (journal, results, decision_results):
                if handle is not None:
                    handle.close()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-seconds", type=float, default=BENCHMARK_SECONDS)
    parser.add_argument("--preflight", action="store_true", help="Authenticate and verify policy; no played hands")
    report = run_benchmark(**vars(parser.parse_args(argv)))
    print(json.dumps({key: report[key] for key in ("status", "completed_confirmation_hands",
          "estimate", "raw_estimate", "decision_timing", "workers_stopped")}, indent=2))
    if report["status"] not in ("COMPLETE", "PREFLIGHT_OK"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
