"""Pinned P368 plus corrected 60-second advanced search against GTO Wizard.

One authenticated wire session owns a fixed fresh-hand sample. A persistent
credential-free child owns search and committed beliefs; the parent can stop a
stalled native solve before any late action reaches the provider. No training,
pilot, hand replacement, or automatic experiment restart is performed.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from urllib.parse import urlencode

from .advanced_search import DEADLINE_FINALIZATION_REVISION, finalization_reserve
from .advanced_slumbot import search_configuration as _search_configuration
from .api import APIError
from .benchmark import client_for, collect_hand
from .checkpointing import load_checkpoint_payload, sha256_file
from .evaluation_stats import estimate
from .gtow_p32 import DeadlineTransport
from .p128_benchmark import HandBudget, verified_candidate
from .parallel_slumbot import _search_worker, timing_summary
from .play import Journal
from .remote import ProtocolError, parse_gtow
from .slumbot_search_policy import OPPONENT_ACTION_MODEL
from .train import write_json


EXPERIMENT = "hunl_p368_advanced_search_gtow60_v1"
TOTAL_HANDS = 8000
BENCHMARK_SECONDS = 96 * 3600
ACTION_SEED = 36813801
DECISION_SOFT_LIMIT_SECONDS = 60.
DECISION_LIMIT_SECONDS = 75.
STARTUP_SECONDS = 600.


def search_configuration():
    return _search_configuration(DECISION_SOFT_LIMIT_SECONDS)


def experiment_design():
    return dict(experiment=EXPERIMENT, policy="P368", provider="gtow",
        policy_variant="advanced_turn_river_search", game_name="HUNL 200BB",
        search_config=search_configuration(), workers=1, torch_threads=1,
        concurrent_hands=1, session_count=1, seed=ACTION_SEED,
        pilot_hands=0, confirmation_hands=TOTAL_HANDS, total_hand_cap=TOTAL_HANDS,
        fixed_sample=True, alpha=.05, primary_metric="aivat_bb", secondary_metric="raw_bb",
        interval_unit="independent fresh server hand",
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
        request_timeout_seconds=180, minimum_request_interval_seconds=.5,
        transport_retry_policy="bounded provider engine-busy retries of the same request; uncertain mutations are never blindly resent or replaced",
        opponent_version_check_scope="coarse account metadata for the run time window; no per-hand version attestation",
        interpretation="Absolute external benchmark of frozen P368 plus corrected advanced search. Historical checkpoints use different deals and may use different opponent versions; this is not a causal improvement or exploitability test.")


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


class SearchProcessAgent:
    """Inference facade accepted by the existing strict remote-hand runner."""
    def __init__(self, spec, identity, deadline, *, worker_target=None):
        if worker_target is None:
            from . import parallel_slumbot
            if (parallel_slumbot.search_configuration() != search_configuration()
                    or parallel_slumbot.DECISION_LIMIT_SECONDS != DECISION_LIMIT_SECONDS):
                raise ValueError("Shared search worker no longer matches the declared GTO experiment")
        self.deadline = deadline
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
            worker_target or _search_worker, child, spec, identity, ACTION_SEED, deadline))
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
                return action
        except BaseException as exc:
            if not recorded:
                elapsed = time.monotonic() - dispatched
                status = getattr(exc, "status", None)
                self._record(dict(elapsed_seconds=None, street=view.street, censored=True,
                    elapsed_lower_bound_seconds=elapsed,
                    outcome="watchdog" if status == "INCOMPLETE_DECISION_TIME_LIMIT" else "worker_error",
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


def run_benchmark(experiment, output, *, max_seconds=BENCHMARK_SECONDS,
                  smoke=False, client_factory=None, preflight=False, _worker_target=None):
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
    menu = tuple(load_checkpoint_payload(spec["checkpoint"])["game"]["action_menu"])
    design = dict(experiment_design(), **identity, smoke=smoke, max_seconds=max_seconds,
                  preflight_only=preflight, start_date=start_date,
                  implementation_sha256={name: sha256_file(Path(__file__).with_name(name)) for name in
                    ("advanced_gtow.py", "parallel_slumbot.py", "advanced_slumbot.py", "advanced_search.py",
                     "range_search.py", "slumbot_search_policy.py", "modicum.py", "api.py", "remote.py",
                     "play.py", "benchmark.py", "p128_benchmark.py", "benchmark_sources.py")})
    design.update(confirmation_hands=total, total_hand_cap=total)
    write_json(output / "design.json", design)
    report = dict(design, status="STARTING", scores={"pilot": [], "main": []},
        raw={"pilot": [], "main": []}, completed_pilot_hands=0, completed_confirmation_hands=0,
        fresh_hand_attempts=0, unresolved_hand_attempt=False, excluded_existing_hand_ids=[],
        version_checks=[], opponent_version_verified=False, estimate=None, raw_estimate=None,
        workers_stopped=True, search_diagnostics={}, completed_search_diagnostics={}, diagnostics_incomplete=False,
        decision_timing=empty_decision_timing(), completed_decision_timing=empty_decision_timing(),
        decision_timing_by_street=timings_by_street([]), completed_decision_timing_by_street=timings_by_street([]))
    write_json(output / "report.json", report)
    journal = results = decision_results = None
    agent = client = None
    completed_ids = set()
    completed_records = []
    ordinal = 0

    def save():
        report.update(wall_seconds=time.monotonic() - started,
            completed_confirmation_hands=len(report["scores"]["main"]),
            total_winnings_bb=sum(report["raw"]["main"]),
            total_aivat_bb=sum(report["scores"]["main"]))
        if agent is not None:
            report.update(search_diagnostics=agent.diagnostics(), decision_timing=agent.decision_timing(),
                decision_timing_by_street=timings_by_street(agent.records),
                diagnostics_incomplete=any(row.get("censored", False) for row in agent.records))
        report.update(completed_decision_timing=timing_summary(completed_records),
                      completed_decision_timing_by_street=timings_by_street(completed_records))
        write_json(output / "report.json", report)

    def reserve_hand(attempted):
        report.update(fresh_hand_attempts=attempted, unresolved_hand_attempt=True)
        save()  # Durable reservation precedes the mutating POST.

    def check_version():
        snapshot = _version_snapshot(client, start_date)
        snapshot.update(completed_confirmation_hands=len(report["scores"]["main"]))
        report["version_checks"].append(snapshot)
        known = {row["gto_wizard_version"] for row in report["version_checks"]
                 if row["gto_wizard_version"] is not None}
        if len(known) > 1:
            raise ProtocolError("Opponent engine version changed")

    try:
        journal = Journal(output / "hands.jsonl")
        results = Journal(output / "hand_results.jsonl")
        decision_results = Journal(output / "decision_times.jsonl")
        client = (client_factory or client_for)("gtow", menu)
        if client.provider != "gtow":
            raise ValueError("Expected GTO Wizard client")
        client.transport = DeadlineTransport(client.transport, deadline)
        pending = client._in_progress()
        report["excluded_existing_hand_ids"] = [parse_gtow(p, menu).hand_id for p in pending]
        completed_ids.update(report["excluded_existing_hand_ids"])
        client = HandBudget(client, total, on_reserve=reserve_hand)
        check_version()
        journal.write("policy", **identity, seed=ACTION_SEED, action_menu=list(menu))
        if preflight:
            report["status"] = "PREFLIGHT_OK"
            return report
        agent = SearchProcessAgent(spec, identity, deadline, worker_target=_worker_target)
        report["workers_stopped"] = False

        def record_decision(row):
            current = client.current
            decision_results.write("decision_result", **row, hand_ordinal=ordinal,
                                   hand_id=None if current is None else current.hand_id)
            save()
        agent.on_decision = record_decision
        report["status"] = "MAIN"
        save()
        for ordinal in range(total):
            if time.monotonic() >= deadline:
                raise TimeoutError("Benchmark wall budget exhausted")
            agent.reset_hand()
            before = agent.diagnostics()
            hand_started = time.monotonic()
            score, raw = collect_hand(client, agent, journal, "main", "P368_advanced_search", ordinal)
            if not math.isfinite(score) or not math.isfinite(raw):
                raise ProtocolError("Non-finite terminal score")
            hand_id = client.current.hand_id
            if hand_id in completed_ids:
                raise ProtocolError("Duplicate or previously excluded hand identity")
            completed_ids.add(hand_id)
            report["scores"]["main"].append(score)
            report["raw"]["main"].append(raw)
            report["unresolved_hand_attempt"] = False
            completed_records.extend(agent.hand_records)
            diagnostics = agent.diagnostics()
            report["completed_search_diagnostics"] = diagnostics
            delta = {key: value - before.get(key, 0.) for key, value in diagnostics.items()}
            save()  # Preserve a known settlement even if the analytic journal fails.
            results.write("hand_result", ordinal=ordinal, hand_id=hand_id, hero=client.current.hero,
                aivat_bb=score, raw_bb=raw, wall_seconds=time.monotonic() - hand_started,
                search_diagnostics=delta, decision_timing=agent.hand_decision_timing(),
                decision_timing_by_street=timings_by_street(agent.hand_records))
            if (ordinal + 1) % 100 == 0:
                check_version()
        check_version()
        report["status"] = "COMPLETE"
    except SearchWorkerFailure as exc:
        report.update(status=exc.status, error_type=type(exc).__name__, reason=str(exc))
    except TimeoutError:
        report["status"] = "INCOMPLETE_TIME_LIMIT"
    except APIError as exc:
        report.update(status="INCOMPLETE_PROVIDER_ERROR", error_type=type(exc).__name__, reason=str(exc))
    except (ProtocolError, ValueError, RuntimeError, OSError) as exc:
        report.update(status="EVALUATION_ERROR", error_type=type(exc).__name__)
        if isinstance(exc, ProtocolError):
            report["reason"] = str(exc)
        if str(exc) == "Opponent engine version changed":
            report["status"] = "INVALID_OPPONENT_VERSION_CHANGE"
    except BaseException:
        report["status"] = "INTERRUPTED"
        raise
    finally:
        if agent is not None:
            report["workers_stopped"] = agent.close()
        if not report["workers_stopped"]:
            report["status"] = "INCOMPLETE_WORKER_SHUTDOWN"
        versions = [row["gto_wizard_version"] for row in report["version_checks"]
                    if row["completed_confirmation_hands"] > 0]
        known = {row["gto_wizard_version"] for row in report["version_checks"]
                 if row["gto_wizard_version"] is not None}
        report["opponent_version_verified"] = bool(versions) and None not in versions and len(known) == 1
        report["opponent_version_note"] = "Run-window account metadata only; the API does not attest a version for each hand"
        report["incomplete_sample_warning"] = (None if report["status"] in ("COMPLETE", "PREFLIGHT_OK") else
            "Missing or unfinished hands may bias partial scores; do not treat this as a completed benchmark")
        for field, source in (("estimate", "scores"), ("raw_estimate", "raw")):
            values = report[source]["main"]
            if len(values) >= 2:
                result = estimate(values, complete=False)
                result.update(conclusion="descriptive_absolute_benchmark", confirmatory=False,
                    full_fixed_sample=report["status"] == "COMPLETE" and len(values) == total)
                report[field] = result
        try:
            save()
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
