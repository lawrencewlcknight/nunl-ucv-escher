"""Real GTO wire adapters with isolated search processes and strict accounting."""
import json
import os
import copy
import threading
import time
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from hunl_escher import advanced_gtow as gtow
from hunl_escher.api import AmbiguousOutcome, GTOWizardClient
from hunl_escher.game import DEFAULT_ACTION_MENU
from test_advanced_slumbot import policy
from test_policy_sampling_experiment import frozen_source
from test_gtow_p32 import Server, factory


def cheap_worker(conn, spec, identity, seed, deadline):
    assert "GTO_WIZARD_API_KEY" not in os.environ
    assert all(os.environ.get(name) == "1" for name in
               ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))
    assert gtow.ACTION_SEED <= seed < gtow.ACTION_SEED + 4
    conn.send(dict(event="ready", policy_sha256=identity["policy_sha256"], action_menu=DEFAULT_ACTION_MENU))
    decisions = resets = 0
    while True:
        command = conn.recv()
        if command["cmd"] == "stop":
            return
        view = command["view"]
        assert not hasattr(view, "opponent_hole_cards") and not hasattr(view, "api_key")
        resets += int(command["reset"])
        assert resets > 0
        decisions += 1
        started = time.monotonic()
        conn.send(dict(event="decision_started", decision_id=command["decision_id"], started=started))
        conn.send(dict(event="decision_result", decision_id=command["decision_id"], action=1,
            status="returned", error_type=None, diagnostics=dict(decisions=decisions, resets=resets),
            record=dict(street=view.street, elapsed_seconds=time.monotonic() - started,
                        outcome="returned", over_limit=False)))


def stalled_worker(conn, spec, identity, seed, deadline):
    conn.send(dict(event="ready", policy_sha256=identity["policy_sha256"], action_menu=DEFAULT_ACTION_MENU))
    command = conn.recv()
    conn.send(dict(event="decision_started", decision_id=command["decision_id"], started=time.monotonic()))
    time.sleep(30)


def bad_identity_worker(conn, spec, identity, seed, deadline):
    conn.send(dict(event="ready", policy_sha256="wrong", action_menu=DEFAULT_ACTION_MENU))
    conn.close()


def late_result_worker(conn, spec, identity, seed, deadline):
    conn.send(dict(event="ready", policy_sha256=identity["policy_sha256"], action_menu=DEFAULT_ACTION_MENU))
    command = conn.recv()
    conn.send(dict(event="decision_started", decision_id=command["decision_id"], started=time.monotonic()))
    conn.send(dict(event="decision_result", decision_id=command["decision_id"], action=1,
        status="returned", diagnostics=dict(decisions=1),
        record=dict(street=command["view"].street, elapsed_seconds=75., outcome="returned")))
    time.sleep(30)


def illegal_result_worker(conn, spec, identity, seed, deadline):
    conn.send(dict(event="ready", policy_sha256=identity["policy_sha256"], action_menu=DEFAULT_ACTION_MENU))
    command = conn.recv()
    conn.send(dict(event="decision_started", decision_id=command["decision_id"], started=time.monotonic()))
    conn.send(dict(event="decision_result", decision_id=command["decision_id"], action=99,
        status="returned", diagnostics=dict(decisions=1),
        record=dict(street=command["view"].street, elapsed_seconds=.001, outcome="returned")))
    time.sleep(30)


class ImmediateFold(Server):
    def __init__(self):
        super().__init__()
        self.hero = 1

    def advance(self):
        while self.state.is_chance_node():
            self.state.apply_action(int(self.rng.choice(self.state.legal_actions())))
        self.state.apply_action(0)


def read_rows(output, name):
    return [json.loads(row) for row in (output / name).read_text().splitlines()]


class ThreadedServer:
    """One fake account with four isolated games and globally unique IDs."""
    def __init__(self, template):
        self.template = template
        self.servers, self.clients = [], []
        self.requests = template.requests
        self.lock = threading.RLock()
        self.starts = 0
        self.initial_number = template.number

    def factory(self, provider, menu):
        index = len(self.servers)
        server = copy.copy(self.template)
        server.requests = []
        if index:
            server.number, server.state = 0, None
        self.servers.append(server)
        account = self

        class Transport:
            def request(self, method, path, body=None):
                with account.lock:
                    account.requests.append((method, path, body))
                    if path.startswith('/results?'):
                        account.template.version_calls += 1
                        return dict(gto_wizard_version=2 + int(
                            account.template.version_change and account.template.version_calls > 1),
                            total_hands=account.starts)
                    if method == 'GET':
                        return [account.payload(i, s.payload()) for i, s in enumerate(account.servers)
                                if s.state is not None and not s.state.is_terminal()]
                    if path == '/hands':
                        account.starts += 1
                        if account.starts == getattr(account.template, 'fail_start_number', None):
                            raise AmbiguousOutcome('controlled uncertain hand start')
                        payload = server.request(method, path, body)
                        account.template.number = account.initial_number + account.starts
                    else:
                        local_id = int(path.split('/')[2]) - index * 10000
                        payload = server.request(method, f'/hands/{local_id}/act', body)
                    return account.payload(index, payload)

        client = GTOWizardClient(action_menu=menu, transport=Transport())
        self.clients.append(client)
        return client

    def payload(self, index, payload):
        payload = dict(payload)
        if not getattr(self.template, 'duplicate_ids', False):
            payload['hand_id'] += index * 10000
        return payload


def parallel_factory(server):
    account = ThreadedServer(server)
    return account.factory


@pytest.fixture(autouse=True)
def fast_offline_request_spacing(monkeypatch):
    # The global gate itself is covered with a controlled clock in its tests.
    monkeypatch.setattr(gtow, 'MINIMUM_REQUEST_INTERVAL_SECONDS', 0., raising=False)


def offline_run(policy, output, server, **kwargs):
    return gtow.run_benchmark(policy, output, smoke=True, client_factory=parallel_factory(server),
                             _worker_target=kwargs.pop("_worker_target", cheap_worker), **kwargs)


def test_complete_real_wire_sample_has_distinct_aivat_raw_and_durable_metadata(policy, tmp_path, monkeypatch):
    monkeypatch.setenv("GTO_WIZARD_API_KEY", "PARENT_ONLY_TEST_KEY")
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "3")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    output = tmp_path / "complete"

    class ReservedServer(Server):
        def request(self, method, path, body=None):
            if method == "POST" and path == "/hands":
                saved = json.loads((output / "report.json").read_text())
                assert saved["unresolved_hand_attempt"]
                assert saved["fresh_hand_attempts"] >= self.number + 1
            return super().request(method, path, body)

    server = ReservedServer()
    report = offline_run(policy, output, server)
    assert report["status"] == "COMPLETE" and report["workers_stopped"]
    assert report["fresh_hand_attempts"] == report["completed_confirmation_hands"] == 8
    assert report["confirmation_hands"] == report["total_hand_cap"] == 8
    assert report["completed_pilot_hands"] == 0 and not report["unresolved_hand_attempt"]
    assert report["workers"] == report["session_count"] == report["concurrent_hands"] == 4
    assert report["primary_metric"] == "aivat_bb" and report["secondary_metric"] == "raw_bb"
    assert report["opponent_version_verified"]
    assert report["search_config"]["max_decision_seconds"] == 60
    assert report["deadline_finalization_revision"] >= 2
    assert report["decision_limit_seconds"] == 75
    assert report["solver_finalization_reserve_max_seconds"] == .5
    assert not report["search_config"]["early_search_enabled"]
    assert report["search_diagnostics"]["resets"] == 8
    assert report["search_diagnostics"] == report["completed_search_diagnostics"]
    assert report["decision_timing"] == report["completed_decision_timing"]
    assert report["decision_timing"]["returned_count"] == report["decision_timing"]["count"] == 32
    assert sum(s["count"] for s in report["decision_timing_by_street"].values()) == 32
    hands, decisions = read_rows(output, "hand_results.jsonl"), read_rows(output, "decision_times.jsonl")
    assert len(hands) == 8 and len(decisions) == 32
    # The audit journal records completion order; the report uses fixed sample
    # ordinals so scheduling cannot change the correspondence between scores.
    hands.sort(key=lambda row: row["ordinal"])
    assert report["scored_hand_ordinals"] == [row["ordinal"] for row in hands]
    assert report["scores"]["main"] == [h["aivat_bb"] for h in hands]
    assert report["raw"]["main"] == [h["raw_bb"] for h in hands]
    assert report["scores"]["main"] != report["raw"]["main"]
    assert report["estimate"]["full_fixed_sample"] and report["raw_estimate"]["full_fixed_sample"]
    assert report["estimate"]["observations"] == [8]
    assert not report["estimate"]["confirmatory"]
    assert report["total_winnings_bb"] == sum(report["raw"]["main"])
    assert json.loads((output / "report.json").read_text()) == report
    assert os.environ["GTO_WIZARD_API_KEY"] == "PARENT_ONLY_TEST_KEY"
    assert os.environ["OMP_NUM_THREADS"] == "7"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "3"
    assert "MKL_NUM_THREADS" not in os.environ
    assert "PARENT_ONLY_TEST_KEY" not in "\n".join(p.read_text() for p in output.glob("*.json*"))
    for method, path, _ in server.requests:
        if path.startswith("/results?"):
            assert parse_qs(urlsplit(path).query)["start_date"] == [report["start_date"]]


def test_preflight_uses_authenticated_reads_without_worker_or_hands(policy, tmp_path, monkeypatch):
    monkeypatch.setattr(gtow, "SearchProcessAgent", lambda *a, **k: pytest.fail("preflight started search"))
    server = Server(pending=True)
    report = offline_run(policy, tmp_path / "preflight", server, preflight=True)
    assert report["status"] == "PREFLIGHT_OK" and report["workers_stopped"]
    assert report["excluded_existing_hand_ids"] == [1]
    assert report["fresh_hand_attempts"] == report["completed_confirmation_hands"] == 0
    assert all(method == "GET" for method, _, _ in server.requests)


def test_existing_unknown_hand_is_excluded_not_resumed(policy, tmp_path):
    server = Server(pending=True)
    report = offline_run(policy, tmp_path / "pending", server)
    assert report["status"] == "COMPLETE" and report["excluded_existing_hand_ids"] == [1]
    assert server.number == 9 and report["fresh_hand_attempts"] == 8
    assert all(h["hand_id"] != 1 for h in read_rows(tmp_path / "pending", "hand_results.jsonl"))


@pytest.mark.parametrize("target,status", [(stalled_worker, "INCOMPLETE_DECISION_TIME_LIMIT"),
    (late_result_worker, "INCOMPLETE_DECISION_TIME_LIMIT"),
    (illegal_result_worker, "INCOMPLETE_WORKER_FAILURE")])
def test_parent_rejects_stalled_late_or_illegal_action_and_stops_child(policy, tmp_path, monkeypatch, target, status):
    if target == stalled_worker:
        monkeypatch.setattr(gtow, "DECISION_LIMIT_SECONDS", .1)
    server = Server()
    output = tmp_path / target.__name__
    report = offline_run(policy, output, server, _worker_target=target)
    assert report["status"] == status and report["workers_stopped"]
    assert 1 <= report["fresh_hand_attempts"] <= 4 and report["completed_confirmation_hands"] == 0
    assert report["unresolved_hand_attempt"] and report["incomplete_sample_warning"]
    assert not any(path.endswith("/act") for _, path, _ in server.requests)
    assert 1 <= report["decision_timing"]["attempt_count"] <= 4
    if target == stalled_worker:
        assert report["diagnostics_incomplete"]
        assert report["decision_timing"]["censored_watchdog_count"] >= 1
        assert report["decision_timing"]["mean_seconds"] is None
    else:
        assert report["decision_timing"]["count"] >= 1
        assert report["decision_timing"]["failed_count"] >= 1


def test_worker_identity_failure_precedes_first_mutation(policy, tmp_path):
    server = Server()
    report = offline_run(policy, tmp_path / "bad-worker", server, _worker_target=bad_identity_worker)
    assert report["status"] == "INCOMPLETE_WORKER_FAILURE" and report["workers_stopped"]
    assert not any(method == "POST" for method, _, _ in server.requests)
    assert report["fresh_hand_attempts"] == 0


def test_uncertain_new_hand_never_retried_or_counted_as_zero(policy, tmp_path):
    server = Server(ambiguous=True)
    report = offline_run(policy, tmp_path / "ambiguous", server)
    assert report["status"] == "INCOMPLETE_PROVIDER_ERROR" and report["workers_stopped"]
    assert 1 <= report["fresh_hand_attempts"] <= 4 and report["completed_confirmation_hands"] == 0
    assert report["estimate"] is report["raw_estimate"] is None
    posts = [r for r in server.requests if r[0] == "POST"]
    assert 1 <= len(posts) <= 4 and all(path == '/hands' for _, path, _ in posts)
    assert report["unresolved_hand_attempt"]


def test_incomplete_scores_remain_exact_and_unfinished_hand_is_not_replaced(policy, tmp_path):
    server = ImmediateFold()
    server.fail_start_number = 4
    report = offline_run(policy, tmp_path / "partial", server)
    assert report["status"] == "INCOMPLETE_PROVIDER_ERROR" and report["workers_stopped"]
    completed = report["completed_confirmation_hands"]
    assert 3 <= completed <= 6
    assert completed < report["fresh_hand_attempts"] <= completed + 4
    assert report["raw"]["main"] == [.5] * completed
    assert report["scores"]["main"] == [.635] * completed
    assert report["estimate"]["observations"] == [completed] and not report["estimate"]["full_fixed_sample"]
    assert report["decision_timing"]["count"] == 0


def test_changed_opponent_version_invalidates_pool(policy, tmp_path):
    report = offline_run(policy, tmp_path / "version-change", Server(version_change=True))
    assert report["status"] == "INVALID_OPPONENT_VERSION_CHANGE" and report["workers_stopped"]
    assert report["completed_confirmation_hands"] == 8
    assert not report["opponent_version_verified"] and not report["estimate"]["full_fixed_sample"]


@pytest.mark.parametrize("mode", ["missing_aivat", "duplicate_id"])
def test_missing_adjustment_or_duplicate_identity_not_scored(policy, tmp_path, mode):
    class Invalid(ImmediateFold):
        def payload(self):
            payload = super().payload()
            if mode == "missing_aivat":
                payload["game_state"]["aivat_score"] = None
            else:
                payload["hand_id"] = 1
            return payload
    server = Invalid()
    server.duplicate_ids = mode == 'duplicate_id'
    report = offline_run(policy, tmp_path / mode, server)
    assert report["status"] == "EVALUATION_ERROR" and report["workers_stopped"]
    assert report["completed_confirmation_hands"] == int(mode == "duplicate_id")
    assert 1 + int(mode == "duplicate_id") <= report["fresh_hand_attempts"] <= 5
    assert report["unresolved_hand_attempt"]


def test_policy_hash_failure_and_test_hooks_never_reach_network(policy, tmp_path):
    server = Server()
    with pytest.raises(ValueError, match="offline"):
        gtow.run_benchmark(policy, tmp_path / "not-smoke", client_factory=factory(server), _worker_target=cheap_worker)
    with pytest.raises(ValueError, match="offline"):
        gtow.run_benchmark(policy, tmp_path / "live-smoke", smoke=True)
    (policy / "P368.pkl").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Policy hash"):
        offline_run(policy, tmp_path / "bad-policy", server)
    assert not server.requests


def test_analytic_write_failure_preserves_known_settlement_and_stops_worker(policy, tmp_path, monkeypatch):
    original = gtow.Journal.write
    def fail(self, event, **data):
        if event == "hand_result":
            raise OSError("controlled analytic write failure")
        return original(self, event, **data)
    monkeypatch.setattr(gtow.Journal, "write", fail)
    report = offline_run(policy, tmp_path / "io-error", ImmediateFold())
    assert report["status"] == "EVALUATION_ERROR" and report["workers_stopped"]
    assert 1 <= report["completed_confirmation_hands"] <= report["fresh_hand_attempts"] <= 4
    assert report["raw"]["main"] == [.5] * report["completed_confirmation_hands"]


def test_real_spawned_agent_uses_pinned_checkpoint_and_returns_legal_preflop_action(policy, monkeypatch):
    from test_remote import decision
    monkeypatch.setenv("GTO_WIZARD_API_KEY", "NEVER_IN_CHILD")
    spec, identity = gtow.verified_candidate(policy, policy_hours=368, smoke=True)
    agent = gtow.SearchProcessAgent(spec, identity, time.monotonic() + 60)
    try:
        agent.reset_hand()
        view = decision().decision_view()
        action = agent.choose(view)
        assert view.legal_mask[action]
        assert agent.diagnostics()["blueprint_street_decisions"] == 1
        assert agent.decision_timing()["returned_count"] == 1
        assert agent.action_menu == DEFAULT_ACTION_MENU
    finally:
        assert agent.close()
    assert os.environ["GTO_WIZARD_API_KEY"] == "NEVER_IN_CHILD"


def test_timing_summaries_use_individual_decisions_and_separate_censored_attempts():
    rows = [dict(elapsed_seconds=s, street=i % 4, outcome="returned") for i, s in enumerate([1., 3., 10., 30.])]
    rows.append(dict(elapsed_seconds=None, street=2, outcome="watchdog", censored=True))
    summary = gtow.timing_summary(rows)
    assert summary["mean_seconds"] == 11 and summary["median_seconds"] == 6.5
    assert summary["min_seconds"] == 1 and summary["max_seconds"] == 30
    assert summary["censored_watchdog_count"] == 1 and summary["attempt_count"] == 5
    assert sum(s["attempt_count"] for s in gtow.timings_by_street(rows).values()) == 5


def test_production_loop_reserves_exactly_8000_hands_with_memory_only_client(policy, tmp_path, monkeypatch):
    """Production cap and ordering, with I/O and inference replaced, not the loop."""
    spec, identity = gtow.verified_candidate(policy, policy_hours=368, smoke=True)
    monkeypatch.delenv("GTO_WIZARD_API_KEY", raising=False)
    monkeypatch.setattr(gtow, "verified_candidate", lambda *a, **k: (spec, identity))
    persisted, analytic_rows, closed = {}, [], []

    def write(path, data):
        if path.name == "report.json":
            persisted.update(attempted=data["fresh_hand_attempts"],
                completed=len(data["scores"]["main"]), unresolved=data["unresolved_hand_attempt"])
    monkeypatch.setattr(gtow, "write_json", write)

    class Journal:
        def __init__(self, path):
            pass
        def write(self, event, **row):
            if event == "hand_result":
                analytic_rows.append(row["ordinal"])
        def close(self):
            pass
    monkeypatch.setattr(gtow, "Journal", Journal)

    class Agent:
        def __init__(self, *a, **k):
            self.records, self.hand_records = [], []
            self.closed = False
        def reset_hand(self):
            pass
        def diagnostics(self):
            return {}
        def decision_timing(self):
            return gtow.empty_decision_timing()
        hand_decision_timing = decision_timing
        def close(self):
            if not self.closed:
                closed.append(True)
                self.closed = True
            return True
    monkeypatch.setattr(gtow, "SearchProcessAgent", Agent)

    clients = []
    request_lock = threading.Lock()

    class Client:
        provider = "gtow"
        def __init__(self):
            self.index = len(clients)
            clients.append(self)
            self.number = 0
            self.current = None
            self.transport = SimpleNamespace(request=lambda *a, **k: dict(
                gto_wizard_version=2, total_hands=self.number))
        def _in_progress(self):
            return []
        def new_hand(self):
            with request_lock:
                self.number += 1
                issued = sum(c.number for c in clients)
                assert persisted['attempted'] >= issued and persisted['unresolved']
                assert self.number <= 2000 and issued <= 8000
            self.current = SimpleNamespace(hand_id=self.index * 2000 + self.number, hero=0, terminal=True)
            return self.current

    def settle(client, agent, journal, phase, label, ordinal):
        assert phase == "main"
        client.new_hand()
        return .1, .05
    monkeypatch.setattr(gtow, "collect_hand", settle)
    report = gtow.run_benchmark(policy, tmp_path / "production-cap", client_factory=lambda *a: Client())
    assert report["status"] == "COMPLETE" and report["workers_stopped"]
    assert report["confirmation_hands"] == report["total_hand_cap"] == report["fresh_hand_attempts"] == 8000
    assert report["completed_confirmation_hands"] == sum(c.number for c in clients) == 8000
    assert len(clients) == 4 and all(c.number == 2000 for c in clients)
    assert report["completed_pilot_hands"] == 0 and report["scores"]["pilot"] == []
    assert sorted(analytic_rows) == list(range(8000)) and closed == [True] * 4
    assert report["estimate"]["full_fixed_sample"] and report["raw_estimate"]["full_fixed_sample"]
