"""Concurrent GTO sessions keep independent hands, actions and settlement records."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO
import json
import threading
import time
from urllib.error import HTTPError

import pytest

from hunl_escher import advanced_gtow as gtow
from hunl_escher.api import AmbiguousOutcome, GTOWizardClient, GTOWizardTransport
from hunl_escher.game import DEFAULT_ACTION_MENU, load_hunl_game
from test_advanced_slumbot import policy
from test_policy_sampling_experiment import frozen_source
from test_remote import MockServer


def independent_worker(conn, spec, identity, seed, deadline):
    """Exercise real child-process routing without making expensive search calls."""
    assert gtow.ACTION_SEED <= seed < gtow.ACTION_SEED + 4
    conn.send(dict(event="ready", policy_sha256=identity["policy_sha256"],
                   action_menu=DEFAULT_ACTION_MENU))
    decisions = resets = 0
    while True:
        command = conn.recv()
        if command["cmd"] == "stop":
            return
        assert command["cmd"] == "choose"
        resets += int(command["reset"])
        assert resets > 0
        view = command["view"]
        assert not hasattr(view, "opponent_hole_cards")
        assert not hasattr(view, "api_key")
        decisions += 1
        started = time.monotonic()
        conn.send(dict(event="decision_started", decision_id=command["decision_id"], started=started))
        conn.send(dict(event="decision_result", decision_id=command["decision_id"], action=1,
            status="returned", diagnostics=dict(decisions=decisions, resets=resets),
            record=dict(street=view.street, elapsed_seconds=time.monotonic() - started,
                        outcome="returned", over_limit=False)))


def one_failure_worker(conn, spec, identity, seed, deadline):
    """One session fails while the other three still have unsent decisions."""
    conn.send(dict(event="ready", policy_sha256=identity["policy_sha256"],
                   action_menu=DEFAULT_ACTION_MENU))
    command = conn.recv()
    if command["cmd"] == "stop":
        return
    started = time.monotonic()
    conn.send(dict(event="decision_started", decision_id=command["decision_id"], started=started))
    failure = seed == gtow.ACTION_SEED
    if not failure:
        time.sleep(.5)
    conn.send(dict(event="decision_result", decision_id=command["decision_id"], action=1,
        status="EVALUATION_ERROR" if failure else "returned", diagnostics=dict(decisions=1),
        record=dict(street=command["view"].street, elapsed_seconds=time.monotonic() - started,
                    outcome="error" if failure else "returned", over_limit=False)))
    while conn.recv()["cmd"] != "stop":
        pass


def off_menu_state():
    state = load_hunl_game().new_initial_state()
    for card in (0, 5, 10, 15):
        state.apply_action(card)
    state.apply_street_raise_to(275)
    state.apply_action(1)
    for card in (20, 25, 30):
        state.apply_action(card)
    state.apply_street_raise_to(137)
    assert state.current_player() == 0
    return state


class SharedAccount:
    """One authenticated account with independently routed real poker states.

    Each transport is bound to its caller, so an action sent for another
    worker's hand fails even when that action would happen to be legal.
    """
    def __init__(self, *, first_wave=False, off_menu=False, mode=None):
        self.lock = threading.RLock()
        self.barrier = threading.Barrier(4, timeout=15) if first_wave else None
        self.off_menu, self.mode = off_menu, mode
        self.clients, self.servers, self.owners, self.requests = [], {}, {}, []
        self.next_id = 101
        self.drop_after = self.drop_before = None
        self.duplicate_pending = None
        self.failed_new = threading.Event()
        if mode == "excluded_new_id":
            server = MockServer("gtow", seed=700)
            server.request("POST", "/hands", {"game_name": "HUNL 200BB"})
            server.number = 700
            self.servers[700], self.owners[700] = server, -1

    def factory(self, provider, menu):
        assert provider == "gtow"
        owner = len(self.clients)
        bank = self

        class Transport:
            def request(self, method, path, body=None):
                return bank.request(owner, method, path, body)

        client = GTOWizardClient("SAME_OFFLINE_ACCOUNT_KEY", action_menu=menu, transport=Transport())
        self.clients.append(client)
        return client

    def request(self, owner, method, path, body=None):
        # The blocking part deliberately occurs outside the state lock: the
        # initial four requests must genuinely overlap for this test to pass.
        if method == "POST" and path == "/hands" and self.barrier is not None:
            with self.lock:
                first = owner not in self.owners.values()
            if first:
                self.barrier.wait()
        if method == "POST" and path == "/hands" and self.mode == "uncertain_first":
            if owner == 0:
                with self.lock:
                    self.requests.append((owner, method, path, deepcopy(body)))
                self.failed_new.set()
                raise AmbiguousOutcome("Offline new-hand response lost")
            assert self.failed_new.wait(15)
            time.sleep(.1)  # Known terminal responses arrive after cancellation.

        with self.lock:
            self.requests.append((owner, method, path, deepcopy(body)))
            if path.startswith("/results?"):
                return dict(gto_wizard_version=2, total_hands=len(self.servers))
            if path.startswith("/hands/in-progress?"):
                rows = [server.payload() for server in self.servers.values()
                        if not server.state.is_terminal()]
                if self.duplicate_pending is not None:
                    rows += [deepcopy(row) for row in rows
                             if row["hand_id"] == self.duplicate_pending]
                return rows
            if method == "POST" and path == "/hands":
                hand_id = self.next_id
                self.next_id += 1
                server = MockServer("gtow", seed=hand_id, hero=0)
                if self.mode == "uncertain_first":
                    server.hero = 1
                    server.state = load_hunl_game().new_initial_state()
                    while server.state.is_chance_node():
                        server.state.apply_action(server.state.legal_actions()[0])
                    server.state.apply_action(0)
                elif self.off_menu:
                    server.state = off_menu_state()
                else:
                    server.request(method, path, body)
                server.number = hand_id
                self.servers[hand_id], self.owners[hand_id] = server, owner
                payload = server.payload()
                if self.mode == "duplicate_new_id":
                    payload["hand_id"] = 101
                elif self.mode == "excluded_new_id":
                    payload["hand_id"] = 700
                return payload
            assert method == "POST" and path.endswith("/act")
            hand_id = int(path.split("/")[2])
            assert self.owners[hand_id] == owner, "Action crossed worker hand ownership"
            if self.drop_before == hand_id:
                self.drop_before = None
                raise AmbiguousOutcome("Offline uncertain unsent action")
            payload = self.servers[hand_id].request(method, path, body)
            if self.drop_after == hand_id:
                self.drop_after = None
                raise AmbiguousOutcome("Offline applied action response lost")
            return payload


def make_clients(account):
    return [account.factory("gtow", DEFAULT_ACTION_MENU) for _ in range(4)]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def run_parallel(policy, tmp_path, monkeypatch, account, *, worker=independent_worker):
    # This suite tests ownership and cancellation, not provider pacing.
    monkeypatch.setattr(gtow, "MINIMUM_REQUEST_INTERVAL_SECONDS", 0.)
    return gtow.run_benchmark(policy, tmp_path, smoke=True,
        client_factory=account.factory, _worker_target=worker)


def test_four_same_account_hands_keep_exact_off_menu_actions_and_ownership():
    account = SharedAccount(first_wave=True, off_menu=True)
    clients = make_clients(account)
    with ThreadPoolExecutor(max_workers=4) as pool:
        opened = list(pool.map(lambda client: client.new_hand(), clients))
        assert len({hand.hand_id for hand in opened}) == 4
        assert all(hand.action(4) == ("b", 961) for hand in opened)
        assert all(hand.view.native_actions[4] == 1236 for hand in opened)
        advanced = list(pool.map(lambda client: client.act(4), clients))
    assert [hand.hand_id for hand in advanced] == [hand.hand_id for hand in opened]
    assert all(client.current is after for client, after in zip(clients, advanced))
    acts = [entry for entry in account.requests if entry[2].endswith("/act")]
    assert len(acts) == 4
    assert all(body == {"action": "b", "amount": 961} for _, _, _, body in acts)
    assert len({owner for owner, _, _, _ in acts}) == 4


@pytest.mark.parametrize("ambiguous", ["applied", "not_applied", "duplicate_match"])
def test_recovery_matches_only_owned_hand_among_four_unfinished_hands(ambiguous):
    account = SharedAccount(off_menu=True)
    clients = make_clients(account)
    opened = [client.new_hand() for client in clients]
    victim = clients[2]
    hand_id = opened[2].hand_id
    if ambiguous == "not_applied":
        account.drop_before = hand_id
    else:
        account.drop_after = hand_id
    if ambiguous == "duplicate_match":
        account.duplicate_pending = hand_id
    if ambiguous == "applied":
        after = victim.act(4)
        assert after.hand_id == hand_id and victim.recoveries == 1
        assert after.history != opened[2].history
    else:
        with pytest.raises(AmbiguousOutcome):
            victim.act(4)
        with pytest.raises(AmbiguousOutcome, match="Session stopped"):
            victim.act(4)
    assert all(client.current == opened[index] for index, client in enumerate(clients) if index != 2)
    acts = [entry for entry in account.requests if entry[2].endswith("/act")]
    assert len(acts) == 1 and acts[0][0] == 2  # Never replay an uncertain POST.


def test_parallel_runner_owns_four_sessions_and_exact_global_fixed_sample(policy, tmp_path, monkeypatch):
    account = SharedAccount(first_wave=True)
    output = tmp_path / "four-owned-sessions"
    report = run_parallel(policy, output, monkeypatch, account)
    assert report["status"] == "COMPLETE" and report["workers_stopped"]
    assert report["workers"] == report["session_count"] == 4
    assert len(account.clients) == len({id(client) for client in account.clients}) == 4
    assert report["fresh_hand_attempts"] == report["completed_confirmation_hands"] == 8
    assert len([request for request in account.requests if request[2] == "/hands"]) == 8
    hands = rows(output / "hand_results.jsonl")
    assert sorted(row["ordinal"] for row in hands) == list(range(8))
    assert len({row["hand_id"] for row in hands}) == 8
    assert sorted(report["scores"]["main"]) == sorted(row["aivat_bb"] for row in hands)
    assert sorted(report["raw"]["main"]) == sorted(row["raw_bb"] for row in hands)
    assert report["search_diagnostics"]["resets"] == 8
    assert all(sum(owner == slot for owner in account.owners.values()) == 2 for slot in range(4))


def test_parallel_uncertain_new_hand_retains_already_inflight_settlements(policy, tmp_path, monkeypatch):
    account = SharedAccount(first_wave=True, mode="uncertain_first")
    output = tmp_path / "uncertain-first"
    report = run_parallel(policy, output, monkeypatch, account)
    assert report["status"] == "INCOMPLETE_PROVIDER_ERROR" and report["workers_stopped"]
    assert report["fresh_hand_attempts"] == 4
    assert report["completed_confirmation_hands"] == 3
    assert report["unresolved_hand_attempt"] and report["incomplete_sample_warning"]
    assert report["raw"]["main"] == [.5] * 3
    assert report["scores"]["main"] == [.635] * 3
    assert len(rows(output / "hand_results.jsonl")) == 3
    assert not report["estimate"]["full_fixed_sample"]
    assert len([request for request in account.requests if request[2] == "/hands"]) == 4
    assert not any(request[2].endswith("/act") for request in account.requests)


@pytest.mark.parametrize("mode", ["duplicate_new_id", "excluded_new_id"])
def test_duplicate_hand_identity_never_reaches_two_workers_or_scores_twice(policy, tmp_path, monkeypatch, mode):
    account = SharedAccount(first_wave=True, mode=mode)
    output = tmp_path / "duplicate-identity"
    report = run_parallel(policy, output, monkeypatch, account)
    assert report["status"] == "EVALUATION_ERROR" and report["workers_stopped"]
    hands = rows(output / "hand_results.jsonl")
    assert len(hands) <= 1
    assert report["completed_confirmation_hands"] == len(hands)
    assert len({row["hand_id"] for row in hands}) == len(hands)
    owners_that_acted = {owner for owner, _, path, _ in account.requests if path.endswith("/act")}
    assert len(owners_that_acted) <= 1
    if mode == "excluded_new_id":
        assert report["excluded_existing_hand_ids"] == [700]
        assert not owners_that_acted and not hands


def test_worker_failure_cancels_other_unsent_actions_without_replacement(policy, tmp_path, monkeypatch):
    account = SharedAccount(first_wave=True)
    output = tmp_path / "cancel-unsent"
    report = run_parallel(policy, output, monkeypatch, account, worker=one_failure_worker)
    assert report["status"] == "EVALUATION_ERROR" and report["workers_stopped"]
    assert report["fresh_hand_attempts"] == 4
    assert report["completed_confirmation_hands"] == 0
    assert report["unresolved_hand_attempt"]
    assert not any(request[2].endswith("/act") for request in account.requests)
    assert len([request for request in account.requests if request[2] == "/hands"]) == 4


def coordinated_wire(gate, opener, *, on_start=lambda method, path: None):
    raw = GTOWizardTransport("https://offline.invalid", min_interval=0,
                            headers={"X-API-Key": "OFFLINE_NOT_SENT"})
    raw.opener = opener
    return gtow.CoordinatedTransport(raw, gate, on_start)


def test_provider_busy_retry_cannot_send_another_mutation_after_stop():
    stop = threading.Event()
    gate = gtow.RequestGate(stop, time.monotonic() + 10, minimum_interval=0.)

    class BusyOpener:
        calls = 0

        def open(self, request, timeout):
            self.calls += 1
            stop.set()  # Another worker failed while this HTTP request was active.
            raise HTTPError(request.full_url, 503, "busy", {}, BytesIO(b"{}"))

    opener = BusyOpener()
    wire = coordinated_wire(gate, opener)
    with pytest.raises(gtow.BenchmarkCancelled):
        wire.request("POST", "/hands/101/act", {"action": "c"})
    assert opener.calls == gate.started_requests == 1
    assert wire.transport.busy_retries == 1
    assert gate.active == 0


def test_global_request_pacing_allows_four_overlapping_responses():
    gate = gtow.RequestGate(threading.Event(), time.monotonic() + 10, minimum_interval=.03)
    lock = threading.Lock()
    barrier = threading.Barrier(4, timeout=5)
    starts = []

    class DelayedOpener:
        def open(self, request, timeout):
            with lock:
                starts.append(time.monotonic())
            barrier.wait()  # Responses must overlap, despite globally paced starts.
            return BytesIO(b"{}")

    wires = [coordinated_wire(gate, DelayedOpener()) for _ in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda wire: wire.request("POST", "/hands", {}), wires))
    assert responses == [{}] * 4
    assert gate.started_requests == 4 and gate.peak_active == 4 and gate.active == 0
    starts.sort()
    assert all(later - earlier >= .025 for earlier, later in zip(starts, starts[1:]))


def test_no_mutation_after_stop_but_authoritative_recovery_get_remains_available():
    stop = threading.Event()
    gate = gtow.RequestGate(stop, time.monotonic() + 10, minimum_interval=0.)

    class Opener:
        methods = []

        def open(self, request, timeout):
            self.methods.append(request.get_method())
            return BytesIO(b"[]")

    opener = Opener()
    wire = coordinated_wire(gate, opener)
    stop.set()
    with pytest.raises(gtow.BenchmarkCancelled):
        wire.request("POST", "/hands/101/act", {"action": "c"})
    assert wire.request("GET", "/hands/in-progress?game_name=HUNL+200BB") == []
    assert opener.methods == ["GET"]


def test_request_admission_rechecks_deadline_after_durable_bookkeeping():
    gate = gtow.RequestGate(threading.Event(), time.monotonic() + 10, minimum_interval=0.)

    class Opener:
        calls = 0

        def open(self, request, timeout):
            self.calls += 1
            return BytesIO(b"{}")

    def bookkeeping_uses_last_budget(method, path):
        # Deterministically model slow fsync crossing the global wall deadline.
        gate.deadline = time.monotonic() - 1

    opener = Opener()
    wire = coordinated_wire(gate, opener, on_start=bookkeeping_uses_last_budget)
    with pytest.raises((TimeoutError, AmbiguousOutcome)):
        wire.request("POST", "/hands", {})
    assert opener.calls == gate.started_requests == 0


def test_parent_watchdog_rejection_counts_even_when_child_compute_finished_under_limit():
    summary = gtow.timing_summary([dict(elapsed_seconds=59.9, parent_elapsed_seconds=75.1,
        outcome="parent_watchdog_rejection", over_limit=True, censored=False, street=2)])
    assert summary["count"] == summary["failed_count"] == 1
    assert summary["returned_count"] == 0
    assert summary["over_limit_count"] == summary["parent_watchdog_rejection_count"] == 1
    assert summary["mean_seconds"] == 59.9  # Keep measured compute distinct from the rejection reason.


@pytest.mark.parametrize("reason", ["stop", "deadline"])
def test_cancelled_admission_rolls_back_issued_count_but_keeps_reservation(reason):
    stop = threading.Event()
    gate = gtow.RequestGate(stop, time.monotonic() + 10, minimum_interval=0.)
    accounting = dict(reserved=1, issued=0, undone=0, calls=0)

    def intent(method, path):
        accounting["issued"] += 1
        if reason == "stop":
            stop.set()
        else:
            gate.deadline = time.monotonic() - 1

        def undo():
            accounting["issued"] -= 1
            accounting["undone"] += 1
        return undo

    def operation(method, path, body):
        accounting["calls"] += 1

    with pytest.raises((gtow.BenchmarkCancelled, TimeoutError)):
        gate.invoke(operation, "POST", "/hands", {}, on_start=intent)
    assert accounting == dict(reserved=1, issued=0, undone=1, calls=0)
    assert gate.started_requests == gate.active == 0


@pytest.mark.parametrize("reason", ["stop", "deadline"])
def test_cancelled_retry_does_not_undo_an_already_admitted_hand(reason):
    stop = threading.Event()
    gate = gtow.RequestGate(stop, time.monotonic() + 10, minimum_interval=0.)
    accounting = dict(issued=0, undone=0, calls=0)

    def intent(method, path):
        if accounting["issued"]:
            # A busy retry belongs to the same reserved hand; it does not add
            # another issued hand and cannot undo the initial physical request.
            if reason == "stop":
                stop.set()
            else:
                gate.deadline = time.monotonic() - 1
            return None
        accounting["issued"] += 1

        def undo():
            accounting["issued"] -= 1
            accounting["undone"] += 1
        return undo

    def operation(method, path, body):
        accounting["calls"] += 1
        return {"busy": True}

    assert gate.invoke(operation, "POST", "/hands", {}, on_start=intent) == {"busy": True}
    with pytest.raises((gtow.BenchmarkCancelled, TimeoutError)):
        gate.invoke(operation, "POST", "/hands", {}, on_start=intent)
    assert accounting == dict(issued=1, undone=0, calls=1)
    assert gate.started_requests == 1 and gate.active == 0
