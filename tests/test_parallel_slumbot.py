"""Offline multi-session accounting and out-of-process decision supervision."""
from copy import deepcopy
import json
import multiprocessing as mp
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np
import pytest

from hunl_escher.api import AmbiguousOutcome, JSONTransport
from hunl_escher.game import DEFAULT_ACTION_MENU, load_hunl_game
from test_advanced_slumbot import policy
from test_policy_sampling_experiment import frozen_source
from test_remote import MockServer


def cheap_worker(conn, spec, identity, seed, deadline):
    """Spawn-safe deterministic policy; the real wire adapter remains in use."""
    conn.send(dict(event='ready', action_menu=DEFAULT_ACTION_MENU,
                   policy_sha256=identity['policy_sha256']))
    decisions = resets = 0
    try:
        while True:
            command = conn.recv()
            if command['cmd'] == 'stop':
                return
            assert command['cmd'] == 'choose'
            resets += int(command['reset'])
            assert resets > 0
            view = command['view']
            assert not hasattr(view, 'token') and not hasattr(view, 'opponent_hole_cards')
            started = time.monotonic()
            conn.send(dict(event='decision_started', decision_id=command['decision_id'],
                           started=started))
            decisions += 1
            conn.send(dict(event='decision_result', decision_id=command['decision_id'],
                action=1, record=dict(elapsed_seconds=time.monotonic() - started,
                    street=view.street, outcome='returned', over_limit=False),
                diagnostics=dict(decisions=decisions, resets=resets), error_type=None,
                status='returned'))
    except EOFError:
        pass
    finally:
        conn.close()


def bad_hash_worker(conn, spec, identity, seed, deadline):
    conn.send(dict(event='ready', action_menu=DEFAULT_ACTION_MENU,
                   policy_sha256='wrong-hash'))
    conn.close()


def dead_worker(conn, spec, identity, seed, deadline):
    conn.close()


def stalled_worker(conn, spec, identity, seed, deadline):
    conn.send(dict(event='ready', action_menu=DEFAULT_ACTION_MENU,
                   policy_sha256=identity['policy_sha256']))
    try:
        command = conn.recv()
        conn.send(dict(event='decision_started', decision_id=command['decision_id'],
                       started=time.monotonic()))
        time.sleep(30)
    finally:
        conn.close()


def fail_during_settlement_worker(conn, spec, identity, seed, deadline):
    from hunl_escher import parallel_slumbot as parallel
    conn.send(dict(event='ready', action_menu=DEFAULT_ACTION_MENU,
                   policy_sha256=identity['policy_sha256']))
    try:
        command = conn.recv()
        started = time.monotonic()
        conn.send(dict(event='decision_started', decision_id=command['decision_id'], started=started))
        first_worker = seed == parallel.ACTION_SEED
        if first_worker:
            marker = Path(spec['checkpoint']).parent / 'settlement-in-flight'
            end = time.monotonic() + 10
            while not marker.exists() and time.monotonic() < end:
                time.sleep(.002)
            assert marker.exists()
        conn.send(dict(event='decision_result', decision_id=command['decision_id'],
            action=None if first_worker else 0,
            record=dict(elapsed_seconds=time.monotonic() - started, street=0,
                        outcome='error' if first_worker else 'returned', over_limit=False),
            diagnostics=dict(decisions=1), error_type='SimulatedFailure' if first_worker else None,
            status='EVALUATION_ERROR' if first_worker else 'returned'))
        while conn.recv()['cmd'] != 'stop':
            pass
    except EOFError:
        pass
    finally:
        conn.close()


class Sessions:
    """Four actual Slumbot adapters see distinct, rotating mock session tokens."""
    deadline = None

    def __init__(self, *, failed_path=None, output=None, hero=None):
        self.servers = []
        self.requests = []
        self.failed_path = failed_path
        self.failed = False
        self.output = output
        self.hero = hero
        self.active = 0
        self.maximum_active = 0
        self.thread_ids = set()

    def request(self, method, path, body=None):
        self.active += 1
        self.maximum_active = max(self.maximum_active, self.active)
        assert self.active == 1, 'All sessions must share one serial HTTP executor'
        self.thread_ids.add(threading.get_ident())
        try:
            self.requests.append((method, path, deepcopy(body)))
            assert method == 'POST' and 'login' not in path
            body = deepcopy(body)
            token = body.get('token')
            if token is None:
                assert path.endswith('/new_hand')
                slot = len(self.servers)
                assert slot < 4
                self.servers.append(MockServer('slumbot', seed=700 + slot,
                    hero=slot % 2 if self.hero is None else self.hero))
            else:
                prefix, token = token.split('|', 1)
                slot = int(prefix.removeprefix('SESSION_'))
                body['token'] = token
            if self.output is not None and path.endswith('/new_hand'):
                # Before the provider can mutate, a durable local reservation
                # must expose the attempted hand even if this response is lost.
                text = '\n'.join(p.read_text() for p in self.output.glob('*.json*'))
                assert 'request_new_hand' in text or 'hand_reserved' in text or 'reservation' in text
            response = self.servers[slot].request(method, path, body)
            response['token'] = f'SESSION_{slot}|' + response['token']
            if not self.failed and self.failed_path and path.endswith(self.failed_path):
                self.failed = True
                raise AmbiguousOutcome('simulated lost response after mutation')
            return response
        finally:
            self.active -= 1


def rows(output, name):
    return [json.loads(line) for line in (output / name).read_text().splitlines()]


def test_four_spawned_workers_pool_hands_and_exact_timing_without_credentials(policy, tmp_path, monkeypatch):
    from hunl_escher import parallel_slumbot as parallel
    monkeypatch.setenv('SLUMBOT_USERNAME', 'UNUSED_PRIVATE_USERNAME')
    monkeypatch.setenv('SLUMBOT_PASSWORD', 'UNUSED_PRIVATE_PASSWORD')
    output = tmp_path / 'parallel'
    server = Sessions(output=output)
    report = parallel.run_benchmark(policy, output, smoke=True, transport=server,
                                    _worker_target=cheap_worker)
    assert report['status'] == 'COMPLETE'
    assert report['fresh_hand_attempts'] == report['completed_confirmation_hands'] == 8
    assert report['total_hand_cap'] == 8
    assert report['completed_pilot_hands'] == 0
    assert len(server.servers) == 4
    assert [s.number for s in server.servers] == [2] * 4
    assert server.maximum_active == 1 and len(server.thread_ids) == 1
    assert report['search_config']['max_decision_seconds'] == 60
    assert report['decision_limit_seconds'] == 75
    assert report['concurrent_hands'] == 4
    assert not report['opponent_version_verified']
    assert report['estimate']['observations'] == [8]
    assert report['estimate']['full_fixed_sample']
    assert report['estimate'] == report['raw_estimate']
    assert not report['estimate']['confirmatory']

    hands = rows(output, 'hand_results.jsonl')
    timings = rows(output, 'decision_times.jsonl')
    assert len(hands) == 8
    assert sorted(r['ordinal'] for r in hands) == list(range(8))
    assert len({(r['worker_id'], r['hand_id']) for r in hands}) == 8
    assert sorted(r['hand_id'] for r in hands) == [1] * 4 + [2] * 4
    assert report['total_winnings_bb'] == sum(r['raw_bb'] for r in hands)
    assert report['search_diagnostics']['resets'] == 8
    assert report['search_diagnostics']['decisions'] == len(timings)
    assert report['completed_search_diagnostics'] == report['search_diagnostics']
    measured = [r['elapsed_seconds'] for r in timings]
    summary = report['decision_timing']
    assert summary['count'] == len(timings)
    assert summary['mean_seconds'] == pytest.approx(np.mean(measured))
    assert summary['median_seconds'] == pytest.approx(np.median(measured))
    assert summary['min_seconds'] == min(measured)
    assert summary['max_seconds'] == max(measured)
    assert report['completed_decision_timing'] == summary

    def all_keys(value):
        if isinstance(value, dict):
            return set(value) | set().union(*(all_keys(v) for v in value.values()))
        if isinstance(value, list):
            return set().union(*(all_keys(v) for v in value))
        return set()

    for name in ('report.json', 'design.json', 'hand_results.jsonl', 'decision_times.jsonl'):
        text = (output / name).read_text()
        for forbidden in ('SECRET_TOKEN', 'UNUSED_PRIVATE'):
            assert forbidden not in text
        documents = [json.loads(line) for line in text.splitlines()] if name.endswith('.jsonl') else [json.loads(text)]
        assert not all_keys(documents) & {'hole_cards', 'board_cards', 'public_history', 'token', 'password'}
    assert not any('SECRET_TOKEN' in p.read_text() for p in output.glob('*.json*'))
    assert json.loads((output / 'report.json').read_text()) == report
    with pytest.raises(FileExistsError):
        parallel.run_benchmark(policy, output, smoke=True, transport=server, _worker_target=cheap_worker)


@pytest.mark.parametrize('failed_path', ['/new_hand', '/act'])
def test_unknown_mutation_stops_every_session_without_retry_or_replacement(policy, tmp_path, failed_path):
    from hunl_escher import parallel_slumbot as parallel
    output = tmp_path / 'partial'
    server = Sessions(failed_path=failed_path)
    report = parallel.run_benchmark(policy, output, smoke=True, transport=server,
                                    _worker_target=cheap_worker)
    assert report['status'] == 'INCOMPLETE_PROVIDER_ERROR'
    assert server.failed and server.requests[-1][1].endswith(failed_path)
    assert report['fresh_hand_attempts'] == sum(s.number for s in server.servers)
    assert report['completed_confirmation_hands'] < report['fresh_hand_attempts'] <= 4
    assert report['incomplete_sample_warning']
    assert report['unresolved_hand_attempt']
    assert report['estimate'] is None or not report['estimate']['full_fixed_sample']
    assert server.maximum_active == 1


@pytest.mark.parametrize('target', [bad_hash_worker, dead_worker])
def test_worker_identity_or_startup_failure_cannot_start_any_provider_hand(policy, tmp_path, monkeypatch, target):
    from hunl_escher import parallel_slumbot as parallel
    monkeypatch.setattr(parallel, 'STARTUP_SECONDS', 10.)
    server = Sessions()
    report = parallel.run_benchmark(policy, tmp_path / target.__name__, smoke=True,
                                    transport=server, _worker_target=target)
    assert report['status'] != 'COMPLETE'
    assert not server.requests
    assert report['fresh_hand_attempts'] == report['completed_confirmation_hands'] == 0


def test_parent_watchdog_terminates_stalled_native_decision_without_sending_action(policy, tmp_path, monkeypatch):
    from hunl_escher import parallel_slumbot as parallel
    monkeypatch.setattr(parallel, 'DECISION_LIMIT_SECONDS', .1)
    server = Sessions()
    started = time.monotonic()
    report = parallel.run_benchmark(policy, tmp_path / 'stalled', smoke=True,
                                    transport=server, _worker_target=stalled_worker)
    assert time.monotonic() - started < 20
    assert report['status'] == 'INCOMPLETE_DECISION_TIME_LIMIT'
    assert report['unresolved_hand_attempt']
    assert report['completed_confirmation_hands'] == 0
    assert not any(path.endswith('/act') for _, path, _ in server.requests)
    assert report['decision_timing']['censored_count'] >= 1
    assert report['decision_timing']['attempt_count'] >= 1
    assert report['workers_stopped']


def test_test_hooks_cannot_change_production_protocol(policy, tmp_path):
    from hunl_escher import parallel_slumbot as parallel
    with pytest.raises(ValueError):
        parallel.run_benchmark(policy, tmp_path / 'production', transport=Sessions(),
                               _worker_target=cheap_worker)
    assert not (tmp_path / 'production').exists()


def test_real_worker_loads_verified_policy_and_returns_legal_preflop_action(policy):
    from hunl_escher import parallel_slumbot as parallel
    from hunl_escher.p128_benchmark import verified_candidate
    spec, identity = verified_candidate(policy, policy_hours=368, smoke=True)
    context = mp.get_context('spawn')
    parent, child = context.Pipe()
    worker = context.Process(target=parallel._search_worker,
        args=(child, spec, identity, parallel.ACTION_SEED, time.monotonic() + 60))
    worker.start()
    child.close()
    try:
        assert parent.poll(20)
        ready = parent.recv()
        assert ready['event'] == 'ready'
        assert ready['policy_sha256'] == identity['policy_sha256']
        state = load_hunl_game().new_initial_state()
        for card in (0, 5, 10, 15):
            state.apply_action(card)
        parent.send(dict(cmd='choose', decision_id=1, reset=True, view=state.decision_view()))
        assert parent.poll(10)
        assert parent.recv()['event'] == 'decision_started'
        assert parent.poll(10)
        result = parent.recv()
        assert result['event'] == 'decision_result' and result['status'] == 'returned'
        assert result['action'] in state.legal_actions()
        assert result['record']['street'] == 0
        assert 0 <= result['record']['elapsed_seconds'] < 60
        assert result['diagnostics']['decisions'] == 1
        parent.send(dict(cmd='stop'))
        worker.join(5)
        assert not worker.is_alive()
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
        parent.close()


def test_all_sessions_share_minimum_request_spacing(policy, tmp_path):
    from hunl_escher import parallel_slumbot as parallel
    clock = [0.]
    starts = []
    wire = Sessions()

    class Response:
        def __init__(self, data):
            self.data = data

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, limit):
            return json.dumps(self.data).encode()

    def open_request(request, timeout):
        starts.append(clock[0])
        data = wire.request(request.method, urlsplit(request.full_url).path,
                            json.loads(request.data))
        clock[0] += .1
        return Response(data)

    transport = JSONTransport('https://slumbot.com', min_interval=.5,
        clock=lambda: clock[0], sleep=lambda delay: clock.__setitem__(0, clock[0] + delay))
    transport.opener = SimpleNamespace(open=open_request)
    report = parallel.run_benchmark(policy, tmp_path / 'spacing', smoke=True,
                                    transport=transport, _worker_target=cheap_worker)
    assert report['status'] == 'COMPLETE'
    assert len(wire.servers) == 4 and len(starts) > 8
    assert min(np.diff(starts)) >= .5 - 1e-12


def test_permanent_journal_failure_still_stops_all_spawned_workers(policy, tmp_path, monkeypatch):
    from hunl_escher import parallel_slumbot as parallel
    original = parallel.Journal
    previous = {p.pid for p in mp.active_children()}

    class BrokenJournal(original):
        def __init__(self, path):
            self.break_writes = path.name == 'decision_times.jsonl'
            super().__init__(path)

        def write(self, event, **data):
            if self.break_writes:
                raise OSError('simulated persistent filesystem failure')
            return super().write(event, **data)

    monkeypatch.setattr(parallel, 'Journal', BrokenJournal)
    leftovers = []
    try:
        try:
            report = parallel.run_benchmark(policy, tmp_path / 'broken-journal', smoke=True,
                                            transport=Sessions(), _worker_target=cheap_worker)
        except OSError:
            pass  # A failed disk may prevent a final report, but cannot prevent cleanup.
        else:
            assert report['status'] != 'COMPLETE' and report['workers_stopped']
        leftovers = [p for p in mp.active_children() if p.pid not in previous]
        assert not leftovers
    finally:
        for process in leftovers:
            process.terminate()
            process.join(5)


def test_inflight_known_terminal_result_is_retained_after_other_worker_fails(policy, tmp_path):
    from hunl_escher import parallel_slumbot as parallel
    marker = policy / 'settlement-in-flight'

    class SlowSettlement(Sessions):
        def request(self, method, path, body=None):
            response = super().request(method, path, body)
            if path.endswith('/act'):
                marker.write_text('terminal mutation has happened')
                time.sleep(.2)
            return response

    server = SlowSettlement(hero=0)
    output = tmp_path / 'settlement'
    report = parallel.run_benchmark(policy, output, smoke=True, transport=server,
                                    _worker_target=fail_during_settlement_worker)
    assert report['status'] == 'EVALUATION_ERROR'
    assert report['completed_confirmation_hands'] == 1
    assert report['fresh_hand_attempts'] == 4
    assert report['unresolved_hand_attempt'] and report['workers_stopped']
    hand_rows = rows(output, 'hand_results.jsonl')
    assert len(hand_rows) == 1
    assert report['raw']['main'] == [hand_rows[0]['raw_bb']]
    assert report['completed_decision_timing']['count'] == 1
    assert len([1 for _, path, _ in server.requests if path.endswith('/act')]) == 1
