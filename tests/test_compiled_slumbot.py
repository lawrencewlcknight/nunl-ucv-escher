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



@pytest.fixture(autouse=True)
def coordinator_preflight(monkeypatch):
    from hunl_escher import compiled_slumbot as compiled
    monkeypatch.setattr(compiled, 'verify_compiled_backend',
        lambda: dict(status='VERIFIED', offline_fixture=True))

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
    from hunl_escher import compiled_slumbot as parallel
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
    """Three actual Slumbot adapters see distinct, rotating mock session tokens."""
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
                assert slot < 3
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


def test_three_spawned_workers_pool_hands_and_exact_timing_without_credentials(policy, tmp_path, monkeypatch):
    from hunl_escher import compiled_slumbot as parallel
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
    assert len(server.servers) == 3
    assert sorted(s.number for s in server.servers) == [2, 3, 3]
    assert server.maximum_active == 1 and len(server.thread_ids) == 1
    assert report['search_config']['max_decision_seconds'] == 60
    assert report['decision_limit_seconds'] == 75
    assert report['concurrent_hands'] == 3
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
    assert sorted(r['hand_id'] for r in hands) == [1] * 3 + [2] * 3 + [3] * 2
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
    from hunl_escher import compiled_slumbot as parallel
    output = tmp_path / 'partial'
    server = Sessions(failed_path=failed_path)
    report = parallel.run_benchmark(policy, output, smoke=True, transport=server,
                                    _worker_target=cheap_worker)
    assert report['status'] == 'INCOMPLETE_PROVIDER_ERROR'
    assert server.failed and server.requests[-1][1].endswith(failed_path)
    assert report['fresh_hand_attempts'] == sum(s.number for s in server.servers)
    assert report['completed_confirmation_hands'] < report['fresh_hand_attempts'] <= 3
    assert report['incomplete_sample_warning']
    assert report['unresolved_hand_attempt']
    assert report['estimate'] is None or not report['estimate']['full_fixed_sample']
    assert server.maximum_active == 1


@pytest.mark.parametrize('target', [bad_hash_worker, dead_worker])
def test_worker_identity_or_startup_failure_cannot_start_any_provider_hand(policy, tmp_path, monkeypatch, target):
    from hunl_escher import compiled_slumbot as parallel
    monkeypatch.setattr(parallel, 'STARTUP_SECONDS', 10.)
    server = Sessions()
    report = parallel.run_benchmark(policy, tmp_path / target.__name__, smoke=True,
                                    transport=server, _worker_target=target)
    assert report['status'] != 'COMPLETE'
    assert not server.requests
    assert report['fresh_hand_attempts'] == report['completed_confirmation_hands'] == 0


def test_parent_watchdog_terminates_stalled_native_decision_without_sending_action(policy, tmp_path, monkeypatch):
    from hunl_escher import compiled_slumbot as parallel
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
    from hunl_escher import compiled_slumbot as parallel
    with pytest.raises(ValueError):
        parallel.run_benchmark(policy, tmp_path / 'production', transport=Sessions(),
                               _worker_target=cheap_worker)
    assert not (tmp_path / 'production').exists()


def test_real_worker_loads_verified_policy_and_returns_legal_preflop_action(policy):
    from hunl_escher import compiled_slumbot as parallel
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
        if ready['cpu_affinity'] is None:
            assert ready['cpu_affinity_mode'] == 'unavailable_offline'
        else:
            assert len(ready['cpu_affinity']) == 24
            assert ready['cpu_affinity_mode'] == 'shared_24_vcpu_pool'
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
    from hunl_escher import compiled_slumbot as parallel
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
    assert len(wire.servers) == 3 and len(starts) > 8
    assert min(np.diff(starts)) >= .5 - 1e-12


def test_permanent_journal_failure_still_stops_all_spawned_workers(policy, tmp_path, monkeypatch):
    from hunl_escher import compiled_slumbot as parallel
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
    from hunl_escher import compiled_slumbot as parallel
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
    assert report['fresh_hand_attempts'] == 3
    assert report['unresolved_hand_attempt'] and report['workers_stopped']
    hand_rows = rows(output, 'hand_results.jsonl')
    assert len(hand_rows) == 1
    assert report['raw']['main'] == [hand_rows[0]['raw_bb']]
    assert report['completed_decision_timing']['count'] == 1
    assert len([1 for _, path, _ in server.requests if path.endswith('/act')]) == 1


def test_fixed_production_allocation_covers_4000_hands_exactly():
    from hunl_escher.compiled_slumbot_config import worker_targets
    from hunl_escher import compiled_slumbot as compiled
    targets = worker_targets()
    assert targets == (1334, 1333, 1333)
    ordinals = [sum(targets[:worker]) + local
                for worker, target in enumerate(targets) for local in range(target)]
    assert ordinals == list(range(4000))
    assert worker_targets(8) == (3, 3, 2)
    design = compiled.experiment_design()
    assert design['confirmation_hands'] == design['total_hand_cap'] == 4000
    assert design['pilot_hands'] == 0
    assert compiled.WORKERS == 3
    assert compiled.BENCHMARK_SECONDS == 86400
    assert compiled.search_configuration()['solver_threads'] == 16
    assert compiled.search_configuration()['late_iterations'] == 65536


def test_full_production_count_uses_three_unequal_quotas_and_no_extra_hands(policy, tmp_path, monkeypatch):
    """Exercise the 4,000-hand branch offline; server folds every opening hand."""
    from concurrent.futures import Future
    from hunl_escher import compiled_slumbot as compiled
    from hunl_escher.p128_benchmark import verified_candidate
    from test_remote import decision, synthetic_payloads
    spec, identity = verified_candidate(policy, policy_hours=368, smoke=True)
    monkeypatch.setattr(compiled, 'verified_candidate', lambda *a, **k: (spec, identity))
    monkeypatch.setattr(compiled, '_search_worker', cheap_worker)
    events = []
    class MemoryJournal:
        def __init__(self, path): self.name = path.name
        def write(self, event, **data): events.append((self.name, event, data))
        def close(self): pass
    monkeypatch.setattr(compiled, 'Journal', MemoryJournal)
    monkeypatch.setattr(compiled, 'write_json', lambda *a, **k: None)
    # HTTP is deliberately synchronous for fast quota coverage. The separate
    # normal-worker tests retain the real serial executor and token rotation.
    class ImmediateExecutor:
        def __init__(self, **kwargs): pass
        def submit(self, fn, *args):
            future = Future()
            try: future.set_result(fn(*args))
            except Exception as exc: future.set_exception(exc)
            return future
        def shutdown(self, **kwargs): pass
    monkeypatch.setattr(compiled, 'ThreadPoolExecutor', ImmediateExecutor)
    original_sleep = time.sleep
    monkeypatch.setattr(compiled.time, 'sleep', lambda seconds: original_sleep(.0001))
    state = decision()
    state.apply_action(0)
    payload, _ = synthetic_payloads(state, 1)
    class TerminalWire:
        def __init__(self): self.counts = {}
        def request(self, method, path, body=None):
            assert method == 'POST' and path.endswith('/new_hand')
            token = body.get('token')
            if token is None:
                token = str(len(self.counts))
                self.counts[token] = 0
            self.counts[token] += 1
            return dict(payload, token=token)
    wire = TerminalWire()
    monkeypatch.setattr(compiled, 'JSONTransport', lambda *a, **k: wire)
    report = compiled.run_benchmark(policy, tmp_path / 'full-count')
    assert report['status'] == 'COMPLETE' and report['workers_stopped']
    assert report['fresh_hand_attempts'] == report['completed_confirmation_hands'] == 4000
    assert sorted(wire.counts.values()) == [1333, 1333, 1334]
    hands = [row for name, event, row in events if event == 'hand_result']
    assert sorted(row['ordinal'] for row in hands) == list(range(4000))
    assert len({(row['worker_id'], row['hand_id']) for row in hands}) == 4000
    assert report['decision_timing']['count'] == 0
    assert report['estimate']['full_fixed_sample']


@pytest.mark.parametrize('error', [ValueError, AssertionError])
def test_native_preflight_failure_never_opens_a_session(policy, tmp_path, monkeypatch, error):
    from hunl_escher import compiled_slumbot as compiled
    def failed():
        raise error('native backend mismatch')
    monkeypatch.setattr(compiled, 'verify_compiled_backend', failed)
    wire = Sessions()
    report = compiled.run_benchmark(policy, tmp_path / 'preflight', smoke=True,
                                   transport=wire, _worker_target=cheap_worker)
    assert report['status'] == 'EVALUATION_ERROR'
    assert report['error_type'] == error.__name__
    assert report['workers_stopped']
    assert not report['play_started']
    assert report['fresh_hand_attempts'] == 0
    assert not wire.requests


@pytest.mark.parametrize('stage', ['identity', 'native'])
def test_all_setup_consumes_benchmark_budget_before_workers_or_http(policy, tmp_path, monkeypatch, stage):
    from hunl_escher import compiled_slumbot as compiled
    from hunl_escher.p128_benchmark import verified_candidate
    spec, identity = verified_candidate(policy, policy_hours=368, smoke=True)
    clock = [100.]
    monkeypatch.setattr(compiled.time, 'monotonic', lambda: clock[0])
    def identity_check(*args, **kwargs):
        if stage == 'identity': clock[0] += 2.
        return spec, identity
    def native_check():
        assert stage == 'native', 'Exhausted identity budget must skip native setup'
        clock[0] += 2.
        return dict(status='VERIFIED')
    monkeypatch.setattr(compiled, 'verified_candidate', identity_check)
    monkeypatch.setattr(compiled, 'verify_compiled_backend', native_check)
    monkeypatch.setattr(compiled.mp, 'get_context', lambda *a: pytest.fail('No workers after setup exhaustion'))
    wire = Sessions()
    report = compiled.run_benchmark(policy, tmp_path / stage, max_seconds=1., smoke=True,
                                   transport=wire, _worker_target=cheap_worker)
    assert report['status'] == 'INCOMPLETE_SETUP_TIME_LIMIT'
    assert report['wall_seconds'] == 2.
    assert report['workers_stopped']
    assert report['fresh_hand_attempts'] == report['completed_confirmation_hands'] == 0
    assert not wire.requests


def test_native_preflight_requires_explicit_verified_status(policy, tmp_path, monkeypatch):
    from hunl_escher import compiled_slumbot as compiled
    monkeypatch.setattr(compiled, 'verify_compiled_backend', lambda: dict(status='FAILED'))
    wire = Sessions()
    report = compiled.run_benchmark(policy, tmp_path / 'invalid-preflight', smoke=True,
                                   transport=wire, _worker_target=cheap_worker)
    assert report['status'] == 'EVALUATION_ERROR'
    assert report['workers_stopped'] and report['fresh_hand_attempts'] == 0
    assert not wire.requests


def test_gauges_use_max_while_learning_counters_sum():
    from hunl_escher.compiled_slumbot import diagnostic_delta, merge_diagnostics
    baseline = dict(late_completed_iterations=100, parallel_backend_peak_threads=16,
                    parallel_backend_working_bytes=1000)
    current = dict(late_completed_iterations=140, parallel_backend_peak_threads=16,
                   parallel_backend_working_bytes=2000)
    delta = diagnostic_delta(current, baseline)
    assert delta == dict(late_completed_iterations=40, parallel_backend_peak_threads=16,
                         parallel_backend_working_bytes=2000)
    pooled = {}
    merge_diagnostics(pooled, baseline)
    merge_diagnostics(pooled, current)
    assert pooled == dict(late_completed_iterations=240, parallel_backend_peak_threads=16,
                          parallel_backend_working_bytes=2000)
    with pytest.raises(ValueError):
        merge_diagnostics(pooled, dict(counter=float('nan')))


def test_cpu_and_solver_rates_use_matching_wall_samples_and_streets():
    from hunl_escher.compiled_slumbot import timing_summary, timing_by_street
    measured = [dict(elapsed_seconds=2., cpu_seconds=12., street=2, outcome='returned',
                     completed_solver_iterations=100, solver_seconds=1.),
                dict(elapsed_seconds=4., cpu_seconds=12., street=3, outcome='returned',
                     completed_solver_iterations=200, solver_seconds=2.),
                dict(elapsed_seconds=None, street=3, outcome='watchdog', censored=True)]
    result = timing_summary(measured)
    assert result['effective_cores'] == 4.
    assert result['cpu_seconds_total'] == 24.
    assert result['solver_iterations_per_second'] == 100.
    assert result['median_seconds'] == 3.
    assert result['censored_count'] == 1
    streets = timing_by_street(measured)
    assert streets['turn']['effective_cores'] == 6.
    assert streets['river']['effective_cores'] == 3.
    assert streets['preflop']['count'] == 0


@pytest.mark.parametrize('available', [set(range(10, 58)), set(range(7, 112, 3))])
def test_linux_affinity_is_shared_and_verified(monkeypatch, available):
    from hunl_escher import compiled_slumbot as compiled
    selected = []
    current = [available]
    monkeypatch.setattr(compiled.os, 'sched_getaffinity', lambda pid: current[0], raising=False)
    def assign(pid, cpus):
        selected.append(list(cpus))
        current[0] = set(cpus)
    monkeypatch.setattr(compiled.os, 'sched_setaffinity', assign, raising=False)
    for index in range(3):
        current[0] = available
        assert compiled.pin_worker_affinity(index) == sorted(available)[:24]
    assert selected == [sorted(available)[:24]] * 3
    assert len(set().union(*map(set, selected))) == 24
    assert compiled.CPU_AFFINITY_MODE == 'shared_24_vcpu_pool'
    assert compiled.search_configuration()['solver_threads'] == 16
    current[0] = set(range(23))
    with pytest.raises(RuntimeError, match='24'):
        compiled.pin_worker_affinity(0)


def test_linux_affinity_verification_rejects_unapplied_assignment(monkeypatch):
    from hunl_escher import compiled_slumbot as compiled
    monkeypatch.setattr(compiled.os, 'sched_getaffinity', lambda pid: set(range(48)), raising=False)
    monkeypatch.setattr(compiled.os, 'sched_setaffinity', lambda pid, cpus: None, raising=False)
    with pytest.raises(RuntimeError, match='Unable to establish'):
        compiled.pin_worker_affinity(1)


def test_affinity_remains_optional_for_offline_macos(monkeypatch):
    from hunl_escher import compiled_slumbot as compiled
    monkeypatch.delattr(compiled.os, 'sched_getaffinity', raising=False)
    assert compiled.pin_worker_affinity(0) is None
