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
from hunl_escher.combined_flop_slumbot import verify_combined_backend as spawned_backend_verification
from test_advanced_slumbot import policy
from test_policy_sampling_experiment import frozen_source
from test_remote import MockServer



@pytest.fixture(autouse=True)
def coordinator_preflight(monkeypatch):
    from hunl_escher import combined_flop_slumbot as compiled
    monkeypatch.setattr(compiled, 'verify_combined_backend',
        lambda **kwargs: dict(status='VERIFIED', workers_stopped=True, offline_fixture=True))
    monkeypatch.setattr(compiled, 'run_preflight',
        lambda *a, **k: dict(status='PASS', workers_stopped=True, admission_gate_passed=True,
                            cpu_sets=[list(range(i * 12, (i + 1) * 12)) for i in range(4)],
                            checkpoint_sha256=compiled.sha256_file(a[0]),
                            search_configuration=compiled.search_configuration(), rollout_cleanup_verified=True))

def cheap_worker(conn, spec, identity, seed, deadline, cpu_set):
    """Spawn-safe deterministic policy; the real wire adapter remains in use."""
    import os
    if hasattr(os, 'setsid'):
        os.setsid()
    conn.send(dict(event='ready', action_menu=DEFAULT_ACTION_MENU,
                   policy_sha256=identity['policy_sha256'], cpu_affinity=cpu_set,
                   process_group=os.getpid(), rollout_worker_pids=list(range(10000, 10010))))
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


def bad_hash_worker(conn, spec, identity, seed, deadline, cpu_set):
    conn.send(dict(event='ready', action_menu=DEFAULT_ACTION_MENU,
                   policy_sha256='wrong-hash'))
    conn.close()


def dead_worker(conn, spec, identity, seed, deadline, cpu_set):
    conn.close()


def stalled_worker(conn, spec, identity, seed, deadline, cpu_set):
    conn.send(dict(event='ready', action_menu=DEFAULT_ACTION_MENU,
                   policy_sha256=identity['policy_sha256'], cpu_affinity=cpu_set))
    try:
        command = conn.recv()
        conn.send(dict(event='decision_started', decision_id=command['decision_id'],
                       started=time.monotonic()))
        time.sleep(30)
    finally:
        conn.close()


def fail_during_settlement_worker(conn, spec, identity, seed, deadline, cpu_set):
    from hunl_escher import combined_flop_slumbot as parallel
    conn.send(dict(event='ready', action_menu=DEFAULT_ACTION_MENU,
                   policy_sha256=identity['policy_sha256'], cpu_affinity=cpu_set))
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
    from hunl_escher import combined_flop_slumbot as parallel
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
    assert sum(s.number for s in server.servers) == 8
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
    for worker in range(4):
        numbers = sorted(r['hand_id'] for r in hands if r['worker_id'] == worker)
        assert numbers == list(range(1, len(numbers) + 1))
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
    from hunl_escher import combined_flop_slumbot as parallel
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
    from hunl_escher import combined_flop_slumbot as parallel
    monkeypatch.setattr(parallel, 'STARTUP_SECONDS', 10.)
    server = Sessions()
    report = parallel.run_benchmark(policy, tmp_path / target.__name__, smoke=True,
                                    transport=server, _worker_target=target)
    assert report['status'] != 'COMPLETE'
    assert not server.requests
    assert report['fresh_hand_attempts'] == report['completed_confirmation_hands'] == 0


def test_parent_watchdog_terminates_stalled_native_decision_without_sending_action(policy, tmp_path, monkeypatch):
    from hunl_escher import combined_flop_slumbot as parallel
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
    from hunl_escher import combined_flop_slumbot as parallel
    with pytest.raises(ValueError):
        parallel.run_benchmark(policy, tmp_path / 'production', transport=Sessions(),
                               _worker_target=cheap_worker)
    assert not (tmp_path / 'production').exists()



def test_all_sessions_share_minimum_request_spacing(policy, tmp_path):
    from hunl_escher import combined_flop_slumbot as parallel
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
    from hunl_escher import combined_flop_slumbot as parallel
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
    from hunl_escher import combined_flop_slumbot as parallel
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


def test_production_design_uses_four_isolated_12_thread_sessions():
    from hunl_escher import combined_flop_slumbot as combined
    design = combined.experiment_design()
    assert design['confirmation_hands'] == design['total_hand_cap'] == 4000
    assert design['pilot_hands'] == 0
    assert combined.WORKERS == 4
    assert combined.BENCHMARK_SECONDS == 18 * 3600
    assert combined.search_configuration()['solver_threads'] == 12
    assert combined.search_configuration()['late_iterations'] == 1048576


def test_full_production_count_uses_dynamic_global_queue_and_no_extra_hands(policy, tmp_path, monkeypatch):
    """Exercise the 4,000-hand branch offline; server folds every opening hand."""
    from concurrent.futures import Future
    from hunl_escher import combined_flop_slumbot as compiled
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
    assert sum(wire.counts.values()) == 4000 and len(wire.counts) == 4
    hands = [row for name, event, row in events if event == 'hand_result']
    assert sorted(row['ordinal'] for row in hands) == list(range(4000))
    assert len({(row['worker_id'], row['hand_id']) for row in hands}) == 4000
    assert report['decision_timing']['count'] == 0
    assert report['estimate']['full_fixed_sample']


@pytest.mark.parametrize('error', [ValueError, AssertionError])
def test_native_preflight_failure_never_opens_a_session(policy, tmp_path, monkeypatch, error):
    from hunl_escher import combined_flop_slumbot as compiled
    def failed(**kwargs):
        raise error('native backend mismatch')
    monkeypatch.setattr(compiled, 'verify_combined_backend', failed)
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
    from hunl_escher import combined_flop_slumbot as compiled
    from hunl_escher.p128_benchmark import verified_candidate
    spec, identity = verified_candidate(policy, policy_hours=368, smoke=True)
    clock = [100.]
    monkeypatch.setattr(compiled.time, 'monotonic', lambda: clock[0])
    def identity_check(*args, **kwargs):
        if stage == 'identity': clock[0] += 2.
        return spec, identity
    def native_check(**kwargs):
        assert stage == 'native', 'Exhausted identity budget must skip native setup'
        clock[0] += 2.
        return dict(status='VERIFIED', workers_stopped=True)
    monkeypatch.setattr(compiled, 'verified_candidate', identity_check)
    monkeypatch.setattr(compiled, 'verify_combined_backend', native_check)
    monkeypatch.setattr(compiled.mp, 'get_context', lambda *a: pytest.fail('No workers after setup exhaustion'))
    wire = Sessions()
    report = compiled.run_benchmark(policy, tmp_path / stage, max_seconds=1., smoke=True,
                                   transport=wire, _worker_target=cheap_worker,
                                   setup_deadline_unix=time.time() + 1.)
    assert report['status'] == 'INCOMPLETE_SETUP_TIME_LIMIT'
    assert report['wall_seconds'] == 2.
    assert report['workers_stopped']
    assert report['fresh_hand_attempts'] == report['completed_confirmation_hands'] == 0
    assert not wire.requests


def test_native_preflight_requires_explicit_verified_status(policy, tmp_path, monkeypatch):
    from hunl_escher import combined_flop_slumbot as compiled
    monkeypatch.setattr(compiled, 'verify_combined_backend', lambda **kwargs: dict(status='FAILED'))
    wire = Sessions()
    report = compiled.run_benchmark(policy, tmp_path / 'invalid-preflight', smoke=True,
                                   transport=wire, _worker_target=cheap_worker)
    assert report['status'] == 'EVALUATION_ERROR'
    assert report['workers_stopped'] and report['fresh_hand_attempts'] == 0
    assert not wire.requests


def test_gauges_use_max_while_learning_counters_sum():
    from hunl_escher.combined_flop_slumbot import diagnostic_delta, merge_diagnostics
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
    from hunl_escher.combined_flop_slumbot import timing_summary, timing_by_street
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


def test_four_affinity_sets_are_validated_before_provider_session():
    from hunl_escher.combined_flop_slumbot import validated_cpu_sets
    valid = dict(status='PASS', workers_stopped=True, admission_gate_passed=True,
                 cpu_sets=[list(range(i * 12, (i + 1) * 12)) for i in range(4)])
    from hunl_escher.combined_flop_slumbot import search_configuration
    valid.update(checkpoint_sha256='pinned', search_configuration=search_configuration(), rollout_cleanup_verified=True)
    assert validated_cpu_sets(valid, policy_sha256='pinned') == valid['cpu_sets']
    for bad in (dict(valid, status='FAIL'), dict(valid, workers_stopped=False),
                dict(valid, rollout_cleanup_verified=False),
                dict(valid, checkpoint_sha256='different'),
                dict(valid, search_configuration=dict(valid['search_configuration'], batch_size=1)),
                dict(valid, cpu_sets=[list(range(12))] * 4),
                dict(valid, cpu_sets=[list(range(i * 11, (i + 1) * 11)) for i in range(4)])):
        with pytest.raises(ValueError):
            validated_cpu_sets(bad, policy_sha256='pinned')


@pytest.mark.parametrize('failure', ['checkpoint', 'configuration', 'descendants'])
def test_resource_identity_or_descendant_failure_cannot_open_slumbot(policy, tmp_path, monkeypatch, failure):
    from hunl_escher import combined_flop_slumbot as runtime
    valid = runtime.run_preflight(policy / 'P368.pkl', tmp_path / 'unused')
    if failure == 'checkpoint':
        valid['checkpoint_sha256'] = 'another-checkpoint'
    elif failure == 'configuration':
        valid['search_configuration']['parallel_rollout_workers'] = 8
    else:
        valid['rollout_cleanup_verified'] = False
    monkeypatch.setattr(runtime, 'run_preflight', lambda *a, **k: valid)
    wire = Sessions()
    report = runtime.run_benchmark(policy, tmp_path / failure, smoke=True,
        transport=wire, _worker_target=cheap_worker)
    assert report['status'] == 'EVALUATION_ERROR'
    assert report['workers_stopped'] and report['rollout_workers_stopped']
    assert not wire.requests and not report['play_started']


def test_flop_child_cpu_and_support_metrics_are_explicit():
    from hunl_escher.combined_flop_slumbot import timing_summary, balanced_flop_summary
    rows = [dict(elapsed_seconds=2., cpu_seconds=1., rollout_child_cpu_seconds=13.,
                 street=1, outcome='returned', branch_certificate=dict(
                     coverage_min=.8, ess_min=9., tv_max=.05))]
    timing = timing_summary(rows)
    assert timing['cpu_seconds_total'] == 1.
    assert timing['rollout_child_cpu_seconds_total'] == 13.
    assert timing['total_cpu_seconds'] == 14.
    assert timing['effective_cores'] == 7.
    quality = balanced_flop_summary(dict(flop_searched_decisions=1), rows)
    assert quality['accepted_flop_decisions'] == 1
    assert quality['minimum_branch_weighted_ess']['minimum'] == 9.
    assert quality['maximum_strategy_total_variation']['mean'] == .05
    with pytest.raises(ValueError):
        timing_summary([dict(rows[0], rollout_child_cpu_seconds=float('nan'))])


def worker_with_real_rollout_child(conn, spec, identity, seed, deadline, cpu_set):
    """Real nested pool, with only game decisions replaced by cheap check/call."""
    import os
    from hunl_escher.balanced_flop_rollouts import get_worker_pool, shutdown_worker_pools
    os.setsid()
    pool = get_worker_pool(1, action_menu=DEFAULT_ACTION_MENU,
                          deadline=time.monotonic() + 30.)
    location = Path(spec['checkpoint']).parent
    (location / f'rollout-child-{seed}.json').write_text(json.dumps(pool.worker_pids))
    conn.send(dict(event='ready', action_menu=DEFAULT_ACTION_MENU,
        policy_sha256=identity['policy_sha256'], cpu_affinity=cpu_set,
        process_group=os.getpid(), rollout_worker_pids=list(pool.worker_pids)))
    try:
        while True:
            command = conn.recv()
            if command['cmd'] == 'stop':
                return
            started = time.monotonic()
            conn.send(dict(event='decision_started', decision_id=command['decision_id'], started=started))
            if (location / 'hang-rollout-parent').exists():
                time.sleep(30.)
            conn.send(dict(event='decision_result', decision_id=command['decision_id'],
                action=1, record=dict(elapsed_seconds=time.monotonic() - started,
                    street=command['view'].street, outcome='returned', over_limit=False),
                diagnostics={}, status='returned', error_type=None))
    finally:
        shutdown_worker_pools()
        conn.close()


@pytest.mark.parametrize('outcome', ['complete', 'provider_failure', 'watchdog'])
def test_nested_continuation_children_stop_on_completion_failure_and_watchdog(policy, tmp_path, monkeypatch, outcome):
    import sys
    from hunl_escher import combined_flop_slumbot as runtime
    from hunl_escher.balanced_flop_preflight import _pid_running
    if not sys.platform.startswith('linux'):
        pytest.skip('Production descendant verification uses Linux /proc and parent-death guards')
    if outcome == 'watchdog':
        (policy / 'hang-rollout-parent').write_text('hang')
        monkeypatch.setattr(runtime, 'DECISION_LIMIT_SECONDS', .3)
    wire = Sessions(failed_path='/new_hand' if outcome == 'provider_failure' else None)
    report = runtime.run_benchmark(policy, tmp_path / outcome, smoke=True,
        transport=wire, _worker_target=worker_with_real_rollout_child)
    expected = {'complete': 'COMPLETE', 'provider_failure': 'INCOMPLETE_PROVIDER_ERROR',
                'watchdog': 'INCOMPLETE_DECISION_TIME_LIMIT'}[outcome]
    assert report['status'] == expected
    children = [pid for path in policy.glob('rollout-child-*.json') for pid in json.loads(path.read_text())]
    assert len(children) == 4
    assert not any(_pid_running(pid) for pid in children)
    assert report['workers_stopped'] and report['parent_workers_stopped'] and report['rollout_workers_stopped']


@pytest.mark.parametrize('survivor', [False, True])
def test_owned_group_shutdown_verification_fails_closed_on_surviving_descendants(monkeypatch, survivor):
    from hunl_escher import combined_flop_slumbot as runtime
    from hunl_escher import balanced_flop_evaluate as shared
    events, clock = [], [0.]
    def tick():
        clock[0] += .1
        return clock[0]
    monkeypatch.setattr(runtime.time, 'monotonic', tick)
    monkeypatch.setattr(runtime.time, 'sleep', lambda value: None)
    monkeypatch.setattr(runtime.os, 'killpg', lambda pid, sig: events.append(('group', pid, sig)))
    monkeypatch.setattr(shared, '_live_group_members', lambda groups: [902] if survivor else [])
    class Process:
        pid = 901
        alive = True
        def is_alive(self): return self.alive
        def terminate(self): events.append(('terminate', self.pid)); self.alive = False
        def kill(self): events.append(('kill', self.pid)); self.alive = False
        def join(self, timeout): events.append(('join', self.pid))
    slot = SimpleNamespace(process=Process(), pipe=SimpleNamespace(close=lambda: events.append(('pipe', 901))))
    report = runtime._shutdown_search_workers([slot])
    assert report['parent_workers_stopped']
    assert report['rollout_workers_stopped'] is (not survivor)
    assert report['workers_stopped'] is (not survivor)
    assert ('group', 901, runtime.signal.SIGKILL) in events
    assert ('pipe', 901) in events


def test_live_worker_warms_both_kernels_and_ten_rollouts_before_ready(monkeypatch):
    from hunl_escher import combined_flop_slumbot as runtime
    from hunl_escher import combined_range_search, flop_solver, balanced_flop_rollouts
    import torch
    events, sent = [], []
    monkeypatch.setattr(runtime.os, 'setsid', lambda: events.append('owned_group'))
    monkeypatch.setattr(runtime.mp, 'parent_process', lambda: None)
    monkeypatch.setattr(runtime, 'pin_worker_affinity', lambda index, cpus: cpus)
    monkeypatch.setattr(runtime, 'verify_tested_sources', lambda: {'status': 'VERIFIED'})
    monkeypatch.setattr(combined_range_search, 'warmup_compiled', lambda: events.append('late_warm') or {})
    monkeypatch.setattr(flop_solver, 'warmup_compiled', lambda: events.append('flop_warm') or {})
    monkeypatch.setattr(torch, 'set_num_threads', lambda n: None)
    monkeypatch.setattr(torch, 'set_num_interop_threads', lambda n: None)
    class Agent:
        checkpoint_hash = 'pinned'
        action_menu = DEFAULT_ACTION_MENU
        policy = SimpleNamespace(blueprint=SimpleNamespace(feature_encoder=SimpleNamespace(metadata=lambda: {'encoder': 'exact'})))
        def __init__(self, **kwargs): events.append('agent')
        def close(self): events.append('agent_close')
    monkeypatch.setattr(runtime, 'CombinedBalancedFlopSearchAgent', Agent)
    def pool(workers, **kwargs):
        assert workers == 10 and kwargs['feature_encoder_metadata'] == {'encoder': 'exact'}
        assert tuple(kwargs['action_menu']) == DEFAULT_ACTION_MENU
        assert kwargs['deadline'] <= 1e20
        events.append('rollouts_ready')
        return SimpleNamespace(worker_pids=tuple(range(100, 110)))
    monkeypatch.setattr(balanced_flop_rollouts, 'get_worker_pool', pool)
    monkeypatch.setattr(balanced_flop_rollouts, 'shutdown_worker_pools', lambda: events.append('rollouts_close') or True)
    class Pipe:
        def send(self, message):
            assert events[:5] == ['owned_group', 'late_warm', 'flop_warm', 'agent', 'rollouts_ready']
            sent.append(message)
        def recv(self): return {'cmd': 'stop'}
        def close(self): events.append('pipe_close')
    runtime._search_worker(Pipe(), {}, {'policy_sha256': 'pinned'}, runtime.ACTION_SEED, 1e20, list(range(12)))
    assert sent[0]['event'] == 'ready' and len(sent[0]['rollout_worker_pids']) == 10
    assert events[-3:] == ['agent_close', 'rollouts_close', 'pipe_close']


def test_worker_pins_only_its_assigned_cpus(monkeypatch):
    from hunl_escher import combined_flop_slumbot as combined
    calls = []
    monkeypatch.setattr(combined, 'apply_cpu_set', lambda cpus: calls.append(cpus) or sorted(cpus))
    selected = list(range(24, 36))
    assert combined.pin_worker_affinity(2, selected) == selected
    assert calls == [selected]
    with pytest.raises(ValueError):
        combined.pin_worker_affinity(4, selected)
    with pytest.raises(ValueError):
        combined.pin_worker_affinity(0, list(range(16)))


@pytest.mark.parametrize('failure', ['status', 'workers_stopped', 'admission_gate_passed', 'cpu_sets'])
def test_resource_preflight_failure_stops_before_live_request(policy, tmp_path, monkeypatch, failure):
    from hunl_escher import combined_flop_slumbot as combined
    preflight = dict(status='PASS', workers_stopped=True, admission_gate_passed=True,
                     cpu_sets=[list(range(i * 12, (i + 1) * 12)) for i in range(4)])
    preflight[failure] = {'status': 'FAIL', 'workers_stopped': False, 'admission_gate_passed': False, 'cpu_sets': [[0] * 12] * 4}[failure]
    monkeypatch.setattr(combined, 'run_preflight', lambda *a, **k: preflight)
    wire = Sessions()
    report = combined.run_benchmark(policy, tmp_path / failure, smoke=True,
        transport=wire, _worker_target=cheap_worker)
    assert report['status'] == 'EVALUATION_ERROR'
    assert report['fresh_hand_attempts'] == 0
    assert report['workers_stopped']
    assert not wire.requests


def first_session_waits_until_final_hand_reserved(conn, spec, identity, seed, deadline, cpu_set):
    """One real child waits while the other sessions consume its would-be quota."""
    from hunl_escher.combined_flop_slumbot_config import ACTION_SEED
    if seed != ACTION_SEED:
        return cheap_worker(conn, spec, identity, seed, deadline, cpu_set)
    conn.send(dict(event='ready', action_menu=DEFAULT_ACTION_MENU,
                   policy_sha256=identity['policy_sha256'], cpu_affinity=cpu_set))
    try:
        command = conn.recv()
        started = time.monotonic()
        conn.send(dict(event='decision_started', decision_id=command['decision_id'], started=started))
        marker = Path(spec['checkpoint']).parent / 'all-hands-reserved'
        while not marker.exists() and time.monotonic() - started < 20:
            time.sleep(.002)
        assert marker.exists(), 'Dynamic sessions should exhaust global queue without slow worker'
        conn.send(dict(event='decision_result', decision_id=command['decision_id'],
            action=0, record=dict(elapsed_seconds=time.monotonic() - started,
                street=command['view'].street, outcome='returned', over_limit=False),
            diagnostics=dict(decisions=1, resets=1), error_type=None, status='returned'))
        while conn.recv()['cmd'] != 'stop':
            raise AssertionError('Slow worker should not get replacement or extra hands')
    except EOFError:
        pass
    finally:
        conn.close()


def test_dynamic_queue_keeps_fast_sessions_busy_without_static_quotas(policy, tmp_path):
    from hunl_escher import combined_flop_slumbot as combined
    marker = policy / 'all-hands-reserved'
    class ReleaseOnFinalReservation(Sessions):
        def request(self, method, path, body=None):
            response = super().request(method, path, body)
            if sum(server.number for server in self.servers) == 8:
                marker.write_text('fixed global sample fully reserved')
            return response
    wire = ReleaseOnFinalReservation(hero=0)
    report = combined.run_benchmark(policy, tmp_path / 'dynamic', smoke=True,
        transport=wire, _worker_target=first_session_waits_until_final_hand_reserved)
    assert report['status'] == 'COMPLETE'
    assert report['fresh_hand_attempts'] == report['completed_confirmation_hands'] == 8
    assert report['worker_progress'][0]['completed'] == 1
    assert max(row['completed'] for row in report['worker_progress']) >= 3
    assert report['resource_use']['dynamic_global_queue']
    assert report['resource_use']['hand_reservations'] == 8
    assert report['hands_per_worker'] is None
    assert report['workers_stopped']


def test_main_budget_starts_after_setup_and_worker_readiness(policy, tmp_path, monkeypatch):
    from hunl_escher import combined_flop_slumbot as combined
    preflight = combined.run_preflight
    def delayed(*args, **kwargs):
        time.sleep(.2)
        return preflight(*args, **kwargs)
    monkeypatch.setattr(combined, 'run_preflight', delayed)
    wire = Sessions()
    report = combined.run_benchmark(policy, tmp_path / 'main-clock', smoke=True,
        max_seconds=30., transport=wire, _worker_target=cheap_worker)
    assert report['status'] == 'COMPLETE'
    assert report['setup_seconds'] >= .2
    assert report['effective_main_budget_seconds'] == pytest.approx(30.)
    assert report['resource_use']['main_phase_wall_seconds'] < report['wall_seconds']
    assert report['resource_use']['machine_vcpus'] == 48


def test_global_hard_deadline_prevents_any_setup_or_live_request(policy, tmp_path, monkeypatch):
    from hunl_escher import combined_flop_slumbot as combined
    monkeypatch.setattr(combined, 'verify_combined_backend', lambda **kwargs: pytest.fail('No native setup after hard deadline'))
    wire = Sessions()
    report = combined.run_benchmark(policy, tmp_path / 'hard-clock', smoke=True,
        transport=wire, _worker_target=cheap_worker, hard_deadline_unix=time.time() - 1.)
    assert report['status'] == 'INCOMPLETE_SETUP_TIME_LIMIT'
    assert report['workers_stopped'] and report['fresh_hand_attempts'] == 0
    assert not wire.requests


def hanging_backend_worker(connection):
    import os
    if hasattr(os, 'setsid'):
        os.setsid()
    marker = os.environ.get('HUNL_TEST_BACKEND_STARTED')
    if marker:
        Path(marker).write_text('native check entered')
    try:
        time.sleep(30.)
    finally:
        connection.close()


def failed_backend_worker(connection):
    try:
        connection.send(dict(status='FAILED', error_type='SimulatedNumericalMismatch'))
    finally:
        connection.close()


def successful_backend_worker(connection):
    try:
        connection.send(dict(status='VERIFIED', numerical=dict(status='VERIFIED')))
    finally:
        connection.close()


@pytest.mark.parametrize('worker,error_type', [
    (hanging_backend_worker, 'BackendVerificationTimeout'),
    (failed_backend_worker, 'SimulatedNumericalMismatch'),
])
def test_bounded_native_worker_failure_stops_before_live_request(policy, tmp_path, monkeypatch, worker, error_type):
    from hunl_escher import combined_flop_slumbot as combined
    marker = tmp_path / 'native-started'
    group_signals = []
    if hasattr(combined.os, 'killpg'):
        original_killpg = combined.os.killpg
        def record_group_signal(group, signal):
            group_signals.append((group, signal))
            return original_killpg(group, signal)
        monkeypatch.setattr(combined.os, 'killpg', record_group_signal)
    monkeypatch.setenv('HUNL_TEST_BACKEND_STARTED', str(marker))
    monkeypatch.setattr(combined, '_backend_worker', worker)
    monkeypatch.setattr(combined, 'verify_combined_backend',
        lambda **kwargs: spawned_backend_verification(max_seconds=5.))
    monkeypatch.setattr(combined, 'run_preflight', lambda *a, **k: pytest.fail('No resource check after failed numerical check'))
    original_children = {p.pid for p in mp.active_children()}
    wire = Sessions()
    started = time.monotonic()
    output = tmp_path / 'bounded-native'
    report = combined.run_benchmark(policy, output, smoke=True,
        transport=wire, _worker_target=cheap_worker)
    assert time.monotonic() - started < 12.
    assert report['status'] == 'EVALUATION_ERROR'
    native = report['backend_verification']
    assert native['status'] == 'FAILED'
    assert native['error_type'] == error_type
    assert native['workers_stopped']
    assert report['workers_stopped'] and report['fresh_hand_attempts'] == 0
    assert not wire.requests
    assert not [p for p in mp.active_children() if p.pid not in original_children]
    assert json.loads((output / 'backend_verification.json').read_text()) == native
    if worker is hanging_backend_worker:
        assert marker.exists(), 'The child entered its simulated noncooperative native check'
        if hasattr(combined.os, 'killpg'):
            import signal
            assert [event[1] for event in group_signals] == [signal.SIGTERM, signal.SIGKILL]


def test_bounded_native_success_waits_for_clean_worker_exit(monkeypatch):
    from hunl_escher import combined_flop_slumbot as combined
    monkeypatch.setattr(combined, '_backend_worker', successful_backend_worker)
    result = spawned_backend_verification(max_seconds=10.)
    assert result['status'] == 'VERIFIED'
    assert result['workers_stopped']
    assert result['worker_exitcode'] == 0


def test_failed_resource_preflight_is_published_before_rejection(policy, tmp_path, monkeypatch):
    from hunl_escher import combined_flop_slumbot as combined
    evidence = dict(status='FAIL', admission_gate_passed=False,
                    workers_stopped=True, failures=['incomplete full-river sweep'])
    monkeypatch.setattr(combined, 'run_preflight', lambda *a, **k: evidence)
    wire = Sessions()
    output = tmp_path / 'resource-failure-evidence'
    report = combined.run_benchmark(policy, output, smoke=True,
        transport=wire, _worker_target=cheap_worker)
    assert report['status'] == 'EVALUATION_ERROR' and not wire.requests
    assert json.loads((output / 'resource_preflight.json').read_text()) == evidence
