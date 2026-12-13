import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from hunl_escher import storage_transfer
from hunl_escher.experiment import upload_checkpoint


def setup_run(root):
    (root/'training').mkdir()
    (root/'training/latest.json').write_text(json.dumps({'state': 'state_000507'}))
    (root/'cloud_checkpoint.json').write_text(json.dumps({'state': 'state_000301'}))


def test_503_retries_complete_before_pointer_and_policy_publication(tmp_path, monkeypatch):
    setup_run(tmp_path)
    calls, sleeps = [], []
    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            raise subprocess.CalledProcessError(1, command, stderr='ERROR: HTTPError 503\n')
        return subprocess.CompletedProcess(command, 0,
            stdout='gs://bucket/run/training/state_000301/\ngs://bucket/run/training/state_000507/\n', stderr='')
    monkeypatch.setattr(subprocess, 'run', run)
    monkeypatch.setattr(storage_transfer.time, 'sleep', sleeps.append)
    upload_checkpoint(tmp_path, 'gs://bucket/run', 'P14')
    assert calls[0] == calls[1] and calls[0][2] == 'rsync'
    assert sleeps == [5]
    assert [c[-1] for c in calls[2:]] == [
        'gs://bucket/run/training/manifest.json', 'gs://bucket/run/training/latest.json',
        'gs://bucket/run/training/',
        'gs://bucket/run/training/state_000301', 'gs://bucket/run/P14.pkl', 'gs://bucket/run/P14.json']
    assert json.loads((tmp_path/'cloud_checkpoint.json').read_text())['state'] == 'state_000507'


@pytest.mark.parametrize('message,count', [('ERROR: HTTPError 503', 4), ('ERROR: HTTPError 403', 1)])
def test_failed_upload_never_prunes_or_publishes(tmp_path, monkeypatch, message, count):
    setup_run(tmp_path)
    calls = []
    def fail(command, **kwargs):
        calls.append(command)
        raise subprocess.CalledProcessError(1, command, stderr=message)
    monkeypatch.setattr(subprocess, 'run', fail)
    monkeypatch.setattr(storage_transfer.time, 'sleep', lambda _: None)
    with pytest.raises(subprocess.CalledProcessError):
        upload_checkpoint(tmp_path, 'gs://bucket/run', 'P14')
    assert len(calls) == count and all(c[2] == 'rsync' for c in calls)
    assert json.loads((tmp_path/'cloud_checkpoint.json').read_text())['state'] == 'state_000301'


def test_total_deadline_bounds_retries(monkeypatch):
    clock, calls = [0.], []
    monkeypatch.setattr(storage_transfer.time, 'monotonic', lambda: clock[0])
    monkeypatch.setattr(storage_transfer.time, 'sleep', lambda delay: clock.__setitem__(0, clock[0]+delay))
    def fail(command, **kwargs):
        calls.append(kwargs['timeout'])
        clock[0] += 2
        raise subprocess.CalledProcessError(1, command, stderr='HTTP 503')
    monkeypatch.setattr(subprocess, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        storage_transfer.run_transfer(['gcloud','storage','rsync','a','b'], timeout=10)
    assert calls == [10, 3]


def test_timeouts_and_transient_statuses_only():
    assert storage_transfer.transient_error(subprocess.TimeoutExpired('gcloud', 1))
    for code in (408, 429, 500, 502, 503, 504):
        assert storage_transfer.transient_error(subprocess.CalledProcessError(1, 'gcloud', stderr=f'HTTPError {code}'))
    assert not storage_transfer.transient_error(subprocess.CalledProcessError(1, 'gcloud', stderr='Missing state_000503'))
    with pytest.raises(ValueError, match='restricted'):
        storage_transfer.run_transfer(['gcloud','storage','rm','a'], timeout=10)


@pytest.mark.parametrize('flag', ['--exclude', '-x', '--exclude='])
def test_exclusion_preserves_markers_states_and_regex_commas(flag):
    original = (r'^cloud_status\.json$|^training/state_[0-9]+(/.*)?$'
                r'|^report_[0-9]{1,3}\.tmp$|^__HUNL_RSYNC_EXCLUDE__$')
    flags = [flag + original] if flag.endswith('=') else [flag, original]
    command = ['gcloud', 'storage', 'rsync', '--recursive', *flags,
               '/tmp/results', 'gs://bucket/results']
    actual = storage_transfer.exclude_temporary_checkpoint_uploads(command)
    value = actual[4].split('=', 1)[1] if flag.endswith('=') else actual[5]
    delimiter, pattern = value[1:].split('^', 1)
    assert delimiter not in pattern
    assert pattern == original + '|' + storage_transfer.TEMPORARY_CHECKPOINT_EXCLUDE
    compiled = re.compile(pattern)
    for path in ('cloud_status.json', 'training/state_123/manifest.json',
                 '.state_123.tmp-abc/arrays/a.npy', 'training/.state_123.tmp-abc/metadata.pt',
                 'report_123.tmp', '__HUNL_RSYNC_EXCLUDE__'):
        assert compiled.match(path), path
    for path in ('benchmark/report.json', 'benchmark/hand_results.jsonl',
                 'report_1234.tmp', 'nested/cloud_status.json'):
        assert not compiled.match(path), path
    assert command[4:4 + len(flags)] == flags


def test_installed_gcloud_parser_preserves_exclusion_regex():
    """Exercise the actual SDK parser offline when gcloud is installed."""
    executable = shutil.which('gcloud')
    if executable is None:
        pytest.skip('Google Cloud SDK is not installed')
    library = Path(executable).resolve().parent.parent / 'lib'
    if not (library / 'googlecloudsdk/calliope/arg_parsers.py').is_file():
        pytest.skip('Google Cloud SDK Python source is unavailable')
    original = r'^cloud_status\.json$|^report_[0-9]{1,3}\.tmp$'
    command = storage_transfer.exclude_temporary_checkpoint_uploads([
        'gcloud', 'storage', 'rsync', '--exclude', original,
        '/tmp/results', 'gs://bucket/results'])
    old = original + '|' + storage_transfer.TEMPORARY_CHECKPOINT_EXCLUDE
    script = '''
import json, re, sys
library, old, encoded = json.load(sys.stdin)
sys.path[:0] = [library, library + '/third_party']
from googlecloudsdk.calliope.arg_parsers import ArgList
assert ArgList()(old) != [old]
parsed = ArgList()(encoded)
assert parsed == [old], parsed
pattern = re.compile(parsed[0])
assert pattern.match('cloud_status.json')
assert pattern.match('report_123.tmp')
assert pattern.match('training/.state_123.tmp-abc/metadata.pt')
assert not pattern.match('benchmark/report.json')
'''
    subprocess.run([sys.executable, '-c', script],
        input=json.dumps([str(library), old, command[4]]), text=True, check=True)
