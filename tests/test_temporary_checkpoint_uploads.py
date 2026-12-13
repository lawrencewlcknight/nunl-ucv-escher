import re
import subprocess

import pytest

from hunl_escher import cloud_worker, continuation_cloud, storage_transfer


@pytest.fixture
def checkpoint_tree(tmp_path):
    paths = {
        'training/.state_005106.tmp-jeq44wb0/arrays/array_0000.npy',
        'training/.state_005106.tmp-jeq44wb0/metadata.pt',
        'training/.state_005106.tmp-jeq44wb0/manifest.json',
        '.state_000001.tmp-abc/manifest.json',
        'nested/run/training/.state_1234567.tmp-abc/arrays/array_0000.npy',
        'training/state_005106/arrays/array_0000.npy',
        'training/state_005106/metadata.pt',
        'training/state_005106/manifest.json',
        'training/latest.json', 'training/manifest.json',
        'training/policy_005106.pkl', 'P176.pkl', 'P176.json',
        'evaluation/report.json', 'training/metrics_005106.json', 'train.log',
    }
    for name in paths:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'fixture')
    return tmp_path, paths


def selected_paths(command, paths):
    patterns = []
    for i, arg in enumerate(command):
        if arg in ('--exclude', '-x'):
            value = command[i + 1]
        elif arg.startswith('--exclude='):
            value = arg.split('=', 1)[1]
        else:
            continue
        # --exclude uses gcloud ArgList before regex compilation, rather than
        # treating the raw CLI token as a regular expression.
        delimiter = ','
        if value.startswith('^') and '^' in value[1:]:
            delimiter, value = value[1:].split('^', 1)
        patterns.extend(value.split(delimiter))
    return {p for p in paths if not any(re.match(pattern, p) for pattern in patterns)}


@pytest.mark.parametrize('uploader', ['transfer', 'continuation'])
@pytest.mark.parametrize('flags', [[], ['--exclude', r'.*\.log$'],
                                   [r'--exclude=.*\.log$'],
                                   ['-x', r'.*\.log$']])
def test_bulk_upload_omits_temporary_shards_and_keeps_published_models(checkpoint_tree, monkeypatch, flags, uploader):
    root, paths = checkpoint_tree
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stderr='')
    monkeypatch.setattr(storage_transfer.subprocess, 'run', run)
    command = ['gcloud', 'storage', 'rsync', '--recursive', *flags, str(root), 'gs://bucket/run']
    original = list(command)
    if uploader == 'transfer':
        storage_transfer.run_transfer(command, timeout=30)
    else:
        continuation_cloud.storage(*command[2:])
    kept = selected_paths(calls[0], paths)
    expected = {p for p in paths if '.tmp-' not in p and (not flags or not p.endswith('.log'))}
    assert kept == expected
    assert command == original
    assert '--delete-unmatched-destination-objects' not in calls[0]


def test_final_worker_sync_keeps_existing_transactional_exclusions(checkpoint_tree, monkeypatch):
    root, paths = checkpoint_tree
    calls = []
    monkeypatch.setattr(cloud_worker.subprocess, 'run',
                        lambda command, **kwargs: calls.append(command) or subprocess.CompletedProcess(command, 0))
    original_exclusion = r'^training/(?:state_[0-9]+(?:/.*)?|latest\.json|manifest\.json)$|^P[0-9]+\.(?:pkl|json)$'
    assert cloud_worker.sync_output(root, 'gs://bucket/run', exclude=original_exclusion) == 0
    assert selected_paths(calls[0], paths) == {
        p for p in paths if '.tmp-' not in p and not re.match(original_exclusion, p)}


@pytest.mark.parametrize('command', [
    ['gcloud', 'storage', 'cp', 'P176.pkl', 'gs://bucket/run/P176.pkl'],
    ['gcloud', 'storage', 'rsync', '--recursive', 'gs://bucket/run/state_005106', '/tmp/recovery'],
    ['gcloud', 'storage', 'rsync', '--recursive', 'gs://bucket/a', 'gs://bucket/b'],
])
def test_checkpoint_copies_and_downloads_are_unchanged(monkeypatch, command):
    calls = []
    monkeypatch.setattr(storage_transfer.subprocess, 'run',
                        lambda actual, **kwargs: calls.append(actual) or subprocess.CompletedProcess(actual, 0, stderr=''))
    storage_transfer.run_transfer(command, timeout=30)
    assert calls == [command]
