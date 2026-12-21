"""Immutable offline bundle, exact experiment budgets and fail-closed submission."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / 'tools'))
    spec = importlib.util.spec_from_file_location('expanded_tree_launcher', root / 'tools/launch_expanded_tree_search.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exact_contract_and_offline_preparation(tmp_path, monkeypatch, launcher):
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('Preparation must be offline'))
    bundle = tmp_path / 'bundle'
    plan = launcher.build_bundle(bundle)
    assert launcher.validate_prepared(bundle) == plan
    assert plan['job_name'] == 'hunl-p368-expanded-tree-search-20261221'
    assert plan['project'] == 'praxis-citron-391817' and plan['region'] == 'us-central1'
    assert plan['bucket_location'] == 'EUROPE-WEST1' and plan['bucket_location_type'] == 'region'
    assert plan['bucket_location_verified_at_submission']
    assert plan['evaluation_design'] == dict(workers=2, threads=12, pilot_groups=0,
        play_seconds=86400, fixed_hand_target=None, seed=20270101, alpha=.05)
    assert plan['total_hands'] is None and plan['fresh_groups'] is None
    assert plan['physical_memory_gib'] == 90
    assert plan['candidate_policy'] == 'ExpandedTreeSearchPolicy'
    assert plan['control_policy'] == 'CombinedSearchPolicy'
    assert {key for key in plan['configurations']['expanded_tree'] if plan['configurations']['expanded_tree'][key] != plan['configurations']['combined'][key]} == {'max_decision_seconds','max_memory_bytes'}
    assert plan['decision_soft_limit_seconds'] == {'expanded_tree':300.,'combined':60.}
    assert plan['decision_watchdog_seconds'] == {'expanded_tree':330.,'combined':75.}
    assert plan['per_solver_memory_gib'] == {'expanded_tree':32,'combined':16}
    assert plan['candidate_finalization_reserve_seconds'] == 15.
    assert plan['candidate_finalization_reserve_inside_decision_allowance']
    assert plan['all_canonical_p368_actions_below_raise_cap']
    assert not plan['unlimited_raises']
    assert plan['future_river_policy_initialization'] == 'unchanged uniform initialization'
    assert plan['planning_hand_estimate'] == 1200 and plan['planning_hand_range'] == [900,1500]
    assert not plan['hand_estimate_is_guarantee']
    assert 'fixed_river_mixture' not in plan['configurations']['expanded_tree']
    assert 'card_workers' not in plan['configurations']['expanded_tree']
    assert plan['complete_action_coverage_required']
    assert plan['incomplete_action_coverage_fallback'] == 'full P368'
    assert not plan['future_tree_complete'] and not plan['arbitrary_chip_bets_enumerated']
    assert plan['common_late_iteration_ceiling'] == 1048576
    assert not plan['throughput_gate_enabled']
    assert plan['task_max_seconds'] == 100800
    assert plan['setup_max_seconds'] + plan['scored_play_seconds'] + plan['finalization_reserve_seconds'] == 100800
    assert plan['preflight_max_seconds'] == 7200
    assert plan['worker_initialization_max_seconds'] == 1800 and plan['setup_includes_worker_initialization']
    assert plan['play_starts_after_all_workers_ready']
    assert not any(plan[key] for key in ('automatic_launch', 'automatic_extension', 'automatic_monitor', 'training', 'slumbot', 'automatic_job_retries'))
    job = json.loads((bundle / 'job.json').read_text())
    group, = job['taskGroups']
    assert group['taskCount'] == group['parallelism'] == group['taskCountPerNode'] == 1
    task = group['taskSpec']
    assert task['computeResource'] == dict(cpuMilli=24000, memoryMib=84000)
    assert task['maxRunDuration'] == '100800s' and task['maxRetryCount'] == 0
    assert job['allocationPolicy']['instances'][0]['policy']['machineType'] == 'c4-standard-24'
    assert job['allocationPolicy']['location'] == {'allowedLocations': ['regions/us-central1']}
    script = (bundle / 'run.sh').read_text()
    assert 'hunl_escher.expanded_tree_cloud' in script
    assert 'timeout --signal=TERM --kill-after=15s 100785s' in script
    assert 'EXPANDED_TREE_SETUP_REMAINING=$((EXPANDED_TREE_SEARCH_TASK_STARTED_UNIX + 10800 - $(date +%s)))' in script
    assert 'timeout --signal=TERM --kill-after=15s "$((EXPANDED_TREE_SETUP_REMAINING - 15))s"' in script
    assert script.index('HUNL_EXPANDED_TREE_SETUP') < script.index('apt-get')
    completed_setup = script.index('HUNL_EXPANDED_TREE_SETUP\nexport PATH="/workspace/venv/bin:$PATH"\ncd /workspace/coordinator\n')
    assert completed_setup < script.index('python -m hunl_escher.expanded_tree_cloud')
    assert script.index('EXPANDED_TREE_SEARCH_TASK_STARTED_UNIX') < script.index('apt-get')
    assert 'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1' in script
    assert 'gcloud storage cp /workspace/batch-run.log' not in script
    assert {'P368.pkl', 'source.tar.gz', 'batch-run.log', 'progress.jsonl'}.isdisjoint(plan['download_files'])
    assert {'report.json', 'summary.md', 'main.jsonl', 'source_integrity_verification.json'}.issubset(plan['download_files'])
    with tarfile.open(bundle / 'source.tar.gz') as archive:
        names = set(archive.getnames())
        manifest = json.loads(archive.extractfile('source_integrity.json').read())
        assert set(manifest['files']) == names - {'source_integrity.json'}
        for name, digest in manifest['files'].items():
            assert hashlib.sha256(archive.extractfile(name).read()).hexdigest() == digest
        assert not any(name.startswith('outputs/') or name.endswith(('.pkl', '.log', '.so', '.env')) for name in names)


def test_stdlib_preparation_and_shell_syntax(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, '-S', str(root / 'tools/launch_expanded_tree_search.py'),
        '--output', str(tmp_path / 'bundle')], check=True, capture_output=True)
    subprocess.run(['bash', '-n', str(tmp_path / 'bundle/run.sh')], check=True)


@pytest.mark.parametrize('field,value', [('machine','c4-standard-48'), ('memory_mib', 90000),
    ('workers',3), ('native_threads_per_worker',16), ('scored_play_seconds',36000),
    ('task_max_seconds',64800), ('decision_soft_limit_seconds',30), ('decision_watchdog_seconds',90),
    ('complete_action_coverage_required',False), ('future_tree_complete',True), ('max_retry_count',1),
    ('candidate_finalization_reserve_seconds',0.), ('candidate_finalization_reserve_inside_decision_allowance',False),
    ('region','europe-west1'), ('bucket_location','US-CENTRAL1'), ('historical_results_pooled',True)])
def test_contract_changes_fail_before_cloud(tmp_path, monkeypatch, launcher, field, value):
    bundle = tmp_path / 'bundle'
    plan = launcher.build_bundle(bundle)
    plan[field] = value
    plan['plan_sha256'] = launcher.plan_digest(plan)
    (bundle / 'launch.json').write_text(json.dumps(plan))
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('No cloud'))
    with pytest.raises(ValueError, match='pinned'):
        launcher.submit_prepared(bundle)


@pytest.mark.parametrize('name', ['source.tar.gz', 'job.json', 'run.sh', 'launch.json'])
def test_changed_bundle_rejected(tmp_path, monkeypatch, launcher, name):
    bundle = tmp_path / 'bundle'
    launcher.build_bundle(bundle)
    if name == 'launch.json':
        plan = json.loads((bundle / name).read_text())
        plan['cleanup'] += 'changed'
        (bundle / name).write_text(json.dumps(plan))
    else:
        with (bundle / name).open('ab') as writer:
            writer.write(b'changed')
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: pytest.fail('No cloud'))
    with pytest.raises(ValueError, match='changed|differs'):
        launcher.submit_prepared(bundle)


def test_create_only_staging_and_pinned_checkpoint_generations(tmp_path, launcher):
    bundle = tmp_path / 'bundle'
    plan = launcher.build_bundle(bundle)
    commands = launcher.submission_commands(bundle, plan)
    assert all(c[:4] == ['gcloud','storage','cp','--if-generation-match=0'] for c in commands[:-1])
    assert commands[-1][:4] == ['gcloud','batch','jobs','submit']
    for command, (name, record) in zip(commands[1:4], launcher.SOURCE_OBJECTS.items()):
        assert command[4] == plan['source_uri'] + '/' + name + '#' + record['generation']
    assert all(command[-1].startswith(plan['uri'] + '/') for command in commands[:-1])


@pytest.mark.parametrize('metadata', [dict(location='US-CENTRAL1',locationType='region'),
    dict(location='EU',locationType='multi-region'), dict(location='EUROPE-WEST1'), {}])
def test_bucket_must_be_verified_regional_europe_west1(tmp_path, monkeypatch, launcher, metadata):
    plan = launcher.build_bundle(tmp_path / 'bundle')
    monkeypatch.setattr(launcher.subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=json.dumps(metadata)))
    with pytest.raises(ValueError, match='regional EUROPE-WEST1'):
        launcher.verify_bucket_location(plan)


def test_duplicate_job_prevents_any_mutation(tmp_path, monkeypatch, launcher):
    bundle = tmp_path / 'bundle'
    plan = launcher.build_bundle(bundle)
    monkeypatch.setattr(launcher, 'verify_bucket_location', lambda p: None)
    monkeypatch.setattr(launcher, 'verify_remote_manifest', lambda p: None)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stdout=json.dumps([dict(name='projects/p/jobs/' + plan['job_name'])]))
    monkeypatch.setattr(launcher.subprocess,'run',run)
    with pytest.raises(ValueError,match='already exists'):
        launcher.submit_prepared(bundle)
    assert len(calls)==1 and calls[0][:4]==['gcloud','batch','jobs','list']


def test_submission_checks_location_and_provenance_before_create_only_staging(tmp_path, monkeypatch, launcher):
    bundle = tmp_path / 'bundle'
    plan = launcher.build_bundle(bundle)
    checks, calls = [], []
    monkeypatch.setattr(launcher,'verify_bucket_location',lambda p:checks.append('bucket'))
    monkeypatch.setattr(launcher,'verify_remote_manifest',lambda p:checks.append('manifest'))
    monkeypatch.setattr(launcher,'verify_empty_prefix',lambda p:checks.append('empty'))
    def run(command, **kwargs):
        calls.append(command)
        if command[:4]==['gcloud','batch','jobs','list']:
            return SimpleNamespace(stdout='[]')
        assert checks==['bucket','manifest','empty']
        raise subprocess.CalledProcessError(1,command)
    monkeypatch.setattr(launcher.subprocess,'run',run)
    with pytest.raises(subprocess.CalledProcessError):
        launcher.submit_prepared(bundle)
    assert len(calls)==2  # No automatic submission retry.


def test_existing_bundle_and_historical_names_are_protected(tmp_path, launcher):
    bundle=tmp_path/'bundle'
    launcher.build_bundle(bundle)
    before=(bundle/'launch.json').read_bytes()
    with pytest.raises(FileExistsError):
        launcher.build_bundle(bundle)
    assert (bundle/'launch.json').read_bytes()==before
    for name in ('hunl-p368-combined-search-20261218','hunl-p368-full-root-search-20261221','unrelated-job'):
        with pytest.raises(ValueError):
            launcher.build_bundle(tmp_path/name,run_name=name)
        assert not (tmp_path/name).exists()


@pytest.mark.parametrize('name', ['../x.py','/x.py','hunl_escher/../x.py','hunl_escher/model.pkl','credentials/key.json'])
def test_archive_paths_fail_closed(tmp_path,launcher,name):
    path=tmp_path/'source.tar.gz'
    with tarfile.open(path,'w:gz') as packed:
        member=tarfile.TarInfo(name); member.size=1
        packed.addfile(member,io.BytesIO(b'x'))
    with pytest.raises(ValueError,match='source allowlist'):
        launcher.verify_source_archive(path)


def test_archive_byte_change_is_detected_even_with_new_outer_checksum(tmp_path,launcher):
    bundle=tmp_path/'bundle'; launcher.build_bundle(bundle)
    source=bundle/'source.tar.gz'; tampered=bundle/'tampered.tar.gz'
    with tarfile.open(source) as reader, tarfile.open(tampered,'w:gz') as writer:
        for member in reader:
            data=reader.extractfile(member).read()
            if member.name=='hunl_escher/combined_search.py':
                data+=b'\n# changed\n'; member.size=len(data)
            writer.addfile(member,io.BytesIO(data))
    with pytest.raises(ValueError,match='integrity mismatch'):
        launcher.verify_source_archive(tampered)
