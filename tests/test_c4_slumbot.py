"""Exercise the C4 return without contacting Slumbot or Google Cloud."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from hunl_escher import c4_slumbot as c4, sweep_slumbot_config as config

ROOT = Path(__file__).resolve().parents[1]


def test_c4_profile_frozen_runtime_and_concurrency_guard(tmp_path):
    bundle = tmp_path / "bundle"
    env = dict(os.environ, HUNL_COMBINED_EXTENSION="c4-return")
    args = [sys.executable, "-S", "tools/launch_sweep_slumbot.py", "--variant", "combined",
            "--output", str(bundle)]
    plan = json.loads(subprocess.check_output(args, cwd=ROOT, env=env))
    assert plan["job_name"] == c4.RUN
    assert plan["uri"] == c4.ROOT + c4.RUN
    assert plan["project"] == "praxis-citron-391817" and plan["region"] == "us-central1"
    assert plan["bucket_location"] == "EUROPE-WEST1"
    assert plan["task_max_seconds"] == 75600 and plan["benchmark_max_seconds"] == 64800
    assert plan["total_hands"] == 4000 and plan["cumulative_target_hands"] == 20000
    assert plan["action_seed"] == c4.ACTION_SEED
    assert not set(plan["benchmark_design"]["worker_seeds"]).intersection(c4.HISTORICAL_SEEDS)
    assert plan["search_configuration"] == c4.PIN["search_config"]
    assert {c4.filename(c) for c in c4.COHORTS} == set(plan["historical_objects"])
    for c in c4.COHORTS:
        assert c4.ROOT + c["run"] in plan["protected_output_uris"]
        assert plan["historical_objects"][c4.filename(c)]["sha256"] == c["files"]["hand_results.jsonl"]["sha256"]
    job = json.loads((bundle / "job.json").read_text())
    group, = job["taskGroups"]
    assert group["taskSpec"]["computeResource"] == {"cpuMilli": 48000, "memoryMib": 90000}
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "c4-highcpu-48"
    assert "env HUNL_COMBINED_EXTENSION=c4-return python -m" in (bundle / "run.sh").read_text()
    runtime = tmp_path / "runtime"
    with tarfile.open(bundle / "source.tar.gz") as arc:
        for name, digest in c4.PINNED_FILES.items():
            assert hashlib.sha256(arc.extractfile(name).read()).hexdigest() == digest
        arc.extractall(runtime, filter="data")
    subprocess.run([sys.executable, "-S", "-c", """
from hunl_escher import sweep_slumbot_config as c
assert c.verify_tested_sources()['status'] == c.verify_source_integrity()['status'] == 'VERIFIED'
assert c.experiment_design()['search_config'] == c.c4.PIN['search_config']
"""], cwd=runtime, env=env, check=True)
    subprocess.run([sys.executable, "-S", "-c", """
import sys, json
from types import SimpleNamespace
sys.path.insert(0,'tools')
import launch_sweep_slumbot as launch
def only_list(cmd, **kw):
    assert cmd[:4] == ['gcloud','batch','jobs','list']
    return SimpleNamespace(stdout=json.dumps([dict(name='jobs/hunl-p368-range-dcfr-slumbot-20261226',
                                                  status=dict(state='RUNNING'))]))
launch.subprocess.run = only_list
try:
    launch.submit_prepared(sys.argv[1])
except ValueError as e:
    assert 'sequentially' in str(e)
else:
    raise AssertionError('live peer did not prevent submission')
""", str(bundle)], cwd=ROOT, env=env, check=True)
    for wrong in ("river_sweep", "range_dcfr"):
        bad = subprocess.run(args[:4]+[wrong, "--output", str(tmp_path / wrong)],
                             env=env, cwd=ROOT, capture_output=True)
        assert bad.returncode and not (tmp_path / wrong).exists()


@pytest.fixture
def history(tmp_path, monkeypatch):
    cohorts = []
    for i, net in enumerate([0, 100, -50, -75, -25]):
        row = dict(run=c4.COHORTS[i]["run"], bb=net, hands=2, attempts=2)
        data = (json.dumps(dict(raw_bb=net)) + "\n" + json.dumps(dict(raw_bb=0)) + "\n").encode()
        (tmp_path / c4.filename(row)).write_bytes(data)
        row["files"] = {"hand_results.jsonl": {"sha256": hashlib.sha256(data).hexdigest()}}
        cohorts.append(row)
    monkeypatch.setattr(c4, "COHORTS", cohorts)
    return tmp_path


def write_sample(directory, count, *, discarded=False):
    report = dict(config.experiment_design(), reference_slumbot_run=c4.COHORTS[1]["run"],
        worker_seeds=list(range(c4.ACTION_SEED, c4.ACTION_SEED+4)), workers_stopped=True,
        policy_sha256=c4.PIN["policy_sha256"], implementation_sha256=c4.WRAPPERS,
        completed_pilot_hands=0, completed_confirmation_hands=count,
        status="COMPLETE_WITH_DISCARDS" if discarded else "INCOMPLETE_TIME_LIMIT",
        fresh_hand_attempts=count+int(discarded), raw={"main":[1.0]*count}, total_winnings_bb=count,
        discarded_hands=[{"ordinal":0}] if discarded else [], unresolved_hands=[{"ordinal":0}] if discarded else [])
    (directory / "report.json").write_text(json.dumps(report))
    with (directory / "hand_results.jsonl").open("w") as f:
        for i in range(count):
            print(json.dumps(dict(event="hand_result",ordinal=i+int(discarded),
                 session_hand_id=i+1,worker_id=i%4,raw_bb=1.0)),file=f)
    with (directory / "decision_times.jsonl").open("w") as f:
        if discarded:
            print(json.dumps(dict(event="decision_result",ordinal=0,worker_id=0)),file=f)
        print(json.dumps(dict(event="decision_result",ordinal=int(discarded),worker_id=0,
            street=2,completed_solver_iterations=320,search_applied=True,effective_cores=7.5,
            deployed_search_mixture=320/384,elapsed_seconds=57)),file=f)
    return report


@pytest.mark.parametrize("n,discarded", [(4,False),(4000,True)])
def test_c4_comparisons_keep_independent_denominators(history, n, discarded):
    write_sample(history, n, discarded=discarded)
    result = c4.compare(history, history)
    assert result["status"] == ("COMPLETE" if discarded else "INCOMPLETE_EXTENSION")
    assert result["prior_n4d"]["hands"] == 6 and result["prior_highcpu"]["hands"] == 2
    assert result["fresh"]["hands"] == n
    assert result["completed_hands"] == 10+n and result["fresh_unresolved"] == int(discarded)
    assert result["fresh_minus_n4d"]["bb_per_100"] == 2600
    assert result["fresh_minus_prior_highcpu"]["bb_per_100"] == -4900
    assert not result["fresh_minus_n4d"]["confirmatory"]
    assert result["workers"][0]["turn"]["median_completed_iterations"] == 320
    assert result["workers"][0]["turn"]["decisions"] == 1
    assert sum(row["hands"] for row in result["workers"]) == n
    assert json.loads((history/"cumulative_report.json").read_text()) == result


def test_c4_rejects_history_tampering_and_machine_drift(history):
    report = write_sample(history, 4)
    (history / c4.filename(c4.COHORTS[2])).write_text("{}\n")
    with pytest.raises(ValueError, match="historical scores"):
        c4.compare(history, history)
    for field, value in (("machine","n4d-custom-48-32768"), ("worker_seeds",[36821101]*4),
                         ("decision_soft_limit_seconds",30), ("search_config",{})):
        with pytest.raises(ValueError, match=field):
            c4.validate_design(dict(report, **{field:value}))
