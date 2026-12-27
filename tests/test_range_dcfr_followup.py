"""Offline checks only. Never opens a provider session or submits a job."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from hunl_escher import range_dcfr_evaluate as evaluator
from hunl_escher import range_dcfr_extension as extension
from hunl_escher import range_dcfr_followup as cfg
from hunl_escher import sweep_slumbot_config as sweep
from hunl_escher import sweep_slumbot_preflight as preflight
from hunl_escher.range_dcfr_model import Predictor, ResidualNet
from hunl_escher.range_dcfr_search import RangeDCFRPolicy, LearnedBeliefs
from hunl_escher.sweep_slumbot_policy import SweepSearchAgent
from test_advanced_slumbot import policy
from test_policy_sampling_experiment import frozen_source
from test_sweep_slumbot_preflight import fixture
from test_range_dcfr import state

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import launch_range_dcfr_search as launch


@pytest.mark.parametrize("study", list(cfg.RUNS))
def test_bundles_are_independent_cost_bounded_and_pinned(tmp_path, study):
    out = tmp_path / study
    script = Path(launch.__file__)
    output = subprocess.check_output([sys.executable, "-S", str(script), "--study", study,
                                      "--output", str(out)])
    plan = json.loads(output)
    assert plan == launch.validate_prepared(out)
    assert plan["region"] == "us-central1" and plan["bucket_location"] == "EUROPE-WEST1"
    assert plan["job_name"] == cfg.RUNS[study] and plan["uri"] == cfg.ROOT + cfg.RUNS[study]
    assert plan["training"] is False and plan["pilot_hands"] == 0
    assert plan["configurations"]["range_dcfr"] == asdict(evaluator.CONFIG)
    assert plan["evaluation_design"]["opponent_model_weight"] == .875
    assert plan["decision_soft_limit_seconds"] == 60 and plan["decision_watchdog_seconds"] == 75
    assert plan["workers"] * 12 == plan["cpu_milli"] // 1000
    assert not any(f.endswith((".zip", ".pkl", ".npz", ".log")) for f in plan["download_files"])
    spec = json.loads((out / "job.json").read_text())["taskGroups"][0]["taskSpec"]
    assert spec["maxRetryCount"] == 0 and spec["maxRunDuration"] == str(plan["task_max_seconds"]) + "s"
    for name, pin in plan["reference_inputs"].items():
        assert ["gcloud", "storage", "cp", "--if-generation-match=0",
                pin["uri"] + "#" + pin["generation"], plan["uri"] + "/inputs/range-dcfr/" + name] in plan["commands"]
    assert plan["commands"][-1][:4] == ["gcloud", "batch", "jobs", "submit"]
    subprocess.run(["bash", "-n", str(out / "run.sh")], check=True)
    shell = (out / "run.sh").read_text()
    if study == "extension":
        assert "hunl_escher.range_dcfr_extension" in shell and "slumbot_cloud" not in shell
        assert plan["total_hands"] == 5600 and plan["cumulative_hands"] == 8000
        assert plan["machine"] == "c4-highcpu-24" and "main.jsonl" in plan["reference_inputs"]
        assert plan["evaluation_design"]["deal_seed"] == evaluator.SEED + 3
    else:
        assert "hunl_escher.sweep_slumbot_cloud" in shell and "--variant range_dcfr" in shell
        assert "SWEEP_SETUP_REMAINING" in shell and "SWEEP_SLUMBOT_WORKER_PID" in shell
        assert "gcloud storage cp /workspace/batch-run.log" not in shell
        extending = study == cfg.N4D_EXTENSION
        task = 141300 if extending else 75600
        assert f"--workers 4 --threads 12 --task-max-seconds {task}" in shell
        assert f"--kill-after=15s {task-15}s /bin/bash" in shell
        assert plan["task_max_seconds"] == task and plan["benchmark_max_seconds"] == (129600 if extending else 64800)
        assert plan["total_hands"] == (8000 if extending else 4000)
        assert plan["budget_unit"] == plan["evaluation_design"]["budget_unit"] == "settled_hands"
        assert plan["evaluation_design"]["total_hand_cap"] == plan["total_hands"]
        assert plan["evaluation_design"]["provider_failure_limit"] == 3
        with pytest.raises(ValueError, match="contract"):
            launch.validate_plan(dict(plan, budget_unit="attempts"))
        assert plan["private_slumbot_session"]
        assert "main.jsonl" not in plan["reference_inputs"]
        machine, memory, physical = (("c4-highcpu-48", 90000, 96) if study == "slumbot-c4"
                                     else ("n4d-custom-48-32768", 28672, 32))
        assert plan["machine"] == machine and plan["physical_memory_gib"] == physical
        assert plan["memory_mib"] == memory
        assert spec["computeResource"] == dict(cpuMilli=48000, memoryMib=memory)
        job = json.loads((out / "job.json").read_text())
        assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == machine
        if study != "slumbot":
            assert plan["hardware_reference"] == cfg.RUNS["slumbot"]
            assert f"env HUNL_RANGE_DCFR_SLUMBOT={study} python -m" in shell
            o = sweep.experiment_design("range_dcfr")
            new = plan["evaluation_design"]
            changed = {k for k in o.keys() | new.keys() if o.get(k) != new.get(k)}
            if extending:
                assert changed == {"experiment", "worker_seeds", "confirmation_hands", "total_hand_cap",
                                   "historical_pooling", "historical_hands", "cumulative_hands",
                                   "reference_slumbot_run", "interpretation"}
                assert plan["cumulative_hands"] == 12000 and new["historical_hands"] == 4000
                assert "benchmark/cumulative_report.json" in plan["download_files"]
                assert set(new["worker_seeds"]).isdisjoint(cfg.design("slumbot-c4")["worker_seeds"])
                for name, pin in cfg.N4D_HISTORY.items():
                    assert pin["uri"] == cfg.ROOT + cfg.RUNS["slumbot"] + "/benchmark/" + name
                    assert ["gcloud", "storage", "cp", "--if-generation-match=0",
                            pin["uri"] + "#" + pin["generation"], plan["uri"] + "/inputs/history/" + name] in plan["commands"]
            else:
                assert changed == {"machine", "memory_mib", "experiment", "worker_seeds"}
            assert set(o["worker_seeds"]).isdisjoint(new["worker_seeds"])
            runtime = tmp_path / "runtime"
            with tarfile.open(out / "source.tar.gz") as archive:
                for file, digest in cfg.N4D_SLUMBOT_FILES.items():
                    assert hashlib.sha256(archive.extractfile("hunl_escher/"+file).read()).hexdigest() == digest
                archive.extractall(runtime, filter="data")
            worker = subprocess.check_output([sys.executable, "-S", "-c", """
from hunl_escher import sweep_slumbot_config as c
import json
assert c.verify_source_integrity()["status"] == "VERIFIED"
assert c.verify_tested_sources("range_dcfr")["status"] == "VERIFIED"
design = c.experiment_design("range_dcfr")
assert c.action_seed("range_dcfr") == design["worker_seeds"][0]
print(json.dumps(design))
"""], cwd=runtime, env=dict(os.environ, HUNL_RANGE_DCFR_SLUMBOT=study))
            assert json.loads(worker) == new
            with pytest.raises(ValueError):
                launch.validate_plan(dict(plan, memory_mib=memory+1))
            with pytest.raises(ValueError):
                launch.validate_plan(dict(plan, uri=cfg.ROOT + cfg.RUNS["slumbot"]))
        else:
            assert plan["machine"] == "n4d-custom-48-32768" and plan["memory_mib"] == 28672
            assert plan["evaluation_design"] == sweep.experiment_design("range_dcfr")
    with pytest.raises(ValueError):
        launch.validate_plan(dict(plan, total_hands=8001))
    with pytest.raises(ValueError):
        launch.validate_plan(dict(plan, job_name=cfg.REFERENCE, uri=cfg.ROOT+cfg.REFERENCE))


def pair(index, gain=2):
    return dict(group_id=index, phase="main", complete=True, legs_bb=[gain, 0], range_dcfr_seats=[0,1],
                range_audit=[], decision_streets={a:[] for a in evaluator.ARMS},
                diagnostics={a:{} for a in evaluator.ARMS},decision_seconds={a:[] for a in evaluator.ARMS})


def test_full_cumulative_and_fresh_pair_accounting(tmp_path):
    original = [pair(i, -1) for i in range(1200)]
    reference = evaluator.summarize(original)
    (tmp_path / "main.jsonl").write_text("".join(json.dumps(r)+"\n" for r in original))
    previous = extension.verify_previous(tmp_path, reference)
    rows = [pair(i) for i in range(1200,4000)]
    fresh, pooled = extension.summarize_followup(previous, rows)
    assert fresh["completed_pairs"] == 2800 and fresh["candidate_total_bb"] == 5600
    assert fresh["result"]["bb_per_100"] == 100
    assert pooled["completed_hands"] == 8000 and pooled["status"] == "COMPLETE"
    assert pooled["candidate_total_bb"] == 4400 and pooled["result"]["bb_per_100"] == pytest.approx(55)
    assert pooled["result"]["observations"] == [4000] and not pooled["result"]["confirmatory"]
    with pytest.raises(ValueError, match="score"):
        extension.verify_previous(tmp_path, dict(reference, candidate_total_bb=0))
    for bad in (pair(1199), pair(4000), pair(1200)):
        with pytest.raises(ValueError):
            extension.summarize_followup(previous, rows + [bad])
    rows[-1].update(complete=False, legs_bb=[200])
    fresh, pooled = extension.summarize_followup(previous, rows)
    assert pooled["completed_hands"] == 7998 and pooled["status"] == "INCOMPLETE"
    assert fresh["candidate_total_bb"] == 5598 and fresh["excluded_unpaired_hands"] == 1


def test_model_and_discounted_policy_bound_to_the_live_adapter(policy, monkeypatch):
    model = policy / "model.npz"
    Predictor(ResidualNet(), .875, {(2,False,(True,)*7)}).save(model)
    with pytest.raises(ValueError, match="checksum"):
        cfg.load_predictor(model)
    monkeypatch.setitem(cfg.SOURCE_FILES, model.name,
        ("fixture","1",model.stat().st_size,hashlib.sha256(model.read_bytes()).hexdigest()))
    agent = SweepSearchAgent(variant="range_dcfr", checkpoint=policy/"P368.pkl")
    try:
        assert type(agent.policy) is RangeDCFRPolicy and agent.policy.config == evaluator.CONFIG
        assert agent.policy.predictor.weight == .875
        assert agent.policy.predictor is agent.policy.beliefs.predictor
        old = agent.policy.beliefs
        agent.reset_hand()
        assert isinstance(agent.policy.beliefs, LearnedBeliefs) and agent.policy.beliefs is not old
        # An exact off-menu opponent raise must use the original translation path.
        view = state().decision_view()
        raise_to = next(i for i in range(view.min_raise_to,view.max_raise_to) if i not in view.native_actions)
        likelihood = agent.policy.beliefs.likelihood(view, raise_to)
        assert len(likelihood)==1326 and agent.policy.beliefs.diagnostics()["opponent_off_menu_likelihood_events"] == 1
        assert not agent.policy.beliefs.updates
    finally:
        agent.close()


def test_slumbot_gate_requires_the_discounted_solver_for_all_workers():
    measurement, cpus = fixture("combined")
    for row in measurement["records"]:
        row["variant"] = "range_dcfr"
        if row["street"] == 2:
            row["solver_diagnostics"]["solver"] = "full48_dcfr_1.5_0_2"
    def passed():
        return preflight.assess_measurement(measurement, cpus, variant="range_dcfr")["admission_gate_passed"]
    assert passed()
    row = next(row for row in measurement["records"] if row["street"] == 2)
    row["solver_diagnostics"].pop("solver")
    assert not passed()


@pytest.mark.parametrize("study", list(cfg.SLUMBOT_PROFILES))
def test_submission_refuses_overlapping_private_matches(tmp_path,monkeypatch,study):
    out = tmp_path / "slumbot"
    launch.build_bundle(out,study=study)
    calls = []
    monkeypatch.setattr(launch.archive, "verify_bucket_location", lambda plan: None)
    monkeypatch.setattr(launch.base, "verify_remote_manifest", lambda plan: None)
    def run(cmd,**kwargs):
        calls.append(cmd)
        return SimpleNamespace(stdout=json.dumps([dict(name="jobs/hunl-other-slumbot",status={"state":"RUNNING"})]))
    monkeypatch.setattr(launch.subprocess,"run",run)
    with pytest.raises(ValueError,match="still active"):
        launch.submit_prepared(out)
    assert len(calls)==1 and calls[0][:4]==["gcloud","batch","jobs","list"]


def _synthetic_worker(pipe, cpus, checkpoint, stage, assets, deadline):
    while True:
        i = pipe.recv()
        if i is None:
            break
        pipe.send(("row", pair(i)))
    pipe.close()


def test_spawned_workers_continue_at_first_unused_deal(monkeypatch):
    import time
    from hunl_escher import combined_affinity, range_dcfr_cloud
    monkeypatch.setattr(combined_affinity,"allocate_cpu_sets",lambda *_: [[0],[1]])
    monkeypatch.setattr(range_dcfr_cloud,"_worker",_synthetic_worker)
    rows, report = [], {}
    range_dcfr_cloud.parallel("main", 12, None, None, time.monotonic()+60, rows.append,
                              report, first_id=1200)
    assert sorted(r["group_id"] for r in rows) == list(range(1200,1212))
    assert report["workers_stopped"] and report["interrupted_indices"] == []


def test_reference_pins_checked_before_submission(tmp_path, monkeypatch):
    path = tmp_path / "bundle"
    launch.build_bundle(path, study="extension")
    monkeypatch.setattr(launch.archive,"verify_bucket_location",lambda *_: None)
    monkeypatch.setattr(launch.base,"verify_remote_manifest",lambda *_: None)
    monkeypatch.setattr(launch.base,"verify_empty_prefix",lambda *_: None)
    def run(cmd, **kwargs):
        if cmd[:4] == ["gcloud","batch","jobs","list"]:
            return SimpleNamespace(stdout="[]")
        assert cmd[:4] == ["gcloud","storage","objects","describe"]
        return SimpleNamespace(stdout='{"generation":"wrong","size":0}')
    monkeypatch.setattr(launch.subprocess,"run",run)
    with pytest.raises(ValueError,match="changed before staging"):
        launch.submit_prepared(path)


def test_failed_model_verification_stops_before_play(tmp_path, monkeypatch):
    import time
    from hunl_escher import parallel_search_cloud
    uri = cfg.ROOT + cfg.RUNS["extension"]
    monkeypatch.setenv("RANGE_DCFR_STARTED",str(int(time.time())))
    monkeypatch.setattr(extension, "verify_source_integrity",lambda: {})
    monkeypatch.setattr(extension, "download_policy",lambda *a,**kw: (tmp_path/"P368.pkl",{}))
    monkeypatch.setattr(parallel_search_cloud, "storage",lambda cmd,src,dst: dst.write_bytes(b"corrupt"))
    monkeypatch.setattr(extension,"storage",lambda *a: None)
    monkeypatch.setattr(extension,"parallel", lambda *a,**kw: pytest.fail("must not play"))
    with pytest.raises(ValueError,match="checksum"):
        extension.run_worker(tmp_path/"bad",cfg.benchmark_profile(368)["uri"],uri)
    status = json.loads((tmp_path/"bad/cloud_status.json").read_text())
    assert status["status"] == "FAILED" and status["completed_pairs"] == 0
