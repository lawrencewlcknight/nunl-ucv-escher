"""Offline qualification, isolation and submission guards for the two live profiles."""
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from threading import Barrier
from types import SimpleNamespace

import numpy as np
import pytest

from test_range_dcfr import Prior, launch
from test_sweep_slumbot import Sessions, cheap_worker, coordinator_preflight, frozen_source, policy
import launch_range_v2_slumbot as pair
from hunl_escher import range_v2_slumbot as cfg, range_v2_slumbot_policy as live
from hunl_escher import sweep_slumbot, sweep_slumbot_config as config
from hunl_escher.game import load_hunl_game
from hunl_escher.range_dcfr_model import Predictor, ResidualNet
from hunl_escher.range_v2_model import CONTEXTS, PredictorV2, RangeNet
from hunl_escher.river_sweep_preflight import fixed_position
from hunl_escher.sweep_slumbot_policy import make_search_policy
from hunl_escher.sweep_slumbot_preflight import POSITIONS


@pytest.fixture(scope="module")
def jobs(tmp_path_factory):
    return pair.bundles(tmp_path_factory.mktemp("paired-matches"))


def test_same_engine_separate_anonymous_samples(jobs, monkeypatch):
    streams = set()
    for directory, plan in jobs:
        assert launch.validate_prepared(directory) == plan
        profile = plan["study"]
        monkeypatch.setenv("HUNL_RANGE_DCFR_SLUMBOT", profile)
        spec = json.loads((directory / "job.json").read_text())
        alloc = spec["allocationPolicy"]
        task = spec["taskGroups"][0]["taskSpec"]
        assert alloc["location"]["allowedLocations"] == ["regions/us-central1"]
        assert alloc["instances"][0]["policy"]["machineType"] == "n4d-custom-48-32768"
        assert plan["physical_memory_gib"] == 32 and plan["bucket_location"] == "EUROPE-WEST1"
        assert task["computeResource"] == dict(cpuMilli=48000, memoryMib=28672)
        assert task["maxRetryCount"] == 0 and task["maxRunDuration"] == "141300s"
        assert plan["benchmark_max_seconds"] == 36*3600
        assert plan["source_uri"] == cfg.P368_URI and plan["source_objects"] == cfg.P368_OBJECTS
        assert plan["job_name"] == cfg.RUNS[profile]
        assert "HUNL_RANGE_DCFR_SLUMBOT=" + profile in (directory / "run.sh").read_text()
        config.verify_tested_sources("range_dcfr")
        design = plan["evaluation_design"]
        assert design == config.experiment_design("range_dcfr")
        assert design["anonymous_session"] and design["private_slumbot_session"]
        assert not design["training"] and not design["historical_pooling"]
        assert design["budget_unit"] == "settled_hands" and plan["pilot_hands"] == 0
        assert plan["total_hands"] == design["total_hand_cap"] == design["confirmation_hands"] == 8000
        assert plan["workers"] == 4 and plan["native_threads_per_worker"] == 12
        assert design["worker_seeds"][0] == config.action_seed("range_dcfr")
        streams.update(design["worker_seeds"])
        specialist = profile == cfg.SPECIALIST
        assert design["slumbot_calibration"] == specialist
        assert design["calibration_scale"] == float(specialist)
        assert set(plan["reference_inputs"]) == {"model.npz", "report.json", "preflop.npz",
                                                  "private.npz" if specialist else "general.npz"}
        for pin in plan["reference_inputs"].values():
            assert any(pin["uri"]+"#"+pin["generation"] in cmd for cmd in plan["commands"])
        assert not any("history/" in str(cmd) for cmd in plan["commands"])
        with pytest.raises(ValueError):
            launch.validate_plan(dict(plan, total_hands=4000))
        with pytest.raises(ValueError):
            launch.validate_plan(dict(plan, historical_objects={"old": {}}))
    assert len(streams) == 8
    assert jobs[0][1]["configurations"] == jobs[1][1]["configurations"]
    assert pair.bundles(jobs[0][0].parent) == jobs


@pytest.mark.parametrize("extension,parent,history,seed", [
    (cfg.GENERAL_EXTENSION, cfg.GENERAL, cfg.GENERAL_HISTORY, 36830101),
    (cfg.SPECIALIST_EXTENSION, cfg.SPECIALIST, cfg.SPECIALIST_HISTORY, 36830201),
])
def test_extension_preserves_agent_and_uses_only_its_own_original_history(
        jobs, tmp_path, monkeypatch, extension, parent, history, seed):
    old = next(plan for _, plan in jobs if plan["study"] == parent)
    output = tmp_path / extension
    plan = launch.build_bundle(output, study=extension)
    assert launch.validate_prepared(output) == plan
    assert plan["job_name"] == cfg.RUNS[extension]
    assert plan["uri"] == cfg.v1.ROOT + plan["job_name"]
    assert plan["total_hands"] == 8000 and plan["cumulative_hands"] == 16000
    assert plan["reference_inputs"] == old["reference_inputs"]
    assert plan["source_objects"] == old["source_objects"]
    assert plan["benchmark_max_seconds"] == 36*3600 and plan["task_max_seconds"] == 141300
    assert "benchmark/cumulative_report.json" in plan["download_files"]
    assert "HUNL_RANGE_DCFR_SLUMBOT=" + extension + " " in (output/"run.sh").read_text()
    monkeypatch.setenv("HUNL_RANGE_DCFR_SLUMBOT", extension)
    design = plan["evaluation_design"]
    assert design == config.experiment_design("range_dcfr")
    assert design["reference_slumbot_run"] == old["job_name"]
    assert design["historical_pooling"] and design["historical_hands"] == 8000
    assert design["worker_seeds"] == list(range(config.action_seed("range_dcfr"),
                                               config.action_seed("range_dcfr")+4))
    assert design["slumbot_calibration"] == (parent == cfg.SPECIALIST)
    assert design["calibration_scale"] == float(parent == cfg.SPECIALIST)
    assert design["worker_seeds"] == list(range(seed, seed + 4))
    for other in cfg.RUNS:
        if other != extension:
            assert set(design["worker_seeds"]).isdisjoint(cfg.design(other)["worker_seeds"])
    previous = old["evaluation_design"]
    assert {k for k in design.keys() | previous.keys() if design.get(k) != previous.get(k)} == {
        "experiment", "worker_seeds", "historical_pooling", "reference_slumbot_run",
        "historical_hands", "cumulative_hands", "interpretation"}
    assert set(plan["historical_objects"]) == {"hand_results.jsonl", "report.json"}
    for name, pin in plan["historical_objects"].items():
        assert pin["uri"] == old["uri"] + "/benchmark/" + name
        assert ["gcloud", "storage", "cp", "--if-generation-match=0",
                pin["uri"]+"#"+pin["generation"], plan["uri"]+"/inputs/history/"+name] in plan["commands"]
    other = cfg.SPECIALIST if parent == cfg.GENERAL else cfg.GENERAL
    assert cfg.RUNS[other] not in json.dumps(plan)
    assert cfg.MODELS[other][0] not in json.dumps(plan)
    assert cfg.MODELS[parent][0] in plan["reference_inputs"]
    assert plan["historical_objects"] == history
    for changes in (dict(total_hands=16000), dict(historical_objects={}), dict(uri=old["uri"]),
                    dict(historical_objects=cfg.HISTORY[other]), dict(reference_inputs=cfg.pins(other)),
                    dict(evaluation_design=dict(design, worker_seeds=previous["worker_seeds"]))):
        with pytest.raises(ValueError):
            launch.validate_plan(dict(plan, **changes))


@pytest.mark.parametrize("study", cfg.RUNS)
def test_frozen_inputs_and_hand_boundary(study, tmp_path, monkeypatch):
    monkeypatch.setenv("HUNL_RANGE_DCFR_SLUMBOT", study)
    generic = study in (cfg.GENERAL, cfg.GENERAL_EXTENSION, cfg.GENERAL_FINAL)
    game = load_hunl_game()
    tree = live.Tree(game)
    weights = tree.mask * np.arange(1., 8.)
    rows = np.broadcast_to((weights/weights.sum(1, keepdims=True))[:, None], tree.shape).copy()
    tree.save(tmp_path/"preflop.npz", rows)
    base = Predictor(ResidualNet(), .875, [])
    offsets = np.zeros((CONTEXTS, 2, 7))
    offsets[:, 0, 1] = .5
    model = PredictorV2(RangeNet(), base, np.full((CONTEXTS, 2), .75), None if generic else offsets)
    model_path = tmp_path/cfg.MODELS[study][0]
    model.save(model_path)
    pins = {f.name: dict(size=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest())
            for f in tmp_path.glob("*.npz")}
    monkeypatch.setattr(cfg, "pins", lambda key: pins)
    monkeypatch.setattr(live, "load_predictor", lambda path: base)
    checkpoint = tmp_path/"P368.pkl"
    agent = make_search_policy("range_dcfr", game, Prior(), checkpoint=checkpoint)
    try:
        assert isinstance(agent, live.OfflineRangeV2Policy)
        assert (agent.predictor.offsets is None) == generic
        for spec in POSITIONS:
            agent.reset_hand()
            assert not agent.beliefs.updates
            target = fixed_position(game, spec).decision_view()
            live.replay_early_streets(agent, spec, target)
            _, reach = agent.beliefs.at(target)
            assert [v.street for v, *_ in agent.beliefs.updates] == list(range(target.street))
            assert np.isfinite(reach).all()
        for size, expected in ((250, "interpolated"), (700, "fallback")):
            agent.reset_hand()
            state = game.new_initial_state()
            for card in (48, 49, 0, 1):
                state.apply_native_action(card)
            state.apply_native_action(size)
            view = state.decision_view()
            assert agent.lookup(view)[1] == expected
            action = agent.action_probabilities_from_view(view)
            if expected == "fallback":
                assert action == Prior().action_probabilities_from_view(view)
            else:
                assert action != Prior().action_probabilities_from_view(view)
    finally:
        agent.close()
    model_path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="input mismatch"):
        live.load_inputs(game, checkpoint, study)
    (tmp_path/("private.npz" if generic else "general.npz")).touch()
    with pytest.raises(ValueError, match="Both v2 predictors"):
        live.load_inputs(game, checkpoint, study)


@pytest.mark.parametrize("study", cfg.RUNS)
def test_private_session_accounting(study, tmp_path, policy, coordinator_preflight, monkeypatch):
    monkeypatch.setenv("HUNL_RANGE_DCFR_SLUMBOT", study)
    output = tmp_path / "benchmark"
    report = sweep_slumbot.run_benchmark(policy, output, variant="range_dcfr", smoke=True,
        transport=Sessions(output=output), _worker_target=cheap_worker)
    assert report["experiment"] == cfg.RUNS[study]
    assert report["status"] == "COMPLETE" and report["workers_stopped"]
    assert report["completed_pilot_hands"] == 0 and report["completed_confirmation_hands"] == 8
    assert report["slumbot_calibration"] == (study in (cfg.SPECIALIST, cfg.SPECIALIST_EXTENSION, cfg.SPECIALIST_FINAL))


@pytest.mark.parametrize("final", [False, True])
def test_parallel_pair_submission_and_reconnect(jobs, monkeypatch, tmp_path, final):
    if final:
        jobs = pair.bundles(tmp_path, final=True)
    staged, launched = [], []
    commands = [cmd for _, plan in jobs for cmd in plan["commands"][:-1]]
    concurrent = Barrier(2, timeout=5)

    def run(cmd, **kwargs):
        if cmd in commands:
            staged.append(cmd)
        else:
            assert sorted(staged) == sorted(commands)
            assert cmd in [plan["commands"][-1] for _, plan in jobs]
            concurrent.wait()
            launched.append(cmd[4])

    monkeypatch.setattr(pair.subprocess, "run", run)
    monkeypatch.setattr(pair, "submitted", lambda plan: "RUNNING" if plan["job_name"] in launched else None)
    monkeypatch.setattr(launch, "check_submission", lambda plan, verified_peer: None)
    pair.submit(jobs)
    pair.submit(jobs)
    expected = cfg.FINAL_PAIR if final else cfg.ORIGINAL_PAIR
    assert sorted(launched) == sorted(cfg.RUNS[s] for s in expected)
    assert sorted(staged) == sorted(commands)


def test_no_launch_when_either_stage_fails(jobs, monkeypatch):
    def stage(plan):
        if plan["study"] == cfg.SPECIALIST:
            raise ValueError("Staging failed")
    monkeypatch.setattr(pair, "submitted", lambda plan: None)
    monkeypatch.setattr(launch, "check_submission", lambda plan, verified_peer: None)
    monkeypatch.setattr(pair, "stage", stage)
    monkeypatch.setattr(pair, "start", lambda plan: pytest.fail("Started with incomplete staging"))
    with pytest.raises(ValueError, match="Staging failed"):
        pair.submit(jobs)


@pytest.mark.parametrize("existing", [*cfg.ORIGINAL_PAIR, *cfg.FINAL_PAIR])
def test_only_verified_counterpart_can_overlap(jobs, existing, monkeypatch, tmp_path):
    if existing in cfg.FINAL_PAIR:
        jobs = pair.bundles(tmp_path, final=True)
    peer = cfg.RUNS[existing]
    pending = next(plan for _, plan in jobs if plan["study"] != existing)
    monkeypatch.setattr(launch.archive, "verify_bucket_location", lambda plan: None)
    monkeypatch.setattr(launch.base, "verify_remote_manifest", lambda plan: None)
    monkeypatch.setattr(launch.base, "verify_empty_prefix", lambda plan: None)
    active = [dict(name="jobs/"+peer, status={"state":"RUNNING"})]
    pins = {v["uri"]+"#"+v["generation"]: v for group in ("reference_inputs", "historical_objects")
            for v in pending.get(group, {}).values()}
    for name, obj in pending["source_objects"].items():
        pins[pending["source_uri"]+"/"+name+"#"+obj["generation"]] = dict(
            generation=obj["generation"], size=obj["bytes"])

    def run(cmd, **kwargs):
        if cmd[:4] == ["gcloud", "batch", "jobs", "list"]:
            return SimpleNamespace(stdout=json.dumps(active))
        assert cmd[:4] == ["gcloud", "storage", "objects", "describe"]
        return SimpleNamespace(stdout=json.dumps(pins[cmd[4]]))

    monkeypatch.setattr(pair.subprocess, "run", run)
    monkeypatch.setattr(pair, "submitted", lambda plan: "RUNNING" if plan["study"] == existing else None)
    events = []
    monkeypatch.setattr(pair, "stage", lambda plan: events.append(("stage", plan["study"])))
    monkeypatch.setattr(pair, "start", lambda plan: events.append(("start", plan["study"])))
    with pytest.raises(ValueError, match="still active"):
        launch.check_submission(pending)
    pair.submit(jobs)
    assert events == [("stage", pending["study"]), ("start", pending["study"])]
    active.append(dict(name="jobs/hunl-slumbot-other", status={"state":"SCHEDULED"}))
    with pytest.raises(ValueError, match="still active"):
        pair.submit(jobs)
    active[-1]["name"] = "jobs/" + pending["job_name"]
    with pytest.raises(ValueError, match="Duplicate"):
        pair.submit(jobs)
    assert len(events) == 2


def test_specialist_extension_only_submits_alongside_verified_general(tmp_path, monkeypatch):
    general_dir = tmp_path / ("cloud-" + cfg.RUNS[cfg.GENERAL_EXTENSION])
    specialist_dir = tmp_path / ("cloud-" + cfg.RUNS[cfg.SPECIALIST_EXTENSION])
    general = launch.build_bundle(general_dir, study=cfg.GENERAL_EXTENSION)
    specialist = launch.build_bundle(specialist_dir, study=cfg.SPECIALIST_EXTENSION)
    for module, name in ((launch.archive, "verify_bucket_location"), (launch.base, "verify_remote_manifest"),
                         (launch.base, "verify_empty_prefix")):
        monkeypatch.setattr(module, name, lambda plan: None)
    active = [dict(name="jobs/" + general["job_name"], status={"state": "RUNNING"})]
    remote = dict(general)
    pins = {p["uri"] + "#" + p["generation"]: p
            for group in ("reference_inputs", "historical_objects") for p in specialist[group].values()}
    for name, obj in specialist["source_objects"].items():
        pins[specialist["source_uri"] + "/" + name + "#" + obj["generation"]] = dict(
            generation=obj["generation"], size=obj["bytes"])
    staged = []

    def run(cmd, **kwargs):
        if cmd[:4] == ["gcloud", "batch", "jobs", "list"]:
            return SimpleNamespace(stdout=json.dumps(active))
        if cmd[:3] == ["gcloud", "storage", "cat"]:
            assert cmd[3] == general["uri"] + "/launch.json"
            return SimpleNamespace(stdout=json.dumps(remote))
        if cmd[:4] == ["gcloud", "storage", "objects", "describe"]:
            return SimpleNamespace(stdout=json.dumps(pins[cmd[4]]))
        staged.append(cmd)

    monkeypatch.setattr(launch.subprocess, "run", run)
    with pytest.raises(ValueError, match="still active"):
        launch.submit_prepared(specialist_dir)
    with pytest.raises(ValueError, match="Only the Specialist"):
        launch.submit_prepared(general_dir, alongside_general_extension=True)
    remote["source_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Conflicting remote"):
        launch.submit_prepared(specialist_dir, alongside_general_extension=True)
    remote.update(general)
    active.append(dict(name="jobs/other-slumbot", status={"state": "QUEUED"}))
    with pytest.raises(ValueError, match="still active"):
        launch.submit_prepared(specialist_dir, alongside_general_extension=True)
    active[-1]["name"] = "jobs/" + specialist["job_name"]
    with pytest.raises(ValueError, match="Duplicate"):
        launch.submit_prepared(specialist_dir, alongside_general_extension=True)
    assert not staged
    active.pop()
    launch.submit_prepared(specialist_dir, alongside_general_extension=True)
    assert staged == specialist["commands"]


@pytest.mark.parametrize("study", cfg.ORIGINAL_PAIR)
def test_worker_uses_staged_copy_and_fresh_samples(study, tmp_path, monkeypatch):
    from hunl_escher import sweep_slumbot_cloud as cloud
    monkeypatch.setenv("HUNL_RANGE_DCFR_SLUMBOT", study)
    monkeypatch.setattr(cloud.config, "verify_source_integrity", lambda: {})
    monkeypatch.setattr(cloud, "storage", lambda *args: None)
    monkeypatch.setattr(cloud, "download_history", lambda *args, **kw: pytest.fail("Unexpected pooling"))
    uri = cfg.v1.ROOT + cfg.RUNS[study]
    workspace = tmp_path / "worker"
    with pytest.raises(ValueError, match="P368"):
        cloud.run_worker(workspace, "gs://wrong/source", uri, variant="range_dcfr")
    with pytest.raises(ValueError, match="dedicated"):
        cloud.run_worker(workspace, cfg.P368_URI, uri+"-other", variant="range_dcfr")

    calls = []
    def download(source, root, download_uri):
        assert source == cloud.base.benchmark_profile(368)["uri"] and download_uri == uri+"/inputs"
        return root/"P368.pkl", {"source_uri": source}

    def score(root, output, **settings):
        assert calls == [(study, uri, root)]
        assert settings["workers"] == 4 and settings["max_seconds"] == 36*3600
        return dict(status="COMPLETE", completed_confirmation_hands=8000, workers_stopped=True)
    monkeypatch.setattr(cloud, "download_policy", download)
    monkeypatch.setattr(cfg, "download_inputs", lambda *args: calls.append(args))
    monkeypatch.setattr(sweep_slumbot, "run_benchmark", score)
    result = cloud.run_worker(workspace, cfg.P368_URI, uri, variant="range_dcfr")
    assert result["source_verification"]["staging_source_uri"] == cfg.P368_URI
    assert result["benchmark"]["completed_confirmation_hands"] == 8000
    assert "cumulative_analysis" not in result

def test_final_pair_frozen_runtime_and_history(jobs, tmp_path):
    final = pair.bundles(tmp_path, final=True)
    assert final == pair.bundles(tmp_path, final=True)
    with pytest.raises(ValueError, match="pair"):
        pair.submit([jobs[0], final[1]])
    streams = {seed for s in (*cfg.ORIGINAL_PAIR, cfg.GENERAL_EXTENSION, cfg.SPECIALIST_EXTENSION)
               for seed in cfg.design(s)["worker_seeds"]}
    streams.update(range(cfg.v3.SEED, cfg.v3.SEED+4))
    for (directory, plan), (_, original) in zip(final, jobs):
        profile = plan["study"]
        design = plan["evaluation_design"]
        assert plan["total_hands"] == design["total_hand_cap"] == design["confirmation_hands"] == 4000
        assert design["historical_hands"] == 16000
        assert plan["cumulative_hands"] == design["cumulative_hands"] == 20000
        assert not plan["training"] and plan["pilot_hands"] == 0 and plan["private_slumbot_session"]
        assert not streams.intersection(design["worker_seeds"])
        streams.update(design["worker_seeds"])
        for field in ("source_objects", "source_uri", "reference_inputs", "machine", "task_max_seconds",
                      "workers", "native_threads_per_worker", "project", "region", "output_bucket"):
            assert plan[field] == original[field]
        assert design["slumbot_calibration"] == (profile == cfg.SPECIALIST_FINAL)
        assert design["calibration_scale"] == float(profile == cfg.SPECIALIST_FINAL)
        assert plan["historical_objects"].keys() == {
            "report.json", "hand_results.jsonl", "second_report.json", "second_hand_results.jsonl"}
        for name, pin in plan["historical_objects"].items():
            parent = original["job_name"] if not name.startswith("second_") else cfg.RUNS[cfg.SECOND_SAMPLE[profile]]
            assert pin["uri"] == cfg.v1.ROOT + parent + "/benchmark/" + name.removeprefix("second_")
            assert ["gcloud", "storage", "cp", "--if-generation-match=0", pin["uri"]+"#"+pin["generation"],
                    plan["uri"] + "/inputs/history/" + name] in plan["commands"]
        with pytest.raises(ValueError):
            launch.validate_plan(dict(plan, historical_objects=cfg.HISTORY[original["study"]]))
        with pytest.raises(ValueError):
            launch.validate_plan(dict(plan, total_hands=8000))
        # Execute the same module imports as a fresh VM, including the pre-v3 adapter pin.
        root = directory/"unpacked"
        with tarfile.open(directory/"source.tar.gz") as bundle:
            bundle.extractall(root, filter="data")
        check = """
from hunl_escher import sweep_slumbot_config as config
import json
config.verify_tested_sources("range_dcfr")
print(json.dumps(config.experiment_design("range_dcfr")))
"""
        result = subprocess.check_output([sys.executable, "-S", "-c", check], cwd=root,
            env=dict(os.environ, HUNL_RANGE_DCFR_SLUMBOT=profile, PYTHONPATH=""))
        assert json.loads(result) == design
