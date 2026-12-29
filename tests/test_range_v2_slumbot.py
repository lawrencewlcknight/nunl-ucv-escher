"""Offline qualification, isolation and submission guards for the two live profiles."""
import hashlib
import json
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


@pytest.mark.parametrize("study", cfg.RUNS)
def test_frozen_inputs_and_hand_boundary(study, tmp_path, monkeypatch):
    monkeypatch.setenv("HUNL_RANGE_DCFR_SLUMBOT", study)
    generic = study == cfg.GENERAL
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
    assert report["slumbot_calibration"] == (study == cfg.SPECIALIST)


def test_sequential_submission_and_reconnect(jobs, monkeypatch):
    events = []
    remote = {}
    def submit(directory):
        name = directory.name.removeprefix("cloud-")
        events.append(name)
        remote[name] = "RUNNING"
    def wait(plan):
        events.append("wait")
        remote[plan["job_name"]] = "SUCCEEDED"
    monkeypatch.setattr(pair, "submitted", lambda plan: remote.get(plan["job_name"]))
    monkeypatch.setattr(launch, "submit_prepared", submit)
    monkeypatch.setattr(pair, "wait_for_general", wait)
    pair.submit(jobs)
    pair.submit(jobs)
    assert events == [cfg.RUNS[cfg.GENERAL], "wait", cfg.RUNS[cfg.SPECIALIST], "wait"]


@pytest.mark.parametrize("state,total,stopped,ok", [
    ("FAILED", 8000, True, False), ("SUCCEEDED", 7999, True, False),
    ("SUCCEEDED", 8000, False, False), ("SUCCEEDED", 8000, True, True)])
def test_require_complete_first_sample(jobs, state, total, stopped, ok, monkeypatch):
    plan = jobs[0][1]
    report = dict(status="COMPLETE_WITH_DISCARDS", completed_confirmation_hands=total,
                  experiment=plan["job_name"], workers_stopped=stopped)
    replies = iter(["RUNNING", state, json.dumps(report)])
    monkeypatch.setattr(pair.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=next(replies)))
    monkeypatch.setattr(pair.time, "sleep", lambda seconds: None)
    if ok:
        pair.wait_for_general(plan)
    else:
        with pytest.raises(RuntimeError):
            pair.wait_for_general(plan)


@pytest.mark.parametrize("study", cfg.RUNS)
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
