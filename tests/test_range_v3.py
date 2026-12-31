"""Offline tests of full-search quotas, range updates and private deployment."""
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from test_range_dcfr import Prior, state
import launch_range_v3 as launch
from hunl_escher import range_v3_cloud as cloud, range_v3_profile as profile
from hunl_escher import range_v3_study as study
from hunl_escher.modicum import HAND_INDEX, HANDS, BlueprintOracle
from hunl_escher.range_v2_model import V2Beliefs, initial_styles
from hunl_escher.range_v3_model import Residual, Ensemble, assess, inputs, large
from hunl_escher.range_v3_policy import equity, V3Beliefs, RangeV3Policy
from hunl_escher.rebel_belief import PBS
from hunl_escher.strategic_features import rank_cards

PIN = "12000:1799000000000000:123456:" + "1"*64


class General:
    def forecast(self, pbs, prior, styles):
        return prior, np.repeat(prior[:, None], initial_styles().shape[1], axis=1), 0.


def toy(v):
    s = state(v.street == 2)
    pbs = PBS.from_state(s, np.ones((2, len(HANDS))))
    b = np.tile(np.array(v.legal_mask)/sum(v.legal_mask), (len(HANDS), 1))
    x, _, _ = inputs(pbs, b)
    nets = [Residual(x.shape[1]) for _ in range(5)]
    with torch.no_grad():
        for net in nets:
            net.layers[-1].weight[6].fill_(.1)
    return Ensemble(nets, .5)


@pytest.mark.parametrize("board", [(8, 13, 20, 31), (8, 13, 20, 31, 35)])
def test_exact_call_against_direct_enumeration(board):
    hero = (1, 2)
    opponents = {(3, 4): 1., (5, 40): 3., (1, 12): 10., (8, 27): 15.}
    mass = np.zeros(len(HANDS))
    direct = []
    for villain, w in opponents.items():
        mass[HAND_INDEX[villain]] = w
        if set(villain).intersection((*hero, *board)):
            continue
        rivers = [()] if len(board) == 5 else [(i,) for i in range(52) if i not in (*hero, *villain, *board)]
        assert len(rivers) == (44 if len(board) == 4 else 1)
        a, b = [rank_cards(np.array([(*hand, *board, *r) for r in rivers]))[0]
                for hand in (hero, villain)]
        direct.append((w, np.mean((a>b)+.5*(a==b))))
    got = equity(board, mass)
    assert got[HAND_INDEX[hero]] == pytest.approx(sum(w*e for w,e in direct)/4)
    assert np.isnan(got[HAND_INDEX[(8, 12)]])


def test_ensemble_uncertainty_and_support_gates():
    base = np.full((100, 2), .5)
    pred = np.repeat(base[None], 5, 0)
    e = np.array([0., 1.])
    mass = np.ones(100)/100
    assert assess(pred, base, mass, e)[2]["trust"] == pytest.approx(1)
    assert assess(pred, base, np.eye(100)[0], e)[2]["trust"] == 0
    pred[:3, :50, 1] = pred[3:, 50:, 1] = .001
    assert assess(pred, base, mass, e)[2]["trust"] == 0


def test_only_large_opponent_raises_change_frozen_likelihoods():
    s = state()
    view = s.decision_view()
    assert not large(view, 1) and not large(view, 200) and large(view, 20000)
    oracle = BlueprintOracle(Prior(), 20000)
    network = toy(view)
    beliefs = V3Beliefs(s.get_game(), oracle, 1e-6, General(), network)
    v2 = V2Beliefs(s.get_game(), oracle, 1e-6, General())
    np.testing.assert_equal(beliefs.likelihood(view, 1), v2.likelihood(view, 1))
    value = beliefs.likelihood(view, 20000)
    assert not np.allclose(value, v2.likelihood(view, 20000))
    assert not value.flags.writeable
    assert beliefs.likelihood(view, 20000) is value and len(beliefs.events) == 1
    own = V3Beliefs(s.get_game(), oracle, 1e-6, General(), network)
    own.commit_rows(view, None, Prior().action_probabilities_from_view(view))
    own.likelihood(view, 20000)
    assert not own.events


@pytest.mark.parametrize("turn", [True, False])
def test_exact_policy_uses_pot_odds_and_commits_every_holding(turn):
    s = state(turn)
    net = toy(s.decision_view())
    s.apply_native_action(20000)
    view = s.decision_view()
    policy = RangeV3Policy(s.get_game(), Prior(), study.CONFIG, predictor=General(),
                           tree=None, profile=None, ensemble=net)
    try:
        row = policy.action_probabilities_from_view(view)
        diagnostics = policy.v3_record
        assert diagnostics["jam"] == "exact" and diagnostics["call_threshold"] == pytest.approx(.4975)
        assert row[1] == float(diagnostics["equity"] >= .4975)
        assert len(policy.last_rows) == (1128 if turn else 1081)
        committed = policy.beliefs.likelihood(view, 1)
        for i, r in policy.last_rows.items():
            assert committed[i] == r[1] and r[0]+r[1] == 1.
        policy.reset_hand()
        assert not policy.beliefs.events and not policy.v3_record
    finally:
        policy.close()


def test_quotas_and_active_teacher_balance():
    assert Counter(map(study.stratum,range(10000))) == {
        "raise":2000, "river_overbet":3000, "turn_overbet":2000, "large_pot":3000}
    pool = [dict(index=i, disagreement=i) for i in cloud.POOL]
    ids = list(range(10000)) + study.active_indices(pool)
    assert len(ids) == len(set(ids)) == 12000
    assert Counter(study.TEACHERS[i%3] for i in ids) == cloud.design()["full_search_teachers"]
    assert min(ids[10000:]) >= 11999
    assert not set(ids).intersection((*cloud.STYLES, *cloud.TUNE, *cloud.TEST))


def test_sample_train_reload_and_score(tmp_path):
    game = state().get_game()
    deadline = time.monotonic()+90
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for i in (0, 3, 6, 8, 30100, 40100):
            kind = study.stratum(i) if i<10 else "natural"
            study.example(game, Prior(), {"predictor":General()}, tmp_path, i, kind, deadline, style=True)
        net = study.fit(tmp_path, [0,3,6,8], deadline, epochs=2, rows=32)
        path = tmp_path/"test.npz"
        net.save(path)
        restored = Ensemble.load(path)
        for i in (30100,40100):
            assert study.evaluate(tmp_path, [i], net, deadline) == study.evaluate(tmp_path,[i],restored,deadline)
        with np.load(tmp_path/"6.npz") as data:
            predictions = restored.predict(data["x"], data["base"])
            assert predictions.shape == (5,1128,7)
            assert (predictions[:, data["base"] == 0] == 0).all()
    finally:
        torch.set_num_threads(original)


def test_rejected_teacher_not_counted(tmp_path, monkeypatch):
    monkeypatch.setattr(study,"solve",lambda *args: None)
    with pytest.raises(RuntimeError, match="teacher rejections"):
        study.example(state().get_game(),Prior(),{},tmp_path,6,"turn_overbet", time.monotonic()+30)
    assert not list(tmp_path.glob("*.npz"))


def test_bundles_and_live_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(launch,"committed_archive",lambda path:launch.archive.source_archive(launch.ROOT,path))
    train = launch.prepare(tmp_path)
    play = launch.prepare(tmp_path, PIN)
    assert train == launch.prepare(tmp_path) and play == launch.prepare(tmp_path,PIN)
    assert train["source_sha256"] == play["source_sha256"]
    assert train["evaluation_design"] == cloud.design() and train["total_hands"] == 0
    assert play["total_hands"] == 8000 and play["pilot_hands"] == 0
    assert "private.npz" not in json.dumps([play,train])
    for job in (train,play):
        folder = tmp_path/("cloud-"+job["job_name"])
        spec = json.loads((folder/"job.json").read_text())
        task = spec["taskGroups"][0]["taskSpec"]
        assert task["maxRetryCount"] == 0 and spec["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "n4d-custom-48-32768"
        assert job["bucket_location"] == "EUROPE-WEST1" and job["region"] == "us-central1"
        assert job["workers"] == 4 and job["native_threads_per_worker"] == 12
        assert task["maxRunDuration"] == ("141300s" if job["slumbot"] else "230400s")
        subprocess.run(["bash","-n",str(folder/"run.sh")],check=True)
    env = dict(os.environ, HUNL_RANGE_DCFR_SLUMBOT=profile.PROFILE,HUNL_V3_MODEL_PIN=PIN)
    program = ("import json; from hunl_escher.sweep_slumbot_config import *; "
               "verify_tested_sources('range_dcfr'); print(json.dumps(experiment_design('range_dcfr')))")
    assert json.loads(subprocess.check_output([sys.executable,"-S","-c",program],env=env,
                       cwd=launch.ROOT)) == play["evaluation_design"]
    (folder/"run.sh").write_text("false")
    with pytest.raises(ValueError):
        launch.prepare(tmp_path,PIN)


def test_gate_requires_all_targets_and_independent_test(monkeypatch):
    plan = launch.contract()
    model = dict(size=123456,sha256="1"*64)
    report = dict(experiment=profile.TRAIN, status="QUALIFIED", passed=True, workers_stopped=True,
                  full_targets=12000,style_targets=8000,heldout_targets=512,selected_checkpoint=12000,
                  teachers=cloud.design()["full_search_teachers"],strata=cloud.design()["training_strata"],
                  checkpoints=[2000,6000,12000],test=dict(positions=256,coverage=.9,v3_js=.1,general_js=.2),
                  artifacts={"v3-12000.npz":model},model=model)
    monkeypatch.setattr(launch,"remote",lambda *args:report if args[1]=="cat" else dict(size=123456,generation="1799000000000000"))
    assert launch.qualified_pin(plan)==PIN
    for field, value in (("full_targets",11999),("passed",False),("workers_stopped",False),
                         ("status","REJECTED"),("test",dict(positions=256,coverage=1,v3_js=.4,general_js=.2))):
        prev, report[field] = report[field], value
        with pytest.raises(ValueError):
            launch.qualified_pin(plan)
        report[field] = prev


def test_checkpoint_selection_excludes_test_and_preserves_all_targets(tmp_path, monkeypatch):
    """Simulate the entire coordinator schedule without live requests or worker costs."""
    seen, fitted, tests = set(), [], []

    def parallel(name, count, checkpoint, assets, deadline, collect, report, **kwargs):
        assert kwargs["teams_count"] == 4 and count == len(kwargs["indices"])
        for i in kwargs["indices"]:
            if name != "pool":
                assert i not in seen
                seen.add(i)
            collect(dict(index=i, teacher=study.TEACHERS[i%3], prefix=str(i), kind=study.stratum(i),
                         disagreement=float(i%17)))

    class Model:
        weight = 1.

        def save(self, path):
            path.write_text(str(len(fitted)))

    def fit(directory, ids, deadline):
        assert not set(ids).intersection([*cloud.TUNE, *cloud.TEST])
        fitted.append(len(ids))
        return Model()

    def evaluate(directory, ids, model, deadline, **kwargs):
        if ids == cloud.TEST:
            tests.append(1)
            assert len(fitted) == 3
        else:
            assert ids == cloud.TUNE
        return [dict(weight=.5, coverage=.8, v3_js=[.12,.09,.11][len(fitted)-1], general_js=.14)]

    def load(path):
        assert path.name == "v3-6000.npz"
        return Model()

    monkeypatch.setattr(cloud, "parallel", parallel)
    monkeypatch.setattr(study, "fit", fit)
    monkeypatch.setattr(study, "evaluate", evaluate)
    monkeypatch.setattr(study.Ensemble, "load", staticmethod(load))
    report = dict(heldout_targets=0, style_targets=0, artifacts={})
    def save(path):
        report["artifacts"][path.name] = path.read_text()
    threads = torch.get_num_threads()
    try:
        assert cloud.train(None, tmp_path, tmp_path, 0, report, lambda: None, save) == "QUALIFIED"
    finally:
        torch.set_num_threads(threads)
    assert tests == [1] and fitted == [10000, 14000, 20000]
    assert report["selected_checkpoint"] == 6000 and report["model"] == "2"
    assert report["full_targets"] == 12000 and report["heldout_targets"] == 512


def test_reattach_no_relaunch(monkeypatch):
    plan = launch.contract()
    job = dict(name="projects/other/jobs/"+profile.TRAIN, status=dict(state="RUNNING"))
    monkeypatch.setattr(launch, "remote", lambda *args: [job] if args[0] == "batch" else plan)
    assert launch.start(plan) == "RUNNING"
    job["status"]["state"] = "FAILED"
    with pytest.raises(RuntimeError):
        launch.start(plan)
    with pytest.raises(ValueError):
        launch.start(dict(plan, source_sha256="bad"))
