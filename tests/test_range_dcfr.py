"""Numerical, information-boundary and stage-gate tests for the P368 screen."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest

from hunl_escher import range_dcfr_cloud as cloud, range_dcfr_evaluate as study
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import BlueprintOracle, HANDS, HAND_INDEX
from hunl_escher.range_dcfr_search import (DiscountedTurn, LearnedBeliefs, RangeDCFRPolicy,
                                            turn_certificate, blueprint_matrix)
from hunl_escher.range_dcfr_model import Example, Predictor, ResidualNet, score, stratum, validate
from hunl_escher.river_sweep_range_search import RiverSweepRangeSearch
from hunl_escher.rebel_belief import PBS
from hunl_escher.evaluation_stats import estimate

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import launch_range_dcfr_search as launch


class Prior:
    def action_probabilities_from_view(self, view):
        legal = np.flatnonzero(view.legal_mask)
        return {int(i): 1 / len(legal) for i in legal}


def state(turn=True):
    s = load_hunl_game().new_initial_state()
    for card in (48, 49, 0, 1):
        s.apply_native_action(card)
    board = iter((12, 17, 22, 27, 32))
    while len(s._cards) < (8 if turn else 9):
        s.apply_native_action(next(board) if s.is_chance_node() else 1)
    return s


def solver(kind, **kwargs):
    s = state()
    return kind(s.get_game(), s, np.ones((2,len(HANDS))), BlueprintOracle(Prior(), 50000),
                threads=2, max_raises=1, average_delay=1, batch_size=48, **kwargs)


def test_discounted_turn_against_independent_reductions_and_cancellation():
    native, reference = solver(DiscountedTurn), solver(RiverSweepRangeSearch)
    try:
        for t in range(1,5):
            _, updates = reference._batch()
            for key, (delta, average) in updates.items():
                node = reference.nodes[key]
                prior = (t-1)**1.5
                node.regrets *= np.where(node.regrets > 0, prior/(prior+1), .5)
                node.regrets += delta
                node.strategy_sum += (t-1)**2 * average
            native.advance(1)
            assert set(native.board_counts.values()) == {t}
            for key, node in native.nodes.items():
                np.testing.assert_allclose(node.regrets, reference.nodes[key].regrets, atol=1.e-8)
                np.testing.assert_allclose(node.strategy_sum, reference.nodes[key].strategy_sum, atol=1.e-8)
        root = native.root_policy()
        for point in [12,48]:
            native._abort_after_card = point
            native.advance(1)
            assert native.iterations == 4
            np.testing.assert_array_equal(root, native.root_policy())
        cert = turn_certificate(native, time.monotonic()+60)
        assert 0 < cert["nashconv_bb"] < 400
        with pytest.raises(TimeoutError):
            turn_certificate(native, time.monotonic()-1)
    finally:
        native.close()
        reference.close()


def test_likelihood_only_changes_late_opponent_and_freezes_prefix():
    class Tracking:
        seen = []
        def predict(self, pbs, prior):
            self.seen.append(pbs.public_history)
            result = prior.copy()
            result[:,1] *= np.linspace(.05,1,len(result))
            return result/result.sum(axis=1,keepdims=True), 1.
    s, predictor = state(), Tracking()
    agent = RangeDCFRPolicy(s.get_game(), Prior(), study.CONFIG, predictor)
    v = s.decision_view()
    b = agent.beliefs
    assert isinstance(b, LearnedBeliefs)
    s.apply_native_action(1)
    after = s.decision_view()
    _, reach = b.at(after)
    assert predictor.seen == [v.public_history]
    rows = {i: {1:1.} for i in range(len(HANDS))}
    b.commit_rows(after, rows, {1:1.})
    assert b.likelihood(after,1).max() == 1.
    assert len(predictor.seen)==1
    np.testing.assert_array_equal(b.at(after)[1],reach)
    assert len(predictor.seen)==1
    assert len(b.updates)==1
    agent.close()


def test_model_export_legal_mask_posterior_and_unsupported_fallback(tmp_path):
    s = state()
    pbs = PBS.from_state(s,np.ones((2,len(HANDS))))
    prior = blueprint_matrix(s.decision_view(),BlueprintOracle(Prior(),50000))
    predictor = Predictor(ResidualNet(),.75,{stratum(pbs)})
    predicted,_ = predictor.predict(pbs,prior)
    np.testing.assert_allclose(predicted.sum(axis=1),1)
    assert not predicted[:,0].any()
    predictor.save(tmp_path/"model.npz")
    loaded = Predictor.load(tmp_path/"model.npz")
    np.testing.assert_array_equal(loaded.predict(pbs,prior)[0],predicted)
    example = Example(0,pbs,prior,predicted, HAND_INDEX[tuple(sorted(s.decision_view().hole_cards))])
    example.save(tmp_path/"sample.npz")
    restored = Example.load(tmp_path/"sample.npz")
    assert restored.pbs.public_dict() == pbs.public_dict()
    metric = score(example,predicted)
    assert metric["learned_js"] < 1.e-10 and metric["baseline_js"] > 0
    assert metric["expected_log_gain"] > 0
    loaded.supported.clear()
    fallback,weight = loaded.predict(pbs,prior)
    assert weight == 0
    np.testing.assert_array_equal(fallback,prior)


def test_gates():
    rows = [dict(range_dcfr={"nashconv_bb":1.05}, combined={"nashconv_bb":1.})]*32
    assert study.audit_result(rows)["passed"]
    assert not study.audit_result(rows[:-1])["passed"]
    assert not study.audit_result([dict(range_dcfr={"nashconv_bb":1.11},
                                         combined={"nashconv_bb":1.})]*32)["passed"]
    good = dict(large=False, baseline_js=.1, learned_js=.05, dealt_log_gain=.1, expected_log_gain=.2)
    big = dict(good, large=True)
    assert validate([good,big])["passed"]
    assert not validate([good])["passed"]
    assert not validate([good,dict(big,learned_js=.11)])["passed"]
    assert not validate([good,dict(big,dealt_log_gain=-.2)])["passed"]


def test_pair_denominator_and_partial_legs():
    def row(i, gain):
        return dict(group_id=i, complete=True, legs_bb=[gain,0],range_dcfr_seats=[0,1],
                    range_audit=[], decision_streets={a:[] for a in study.ARMS},
                    diagnostics={a:{} for a in study.ARMS},decision_seconds={a:[] for a in study.ARMS})
    rows = [row(0,2),row(1,-1),dict(complete=False,legs_bb=[200])]
    result = study.summarize(rows)
    assert result["result"]["bb_per_100"] == 25.
    assert result["result"]["interval"] == estimate([1,-.5])["interval"]
    assert result["excluded_unpaired_hands"] == 1
    with pytest.raises(ValueError):
        study.summarize(rows+[rows[0]])


def test_launcher_budget_identity_and_mutation(tmp_path):
    path = tmp_path/"prepared"
    plan = launch.build_bundle(path)
    assert launch.validate_prepared(path)==plan
    assert asdict(study.CONFIG)==plan["configurations"]["combined"]
    assert plan['total_hands']==study.PAIRS*2==2400
    job,script = launch.make_job(plan)
    assert "143970s" in script and "build-essential" in script
    spec = job["taskGroups"][0]["taskSpec"]
    assert spec["maxRetryCount"]==0 and spec["maxRunDuration"]=="144000s"
    assert spec["computeResource"] == dict(memoryMib=44000,cpuMilli=24000)
    assert job["allocationPolicy"]["instances"][0]["policy"]["machineType"] == "c4-highcpu-24"
    assert plan["region"]=="us-central1" and plan["bucket_location"]=="EUROPE-WEST1"
    assert not any(f.endswith((".npz",".zip",".pkl")) for f in plan["download_files"])
    with pytest.raises(ValueError):
        launch.validate_plan(dict(plan,total_hands=1200))
    (path/"job.json").write_text("{}")
    with pytest.raises(ValueError):
        launch.validate_prepared(path)


def test_failed_preflight_never_trains_or_plays(tmp_path,monkeypatch):
    called = []
    def fake(stage,count,checkpoint,assets,deadline,consume,report):
        called.append(stage)
        for i in range(count):
            consume(dict(index=i,rejected="range_dcfr"))
    monkeypatch.setattr(cloud,"parallel",fake)
    report = {}
    status = cloud.run_study(tmp_path,tmp_path,Path(__file__),time.monotonic()+30,
                             report,lambda *args: None,None)
    assert status=="STOPPED_SOLVER_GATE"
    assert called==["audit"] and report["completed_hands"]==0


def test_synthetic_teacher_training_and_calibration_split():
    from hunl_escher.range_dcfr_model import split, train
    examples = []
    for i in range(12):
        # Distinct turn boards and gradients from a holding-dependent teacher.
        current = load_hunl_game().new_initial_state()
        for card in (48,49,0,1):
            current.apply_native_action(card)
        board = iter((12,17,22,27+i))
        while len(current._cards) < 8:
            current.apply_native_action(next(board) if current.is_chance_node() else 1)
        pbs = PBS.from_state(current,np.ones((2,len(HANDS))))
        prior = blueprint_matrix(current.decision_view(),BlueprintOracle(Prior(),50000))
        target = prior.copy()
        target[:,1] *= np.linspace(.1,5,len(HANDS))
        target /= target.sum(axis=1,keepdims=True)
        examples.append(Example(i,pbs,prior,target,HAND_INDEX[(0,1)]))
    with pytest.raises(ValueError,match="Duplicate"):
        split(examples+examples[:1])
    predictor, results = train(examples,time.monotonic()+60,epochs=1)
    ids = results["training_ids"] + results["calibration_ids"] + [e["index"] for e in results["positions"]]
    assert sorted(ids)==list(range(len(examples)))
    assert 0 <= predictor.weight <= 1
    assert np.isfinite(results['loss']).all()


def test_range_gate_stops_play_but_keeps_artifacts(tmp_path,monkeypatch):
    from hunl_escher import range_dcfr_model as training
    example = type("Sample",(),dict(pbs=None,prior=None))
    class MockModel:
        def save(self,path):
            path.write_bytes(b"roundtrip")
        def predict(self,*args):
            return np.array([1.]), 1.
    validation = dict(passed=False, overall={}, large_pots={}, validation_positions=1,
                      positions=[dict(index=0)], weight=.75)
    def fake(stage,count,checkpoint,assets,deadline,consume,report):
        assert stage in ("audit","teacher")
        for i in range(count):
            if stage=="audit":
                consume(dict(index=i,combined=dict(nashconv_bb=1.),range_dcfr=dict(nashconv_bb=.8)))
            else:
                (assets/f"{i:04}.npz").write_bytes(b"sample")
                consume(dict(index=i,street=3 if i%4==3 else 2,applied=True))
    monkeypatch.setattr(cloud,"parallel",fake)
    monkeypatch.setattr(training.Example,"load",lambda path:example)
    monkeypatch.setattr(training.Predictor,"load",lambda path:MockModel())
    monkeypatch.setattr(training,"train",lambda *args:(MockModel(),validation))
    artifacts = []
    status = cloud.run_study(tmp_path,tmp_path,Path(__file__),time.monotonic()+60,
                             {},lambda *args:None,artifacts.append)
    assert status=="STOPPED_RANGE_GATE" and len(artifacts)==65
    assert artifacts[-1].name=="model.npz"
    assert not (tmp_path/"main.jsonl").exists()


def test_wrong_bucket_region_aborts_before_staging(tmp_path,monkeypatch):
    from types import SimpleNamespace
    path=tmp_path/"prepared"
    launch.build_bundle(path)
    calls=[]
    def fake(cmd,**kwargs):
        calls.append(cmd)
        return SimpleNamespace(stdout=json.dumps(dict(location="US-CENTRAL1",location_type="region")))
    monkeypatch.setattr(launch.subprocess,"run",fake)
    with pytest.raises(ValueError,match="EUROPE-WEST1"):
        launch.submit_prepared(path)
    assert len(calls)==1 and calls[0][:4]==["gcloud","storage","buckets","describe"]


def test_summary_records_actual_turn_diagnostics_and_incomplete_state():
    rows = []
    for i,bb in enumerate((2,-1)):
        rows.append(dict(group_id=i, complete=True, range_dcfr_seats=[0,1],legs_bb=[bb,0],
                         decision_streets={a:[2] for a in study.ARMS},
                         diagnostics={a:{"street_2_searched":1,
                                        "river_sweep_turn_deployed_mixture_sum":.75} for a in study.ARMS},
                         decision_solver_diagnostics={a:[{"river_sweep_turn_update_rounds":192}]
                                                      for a in study.ARMS},
                         decision_seconds={a:[57.] for a in study.ARMS},range_audit=[]))
    report = dict(study.summarize(rows),status="INCOMPLETE_TIMEOUT")
    assert report["missing_pairs"]==1198
    assert report["engineering"]["combined"][2]["mean_sweeps"]==192
    rendered=cloud.markdown(report)
    assert "+25.00 bb/100" in rendered and "INCOMPLETE_TIMEOUT" in rendered
    assert "192.0 sweeps" in rendered


def test_terminal_certificate_uses_only_compatible_rivers():
    # One possible private deal, no raises. The game is forced check/check.
    # Independently enumerate the 44 surviving boards for the expected payoff.
    s=state()
    reach=np.zeros((2,len(HANDS)))
    reach[0,HAND_INDEX[(48,49)]]=1
    reach[1,HAND_INDEX[(0,1)]]=1
    native=DiscountedTurn(s.get_game(),s,reach,BlueprintOracle(Prior(),50000),
                          threads=1,max_raises=0,batch_size=48,average_delay=0)
    try:
        native.advance(1)
        values=[]
        for card in range(52):
            if card in s._cards:
                continue
            terminal=s.clone()
            while not terminal.is_terminal():
                terminal.apply_native_action(card if terminal.is_chance_node() else 1)
            values.append(terminal.returns()[0]/100)
        assert len(values)==44
        cert=turn_certificate(native,time.monotonic()+20)
        assert cert['nashconv_bb']==pytest.approx(0,abs=1.e-7)
        assert cert['best_response_bb'][0]==pytest.approx(np.mean(values))
    finally:
        native.close()
