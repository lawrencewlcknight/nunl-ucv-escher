"""Range/DCFR v2 information boundaries, calibration, play and Batch checks."""
from dataclasses import asdict, replace
from io import StringIO
import json
import subprocess
import time

import numpy as np
import pytest
import torch

from test_range_dcfr import Prior, state, launch
from hunl_escher import range_dcfr_followup as cfg
from hunl_escher import range_v2_cloud as cloud, range_v2_private as private, range_v2_study as study
from hunl_escher.modicum import HANDS, HAND_INDEX
from hunl_escher.range_dcfr_model import Predictor, ResidualNet
from hunl_escher.range_dcfr_search import DiscountedTurn, blueprint_matrix
from hunl_escher.range_v2_model import (CONTEXTS, PredictorV2, RangeNet, RangeV2Policy, V2Beliefs,
    initial_styles, size_emission, strength, update_styles)
from hunl_escher.rebel_belief import PBS
from hunl_escher.remote import reconstruct


@pytest.fixture
def model():
    return PredictorV2(RangeNet(), Predictor(ResidualNet(), .875, []), np.full((CONTEXTS, 2), .75))


def test_exact_amounts_form_distribution():
    view = state().decision_view()
    emitted = sum((size_emission(view, i) for i in range(view.min_raise_to, view.max_raise_to+1)),
                  size_emission(view, 1))
    np.testing.assert_allclose(emitted, view.legal_mask, atol=1e-9)
    lo, hi = sorted(x for x in view.native_actions if x and x >= 2)[:2]
    q = size_emission(view, lo+1)
    assert np.count_nonzero(q) == 2
    assert q[view.native_actions.index(lo)] > q[view.native_actions.index(hi)]
    with pytest.raises(ValueError):
        size_emission(view, view.max_raise_to+1)


def test_policy_preserves_own_rows_and_frozen_prefix(model):
    s = reconstruct(0, (50, 51), (), ())
    agent = RangeV2Policy(s.get_game(), Prior(), study.CONFIG, model)
    first = s.decision_view()
    assert agent.action_probabilities_from_view(first) == Prior().action_probabilities_from_view(first)
    s.apply_native_action(1)
    opponent = s.decision_view()
    s.apply_native_action(333)
    current = s.decision_view()
    b = agent.beliefs
    reached, reach = b.at(current)
    assert reached.decision_view().contributions == current.contributions
    assert isinstance(b, V2Beliefs) and len(b.updates) == 1 and b.off_menu_actions == 1
    np.testing.assert_allclose(b.likelihood(first, 1), 1/sum(first.legal_mask))
    values = b.likelihood(opponent, 333)
    assert values.min() > 0 and not values.flags.writeable
    np.testing.assert_array_equal(b.at(current)[1], reach)
    assert len(b.updates) == 1 and values is b.likelihood(opponent, 333)
    assert agent.action_probabilities_from_view(current) == Prior().action_probabilities_from_view(current)
    agent.reset_hand()
    assert not agent.beliefs.updates
    assert agent._make_range_search.__func__.__globals__["DiscountedTurn"] is DiscountedTurn
    agent.close()


def test_deal_split_and_model_roundtrip(tmp_path, model):
    game = state().get_game()
    deadline = time.monotonic()+60
    deals = [study.trajectory(game, Prior(), model.v1, i, tmp_path, deadline)
             for i in (1, 3, 5, 8, 9)]
    assert [study.partition(row["index"]) for row in deals] == ["train"]*3+["tune","test"]
    net, log = study.train_net(tmp_path, deals, deadline, epochs=1)
    assert np.isfinite(log["weighted_cross_entropy"][0])
    trained = PredictorV2(net, model.v1, np.zeros((CONTEXTS, 2)))
    tune = study.evaluate(tmp_path, deals, trained, "tune", deadline)
    assert np.sum(tune["counts"]) == len(deals[-2]["records"])
    trained.save(tmp_path/"general.npz")
    loaded = PredictorV2.load(tmp_path/"general.npz", model.v1)
    report = study.evaluate(tmp_path, deals, loaded, "test", deadline)
    assert report["overall"]["positions"] == len(deals[-1]["records"])
    assert np.array_equal(loaded.weights, trained.weights)
    with pytest.raises(ValueError):
        PredictorV2.load(tmp_path/"general.npz", model.v1, private=True)
    with pytest.raises(TimeoutError):
        study.trajectory(game, Prior(), model.v1, 0, tmp_path, 0.)


def test_action_and_hand_specific_styles(model):
    s = state()
    agent = RangeV2Policy(s.get_game(), Prior(), study.CONFIG, model)
    v = s.decision_view()
    pbs = PBS.from_state(s, np.ones((2, len(HANDS))))
    prior = blueprint_matrix(v, agent.oracle)
    with torch.no_grad():
        model.net.output.bias[7+1] = 2.
    styles = initial_styles()
    rows, experts, weight = model.forecast(pbs, prior, styles)
    after = update_styles(styles, experts, size_emission(pbs, 1))
    np.testing.assert_allclose(after.sum(1), 1.)
    assert np.all(after[:, 1] > after[:, 0])
    assert weight == .75 and not rows[:, 0].any()
    assert strength(pbs).shape == (1326,)
    model.weights[:] = 0.
    ref, _, _ = model.forecast(pbs, prior, styles)
    np.testing.assert_allclose(ref, prior)
    agent.close()


def test_archive_prefix_and_mask(model):
    hand = (1, (48, 49), (5, 6, 7), ("b333", "c", "/", "k", "b250", "f"))
    moves = list(private.opponent_moves(*hand))
    assert [v.board_cards for v, _ in moves] == [(), (5,6,7)]
    assert [n for _, n in moves] == [333, 583]
    game = state().get_game()
    actions, mask = private.encode_hand(game, Prior(), model, hand)
    assert len(actions) == 2 and not mask[HAND_INDEX[(5, 30)]] and not mask[HAND_INDEX[(0, 48)]]
    # At a fixed public prefix, neither later cards nor our private deal can
    # affect any of the all-hand forecasts.
    other, _ = private.encode_hand(game, Prior(), model, (1, (40, 41), (20, 21, 22), hand[-1]))
    for a, b in zip(actions[0], other[0]):
        np.testing.assert_array_equal(a, b)


def test_archive_whitelist_and_complete_ordinals():
    row = dict(event="hand_complete", provider="slumbot", ordinal=0, hero=1, hole=[0,1],
               board=[], history=["f"], terminal=True, winnings_bb=123., opponent_hole=[2,3])
    data = json.dumps(row)+"\n"
    assert private.read_hands(StringIO(data), 1) == [(1, (0,1), (), ("f",))]
    with pytest.raises(ValueError):
        private.read_hands(StringIO(data*2), 2)
    with pytest.raises(ValueError):
        private.read_hands(StringIO(data), 2)


def test_hidden_holding_marginalization_and_folds():
    p = np.zeros((3,7), dtype="f")
    p[:,0] = [.8, .2, .99]
    p[:,1] = 1-p[:,0]
    prefix = (p, np.zeros(3, dtype="f"), 0)
    moves = [(*prefix, np.eye(7, dtype="f")[i]) for i in (1, 0)]
    mask = np.array([True, True, False])
    seq = [(moves, mask), ([], mask)]
    offsets = torch.zeros(CONTEXTS,2,7)
    # Average the products over two compatible holdings, not independent
    # actions under two unrelated draws. The third holding is blocked.
    np.testing.assert_allclose(private.log_evidence(seq, offsets).exp(), [.16, 1.], rtol=1e-6)
    fit = private.fit_offsets([(moves[-1:], mask)]*8, time.monotonic()+30, epochs=2)
    assert fit[0,0,0] > 0 and torch.isfinite(fit).all()


def test_private_export_and_live_likelihood_parity(tmp_path, model):
    row = (1, (48, 49), (), ("b333", "f"))
    s = reconstruct(1, row[1], (), ())
    offsets = np.random.default_rng(3).normal(0, .2, (CONTEXTS, 2, 7)).astype("f")
    fitted = PredictorV2(model.net, model.v1, model.weights, offsets)
    fitted.save(tmp_path/"private.npz")
    with pytest.raises(ValueError):
        PredictorV2.load(tmp_path/"private.npz", model.v1)
    loaded = PredictorV2.load(tmp_path/"private.npz", model.v1, private=True)
    with pytest.raises(ValueError):
        study.match(s.get_game(), Prior(), loaded, 0, time.monotonic()+5.)
    agent = RangeV2Policy(s.get_game(), Prior(), study.CONFIG, loaded)
    live = agent.beliefs.likelihood(s.decision_view(), 333)
    hand = private.encode_hand(s.get_game(), Prior(), model, row)
    archived = private.log_evidence([hand], torch.from_numpy(offsets)).exp().item()
    assert archived == pytest.approx(live[hand[1]].mean(), rel=2e-6)
    agent.close()


class Passive:
    def action_probabilities_from_view(self, view):
        return {i: float(i == 1) for i, legal in enumerate(view.legal_mask) if legal}


def test_neural_audit_after_live_cache_closed(model, monkeypatch):
    """Exercise the v5 board cache that a Python-only test policy bypasses."""
    from hunl_escher.features import HUNLFeatureEncoder, StructuredHUNLMLP
    from hunl_escher.persistent_range_search import PersistentRangeSearch
    bp = Passive()
    bp._torch = torch
    bp.feature_encoder = HUNLFeatureEncoder()
    bp.model = StructuredHUNLMLP(bp.feature_encoder.policy_layout, (16, 16), 7, branch_width=8).eval()
    # Force check/call so early folds cannot skip the failing neural path.
    bp.model.output.register_forward_hook(
        lambda module, inputs, logits: logits + logits.new_tensor([0., 40., 0., 0., 0., 0., 0.]))
    seen = set()
    original = PersistentRangeSearch._factored_blueprint
    def observe(oracle, view, indices):
        result = original(oracle, view, indices)
        if result is not None:
            seen.add(view.street)
        return result
    monkeypatch.setattr(PersistentRangeSearch, "_factored_blueprint", observe)
    config = replace(study.CONFIG, max_decision_seconds=.6, solver_threads=2)
    run_audit = study.range_audit
    def check(candidate, control):
        assert not candidate.shared_cache
        candidate.oracle.deadline = 0
        seen.clear()
        result = list(run_audit(candidate, control))
        assert not candidate.shared_cache
        for item in result:
            if item["street"] >= 2:
                assert item["street"] in seen
        return result
    monkeypatch.setattr(study, "range_audit", check)
    row = study.match(state().get_game(), bp, model, 8, time.monotonic()+60, config)
    assert row["complete"] and any(a["street"] >= 2 for a in row["range_audit"])
    json.dumps(row, allow_nan=False)


def test_paired_play_and_post_hand_audit(model):
    config = replace(study.CONFIG, max_decision_seconds=.6, solver_threads=2)
    row = study.match(state().get_game(), Passive(), model, 1, time.monotonic()+40, config)
    assert row["complete"] and not row.get("error")
    assert row["range_audit"] and row["range_audit"][0]["street"] == 0
    other = dict(row, group_id=0, legs_bb=[1., 0.])
    report = study.summarize_match([row, other, dict(group_id=2, legs_bb=[-100.], complete=False)], 3)
    assert report["completed_hands"] == 4 and report["partial_pairs"] == 1
    assert report["result"]["observations"] == [2] and not report["result"]["confirmatory"]
    assert report["result"]["bb_per_100"] == pytest.approx((sum(row["legs_bb"])+1)*25)
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError):
        study.summarize_match([row,row], 2)


def test_plan_isolated_and_pinned(tmp_path):
    out = tmp_path/"experiment"
    plan = launch.build_bundle(out, study="v2")
    assert launch.validate_prepared(out) == plan
    assert plan["project"] == "praxis-citron-391817" and plan["region"] == "us-central1"
    assert plan["bucket_location"] == "EUROPE-WEST1"
    assert plan["machine"] == "c4-highcpu-24" and plan["workers"]*plan["native_threads_per_worker"] == 24
    assert plan["task_max_seconds"] == 48*3600 and plan["total_hands"] == 2400
    assert not plan["slumbot"] and plan["max_retry_count"] == plan["pilot_hands"] == 0
    assert plan["configurations"] == dict.fromkeys(study.ARMS, asdict(study.CONFIG))
    assert cfg.RUNS[cfg.N4D_EXTENSION] not in json.dumps(plan)
    assert set(plan["reference_inputs"]) == {"n4d.jsonl","c4.jsonl","model.npz","report.json"}
    assert not any(name.endswith(".npz") or "hands.jsonl" in name for name in plan["download_files"])
    assert "hunl_escher.range_v2_cloud" in (out/"run.sh").read_text()
    subprocess.run(["bash", "-n", str(out/"run.sh")], check=True)
    for pin in cloud.pins().values():
        assert any(pin["uri"]+"#"+pin["generation"] in cmd for cmd in plan["commands"])
    with pytest.raises(ValueError):
        launch.validate_plan(dict(plan, task_max_seconds=96*3600))
    with pytest.raises(ValueError):
        launch.build_bundle(tmp_path/"duplicate", study="v2", run_name=cfg.RUNS["slumbot"])


def test_offline_worker_pipeline(tmp_path, monkeypatch, model):
    """Exercise stage ordering, calibration and publication with no cloud access."""
    from hunl_escher import full_root_evaluate
    assets = tmp_path/"inputs"
    assets.mkdir()
    game = state().get_game()
    monkeypatch.setenv("RANGE_DCFR_STARTED", str(int(time.time())))
    monkeypatch.setattr(cloud, "DEALS", 2)
    monkeypatch.setattr(cloud, "PAIRS", 2)
    monkeypatch.setattr(cloud, "verify_source_integrity", lambda: {})
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **kw: (assets/"P368.pkl", {}))
    monkeypatch.setattr(cloud, "stage_inputs", lambda *a: None)
    monkeypatch.setattr(cfg, "load_predictor", lambda *a: model.v1)
    monkeypatch.setattr(full_root_evaluate, "_initialize", lambda *a: (game, Prior()))
    seen = []
    monkeypatch.setattr(cloud, "storage", lambda *args: seen.append(str(args[-1])))
    for name in ("n4d.jsonl", "c4.jsonl"):
        (assets/name).touch()

    def simulate_training(directory, deals, v1, deadline):
        model.save(directory/"general.npz")
        return model, dict(positions=len(deals))

    def archive(stream):
        if str(stream.name).endswith("c4.jsonl"):
            assert (assets/"private.npz").exists()
        return [(0, (), (), ("f",))]*4000

    def synthetic_hand(*args):
        rows = np.full((2,7), 1/7, dtype="f")
        return [(rows, np.zeros(2, dtype="f"), 0, np.eye(7, dtype="f")[0])], np.ones(2, dtype=bool)

    def workers(stage, count, checkpoint, assets, deadline, consume, report, **kwargs):
        if stage == "teacher":
            for index in range(count):
                consume(dict(index=index, records=[{}]))
        else:
            frozen = PredictorV2.load(assets/"general.npz", model.v1)
            assert frozen.offsets is None
            for index in range(count):
                consume(dict(group_id=index, phase="main", complete=True, general_seats=[0,1],
                             range_audit=[], legs_bb=[float(index), 0.]))

    monkeypatch.setattr(study, "train_general", simulate_training)
    monkeypatch.setattr(private, "read_hands", archive)
    monkeypatch.setattr(private, "encode_hand", synthetic_hand)
    monkeypatch.setattr(cloud, "parallel", workers)
    report = cloud.run_worker(tmp_path, cloud.benchmark_profile(368)["uri"], cfg.ROOT+cloud.RUN)
    assert report["status"] == "COMPLETE" and report["completed_pairs"] == 2
    assert report["live_slumbot_hands"] == 0
    assert report["private_gain"] > 0
    assert seen[-1].endswith("/cloud_status.json")
    assert {p.name for p in (tmp_path/"analytics").iterdir()} == set(cloud.ANALYTICS)-{"cloud_status.json"}
    assert all(not p.endswith(".jsonl") for p in seen)
