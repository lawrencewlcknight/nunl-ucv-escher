"""Native, history, sampling, clustering and submission tests for continual DCFR."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
from types import MappingProxyType
import numpy as np
import pytest
import torch

from hunl_escher import continual_checks as checks, continual_cloud as cloud
from hunl_escher import continual_study as study, continual_analysis as analysis
from hunl_escher.continual_search import (PROTECTION, PRIOR_BB, ProtectedRiver, TurnPlan,
                                         TurnPolicy, outside_values)
from hunl_escher.multi_range_checks import fixture, _Prior, BlueprintOracle
from hunl_escher.multi_range_value import PairedPath
from hunl_escher.modicum import HAND_INDEX, HANDS, public_context
from hunl_escher.range_v2_model import PredictorV2, RangeNet, CONTEXTS
from hunl_escher.range_dcfr_model import Predictor, ResidualNet
from hunl_escher.range_dcfr_search import DiscountedTurn
from test_offline_preflop import Dummy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import launch_range_dcfr_search as launch


@pytest.fixture(scope="module")
def game():
    return checks.load_hunl_game()


@pytest.fixture
def models():
    prev = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        blueprint = Dummy()
        with torch.no_grad():
            blueprint.model.bias[1] = 8
        yield blueprint, PredictorV2(RangeNet(), Predictor(ResidualNet(), .875, ()),
                                     np.ones((CONTEXTS, 2)))
    finally:
        torch.set_num_threads(prev)


def test_preflight(game, models):
    report = checks.preflight()
    assert report["status"] == "VERIFIED" and report["gadget"]["atomic_cancel"]
    assert report["disabled_policy_error"] < 1e-9
    assert checks.check_model(game, *models)["boards"] == 48


def test_snapshot_public_key_and_real_branch(game):
    s = fixture(game, True)
    a = DiscountedTurn(game, s, np.ones((2, 1326)), BlueprintOracle(_Prior(), 50000),
                       max_raises=1, threads=2, average_delay=0)
    try:
        a.advance(3)
        a._abort_after_card = 48
        a.advance(1)
        snapshot = TurnPlan.capture(a)
        assert snapshot.sweeps == 3
        assert len({k[1][-1] for k in snapshot.tables}) == 48
        assert all(not x[1].flags.writeable for x in snapshot.tables.values())
    finally:
        a.close()
    del a
    for action in (1, 1, 32):
        s.apply_action(action)
    view = s.decision_view()
    assert snapshot.matches(view)
    assert snapshot.matches(replace(view, hole_cards=(37, 38)))
    assert not snapshot.matches(replace(view, board_cards=(4, 5, 6, 7, 8)))
    assert not snapshot.matches(replace(view, actor=1-view.actor))
    solver = ProtectedRiver(game, s, np.ones((2, 1326)), BlueprintOracle(_Prior(), 50000),
                            plan=snapshot, max_raises=1, threads=2, average_delay=0)
    try:
        root = snapshot.tables[public_context(view)]
        assert solver.inherited is not None and not np.shares_memory(root[1], solver.root.regrets)
        before = root[1].copy()
        solver.advance(10)
        np.testing.assert_array_equal(root[1], before)
        assert solver.dispatch.state[2].max() <= 10
        assert solver.dispatch.inputs[1] @ solver.kernels[solver.board].compatible_mass(
            solver.reach[view.actor]) == pytest.approx(solver.joint_mass)
    finally:
        solver.close()
    s.apply_action(1)
    assert not snapshot.matches(s.decision_view())
    s.apply_action(2)  # minimum raise is outside the turn solve
    assert not snapshot.matches(s.decision_view())


def test_unmatched_calls_v2_and_discards_stale_plan(game, models):
    blueprint, model = models
    s = fixture(game)
    empty = TurnPlan(s.current_player(), 64, MappingProxyType({}))
    a = ProtectedRiver(game, s, np.ones((2, 1326)), BlueprintOracle(_Prior(), 50000),
                       max_raises=1, plan=empty)
    try:
        a.advance(3)
        assert a.iterations == 3 and a.inherited is None and a.dispatch.inputs is None
    finally:
        a.close()
    agent = TurnPolicy(game, blueprint, study.CONFIG, model)
    try:
        agent.plan = empty
        agent.action_probabilities_from_view(fixture(game, True).decision_view(),
                                             decision_deadline=time.monotonic()-1)
        assert agent.plan is None
    finally:
        agent.close()


def test_opt_out_is_per_hand_not_scalar(game):
    s = fixture(game)
    s.apply_action(6)
    v = s.decision_view()
    # TT faces holdings either side of its strength. A shift to calling should
    # drive the weaker hand to take its inherited value and the stronger to play.
    h, weak, strong = [HAND_INDEX[p] for p in [(36, 37), (0, 1), (48, 49)]]
    reach = np.zeros((2, 1326))
    reach[0, h] = 1.
    reach[1, weak], reach[1, strong] = .99, .01
    plan = checks.reference_plan(v, np.tile([.5, .5], (len(HANDS), 1)))
    a = ProtectedRiver(game, s, reach, BlueprintOracle(_Prior(), 50000), plan=plan,
                       threads=2, average_delay=0)
    try:
        assert a.outside[strong] > 0 > a.outside[weak]
        a.advance(20)
        assert a.dispatch.state[2, weak] < 3 and a.dispatch.state[2, strong] > 17
        assert np.isfinite(outside_values(a, a.inherited)).all()
    finally:
        a.close()


def test_unlearned_rows_use_v2_default(game):
    s = fixture(game)
    s.apply_action(6)
    v = s.decision_view()
    sums = np.tile([.75, .25], (len(HANDS), 1))
    unknown = HAND_INDEX[(48, 49)]
    sums[unknown] = 0.
    a = ProtectedRiver(game, s, np.ones((2, 1326)), BlueprintOracle(_Prior(), 50000),
                       plan=checks.reference_plan(v, sums), threads=2)
    try:
        assert not np.allclose(a.root.default[unknown], 0.)
        np.testing.assert_array_equal(a.inherited[public_context(v)][unknown], a.root.default[unknown])
    finally:
        a.close()
    assert not checks.reference_plan(v, np.zeros_like(sums)).matches(v)


def test_stratified_cards_ignore_blocked_holes(game):
    s = fixture(game, True)
    reach = np.zeros((2, 1326))
    reach[0, HAND_INDEX[(48, 49)]] = reach[1, HAND_INDEX[(0, 1)]] = 1
    path = PairedPath(s.decision_view().board_cards, reach, 0)
    cards = study.river_cards(path, 100, np.random.default_rng(1))
    assert len(set(cards)) == 2 and set(cards).isdisjoint(s._cards)
    path.w = np.asarray([.1, 1.9])
    with pytest.raises(ValueError, match="shared turn"):
        study.river_cards(path, 100, np.random.default_rng(17))


def test_end_to_end_shared_turn(game, models):
    cfg = replace(study.CONFIG, max_decision_seconds=60, solver_threads=3, late_iterations=64, late_max_raises=1)
    r = study.position(game, *models, 6, time.monotonic()+300, cfg)
    assert r["inherited_sweeps"] == 64 and len(r["rivers"]) == 2
    assert all(d["role"] == "shared" and d["street"] == 2 for d in r["decisions"])
    for leg in r["rivers"]:
        parts = {d["role"]: d for d in leg["decisions"]}
        assert parts["continual"]["protected"] and not parts["control"]["protected"]
        assert all(d["applied"] and d["matched"] for d in parts.values())
    assert r["delta_bb"] == pytest.approx(np.mean([s["delta_bb"] for s in r["rivers"]]))
    json.dumps(r, allow_nan=False)


def test_no_handoff_means_identical_play(game, models):
    cfg = replace(study.CONFIG, max_decision_seconds=.15, solver_threads=1, late_iterations=2)
    r = study.position(game, *models, 2, time.monotonic()+300, cfg)
    assert not r["inherited_sweeps"] and len(r["rivers"]) == 2
    assert r["delta_bb"] == pytest.approx(0.)
    assert all(d["role"] == "shared" for s in r["rivers"] for d in s["decisions"])


def observations():
    rows, survey = [], []
    for i in range(192):
        rival, hero = study.stratum(i)
        fixed = dict(index=i, rival=rival, hero=hero)
        if i < 64:
            survey.append(dict(fixed, reached=128, trials=512))
        samples = []
        for j in range(2):
            delta = .2 + (i//8-11.5)*.001 + (10 if j == 0 else -10)
            step = dict(role="continual", street=3, protected=True, applied=True,
                        matched=True, selector=None, iterations=1024, seconds=58.,
                        central_river_nashconv_bb=.001)
            samples.append(dict(card=8+j, decisions=[step], delta_bb=delta,
                sampled_delta_bb=3*delta, unadjusted_delta_bb=2*delta, expected_loss_bb=[.1,.2],
                returns_bb=[delta, 0.], raw_is_bb=[2*delta, 0.]))
        rows.append(dict(fixed, board=[1,2,3,4], decisions=[], rivers=samples, large=i<5, large_river=i<10,
                         inherited_sweeps=77, **study.aggregate(samples)))
    return rows, survey


def test_cluster_inference_and_rejection():
    rows, survey = observations()
    stats = analysis.summarize(rows, survey, 192, 64)
    assert stats["positions"] == 192 and stats["coverage"]["river_draws"] == 384
    assert stats["result"]["df"] == 23
    assert stats["result"]["bb_per_100"] == pytest.approx(5.)
    assert stats["result"]["conclusion"] == "above_2"
    assert stats["precision"]["se_reduction_vs_sampled_delta_bb"] == pytest.approx(2/3)
    assert stats["conditional"]["large"]["positions"] == 5
    assert stats["conditional"]["large_river"]["positions"] == 10
    assert "+5.00" in analysis.summary(dict(stats, status="COMPLETE", target=192))
    rows[0]["delta_bb"] += 1.
    with pytest.raises(ValueError, match="mismatch"):
        analysis.summarize(rows, survey, 192, 64)
    rows[0]["rivers"].pop()
    with pytest.raises(ValueError, match="river pair"):
        analysis.summarize(rows, survey, 192, 64)


@pytest.mark.parametrize("abort", [True, False])
def test_cloud_pipeline(tmp_path, monkeypatch, abort):
    from hunl_escher import full_root_evaluate, multi_range_cloud as shared
    rows, reach = observations()
    monkeypatch.setenv("RANGE_DCFR_STARTED", str(int(time.time())))
    monkeypatch.setattr(shared, "verify_source_integrity", lambda: {})
    monkeypatch.setattr(shared, "download_policy", lambda *a, **kw: (tmp_path/"P368.pkl", {}))
    monkeypatch.setattr(full_root_evaluate, "_initialize", lambda *a: (None, None))
    monkeypatch.setattr(shared, "stage_inputs", lambda *a, **kw: ({}, None))
    monkeypatch.setattr(checks, "preflight", lambda: dict(status="VERIFIED"))
    monkeypatch.setattr(checks, "check_model", lambda *a: {})
    published = []
    monkeypatch.setattr(shared, "storage", lambda *args: published.append(str(args[-1])))

    def simulate(stage, count, checkpoint, assets, deadline, consume, report, **kwargs):
        assert kwargs["worker"] == cloud.worker
        assert kwargs["single_cpu_workers"] == (stage == "reach")
        source = reach if stage == "reach" else rows
        assert len(source) == count
        for i, row in enumerate(source):
            if abort and stage == "positions" and i == 144:
                raise TimeoutError("Timed out")
            consume(row)

    monkeypatch.setattr(shared, "parallel", simulate)
    report = shared.run_worker(tmp_path, shared.benchmark_profile(368)["uri"],
                               shared.cfg.ROOT+cloud.RUN, continual=True)
    assert report["status"] == ("INCOMPLETE_TIMEOUT" if abort else "COMPLETE")
    assert report["result"]["conclusion"] == ("incomplete" if abort else "above_2")
    assert report["positions"] == (144 if abort else 192)
    assert published[-1].endswith("/cloud_status.json")
    assert {p.name for p in (tmp_path/"analytics").iterdir()} == set(cloud.ANALYTICS)-{"cloud_status.json"}


def test_prepared_job_and_dependency(tmp_path, monkeypatch):
    p = launch.build_bundle(tmp_path/"bundle", study="continual")
    assert launch.validate_prepared(tmp_path/"bundle") == p
    d = p["evaluation_design"]
    assert p["machine"] == "c4-highcpu-24" and p["region"] == "us-central1"
    assert p["bucket_location"] == "EUROPE-WEST1" and p["memory_mib"] == 44000
    assert p["task_max_seconds"] == 16*3600 and p["max_retry_count"] == 0
    assert d["positions"] == 192 and d["river_samples"] == 2 and d["seed"] == study.SEED
    assert d["protection"] == PROTECTION and d["warm_start_bb"] == PRIOR_BB
    assert d["decision_seconds"] == 60 and d["threads"] == 12 and d["workers"] == 2
    assert d["rivals"] == list(study.RIVALS) and not p["slumbot"]
    assert p["configurations"]["continual"] == p["configurations"]["control"]
    assert "hunl_escher.continual_cloud" in (tmp_path/"bundle/run.sh").read_text()
    subprocess.run(["bash", "-n", str(tmp_path/"bundle/run.sh")], check=True)
    def describe(cmd, **kwargs):
        assert cmd[1:4] == ["batch", "jobs", "describe"] and cmd[4] == launch.v2.RUN
        return subprocess.CompletedProcess(cmd, 0, stdout="FAILED")
    monkeypatch.setattr(launch.subprocess, "run", describe)
    with pytest.raises(RuntimeError, match="cannot supply"):
        launch.submit_prepared(tmp_path/"bundle", wait_for_v2=True)
    with pytest.raises(ValueError):
        launch.validate_plan(dict(p, job_name=launch.multi.RUN))
