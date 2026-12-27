"""Numerics, information boundaries, duplicate scoring and the offline Batch contract."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import time
from xml.etree import ElementTree

import numpy as np
import pytest
import torch

from hunl_escher import offline_preflop_cloud as cloud, offline_continuation as cont
from hunl_escher import offline_preflop_evaluate as study, offline_rollouts as sim
from hunl_escher.checkpointing import LoadedHUNLPolicy
from hunl_escher.features import HUNLFeatureEncoder
from hunl_escher.game import load_hunl_game, STACK_CHIPS
from hunl_escher.modicum import HAND_INDEX, public_context
from hunl_escher.offline_preflop import Tree, LABELS, N, GameValues, solve, deals, class_name
from hunl_escher.range_dcfr_model import Predictor, ResidualNet

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import launch_range_dcfr_search as launch


class Dummy:
    _torch = torch
    feature_encoder = HUNLFeatureEncoder()
    action_probabilities_from_view = LoadedHUNLPolicy.action_probabilities_from_view

    def __init__(self):
        self.model = torch.nn.Linear(self.feature_encoder.policy_size, 7)
        with torch.no_grad():
            self.model.weight.zero_()
            self.model.bias.zero_()


@pytest.fixture(scope="module")
def game():
    return load_hunl_game()


@pytest.fixture(scope="module")
def tree(game):
    return Tree(game)


@pytest.fixture
def prior(tree):
    return np.broadcast_to((tree.mask/tree.mask.sum(1, keepdims=True))[:, None], tree.shape).copy()


@pytest.fixture
def predictor():
    return Predictor(ResidualNet(), .875, ())


def test_joint_deals_and_action_topology(tree):
    joint, starts, counts, cards = deals()
    assert sum(counts) == 1326*1225 and counts.min() == 6
    assert np.array_equal(joint, joint.T)
    assert np.allclose(joint.sum(0), np.bincount(LABELS)/1326)
    assert np.all(np.diff(np.sort(cards, axis=1), axis=1) > 0)
    assert len({class_name(i) for i in range(N)}) == N
    assert class_name(12) == "AA" and class_name(90) == "AKs" and class_name(168) == "AKo"
    assert tree.shape == (64, 169, 7) and len(tree.paths) == 31
    assert tree.nodes[0].actor == 0
    assert tree.nodes[tree.decision[tree.lookup[(300, 900)]]].actions == (0, 1, 6)
    assert np.array_equal(starts[1:], np.cumsum(counts)[:-1])


def test_deals_and_settlement_match_open_spiel(game):
    holes, boards, signs = sim.sample_cards(np.arange(48)*271, np.random.default_rng(9), 4)
    for i in range(0, len(holes), 4):
        assert len(set([*holes[i], *boards[i:i+4].ravel()])) == 24
    for h, board, sign in zip(holes, boards, signs):
        state = game.new_initial_state()
        for c in h:
            state.apply_native_action(int(c))
        assert set(state.decision_view().hole_cards) == set(h[:2])
        state.apply_native_action(STACK_CHIPS)
        assert set(state.decision_view().hole_cards) == set(h[2:])
        state.apply_native_action(1)
        for c in board:
            state.apply_native_action(int(c))
        assert state.returns()[0] == STACK_CHIPS*sign
    cells = np.array([12*N, 12*N+50])
    a = sim.showdown_batch(cells, 1, 512, float("inf"))
    assert a.min() > 0 and np.array_equal(a, sim.showdown_batch(cells, 1, 512, float("inf")))


def test_conditional_action_values_dcfr_and_freeze(tree, prior, tmp_path):
    rng = np.random.default_rng(10)
    m = rng.random((N, N))
    values = GameValues(tree, m-m.T, rng.normal(size=(31, N, N)))
    r, v, q = values.walk(prior)
    assert np.allclose(q[0, :, 0], -.5*tree.joint.sum(1))
    # Independently sum each public leaf over the physical joint deal distribution.
    ev = 0.
    for i, node in enumerate(tree.nodes):
        if node.kind == "decision":
            continue
        mass = tree.joint*r[i, 0, :, None]*r[i, 1, None, :]
        payoff = (node.bb if node.kind == "fold" else 200*(m-m.T) if node.kind == "showdown"
                  else values.flop[tree.paths.index(node.path)]/tree.joint)
        ev += (payoff*mass).sum()
    assert v[0].sum(1) == pytest.approx([ev, -ev])
    solved, records = solve(values, prior, 80, 80, float("inf"), interval=20)
    assert records[-1]["nashconv_bb"] < values.audit(prior)["nashconv_bb"]
    assert len(records) == 4
    with pytest.raises(TimeoutError):
        solve(values, prior, 1, 2, 0.)
    tree.save(tmp_path/"frozen.npz", solved)
    frozen = tree.load(tmp_path/"frozen.npz")
    assert np.array_equal(frozen, solved) and not frozen.flags.writeable
    prior[0, 0, 3] = .1
    with pytest.raises(ValueError):
        tree.save(tmp_path/"bad.npz", prior)


def test_all_hand_commitment_and_fallback(game, tree, prior, predictor):
    policy = study.OfflinePolicy(game, Dummy(), study.CONFIG, predictor, tree, prior)
    state = game.new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    before = state.decision_view()
    prior[0, 12] = [0, 0, 0, 0, 1, 0, 0]
    prior[0, 0] = [1, 0, 0, 0, 0, 0, 0]
    try:
        assert policy.action_probabilities_from_view(before) == {4: 1.}
        assert len(policy.beliefs.committed_policies[public_context(before)]) == 1326
        other = state.clone()
        other.apply_native_action(250)
        assert policy.lookup(other.decision_view())[1] == "interpolated"
        for a in (300, 900, 1800):
            state.apply_native_action(a)
        assert policy.lookup(state.decision_view())[1] == "fallback"
        posterior = policy.beliefs.likelihood(before, 300)
        assert posterior[HAND_INDEX[(48, 49)]] == 1 and posterior[HAND_INDEX[(0, 1)]] == 0
        assert policy.diagnostics()["offline_exact"] == 1
    finally:
        policy.close()


def test_rollout_pricing_and_replay(game, tree, prior):
    policy = Dummy()
    joint, mass, features = cont.range_features(tree, prior)
    assert joint.shape == (31, N, N) and 0 < mass.sum() < 1
    assert features.shape == (31, 10)
    args = (game, policy, (None, 0.), tree, features, np.array([0, 1234]), 0, 0, 2, float("inf"))
    a = sim.rollout_batch(*args)
    assert a.shape == (31, 2) and np.array_equal(a, sim.rollout_batch(*args))
    with pytest.raises(TimeoutError):
        sim.rollout_batch(*args[:-1], 0.)
    signs = np.zeros((N, N))
    residue = np.ones((31, N, N))
    fitted = sim.payoffs(tree, signs, residue, 12)
    assert np.allclose(fitted, 1)
    audit = sim.holdout_audit(tree, prior, prior, signs, fitted, residue)
    assert abs(audit["candidate"]["signed_difference_bb"]) < 1e-10


def test_teacher_uses_only_legal_rows(game, tree, prior, tmp_path, predictor):
    config = replace(study.CONFIG, max_decision_seconds=.3, solver_threads=2)
    row = cont.teacher(game, Dummy(), predictor, tree, prior, 0, tmp_path, time.monotonic()+30, config)
    json.dumps(row, allow_nan=False)
    with np.load(tmp_path/"teacher-0.npz") as data:
        assert row["street"] == 2 and row["rows"] == 1128
        assert not np.any(data["target"][:, ~data["legal"]])
        assert np.allclose(data["target"].sum(1), 1.) and np.isclose(data["mass"].sum(), 1.)


def test_fit_held_out_gate_and_reload(tmp_path):
    n = 24
    for i in range(16):
        np.savez(tmp_path/f"teacher-{i}.npz", features=np.ones((n, 3), "f"), ranges=np.zeros(10, "f"),
                 prior=np.full((n, 7), 1/7, "f"), legal=np.ones(7, bool), target=np.eye(7, dtype="f")[[1]*n],
                 mass=np.full(n, 1/n, "f"))
    result = cont.fit(tmp_path, 16, float("inf"), epochs=3)
    assert result["accepted"] and result["split_sizes"] == [12, 2, 2]
    path = tmp_path/"continuation.npz"
    assert cont.Correction.load(path)[1] == result["weight"]
    saved = path.read_bytes()
    # A new fit that fails validation must never replace a qualified model.
    assert not cont.fit(tmp_path, 16, float("inf"), epochs=0)["accepted"]
    assert path.read_bytes() == saved


def test_paired_scoring_and_incomplete_exclusion(game, tree, prior, predictor):
    config = replace(study.CONFIG, max_decision_seconds=.25, solver_threads=2)
    rows = [study.match(game, Dummy(), predictor, tree, prior, i, time.monotonic()+60, config)
            for i in range(4)]
    assert all(r["complete"] for r in rows)
    rows.append(dict(group_id=4, complete=False, legs_bb=[200]))
    result = study.summarize_match(rows, 5)
    assert result["completed_hands"] == 8 and result["partial_pairs"] == 1
    assert result["result"]["bb_per_100"] == pytest.approx(100*sum(sum(r["legs_bb"]) for r in rows[:4])/8)
    assert result["result"]["observations"] == [4] and not result["result"]["confirmatory"]
    assert result["preflop_actions"]["offline"]["open"]["opportunities"] == 4
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError):
        study.summarize_match(rows+[rows[0]], 5)


def test_offline_bundle_contract(tmp_path):
    directory = tmp_path/"bundle"
    plan = launch.build_bundle(directory, study="offline-preflop")
    assert plan == launch.validate_prepared(directory)
    assert plan["region"] == "us-central1" and plan["bucket_location"].lower() == "europe-west1"
    assert plan["machine"] == "c4-highcpu-24" and plan["memory_mib"] == 44000
    assert plan["task_max_seconds"] == 86400 and plan["publication_reserve_seconds"] == 900
    assert (plan["total_hands"], plan["fresh_groups"], plan["pilot_hands"]) == (1200, 600, 0)
    assert set(plan["reference_inputs"]) == {"model.npz", "report.json"}
    assert not plan["slumbot"] and not plan["automatic_launch"]
    assert all(not f.endswith((".npz", ".pkl")) for f in plan["download_files"])
    job = json.loads((directory/"job.json").read_text())
    spec = job["taskGroups"][0]["taskSpec"]
    assert spec["maxRunDuration"] == "86400s" and spec["maxRetryCount"] == 0
    assert "hunl_escher.offline_preflop_cloud" in (directory/"run.sh").read_text()
    subprocess.run(["bash", "-n", str(directory/"run.sh")], check=True)
    with pytest.raises(ValueError):
        launch.validate_plan(dict(plan, total_hands=2400))
    (directory/"run.sh").write_text("echo changed")
    with pytest.raises(ValueError):
        launch.validate_prepared(directory)


def test_reduced_pipeline_and_publication(monkeypatch, tmp_path, game, tree, predictor):
    """Use a tiny phase budget and synthetic matrices, with real solving, freezing and play."""
    from hunl_escher import full_root_evaluate
    assets = tmp_path/"inputs"
    assets.mkdir()
    monkeypatch.setenv("RANGE_DCFR_STARTED", str(int(time.time())))
    monkeypatch.setattr(cloud, "PHASES", ((4, 4), (4, 4), (4, 4)))
    monkeypatch.setattr(cloud, "POSITIONS", 2)
    monkeypatch.setattr(cloud, "PAIRS", 2)
    monkeypatch.setattr(cloud, "verify_source_integrity", lambda: {})
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **kw: (assets/"P368.pkl", {}))
    monkeypatch.setattr(cloud.cfg, "verify_reference", lambda *a: None)
    monkeypatch.setattr(full_root_evaluate, "_initialize", lambda *a: (game, Dummy()))
    sent, stages = [], []
    monkeypatch.setattr(cloud, "storage", lambda *args: sent.append(str(args[-1])))

    def fit(directory, count, deadline, *, epochs):
        assert epochs == 24
        cont.Correction(3).save(directory/"continuation.npz", .25)
        return dict(accepted=True)

    def workers(stage, count, checkpoint, assets, deadline, consume, report, **kw):
        stages.append(stage)
        if stage == "teacher":
            for i in range(kw["first_id"], kw["first_id"]+count):
                consume(dict(index=i, applied=True))
        elif stage == "main":
            profile = tree.load(assets/"preflop.npz")
            for i in range(count):
                consume(study.match(game, Dummy(), predictor, tree, profile, i, deadline,
                                    replace(study.CONFIG, max_decision_seconds=.25, solver_threads=2)))
        else:
            assert kw["single_cpu_workers"]
            cells = cloud.cells_for(stage)
            for i in reversed(range(count)):
                n = len(cells[i*cloud.WIDTH:(i+1)*cloud.WIDTH])
                consume(dict(index=i, values=np.zeros(n if stage == "showdown" else (31, n))))

    monkeypatch.setattr(cont, "fit", fit)
    monkeypatch.setattr(cloud, "parallel", workers)
    report = cloud.run_worker(tmp_path, cloud.benchmark_profile(368)["uri"], cloud.cfg.ROOT+cloud.RUN)
    assert stages == ["showdown", "teacher", "rollout-0", "teacher", "rollout-1",
                      "teacher", "rollout-2", "rollout-3", "main"]
    assert report["status"] == "COMPLETE" and report["completed_hands"] == 4
    assert report["dcfr_iterations"] == 12 and report["teacher_positions"] == 6
    assert sent[-1].endswith("/cloud_status.json")
    output = tmp_path/"analytics"
    assert {p.name for p in output.iterdir()} == set(cloud.ANALYTICS)-{"cloud_status.json"}
    assert len(ElementTree.parse(output/"strategy.svg").findall(".//{*}rect")) == 4*N*3+1
    assert "estimated_ev_bb" in (output/"strategy.csv").read_text().splitlines()[0]
    assert set(json.loads((output/"artifacts.json").read_text())) == {
        "values.npz", "preflop.npz", "continuation.npz"}


def test_chunk_missing_and_duplicate(monkeypatch, tree):
    def workers(stage, count, checkpoint, assets, deadline, consume, report, **kw):
        row = dict(index=0, values=np.zeros(cloud.WIDTH))
        consume(row)
        if report["duplicate"]:
            consume(row)
    monkeypatch.setattr(cloud, "parallel", workers)
    for repeated in (False, True):
        with pytest.raises(ValueError, match="duplicate|Incomplete"):
            cloud.collect("showdown", tree, None, None, float("inf"), {"duplicate": repeated}, lambda *_: None)


def test_batched_checkdown_control_variate(tree, game, prior):
    """Forced check/call reproduces the equity term for all 31 public histories."""
    policy = Dummy()
    with torch.no_grad():
        policy.model.bias[1] = 200.
    desc = cont.range_features(tree, prior)[2]
    actual = sim.rollout_batch(game, policy, (None, 0.), tree, desc, np.array([12, 54, N*N-1]),
                               0, 41, 2, time.monotonic()+20)
    assert np.array_equal(actual, np.zeros_like(actual))


def test_live_flop_and_turn_use_deployed_preflop_rows(game, tree, prior, predictor):
    config = replace(study.CONFIG, max_decision_seconds=.25, solver_threads=2)
    agent = study.OfflinePolicy(game, Dummy(), config, predictor, tree, prior)
    state = game.new_initial_state()
    for card in (48, 49, 0, 1):
        state.apply_native_action(card)
    prior[0, 12] = [0, 1, 0, 0, 0, 0, 0]
    prior[0, 0] = [1, 0, 0, 0, 0, 0, 0]
    try:
        assert agent.action_probabilities_from_view(state.decision_view()) == {1: 1.}
        for action in (1, 1, 12, 17, 22, 1):
            state.apply_native_action(action)
        view = state.decision_view()
        control = study.RangeDCFRPolicy(game, Dummy(), config, predictor)
        try:
            assert agent.action_probabilities_from_view(view) == control.action_probabilities_from_view(view)
        finally:
            control.close()
        for action in (1, 27, 1):
            state.apply_native_action(action)
        view = state.decision_view()
        _, reach = agent.beliefs.at(view)
        assert reach[0, HAND_INDEX[(0, 1)]] == 0
        assert reach[0, HAND_INDEX[(48, 49)]] > 0
        assert sum(agent.action_probabilities_from_view(view).values()) == pytest.approx(1.)
        assert agent.diagnostics()["street_2_decisions"] == 1
    finally:
        agent.close()
