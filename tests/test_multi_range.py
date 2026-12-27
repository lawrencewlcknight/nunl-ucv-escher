"""Numerical, game-play, inference and cloud contract tests for multi-range DCFR."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hunl_escher import multi_range_cloud as cloud, multi_range_checks as checks
from hunl_escher import multi_range_study as study
from hunl_escher.multi_range_analysis import summarize, summary
from hunl_escher.multi_range_search import MultiRangeSearch
from hunl_escher.multi_range_value import PairedPath, sampled_settlement
from hunl_escher.range_dcfr_model import Predictor, ResidualNet
from hunl_escher.range_v2_model import PredictorV2, RangeNet, CONTEXTS
from test_offline_preflop import Dummy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import launch_range_dcfr_search as launch


def test_runtime_gate():
    result = checks.preflight()
    assert result["status"] == "VERIFIED" and result["solver"]["atomic_cancel"]
    assert result["estimator"]["rivers"] == 44


@pytest.mark.parametrize("turn", [True, False])
def test_adverse_selection_and_normalization(turn):
    game = checks.load_hunl_game()
    s = checks.fixture(game, turn)
    s.apply_action(6)
    def pure(cards):
        return np.eye(1, 1326, checks.HAND_INDEX[cards]).ravel()
    ours, weak, strong = pure((36, 37)), pure((0, 1)), pure((48, 49))
    a = MultiRangeSearch(game, s, np.stack([ours, weak]), checks.BlueprintOracle(checks._Prior(), 50000),
                         alternatives=[weak*3, strong*.01, weak], threads=2, max_raises=1,
                         average_delay=0, batch_size=48 if turn else 1)
    try:
        a.advance(12)
        diag = a.diagnostics()
        assert diag["selector_mean"][2] > .9
        ev = diag["last_opponent_ev_bb"]
        assert ev[2] > 100 and ev[0] < -100 and ev[0] == pytest.approx(ev[1])
        np.testing.assert_allclose(sum(diag["selector_mean"]), 1.)
        before = a.dispatch.state.copy()
        a._abort_after_card = 48
        a.advance(1)
        np.testing.assert_array_equal(a.dispatch.state, before)
        assert a.iterations == 12
    finally:
        a.close()


def test_zero_support_and_blocked_river():
    s = checks.fixture(checks.load_hunl_game(), True)
    r = np.zeros((2, 1326))
    r[0, checks.HAND_INDEX[(48, 49)]] = r[1, checks.HAND_INDEX[(0, 1)]] = 1.
    path = PairedPath(s.decision_view().board_cards, r, hero=1)
    call, jam = np.zeros((2, 1326, 7))
    call[:, 1], jam[:, 6] = 1., 1.
    path.action(s.decision_view(), [call, jam], None, force=1)
    np.testing.assert_array_equal(path.w, [2., 0.])
    s.apply_action(1)
    path.action(s.decision_view(), [call, None], None, force=1)
    s.apply_action(1)
    with pytest.raises(ValueError, match="Zero proposal"):
        path.river(100, None, force=48)
    s.apply_action(path.river(100, None, force=32))
    for _ in range(2):
        view = s.decision_view()
        a, val = path.action(view, [call, None], None, force=1)
        s.apply_action(a)
    assert sampled_settlement(path, view, a, np.random.default_rng(4)) == 2*s.returns()[1]/100
    assert path.settle(val)["raw_is_bb"] == [2*s.returns()[1]/100, 0.]


def test_public_path_smoke():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        game = checks.load_hunl_game()
        blueprint = Dummy()
        with torch.no_grad():
            blueprint.model.bias[1] = 30.
        model = PredictorV2(RangeNet(), Predictor(ResidualNet(), .875, ()), np.ones((CONTEXTS, 2)))
        assert checks.check_model(game, blueprint, model)["identical_central_reach"]
        config = replace(study.CONFIG, max_decision_seconds=.2, solver_threads=2)
        deadline = time.monotonic()+120
        assert study.survey(game, blueprint, 0, deadline, count=4)["reached"] == 4
        for idx in [1, 6]:
            row = study.position(game, blueprint, model, idx, deadline, config)
            assert row["decisions"] and row["attempts"] == 1
            assert all(0 <= w <= 2+1e-8 for event in row["path"] for w in event["weight"])
            assert {d["role"] for d in row["decisions"]} >= {"robust", "control"}
            json.dumps(row, allow_nan=False)
    finally:
        torch.set_num_threads(previous)


def observations():
    rows, reach = [], []
    for i in range(128):
        rival, seat = study.stratum(i)
        common = dict(index=i, rival=rival, hero=seat)
        d = .4+.01*(i//8-7.5)
        rows.append(dict(common, delta_bb=d, sampled_delta_bb=3*d, unadjusted_delta_bb=2*d,
                         high_disagreement=i<3, large=i<5, expected_loss_bb=[.4, .6], decisions=[]))
        if i < 64:
            reach.append(dict(common, reached=128, trials=512))
    return rows, reach


def test_balanced_strata_and_censoring():
    rows, reach = observations()
    rpt = summarize(rows, reach, 128, 64)
    assert rpt["result"]["bb_per_100"] == pytest.approx(10.)
    assert rpt["result"]["conclusion"] == "above_2"
    assert rpt["precision"]["se_reduction_vs_unadjusted_delta_bb"] == pytest.approx(.5)
    assert rpt["conditional"]["large"]["positions"] == 5
    assert "+10.00" in summary(dict(rpt, status="COMPLETE", target=128))
    json.dumps(rpt, allow_nan=False)
    partial = summarize(rows[:-1], reach, 128, 64)
    assert not partial["complete_sample"] and partial["result"]["conclusion"].startswith("incomplete")
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows+[rows[-1]], reach, 128, 64)
    rows[1]["hero"] = 1
    with pytest.raises(ValueError, match="misallocated"):
        summarize(rows, reach, 128, 64)


def records(monkeypatch):
    v2 = cloud.v2
    source = dict(job_name=v2.RUN, uri=cloud.cfg.ROOT+v2.RUN, source_sha256=cloud.V2_SOURCE)
    source["plan_sha256"] = launch.base.plan_digest(source)
    monkeypatch.setattr(cloud, "V2_PLAN", source["plan_sha256"])
    marker = dict(status="COMPLETE", workers_stopped=True, completed_pairs=v2.PAIRS, teacher_deals=v2.DEALS)
    held = dict(positions=77, learned_js=.02, baseline_js=.03, expected_log_gain=.3, dealt_log_gain=-.01)
    validation = dict(held_out=dict(overall=held), tuning=dict(weights=[[.25, .5]]*16))
    art = {"general.npz": dict(bytes=7, sha256=hashlib.sha256(b"weights").hexdigest())}
    return dict(zip(cloud.RECORDS, [source, dict(marker, experiment=v2.design()["experiment"]),
                                     marker, validation, art]))


def test_model_qualification(monkeypatch):
    r = records(monkeypatch)
    assert cloud.check_records(r)["bytes"] == 7
    for key, field, invalid in [("report.json", "completed_pairs", 11),
                                ("cloud_status.json", "workers_stopped", False),
                                ("launch.json", "job_name", "another-run")]:
        with pytest.raises(ValueError):
            cloud.check_records(dict(r, **{key: dict(r[key], **{field: invalid})}))
    r["validation.json"]["tuning"]["weights"] = [[0., 0.]]*16
    with pytest.raises(ValueError, match="calibration"):
        cloud.check_records(r)


def test_local_wait_and_fail_closed(monkeypatch):
    p = launch.fixed_contract("multi-range")
    states = iter(["RUNNING", "FAILED", "SCHEDULED", "SUCCEEDED"])
    monkeypatch.setattr(launch.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=next(states)))
    monkeypatch.setattr(launch.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="--wait-for-v2"):
        launch.await_v2(p, False)
    with pytest.raises(RuntimeError, match="FAILED"):
        launch.await_v2(p, True)
    launch.await_v2(p, True)


def test_bundle_and_submission(tmp_path, monkeypatch):
    r = records(monkeypatch)
    folder = tmp_path/"job"
    p = launch.build_bundle(folder, study="multi-range")
    assert launch.validate_prepared(folder) == p
    subprocess.run(["bash", "-n", str(folder/"run.sh")], check=True)
    assert p["machine"] == "c4-highcpu-24" and p["region"] == "us-central1"
    assert p["bucket_location"] == "EUROPE-WEST1" and p["task_max_seconds"] == 16*3600
    assert p["configurations"]["robust"] == p["configurations"]["control"]
    assert p["workers"] == 2 and p["native_threads_per_worker"] == 12
    assert p["max_retry_count"] == 0 and p["slumbot"] is False
    assert set(p["download_files"]) == set(cloud.ANALYTICS)
    for module, names in [(launch.archive, ["verify_bucket_location"]),
                          (launch.base, ["verify_empty_prefix", "verify_remote_manifest"])]:
        for name in names:
            monkeypatch.setattr(module, name, lambda plan: None)
    blobs = {cloud.INPUTS[k]: json.dumps(v).encode() for k, v in r.items()}
    blobs[cloud.INPUTS["general.npz"]] = b"weights"
    writes = []
    pins = {pin["uri"]+"#"+pin["generation"]: pin for pin in p["reference_inputs"].values()}
    def run(command, **kwargs):
        if command[1:4] == ["batch", "jobs", "describe"]:
            return SimpleNamespace(stdout="SUCCEEDED")
        if command[1:4] == ["batch", "jobs", "list"]:
            return SimpleNamespace(stdout="[]")
        if command[1:4] == ["storage", "objects", "describe"]:
            uri = command[4]
            meta = pins[uri] if uri in pins else dict(generation="123", size=len(blobs[uri]))
            return SimpleNamespace(stdout=json.dumps(meta))
        if command[1:3] == ["storage", "cat"]:
            assert "npz" not in command[3] and command[3].endswith("#123")
            return SimpleNamespace(stdout=blobs[command[3][:-4]])
        writes.append(command)
    monkeypatch.setattr(launch.subprocess, "run", run)
    blobs[cloud.INPUTS["general.npz"]] += b"!"
    with pytest.raises(ValueError, match="manifest"):
        launch.submit_prepared(folder)
    assert writes == []
    blobs[cloud.INPUTS["general.npz"]] = b"weights"
    launch.submit_prepared(folder, wait_for_v2=True)
    assert writes[-1] == p["commands"][-1]
    assert all("private.npz" not in str(c) for c in writes)
    assert sum("general.npz#123" in str(c) for c in writes) == 1
    (folder/"run.sh").write_text("exit 0")
    with pytest.raises(ValueError, match="differs"):
        launch.validate_prepared(folder)


@pytest.mark.parametrize("timeout", [True, False])
def test_cloud_pipeline(tmp_path, monkeypatch, timeout):
    from hunl_escher import full_root_evaluate
    monkeypatch.setenv("RANGE_DCFR_STARTED", str(int(time.time())))
    monkeypatch.setattr(cloud, "verify_source_integrity", lambda: {})
    assets = tmp_path/"inputs"
    assets.mkdir()
    monkeypatch.setattr(cloud, "download_policy", lambda *a, **kw: (assets/"P368.pkl", {}))
    monkeypatch.setattr(full_root_evaluate, "_initialize", lambda *a: (None, None))
    monkeypatch.setattr(cloud, "stage_inputs", lambda *a: ({}, None))
    monkeypatch.setattr(checks, "preflight", lambda: dict(status="VERIFIED"))
    monkeypatch.setattr(checks, "check_model", lambda *a: {})
    reads = []
    monkeypatch.setattr(cloud, "storage", lambda *args: reads.append(str(args[-1])))
    rows, reach = observations()

    def simulate(stage, count, checkpoint, assets, deadline, consume, report, **kwargs):
        assert (tmp_path/"analytics/preflight.json").is_file()
        assert kwargs["single_cpu_workers"] == (stage == "reach")
        source = reach if stage == "reach" else rows
        assert count == len(source)
        for i, row in enumerate(source):
            if timeout and stage == "positions" and i == 123:
                raise TimeoutError("Study time expired")
            consume(row)

    monkeypatch.setattr(cloud, "parallel", simulate)
    report = cloud.run_worker(tmp_path, cloud.benchmark_profile(368)["uri"], cloud.cfg.ROOT+cloud.RUN)
    marker = json.loads((tmp_path/"cloud_status.json").read_text())
    assert marker["workers_stopped"] and marker["reach_deals"] == 32768
    assert marker["status"] == ("INCOMPLETE_TIMEOUT" if timeout else "COMPLETE")
    assert report["positions"] == (123 if timeout else 128)
    assert report["result"]["conclusion"] == ("incomplete" if timeout else "above_2")
    assert reads[-1].endswith("/cloud_status.json")
    assert {p.name for p in (tmp_path/"analytics").iterdir()} == set(cloud.ANALYTICS)-{"cloud_status.json"}


def test_staged_inputs(tmp_path, monkeypatch):
    from hunl_escher.range_v2_model import PredictorV2
    r = records(monkeypatch)
    v1 = Predictor(ResidualNet(), .875, ())
    v2 = PredictorV2(RangeNet(), v1, r["validation.json"]["tuning"]["weights"])
    model = tmp_path/"general.npz"
    v2.save(model)
    r["artifacts.json"][model.name] = dict(bytes=model.stat().st_size,
        sha256=hashlib.sha256(model.read_bytes()).hexdigest())
    contents = {k: json.dumps(v).encode() for k, v in r.items()}
    contents[model.name] = model.read_bytes()
    receipt = {k: dict(uri=cloud.INPUTS[k], generation="123", size=len(v),
                      sha256=hashlib.sha256(v).hexdigest()) for k, v in contents.items()}
    contents["receipt.json"] = json.dumps(receipt).encode()
    monkeypatch.setattr(cloud.cfg, "verify_reference", lambda *a: None)
    monkeypatch.setattr(cloud.cfg, "load_predictor", lambda *a: v1)
    monkeypatch.setattr(cloud, "storage", lambda cmd, uri, dest:
                        dest.write_bytes(contents[dest.name]) if "/inputs/v2/" in uri else None)
    staged, predictor = cloud.stage_inputs(tmp_path, cloud.cfg.ROOT+cloud.RUN)
    assert staged == receipt and predictor.offsets is None
    contents[model.name] += b"x"
    (tmp_path/"again").mkdir()
    with pytest.raises(ValueError, match="Invalid staged"):
        cloud.stage_inputs(tmp_path/"again", cloud.cfg.ROOT+cloud.RUN)
