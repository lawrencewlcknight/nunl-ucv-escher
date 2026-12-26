"""Offline tests. No provider calls, cloud writes or learned weights."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import subprocess
import sys
import tarfile

import numpy as np
import pytest

from hunl_escher import full_stack_cloud as cloud
from hunl_escher.full_stack_history import Decision, opportunity, reconstruct_decisions, read_rows
from hunl_escher.full_stack_replay import Historical, Challenger, replay_hand
from hunl_escher.full_stack_report import account, review, robust_alternative, switch_bounds
from hunl_escher.full_stack_values import (all_in_values, normalize, showdown, valid, tilt, TILTS)
from hunl_escher.combined_search import CombinedSearchConfig
from hunl_escher.game import load_hunl_game
from hunl_escher.modicum import HANDS
from hunl_escher.remote import reconstruct

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import launch_full_stack_audit as launcher


def facing(street=3):
    board = (32, 36, 40, 44, 48)[:(0, 3, 4, 5)[street]]
    tokens = ("b20000",) if not street else (
        ("c", "k", "/") + ("k", "k", "/")*(street-1) + ("b19900",))
    hero = 0 if street else 1
    view = reconstruct(hero, (0, 1), board, tokens).decision_view()
    return Decision(view, 1, 64 if street >= 2 else 0, street >= 2, 1., None, 0, 1)


def test_accounting_does_not_charge_committed_chips_to_call():
    d = facing()
    win, loss, split = [opportunity("k", d, x) for x in (200, -200, 0)]
    fold = opportunity("k", replace(d, action=0), -1)
    assert win["realised_vs_fold_bb"] == 201 and loss["realised_vs_fold_bb"] == -199
    assert split["realised_vs_fold_bb"] == 1 and split["result"] == "split"
    result = account([win, loss, split, fold])
    assert result["calls"] == 3 and result["folds"] == 1
    assert result["call_realised_vs_fold_bb"] == 3 and result["net_bb"] == -1
    assert win["price"] == pytest.approx(199/400)


def test_shove_with_no_bet_has_no_fold_alternative():
    view = reconstruct(1, (0, 1), (2, 3, 4), ("c", "k", "/")).decision_view()
    d = Decision(view, 6, 0, False, 0., None, 0, 0)
    a, b = opportunity("a", d, 1), opportunity("b", d, -200)
    assert a["kind"] == "open_jam" and a["realised_vs_fold_bb"] is None
    assert account([a,b])["opponent_fold_rate"] == .5
    assert account([a,b])["shoves_called_bb"] == -200


def test_exact_river_ties_and_turn_card_removal():
    for street, count in ((3, 1), (2, 44)):
        v = facing(street).view
        w = normalize(np.ones(len(HANDS)), v)
        legal = valid(v.board_cards + v.hole_cards)
        assert (w[~legal] == 0).all() and w.sum() == pytest.approx(1)
        result = all_in_values(v, True, {"p368": w}, {}, 123)
        assert result["exact_enumeration"] and result["boards_per_holding"] == count
        row = result["by_range"]["p368"]
        assert row["vs_fold_bb"] == pytest.approx((row["equity_if_called"]-199/400)*400)
        if street == 3:
            assert row["equity_if_called"] == pytest.approx(.5)
            assert row["vs_fold_bb"] == pytest.approx(1)


def test_preflop_reproducible_stratified_sampling_and_stress():
    v = facing(0).view
    a = showdown(v, 123, 8)
    b = showdown(v, 123, 8)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1].sum() > 0
    p = np.full(len(HANDS), .25)
    assert tilt(p, (), 1).max() > .25 and tilt(p, (), 1).min() < .25
    for beta in TILTS.values():
        np.testing.assert_allclose(tilt(tilt(p, (), beta), (), -beta), p)


def test_prefix_reconstruction_cannot_use_runout_or_wrong_move():
    prefix = ["b20000"]
    d = facing(0)
    obs = dict(history=prefix, terminal=False, hero=1, hole=[0, 1], board=[])
    a = dict(observation=json.loads(json.dumps(asdict(d.view))), action="c",
             menu_index=1, street_raise_to=None)
    result = dict(decision_timing=dict(count=1, completed_solver_iterations=0),
                  search_diagnostics=dict(street_0_decisions=1))
    def decode(board):
        end = dict(obs, terminal=True, history=prefix+["c", "/", "/", "/"], board=board)
        events = dict(observation=[obs, end], action_intent=[a], decision_start=[dict(decision_id=1)],
                      decision_result=[dict(street=0, decision_id=1, completed_solver_iterations=0,
                                            elapsed_seconds=1., outcome="returned")])
        return reconstruct_decisions("key", events, end, result)
    assert decode([2,3,4,5,6]) == decode([7,8,9,10,11]) == (d,)
    a["action"] = "f"
    with pytest.raises(ValueError, match="action"):
        decode([2,3,4,5,6])


class Uniform:
    def action_probabilities_from_view(self, view):
        return {i: 1/sum(view.legal_mask) for i, ok in enumerate(view.legal_mask) if ok}


class Unsupported:
    def predict(self, pbs, prior):
        return prior, 0.


@pytest.mark.parametrize("street", [2, 3])
def test_both_native_engines_match_independent_call_evaluation(street):
    game, prior = load_hunl_game(), Uniform()
    config = CombinedSearchConfig(late_iterations=64, solver_threads=2, max_decision_seconds=20)
    agents = Historical(game, prior, config), Challenger(game, prior, config, Unsupported())
    try:
        rows = replay_hand([facing(street)], *agents, 123)
        (r,) = rows
        assert r["matches_recorded_budget"] and r["range_tv"] == pytest.approx(0)
        assert r["combined"]["applied"] and r["range_dcfr"]["applied"]
        assert r["combined"]["mixture"] == pytest.approx(.5)
        for arm in ("combined", "range_dcfr"):
            for name, ev in r[arm]["action_ev_bb"].items():
                assert ev["check_call"] == pytest.approx(r["all_in"]["by_range"][name]["net_bb"], abs=1e-7)
                assert ev["fold"] == pytest.approx(-1)
        json.dumps(review(rows), allow_nan=False)
    finally:
        for policy in agents:
            policy.close()


def test_review_requires_one_action_across_all_ranges_and_counts_once():
    agent = dict(applied=True, probabilities=dict(pot=.5, check_call=.5),
                 action_ev_bb=dict(p368=dict(pot=10, check_call=2),
                                   stronger=dict(pot=1, check_call=4)))
    row = dict(index=0, action="check_call", observed_action_supported=True, matches_recorded_budget=True,
               street="turn", combined=agent, range_dcfr=agent, p368=agent["probabilities"])
    assert not robust_alternative(row)["positive_all_models"]
    assert robust_alternative(dict(row, action="double_pot")) is None
    assert robust_alternative(dict(row, matches_recorded_budget=False)) is None
    agent["action_ev_bb"]["stronger"]["pot"] = 6
    final = dict(row, index=1, all_in=dict(by_range={"p368": dict(vs_fold_bb=None)}), to_call_bb=0)
    assert review([row, final])["best_review"]["minimum_bb"] == 2


def test_launch_contract_private_cost_bounded_and_source_pinned(tmp_path):
    out = tmp_path / "plan"
    command = [sys.executable, "-S", launcher.__file__, "--output", str(out)]
    prepared = json.loads(subprocess.check_output(command))
    assert prepared == launcher.validate_prepared(out)
    assert prepared["region"] == "us-central1" and prepared["bucket_location"] == "EUROPE-WEST1"
    assert prepared["machine"] == "c4-highcpu-24" and prepared["memory_mib"] == 44000
    assert prepared["workers"]*prepared["native_threads_per_worker"] == 24
    assert prepared["max_retry_count"] == 0 and prepared["task_max_seconds"] == 28800
    assert not prepared["training"] and not prepared["slumbot"]
    assert prepared["commands"][-1][:4] == ["gcloud", "batch", "jobs", "submit"]
    assert len(cloud.pins()) == 17
    assert all(any(pin["uri"]+"#"+pin["generation"] in cmd for cmd in prepared["commands"])
               for pin in cloud.pins().values())
    assert "hands.jsonl" not in prepared["download_files"]
    with tarfile.open(out/"source.tar.gz") as src:
        assert "hunl_escher/_audit_original/combined_kernel.cpp" in src.getnames()
        assert not any(n.endswith((".jsonl",".pkl",".npz")) for n in src.getnames())
    subprocess.run(["bash","-n",out/"run.sh"], check=True)
    (out/"run.sh").write_text("echo invalid")
    with pytest.raises(ValueError, match="Prepared job"):
        launcher.validate_prepared(out)


def test_historical_checksum_failure(tmp_path):
    path = tmp_path / "changed"
    path.write_text("{}")
    with pytest.raises(ValueError, match="input mismatch"):
        list(read_rows(path, dict(size=2, sha256="0"*64)))


def test_root_distribution_change_includes_cost_of_omitted_action():
    a = dict(applied=True, probabilities=dict(pot=.5, check_call=.4, min_raise=.1),
             action_ev_bb=dict(p368=dict(pot=10, check_call=0)))
    b = dict(a, probabilities=dict(pot=.6, check_call=.3, min_raise=.1))
    row = dict(street="turn", observed_action_supported=True, combined=a, range_dcfr=b)
    result = switch_bounds(row)
    assert result["direction"] == "range_dcfr" and result["low_bb"] == pytest.approx(1)
    b["probabilities"].update(check_call=.2, min_raise=.2)
    assert switch_bounds(row)["direction"] == "unresolved"


def test_batch_refuses_wrong_region_before_writing(tmp_path, monkeypatch):
    launcher.build_bundle(tmp_path/"bundle")
    def wrong_region(command, **kwargs):
        assert command[:4] == ["gcloud", "storage", "buckets", "describe"]
        return subprocess.CompletedProcess(command, 0, stdout='{"location":"US","location_type":"multi-region"}')
    monkeypatch.setattr(subprocess, "run", wrong_region)
    with pytest.raises(ValueError, match="regional EUROPE-WEST1"):
        launcher.submit_prepared(tmp_path/"bundle")


def test_no_model_or_history_in_partial_publication(tmp_path, monkeypatch):
    import time
    from hunl_escher import full_root_cloud, full_stack_replay
    from hunl_escher.benchmark_sources import benchmark_profile
    prefix = cloud.reference.ROOT + cloud.RUN
    transfers = []
    monkeypatch.setenv("FULL_STACK_STARTED", str(time.time()))
    monkeypatch.setattr(full_root_cloud, "verify_source_integrity", lambda: {})
    monkeypatch.setattr(full_stack_replay, "original_engine", lambda: type("Test", (), {
        "warmup_compiled": lambda: None, "verify_backend": lambda: {"status": "VERIFIED"}}))
    monkeypatch.setattr(cloud, "storage", lambda *args: transfers.append(args))
    def failed_fetch(directory, uri):
        (tmp_path/"analysis"/"hands.jsonl").write_text("private")
        (tmp_path/"analysis"/"model.npz").write_text("weights")
        raise ValueError("fixture failure")
    monkeypatch.setattr(cloud, "fetch", failed_fetch)
    with pytest.raises(ValueError, match="fixture failure"):
        cloud.run(tmp_path, benchmark_profile(368)["uri"], prefix)
    assert len(transfers) == 2 and transfers[-1][-1] == prefix+"/status.json"
    assert all(Path(f).name in cloud.ANALYTICS for transfer in transfers for f in transfer[1:-1])
    assert json.loads((tmp_path/"analysis/status.json").read_text())["status"] == "INCOMPLETE"
