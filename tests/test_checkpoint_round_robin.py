"""Game/RNG invariants, balanced accounting and bounded worker lifecycle."""
import io
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np
import pytest

from hunl_escher import checkpoint_round_robin as tournament
from hunl_escher.checkpoint_round_robin_contract import LABELS, MATCHUPS, HANDS_PER_GROUP
from hunl_escher.game import load_hunl_game
from hunl_escher.play import Agent


def test_every_matchup_reuses_one_deck_and_swaps_seats(monkeypatch):
    seen = []
    agents = {label: object() for label in LABELS}

    def leg(game, first, second, deck, **kw):
        seen.append((id(deck), deck.tolist(), first, second, kw))
        return 3. if kw["seat_first"] == 0 else -2.

    monkeypatch.setattr(tournament, "play_leg", leg)
    row = tournament.play_group(None, agents, 55, 13)
    assert row["complete"] and row["legs_bb"] == [[3., -2.]] * 28
    assert len(seen) == 56 and len({item[0] for item in seen}) == 1
    assert len(set(seen[0][1])) == 9
    for index, (_, a, b) in enumerate(MATCHUPS):
        legs = [item for item in seen if item[4]["matchup_id"] == index]
        assert {item[4]["seat_first"] for item in legs} == {0, 1}
        assert all(item[2] is agents[a] and item[3] is agents[b] for item in legs)


def test_real_engine_duplicate_pairs_cancel_and_group_order_does_not_matter():
    game = load_hunl_game()
    for kind in ("check_call", "all_in"):
        row = tournament.play_group(game, {label: Agent(kind) for label in LABELS}, 1234, 7)
        assert row["complete"]
        np.testing.assert_array_equal(np.asarray(row["legs_bb"]).sum(axis=1), np.zeros(28))
    agents = {label: Agent("random" if i % 2 else "check_call") for i, label in enumerate(LABELS)}
    a = tournament.play_group(game, agents, 1234, 2)
    tournament.play_group(game, agents, 1234, 3)
    b = tournament.play_group(game, agents, 1234, 2)
    assert a == b


def test_action_streams_do_not_change_card_stream():
    cards = tournament.deal_cards(37, 5)
    game = load_hunl_game()
    tournament.play_group(game, {label: Agent("random") for label in LABELS}, 37, 5)
    np.testing.assert_array_equal(cards, tournament.deal_cards(37, 5))
    assert not np.array_equal(cards, tournament.deal_cards(37, 6))


def complete_row(group_id):
    return {"group_id": group_id, "complete": True, "legs_bb": [[1., -0.5]] * len(MATCHUPS)}


def batch(rows, *, start=0, count=2, partial=None):
    return dict(start=start, count=count, rows=rows, partial=partial)


def test_incomplete_groups_are_audited_but_never_scored():
    journal = io.StringIO()
    ledger = tournament.GroupLedger(8, journal)
    partial = dict(group_id=1, complete=False, legs_bb=[[None, None] for _ in MATCHUPS])
    partial["legs_bb"][0] = [2., -1.]
    ledger.accept(batch([complete_row(0)], partial=partial), (0, 2))
    assert ledger.accumulator.count == 1
    np.testing.assert_array_equal(ledger.accumulator.mean, [.25] * 28)
    assert ledger.partial_groups == 1 and ledger.completed_unscored_hands == 2
    assert len(journal.getvalue().splitlines()) == 2


@pytest.mark.parametrize("change", ["duplicate", "wrong_id", "missing_leg", "nonfinite", "overstack", "wrong_assignment"])
def test_invalid_batch_is_rejected_before_any_new_scores_or_journal(change):
    journal = io.StringIO()
    ledger = tournament.GroupLedger(8, journal)
    ledger.accept(batch([complete_row(0)], count=1), (0, 1))
    before = journal.getvalue()
    message = batch([complete_row(1), complete_row(2)], start=1)
    if change == "duplicate":
        message = batch([complete_row(0)], count=1)
        assigned = (0, 1)
    else:
        assigned = (1, 2)
        if change == "wrong_id": message["rows"][1]["group_id"] = 3
        if change == "missing_leg": message["rows"][1]["legs_bb"][0] = [1.]
        if change == "nonfinite": message["rows"][1]["legs_bb"][0] = [float("nan"), 1.]
        if change == "overstack": message["rows"][1]["legs_bb"][0] = [201., 1.]
        if change == "wrong_assignment": message["start"] = 3
    with pytest.raises(ValueError):
        ledger.accept(message, assigned)
    assert ledger.accumulator.count == 1 and journal.getvalue() == before


def test_deadline_before_deal_returns_unscored_partial():
    row = tournament.play_group(load_hunl_game(), {p: Agent() for p in LABELS}, 33, 2, deadline=0.)
    assert not row["complete"] and row["stop_reason"] == "deadline_or_shutdown"
    assert row["legs_bb"] == [[None, None]] * 28


def test_illegal_action_is_an_explicit_group_error():
    class Illegal:
        def choose(self, view): return 1000000
    row = tournament.play_group(load_hunl_game(), {p: Illegal() for p in LABELS}, 33, 2)
    assert not row["complete"] and "illegal action" in row["error"]


def toy_worker(worker_id, specs, commands, results, stop):
    results.put(dict(kind="ready", worker=worker_id))
    while not stop.is_set():
        try:
            task = commands.get(timeout=.1)
        except Exception:
            continue
        seed, start, count, deadline = task
        results.put(dict(kind="batch", worker=worker_id, start=start, count=count,
                         rows=[complete_row(i) for i in range(start, start + count)], partial=None))
    results.put(dict(kind="stopped", worker=worker_id))


def stuck_worker(worker_id, specs, commands, results, stop):
    results.put(dict(kind="ready", worker=worker_id))
    commands.get()
    time.sleep(60)


def init_failure_worker(worker_id, specs, commands, results, stop):
    results.put(dict(kind="error", worker=worker_id, error="checkpoint corrupt"))


def test_spawn_dispatcher_balances_all_matchups_and_stops_workers(tmp_path):
    scores, report = tournament.collect({}, tmp_path, target=70, seed=42, workers=2,
        max_seconds=30., initialization_deadline=time.monotonic() + 30., worker_target=toy_worker)
    assert report["status"] == "COMPLETE", report
    assert report["workers_stopped"] and not report["unreturned_batch_intervals"]
    assert scores.count == 70 and report["unique_complete_group_ids"] == 70
    rows = [json.loads(line) for line in (tmp_path / "paired_scores.jsonl").read_text().splitlines()]
    assert sorted(row["group_id"] for row in rows) == list(range(70))


def test_failed_initialization_is_reported_and_workers_stop(tmp_path):
    scores, report = tournament.collect({}, tmp_path, target=2, seed=42, workers=2,
        max_seconds=5., initialization_deadline=time.monotonic() + 30., worker_target=init_failure_worker)
    assert report["status"] == "EVALUATION_ERROR" and scores.count == 0
    assert report["workers_stopped"] and "checkpoint corrupt" in report["error"]


def test_stuck_worker_is_killed_with_unreturned_work_explicit(tmp_path, monkeypatch):
    original = tournament.stop_workers
    monkeypatch.setattr(tournament, "stop_workers", lambda p, stop: original(p, stop, grace_seconds=.05))
    scores, report = tournament.collect({}, tmp_path, target=2, seed=42, workers=1,
        max_seconds=.1, initialization_deadline=time.monotonic() + 30., worker_target=stuck_worker)
    assert report["status"] == "INCOMPLETE_TIME_LIMIT" and scores.count == 0
    assert report["workers_stopped"] and report["terminated_workers"] == [0]
    assert report["unreturned_hands_upper_bound"] == 2 * HANDS_PER_GROUP


@pytest.mark.parametrize("workers", [1, 2])
def test_real_spawned_inference_worker_and_cloud_output_layout(tmp_path, monkeypatch, workers):
    import pickle
    import torch
    from hunl_escher import checkpoint_round_robin_sources as sources
    from hunl_escher.checkpointing import CHECKPOINT_TYPE, CHECKPOINT_VERSION, sha256_file
    from hunl_escher.features import HUNLFeatureEncoder, StructuredHUNLMLP
    encoder = HUNLFeatureEncoder()
    model = StructuredHUNLMLP(encoder.policy_layout, [8], 7, branch_width=4)
    with torch.no_grad():
        for parameter in model.parameters(): parameter.zero_()
        model.output.bias[0] = 1000.
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    checkpoint = inputs / "tiny.pkl"
    checkpoint.write_bytes(pickle.dumps(dict(type=CHECKPOINT_TYPE, version=CHECKPOINT_VERSION,
        game=load_hunl_game().definition(), feature_encoder=encoder.metadata(),
        policy_model=model.checkpoint_metadata(), policy_state_dict=model.state_dict())))
    original = sha256_file(checkpoint)
    calls = []

    def verify(root):
        calls.append(root)
        assert sha256_file(checkpoint) == original
        return ({p: dict(kind="checkpoint", checkpoint=str(checkpoint)) for p in LABELS}, {"test_sha256": original})

    monkeypatch.setattr(sources, "verify_inputs", verify)
    output = tmp_path / "results"
    output.mkdir()
    (output / "cloud_status.json").write_text('{"status":"PREPARING"}')
    (output / "source_verification.json").write_text('{}')
    report = tournament.run_evaluation(inputs, output, smoke=True, workers=workers,
        max_seconds=30., initialization_max_seconds=30.)
    assert report["status"] == "COMPLETE", report
    assert report["completed_groups"] == 4 and report["completed_hands"] == 224
    assert report["workers_stopped"] and report["source_preserved"] and len(calls) == 2
    assert not report["inference"]["confirmatory_run"]
    assert not report["partial_groups"] and not report["unreturned_batch_intervals"]
    assert json.loads((output / "report.json").read_text()) == report
    assert (output / "comparison_report.md").is_file()
    with pytest.raises(ValueError, match="already contains"):
        tournament.run_evaluation(inputs, output, smoke=True, workers=workers)


def test_production_design_cannot_silently_change_workers_or_budget(tmp_path):
    for kwargs in (dict(workers=8), dict(max_seconds=50401), dict(max_seconds=float("nan")),
                   dict(initialization_max_seconds=1801)):
        with pytest.raises(ValueError):
            tournament.run_evaluation(tmp_path / "inputs", tmp_path / "out", **kwargs)


def test_input_verification_failure_cannot_claim_success(tmp_path, monkeypatch):
    from hunl_escher import checkpoint_round_robin_sources as sources
    def fail(root): raise ValueError("checksum mismatch")
    monkeypatch.setattr(sources, "verify_inputs", fail)
    report = tournament.run_evaluation(tmp_path / "inputs", tmp_path / "out", smoke=True, workers=1)
    assert report["status"] == "EVALUATION_ERROR"
    assert report["workers_stopped"] and not report["source_preserved"]
    assert report["complete_hands"] == 0 and not report["inference"]["confirmatory_run"]
