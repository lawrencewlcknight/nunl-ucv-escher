import json
from queue import Empty
import time
from types import SimpleNamespace

import numpy as np
import pytest

from hunl_escher import river_experiment as experiment
from hunl_escher.river_solver import RiverNode, RiverGame


def position():
    root = RiverNode(0, key="root", blueprint=np.full((2, 2), .5), children={
        0: RiverNode(-1, payoff=np.array([[1., 1.], [0., 0.]])),
        1: RiverNode(-1, payoff=np.array([[0., 0.], [2., 2.]])),
    })
    joint = np.array([[.4, .1], [.1, .4]])
    return SimpleNamespace(game=RiverGame(root, joint), card_only_joint=np.full((2, 2), .25))


def test_score_replaces_one_seat_and_averages_gains():
    p = position()
    score = experiment.score_profile(p.game, {"root": np.array([[1., 0.], [0., 1.]])})
    assert score["blueprint_seat0_value_bb"] == pytest.approx(.75)
    assert score["gain_seat0_bb"] == pytest.approx(.75)
    assert score["gain_seat1_bb"] == pytest.approx(0.)
    assert score["gain_bb_per_position"] == pytest.approx(.375)
    assert score["nash_conv_bb"] == pytest.approx(0.)


def test_paired_budget_grid_is_complete_and_reproducible():
    kwargs = dict(position_id=0, seeds=(3, 7), sampled_budgets=(2, 4), reference_budgets=(2, 4))
    first = experiment.evaluate_position(position(), **kwargs)
    second = experiment.evaluate_position(position(), **kwargs)
    assert len(first) == 21
    for a, b in zip(first, second):
        assert a["completed_budget"]
        for key in ("arm", "range_mode", "seed", "budget", "gain_bb_per_position", "nash_conv_bb"):
            assert a[key] == b[key]
        if a["arm"] != "blueprint":
            assert a["completed_iterations"] == a["budget"]
    # A checkpoint at four iterations continues the two-iteration solver.
    assert {r["budget"] for r in first if r["arm"] == "sampled_legacy"} == {2, 4}


def test_expired_position_budget_produces_no_scored_result():
    assert experiment.evaluate_position(position(), position_id=0, deadline=time.monotonic() - 1) == []


def design():
    return dict(positions=3, seeds=[3, 7], sampled_budgets=[4], reference_budgets=[8])


def measurement(position_id, seed, gain, arm="sampled_legacy"):
    return dict(position_id=position_id, seed=seed, gain_bb_per_position=gain,
        nash_conv_bb=.2, solve_seconds=1., arm=arm, range_mode="exact_history",
        budget=4, completed_budget=True)


def test_seed_replicates_are_not_independent_positions_and_partial_seeds_excluded():
    rows = [measurement(0, 3, 1), measurement(0, 7, 3),
            measurement(1, 3, 3), measurement(1, 7, 5), measurement(2, 3, 100)]
    report = experiment.summarize(rows, [], design(), status="INCOMPLETE")
    cell = next(c for c in report["cells"] if c["arm"] == "sampled_legacy" and c["range_mode"] == "exact_history")
    assert cell["gain_bb_per_position"]["positions"] == 2
    assert cell["gain_bb_per_position"]["mean"] == pytest.approx(3.)
    assert cell["gain_bb_per_position"]["standard_error"] == pytest.approx(1.)
    assert not cell["complete"]
    assert len(report["cells"]) == 7  # Missing arms remain explicit zero-position cells.
    assert "unavailable" in experiment.render_summary(report)


def test_contrasts_pair_positions_not_unpaired_aggregate_means():
    rows = [measurement(0, 3, 1), measurement(0, 7, 3),
            measurement(0, 3, 4, "sampled_preserve_blueprint"),
            measurement(0, 7, 6, "sampled_preserve_blueprint"),
            measurement(1, 3, 999), measurement(1, 7, 999)]
    report = experiment.summarize(rows, [], design(), status="INCOMPLETE")
    contrast = report["paired_contrasts"][0]["gain_difference_bb_per_position"]
    assert contrast["positions"] == 1
    assert contrast["mean"] == pytest.approx(3.)
    assert contrast["ci95"] is None


def test_duplicate_measurements_are_rejected():
    row = measurement(0, 3, 1)
    with pytest.raises(ValueError, match="Duplicate"):
        experiment.summarize([row, row], [], design(), status="INCOMPLETE")


class FakeResult:
    def __init__(self, value): self.value = value
    def ready(self): return True
    def get(self): return self.value


class FakeQueue:
    def __init__(self): self.items, self.gaps = [], 0
    def get(self, timeout=None):
        # Empty polls despite AsyncResult.ready simulate feeder delay. The
        # runner must consume through the terminal event, not get_nowait once.
        self.gaps += 1
        if self.gaps % 2:
            raise Empty
        return self.get_nowait()
    def get_nowait(self):
        if not self.items: raise Empty
        return self.items.pop(0)
    def close(self): pass
    def cancel_join_thread(self): pass


class FakeContext:
    def __init__(self, omit=False): self.queue, self.omit = FakeQueue(), omit
    def Queue(self): return self.queue
    def Pool(self, *args, **kwargs): return self
    def apply_async(self, worker, args):
        position_id, plan, deadline = args[0]
        self.queue.items.append(("position", dict(position_id=position_id, status="STARTED")))
        for arm, mode, seed, budget in experiment.expected_keys(plan):
            if self.omit and arm == "blueprint": continue
            row = dict(position_id=position_id, arm=arm, range_mode=mode, seed=seed,
                       budget=budget, completed_budget=True, gain_bb_per_position=0.,
                       nash_conv_bb=.1, solve_seconds=0.)
            self.queue.items.append(("measurement", row))
        final = dict(position_id=position_id, status="COMPLETE")
        self.queue.items.append(("position", final))
        return FakeResult(final)
    def close(self): pass
    def terminate(self): pass
    def join(self): pass


@pytest.mark.parametrize("omit,expected_status", [(False, "COMPLETE"), (True, "INCOMPLETE")])
def test_runner_consumes_ordered_completion_and_requires_all_records(tmp_path, monkeypatch, omit, expected_status):
    checkpoint = tmp_path / "placeholder.pkl"
    checkpoint.write_bytes(b"fakecontext never deserializes this file")
    context = FakeContext(omit)
    monkeypatch.setattr(experiment.mp, "get_context", lambda _: context)
    report = experiment.run_experiment(checkpoint, tmp_path / "results", positions=1,
        seeds=(3,), sampled_budgets=(1,), reference_budgets=(1,), workers=1, max_hours=.01)
    assert report["status"] == expected_status
    assert report["measurements"] == (6 if omit else 7)
    assert not context.queue.items
    saved = json.loads((tmp_path / "results" / "experiment.json").read_text())
    assert saved["workers_stopped"]
    assert saved["status"] == expected_status
    with pytest.raises(FileExistsError):
        experiment.run_experiment(checkpoint, tmp_path / "results")


def test_real_spawned_worker_all_hands_neural_checkpoint_smoke(tmp_path):
    """Exercise loading, native play, range inference, solvers and publication."""
    import pickle
    import torch
    from hunl_escher.checkpointing import CHECKPOINT_TYPE, CHECKPOINT_VERSION, sha256_file
    from hunl_escher.features import HUNLFeatureEncoder, StructuredHUNLMLP
    from hunl_escher.game import load_hunl_game
    torch.set_num_threads(1)
    encoder = HUNLFeatureEncoder()
    model = StructuredHUNLMLP(encoder.policy_layout, [8], 7, branch_width=4)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    checkpoint = tmp_path / "synthetic.pkl"
    checkpoint.write_bytes(pickle.dumps(dict(type=CHECKPOINT_TYPE,
        version=CHECKPOINT_VERSION, game=load_hunl_game().definition(),
        feature_encoder=encoder.metadata(), policy_model=model.checkpoint_metadata(),
        policy_state_dict=model.state_dict())))
    original = sha256_file(checkpoint)
    report = experiment.run_experiment(checkpoint, tmp_path / "results", positions=1,
        seeds=(3,), sampled_budgets=(2,), reference_budgets=(2,), workers=1,
        max_hours=120/3600)
    assert report["status"] == "COMPLETE"
    assert report["measurements"] == 7
    saved = json.loads((tmp_path / "results" / "experiment.json").read_text())
    position_records = json.loads((tmp_path / "results" / "positions.json").read_text())
    assert position_records[0]["metadata"]["private_hands_per_player"] == 1081
    assert saved["workers_stopped"]
    assert sha256_file(checkpoint) == original
