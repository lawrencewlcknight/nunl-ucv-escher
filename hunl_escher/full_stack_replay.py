"""Replay only visible prefixes, under independent frozen policy commitments."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import importlib.util
from pathlib import Path
import signal
import time

import numpy as np

from .combined_search import CombinedSearchConfig, CombinedSearchPolicy
from .full_stack_history import commitment, describe, require
from .full_stack_values import (all_in_values, frozen_vectors, normalize, ranges, strength,
                                PRE_SAMPLES, TILTS)
from .range_dcfr_search import RangeDCFRPolicy
from .modicum import HANDS


@lru_cache(maxsize=1)
def original_engine():
    from .full_stack_cloud import FROZEN, ORIGINAL
    folder = Path(__file__).parent / "_audit_original"
    if not folder.exists():
        folder = folder.parent.parent / "experiments" / "frozen" / ORIGINAL.removeprefix("hunl-p368-")
    for name, digest in FROZEN.items():
        path = folder / name
        require(not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                "Original Combined backend mismatch")
    # Use a private module name so the newer DCFR backend can coexist.
    spec = importlib.util.spec_from_file_location("hunl_escher._original_combined",
                                                  folder / "combined_range_search.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Capture:
    """Native tables remain alive through their exported views after worker shutdown."""

    def _advance_range_search(self, solver, view, blueprint, deadline):
        self.snapshot = solver
        return solver.advance(self.target, deadline=deadline)


class Historical(Capture, CombinedSearchPolicy):
    def _make_range_search(self, street, *args, **kwargs):
        kwargs["batch_size"] = 48 if street == 2 else 1
        return original_engine().CombinedRangeSearch(*args, **kwargs)


class Challenger(Capture, RangeDCFRPolicy):
    pass


def distribution(view, row):
    values = {view.action_menu[i]: float(row.get(i, 0)) for i, legal in enumerate(view.legal_mask) if legal}
    require(min(values.values()) >= 0 and abs(sum(values.values()) - 1) < 1e-6, "Invalid action row")
    return values


def replay_action(agent, view, target):
    """Policy input is one DecisionView. The observed move is deliberately absent."""
    agent.target = target
    agent.snapshot = None
    before = agent.diagnostics()
    start = time.monotonic()
    # Only the dedicated Batch subprocess owns the process-wide alarm.
    # It can terminate a wedged native call even when Python cannot run.
    guard = getattr(agent, "_audit_watchdog", False)
    if guard:
        signal.alarm(75)
    try:
        row = agent.action_probabilities_from_view(view, decision_deadline=start + agent.config.max_decision_seconds)
    finally:
        if guard:
            signal.alarm(0)
    elapsed = time.monotonic() - start
    require(elapsed <= 75, "Replay exceeded decision watchdog")
    after = agent.diagnostics()
    applied = after.get("searched_decisions", 0) > before.get("searched_decisions", 0)
    weight = after.get("late_mixture_sum", 0) - before.get("late_mixture_sum", 0)
    solver, agent.snapshot = agent.snapshot, None
    # All following diagnostics run after commitment and outside the decision clock.
    vectors = frozen_vectors(solver, view) if applied else {}
    diagnostics = dict(probabilities=distribution(view, row), elapsed_seconds=elapsed,
                       rounds=solver.iterations if solver is not None else 0, applied=applied,
                       mixture=float(weight) if applied else 0.,
                       stops=[k for k in after if ("rejected" in k or "stop_" in k)
                                 and after[k] > before.get(k, 0)])
    return diagnostics, vectors


def posterior_summary(weights, board):
    ids = np.argsort(-weights, kind="stable")[:5]
    return dict(effective_holdings=float(1 / (weights @ weights)),
                top_decile_mass=float(weights[strength(board) >= .8].sum()),
                highest_mass=[dict(cards=list(map(int, HANDS[i])), probability=float(weights[i]))
                              for i in ids if weights[i] > 0])


def value_table(agent, vectors, panel):
    agent["action_ev_bb"] = {
        name: {action: float(weights @ vec) for action, vec in vectors.items()}
        for name, weights in panel.items()}
    agent["unvalued_actions"] = sorted(set(agent["probabilities"]) - set(vectors))


def replay_hand(decisions, combined, challenger, seed, *, samples=PRE_SAMPLES):
    """Force the historical public path even if another move was more likely."""
    combined.reset_hand()
    challenger.reset_hand()
    rows = []
    for i, d in enumerate(decisions):
        view = d.view
        a, vectors_a = replay_action(combined, view, d.rounds)
        b, vectors_b = replay_action(challenger, view, challenger.config.late_iterations)
        prior = distribution(view, combined.oracle.probabilities(view))
        action = view.action_menu[d.action]
        if view.street < 2:
            require(prior == a["probabilities"] == b["probabilities"], "Early P368 changed")
        row = dict(index=i, **describe(d), hole=view.hole_cards, board=view.board_cards,
                   native_actions=view.native_actions, public_history=view.public_history, p368=prior,
                   combined=a, range_dcfr=b, recorded=dict(rounds=d.rounds, applied=d.searched,
                   mixture=d.mixture, elapsed_seconds=d.elapsed),
                   matches_recorded_budget=(a["rounds"] == d.rounds and a["applied"] == d.searched
                     and (d.mixture is None or abs(a["mixture"] - d.mixture) < 1e-7)),
                   observed_action_supported=all(p[action] > 0 for p in (prior, a["probabilities"], b["probabilities"])))
        kind = commitment(d)
        if view.street >= 2 or kind:
            state, panel = ranges(combined, view)
            new_state, learned = challenger.beliefs.at(view)
            panel["learned"] = normalize(learned[1-view.actor], view)
            row["range_tv"] = float(np.abs(panel["p368"] - panel["learned"]).sum()/2)
            row["opponent_ranges"] = {key: posterior_summary(w, view.board_cards) for key, w in panel.items()}
            row["learned_updates"] = sum(update[2] > 0 for update in challenger.beliefs.updates)
            row["unsupported_updates"] = len(challenger.beliefs.updates) - row["learned_updates"]
            if kind:
                require(i == len(decisions)-1 and kind != "fold", "Unexpected case termination")
                calls = {}
                if kind != "call":
                    # A separate showdown model for shoves. P368 (or its learned
                    # likelihood correction) predicts the opponent's reply.
                    for name, policy, root in (("p368", combined, state), ("learned", challenger, new_state)):
                        response = root.child(d.action).decision_view()
                        calls[name] = policy.beliefs.likelihood(response, 1)
                    for name in TILTS:
                        calls[name] = calls["p368"]
                row["all_in"] = all_in_values(view, kind == "call", panel, calls, seed, samples=samples)
            for agent, vectors in ((a, vectors_a), (b, vectors_b)):
                value_table(agent, vectors, panel)
                if kind == "call" and vectors:
                    for name, values in agent["action_ev_bb"].items():
                        require(abs(values[action] - row["all_in"]["by_range"][name]["net_bb"]) < 1e-6,
                                "Independent all-in equity and frozen solver disagree")
        rows.append(row)
    return rows


def worker(worker_id, tasks, messages, cpus, checkpoint, model, config):
    from .combined_affinity import apply_cpu_set
    from .full_root_evaluate import _initialize
    from .range_dcfr_followup import load_predictor, search_configuration
    import traceback
    agents = []
    try:
        apply_cpu_set(cpus)
        game, blueprint = _initialize(checkpoint, None)
        original_engine().warmup_compiled()
        agents.append(Historical(game, blueprint, CombinedSearchConfig(**config)))
        agents.append(Challenger(game, blueprint, CombinedSearchConfig(**search_configuration()),
                                 load_predictor(model)))
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        for agent in agents:
            agent._audit_watchdog = True
        messages.put(("ready", worker_id, cpus))
        while True:
            task = tasks.get()
            if task is None:
                return
            key, decisions, seed = task
            messages.put(("case", key, replay_hand(decisions, *agents, seed)))
    except Exception:
        messages.put(("error", worker_id, traceback.format_exc()))
    finally:
        for agent in agents:
            agent.close()
