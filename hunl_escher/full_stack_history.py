"""Reconcile private Slumbot exports. Only Decision records cross into policy replay."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from .game import DecisionView, STACK_CHIPS
from .remote import reconstruct
from .strategic_features import card_features, CARD_NAMES, CATEGORIES

STREETS = ("preflop", "flop", "turn", "river")


@dataclass(frozen=True)
class Decision:
    view: DecisionView
    action: int
    rounds: int
    searched: bool
    elapsed: float
    mixture: float | None
    off_menu: int
    raises: int


def require(ok, message):
    if not ok:
        raise ValueError(message)


def session(row):
    return row["worker_id"], row.get("session_index", 0), row["session_hand_id"]


def read_rows(path, pin):
    path = Path(path)
    require(not path.is_symlink() and path.stat().st_size == pin["size"] and
            hashlib.sha256(path.read_bytes()).hexdigest() == pin["sha256"],
            f"Historical input mismatch {path.name}")
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def cohort(directory, spec):
    grouped = defaultdict(lambda: defaultdict(list))
    for name, pin in spec["files"].items():
        for row in read_rows(Path(directory) / name, pin):
            grouped[row["ordinal"]][row["event"]].append(row)
    require(len(grouped) == spec["attempts"], "Attempt count changed")
    seen = set()
    for ordinal, events in sorted(grouped.items()):
        key = f"{spec['run']}:{ordinal}"
        require(len(events["request_new_hand"]) == 1, key)
        if not events["hand_result"]:
            require(not events["hand_complete"], key)
            yield key, None, None
            continue
        require(len(events["hand_result"]) == len(events["hand_complete"]) == 1, key)
        end, result = events["hand_complete"][0], events["hand_result"][0]
        require(session(end) not in seen and end["terminal"] and end["provider"] == "slumbot"
                and end["hero"] == result["hero"] and end["hand_id"] == result["hand_id"]
                and end["winnings_chips"] == 100 * result["raw_bb"] == end["winnings_bb"] * 100, key)
        seen.add(session(end))
        require(all(session(x) == session(end) for event, rows in events.items()
                    if event != "request_new_hand" for x in rows), key)
        decisions = reconstruct_decisions(key, events, end, result)
        yield key, result, decisions


def reconstruct_decisions(key, events, end, result):
    hero, hole, board = end["hero"], tuple(end["hole"]), tuple(end["board"])
    history = end["history"]
    require(reconstruct(hero, hole, board, tuple(history)).is_terminal(), key)
    obs, intents = events["observation"], events["action_intent"]
    starts, timings = events["decision_start"], events["decision_result"]
    n = len(intents)
    require(len(obs) == n + 1 and obs[-1]["terminal"] and obs[-1]["history"] == history
            and len(timings) == len(starts) == n == result["decision_timing"]["count"], key)
    require(len(set(x["decision_id"] for x in starts)) == n, key)
    decisions = []
    diagnostics = result["search_diagnostics"]
    # Replay each action from its own prefix. The state holds dummy opponent
    # cards which are never exposed to either policy or used to score a hand.
    raises = off_menu = cursor = 0
    for i, token in enumerate(history):
        if token == "/":
            raises = 0
            continue
        prefix = history[:i]
        visible = board[:(0, 3, 4, 5)[prefix.count("/")]]
        view = reconstruct(hero, hole, visible, tuple(prefix)).decision_view()
        if view.actor == hero:
            o, a, t = obs[cursor], intents[cursor], timings[cursor]
            require(not o["terminal"] and o["hero"] == hero and tuple(o["hole"]) == hole
                    and tuple(o["board"]) == visible and o["history"] == prefix
                    and json.loads(json.dumps(asdict(view))) == a["observation"], key + " observation")
            index = a["menu_index"]
            require(type(index) is int and 0 <= index < len(view.legal_mask)
                    and view.legal_mask[index], key)
            native = view.native_actions[index]
            amount = native - view.contributions[hero] + view.street_contributions[hero] if native >= 2 else None
            action = "b" if amount else ("f" if native == 0 else "c" if view.to_call else "k")
            require((action, amount) == (a["action"], a["street_raise_to"])
                    and token == action + (str(amount) if amount else ""), key + " action")
            require(t["street"] == view.street and t["outcome"] == "returned" and
                    t["decision_id"] == starts[cursor]["decision_id"], key + " timing")
            applied = t.get("search_applied")
            if applied is None:
                count = diagnostics.get(f"street_{view.street}_searched", 0)
                require(count in (0, diagnostics[f"street_{view.street}_decisions"]), key + " ambiguous search")
                applied = bool(count)
            decisions.append(Decision(view, index, int(t["completed_solver_iterations"]), applied,
                                      t["elapsed_seconds"], t.get("deployed_search_mixture"), off_menu, raises))
            cursor += 1
        elif token.startswith("b"):
            native = int(token[1:]) + view.contributions[view.actor] - view.street_contributions[view.actor]
            off_menu += int(native not in view.native_actions)
        raises += int(token.startswith("b"))
    require(cursor == n and sum(d.rounds for d in decisions) ==
            result["decision_timing"]["completed_solver_iterations"], key + " counts")
    for s in range(4):
        require(sum(d.searched for d in decisions if d.view.street == s)
                == diagnostics.get(f"street_{s}_searched", 0), key + " search count")
    return tuple(decisions)


def commitment(d):
    v = d.view
    if not v.stacks[1-v.actor]:
        return "call" if v.native_actions[d.action] == 1 else "fold"
    if v.native_actions[d.action] == STACK_CHIPS:
        return "rejam" if d.raises else "open_jam"
    return None


def describe(d):
    v = d.view
    features = dict(zip(CARD_NAMES, map(float, card_features(v.hole_cards, v.board_cards))))
    category = next((k for k in CATEGORIES if features["made_" + k]), "preflop")
    return dict(street=STREETS[v.street], actor=v.actor, action=v.action_menu[d.action],
                pot_bb=v.pot / 100, invested_bb=v.contributions[v.actor] / 100,
                to_call_bb=v.to_call / 100, price=v.to_call / (v.pot + v.to_call),
                stack_to_pot=v.stacks[v.actor] / v.pot, raises_on_street=d.raises,
                off_menu_before=d.off_menu, category=category,
                next_straight_or_flush=features["next_either_completion"],
                current_share_vs_uniform=features["current_pot_share"] if v.street else None,
                preflop_equity=features["preflop_equity"] if not v.street else None,
                unbeatable_now=bool(features["currently_unbeatable"]) if v.street else None)


def opportunity(key, d, bb):
    kind = commitment(d)
    row = dict(hand=key, kind=kind, **describe(d), raw_bb=bb)
    facing = kind in ("call", "fold")
    # A called equal-stack shove always settles at +/-200 or a chop.
    called = not facing and bb in (-200, 0, 200)
    if not facing and not called:
        require(bb == d.view.contributions[1-d.view.actor]/100, key + " fold to jam")
    if kind == "fold":
        require(bb == -row["invested_bb"], key + " fold")
    row.update(facing_jam=facing, called=called if not facing else None,
               jam_increment_to_pot=(d.view.to_call / (d.view.pot - d.view.to_call) if facing
                                     else (STACK_CHIPS - max(d.view.contributions)) / d.view.pot),
               result="fold" if kind == "fold" else "opponent_fold" if not facing and not called
               else "win" if bb > 0 else "loss" if bb < 0 else "split",
               realised_vs_fold_bb=bb + row["invested_bb"] if d.view.to_call else None)
    return row


def census(directory, manifest):
    facts, blind, opportunities, unresolved = {}, {}, [], []
    counts = Counter()
    for spec in manifest["cohorts"]:
        hands = money = 0
        for key, result, decisions in cohort(Path(directory)/spec["run"], spec):
            if result is None:
                unresolved.append(key)
                continue
            bb = result["raw_bb"]
            hands += 1
            money += bb
            counts["decisions"] += len(decisions)
            counts["late"] += sum(d.view.street >= 2 for d in decisions)
            counts["searched"] += sum(d.searched for d in decisions)
            off = bool(result["search_diagnostics"].get("opponent_off_menu_likelihood_events", 0))
            counts["searched_hands"] += int(any(d.searched for d in decisions))
            counts["off_menu_hands"] += int(off)
            jams = [d for d in decisions if commitment(d)]
            if jams:
                require(len(jams) == 1 and jams[0] == decisions[-1], key)
                opportunities.append(opportunity(key, jams[0], bb))
            if abs(bb) == 200:
                require(jams and opportunities[-1]["result"] in ("win", "loss"), key)
                facts[key] = dict(opportunities[-1], off_menu_update=off)
                blind[key] = decisions
        require((hands, money) == (spec["hands"], spec["bb"]), spec["run"])
        counts["hands"] += hands
        counts["raw_bb"] += money
    dist = Counter(d.view.street for ds in blind.values() for d in ds)
    require((counts["hands"], counts["raw_bb"], len(unresolved), len(facts),
             sum(v["raw_bb"] > 0 for v in facts.values()), [dist[i] for i in range(4)]) ==
            (16000, -3886, 8, 129, 52, [237, 165, 113, 70]), "Historical cohort did not reconcile")
    require((counts["decisions"], counts["searched"], counts["late"], len(opportunities),
             sum(x["kind"] == "call" for x in opportunities),
             sum(x["off_menu_update"] for x in facts.values())) ==
            (34596, 8771, 8773, 378, 69, 33), "Opportunity or timing totals changed")
    return dict(counts=counts, unresolved=unresolved, facts=facts,
                opportunities=opportunities), blind
