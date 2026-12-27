"""Frozen preflop strategy deployment and duplicate evaluation against Range/DCFR v1."""
from __future__ import annotations

from collections import Counter
import csv
from dataclasses import replace
import math
import time

import numpy as np

from .evaluation_stats import estimate
from .game import STACK_CHIPS
from .modicum import HAND_INDEX, native_from_code
from .offline_continuation import snapshot
from .offline_preflop import N, RANKS, SEED, class_name
from .range_dcfr_evaluate import CONFIG
from .range_dcfr_search import RangeDCFRPolicy
from .throughput_search_evaluate import _diagnostics, duplicate_group

ARMS = ("offline", "v1")


class OfflinePolicy(RangeDCFRPolicy):
    def __init__(self, game, blueprint, config, predictor, tree, profile):
        self.tree, self.profile = tree, profile
        super().__init__(game, blueprint, config, predictor)

    def lookup(self, view):
        path = tuple(native_from_code(c) for c in view.public_history if c)
        if path in self.tree.lookup:
            slot = self.tree.lookup[path]
            if self.tree.actors[slot] != view.actor:
                raise ValueError("Wrong seat for preflop table")
            table, mode = self.profile[slot], "exact"
        elif len(path) == 1 and 200 < path[0] < 500:
            # Interpolate only between adjacent non-jam opens, by menu slot.
            a, b = (200, 300) if path[0] < 300 else (300, 500)
            w = math.log(path[0]/a)/math.log(b/a)
            table = ((1-w)*self.profile[self.tree.lookup[(a,)]]
                     + w*self.profile[self.tree.lookup[(b,)]])
            mode = "interpolated"
        else:
            return None, "fallback"
        if np.any(table[:, ~np.asarray(view.legal_mask, dtype=bool)]):
            return None, "fallback"
        return table, mode

    def action_probabilities_from_view(self, view, *, decision_deadline=None):
        if view.street:
            return super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
        start = time.monotonic()
        if view.actor != view.player or (decision_deadline is not None and not math.isfinite(decision_deadline)):
            raise ValueError("Invalid preflop observation or deadline")
        hand = tuple(sorted(view.hole_cards))
        if self.hero is not None and (self.hero != view.actor or self.hand != hand or
                view.public_history[:len(self.last_history)] != self.last_history):
            self.reset_hand()
        table, mode = self.lookup(view)
        self._stats["offline_"+mode] += 1
        if table is None:
            return super().action_probabilities_from_view(view, decision_deadline=decision_deadline)
        self.hero, self.hand = view.actor, hand
        self.beliefs.observe(view)
        rows = snapshot(table)
        chosen = rows[HAND_INDEX[hand]]
        self.beliefs.commit_rows(view, rows, chosen)
        self.last_rows, self.last_history = rows, view.public_history
        self._stats["street_0_decisions"] += 1
        self._stats["decisions"] += 1
        self._stats["decision_seconds"] += time.monotonic()-start
        return chosen


class _Trace:
    """Trace public actions on the evaluator's actual state only, never on legality probes."""
    def __init__(self, game):
        self.game = game
        self.legs = []

    def max_game_length(self):
        return self.game.max_game_length()

    def new_initial_state(self):
        actions = []
        self.legs.append(actions)
        state = self.game.new_initial_state()

        class DealtState:
            def __getattr__(self, name):
                return getattr(state, name)

            def apply_native_action(self, action):
                view = state.decision_view()
                state.apply_native_action(action)
                actions.append([int(view.street), int(view.actor), int(action)])

        return DealtState()


def match(game, blueprint, v1, tree, profile, index, deadline, config=CONFIG):
    trace = _Trace(game)

    def factory(name, _trace, blueprint, settings, seed):
        settings = replace(settings, seed=seed)
        return (OfflinePolicy(game, blueprint, settings, v1, tree, profile) if name == "offline"
                else RangeDCFRPolicy(game, blueprint, settings, v1))

    row = duplicate_group(trace, blueprint, dict.fromkeys(ARMS, config), seed=SEED+1,
                          phase="main", group_id=index, deadline=deadline, arms=ARMS, factory=factory)
    row["public_actions"] = trace.legs
    return row


def summarize_match(rows, target):
    ids = [r["group_id"] for r in rows]
    if len(set(ids)) != len(ids) or not set(ids).issubset(range(target)):
        raise ValueError("Invalid duplicate group IDs")
    pairs = [r for r in rows if r["complete"]]
    by_seat = [[], []]
    events = {a: {} for a in ARMS}
    streets = Counter()
    coverage = Counter()
    for r in pairs:
        if (r.get("error") or sorted(r["offline_seats"]) != [0, 1] or len(r["legs_bb"]) != 2
                or r["phase"] != "main" or len(r["public_actions"]) != 2
                or not np.isfinite(r["legs_bb"]).all()):
            raise ValueError("Expected one complete seat swap per deal")
        for key in ("exact", "interpolated", "fallback"):
            coverage[key] += r["diagnostics"]["offline"].get("offline_"+key, 0)
        for seat, bb, actions in zip(r["offline_seats"], r["legs_bb"], r["public_actions"]):
            by_seat[seat].append(bb)
            streets.update(str(s) for s in {a[0] for a in actions})
            raises = 0
            for i, (street, actor, native) in enumerate(actions):
                if street:
                    break
                label = ("open" if not i else "vs_limp" if not raises else
                         "vs_open_"+str(actions[i-1][2]) if raises == 1 and i == 1
                         else "vs_raise_"+str(raises))
                freq = events[ARMS[int(actor != seat)]].setdefault(label, Counter())
                freq["opportunities"] += 1
                freq["fold" if native == 0 else "check_call" if native == 1 else
                     "jam" if native == STACK_CHIPS else "raise"] += 1
                raises += int(native > 1)
    gains = [sum(r["legs_bb"])/2 for r in pairs]
    result = estimate(gains, complete=len(gains) == target) if len(gains) >= 2 else None
    if result:
        result["confirmatory"] = False
    return dict(completed_pairs=len(pairs), completed_hands=2*len(pairs),
                unscored_pairs=target-len(pairs), partial_pairs=len(rows)-len(pairs),
                candidate_total_bb=2*sum(gains), result=result, preflop_actions=events,
                hands_with_decisions_by_street=streets, table_coverage=coverage,
                candidate_bb_per_100_by_seat={str(i): 100*sum(v)/len(v)
                                              for i, v in enumerate(by_seat) if v},
                diagnostics=_diagnostics(pairs, arms=ARMS, diagnostic_prefixes=dict.fromkeys(ARMS, "parallel"))
                if pairs else {})


def export_strategy(output, values, profile, original):
    """Reach-conditional action values in the fitted restricted game, not live returns."""
    tree = values.tree
    reach, _, q = values.walk(profile)
    labels = [class_name(i) for i in range(N)]
    with (output/"strategy.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["path_chips", "seat", "holding", "action_chips", "in_tree",
                         "p368", "offline", "estimated_ev_bb"])
        for j, idx in enumerate(tree.decision):
            node = tree.nodes[idx]
            mass = tree.joint @ reach[idx, 1-node.actor]
            for h, name in enumerate(labels):
                for a, amount in enumerate(node.view.native_actions):
                    if amount is None:
                        continue
                    ev = q[j, h, a]/mass[h] if tree.mask[j, a] and mass[h] > 0 else None
                    writer.writerow([" ".join(map(str, node.path)), node.actor, name, amount,
                                     int(tree.mask[j, a]), original[j, h, a], profile[j, h, a], ev])
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 1090" width="1140">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" fill="#16384b">',
           '<text x="28" y="32" font-size="18">Preflop actions   ·   Fold (red)   /   Call (gold)   /   Raise incl. all-in (teal)   ·   Bars show probabilities</text>']
    for k, (path, title) in enumerate((((), "Button opening"), ((200,), "Big blind facing 2 bb"))):
        for col, (policy, name) in enumerate(((original, "P368"), (profile, "Offline DCFR"))):
            x0, y0 = 26+col*565, 86+516*k
            svg.append(f'<text x="{x0}" y="{y0-14}" font-size="17">{title} · {name}</text>')
            for i, hi in enumerate(RANKS[::-1]):
                for j, lo in enumerate(RANKS[::-1]):
                    hand = hi+lo if i == j else hi+lo+"s" if i < j else lo+hi+"o"
                    row = policy[tree.lookup[path], labels.index(hand)]
                    x, y = x0+41*j, y0+36*i
                    svg.append(f'<text x="{x+4}" y="{y+15}" font-size="13">{hand}</text>')
                    for p, fill in zip((row[0], row[1], row[2:].sum()), ("#c95b50", "#e4b445", "#117d73")):
                        svg.append(f'<rect x="{x}" y="{y+19}" width="{38*p}" height="10" fill="{fill}"/>')
                        x += 38*p
    (output/"strategy.svg").write_text("\n".join(svg+["</g></svg>"])+"\n")
