"""Keep observed accounting and conditional model estimates separate."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .parallel_search_cloud import write_json
from .full_stack_history import STREETS, require


def account(rows):
    calls = [x for x in rows if x["kind"] == "call"]
    shoves = [x for x in rows if not x["facing_jam"]]
    return dict(hands=len(rows), net_bb=sum(x["raw_bb"] for x in rows),
                outcomes=dict(Counter(x["result"] for x in rows)),
                calls=len(calls), folds=sum(x["kind"] == "fold" for x in rows),
                call_realised_vs_fold_bb=sum(x["realised_vs_fold_bb"] for x in calls),
                shoves=len(shoves), called=sum(x["called"] for x in shoves),
                opponent_fold_rate=sum(not x["called"] for x in shoves)/len(shoves) if shoves else None,
                shoves_called_bb=sum(x["raw_bb"] for x in shoves if x["called"]),
                shoves_uncalled_bb=sum(x["raw_bb"] for x in shoves if not x["called"]))


def observed(data):
    counts, facts, opportunities = data["counts"], data["facts"], data["opportunities"]
    groups = defaultdict(list)
    for x in opportunities:
        price = x["price"]
        pot = x["pot_bb"]
        ratio = x["jam_increment_to_pot"]
        for dimension, label in (
                ("street", x["street"]), ("kind", x["kind"]), ("seat", x["actor"]),
                ("street_kind", x["street"] + "/" + x["kind"]),
                ("off_menu", bool(x["off_menu_before"])), ("strength", x["category"]),
                ("previous_raises", min(3, x["raises_on_street"])),
                ("pot_bb", "<50" if pot < 50 else "50-199" if pot < 200 else "200+"),
                ("jam_size", "<half" if ratio < .5 else "half_to_pot" if ratio <= 1 else "overpot"),
                ("draw", bool(x["next_straight_or_flush"])),
                ("price", "free" if not price else "<25%" if price < .25 else
                 "25-35%" if price < .35 else "35%+")):
            groups[f"{dimension}/{label}"].append(x)
    stack = sum(x["raw_bb"] for x in facts.values())
    total = counts["hands"]
    # One row per hand, including a zero difference on every non-call.
    gains = [x["realised_vs_fold_bb"] for x in opportunities if x["kind"] == "call"]
    bootstrap = np.random.default_rng(368129).multinomial(
        total, [1/total]*len(gains) + [1-len(gains)/total], size=10000)[:, :-1] @ np.asarray(gains)
    return dict(**counts, full_stacks=len(facts), full_stack_bb=stack, remaining_bb=counts["raw_bb"]-stack,
                wins=sum(x["raw_bb"] > 0 for x in facts.values()),
                unresolved_hands=data["unresolved"], all_opportunities=account(opportunities),
                call_realised_vs_fold_bb100=100*sum(gains)/total,
                call_vs_fold_hand_bootstrap_95_bb100=(100*np.quantile(bootstrap, [.025, .975])/total).tolist(),
                full_stack_off_menu_updates=sum(x["off_menu_update"] for x in facts.values()),
                by_last_decision={s: account([x for x in facts.values() if x["street"] == s]) for s in STREETS},
                strata={k: account(v) for k, v in sorted(groups.items())})


def robust_alternative(row):
    """Maximise the worst improvement of a single common alternative.

    A sensitivity screen conditional on the actual move. Never optimise
    separately against each possible private hand or select using the outcome.
    """
    move = row["action"]
    if not row["observed_action_supported"]:
        return None
    profiles = []
    if row["street"] in ("turn", "river"):
        if not row["matches_recorded_budget"] or not all(row[k]["applied"] for k in ("combined", "range_dcfr")):
            return None
        for arm in ("combined", "range_dcfr"):
            profiles.extend(row[arm]["action_ev_bb"].values())
    # Include a direct all-in valuation for facing jams and re-jams. There is
    # no observed check counterfactual when an open shove was available.
    if "all_in" in row and row["to_call_bb"]:
        rights = list(row["all_in"]["by_range"].values())
        if not profiles:
            profiles = [{"fold": -row["invested_bb"], move: r["net_bb"] + 1.96*r["mc_se_bb"]}
                        for r in rights]
    if not profiles or any(move not in table for table in profiles):
        return None
    legal = set(row["p368"])
    options = sorted(legal.intersection(*(set(table) for table in profiles)) - {move})
    if not options:
        return None
    def margins(alt):
        values = [p[alt] - p[move] for p in profiles]
        if alt == "fold" and "all_in" in row:
            values.extend(-r["vs_fold_bb"] - 1.96*r["mc_se_bb"]
                          for r in row["all_in"]["by_range"].values())
        return values
    target = max(options, key=lambda alt: min(margins(alt)))
    gaps = margins(target)
    return dict(index=row["index"], street=row["street"], move=move, alternative=target,
                minimum_bb=min(gaps), maximum_bb=max(gaps), positive_all_models=min(gaps) > 1e-6)


def switch_bounds(row):
    """Value of changing only the root mix, with omitted actions bounded by stack size."""
    if row["street"] not in ("turn", "river") or not row["observed_action_supported"]:
        return None
    control, candidate = row["combined"], row["range_dcfr"]
    if not (control["applied"] and candidate["applied"]):
        return None
    p, q = control["probabilities"], candidate["probabilities"]
    diff = {a: q[a] - p[a] for a in p}
    lower, upper = [], []
    for profile in (control, candidate):
        for values in profile["action_ev_bb"].values():
            identified = sum(diff[a] * ev for a, ev in values.items())
            # Both arms use the same continuation here. Only the probability
            # difference on each unvalued action contributes uncertainty.
            uncertainty = 200 * sum(abs(diff[a]) for a in diff if a not in values)
            lower.append(identified - uncertainty)
            upper.append(identified + uncertainty)
    return dict(low_bb=min(lower), high_bb=max(upper),
                direction="range_dcfr" if min(lower) > 1e-6 else
                          "combined" if max(upper) < -1e-6 else "unresolved")


def review(rows):
    alternatives = []
    reliable = True
    for row in rows:
        reliable &= row["observed_action_supported"] and row["matches_recorded_budget"]
        if reliable:
            option = robust_alternative(row)
            if option is not None:
                alternatives.append(option)
    final = rows[-1]
    terminal = final["all_in"]["by_range"]
    margins = [x["vs_fold_bb"] for x in terminal.values() if x["vs_fold_bb"] is not None]
    decision = (None if not margins else "positive" if min(margins) > 0 else
                "negative" if max(margins) < 0 else "range_sensitive")
    move = final["action"]
    return dict(screened_decisions=len(alternatives), path_supported=reliable,
                best_review=max(alternatives, key=lambda x: x["minimum_bb"], default=None),
                comparisons=alternatives,
                final_switch_bounds=switch_bounds(final) if reliable else None,
                final_vs_fold_sign=decision, final_action=move,
                p368_probability=final["p368"][move],
                combined_probability=final["combined"]["probabilities"][move],
                range_dcfr_probability=final["range_dcfr"]["probabilities"][move],
                all_in=final["all_in"])


def comparisons(rows):
    result = dict(decisions=len(rows))
    for s in ("turn", "river"):
        late = [r for r in rows if r["street"] == s]
        if not late:
            continue
        def mean(fn):
            return float(np.mean([fn(r) for r in late]))
        values = dict(decisions=len(late), matched=sum(r["matches_recorded_budget"] for r in late),
                      mean_range_tv=mean(lambda r: r["range_tv"]),
                      mean_policy_tv=mean(lambda r: .5*sum(abs(r["combined"]["probabilities"][a] -
                          r["range_dcfr"]["probabilities"][a]) for a in r["p368"])),
                      off_menu=sum(bool(r["off_menu_before"]) for r in late),
                      recorded_rounds=mean(lambda r: r["recorded"]["rounds"]))
        for arm in ("combined", "range_dcfr"):
            values[arm] = dict(applied=sum(r[arm]["applied"] for r in late),
                mean_rounds=mean(lambda r: r[arm]["rounds"]),
                mean_seconds=mean(lambda r: r[arm]["elapsed_seconds"]),
                mean_mixture=mean(lambda r: r[arm]["mixture"]),
                observed_move_unvalued=sum(r["action"] in r[arm]["unvalued_actions"] for r in late))
        result[s] = values
    return result


def markdown(report):
    obs, cases = report["observed"], report["replayed_cases"]
    opp = obs["all_opportunities"]
    lines = ["# P368 Combined against Slumbot", "",
             f"Replay status **{report['status']}**. Reviewed {cases} of {obs['full_stacks']} full-stack hands.",
             "", "## Observed outcomes", "",
             f"The {obs['hands']:,} settled hands returned {obs['raw_bb']:+,.1f} bb. "
             f"Full stacks contributed {obs['full_stack_bb']:+,.1f} bb and remaining hands "
             f"{obs['remaining_bb']:+,.1f} bb. Eight unresolved attempts were excluded.", "",
             "| Last decision | Won | Lost | Net bb |", "|---|---:|---:|---:|"]
    for name, row in obs["by_last_decision"].items():
        lines.append(f"| {name} | {row['outcomes'].get('win', 0)} | {row['outcomes'].get('loss', 0)} | {row['net_bb']:+,.1f} |")
    lines += ["", "## All settled all-in opportunities", "",
              f"Our agent called {opp['calls']} times and folded {opp['folds']} times against shoves. "
              f"The hands in which we called returned {obs['strata']['kind/call']['net_bb']:+,.1f} bb. "
              f"The calls returned {opp['call_realised_vs_fold_bb']:+,.1f} bb relative to folding "
              "at those same decisions, including splits. The cards behind folds are unknown.", "",
              f"Slumbot called {opp['called']} of our {opp['shoves']} shoves. "
              f"Called shoves returned {opp['shoves_called_bb']:+,.1f} bb and uncalled shoves "
              f"{opp['shoves_uncalled_bb']:+,.1f} bb over the whole hand. "
              "These totals do not establish the value of checking or betting less.", ""]
    if cases:
        lines += ["## Conditional replay", "",
                  f"Of {report['screened_hands']} hands with comparable alternatives, "
                  f"{report['flagged_hands']} had a common alternative with a positive margin in every "
                  "evaluated model. Each hand contributes at most one review flag.", "",
                  "| Street | Decisions | Matched historical budget | Combined applied | Range/DCFR applied |",
                  "|---|---:|---:|---:|---:|"]
        for s in ("turn", "river"):
            row = report["comparisons"].get(s)
            if row:
                lines.append(f"| {s} | {row['decisions']} | {row['matched']} | {row['combined']['applied']} | {row['range_dcfr']['applied']} |")
        directions = report["final_switch_directions"]
        lines += ["", "Changing only the final decision probabilities favoured Range/DCFR in "
                  f"{directions.get('range_dcfr', 0)} cases and Combined in {directions.get('combined', 0)}. "
                  f"The comparison was unresolved in {directions.get('unresolved', 0)} cases. "
                  f"{directions.get('not_compared', 0)} lacked a matched late decision.", "",
                  "Original probabilities were not logged. Replay forces historical actions and compares "
                  "frozen local continuations under modelled opponent ranges. Review margins are conditional "
                  "on selected hands and sampled moves. They cannot predict a new win rate against Slumbot.", ""]
    return "\n".join(lines)


def write_analysis(output, data, completed, status):
    output = Path(output)
    facts = data["facts"]
    if status == "COMPLETE":
        require(set(completed) == set(facts) and sum(map(len, completed.values())) == 585,
                "Incomplete replay")
    cases, decisions = [], []
    for key, case in facts.items():
        rows = completed.get(key)
        cases.append(dict(case, replay=review(rows) if rows else None))
        if rows:
            decisions.extend(dict(hand=key, **r) for r in rows)
    def margin(c):
        return ((c["replay"] or {}).get("best_review") or {}).get("minimum_bb", 0.)
    cases.sort(key=margin, reverse=True)
    flagged = [c for c in cases if margin(c) > 1e-6]
    screens = Counter(c["replay"]["final_vs_fold_sign"] or "no_fold_available"
                      for c in cases if c["replay"])
    directions = Counter((c["replay"]["final_switch_bounds"] or {}).get("direction", "not_compared")
                         for c in cases if c["replay"])
    report = dict(status=status, final_vs_fold_sign=dict(screens), final_switch_directions=dict(directions),
                  screened_hands=sum(bool(c["replay"] and c["replay"]["screened_decisions"]) for c in cases),
                  observed=observed(data), replayed_cases=len(completed),
                  comparisons=comparisons(decisions), flagged_hands=len(flagged),
                  review_margin_bb=sum(margin(c) for c in flagged),
                  review_margin_per_100_historical_hands=100*sum(margin(c) for c in flagged)/data["counts"]["hands"],
                  interpretation="One conditional screen per hand. Margins are not an estimate of attainable uplift.",
                  unreviewed=[c["hand"] for c in cases if not c["replay"]])
    for name, rows in (("opportunities", data["opportunities"]), ("cases", cases), ("decisions", decisions)):
        with (output/(name+".jsonl")).open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False)+"\n")
    write_json(output/"report.json", report)
    (output/"summary.md").write_text(markdown(report))
    return report
