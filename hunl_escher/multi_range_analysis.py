"""Predeclared stratified comparison. The independent unit is one public prefix."""
from __future__ import annotations

from collections import defaultdict
import math

import numpy as np
from scipy.stats import norm, t

from .multi_range_study import RIVALS, ROLES, stratum


def group(rows):
    result = defaultdict(list)
    seen = set()
    for row in rows:
        key = row["rival"], row["hero"]
        if row["index"] in seen or key != stratum(row["index"]):
            raise ValueError("Duplicate or misallocated observation")
        result[key].append(row)
        seen.add(row["index"])
    return result


def interval(cells, column, complete):
    """Equally weighted products of independent reach rates and conditional means.

    Conservative plug-in (retain the positive product-of-variances term).
    Use minimum stratum degrees of freedom. Sparse extremes can still affect coverage.
    """
    means, components, dfs = [], [], []
    for hits, trials, observations in cells:
        if trials < 2 or len(observations) < 2 or not 0 < hits < trials:
            return None
        p = hits/trials
        x = np.asarray([a[column] for a in observations], dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Non-finite public path")
        m = float(x.mean())
        vp, vx = p*(1-p)/(trials-1), float(x.var(ddof=1)/len(x))
        means.append(p*m)
        components.append(p*p*vx + m*m*vp + vp*vx)
        dfs += [trials-1, len(x)-1]
    mu = float(100*np.mean(means))
    se = 100*math.sqrt(sum(components))/len(cells)
    radius = float(se*t.ppf(.975, min(dfs)))
    lo, hi = mu-radius, mu+radius
    conclusion = "incomplete_or_degenerate"
    if complete and se > 0:
        conclusion = ("above_2" if lo > 2 else "positive" if lo > 0 else
                      "negative" if hi < 0 else "inconclusive")
    return dict(bb_per_100=mu, standard_error_bb100=se, interval=[lo, hi],
                df=min(dfs), exploratory=True, conclusion=conclusion)


def diagnostics(rows, roles=ROLES):
    out = {}
    for role in roles:
        out[role] = {}
        for street in (2, 3):
            data = [d for r in rows for d in r["decisions"] if d["role"] == role and d["street"] == street]
            if not data:
                continue
            selector = [d["selector"] for d in data if d["applied"] and d["selector"] is not None]
            gap = [d["central_river_nashconv_bb"] for d in data if d["central_river_nashconv_bb"] is not None]
            seconds = [d["seconds"] for d in data]
            out[role][str(street)] = dict(decisions=len(data), fallback=sum(not d["applied"] for d in data),
                mean_iterations=float(np.mean([d["iterations"] for d in data])),
                mean_selector=np.mean(selector, axis=0).tolist() if selector else None,
                central_river_nashconv_bb=float(np.mean(gap)) if gap else None,
                seconds=dict(mean=float(np.mean(seconds)), median=float(np.median(seconds)),
                             minimum=min(seconds), maximum=max(seconds), over_60=sum(x>60 for x in seconds)))
    return out


def summarize(rows, survey, target, survey_chunks, *, roles=ROLES, subgroups=("large", "high_disagreement")):
    if (not {r["index"] for r in rows} <= set(range(target))
            or not {r["index"] for r in survey} <= set(range(survey_chunks))):
        raise ValueError("Out-of-plan observation")
    strata, rates = group(rows), group(survey)
    complete = len(rows) == target and len(survey) == survey_chunks
    cells, opponents, breakdown = [], {}, []
    for rival in RIVALS:
        pair = []
        for seat in (0, 1):
            obs, data = strata[rival, seat], rates[rival, seat]
            trials = sum(r["trials"] for r in data)
            hits = sum(r["reached"] for r in data)
            if not 0 <= hits <= trials:
                raise ValueError("Impossible reach counts")
            pair.append((hits, trials, obs))
            breakdown.append(dict(rival=rival, seat=seat, reached=hits, trials=trials,
                 positions=len(obs), conditional_delta_bb=float(np.mean([r["delta_bb"] for r in obs])) if obs else None))
        cells.extend(pair)
        opponents[rival] = interval(pair, "delta_bb", complete)
    result = interval(cells, "delta_bb", complete)
    noisy = {key: interval(cells, key, complete)
             for key in ("sampled_delta_bb", "unadjusted_delta_bb")}
    comparison = dict(diagnostics=noisy)
    if result:
        se = result["standard_error_bb100"]
        for name, info in noisy.items():
            if info and info["standard_error_bb100"]:
                comparison["se_reduction_vs_"+name] = 1-se/info["standard_error_bb100"]
        if complete and se:
            # Scale the independent reach survey proportionally too, rounding
            # up to whole balanced blocks of eight. The screen is excluded.
            z = norm.ppf(.975)+norm.ppf(.8)
            n = max(16, 8*math.ceil(target*(se*z/5)**2/8))
            comparison.update(independent_positions_for_5_bb100=n,
                              projected_reach_deals=n*sum(c[1] for c in cells)//target)
    conditional = {}
    for label in subgroups:
        obs = [r for r in rows if r[label]]
        conditional[label] = dict(positions=len(obs), units="bb per selected turn position",
             mean_delta_bb=float(np.mean([r["delta_bb"] for r in obs])) if obs else None,
             loss_bb_robust_control=np.mean([r["expected_loss_bb"] for r in obs], axis=0).tolist() if obs else None)
    worst = None
    if complete and all(opponents.values()):
        worst = min(opponents, key=lambda key: opponents[key]["bb_per_100"])
    return dict(complete_sample=complete, positions=len(rows), strata=breakdown,
                result=result, by_opponent=opponents, least_favourable_comparison=worst,
                precision=comparison, conditional=conditional, engineering=diagnostics(rows, roles))


def summary(report):
    lines = ["# P368 multi-range search versus general Range/DCFR v2", "",
             report["status"], "", f"Scored {report['positions']} of {report['target']} independent turn positions.",
             "The comparison averages four simulated opponents and both seats. No live Slumbot hands were played."]
    r = report.get("result")
    if r and report["status"] == "COMPLETE":
        lo, hi = r["interval"]
        lines += ["", f"The estimated gain was {r['bb_per_100']:+.2f} bb/100 "
                  f"with an approximate 95% interval of [{lo:+.2f}, {hi:+.2f}].",
                  "The interval includes independent uncertainty in the frequency of reaching the turn.",
                  "", "| Opponent | Gain in bb/100 |", "|---|---:|"]
        for name, info in report["by_opponent"].items():
            lines.append(f"| {name} | {info['bb_per_100']:+.2f} |")
        lines += ["", "The opponent and subgroup results are descriptive. Lower expected losses "
                  "alone do not imply higher expected net winnings."]
        p = report["precision"]
        for key, name in (("sampled_delta_bb", "sampled terminal cards"),
                          ("unadjusted_delta_bb", "integrated cards without action and chance corrections")):
            x = p.get("se_reduction_vs_"+key)
            if x is not None:
                lines.append(f"\nEstimated standard error reduction versus {name} was {x:.1%}.")
        if "independent_positions_for_5_bb100" in p:
            lines.append(f"\nPlanning estimate for +5 bb/100 at 80% power with two-sided 5% alpha "
                         f"is {p['independent_positions_for_5_bb100']:,} new positions with "
                         "a proportionately scaled reach survey. No automatic extension.")
    else:
        lines.append("\nIncomplete or unestimable screen. Time censoring can favour shorter paths.")
    return "\n".join(lines)+"\n"
