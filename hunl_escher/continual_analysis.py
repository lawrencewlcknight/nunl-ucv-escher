"""Paired estimates clustered at turn entry. No selection by eligibility or gain."""
from __future__ import annotations

import math
import numpy as np
from scipy.stats import norm

from . import multi_range_analysis as shared
from .continual_study import ROLES, aggregate

METRICS = ("inherited_br_bb", "resolved_br_bb", "positive_concession_bb",
           "net_concession_bb", "deployed_tv", "forecast_mass", "mean_opt_out")


def summarize(rows, survey, target, survey_chunks):
    clusters, legs, decisions = [], [], []
    for r in rows:
        rivers = r["rivers"]
        if not rivers:
            if any(abs(r[k]) > 1e-8 for k in ("delta_bb", "unadjusted_delta_bb", "sampled_delta_bb")):
                raise ValueError("Nonzero effect before the river")
        else:
            if (len(rivers) != 2 or len({s["card"] for s in rivers}) != 2 or
                    any(s["card"] in r["board"] or not 0 <= s["card"] < 52 for s in rivers)):
                raise ValueError("Incomplete or invalid river pair")
            for k, val in aggregate(rivers).items():
                if not np.allclose(val, r[k], rtol=0., atol=1e-10):
                    raise ValueError("River cluster estimate mismatch")
        observations = [d for s in rivers for d in s["decisions"]]
        decisions.extend(observations)
        clusters.append(dict(r, decisions=r["decisions"]+observations))
        legs.extend(rivers)
    report = shared.summarize(clusters, survey, target, survey_chunks, roles=ROLES,
                              subgroups=("large", "large_river"))
    for group in report["conditional"].values():
        group["loss_bb_continual_control"] = group.pop("loss_bb_robust_control")
    matched = [d for d in decisions if d["role"] == "continual" and d.get("matched")]
    deployed = [d for d in matched if d.get("protected") and d["applied"]]
    eligible = sum(d["role"] in ("continual", "shared") for d in decisions)
    report["coverage"] = dict(turns_to_river=len(legs)//2, river_draws=len(legs),
        saved_turns=sum(bool(r["inherited_sweeps"]) for r in rows), candidate_decisions=eligible,
        matched_decisions=len(matched), protected_played=len(deployed),
        protected_fraction=len(deployed)/eligible if eligible else None,
        shared_v2_decisions=sum(d["role"] == "shared" for d in decisions),
        audit_timeouts=sum(d.get("audit_timeout", False) for d in decisions))
    report["consistency"] = {}
    for role in ROLES[:2]:
        accepted = [d for d in decisions if d["role"] == role and d["applied"] and "resolved_br_bb" in d]
        report["consistency"][role] = {"audited": len(accepted)}
        for metric in METRICS:
            data = [d[metric] for d in accepted if metric in d]
            if data:
                report["consistency"][role][metric] = float(np.mean(data))
    result = report["result"]
    if result and report["complete_sample"]:
        se = result["standard_error_bb100"]
        if not deployed or se < 1e-10:
            result["conclusion"] = "no_deployment_or_degenerate"
            report["precision"].pop("independent_positions_for_5_bb100", None)
            report["precision"].pop("projected_reach_deals", None)
        else:
            mde = (norm.ppf(.975)+norm.ppf(.8))*se
            n = max(16, 8*math.ceil(target*(mde/2)**2/8))
            report["precision"].update(detectable_bb100_80pct=float(mde),
                independent_positions_for_2_bb100=n,
                projected_reach_deals_for_2_bb100=math.ceil(n*sum(r["trials"] for r in survey)/target))
    return report


def summary(report):
    cov = report["coverage"]
    lines = ["# P368 continual river re-solving versus general Range/DCFR v2", "",
             report["status"], "", f"Completed {report['positions']} of {report['target']} independent turns. "
             f"{cov['turns_to_river']} reached a live river and generated {cov['river_draws']} paired draws.",
             f"Deployed protection on {cov['protected_played']} of {cov['candidate_decisions']} candidate "
             f"river decisions. {cov['matched_decisions']} matched a turn forecast.",
             "The four simulated opponents and two seats have equal weight. No live Slumbot hands were played."]
    result = report.get("result")
    if report["status"] != "COMPLETE" or not report["complete_sample"] or not result:
        lines += ["", "Incomplete or unestimable sample. No conclusion about playing strength."]
    elif result["conclusion"] == "no_deployment_or_degenerate":
        lines += ["", "Insufficient variation or no protected decisions. No conclusion about playing strength."]
    else:
        low, high = result["interval"]
        lines += ["", f"Estimated gain was {result['bb_per_100']:+.2f} bb/100 dealt "
                  f"with an approximate 95% interval of [{low:+.2f}, {high:+.2f}].",
                  "The interval uses whole turns and includes independent turn reach uncertainty.",
                  {"positive": "The lower endpoint exceeds zero.",
                   "above_2": "The lower endpoint exceeds the materiality threshold of +2 bb/100.",
                   "negative": "The upper endpoint is below zero.",
                   "inconclusive": "The interval includes zero. A gain remains unconfirmed."}[result["conclusion"]],
                  "", "| Opponent | Gain in bb/100 |", "|---|---:|"]
        for name, info in report["by_opponent"].items():
            lines.append(f"| {name} | {info['bb_per_100']:+.2f} |")
        p = report["precision"]
        lines += ["", f"Estimated sensitivity at 80% power is {p['detectable_bb100_80pct']:.2f} bb/100. "
                  f"A separate test targeting +2 bb/100 would need roughly "
                  f"{p['independent_positions_for_2_bb100']:,} turns at similar variance.",
                  "No follow-up launches automatically."]
    for role, audit in report["consistency"].items():
        if audit["audited"]:
            lines += ["", f"{role.title()} averaged {audit['positive_concession_bb']:.5f} bb in positive "
                      f"opponent best-response increases per audited decision ({audit['audited']:,} decisions)."]
    lines += ["", "Best-response diagnostics use unmixed policies in the restricted tree. "
              "They are descriptive and do not certify full-game safety."]
    return "\n".join(lines)+"\n"
