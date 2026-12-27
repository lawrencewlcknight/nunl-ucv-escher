"""Bounded P368 continual river re-solving study. No live service or training."""
from __future__ import annotations

from . import multi_range_cloud as shared

RUN = "hunl-p368-continual-dcfr-20261227"
TARGET = 192
TASK_SECONDS = shared.TASK_SECONDS
ANALYTICS = shared.ANALYTICS


def design():
    common = shared.design()
    for name in ("scenarios", "risk", "high_disagreement_tv"):
        del common[name]
    return dict(common, experiment="hunl_p368_continual_dcfr", candidate="continual",
                positions=TARGET, seed=36852901, river_samples=2,
                turn="One shared general v2 turn, DCFR 1.5/0/2 with 48-card sweeps",
                river="v2 CFR+ versus warm-started CFR+ with an opponent opt-out for each holding",
                unmatched="Unmodified general v2", protection=.50, warm_start_bb=1.,
                opt_out="Inherited opponent best response under committed hero reach with blockers",
                protection_prior="Uniform over compatible opponent hands before applying hero blockers",
                sampling="Two blocker-weighted draws half a CDF apart per live river",
                primary="continual minus general v2 in bb/100 dealt, equal opponent and seat weights",
                inference="Average within each turn, independent reach survey, stratified 95% t interval",
                followup_gain_bb100=2, positions_per_opponent=48)


def worker(*args):
    shared._worker(*args, continual=True)


if __name__ == "__main__":
    shared.main(continual=True)
