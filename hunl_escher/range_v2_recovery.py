"""Immutable inputs for recovering the unfinished v2 duplicate match only."""
from __future__ import annotations

import hashlib
import json
import math
import shutil

from . import range_dcfr_followup as cfg, range_v2_cloud as v2
from .parallel_search_cloud import storage

RUN = v2.RUN + "-r2"
# IDs 8 and 16 were in flight. Worker completion order is not deal order.
RETAINED = (*range(8), *range(9, 16))
MISSING = tuple(i for i in range(v2.PAIRS) if i not in RETAINED)
ORIGINAL_PLAN = "7ed2ef2d6bbf69fabc75195328ce298c82165d39ffee43371c9f32ffa33eabdc"
ORIGINAL_SOURCE = "529cdb1786b01af5a6879fa8c4f8b341dd169217ca98d5f2a1bad39c9db1f93a"

# Relative to the failed job. GCS copies use the generation, then the VM
# checks byte count and digest before parsing any records or loading weights.
FILES = {
    "launch.json": ("1798388527666311", 10715,
        "3b6df3638de8beac3ab709e769151ea63c5623da1180ea166b52618cb4cd675c"),
    "report.json": ("1798442405418068", 12270,
        "44ae0c4acf1ae06aa354b734fe4ce4a038f21e5091d26b5f4a033b33afe754e4"),
    "cloud_status.json": ("1798442412943826", 161,
        "cbe2390f4581846dcfc5f950b57d771895db7c1b134670169f8b170c1652672e"),
    "main.jsonl": ("1798442405432033", 31590,
        "5022c54c755b774aa8f55b35b90adeb8afd129bc6d8e3fc634fe60ab288a4712"),
    "validation.json": ("1798435473643963", 5110,
        "def535ff8e8f28e9b8c7372380b58e10fc98c914c1350d6d03bfe1763e6ffe59"),
    "private_validation.json": ("1798441928545830", 941,
        "3a0b9c0e68648bf60134aa85c397a8f21854a3ad41f37a683185e72b71ba5983"),
    "artifacts.json": ("1798441928575435", 255,
        "a7a9002ab7637756947e479ad09a5891471abedbcca03d0ebb033f28351911f1"),
    "artifacts/general.npz": ("1798435470236659", 591770,
        "5d253af1ca188925763dd4867a536126411971ebd283a441b5e504a9668daa13"),
    "artifacts/private.npz": ("1798441920168649", 592912,
        "885dda672c3b8368f5f2ee7f00f96d61d2feb15f38f3f2e697808ab3ebf699c5"),
}


def pins():
    return {**cfg.pins("slumbot"), **{
        "recovery/" + name: dict(uri=cfg.ROOT + v2.RUN + "/" + name, generation=generation,
                                size=size, sha256=digest)
        for name, (generation, size, digest) in FILES.items()}}


def manifest():
    return {name: dict(bytes=FILES["artifacts/"+name][1], sha256=FILES["artifacts/"+name][2])
            for name in ("general.npz", "private.npz")}


def provenance():
    return dict(parent=v2.RUN, parent_plan_sha256=ORIGINAL_PLAN,
                retained_ids=list(RETAINED), remaining_pairs=len(MISSING),
                journal_sha256=FILES["main.jsonl"][2], training=False)


def validate_rows(rows, expected):
    ids = [row["group_id"] for row in rows]
    if (any(type(i) is not int for i in ids) or sorted(ids) != list(expected)
            or any(row["complete"] is not True or row.get("error") or row["phase"] != "main"
                   or sorted(row["general_seats"]) != [0, 1] or len(row["legs_bb"]) != 2
                   or not all(map(math.isfinite, row["legs_bb"]))
                   or row["mean_bb"] != sum(row["legs_bb"])/2 for row in rows)):
        raise ValueError("Missing, repeated or invalid v2 pair")


def read_parent(root):
    def read(name):
        return json.loads((root/name).read_text())

    plan, report, status = read("launch.json"), read("report.json"), read("cloud_status.json")
    if (plan["plan_sha256"] != ORIGINAL_PLAN or plan["source_sha256"] != ORIGINAL_SOURCE
            or plan["job_name"] != v2.RUN or plan["evaluation_design"] != v2.design()
            or report["target_pairs"] != v2.PAIRS or report["interrupted_indices"] != [8, 16]
            or any(r["stage"] != "MAIN" or r["status"] != "FAILED" or r["workers_stopped"] is not True
                   or r["completed_pairs"] != len(RETAINED) or r["teacher_deals"] != v2.DEALS
                   for r in (report, status))
            or read("artifacts.json") != manifest()
            or read("private_validation.json")["mean_gain_nats_per_hand"] != report["private_gain"]):
        raise ValueError("Unexpected v2 recovery records")
    rows = [json.loads(line) for line in (root/"main.jsonl").read_text().splitlines()]
    validate_rows(rows, RETAINED)
    return report, rows


def restore(assets, output, uri):
    if uri != cfg.ROOT + RUN:
        raise ValueError("Unexpected recovery destination")
    for name, pin in pins().items():
        path = assets/name
        path.parent.mkdir(parents=True, exist_ok=True)
        storage("cp", uri+"/inputs/range-dcfr/"+name, path)
        if (path.is_symlink() or path.stat().st_size != pin["size"]
                or hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]):
            raise ValueError("Recovery input differs from original: "+name)
    cfg.verify_reference(assets)
    parent = assets/"recovery"
    report, rows = read_parent(parent)
    from .range_v2_model import PredictorV2
    predecessor = cfg.load_predictor(assets/"model.npz")
    weights = json.loads((parent/"validation.json").read_text())["tuning"]["weights"]
    for name in manifest():
        path = parent/"artifacts"/name
        model = PredictorV2.load(path, predecessor, private=name == "private.npz")
        if model.weights.tolist() != weights:
            raise ValueError("Inconsistent v2 calibration")
        shutil.copyfile(path, assets/name)
    for name in ("validation.json", "private_validation.json"):
        shutil.copyfile(parent/name, output/name)
    return report, rows
