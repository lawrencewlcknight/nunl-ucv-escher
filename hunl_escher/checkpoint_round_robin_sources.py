"""Immutable inference-only sources for the P200--P368 round robin.

Preparation imports only the standard library. Runtime verification checks all
24 input files and their JSON provenance before deserializing any policy. The
pins refer to published policy exports, never full recovery states or archives.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

from .checkpoint_round_robin_contract import LABELS

SOURCES = Path(__file__).parent / "data" / "checkpoint_round_robin_sources.json"
_FILES = ("policy.pkl", "marker.json", "continuation.json")
_HEX = re.compile(r"[0-9a-f]{64}\Z")
_SOURCE_PREFIX = "gs://clever-overview-399515-fhp-escher-results/hunl/"


def load_sources():
    """Return the checked-in generation-pinned, checksum-pinned source contract."""
    value = json.loads(SOURCES.read_text())
    if (value.get("schema_version") != 1 or value.get("labels") != list(LABELS)
            or set(value.get("policies", {})) != set(LABELS)
            or value.get("training_seed") != 20261115
            or value.get("policy_group_sampling") != "objective_mass"
            or not _HEX.fullmatch(str(value.get("training_source_fingerprint", "")))):
        raise ValueError("Invalid round-robin source contract")
    architecture = value.get("architecture", {})
    if (set(architecture) != {"game", "feature_encoder", "input_size", "num_actions",
                              "policy_network_layers", "policy_model"}
            or architecture["input_size"] != 569 or architecture["num_actions"] != 7
            or architecture["policy_network_layers"] != [256, 256, 256]
            or architecture["policy_model"].get("branch_width") != 128
            or architecture["feature_encoder"].get("id") != "hunl_strategic_public_state_v5"):
        raise ValueError("The round robin requires the original common policy architecture")
    for label in LABELS:
        row = value["policies"][label]
        if (row.get("label") != label or row.get("hours") != int(label[1:])
                or type(row.get("iteration")) is not int or row["iteration"] <= 0
                or row.get("seed") != value["training_seed"]
                or not math.isfinite(row.get("active_seconds", float("nan")))
                or row["active_seconds"] <= 0
                or set(row.get("objects", {})) != set(_FILES)
                or row.get("source_uri") != _SOURCE_PREFIX + row.get("source_run", "")):
            raise ValueError("Invalid source identity for " + label)
        for filename, pin in row["objects"].items():
            remote_name = {"policy.pkl": label + ".pkl", "marker.json": label + ".json",
                           "continuation.json": "continuation.json"}[filename]
            if (set(pin) != {"uri", "generation", "size", "sha256"}
                    or pin["uri"] != row["source_uri"] + "/" + remote_name
                    or not re.fullmatch(r"[1-9][0-9]*", str(pin["generation"]))
                    or type(pin["size"]) is not int or pin["size"] <= 0
                    or not _HEX.fullmatch(str(pin["sha256"]))):
                raise ValueError("Invalid immutable source object for " + label + "/" + filename)
    return value


def file_pins(sources=None):
    """Map the staged input paths (e.g. P200/policy.pkl) to immutable objects."""
    value = load_sources() if sources is None else sources
    return {label + "/" + name: deepcopy(value["policies"][label]["objects"][name])
            for label in LABELS for name in _FILES}


def _checked_file(root, relative, pin):
    path = root / relative
    if root.is_symlink():
        raise ValueError("Source input paths must not be symlinks")
    component = root
    for part in Path(relative).parts:
        component /= part
        if component.is_symlink():
            raise ValueError("Source input paths must not be symlinks: " + relative)
    if not path.is_file() or path.stat().st_size != pin["size"]:
        raise ValueError("Source input missing or wrong size: " + relative)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != pin["sha256"]:
        raise ValueError("Source input checksum mismatch: " + relative)
    return path


def _validate_metadata(label, row, training, marker, sources):
    if (training.get("status") != "TRAINING_COMPLETE" or training.get("smoke") is not False
            or training.get("final_recovery_verified") is not True
            or training.get("training_source_fingerprint") != sources["training_source_fingerprint"]
            or not training.get("labels") or training["labels"][-1] != row["source_final_label"]
            or label not in training["labels"]
            or training.get("current_stage") != row["source_final_label"]):
        raise ValueError(label + " requires a completed, verified production training source")
    saved = training.get("checkpoints", {}).get(label)
    if not isinstance(saved, dict) or marker != saved:
        raise ValueError(label + " marker differs from its completed training manifest")
    if (marker.get("label") != label or marker.get("sha256") != row["objects"]["policy.pkl"]["sha256"]
            or marker.get("outer_iteration") != row["iteration"]
            or marker.get("active_seconds") != row["active_seconds"]
            or marker.get("recovery") != f"state_{row['iteration']:06d}"):
        raise ValueError(label + " published policy identity differs from its source pin")
    metrics = marker.get("metrics", {})
    validation = metrics.get("policy_validation", {})
    if (metrics.get("iteration") != row["iteration"] or metrics.get("policy_fitted") is not True
            or metrics.get("recovery_saved") is not True
            or validation.get("group_sampling") != "objective_mass"
            or validation.get("policy_sampling_seed") != [row["seed"], row["iteration"]]):
        raise ValueError(label + " does not attest to corrected objective_mass policy grouping")
    stage = training.get("stages", {}).get(label, {})
    if stage.get("returncode") != 0 or stage.get("timed_out") is not False:
        raise ValueError(label + " training stage did not complete successfully")


def _load_payload(path):
    # Pickle is executable: this import and the load must follow ALL checksums.
    from .checkpointing import load_checkpoint_payload
    return load_checkpoint_payload(path)


def _validate_payload(payload, row, architecture):
    if (payload.get("type") != "hunl_ucv_escher_policy_checkpoint" or payload.get("version") != 1
            or payload.get("framework") != "pytorch" or payload.get("algorithm") != "UCV-ESCHER"
            or payload.get("seed") != row["seed"]
            or payload.get("outer_iteration") != row["iteration"]
            or payload.get("training_elapsed_seconds") != row["active_seconds"]):
        raise ValueError(row["label"] + " payload identity differs from its publication")
    for key, expected in architecture.items():
        if payload.get(key) != expected:
            raise ValueError(row["label"] + " payload " + key + " differs from the common architecture")
    config = payload.get("training_config", {})
    if (config.get("game_name") != "HUNL"
            or config.get("feature_encoder_id") != architecture["feature_encoder"]["id"]
            or config.get("action_menu") != architecture["game"]["action_menu"]
            or config.get("average_policy_network_layers") != architecture["policy_network_layers"]
            or config.get("average_policy_branch_width") != architecture["policy_model"]["branch_width"]):
        raise ValueError(row["label"] + " payload training configuration has the wrong policy/game")
    if not isinstance(payload.get("policy_state_dict"), dict) or not payload["policy_state_dict"]:
        raise ValueError(row["label"] + " contains no average-policy weights")


def verify_inputs(inputs):
    """Verify every input, then reload policy identity; safe to repeat after play.

    Returns inference-only evaluator specifications and the immutable source
    contract augmented by a verification record. It never writes source files.
    """
    root = Path(inputs).absolute()
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Source input directory is missing or a symbolic link")
    sources = load_sources()
    paths = {relative: _checked_file(root, relative, pin)
             for relative, pin in file_pins(sources).items()}
    # All policy hashes, all marker hashes and all manifest hashes are now good.
    # Check production semantics for every policy before loading the first one.
    for label in LABELS:
        _validate_metadata(label, sources["policies"][label],
            json.loads(paths[label + "/continuation.json"].read_text()),
            json.loads(paths[label + "/marker.json"].read_text()), sources)
    specs = {}
    for label in LABELS:
        checkpoint = paths[label + "/policy.pkl"]
        _validate_payload(_load_payload(checkpoint), sources["policies"][label], sources["architecture"])
        specs[label] = {"kind": "checkpoint", "checkpoint": str(checkpoint.resolve())}
    sources["verification"] = {"status": "VERIFIED", "policy_count": len(LABELS),
        "input_file_count": len(paths), "all_checksums_verified_before_any_deserialization": True,
        "production_metadata_verified": True, "common_architecture_verified": True,
        "policy_group_sampling": "objective_mass", "inference_only": True}
    return specs, sources
