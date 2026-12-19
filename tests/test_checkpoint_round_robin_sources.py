"""Immutable provenance and pre-deserialization gates for the policy tournament."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from hunl_escher import checkpoint_round_robin_sources as sources
from hunl_escher.checkpoint_round_robin_contract import LABELS


def test_pins_cover_all_original_policies_and_only_analysis_metadata():
    contract = sources.load_sources()
    pins = sources.file_pins()
    assert tuple(contract["policies"]) == LABELS
    assert len(pins) == 24
    assert len({pin["uri"] for pin in pins.values()}) == 20
    assert sum(pin["size"] for name, pin in pins.items() if name.endswith("policy.pkl")) == 9869312
    assert contract["policies"]["P368"]["iteration"] == 17331
    assert pins["P368/policy.pkl"]["sha256"] == "7558dab48c6918b4b6d6acad29ae41069ffa9a3f8219468afb8f3d26183d7d98"
    assert pins["P200/policy.pkl"]["sha256"] == "6a5b67a5f3da22b1d28c47ed2d98de27389c667aad94cd97dc47c3af6af7435b"
    assert all(pin["generation"].isdigit() for pin in pins.values())
    assert not any("training/" in pin["uri"] or pin["uri"].endswith(".gz") for pin in pins.values())
    assert sources.file_pins()["P368/policy.pkl"] is not pins["P368/policy.pkl"]


def test_preparation_imports_without_scientific_runtime():
    code = ("import sys; from hunl_escher.checkpoint_round_robin_sources import load_sources, file_pins; "
            "assert len(file_pins()) == 24; "
            "assert not {'torch','numpy','pyspiel'} & set(sys.modules)")
    subprocess.run([sys.executable, "-S", "-c", code], check=True,
                   cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)


@pytest.fixture
def verified_fixture(tmp_path, monkeypatch):
    contract = sources.load_sources()
    payloads, metadata = {}, {}
    for label in LABELS:
        row = contract["policies"][label]
        policy = ("test checkpoint " + label).encode()
        marker = dict(label=label, sha256=hashlib.sha256(policy).hexdigest(),
            outer_iteration=row["iteration"], active_seconds=row["active_seconds"],
            recovery=f"state_{row['iteration']:06d}", metrics=dict(iteration=row["iteration"],
                policy_fitted=True, recovery_saved=True,
                policy_validation=dict(group_sampling="objective_mass",
                    policy_sampling_seed=[row["seed"], row["iteration"]])))
        labels = [label] if label == row["source_final_label"] else [label, row["source_final_label"]]
        training = dict(status="TRAINING_COMPLETE", smoke=False, final_recovery_verified=True,
            training_source_fingerprint=contract["training_source_fingerprint"], labels=labels,
            current_stage=row["source_final_label"], checkpoints={label:marker},
            stages={label:dict(returncode=0,timed_out=False)})
        metadata[label] = {"marker.json":marker, "continuation.json":training}
        payloads[label] = dict(deepcopy(contract["architecture"]),
            type="hunl_ucv_escher_policy_checkpoint",version=1,framework="pytorch",algorithm="UCV-ESCHER",
            seed=row["seed"],outer_iteration=row["iteration"], training_elapsed_seconds=row["active_seconds"],
            training_config=dict(game_name="HUNL",feature_encoder_id="hunl_strategic_public_state_v5",
                action_menu=contract["architecture"]["game"]["action_menu"],
                average_policy_network_layers=[256,256,256],average_policy_branch_width=128),
            policy_state_dict={"placeholder":object()})
        for filename, content in {"policy.pkl":policy, **{name:json.dumps(obj).encode()
                                  for name,obj in metadata[label].items()}}.items():
            path = tmp_path / label / filename
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)
            row["objects"][filename].update(size=len(content),sha256=hashlib.sha256(content).hexdigest())
    calls = []
    def load(path):
        calls.append(path)
        return payloads[path.parent.name]
    monkeypatch.setattr(sources, "load_sources", lambda: deepcopy(contract))
    monkeypatch.setattr(sources, "_load_payload", load)
    return tmp_path, contract, payloads, metadata, calls


def rewrite_metadata(fixture, label, filename):
    root, contract, _, metadata, _ = fixture
    raw = json.dumps(metadata[label][filename]).encode()
    (root / label / filename).write_bytes(raw)
    contract["policies"][label]["objects"][filename].update(
        size=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def test_verifies_sources_and_rechecks_after_play(verified_fixture):
    root, _, _, _, calls = verified_fixture
    specs, checked = sources.verify_inputs(root)
    assert list(specs) == list(LABELS)
    assert all(Path(spec["checkpoint"]).is_absolute() and spec["kind"] == "checkpoint"
               for spec in specs.values())
    assert len(calls) == 8
    assert checked["verification"]["all_checksums_verified_before_any_deserialization"]
    assert sources.verify_inputs(root) == (specs, checked)
    original = (root / "P368/policy.pkl").read_bytes()
    (root / "P368/policy.pkl").write_bytes(bytes([original[0] ^ 1]) + original[1:])
    calls.clear()
    with pytest.raises(ValueError, match="checksum"):
        sources.verify_inputs(root)
    assert not calls


@pytest.mark.parametrize("filename", ["policy.pkl", "marker.json", "continuation.json"])
def test_all_file_checks_precede_first_deserialization(verified_fixture, filename):
    root, _, _, _, calls = verified_fixture
    path = root / "P368" / filename
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="size"):
        sources.verify_inputs(root)
    assert calls == []


@pytest.mark.parametrize("failure", ["smoke", "reload", "fingerprint", "stage", "marker", "grouping", "seed"])
def test_all_production_semantics_precede_deserialization(verified_fixture, failure):
    root, _, _, metadata, calls = verified_fixture
    marker = metadata["P368"]["marker.json"]
    training = metadata["P368"]["continuation.json"]
    if failure == "smoke": training["smoke"] = True
    if failure == "reload": training["final_recovery_verified"] = False
    if failure == "fingerprint": training["training_source_fingerprint"] = "0"*64
    if failure == "stage": training["stages"]["P368"]["timed_out"] = True
    if failure == "marker": training["checkpoints"]["P368"] = dict(marker, outer_iteration=0)
    if failure == "grouping": marker["metrics"]["policy_validation"]["group_sampling"] = "uniform"
    if failure == "seed": marker["metrics"]["policy_validation"]["policy_sampling_seed"] = [0,0]
    rewrite_metadata(verified_fixture,"P368","marker.json")
    rewrite_metadata(verified_fixture,"P368","continuation.json")
    with pytest.raises(ValueError):
        sources.verify_inputs(root)
    assert calls == []


@pytest.mark.parametrize("field,value", [
    ("outer_iteration",0),("seed",0),("training_elapsed_seconds",0),
    ("framework","other"),("game",{}),("feature_encoder",{}),
    ("policy_network_layers",[512,512,512]),("num_actions",3),
    ("policy_model",{}),("policy_state_dict",{}),
])
def test_rejects_wrong_payload_identity_or_architecture(verified_fixture, field, value):
    root, _, payloads, _, _ = verified_fixture
    payloads["P248"][field] = value
    with pytest.raises(ValueError, match="P248"):
        sources.verify_inputs(root)


def test_rejects_symlink_before_loading(verified_fixture):
    root, _, _, _, calls = verified_fixture
    checkpoint = root / "P200/policy.pkl"
    original = checkpoint.with_name("original.pkl")
    checkpoint.rename(original)
    checkpoint.symlink_to(original)
    with pytest.raises(ValueError, match="symlink"):
        sources.verify_inputs(root)
    assert not calls


def test_sources_contract_rejects_unpinned_generation(tmp_path, monkeypatch):
    contract = sources.load_sources()
    contract["policies"]["P200"]["objects"]["policy.pkl"]["generation"] = ""
    replacement = tmp_path / "pins.json"
    replacement.write_text(json.dumps(contract))
    monkeypatch.setattr(sources,"SOURCES",replacement)
    with pytest.raises(ValueError, match="immutable source"):
        sources.load_sources()
