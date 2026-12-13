#!/usr/bin/env python3
"""Download only allowlisted analytics for one immutable Praxis replication.

Existing results are preserved when an object is absent or a transfer fails.
Only successful transfers in this invocation count toward download completeness;
the download manifest explicitly identifies older local files as stale.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile

import launch_advanced_replication as launcher

protocol = launcher.protocol
MANIFEST_NAME = "download_manifest.json"


def required_files():
    return ["design.json", "report.json", "cloud_status.json",
        *(f"shards/{index}/{name}" for index in range(protocol.SHARD_COUNT)
          for name in ("design.json", "report.json", "pairs.jsonl"))]


def read_launch(path):
    plan = json.loads(Path(path).read_text())
    launcher.validate_plan(plan)
    if plan.get("plan_sha256") != launcher.plan_digest(plan):
        raise ValueError("Saved launch plan digest does not match its contents")
    # validate_plan checks every fixed field; keep the transfer boundary explicit.
    if plan["uri"] != launcher.BUCKET + "/" + plan["job_name"]:
        raise ValueError("Results must use the exact validated Praxis run prefix")
    if plan["download_files"] != launcher.download_files():
        raise ValueError("Saved analytics allowlist differs from the fixed protocol")
    return plan


def _check_components(path):
    """Do not follow an output symlink, including a symlink in an ancestor."""
    for component in (*reversed(path.parents), path):
        if component.is_symlink():
            raise ValueError("Output paths must not contain symbolic links: " + str(component))


def _output_root(path):
    path = Path(path).expanduser()
    if ".." in path.parts:
        raise ValueError("Output path must not contain parent traversal")
    path = path.absolute()
    _check_components(path)
    if path.exists() and not path.is_dir():
        raise ValueError("Results output must be a directory")
    return path


def _target(root, name):
    relative = PurePosixPath(name)
    if (relative.is_absolute() or ".." in relative.parts or "\\" in name
            or str(relative) != name or not relative.parts):
        raise ValueError("Unsafe analytics output path")
    path = root.joinpath(*relative.parts)
    _check_components(path)
    if not path.absolute().is_relative_to(root):
        raise ValueError("Analytics output escapes its results directory")
    if path.exists() and not path.is_file():
        raise ValueError("Analytics destination is not a regular file: " + name)
    return path


def _write_manifest(root, value):
    destination = _target(root, MANIFEST_NAME)
    with tempfile.NamedTemporaryFile(mode="w", prefix=".download-manifest-", suffix=".tmp",
                                     dir=root, delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    try:
        _target(root, MANIFEST_NAME)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _reported_state(root, downloaded):
    """Report current statuses without substituting old local reports or reanalysis."""
    statuses, invalid = {}, []
    names = ["report.json", "cloud_status.json",
             *(f"shards/{index}/report.json" for index in range(protocol.SHARD_COUNT))]
    for name in names:
        if name not in downloaded:
            continue
        try:
            value = json.loads(_target(root, name).read_text())
            if not isinstance(value, dict) or not isinstance(value.get("status"), str):
                raise ValueError("Missing report status")
            statuses[name] = value["status"]
        except (ValueError, OSError):
            invalid.append(name)
    return statuses, invalid


def download(launch, output, *, command_runner=None):
    """List once, transfer exact allowlisted objects individually, and audit freshness."""
    plan = read_launch(launch)
    root = _output_root(output)
    allowed = launcher.download_files()
    required = required_files()
    if len(allowed) != len(set(allowed)) or not set(required).issubset(allowed):
        raise ValueError("Invalid fixed analytics allowlist")
    for name in [*allowed, MANIFEST_NAME]:
        _target(root, name)
    if (root / MANIFEST_NAME).exists():
        existing = json.loads((root / MANIFEST_NAME).read_text())
        if existing.get("plan_sha256") != plan["plan_sha256"] or existing.get("uri") != plan["uri"]:
            raise ValueError("Results directory belongs to a different saved launch")
    if (root / "launch.json").exists() and read_launch(root / "launch.json") != plan:
        raise ValueError("Existing results launch differs from the requested launch")
    root.mkdir(parents=True, exist_ok=True)
    run = command_runner or subprocess.run
    downloaded, failed, available = {}, {}, set()
    manifest = dict(status="DOWNLOADING", experiment=protocol.EXPERIMENT,
        protocol_fingerprint=protocol.fingerprint(), plan_sha256=plan["plan_sha256"],
        uri=plan["uri"], started_utc=datetime.now(timezone.utc).isoformat(),
        allowlist=allowed, required_files=required, downloaded_files=[],
        missing_required_files=required, missing_optional_files=[], failed_files={},
        preserved_stale_local_files=[], analysis_inputs_complete=False,
        reported_experiment_complete=False, reported_statuses={}, invalid_status_files=[],
        integrity_errors={},
        scope="Analytics transfer only. Complete analysis inputs require fresh root design/report/cloud status and all four shard design/report/pair files. Statistical verification remains the evaluator's responsibility.")

    def save(status):
        fresh = set(downloaded)
        statuses, invalid = _reported_state(root, fresh)
        missing = sorted(set(required) - fresh)
        manifest.update(status=status, downloaded_files=sorted(fresh), files=downloaded,
            available_allowlisted_files=sorted(available), failed_files=failed,
            missing_required_files=missing,
            missing_optional_files=sorted(set(allowed) - set(required) - fresh),
            preserved_stale_local_files=[name for name in allowed
                if name not in fresh and _target(root, name).is_file()],
            analysis_inputs_complete=not missing and not invalid and not manifest["integrity_errors"],
            reported_statuses=statuses, invalid_status_files=invalid,
            reported_experiment_complete=not missing and not invalid and not manifest["integrity_errors"] and len(statuses) == 6
                and all(value == "COMPLETE" for value in statuses.values()))
        if status != "DOWNLOADING":
            manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _write_manifest(root, manifest)

    save("DOWNLOADING")
    try:
        listing = run(["gcloud", "storage", "ls", plan["uri"] + "/**",
                       "--project", launcher.PROJECT], check=True, capture_output=True,
                      text=True, timeout=120)
        listed = set(listing.stdout.splitlines())
        # Exact URI equality prevents prefixes, nested lookalikes, and traversal.
        available = {name for name in allowed if plan["uri"] + "/" + name in listed}
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        manifest["listing_error"] = f"{type(exc).__name__}: {exc}"
        save("FAILED")
        return manifest

    with tempfile.TemporaryDirectory(prefix=".analytics-download-", dir=root) as directory:
        staging = Path(directory)
        for index, name in enumerate(allowed):
            if name not in available:
                continue
            target = _target(root, name)
            staged = staging / str(index)
            try:
                run(["gcloud", "storage", "cp", plan["uri"] + "/" + name,
                     str(staged), "--project", launcher.PROJECT], check=True,
                    capture_output=True, text=True, timeout=120)
                if not staged.is_file() or staged.is_symlink():
                    raise ValueError("Successful transfer did not produce a regular file")
                if name == "launch.json" and read_launch(staged) != plan:
                    raise ValueError("Remote launch does not match the validated saved launch")
                _target(root, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                _target(root, name)
                record = dict(sha256=protocol.sha256(staged), bytes=staged.stat().st_size,
                              uri=plan["uri"] + "/" + name)
                os.replace(staged, target)
                downloaded[name] = record
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, ValueError) as exc:
                failed[name] = f"{type(exc).__name__}: {exc}"
                if isinstance(exc, ValueError):
                    manifest["integrity_errors"][name] = failed[name]
            save("DOWNLOADING")
    save("COMPLETE" if not (set(required) - downloaded.keys()) and not failed else "PARTIAL")
    if manifest["invalid_status_files"]:
        save("PARTIAL")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    manifest = download(args.launch, args.output)
    print(json.dumps({key: manifest[key] for key in (
        "status", "analysis_inputs_complete", "reported_experiment_complete",
        "missing_required_files", "failed_files", "preserved_stale_local_files")}, indent=2))
    return 0 if manifest["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
