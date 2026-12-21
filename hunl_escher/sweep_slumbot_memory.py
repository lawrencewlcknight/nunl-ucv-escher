"""Read-only scoring-phase memory telemetry, independent of solver admission.

RSS includes shared pages in each process. PSS, when available, apportions them.
Neither a sampled peak nor the solver's accounting is an exact VM high-water mark.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import threading
import time


def _kb_fields(path):
    try:
        lines = Path(path).read_text().splitlines()
    except (OSError, UnicodeError):
        return {}
    result = {}
    for line in lines:
        fields = line.split()
        if len(fields) == 3 and fields[2] == "kB":
            try:
                result[fields[0].rstrip(":")] = int(fields[1]) * 1024
            except ValueError:
                pass
    return result


def process_memory(pid=None, *, proc_root=Path("/proc")):
    """Return current RSS/PSS and process lifetime RSS peak where Linux exposes it."""
    pid = os.getpid() if pid is None else int(pid)
    directory = Path(proc_root) / str(pid)
    status = _kb_fields(directory / "status")
    proportional = _kb_fields(directory / "smaps_rollup")
    return dict(pid=pid, rss_bytes=status.get("VmRSS"),
                lifetime_peak_rss_bytes=status.get("VmHWM"),
                pss_bytes=proportional.get("Pss"))


def _descendants(root_pid, proc_root):
    pending, seen = [root_pid], set()
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        try:
            # Children may have been spawned by any coordinator thread.
            for task in (proc_root / str(pid) / "task").iterdir():
                try:
                    pending.extend(int(value) for value in (task / "children").read_text().split())
                except (OSError, ValueError):
                    continue
        except OSError:
            pass
    return seen


def _cgroup_directory(root_pid, proc_root):
    try:
        lines = (proc_root / str(root_pid) / "cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("0::"):
            relative = Path(line[3:].lstrip("/"))
            if ".." in relative.parts:
                return None
            directory = Path("/sys/fs/cgroup") / relative
            if (directory / "memory.current").exists():
                return directory
    return None


def _counter(directory, name):
    if directory is None:
        return None
    try:
        value = int((directory / name).read_text().strip())
        return value if value >= 0 else None
    except (OSError, ValueError):
        return None


class ScoringMemoryMonitor:
    """Sample only after scoring workers initialize; never influence decisions."""

    def __init__(self, interval_seconds=5., *, root_pid=None, proc_root=Path("/proc"),
                 cgroup_directory=None):
        if not math.isfinite(interval_seconds) or interval_seconds <= 0:
            raise ValueError("Memory sampling interval must be positive and finite")
        self.interval_seconds = float(interval_seconds)
        self.root_pid = os.getpid() if root_pid is None else int(root_pid)
        self.proc_root = Path(proc_root)
        self.cgroup_directory = (Path(cgroup_directory) if cgroup_directory is not None
                                 else _cgroup_directory(self.root_pid, self.proc_root))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._started = None
        self._data = dict(samples=0, valid_rss_samples=0, valid_pss_samples=0,
            sampling_errors=0, sampled_peak_aggregate_rss_bytes=None,
            sampled_peak_aggregate_pss_bytes=None, sampled_peak_process_count=0,
            sampled_peak_cgroup_current_bytes=None, cgroup_peak_at_start_bytes=None,
            cgroup_peak_at_end_bytes=None, process_lifetime_peak_rss_bytes={})

    def _sample(self):
        try:
            pids = _descendants(self.root_pid, self.proc_root)
            processes = [process_memory(pid, proc_root=self.proc_root) for pid in pids]
            live = [row for row in processes if row["rss_bytes"] is not None]
            # A disappearing process is omitted; sampling cannot be atomic across processes.
            rss = sum(row["rss_bytes"] for row in live) if live else None
            pss = (sum(row["pss_bytes"] for row in live)
                   if live and all(row["pss_bytes"] is not None for row in live) else None)
            current = _counter(self.cgroup_directory, "memory.current")
            peak = _counter(self.cgroup_directory, "memory.peak")
            with self._lock:
                self._data["samples"] += 1
                self._data["sampled_peak_process_count"] = max(self._data["sampled_peak_process_count"], len(live))
                for kind, value in (("rss", rss), ("pss", pss)):
                    if value is not None:
                        self._data["valid_" + kind + "_samples"] += 1
                        key = "sampled_peak_aggregate_" + kind + "_bytes"
                        self._data[key] = max(self._data[key] or 0, value)
                if current is not None:
                    key = "sampled_peak_cgroup_current_bytes"
                    self._data[key] = max(self._data[key] or 0, current)
                self._data["cgroup_peak_at_end_bytes"] = peak
                for row in live:
                    value = row["lifetime_peak_rss_bytes"]
                    if value is not None:
                        key = str(row["pid"])
                        peaks = self._data["process_lifetime_peak_rss_bytes"]
                        peaks[key] = max(peaks.get(key, 0), value)
        except Exception:
            # Telemetry failure must neither change a chosen action nor discard a hand.
            with self._lock:
                self._data["sampling_errors"] += 1

    def start(self):
        if self._started is not None:
            raise RuntimeError("Memory monitor can only be started once")
        self._started = time.monotonic()
        self._data["cgroup_peak_at_start_bytes"] = _counter(self.cgroup_directory, "memory.peak")
        self._sample()

        def loop():
            while not self._stop.wait(self.interval_seconds):
                self._sample()

        self._thread = threading.Thread(target=loop, name="scoring-memory", daemon=True)
        self._thread.start()
        return self

    def snapshot(self):
        with self._lock:
            data = dict(self._data)
            data["process_lifetime_peak_rss_bytes"] = dict(data["process_lifetime_peak_rss_bytes"])
        data.update(status="MEASURED" if data["valid_rss_samples"] else "UNAVAILABLE",
            interval_seconds=self.interval_seconds, root_pid=self.root_pid,
            cgroup_path=str(self.cgroup_directory) if self.cgroup_directory else None,
            elapsed_seconds=time.monotonic() - self._started if self._started is not None else 0.,
            sampling_thread_stopped=self._thread is None or not self._thread.is_alive(),
            scope="Scoring coordinator and observed descendants; includes loaded policies and solver processes",
            rss_caveat="Summed RSS double-counts shared pages; samples can miss transient peaks or exiting processes",
            pss_caveat="PSS apportions shared pages; reported only when all observed live processes expose it",
            lifetime_peak_caveat="Per-process VmHWM includes initialization before scoring; do not sum as a simultaneous peak",
            cgroup_caveat="Cgroup may include processes outside this benchmark; kernel peak is lifetime, not reset or scoring-exclusive")
        return data

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10.)
        self._sample()
        return self.snapshot()
