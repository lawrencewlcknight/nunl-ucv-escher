from pathlib import Path

import pytest

from hunl_escher.sweep_slumbot_memory import ScoringMemoryMonitor, process_memory


def process(root, pid, rss, peak, pss=None, children=""):
    directory = root / str(pid)
    (directory / "task" / str(pid)).mkdir(parents=True, exist_ok=True)
    (directory / "status").write_text(f"VmRSS:\t{rss} kB\nVmHWM:\t{peak} kB\n")
    (directory / "task" / str(pid) / "children").write_text(children)
    if pss is not None:
        (directory / "smaps_rollup").write_text(f"Pss: {pss} kB\n")


def test_process_and_aggregate_peaks_are_distinct(tmp_path):
    process(tmp_path, 1, 100, 900, 80, "2")
    process(tmp_path, 2, 300, 700, 120)
    group = tmp_path / "cg"
    group.mkdir()
    (group / "memory.current").write_text("500000")
    (group / "memory.peak").write_text("900000")
    monitor = ScoringMemoryMonitor(3600, root_pid=1, proc_root=tmp_path, cgroup_directory=group).start()
    process(tmp_path, 2, 500, 700, 220)
    data = monitor.stop()
    assert data["sampled_peak_aggregate_rss_bytes"] == 600 * 1024
    assert data["sampled_peak_aggregate_pss_bytes"] == 300 * 1024
    assert data["process_lifetime_peak_rss_bytes"] == {"1": 900 * 1024, "2": 700 * 1024}
    assert data["cgroup_peak_at_start_bytes"] == 900000
    assert data["sampling_thread_stopped"]


def test_missing_pss_is_not_reported_as_full_aggregate(tmp_path):
    process(tmp_path, 1, 100, 100, 80, "2 999")
    process(tmp_path, 2, 300, 300)
    monitor = ScoringMemoryMonitor(3600, root_pid=1, proc_root=tmp_path).start()
    data = monitor.stop()
    assert data["sampled_peak_aggregate_rss_bytes"] == 400 * 1024
    assert data["sampled_peak_aggregate_pss_bytes"] is None
    assert data["sampled_peak_process_count"] == 2


def test_unavailable_linux_telemetry_does_not_fabricate_zero_usage(tmp_path):
    monitor = ScoringMemoryMonitor(3600, root_pid=1, proc_root=tmp_path).start()
    data = monitor.stop()
    assert data["status"] == "UNAVAILABLE"
    assert data["sampled_peak_aggregate_rss_bytes"] is None
    assert process_memory(1, proc_root=tmp_path)["rss_bytes"] is None
    with pytest.raises(RuntimeError):
        monitor.start()


@pytest.mark.parametrize("value", [0, -1, float("nan"), float("inf")])
def test_invalid_interval(value):
    with pytest.raises(ValueError):
        ScoringMemoryMonitor(value)
