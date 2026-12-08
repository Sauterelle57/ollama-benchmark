import time

from ollama_benchmark.system_monitor import SystemMonitor


def test_collect_sample_structure():
    monitor = SystemMonitor()
    sample = monitor.collect_sample()

    assert "timestamp" in sample
    assert "cpu_percent" in sample
    assert "ram_used_gb" in sample
    assert "ram_available_gb" in sample
    assert "gpus" in sample

    assert 0 <= sample["cpu_percent"] <= 100
    assert sample["ram_used_gb"] > 0
    assert sample["ram_available_gb"] > 0


def test_monitor_collects_samples():
    monitor = SystemMonitor(interval=0.05)

    with monitor:
        time.sleep(0.25)

    assert len(monitor.samples) >= 3


def test_monitor_stops():
    monitor = SystemMonitor(interval=0.05)

    monitor.start()
    time.sleep(0.15)
    samples = monitor.stop()

    count_after_stop = len(samples)
    time.sleep(0.15)

    assert count_after_stop > 0
    assert len(monitor.samples) == count_after_stop


def test_monitor_can_restart():
    monitor = SystemMonitor(interval=0.05)

    monitor.start()
    time.sleep(0.15)
    first_samples = monitor.stop()

    monitor.start()
    time.sleep(0.15)
    second_samples = monitor.stop()

    assert len(first_samples) > 0
    assert len(second_samples) > 0
