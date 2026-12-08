"""Periodic system resource monitoring."""

import threading
import time
from datetime import datetime, timezone
from statistics import fmean

import psutil
import pynvml


class SystemMonitor:
    """Collect CPU, RAM, GPU and VRAM metrics periodically."""

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self.samples: list[dict] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml_initialized = False

    def _init_gpu(self):
        """Initialize NVIDIA monitoring."""
        try:
            pynvml.nvmlInit()
            self._nvml_initialized = True
        except pynvml.NVMLError:
            self._nvml_initialized = False

    def _collect_gpu_metrics(self) -> list[dict]:
        """Collect metrics for available NVIDIA GPUs."""
        if not self._nvml_initialized:
            return []

        gpus = []

        try:
            for index in range(pynvml.nvmlDeviceGetCount()):
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)

                try:
                    utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    gpu_utilization = utilization.gpu
                except pynvml.NVMLError:
                    gpu_utilization = None

                try:
                    temperature = pynvml.nvmlDeviceGetTemperature(
                        handle,
                        pynvml.NVML_TEMPERATURE_GPU,
                    )
                except pynvml.NVMLError:
                    temperature = None

                gpus.append({
                    "index": index,
                    "utilization_percent": gpu_utilization,
                    "vram_used_gb": round(memory.used / 1024**3, 2),
                    "vram_free_gb": round(memory.free / 1024**3, 2),
                    "temperature_c": temperature,
                })

        except pynvml.NVMLError:
            pass

        return gpus

    def collect_sample(self) -> dict:
        """Collect one system metrics sample."""
        memory = psutil.virtual_memory()

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_used_gb": round(memory.used / 1024**3, 2),
            "ram_available_gb": round(memory.available / 1024**3, 2),
            "gpus": self._collect_gpu_metrics(),
        }

    def _monitor_loop(self):
        """Run periodic sampling until stopped."""
        # Initialize CPU measurement in the monitoring thread.
        psutil.cpu_percent(interval=0.1)

        while not self._stop_event.is_set():
            self.samples.append(self.collect_sample())
            self._stop_event.wait(self.interval)

    def start(self):
        """Start monitoring in a background thread."""
        if self._thread is not None and self._thread.is_alive():
            return

        self.samples.clear()
        self._stop_event.clear()
        self._init_gpu()

        self._thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> list[dict]:
        """Stop monitoring and return collected samples."""
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join()

        if self._nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass
            self._nvml_initialized = False

        self._thread = None
        return self.samples

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop()

def summarize_samples(samples: list[dict]) -> dict:
    """Summarize collected system metrics."""

    if not samples:
        return {
            "cpu": None,
            "ram": None,
            "gpu": {"devices": []},
        }

    cpu_values = [sample["cpu_percent"] for sample in samples]
    ram_values = [sample["ram_used_gb"] for sample in samples]

    gpu_devices = {}

    for sample in samples:
        for gpu in sample["gpus"]:
            index = gpu["index"]
            gpu_devices.setdefault(index, []).append(gpu)

    devices = []

    for index, metrics in gpu_devices.items():
        utilization = [
            item["utilization_percent"]
            for item in metrics
            if item["utilization_percent"] is not None
        ]

        temperatures = [
            item["temperature_c"]
            for item in metrics
            if item["temperature_c"] is not None
        ]

        devices.append({
            "index": index,
            "avg_utilization_percent": (
                round(fmean(utilization), 2) if utilization else None
            ),
            "max_utilization_percent": (
                max(utilization) if utilization else None
            ),
            "max_vram_used_gb": max(
                item["vram_used_gb"] for item in metrics
            ),
            "max_temperature_c": (
                max(temperatures) if temperatures else None
            ),
        })

    return {
        "cpu": {
            "avg_percent": round(fmean(cpu_values), 2),
            "max_percent": max(cpu_values),
        },
        "ram": {
            "avg_used_gb": round(fmean(ram_values), 2),
            "max_used_gb": max(ram_values),
        },
        "gpu": {
            "devices": devices,
        },
    }