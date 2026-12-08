"""Periodic system resource monitoring."""

import threading
import time
from datetime import datetime, timezone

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
