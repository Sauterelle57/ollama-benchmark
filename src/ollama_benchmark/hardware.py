"""Hardware information collection for benchmark runs."""

import platform
from datetime import datetime, timezone

import psutil
import pynvml


def _get_cpu_info() -> dict:
    """Collect CPU information."""
    cpu_name = "Unknown"

    try:
        with open("/proc/cpuinfo", encoding="utf-8") as file:
            for line in file:
                if line.startswith("model name"):
                    cpu_name = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass

    frequency = psutil.cpu_freq()

    return {
        "model": cpu_name,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "current_frequency_mhz": (
            round(frequency.current, 2) if frequency else None
        ),
    }


def _get_ram_info() -> dict:
    """Collect system memory information."""
    memory = psutil.virtual_memory()

    return {
        "total_gb": round(memory.total / 1024**3, 2),
        "available_gb": round(memory.available / 1024**3, 2),
    }


def _get_gpu_info() -> list[dict]:
    """Collect NVIDIA GPU information using NVML."""
    gpus = []

    try:
        pynvml.nvmlInit()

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
                    handle, pynvml.NVML_TEMPERATURE_GPU
                )
            except pynvml.NVMLError:
                temperature = None

            gpus.append({
                "index": index,
                "name": pynvml.nvmlDeviceGetName(handle),
                "vram_total_gb": round(memory.total / 1024**3, 2),
                "vram_used_gb": round(memory.used / 1024**3, 2),
                "vram_free_gb": round(memory.free / 1024**3, 2),
                "utilization_percent": gpu_utilization,
                "temperature_c": temperature,
            })

    except pynvml.NVMLError as error:
        gpus.append({"error": str(error)})

    finally:
        try:
            pynvml.nvmlShutdown()
        except pynvml.NVMLError:
            pass

    return gpus


def collect_hardware_info() -> dict:
    """Collect a snapshot of the machine's hardware."""
    return {
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "system": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
        },
        "cpu": _get_cpu_info(),
        "ram": _get_ram_info(),
        "gpus": _get_gpu_info(),
    }
