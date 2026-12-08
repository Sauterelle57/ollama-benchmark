from ollama_benchmark.hardware import collect_hardware_info


def test_hardware_info_structure():
    info = collect_hardware_info()

    assert "collected_at" in info
    assert "system" in info
    assert "cpu" in info
    assert "ram" in info
    assert "gpus" in info


def test_cpu_info():
    info = collect_hardware_info()
    cpu = info["cpu"]

    assert cpu["model"]
    assert cpu["physical_cores"] > 0
    assert cpu["logical_cores"] >= cpu["physical_cores"]


def test_ram_info():
    info = collect_hardware_info()
    ram = info["ram"]

    assert ram["total_gb"] > 0
    assert ram["available_gb"] > 0
    assert ram["available_gb"] <= ram["total_gb"]


def test_gpu_info_structure():
    info = collect_hardware_info()

    assert isinstance(info["gpus"], list)

    for gpu in info["gpus"]:
        if "error" not in gpu:
            assert gpu["name"]
            assert gpu["vram_total_gb"] > 0
            assert gpu["vram_used_gb"] >= 0
            assert gpu["vram_free_gb"] >= 0
