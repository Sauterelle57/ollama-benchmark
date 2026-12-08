from ollama_benchmark.system_monitor import summarize_samples


def test_summarize_samples():
    samples = [
        {
            "cpu_percent": 20,
            "ram_used_gb": 10,
            "gpus": [
                {
                    "index": 0,
                    "utilization_percent": 50,
                    "vram_used_gb": 4,
                    "temperature_c": 55,
                }
            ],
        },
        {
            "cpu_percent": 40,
            "ram_used_gb": 12,
            "gpus": [
                {
                    "index": 0,
                    "utilization_percent": 70,
                    "vram_used_gb": 5,
                    "temperature_c": 60,
                }
            ],
        },
    ]

    result = summarize_samples(samples)

    assert result["cpu"] == {
        "avg_percent": 30,
        "max_percent": 40,
    }

    assert result["ram"] == {
        "avg_used_gb": 11,
        "max_used_gb": 12,
    }

    assert result["gpu"]["devices"][0] == {
        "index": 0,
        "avg_utilization_percent": 60,
        "max_utilization_percent": 70,
        "max_vram_used_gb": 5,
        "max_temperature_c": 60,
    }


def test_summarize_empty_samples():
    result = summarize_samples([])

    assert result == {
        "cpu": None,
        "ram": None,
        "gpu": {"devices": []},
    }