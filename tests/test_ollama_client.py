import httpx
import pytest

from ollama_benchmark.ollama_client import OllamaClient


def make_client(handler):
    transport = httpx.MockTransport(handler)
    return OllamaClient(transport=transport)


def test_list_models():
    def handler(request):
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={"models": [{"name": "gemma4:latest"}]},
        )

    with make_client(handler) as client:
        models = client.list_models()

    assert len(models) == 1
    assert models[0]["name"] == "gemma4:latest"


def test_show_model():
    def handler(request):
        assert request.url.path == "/api/show"
        assert request.method == "POST"
        assert request.read() == b'{"model":"gemma4:latest"}'

        return httpx.Response(
            200,
            json={"details": {"family": "gemma4"}},
        )

    with make_client(handler) as client:
        details = client.show_model("gemma4:latest")

    assert details["details"]["family"] == "gemma4"


def test_generate():
    def handler(request):
        assert request.url.path == "/api/generate"

        import json
        payload = json.loads(request.read())

        assert payload["model"] == "gemma4:latest"
        assert payload["prompt"] == "Explain ETL"
        assert payload["stream"] is False
        assert payload["think"] is False
        assert payload["options"]["temperature"] == 0
        assert payload["options"]["num_predict"] == 512

        return httpx.Response(
            200,
            json={
                "response": "ETL explanation",
                "thinking": "",
                "eval_count": 42,
                "eval_duration": 500_000_000,
                "done_reason": "stop",
            },
        )

    with make_client(handler) as client:
        result = client.generate(
            model="gemma4:latest",
            prompt="Explain ETL",
            options={"temperature": 0, "num_predict": 512},
            think=False,
        )

    assert result["response"] == "ETL explanation"
    assert result["eval_count"] == 42
    assert result["done_reason"] == "stop"


def test_generate_without_optional_parameters():
    def handler(request):
        import json
        payload = json.loads(request.read())

        assert "options" not in payload
        assert "system" not in payload
        assert "think" not in payload

        return httpx.Response(200, json={"response": "OK"})

    with make_client(handler) as client:
        result = client.generate(
            model="gemma4:latest",
            prompt="Hello",
        )

    assert result["response"] == "OK"


def test_http_error_is_raised():
    def handler(request):
        return httpx.Response(404, json={"error": "model not found"})

    with make_client(handler) as client:
        with pytest.raises(httpx.HTTPStatusError):
            client.show_model("unknown:model")
