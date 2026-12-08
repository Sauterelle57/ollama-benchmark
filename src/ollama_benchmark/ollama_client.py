"""HTTP client for the Ollama API."""

import httpx


class OllamaClient:
    """Client for interacting with a local Ollama instance."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        timeout: float = 600.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            transport=transport,
        )

    def list_models(self) -> list[dict]:
        """Return all locally available models."""
        response = self.client.get("/api/tags")
        response.raise_for_status()
        return response.json().get("models", [])

    def show_model(self, model: str) -> dict:
        """Return detailed information about a model."""
        response = self.client.post(
            "/api/show",
            json={"model": model},
        )
        response.raise_for_status()
        return response.json()

    def list_running_models(self) -> list[dict]:
        """Return models currently loaded in memory."""
        response = self.client.get("/api/ps")
        response.raise_for_status()
        return response.json().get("models", [])

    def generate(
        self,
        model: str,
        prompt: str,
        options: dict | None = None,
        system: str | None = None,
        think: bool | str | None = None,
        keep_alive: str | int = "5m",
    ) -> dict:
        """Generate a response and return Ollama's metrics."""
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": keep_alive,
        }

        if options is not None:
            payload["options"] = options

        if system is not None:
            payload["system"] = system

        if think is not None:
            payload["think"] = think

        response = self.client.post(
            "/api/generate",
            json=payload,
        )
        response.raise_for_status()
        return response.json()

    def close(self) -> None:
        """Close the HTTP client."""
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
