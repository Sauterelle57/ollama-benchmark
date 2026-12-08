"""Model lifecycle management for Ollama."""

from ollama_benchmark.ollama_client import OllamaClient


class ModelManager:
    """Manage model loading and unloading through Ollama."""

    def __init__(self, client: OllamaClient):
        self.client = client

    def list_available(self) -> list[dict]:
        """List all installed models."""
        return self.client.list_models()

    def list_loaded(self) -> list[dict]:
        """List models currently loaded in memory."""
        return self.client.list_running_models()

    def is_loaded(self, model: str) -> bool:
        """Check whether a model is currently loaded."""
        return any(
            item["name"] == model
            for item in self.list_loaded()
        )

    def load_model(
        self,
        model: str,
        keep_alive: str = "10m",
    ) -> dict:
        """Load a model through a minimal generation request."""
        result = self.client.generate(
            model=model,
            prompt="Réponds uniquement par OK.",
            options={
                "temperature": 0,
                "seed": 42,
                "num_predict": 8,
            },
            think=False,
            keep_alive=keep_alive,
        )

        if not self.is_loaded(model):
            raise RuntimeError(
                f"Model '{model}' was not found in Ollama's loaded models."
            )

        return result

    def unload_model(self, model: str) -> dict:
        """Unload a model from memory."""
        result = self.client.generate(
            model=model,
            prompt="",
            keep_alive=0,
        )

        if self.is_loaded(model):
            raise RuntimeError(
                f"Model '{model}' is still loaded after unload request."
            )

        return result
