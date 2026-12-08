from ollama_benchmark.model_manager import ModelManager


class FakeOllamaClient:
    def __init__(self):
        self.loaded_models = []
        self.generate_calls = []

    def list_running_models(self):
        return self.loaded_models

    def list_models(self):
        return [{"name": "gemma4:latest"}]

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)

        if kwargs.get("keep_alive") == 0:
            self.loaded_models = []
        else:
            self.loaded_models = [{"name": kwargs["model"]}]

        return {"response": "OK", "load_duration": 100}


def test_list_available():
    client = FakeOllamaClient()
    manager = ModelManager(client)

    assert manager.list_available() == [{"name": "gemma4:latest"}]


def test_list_loaded():
    client = FakeOllamaClient()
    client.loaded_models = [{"name": "gemma4:latest"}]
    manager = ModelManager(client)

    assert manager.list_loaded() == client.loaded_models


def test_is_loaded():
    client = FakeOllamaClient()
    client.loaded_models = [{"name": "gemma4:latest"}]
    manager = ModelManager(client)

    assert manager.is_loaded("gemma4:latest")
    assert not manager.is_loaded("qwen3.5:9b")


def test_load_model():
    client = FakeOllamaClient()
    manager = ModelManager(client)

    result = manager.load_model("gemma4:latest")

    assert result["response"] == "OK"
    assert manager.is_loaded("gemma4:latest")
    assert client.generate_calls[0]["keep_alive"] == "10m"
    assert client.generate_calls[0]["think"] is False


def test_unload_model():
    client = FakeOllamaClient()
    client.loaded_models = [{"name": "gemma4:latest"}]
    manager = ModelManager(client)

    manager.unload_model("gemma4:latest")

    assert not manager.is_loaded("gemma4:latest")
    assert client.generate_calls[0]["keep_alive"] == 0


def test_load_model_failure():
    class FailingClient(FakeOllamaClient):
        def generate(self, **kwargs):
            return {"response": "OK"}

    manager = ModelManager(FailingClient())

    try:
        manager.load_model("gemma4:latest")
        assert False, "RuntimeError expected"
    except RuntimeError:
        pass
