"""Wiring tests for the native Ollama client: URL normalization, model resolution and
config -> client construction (spec D10, D13, D14; tests 27-29, 32-35).

Split from test_ollama_chat_client.py to keep both files under 500 lines (spec delta).
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml
from graphiti_core.llm_client.config import ModelSize

from src.config.llm_config import GraphitiLLMConfig
from src.config_loader import config_loader
from src.initialization.graphiti_client import _create_enhanced_ollama_client
from src.ollama_client import (
    DEFAULT_OLLAMA_LLM_MODEL,
    OllamaClient,
    native_root,
)
from tests.ollama_harness import two_messages

SHIPPED_YAML = Path(__file__).parent.parent / "config" / "providers" / "ollama.yml"


@pytest.fixture
def provider_dir(tmp_path, monkeypatch):
    """Point config_loader at a temp config dir; returns a writer for ollama.yml."""
    (tmp_path / "providers").mkdir()
    monkeypatch.setattr(config_loader, "config_dir", tmp_path)
    for var in (
        "OLLAMA_BASE_URL",
        "OLLAMA_LLM_MODEL",
        "LLM_TEMPERATURE",
        "LLM_MAX_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("USE_OLLAMA", "true")

    def write(llm: dict) -> None:
        (tmp_path / "providers" / "ollama.yml").write_text(yaml.dump({"llm": llm}))

    return write


class TestNativeRoot:
    @pytest.mark.parametrize(
        "base_url, expected",
        [
            (None, "http://localhost:11434"),
            ("", "http://localhost:11434"),
            ("http://h:11434", "http://h:11434"),
            ("http://h:11434/", "http://h:11434"),
            ("http://h:11434/v1", "http://h:11434"),
            ("http://h:11434/v1/", "http://h:11434"),
            ("http://v1host:11434/v1", "http://v1host:11434"),
        ],
    )
    def test_27_native_root_normalizes_base_url(self, base_url, expected):
        assert native_root(base_url) == expected

    async def test_28_health_validator_receives_normalized_root(self, make_client):
        client, _ = make_client(base_url="http://h:11434/v1")

        assert client._health_validator.base_url == "http://h:11434"


class TestModelResolution:
    @pytest.mark.parametrize(
        "kwargs, call, expected",
        [
            ({"model": "main", "small_model": "tiny"}, {"model": "x"}, "x"),
            (
                {"model": "main", "small_model": "tiny"},
                {"model_size": ModelSize.small},
                "tiny",
            ),
            (
                {"model": "main", "small_model": None},
                {"model_size": ModelSize.small},
                "main",
            ),
            ({"model": "main", "small_model": "tiny"}, {}, "main"),
        ],
        ids=["kwarg-wins", "small-model", "small-falls-back-to-model", "medium"],
    )
    async def test_29_resolves_model_for_request(
        self, make_client, kwargs, call, expected
    ):
        client, rec = make_client(**kwargs)

        await client._generate_response(two_messages(), **call)

        assert rec.bodies[0]["model"] == expected

    async def test_29b_falls_back_to_default_model_when_none_configured(
        self, make_client
    ):
        client, rec = make_client(model=None)

        await client._generate_response(two_messages())

        assert rec.bodies[0]["model"] == DEFAULT_OLLAMA_LLM_MODEL == "gemma4:12b"


class TestConfigWiring:
    def test_32_yaml_request_timeout_is_loaded(self, provider_dir):
        provider_dir({"model": "m", "request_timeout": 120})

        config = GraphitiLLMConfig.from_yaml_and_env()

        assert config.ollama_request_timeout == 120

    def test_32b_missing_model_uses_ollama_default(self, provider_dir):
        provider_dir({"temperature": 0.2})

        config = GraphitiLLMConfig.from_yaml_and_env()

        assert config.ollama_llm_model == "gemma4:12b"
        assert config.ollama_request_timeout == 300.0

    def test_33_create_client_passes_every_config_field(self):
        client = _client_from(_custom_config().create_client())

        _assert_custom_fields(client)

    def test_34_enhanced_factory_matches_create_client(self):
        graphiti_config = SimpleNamespace(llm=_custom_config())

        client = _create_enhanced_ollama_client(cast(Any, graphiti_config))

        _assert_custom_fields(_client_from(client))

    def test_34b_from_env_ollama_branch_loads_timeout_and_parameters_from_yaml(
        self, provider_dir
    ):
        provider_dir({"request_timeout": 120, "model_parameters": {"num_ctx": 8192}})

        config = GraphitiLLMConfig.from_env()

        assert config.ollama_request_timeout == 120
        assert config.ollama_model_parameters == {"num_ctx": 8192}
        assert config.ollama_llm_model == "gemma4:12b"

    def test_35_provider_type_is_ollama(self):
        assert OllamaClient()._get_provider_type() == "ollama"

    def test_shipped_yaml_matches_the_config_surface(self):
        llm = cast(dict, yaml.safe_load(SHIPPED_YAML.read_text()))["llm"]

        assert llm["model"] == "gemma4:12b"
        assert llm["max_tokens"] == 8192
        assert llm["request_timeout"] == 300
        assert llm["model_parameters"]["num_ctx"] == 16384
        assert llm["model_parameters"]["num_predict"] == 8192


def _custom_config() -> GraphitiLLMConfig:
    # Every value differs from both the code defaults and the shipped YAML.
    return GraphitiLLMConfig(
        provider="ollama",
        ollama_llm_model="m1",
        temperature=0.4,
        max_tokens=2048,
        ollama_base_url="http://h:1234/v1",
        ollama_model_parameters={"num_ctx": 8192},
        ollama_request_timeout=120.0,
    )


def _client_from(client: object) -> OllamaClient:
    assert isinstance(client, OllamaClient)
    return client


def _assert_custom_fields(client: OllamaClient) -> None:
    assert client.model == "m1"
    assert client.small_model == "m1"
    assert client.temperature == 0.4
    assert client.max_tokens == 2048
    assert client.ollama_root == "http://h:1234"
    assert client.model_parameters == {"num_ctx": 8192}
    assert client.request_timeout == 120.0
