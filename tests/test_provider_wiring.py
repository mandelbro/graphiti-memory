"""Batch 5 (spec tests 40-43, 45): wiring and compatibility (D8, D10, D11).

Spec: docs/discovery/independent-llm-embedder-providers.md.
"""

from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest
import yaml
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.llm_client.openai_client import OpenAIClient

from src.config.embedder_config import GraphitiEmbedderConfig
from src.config.llm_config import GraphitiLLMConfig
from src.config.server_config import GraphitiConfig
from src.initialization import graphiti_client
from src.initialization.server_setup import build_parser

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parent.parent
FAKE_KEY = "test-key-" + "wiring"


@pytest.fixture
def mixed_env(provider_env, monkeypatch):
    """A key is present so an openai LLM validates; selection is done per test."""
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    return provider_env


def test_40_detect_ollama_configuration_is_gone():
    assert not hasattr(graphiti_client, "_detect_ollama_configuration")


async def test_40b_openai_llm_with_an_ollama_port_url_still_builds_an_openai_client(
    mixed_env, monkeypatch
):
    graphiti = MagicMock()
    monkeypatch.setattr(graphiti_client, "Graphiti", graphiti)
    config = GraphitiConfig(
        llm=GraphitiLLMConfig(
            provider="openai", api_key=FAKE_KEY, base_url="http://localhost:11434/v1"
        ),
        embedder=GraphitiEmbedderConfig(provider="ollama"),
    )

    await graphiti_client.create_graphiti_client(config)

    llm_client = graphiti.call_args.kwargs["llm_client"]
    assert isinstance(llm_client, OpenAIClient)
    assert "11434" in str(llm_client.client.base_url)


@pytest.mark.parametrize("provider", ["ollama", "openai", "azure_openai"])
async def test_39_dummy_cross_encoder_is_installed_for_every_llm_provider(
    mixed_env, monkeypatch, provider
):
    monkeypatch.setenv("LLM_PROVIDER", provider)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://az.test")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT_NAME", "deploy")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-10-21")
    graphiti = MagicMock()
    monkeypatch.setattr(graphiti_client, "Graphiti", graphiti)
    config = GraphitiConfig.from_yaml_and_env()

    await graphiti_client.create_graphiti_client(config)

    cross_encoder = graphiti.call_args.kwargs.get("cross_encoder")
    # Never None: graphiti would otherwise construct its OpenAIRerankerClient.
    assert isinstance(cross_encoder, CrossEncoderClient)
    assert not isinstance(cross_encoder, OpenAIRerankerClient)
    assert await cross_encoder.rank("q", ["a", "b"]) == [("a", 1.0), ("b", 0.99)]


def _via_cli(monkeypatch):
    args = build_parser().parse_args(
        ["--llm-provider", "openai", "--embedder-provider", "ollama"]
    )
    return GraphitiConfig.from_cli_and_env(args)


def _via_env(entry_point):
    def build(monkeypatch):
        monkeypatch.setenv("LLM_PROVIDER", "openai")
        monkeypatch.setenv("EMBEDDER_PROVIDER", "ollama")
        return entry_point()

    return build


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(_via_cli, id="from_cli_and_env-flags"),
        pytest.param(
            _via_env(GraphitiConfig.from_yaml_and_env), id="from_yaml_and_env"
        ),
        pytest.param(_via_env(GraphitiConfig.from_env), id="from_env"),
    ],
)
def test_41_roles_select_independently_from_every_entry_point(
    mixed_env, monkeypatch, build
):
    config = build(monkeypatch)

    assert config.llm.provider == "openai"
    assert config.embedder.provider == "ollama"


def test_41b_provider_flags_exist_default_to_none_and_restrict_choices():
    parsed = build_parser().parse_args([])
    assert parsed.llm_provider is None
    assert parsed.embedder_provider is None

    for flag in ("--llm-provider", "--embedder-provider"):
        with pytest.raises(SystemExit):
            build_parser().parse_args([flag, "bedrock"])
    azure = build_parser().parse_args(["--llm-provider", "azure_openai"])
    assert azure.llm_provider == "azure_openai"


def test_42_from_env_model_name_overrides_the_openai_llm_model(mixed_env, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("MODEL_NAME", "gpt-x")

    assert GraphitiConfig.from_env().llm.model == "gpt-x"


@pytest.mark.parametrize("provider", ["ollama", "openai", "azure_openai"])
@pytest.mark.parametrize("config_cls", [GraphitiLLMConfig, GraphitiEmbedderConfig])
def test_43_use_ollama_mirrors_provider_and_is_read_only(config_cls, provider):
    config = config_cls(provider=provider)

    assert config.use_ollama is (provider == "ollama")
    with pytest.raises((AttributeError, ValueError)):
        config.use_ollama = not config.use_ollama  # type: ignore[misc]


def test_45_compose_selects_providers_per_role_and_drops_use_ollama():
    compose = cast(dict, yaml.safe_load((REPO / "docker-compose.yml").read_text()))
    lines = [
        line
        for service in compose["services"].values()
        for line in service.get("environment", [])
    ]

    assert not any(line.startswith("USE_OLLAMA") for line in lines)
    assert "LLM_PROVIDER=${LLM_PROVIDER:-}" in lines
    assert "EMBEDDER_PROVIDER=${EMBEDDER_PROVIDER:-}" in lines
    assert "OLLAMA_EMBEDDING_DIM=1024" in lines  # Batch 8: the new default
