"""Batch 2 (spec tests 13-20): trust boundary and settings that become live.

Spec: docs/discovery/independent-llm-embedder-providers.md, D5, D6, section 4.
Clients are built for real but never contacted; assertions inspect the SDK clients.
"""

import logging
from typing import cast

import pytest
import yaml
from graphiti_core.embedder.azure_openai import AzureOpenAIEmbedderClient
from graphiti_core.embedder.openai import OpenAIEmbedder
from graphiti_core.llm_client.openai_client import OpenAIClient
from openai import AsyncAzureOpenAI

from src.config.embedder_config import GraphitiEmbedderConfig
from src.config.llm_config import GraphitiLLMConfig
from src.initialization.server_setup import build_parser

pytestmark = pytest.mark.unit

SENTINEL_KEY = "sk-SENTINEL-never-log"
YAML_URL = "https://yaml.test/v1"
ENV_URL = "https://env.test/v1"
OPENAI_DEFAULT = "https://api.openai.com/v1"


def _write_local(config_dir, provider: str, text: str) -> None:
    (config_dir / "providers" / f"{provider}.local.yml").write_text(text)


@pytest.fixture
def openai_roles(provider_env, monkeypatch):
    """Both roles select openai with a dummy key; returns the temp config dir."""
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDER_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", SENTINEL_KEY)
    return provider_env


def _warnings_with(caplog, *needles: str) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and all(n in r.getMessage() for n in needles)
    ]


def _logged_at_info(caplog, needle: str) -> bool:
    """True if an operator-visible (INFO or higher) record contains the text."""
    return any(
        r.levelno >= logging.INFO and needle in r.getMessage() for r in caplog.records
    )


def _llm_client() -> OpenAIClient:
    client = GraphitiLLMConfig.from_yaml_and_env().create_client()
    assert isinstance(client, OpenAIClient)
    return client


def _embedder() -> OpenAIEmbedder:
    client = GraphitiEmbedderConfig.from_yaml_and_env().create_client()
    assert isinstance(client, OpenAIEmbedder)
    return client


def test_13_env_base_url_wins_over_yaml_and_conflict_is_warned_once(
    openai_roles, monkeypatch, caplog
):
    _write_local(openai_roles, "openai", f"llm:\n  base_url: {YAML_URL}\n")
    monkeypatch.setenv("OPENAI_BASE_URL", ENV_URL)

    with caplog.at_level(logging.DEBUG):
        client = _llm_client()

    assert str(client.client.base_url) == f"{ENV_URL}/"
    assert len(_warnings_with(caplog, YAML_URL, ENV_URL)) == 1
    assert SENTINEL_KEY not in caplog.text


def test_14_yaml_base_url_is_used_and_logged_when_env_is_unset(openai_roles, caplog):
    _write_local(openai_roles, "openai", f"llm:\n  base_url: {YAML_URL}\n")

    with caplog.at_level(logging.DEBUG):
        client = _llm_client()

    assert str(client.client.base_url) == f"{YAML_URL}/"
    assert _logged_at_info(caplog, YAML_URL)
    assert SENTINEL_KEY not in caplog.text


def test_15_sdk_default_is_logged_when_no_base_url_is_configured(openai_roles, caplog):
    with caplog.at_level(logging.DEBUG):
        client = _llm_client()

    assert str(client.client.base_url) == f"{OPENAI_DEFAULT}/"
    assert _logged_at_info(caplog, f"{OPENAI_DEFAULT} (SDK default)")
    assert SENTINEL_KEY not in caplog.text


def test_15b_committed_openai_yml_has_no_active_base_url_or_dimension():
    from tests.conftest import _REPO_CONFIG

    committed = cast(
        dict, yaml.safe_load((_REPO_CONFIG / "providers" / "openai.yml").read_text())
    )

    for section in ("llm", "embedder"):
        assert "base_url" not in committed[section]
    assert "dimension" not in committed["embedder"]


def test_16_embedder_resolves_and_logs_yaml_base_url_the_same_way(openai_roles, caplog):
    _write_local(openai_roles, "openai", f"embedder:\n  base_url: {YAML_URL}\n")

    with caplog.at_level(logging.DEBUG):
        embedder = _embedder()

    assert str(embedder.client.base_url) == f"{YAML_URL}/"
    assert _logged_at_info(caplog, YAML_URL)
    assert SENTINEL_KEY not in caplog.text


def test_16b_embedder_env_base_url_wins_over_yaml(openai_roles, monkeypatch):
    _write_local(openai_roles, "openai", f"embedder:\n  base_url: {YAML_URL}\n")
    monkeypatch.setenv("OPENAI_BASE_URL", ENV_URL)

    assert str(_embedder().client.base_url) == f"{ENV_URL}/"


@pytest.mark.parametrize(
    "provider, local_yaml, env, expected_dim",
    [
        ("openai", "embedder:\n  dimension: 1024\n", {}, 1024),
        ("openai", "embedder:\n  dimension: 3072\n", {}, 3072),
        ("openai", None, {"EMBEDDING_DIM": "512"}, 512),
        ("openai", None, {}, 1024),
        ("ollama", "embedder:\n  dimension: 512\n", {}, 512),
        (
            "ollama",
            "embedder:\n  dimension: 768\n",
            {"OLLAMA_EMBEDDING_DIM": "384"},
            384,
        ),
    ],
    ids=[
        "openai-yaml-1024",
        "openai-yaml-3072",
        "openai-env-EMBEDDING_DIM",
        "openai-committed-default",
        "ollama-yaml-only",
        "ollama-env-over-yaml",
    ],
)
def test_17_embedding_dim_resolution(
    provider_env, monkeypatch, provider, local_yaml, env, expected_dim
):
    monkeypatch.setenv("EMBEDDER_PROVIDER", provider)
    monkeypatch.setenv("OPENAI_API_KEY", SENTINEL_KEY)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    if local_yaml:
        _write_local(provider_env, provider, local_yaml)

    embedder = GraphitiEmbedderConfig.from_yaml_and_env().create_client()

    assert isinstance(embedder, OpenAIEmbedder)
    assert embedder.config.embedding_dim == expected_dim


@pytest.fixture
def azure_embedder_env(provider_env, monkeypatch):
    monkeypatch.setenv("EMBEDDER_PROVIDER", "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_ENDPOINT", "https://az.test")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME", "emb-deploy")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_API_VERSION", "2024-10-21")
    monkeypatch.setenv("OPENAI_API_KEY", SENTINEL_KEY)
    return provider_env


def test_17_azure_with_dimension_wraps_azure_client_in_openai_embedder(
    azure_embedder_env,
):
    _write_local(azure_embedder_env, "azure_openai", "embedder:\n  dimension: 1536\n")

    embedder = GraphitiEmbedderConfig.from_yaml_and_env().create_client()

    assert isinstance(embedder, OpenAIEmbedder)
    assert embedder.config.embedding_dim == 1536
    assert isinstance(embedder.client, AsyncAzureOpenAI)


def test_17_azure_committed_files_only_keeps_untruncated_azure_client(
    azure_embedder_env,
):
    embedder = GraphitiEmbedderConfig.from_yaml_and_env().create_client()

    assert isinstance(embedder, AzureOpenAIEmbedderClient)


def test_18_yaml_dimension_conflicting_with_embedding_dim_env_warns_once(
    openai_roles, monkeypatch, caplog
):
    _write_local(openai_roles, "openai", "embedder:\n  dimension: 1024\n")
    monkeypatch.setenv("EMBEDDING_DIM", "3072")

    with caplog.at_level(logging.WARNING):
        _embedder()

    assert len(_warnings_with(caplog, "1024", "3072")) == 1


@pytest.mark.parametrize(
    "yaml_dim, env_dim",
    [(3072, None), (1024, "1024")],
    ids=["env-unset", "env-equal"],
)
def test_18b_no_dimension_warning_when_env_is_unset_or_equal(
    openai_roles, monkeypatch, caplog, yaml_dim, env_dim
):
    _write_local(openai_roles, "openai", f"embedder:\n  dimension: {yaml_dim}\n")
    if env_dim:
        monkeypatch.setenv("EMBEDDING_DIM", env_dim)

    with caplog.at_level(logging.WARNING):
        _embedder()

    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_19_mixed_providers_do_not_leak_urls_between_roles(provider_env, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDER_PROVIDER", "ollama")
    monkeypatch.setenv("OPENAI_API_KEY", SENTINEL_KEY)
    monkeypatch.setenv("OPENAI_BASE_URL", ENV_URL)

    llm = _llm_client()
    embedder = _embedder()

    assert str(llm.client.base_url) == f"{ENV_URL}/"
    assert "11434" not in str(llm.client.base_url)
    assert str(embedder.client.base_url) == "http://localhost:11434/v1/"
    assert ENV_URL not in str(embedder.client.base_url)
    # Trust boundary: the OpenAI key must never be sent to the Ollama host.
    assert embedder.client.api_key != SENTINEL_KEY
    assert llm.client.api_key == SENTINEL_KEY


def test_20_use_ollama_false_loads_openai_settings_not_ollama_names(
    provider_env, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", SENTINEL_KEY)
    args = build_parser().parse_args(["--use-ollama", "false"])

    config = GraphitiLLMConfig.from_cli_and_env(args)
    client = config.create_client()

    assert isinstance(client, OpenAIClient)
    assert client.model == "gpt-5-mini"
    assert client.client.api_key == SENTINEL_KEY
