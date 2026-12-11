"""Batch 4 (spec tests 29-33): credential and configuration errors at config load.

Spec: docs/discovery/independent-llm-embedder-providers.md, D10, E2/E3/E4/E7/E11.
Errors surface from the config entry points, before Neo4j is touched.
"""

import logging

import pytest

from src.config.embedder_config import GraphitiEmbedderConfig
from src.config.llm_config import GraphitiLLMConfig
from src.config.server_config import GraphitiConfig
from src.initialization.server_setup import build_parser

pytestmark = pytest.mark.unit

ROLES = ["llm", "embedder"]


def _from_cli():
    return GraphitiConfig.from_cli_and_env(build_parser().parse_args([]))


# D10: all three entry points fail at config load, including the one the server uses.
ENTRY_POINTS = [
    pytest.param(_from_cli, id="from_cli_and_env"),
    pytest.param(GraphitiConfig.from_yaml_and_env, id="from_yaml_and_env"),
    pytest.param(GraphitiConfig.from_env, id="from_env"),
]


def _select(monkeypatch, role: str, provider: str) -> None:
    monkeypatch.setenv(f"{role.upper()}_PROVIDER", provider)


def _azure_embedder_dimension(config_dir) -> None:
    # E17 (Revision 6): an azure embedder must set its dimension explicitly.
    (config_dir / "providers" / "azure_openai.local.yml").write_text(
        "embedder:\n  dimension: 1536\n"
    )


@pytest.mark.parametrize("entry_point", ENTRY_POINTS)
@pytest.mark.parametrize("role", ROLES)
@pytest.mark.parametrize("key", [None, "abc"], ids=["unset", "docker-placeholder"])
def test_29_openai_role_without_a_real_key_fails_at_config_load(
    provider_env, monkeypatch, role, key, entry_point
):
    _select(monkeypatch, role, "openai")
    if key is not None:
        monkeypatch.setenv("OPENAI_API_KEY", key)

    with pytest.raises(ValueError) as exc:
        entry_point()

    message = str(exc.value)
    assert role in message
    assert "OPENAI_API_KEY" in message
    assert "missing" in message.lower() or "placeholder" in message.lower()


def test_29a_a_shadowed_openai_role_without_a_key_is_not_validated(
    provider_env, monkeypatch
):
    monkeypatch.setenv("LLM_PROVIDER", "openai")  # no OPENAI_API_KEY anywhere
    args = build_parser().parse_args([])
    args.llm_provider = "ollama"

    config = GraphitiConfig.from_cli_and_env(args)

    assert config.llm.provider == "ollama"


@pytest.mark.parametrize(
    "role, env_var",
    [
        ("llm", "AZURE_OPENAI_DEPLOYMENT_NAME"),
        ("embedder", "AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME"),
    ],
)
def test_30_azure_role_without_a_deployment_name_names_the_env_var(
    provider_env, monkeypatch, role, env_var
):
    _select(monkeypatch, role, "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://az.test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")

    with pytest.raises(ValueError, match=env_var) as exc:
        GraphitiConfig.from_yaml_and_env()

    assert role in str(exc.value)


def test_30b_embedder_falls_back_to_the_llm_deployment_name(provider_env, monkeypatch):
    _azure_embedder_dimension(provider_env)
    _select(monkeypatch, "embedder", "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://az.test")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT_NAME", "shared-deployment")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")

    config = GraphitiConfig.from_yaml_and_env()

    assert config.embedder.azure_openai_deployment_name == "shared-deployment"


@pytest.fixture
def azure_without_credentials(provider_env, monkeypatch):
    _azure_embedder_dimension(provider_env)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://az.test")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT_NAME", "deploy")


@pytest.mark.parametrize("role", ROLES)
def test_31_azure_role_with_no_key_and_no_managed_identity_raises(
    azure_without_credentials, monkeypatch, role
):
    _select(monkeypatch, role, "azure_openai")

    with pytest.raises(ValueError) as exc:
        GraphitiConfig.from_yaml_and_env()

    assert role in str(exc.value)


def test_31b_embedder_create_client_never_returns_none(azure_without_credentials):
    config = GraphitiEmbedderConfig(
        provider="azure_openai",
        azure_openai_endpoint="https://az.test",
        azure_openai_deployment_name="deploy",
        api_key=None,
        azure_openai_use_managed_identity=False,
    )

    with pytest.raises(ValueError):
        config.create_client()


def test_31c_openai_embedder_create_client_never_returns_none(provider_env):
    config = GraphitiEmbedderConfig(provider="openai", api_key=None)

    with pytest.raises(ValueError):
        config.create_client()


@pytest.mark.parametrize("role", ROLES)
def test_31d_managed_identity_needs_no_key(
    azure_without_credentials, monkeypatch, role
):
    _select(monkeypatch, role, "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_USE_MANAGED_IDENTITY", "true")

    config = GraphitiConfig.from_yaml_and_env()

    assert getattr(config, role).provider == "azure_openai"


def test_31e_embedder_accepts_its_own_api_key_without_openai_api_key(
    azure_without_credentials, monkeypatch
):
    _select(monkeypatch, "embedder", "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_API_KEY", "az-embed-key")

    config = GraphitiConfig.from_yaml_and_env()

    assert config.embedder.api_key == "az-embed-key"


@pytest.mark.parametrize(
    "role, missing_var",
    [
        ("llm", "AZURE_OPENAI_ENDPOINT"),
        ("embedder", "AZURE_OPENAI_EMBEDDING_ENDPOINT"),
    ],
)
def test_32_azure_role_without_an_endpoint_names_the_missing_variable(
    provider_env, monkeypatch, role, missing_var
):
    _select(monkeypatch, role, "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT_NAME", "deploy")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME", "deploy")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-real")

    with pytest.raises(ValueError) as exc:
        GraphitiConfig.from_yaml_and_env()

    assert missing_var in str(exc.value)
    assert role in str(exc.value)


def test_33_malformed_models_local_yml_warns_and_falls_through(
    provider_env, monkeypatch, caplog
):
    from src.config.provider_selection import resolve_provider

    (provider_env / "models.yml").write_text("llm:\n  provider: openai\n")
    (provider_env / "models.local.yml").write_text("llm: [unclosed\n  : :\n")

    with caplog.at_level(logging.WARNING):
        assert resolve_provider("llm") == "openai"
        assert resolve_provider("embedder") == "ollama"

    assert any(
        r.levelno == logging.WARNING and "models.local.yml" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.parametrize("config_cls", [GraphitiLLMConfig, GraphitiEmbedderConfig])
def test_33b_validate_credentials_is_public_and_passes_for_ollama(
    provider_env, config_cls
):
    config_cls.from_yaml_and_env().validate_credentials()


AZURE_OK = {
    "azure_openai_endpoint": "https://az.test",
    "azure_openai_deployment_name": "deploy",
    "api_key": "az-key",
}


@pytest.mark.parametrize(
    "config_cls, role, fields, needle",
    [
        # E2
        (
            GraphitiLLMConfig,
            "llm",
            {"provider": "openai", "api_key": None},
            "OPENAI_API_KEY",
        ),
        (
            GraphitiLLMConfig,
            "llm",
            {"provider": "openai", "api_key": "abc"},
            "OPENAI_API_KEY",
        ),
        (
            GraphitiEmbedderConfig,
            "embedder",
            {"provider": "openai", "api_key": None},
            "OPENAI_API_KEY",
        ),
        # E3
        (
            GraphitiLLMConfig,
            "llm",
            {
                "provider": "azure_openai",
                **AZURE_OK,
                "azure_openai_deployment_name": None,
            },
            "AZURE_OPENAI_DEPLOYMENT_NAME",
        ),
        (
            GraphitiEmbedderConfig,
            "embedder",
            {
                "provider": "azure_openai",
                **AZURE_OK,
                "azure_openai_deployment_name": None,
            },
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME",
        ),
        # E4
        (
            GraphitiLLMConfig,
            "llm",
            {"provider": "azure_openai", **AZURE_OK, "api_key": None},
            "OPENAI_API_KEY",
        ),
        (
            GraphitiEmbedderConfig,
            "embedder",
            {"provider": "azure_openai", **AZURE_OK, "api_key": None},
            "OPENAI_API_KEY",
        ),
        # E11
        (
            GraphitiLLMConfig,
            "llm",
            {"provider": "azure_openai", **AZURE_OK, "azure_openai_endpoint": None},
            "AZURE_OPENAI_ENDPOINT",
        ),
        (
            GraphitiEmbedderConfig,
            "embedder",
            {"provider": "azure_openai", **AZURE_OK, "azure_openai_endpoint": None},
            "AZURE_OPENAI_EMBEDDING_ENDPOINT",
        ),
    ],
    ids=[
        "E2-llm-unset",
        "E2-llm-placeholder",
        "E2-embedder-unset",
        "E3-llm",
        "E3-embedder",
        "E4-llm",
        "E4-embedder",
        "E11-llm",
        "E11-embedder",
    ],
)
def test_33c_validate_credentials_itself_raises_for_each_error(
    provider_env, config_cls, role, fields, needle
):
    config = config_cls(**fields)

    with pytest.raises(ValueError) as exc:
        config.validate_credentials()

    assert role in str(exc.value)
    assert needle in str(exc.value)


@pytest.mark.parametrize("filename", ["models.local.yml", "models.yml"])
@pytest.mark.parametrize("role", ROLES)
def test_33d_wrong_shaped_models_section_is_an_error_naming_file_and_role(
    provider_env, role, filename
):
    from src.config.provider_selection import resolve_provider

    # `llm: openai` (a scalar, not a mapping) must not be silently ignored (E1).
    (provider_env / filename).write_text(f"{role}: openai\n")

    with pytest.raises(ValueError) as exc:
        resolve_provider(role)

    assert filename in str(exc.value)
    assert role in str(exc.value)
    other = "models.yml" if filename == "models.local.yml" else "models.local.yml"
    assert other not in str(exc.value)


def test_33e_wrong_shaped_section_under_a_winning_env_var_is_not_validated(
    provider_env, monkeypatch
):
    from src.config.provider_selection import resolve_provider

    (provider_env / "models.local.yml").write_text("llm: openai\n")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")

    assert resolve_provider("llm") == "ollama"


def test_33f_wrong_shaped_base_file_is_not_validated_when_local_file_wins(provider_env):
    from src.config.provider_selection import resolve_provider

    (provider_env / "models.local.yml").write_text("llm:\n  provider: openai\n")
    (provider_env / "models.yml").write_text("llm: openai\n")

    assert resolve_provider("llm") == "openai"
