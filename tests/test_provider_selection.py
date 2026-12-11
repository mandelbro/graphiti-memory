"""Batch 1 (spec tests 1-12a): per-role provider selection precedence.

Spec: docs/discovery/independent-llm-embedder-providers.md, D2-D4 and E1/E10.
"""

import argparse
import logging

import pytest

from src.config.provider_selection import resolve_provider
from src.initialization.server_setup import build_parser

pytestmark = pytest.mark.unit

VALID = "ollama, openai, azure_openai"


def _args(**kwargs) -> argparse.Namespace:
    """Start from the real parser's defaults so tests can't drift from the CLI shape."""
    namespace = build_parser().parse_args([])
    for key in ("llm_provider", "embedder_provider", "use_ollama"):
        setattr(namespace, key, None)  # present-but-None, also before the flags exist
    for key, value in kwargs.items():
        setattr(namespace, key, value)
    return namespace


def _warnings(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


def _write_local_models(config_dir, text: str) -> None:
    (config_dir / "models.local.yml").write_text(text)


def _alias_warnings(caplog) -> list[logging.LogRecord]:
    return [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING and "USE_OLLAMA" in r.getMessage()
    ]


def test_1_nothing_set_resolves_both_roles_to_ollama(provider_env, caplog):
    with caplog.at_level(logging.DEBUG):
        assert resolve_provider("llm") == "ollama"
        assert resolve_provider("embedder") == "ollama"

    assert _warnings(caplog) == []


def test_1b_parser_defaults_of_none_resolve_to_ollama(provider_env, caplog):
    with caplog.at_level(logging.DEBUG):
        assert resolve_provider("llm", _args()) == "ollama"
        assert resolve_provider("embedder", _args()) == "ollama"

    assert _warnings(caplog) == []


def test_1c_none_cli_use_ollama_does_not_shadow_env_alias(provider_env, monkeypatch):
    monkeypatch.setenv("USE_OLLAMA", "false")

    assert resolve_provider("llm", _args()) == "openai"
    assert resolve_provider("embedder", _args()) == "openai"


def test_2_models_local_yml_selects_one_role_only(provider_env):
    _write_local_models(provider_env, "llm:\n  provider: openai\n")

    assert resolve_provider("llm") == "openai"
    assert resolve_provider("embedder") == "ollama"


def test_3_env_var_beats_models_local_yml(provider_env, monkeypatch):
    _write_local_models(provider_env, "embedder:\n  provider: ollama\n")
    monkeypatch.setenv("EMBEDDER_PROVIDER", "openai")

    assert resolve_provider("embedder") == "openai"


def test_4_cli_flag_beats_env_var(provider_env, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")

    assert resolve_provider("llm", _args(llm_provider="ollama")) == "ollama"


def test_5_empty_env_var_is_treated_as_unset(provider_env, monkeypatch):
    _write_local_models(provider_env, "llm:\n  provider: openai\n")
    monkeypatch.setenv("LLM_PROVIDER", "")

    assert resolve_provider("llm") == "openai"


def test_6_use_ollama_false_alone_selects_openai_with_one_warning(
    provider_env, monkeypatch, caplog
):
    monkeypatch.setenv("USE_OLLAMA", "false")

    with caplog.at_level(logging.WARNING):
        assert resolve_provider("llm") == "openai"
        assert resolve_provider("embedder") == "openai"

    warnings = _alias_warnings(caplog)
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "LLM_PROVIDER" in message
    assert "EMBEDDER_PROVIDER" in message


def test_7_use_ollama_false_with_azure_endpoint_selects_azure(
    provider_env, monkeypatch
):
    monkeypatch.setenv("USE_OLLAMA", "false")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://azure.test")

    assert resolve_provider("llm") == "azure_openai"
    assert resolve_provider("embedder") == "azure_openai"


def test_7b_embedder_alias_checks_embedding_endpoint_first(provider_env, monkeypatch):
    monkeypatch.setenv("USE_OLLAMA", "false")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_ENDPOINT", "https://azure-embed.test")

    assert resolve_provider("llm") == "openai"
    assert resolve_provider("embedder") == "azure_openai"


def test_8_alias_only_applies_to_roles_left_unset(provider_env, monkeypatch):
    monkeypatch.setenv("USE_OLLAMA", "false")
    _write_local_models(provider_env, "embedder:\n  provider: ollama\n")

    assert resolve_provider("llm") == "openai"
    assert resolve_provider("embedder") == "ollama"


def test_9_cli_use_ollama_beats_env_use_ollama(provider_env, monkeypatch):
    monkeypatch.setenv("USE_OLLAMA", "true")

    assert resolve_provider("llm", _args(use_ollama=False)) == "openai"
    assert resolve_provider("embedder", _args(use_ollama=False)) == "openai"


@pytest.mark.parametrize("value", ["1", ""])
def test_10_use_ollama_values_other_than_true_take_the_false_path(
    provider_env, monkeypatch, value
):
    monkeypatch.setenv("USE_OLLAMA", value)

    assert resolve_provider("llm") == "openai"
    assert resolve_provider("embedder") == "openai"


def test_10b_use_ollama_true_is_case_insensitive_and_selects_ollama(
    provider_env, monkeypatch
):
    monkeypatch.setenv("USE_OLLAMA", "TRUE")

    assert resolve_provider("llm") == "ollama"


def test_11_committed_models_yml_alone_falls_through_to_default(provider_env, caplog):
    assert (provider_env / "models.yml").exists()
    assert not (provider_env / "models.local.yml").exists()

    with caplog.at_level(logging.DEBUG):
        assert resolve_provider("llm") == "ollama"
        assert resolve_provider("embedder") == "ollama"

    # An intentionally comment-only models.yml is not "malformed" (E7): no WARNING.
    assert _warnings(caplog) == []


def test_2b_models_local_yml_beats_models_yml(provider_env):
    (provider_env / "models.yml").write_text("llm:\n  provider: openai\n")
    _write_local_models(provider_env, "llm:\n  provider: ollama\n")

    assert resolve_provider("llm") == "ollama"


def test_8b_alias_is_not_used_when_both_roles_are_set_explicitly(
    provider_env, monkeypatch, caplog
):
    monkeypatch.setenv("USE_OLLAMA", "false")
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("EMBEDDER_PROVIDER", "ollama")

    with caplog.at_level(logging.WARNING):
        assert resolve_provider("llm") == "ollama"
        assert resolve_provider("embedder") == "ollama"

    assert _alias_warnings(caplog) == []


@pytest.mark.parametrize("role", ["llm", "embedder"])
@pytest.mark.parametrize("source", ["cli", "env", "models.local.yml", "models.yml"])
def test_12_unknown_provider_error_names_role_value_source_and_valid_values(
    provider_env, monkeypatch, role, source
):
    args = None
    if source == "cli":
        args = _args(**{f"{role}_provider": "bedrock"})
    elif source == "env":
        monkeypatch.setenv(f"{role.upper()}_PROVIDER", "bedrock")
    else:
        (provider_env / source).write_text(f"{role}:\n  provider: bedrock\n")

    with pytest.raises(ValueError) as exc:
        resolve_provider(role, args)

    message = str(exc.value)
    assert role in message
    assert "bedrock" in message
    labels = {
        "cli": f"--{role}-provider",
        "env": f"{role.upper()}_PROVIDER",
        "models.local.yml": "models.local.yml",
        "models.yml": "models.yml",
    }
    assert labels[source] in message
    for other, label in labels.items():
        if other != source:
            assert label not in message, f"message wrongly names {other}: {message}"
    assert VALID in message


def test_12a_shadowed_invalid_tier_is_not_an_error(provider_env, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")

    assert resolve_provider("llm", _args(llm_provider="ollama")) == "ollama"
