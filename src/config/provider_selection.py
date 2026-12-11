"""Per-role provider selection (LLM and embedder).

Precedence per role, highest first: CLI flag, env var, models.local.yml,
models.yml, legacy USE_OLLAMA alias, default "ollama".
"""

import argparse
import logging
import os
from typing import Any, Literal, cast, get_args

from src.config_loader import config_loader

logger = logging.getLogger(__name__)

Provider = Literal["ollama", "openai", "azure_openai"]
Role = Literal["llm", "embedder"]

VALID_PROVIDERS: tuple[str, ...] = get_args(Provider)
DEFAULT_PROVIDER: Provider = "ollama"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"

_alias_warned = False


def _validated(role: Role, value: Any, source: str) -> Provider:
    normalized = str(value).strip().lower()
    if normalized not in VALID_PROVIDERS:
        raise ValueError(
            f"Unknown provider {str(value)!r} for the {role} role (from {source}). "
            f"Valid values: {', '.join(VALID_PROVIDERS)}"
        )
    return cast(Provider, normalized)


def _from_models_files(role: Role) -> tuple[Any, str] | None:
    """The first provider found for `role`, local file before committed file.

    A section that is present but not a mapping is an error only when it is reached,
    so a shadowed file is never validated (N1).
    """
    for filename in ("models.local.yml", "models.yml"):
        section = config_loader.load_yaml_config(filename).get(role)
        if section is None:
            continue
        if not isinstance(section, dict):
            raise ValueError(
                f"{filename}: '{role}' must be a mapping with a 'provider' key "
                f"(for example '{role}:\\n  provider: openai'), got {type(section).__name__}"
            )
        value = section.get("provider")
        if value is not None and str(value).strip():
            return value, filename
    return None


def _use_ollama_alias(args: argparse.Namespace | None) -> bool | None:
    """The legacy switch: True selects ollama; anything else is the false path."""
    cli_value = getattr(args, "use_ollama", None)
    if cli_value is not None:
        return bool(cli_value)
    env_value = os.environ.get("USE_OLLAMA")
    if env_value is None:
        return None
    return env_value.lower() == "true"


def _azure_endpoint_set(role: Role) -> bool:
    if role == "embedder" and os.environ.get("AZURE_OPENAI_EMBEDDING_ENDPOINT"):
        return True
    return bool(os.environ.get("AZURE_OPENAI_ENDPOINT"))


def _warn_alias_once() -> None:
    global _alias_warned
    if _alias_warned:
        return
    _alias_warned = True
    logger.warning(
        "USE_OLLAMA / --use-ollama is deprecated. Select providers per role with "
        "LLM_PROVIDER and EMBEDDER_PROVIDER (or --llm-provider / --embedder-provider, "
        "or llm.provider / embedder.provider in config/models.local.yml)."
    )


def resolve_provider(role: Role, args: argparse.Namespace | None = None) -> Provider:
    cli_value = getattr(args, f"{role}_provider", None)
    if cli_value:
        return _validated(role, cli_value, f"cli --{role}-provider")

    env_name = f"{role.upper()}_PROVIDER"
    env_value = os.environ.get(env_name)
    if env_value:
        return _validated(role, env_value, f"env {env_name}")

    from_files = _from_models_files(role)
    if from_files is not None:
        return _validated(role, from_files[0], from_files[1])

    use_ollama = _use_ollama_alias(args)
    if use_ollama is not None:
        _warn_alias_once()
        if use_ollama:
            return "ollama"
        return "azure_openai" if _azure_endpoint_set(role) else "openai"

    return DEFAULT_PROVIDER


def load_role_settings(provider: Provider, role: Role) -> dict[str, Any]:
    """The `llm:` / `embedder:` section of providers/<provider>.yml (local overrides merged)."""
    try:
        section = config_loader.load_provider_config(provider).get(role, {})
    except Exception as e:
        logger.warning(f"Failed to load {provider} {role} YAML configuration: {e}")
        return {}
    return section if isinstance(section, dict) else {}


def resolve_openai_base_url(role: Role, yaml_base_url: str | None) -> str | None:
    """D5: OPENAI_BASE_URL wins over the YAML value; a conflict is logged once per call."""
    env_base_url = os.environ.get("OPENAI_BASE_URL") or None
    if env_base_url and yaml_base_url and env_base_url != yaml_base_url:
        logger.warning(
            f"{role}: OPENAI_BASE_URL ({env_base_url}) and the YAML base_url "
            f"({yaml_base_url}) differ; using OPENAI_BASE_URL"
        )
    return env_base_url or yaml_base_url or None


def log_openai_base_url(role: Role, base_url: str | None) -> None:
    """Log where an OpenAI role will send traffic (never the key)."""
    resolved = base_url if base_url else f"{OPENAI_DEFAULT_BASE_URL} (SDK default)"
    logger.info(f"{role}: OpenAI base URL resolved to {resolved}")
