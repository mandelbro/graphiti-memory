"""
Embedder configuration for Graphiti MCP Server.

This module contains the GraphitiEmbedderConfig class that handles all
embedding-related configuration parameters for OpenAI, Azure OpenAI, and Ollama.
"""

import argparse
import logging
import os
from typing import Any

from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from openai import AsyncAzureOpenAI
from pydantic import BaseModel

from src.config_loader import config_loader

from .openai_clients import build_azure_client, build_openai_client
from .provider_selection import (
    Provider,
    load_role_settings,
    log_openai_base_url,
    resolve_openai_base_url,
    resolve_provider,
)
from .tls import check_ca_bundle

logger = logging.getLogger(__name__)

PLACEHOLDER_API_KEY = "abc"  # the docker-compose default for OPENAI_API_KEY
DEFAULT_EMBEDDER_MODEL = "qwen3-embedding:0.6b"
DEFAULT_OLLAMA_EMBEDDING_DIM = 1024
DEFAULT_OPENAI_EMBEDDER_MODEL = "text-embedding-3-small"
GRAPHITI_DEFAULT_EMBEDDING_DIM = 1024


class MissingEmbedderDimension(ValueError):
    """E17: the resolved embedder has no explicit dimension (raised at config load and by
    embedding_profile.identity_from_config)."""

    def __init__(self, provider: str):
        super().__init__(
            f"embedder: provider {provider} has no explicit dimension (E17). Set "
            f"embedder.dimension in config/providers/{provider}.local.yml to the model's native "
            "length (1536 for text-embedding-3-small, 3072 for text-embedding-3-large); the "
            "native length is not known without an embed call, so it is never guessed."
        )


def _optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None


class GraphitiEmbedderConfig(BaseModel):
    """Configuration for the embedder client.

    Centralizes all embedding-related configuration parameters.
    """

    provider: Provider = "ollama"
    ca_bundle: str | None = None
    model: str = DEFAULT_EMBEDDER_MODEL
    api_key: str | None = None
    # OpenAI (and OpenAI-compatible gateway) base URL; None means the SDK default
    base_url: str | None = None
    # Truncation size for openai/azure_openai; azure_openai requires it (E17)
    embedding_dim: int | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_deployment_name: str | None = None
    azure_openai_api_version: str | None = None
    azure_openai_use_managed_identity: bool = False
    # Ollama configuration
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_embedding_model: str = DEFAULT_EMBEDDER_MODEL
    ollama_embedding_dim: int = DEFAULT_OLLAMA_EMBEDDING_DIM

    @property
    def use_ollama(self) -> bool:
        return self.provider == "ollama"

    @classmethod
    def _build(cls, provider: Provider) -> "GraphitiEmbedderConfig":
        """Compose the config for an already-resolved provider (no CLI handling)."""
        settings = load_role_settings(provider, "embedder")
        ca_bundle = check_ca_bundle("embedder", provider, settings)
        if provider == "ollama":
            config = cls._build_ollama(settings)
        else:
            model = os.environ.get("EMBEDDER_MODEL_NAME") or settings.get(
                "model", DEFAULT_OPENAI_EMBEDDER_MODEL
            )
            if provider == "azure_openai":
                config = cls._build_azure(settings, model)
            else:
                config = cls._build_openai(settings, model)
        config.ca_bundle = ca_bundle
        return config

    @classmethod
    def _build_ollama(cls, settings: dict[str, Any]) -> "GraphitiEmbedderConfig":
        model = config_loader.get_env_value(
            "OLLAMA_EMBEDDING_MODEL", settings.get("model", DEFAULT_EMBEDDER_MODEL)
        )
        return cls(
            provider="ollama",
            model=model,
            api_key="abc",  # Ollama doesn't require a real API key
            ollama_base_url=config_loader.get_env_value(
                "OLLAMA_BASE_URL",
                settings.get("base_url", "http://localhost:11434/v1"),
            ),
            ollama_embedding_model=model,
            ollama_embedding_dim=config_loader.get_env_value(
                "OLLAMA_EMBEDDING_DIM",
                settings.get("dimension", DEFAULT_OLLAMA_EMBEDDING_DIM),
                int,
            ),
        )

    @classmethod
    def _build_openai(
        cls, settings: dict[str, Any], model: str
    ) -> "GraphitiEmbedderConfig":
        yaml_dim = _optional_int(settings.get("dimension"))
        env_dim = config_loader.get_env_value(
            "EMBEDDING_DIM", GRAPHITI_DEFAULT_EMBEDDING_DIM, int
        )
        if (
            yaml_dim is not None
            and os.environ.get("EMBEDDING_DIM")
            and yaml_dim != env_dim
        ):
            logger.warning(
                f"embedder dimension {yaml_dim} (YAML) differs from EMBEDDING_DIM={env_dim}; "
                "graphiti sizes its zero search vector from EMBEDDING_DIM"
            )
        return cls(
            provider="openai",
            model=model,
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=resolve_openai_base_url("embedder", settings.get("base_url")),
            embedding_dim=yaml_dim if yaml_dim is not None else env_dim,
        )

    @classmethod
    def _build_azure(
        cls, settings: dict[str, Any], model: str
    ) -> "GraphitiEmbedderConfig":
        endpoint = os.environ.get("AZURE_OPENAI_EMBEDDING_ENDPOINT") or os.environ.get(
            "AZURE_OPENAI_ENDPOINT"
        )
        deployment = os.environ.get(
            "AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME"
        ) or os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME")
        managed_identity = (
            os.environ.get("AZURE_OPENAI_USE_MANAGED_IDENTITY", "false").lower()
            == "true"
        )
        api_key = (
            None
            if managed_identity
            else os.environ.get("AZURE_OPENAI_EMBEDDING_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
        )
        yaml_dim = _optional_int(settings.get("dimension"))
        return cls(
            provider="azure_openai",
            model=model,
            api_key=api_key,
            embedding_dim=yaml_dim,
            azure_openai_endpoint=endpoint,
            azure_openai_api_version=os.environ.get(
                "AZURE_OPENAI_EMBEDDING_API_VERSION"
            )
            or os.environ.get("AZURE_OPENAI_API_VERSION"),
            azure_openai_deployment_name=deployment,
            azure_openai_use_managed_identity=managed_identity,
        )

    def validate_credentials(self) -> None:
        """Raise ValueError (E2, E3, E4, E11) when the selected provider is unusable."""
        if self.provider == "openai":
            if not self.api_key or self.api_key == PLACEHOLDER_API_KEY:
                raise ValueError(
                    "embedder: OPENAI_API_KEY is missing or a placeholder; "
                    "set a real key to use the openai provider"
                )
        elif self.provider == "azure_openai":
            if not self.azure_openai_endpoint:
                raise ValueError(
                    "embedder: AZURE_OPENAI_EMBEDDING_ENDPOINT (or AZURE_OPENAI_ENDPOINT) "
                    "must be set to use the azure_openai provider"
                )
            if not self.azure_openai_deployment_name:
                raise ValueError(
                    "embedder: AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME (or "
                    "AZURE_OPENAI_DEPLOYMENT_NAME) must be set to use the azure_openai provider"
                )
            if not self.azure_openai_use_managed_identity and not self.api_key:
                raise ValueError(
                    "embedder: azure_openai needs AZURE_OPENAI_EMBEDDING_API_KEY or "
                    "OPENAI_API_KEY, or AZURE_OPENAI_USE_MANAGED_IDENTITY=true"
                )
            if self.embedding_dim is None:
                raise MissingEmbedderDimension(self.provider)

    @classmethod
    def from_yaml_and_env(cls) -> "GraphitiEmbedderConfig":
        """Create embedder configuration from provider YAML and environment variables."""
        config = cls._build(resolve_provider("embedder"))
        config.validate_credentials()
        return config

    @classmethod
    def from_cli_and_env(cls, args: argparse.Namespace) -> "GraphitiEmbedderConfig":
        """Create embedder configuration from CLI arguments, falling back to YAML and environment variables."""
        config = cls._build(resolve_provider("embedder", args))

        if getattr(args, "ollama_base_url", None):
            config.ollama_base_url = args.ollama_base_url

        if getattr(args, "ollama_embedding_model", None):
            config.ollama_embedding_model = args.ollama_embedding_model
            if config.use_ollama:
                config.model = args.ollama_embedding_model

        if getattr(args, "ollama_embedding_dim", None):
            config.ollama_embedding_dim = args.ollama_embedding_dim

        config.validate_credentials()
        return config

    def _azure_client(self) -> AsyncAzureOpenAI:
        return build_azure_client(
            endpoint=self.azure_openai_endpoint,
            deployment=self.azure_openai_deployment_name,
            api_version=self.azure_openai_api_version,
            api_key=self.api_key,
            managed_identity=self.azure_openai_use_managed_identity,
            ca_bundle=self.ca_bundle,
        )

    def create_client(self) -> EmbedderClient:
        self.validate_credentials()
        if self.provider == "ollama":
            return OpenAIEmbedder(
                config=OpenAIEmbedderConfig(
                    api_key="abc",  # Ollama doesn't require a real API key
                    embedding_model=self.ollama_embedding_model,
                    embedding_dim=self.ollama_embedding_dim,
                    base_url=self.ollama_base_url,
                )
            )

        if self.provider == "azure_openai":
            assert (
                self.embedding_dim is not None
            )  # guaranteed by validate_credentials() (E17)
            return OpenAIEmbedder(
                config=OpenAIEmbedderConfig(
                    embedding_model=self.model, embedding_dim=self.embedding_dim
                ),
                client=self._azure_client(),
            )

        assert self.api_key is not None  # guaranteed by validate_credentials()
        log_openai_base_url("embedder", self.base_url)
        return OpenAIEmbedder(
            config=OpenAIEmbedderConfig(
                api_key=self.api_key,
                embedding_model=self.model,
                embedding_dim=self.embedding_dim or GRAPHITI_DEFAULT_EMBEDDING_DIM,
                base_url=self.base_url,
            ),
            client=build_openai_client(self.api_key, self.base_url, self.ca_bundle),
        )
