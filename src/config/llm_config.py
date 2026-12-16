"""LLM configuration for the Graphiti MCP server."""

import argparse
import logging
import os
from typing import Any

from graphiti_core.llm_client import LLMClient
from graphiti_core.llm_client.azure_openai_client import AzureOpenAILLMClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_client import OpenAIClient
from openai import AsyncAzureOpenAI
from pydantic import BaseModel, Field

from src.config_loader import config_loader
from src.ollama_client import (
    DEFAULT_OLLAMA_LLM_MODEL,
    DEFAULT_REQUEST_TIMEOUT,
    OllamaClient,
)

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
# Hosted (openai / azure_openai) fallbacks; they match config/providers/openai.yml.
DEFAULT_LLM_MODEL = "gpt-5-mini"
SMALL_LLM_MODEL = "gpt-5-nano"


class GraphitiLLMConfig(BaseModel):
    """Configuration for the LLM client.

    Centralizes all LLM-specific configuration parameters including API keys and model selection.
    """

    provider: Provider = "ollama"
    ca_bundle: str | None = None
    api_key: str | None = None
    model: str = DEFAULT_LLM_MODEL
    small_model: str = SMALL_LLM_MODEL
    temperature: float = 0.0
    max_tokens: int = int(os.environ.get("LLM_MAX_TOKENS", "8192"))
    # OpenAI (and OpenAI-compatible gateway) base URL; None means the SDK default
    base_url: str | None = None
    azure_openai_endpoint: str | None = None
    azure_openai_deployment_name: str | None = None
    azure_openai_api_version: str | None = None
    azure_openai_use_managed_identity: bool = False
    # Ollama configuration
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_llm_model: str = DEFAULT_OLLAMA_LLM_MODEL
    ollama_model_parameters: dict[str, Any] = Field(default_factory=dict)
    ollama_request_timeout: float = DEFAULT_REQUEST_TIMEOUT

    @property
    def use_ollama(self) -> bool:
        return self.provider == "ollama"

    @classmethod
    def _build(
        cls, provider: Provider, *, env_model_overrides: bool
    ) -> "GraphitiLLMConfig":
        """Compose the config for an already-resolved provider (no CLI handling)."""
        settings = load_role_settings(provider, "llm")
        ca_bundle = check_ca_bundle("llm", provider, settings)
        if provider == "ollama":
            config = cls._build_ollama(settings)
        elif provider == "azure_openai":
            config = cls._build_azure(settings, env_model_overrides)
        else:
            config = cls._build_openai(settings, env_model_overrides)
        config.ca_bundle = ca_bundle
        return config

    @classmethod
    def _build_ollama(cls, settings: dict[str, Any]) -> "GraphitiLLMConfig":
        model = config_loader.get_env_value(
            "OLLAMA_LLM_MODEL", settings.get("model", DEFAULT_OLLAMA_LLM_MODEL)
        )
        return cls(
            provider="ollama",
            api_key="abc",  # Ollama doesn't require a real API key
            model=model,
            small_model=model,
            temperature=config_loader.get_env_value(
                "LLM_TEMPERATURE", settings.get("temperature", 0.0), float
            ),
            max_tokens=config_loader.get_env_value(
                "LLM_MAX_TOKENS", settings.get("max_tokens", 8192), int
            ),
            ollama_base_url=config_loader.get_env_value(
                "OLLAMA_BASE_URL",
                settings.get("base_url", "http://localhost:11434/v1"),
            ),
            ollama_llm_model=model,
            ollama_model_parameters=settings.get("model_parameters", {}),
            ollama_request_timeout=float(
                settings.get("request_timeout", DEFAULT_REQUEST_TIMEOUT)
            ),
        )

    @staticmethod
    def _scalars(
        settings: dict[str, Any], env_overrides: bool
    ) -> tuple[str, str, float, int]:
        """Model names, temperature and max_tokens for openai/azure_openai.

        from_env() keeps its historical contract: MODEL_NAME, SMALL_MODEL_NAME, LLM_TEMPERATURE
        and LLM_MAX_TOKENS only, never the provider YAML values.
        """
        if env_overrides:
            return (
                os.environ.get("MODEL_NAME", "").strip() or DEFAULT_LLM_MODEL,
                os.environ.get("SMALL_MODEL_NAME", "").strip() or SMALL_LLM_MODEL,
                float(os.environ.get("LLM_TEMPERATURE", "0.0")),
                int(os.environ.get("LLM_MAX_TOKENS", "8192")),
            )
        return (
            settings.get("model", DEFAULT_LLM_MODEL),
            settings.get("small_model", SMALL_LLM_MODEL),
            settings.get("temperature", 0.0),
            settings.get("max_tokens", 8192),
        )

    @classmethod
    def _build_openai(
        cls, settings: dict[str, Any], env_overrides: bool
    ) -> "GraphitiLLMConfig":
        model, small_model, temperature, max_tokens = cls._scalars(
            settings, env_overrides
        )
        return cls(
            provider="openai",
            api_key=os.environ.get("OPENAI_API_KEY"),
            base_url=resolve_openai_base_url("llm", settings.get("base_url")),
            model=model,
            small_model=small_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    @classmethod
    def _build_azure(
        cls, settings: dict[str, Any], env_overrides: bool
    ) -> "GraphitiLLMConfig":
        model, small_model, temperature, max_tokens = cls._scalars(
            settings, env_overrides
        )
        deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME")
        managed_identity = (
            os.environ.get("AZURE_OPENAI_USE_MANAGED_IDENTITY", "false").lower()
            == "true"
        )
        return cls(
            provider="azure_openai",
            azure_openai_use_managed_identity=managed_identity,
            azure_openai_endpoint=os.environ.get("AZURE_OPENAI_ENDPOINT"),
            api_key=None if managed_identity else os.environ.get("OPENAI_API_KEY"),
            azure_openai_api_version=os.environ.get("AZURE_OPENAI_API_VERSION"),
            azure_openai_deployment_name=deployment,
            model=model,
            small_model=small_model,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def validate_credentials(self) -> None:
        """Raise ValueError (E2, E3, E4, E11) when the selected provider is unusable."""
        if self.provider == "openai":
            if not self.api_key or self.api_key == PLACEHOLDER_API_KEY:
                raise ValueError(
                    "llm: OPENAI_API_KEY is missing or a placeholder; "
                    "set a real key to use the openai provider"
                )
        elif self.provider == "azure_openai":
            if not self.azure_openai_endpoint:
                raise ValueError(
                    "llm: AZURE_OPENAI_ENDPOINT must be set to use the azure_openai provider"
                )
            if not self.azure_openai_deployment_name:
                raise ValueError(
                    "llm: AZURE_OPENAI_DEPLOYMENT_NAME must be set to use the azure_openai provider"
                )
            if not self.azure_openai_use_managed_identity and not self.api_key:
                raise ValueError(
                    "llm: azure_openai needs OPENAI_API_KEY or "
                    "AZURE_OPENAI_USE_MANAGED_IDENTITY=true"
                )

    @classmethod
    def from_yaml_and_env(cls) -> "GraphitiLLMConfig":
        """Create LLM configuration from YAML files and environment variables."""
        config = cls._build(resolve_provider("llm"), env_model_overrides=False)
        config.validate_credentials()
        return config

    @classmethod
    def from_env(cls) -> "GraphitiLLMConfig":
        """Create LLM configuration from environment variables.

        MODEL_NAME and SMALL_MODEL_NAME remain LLM-model overrides for openai and azure_openai.
        """
        # from_env() is strict: a malformed LLM_MAX_TOKENS / LLM_TEMPERATURE raises ValueError.
        int(os.environ.get("LLM_MAX_TOKENS", "8192"))
        float(os.environ.get("LLM_TEMPERATURE", "0.0"))
        config = cls._build(resolve_provider("llm"), env_model_overrides=True)
        config.validate_credentials()
        return config

    @classmethod
    def from_cli_and_env(cls, args: argparse.Namespace) -> "GraphitiLLMConfig":
        """Create LLM configuration from CLI arguments, falling back to YAML and environment variables."""
        config = cls._build(resolve_provider("llm", args), env_model_overrides=False)

        if getattr(args, "ollama_base_url", None):
            config.ollama_base_url = args.ollama_base_url

        if getattr(args, "ollama_llm_model", None):
            config.ollama_llm_model = args.ollama_llm_model
            if config.use_ollama:
                config.model = args.ollama_llm_model
                config.small_model = args.ollama_llm_model

        model = getattr(args, "model", None)
        if model is not None:
            if model.strip() and not config.use_ollama:
                config.model = model
            elif not model.strip():
                logger.warning(
                    f"Empty model name provided, using default: {DEFAULT_LLM_MODEL}"
                )

        small_model = getattr(args, "small_model", None)
        if small_model is not None:
            if small_model.strip() and not config.use_ollama:
                config.small_model = small_model
            elif not small_model.strip():
                logger.warning(
                    f"Empty small_model name provided, using default: {SMALL_LLM_MODEL}"
                )

        if getattr(args, "temperature", None) is not None:
            config.temperature = args.temperature

        if getattr(args, "max_tokens", None) is not None:
            config.max_tokens = args.max_tokens

        config.validate_credentials()
        return config

    def _openai_llm_config(self) -> LLMConfig:
        config = LLMConfig(
            api_key=self.api_key,
            model=self.model,
            small_model=self.small_model,
            base_url=self.base_url if self.provider == "openai" else None,
        )
        config.max_tokens = self.max_tokens
        # Only include temperature for OpenAI/Azure when explicitly enabled
        if os.environ.get("OPENAI_ENABLE_TEMPERATURE", "false").lower() == "true":
            config.temperature = self.temperature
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

    def create_client(self) -> LLMClient:
        """Create an LLM client based on this configuration."""
        self.validate_credentials()
        if self.provider == "ollama":
            llm_client_config = LLMConfig(
                api_key="abc",  # Ollama doesn't require a real API key
                model=self.ollama_llm_model,
                small_model=self.ollama_llm_model,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                base_url=self.ollama_base_url,
            )
            return OllamaClient(
                config=llm_client_config,
                model_parameters=self.ollama_model_parameters,
                request_timeout=self.ollama_request_timeout,
            )

        if self.provider == "azure_openai":
            return AzureOpenAILLMClient(
                azure_client=self._azure_client(), config=self._openai_llm_config()
            )

        assert self.api_key is not None  # guaranteed by validate_credentials()
        log_openai_base_url("llm", self.base_url)
        return OpenAIClient(
            config=self._openai_llm_config(),
            client=build_openai_client(self.api_key, self.base_url, self.ca_bundle),
        )
