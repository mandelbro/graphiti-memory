"""Custom CA bundle support for OpenAI and Azure OpenAI clients (D7)."""

import os
import ssl
from typing import Any

import httpx
from openai import DefaultAsyncHttpxClient

from .provider_selection import Provider, Role


def check_ca_bundle(
    role: Role, provider: Provider, settings: dict[str, Any]
) -> str | None:
    """Validate the role's `ca_bundle` YAML key at config load (E5, E6)."""
    ca_bundle = settings.get("ca_bundle")
    if not ca_bundle:
        return None
    if provider == "ollama":
        raise ValueError(
            f"{role}: ca_bundle is only supported for openai and azure_openai, "
            f"not {provider}"
        )
    path = str(ca_bundle)
    if not os.path.exists(path):
        raise ValueError(f"{role}: ca_bundle path does not exist: {path}")
    if not os.access(path, os.R_OK):
        raise ValueError(f"{role}: ca_bundle path is not readable: {path}")
    if not (os.path.isfile(path) or os.path.isdir(path)):
        raise ValueError(f"{role}: ca_bundle must be a file or directory: {path}")
    return path


def ssl_context_for(ca_bundle: str) -> ssl.SSLContext:
    """A verifying context trusting only `ca_bundle` (a PEM file or a hashed CA directory)."""
    if os.path.isdir(ca_bundle):
        return ssl.create_default_context(capath=ca_bundle)
    return ssl.create_default_context(cafile=ca_bundle)


def openai_http_client(ca_bundle: str | None) -> httpx.AsyncClient | None:
    """None lets the SDK build its default client; otherwise the SDK's defaults plus the bundle."""
    if ca_bundle is None:
        return None
    return DefaultAsyncHttpxClient(verify=ssl_context_for(ca_bundle))
