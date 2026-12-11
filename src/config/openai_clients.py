"""The single construction path for OpenAI and Azure OpenAI SDK clients (D7)."""

from openai import AsyncAzureOpenAI, AsyncOpenAI

from src.utils.auth_utils import create_azure_credential_token_provider

from .tls import openai_http_client


def build_openai_client(
    api_key: str, base_url: str | None, ca_bundle: str | None = None
) -> AsyncOpenAI:
    return AsyncOpenAI(
        api_key=api_key,
        base_url=base_url,
        http_client=openai_http_client(ca_bundle),
    )


def build_azure_client(
    *,
    endpoint: str | None,
    deployment: str | None,
    api_version: str | None,
    api_key: str | None,
    managed_identity: bool,
    ca_bundle: str | None = None,
) -> AsyncAzureOpenAI:
    if endpoint is None:
        raise ValueError("An Azure OpenAI endpoint must be set when using Azure OpenAI")
    http_client = openai_http_client(ca_bundle)
    if managed_identity:
        return AsyncAzureOpenAI(
            azure_endpoint=endpoint,
            azure_deployment=deployment,
            api_version=api_version,
            azure_ad_token_provider=create_azure_credential_token_provider(),
            http_client=http_client,
        )
    return AsyncAzureOpenAI(
        azure_endpoint=endpoint,
        azure_deployment=deployment,
        api_version=api_version,
        api_key=api_key,
        http_client=http_client,
    )
