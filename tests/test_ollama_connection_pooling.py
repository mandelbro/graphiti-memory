"""Lifecycle and pool configuration of OllamaClient's HTTP client (spec D9, D15)."""

import httpx
import pytest
from graphiti_core.llm_client.config import LLMConfig

from src.ollama_client import HTTP_LIMITS, OllamaClient


@pytest.fixture
def llm_config() -> LLMConfig:
    return LLMConfig(
        api_key="unused", model="gemma4:12b", base_url="http://localhost:11434/v1"
    )


class TestOwnedHttpClient:
    async def test_30_owned_client_uses_spec_timeouts_and_limits(self, llm_config):
        client = OllamaClient(config=llm_config, request_timeout=120.0)

        http = await client._get_http_client()
        try:
            assert http.timeout.read == 120.0
            assert http.timeout.connect == 5.0
            assert http.timeout.write == 30.0
            assert http.timeout.pool is None
            pool = http._transport._pool  # type: ignore[attr-defined]
            assert pool._max_connections == HTTP_LIMITS.max_connections
            assert (
                pool._max_keepalive_connections == HTTP_LIMITS.max_keepalive_connections
            )
            assert pool._keepalive_expiry == HTTP_LIMITS.keepalive_expiry
        finally:
            await client.aclose()

    async def test_owned_client_is_created_once_and_reused(self, llm_config):
        client = OllamaClient(config=llm_config)

        first = await client._get_http_client()
        second = await client._get_http_client()
        await client.aclose()

        assert first is second

    async def test_31_aclose_closes_owned_client(self, llm_config):
        client = OllamaClient(config=llm_config)
        http = await client._get_http_client()

        await client.aclose()

        assert http.is_closed

    async def test_31_aclose_leaves_injected_client_open(self, llm_config):
        injected = httpx.AsyncClient()
        client = OllamaClient(config=llm_config, http_client=injected)

        await client.aclose()

        assert not injected.is_closed
        await injected.aclose()

    async def test_aclose_without_any_request_is_safe(self, llm_config):
        client = OllamaClient(config=llm_config)

        await client.aclose()

    async def test_async_context_manager_closes_owned_client(self, llm_config):
        async with OllamaClient(config=llm_config) as client:
            http = await client._get_http_client()

        assert http.is_closed
