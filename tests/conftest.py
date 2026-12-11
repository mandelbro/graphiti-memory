"""Fixtures for the Ollama client tests (helpers in tests/ollama_harness.py)."""

from collections.abc import AsyncIterator, Callable

import httpx
import pytest
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.config import LLMConfig
from tenacity import wait_none

from src.ollama_client import OllamaClient
from tests.ollama_harness import BASE_URL, Recorder, chat_ok


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    # graphiti's base retry waits 5-120s between attempts; zero it for unit tests.
    monkeypatch.setattr(
        LLMClient._generate_response_with_retry.retry,  # type: ignore[attr-defined]
        "wait",
        wait_none(),
    )


@pytest.fixture
async def make_client() -> AsyncIterator[Callable[..., tuple[OllamaClient, Recorder]]]:
    built: list[OllamaClient] = []

    def _make(*responses, model_parameters=None, **config_kwargs):
        recorder = Recorder(*(responses or (chat_ok(),)))
        http = httpx.AsyncClient(transport=httpx.MockTransport(recorder))
        config = LLMConfig(
            api_key="unused",
            model=config_kwargs.pop("model", "gemma4:12b"),
            base_url=config_kwargs.pop("base_url", BASE_URL),
            **config_kwargs,
        )
        client = OllamaClient(
            config=config, model_parameters=model_parameters, http_client=http
        )
        built.append(client)
        return client, recorder

    yield _make

    for c in built:
        await c.aclose()
