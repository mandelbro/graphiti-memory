"""Integration tests for OllamaClient against a real local Ollama (spec tests 36-37).

Skipped unless Ollama answers GET /api/tags (and, for test 36, lists the test model).
The model comes from OLLAMA_TEST_MODEL, default gemma4:12b.
"""

import os

import httpx
import pytest
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.prompts.models import Message
from pydantic import BaseModel

from src.ollama_client import OllamaClient, OllamaModelNotFoundError

pytestmark = pytest.mark.integration

OLLAMA_ROOT = os.environ.get("OLLAMA_TEST_URL", "http://localhost:11434")
TEST_MODEL = os.environ.get("OLLAMA_TEST_MODEL", "gemma4:12b")


class Person(BaseModel):
    name: str
    count: int


def _installed_models() -> list[str] | None:
    try:
        response = httpx.get(f"{OLLAMA_ROOT}/api/tags", timeout=2.0)
        response.raise_for_status()
    except httpx.HTTPError:
        return None
    try:
        return [m["name"] for m in response.json().get("models", [])]
    except (ValueError, AttributeError):
        return None


@pytest.fixture
def installed_models() -> list[str]:
    models = _installed_models()
    if models is None:
        pytest.skip(f"Ollama is not reachable at {OLLAMA_ROOT}")
    return models


def _client(model: str) -> OllamaClient:
    config = LLMConfig(
        api_key="unused",
        model=model,
        small_model=model,
        base_url=f"{OLLAMA_ROOT}/v1",
        max_tokens=512,
    )
    return OllamaClient(config=config, request_timeout=300.0)


async def test_36_structured_response_validates_against_response_model(
    installed_models,
):
    if not any(
        m == TEST_MODEL or m.startswith(f"{TEST_MODEL}:") for m in installed_models
    ):
        pytest.skip(f"Model {TEST_MODEL} is not pulled")
    messages = [
        Message(role="system", content="Extract the person and a count."),
        Message(role="user", content="Ada wrote three letters."),
    ]

    async with _client(TEST_MODEL) as client:
        result = await client.generate_response(messages, response_model=Person)

    # strict: proves `format` constrained the field types on the wire
    Person.model_validate(result, strict=True)


async def test_37_unknown_model_raises_model_not_found(installed_models):
    messages = [Message(role="user", content="hello")]

    async with _client("no-such-model:0b") as client:
        with pytest.raises(OllamaModelNotFoundError, match="ollama pull"):
            await client.generate_response(messages, response_model=Person)
