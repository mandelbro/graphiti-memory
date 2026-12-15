"""Fixtures for the Ollama client tests (helpers in tests/ollama_harness.py)."""

import os
import shutil
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import pytest
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.config import LLMConfig
from tenacity import wait_none

from src.config import provider_selection
from src.config_loader import config_loader
from src.ollama_client import OllamaClient
from tests.neo4j_support import UnsafeTestDatabase, connection_from_env
from tests.ollama_harness import BASE_URL, Recorder, chat_ok


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch):
    # graphiti's base retry waits 5-120s between attempts; zero it for unit tests.
    monkeypatch.setattr(
        LLMClient._generate_response_with_retry.retry,  # type: ignore[attr-defined]
        "wait",
        wait_none(),
    )


@pytest.fixture(autouse=True)
def reset_alias_warning(monkeypatch):
    # D4: the USE_OLLAMA deprecation warning fires once per process; reset it per test.
    monkeypatch.setattr(provider_selection, "_alias_warned", False)


if TYPE_CHECKING:
    from graphiti_core.driver.neo4j_driver import Neo4jDriver

_PROVIDER_ENV_VARS = (
    "LLM_PROVIDER",
    "EMBEDDER_PROVIDER",
    "USE_OLLAMA",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_ENABLE_TEMPERATURE",
    "EMBEDDING_DIM",
    "EMBEDDER_MODEL_NAME",
    "MODEL_NAME",
    "SMALL_MODEL_NAME",
    "LLM_TEMPERATURE",
    "LLM_MAX_TOKENS",
    "OLLAMA_BASE_URL",
    "OLLAMA_LLM_MODEL",
    "OLLAMA_EMBEDDING_MODEL",
    "OLLAMA_EMBEDDING_DIM",
    "AZURE_OPENAI_ENDPOINT",
    "AZURE_OPENAI_EMBEDDING_ENDPOINT",
    "AZURE_OPENAI_DEPLOYMENT_NAME",
    "AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME",
    "AZURE_OPENAI_API_VERSION",
    "AZURE_OPENAI_EMBEDDING_API_VERSION",
    "AZURE_OPENAI_EMBEDDING_API_KEY",
    "AZURE_OPENAI_USE_MANAGED_IDENTITY",
)

_REPO_CONFIG = Path(__file__).resolve().parent.parent / "config"


@pytest.fixture
def provider_env(monkeypatch, tmp_path) -> Path:
    """Isolated config dir holding only the committed YAML files, with provider env cleared.

    Personal `*.local.yml` files and the real environment never leak into a test.
    Returns the temp config dir so tests can add `models.local.yml` / `providers/*.local.yml`.
    """
    for var in _PROVIDER_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    config_dir = tmp_path / "config"
    (config_dir / "providers").mkdir(parents=True)
    shutil.copy(_REPO_CONFIG / "models.yml", config_dir / "models.yml")
    for name in ("ollama", "openai", "azure_openai"):
        shutil.copy(
            _REPO_CONFIG / "providers" / f"{name}.yml",
            config_dir / "providers" / f"{name}.yml",
        )
    monkeypatch.setattr(config_loader, "config_dir", config_dir)
    return config_dir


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


@pytest.fixture
async def neo4j_driver() -> AsyncIterator["Neo4jDriver"]:
    """Driver on the throwaway test database (NEO4J_TEST_* only); skips when unset.

    Never falls back to NEO4J_URI or .env, and fails hard if the URI could be the live DB.
    """
    from graphiti_core.driver.neo4j_driver import Neo4jDriver

    from src.embedding_profile.profile import ensure_schema

    try:
        conn = connection_from_env(os.environ)
    except UnsafeTestDatabase as exc:
        pytest.fail(f"refusing to run against a possibly live database: {exc}")
    if conn is None:
        pytest.skip("NEO4J_TEST_URI is not set")
    driver = Neo4jDriver(uri=conn.uri, user=conn.user, password=conn.password)
    await ensure_schema(driver)
    try:
        yield driver
    finally:
        await driver.close()


@pytest.fixture
async def group_id(neo4j_driver) -> AsyncIterator[str]:
    """A fresh group; cleanup is scoped to it (graphiti nodes, then profile/shadow/lease records)."""
    from graphiti_core.utils.maintenance.graph_data_operations import clear_data

    from src.embedding_profile.profile import delete_group_records

    group = f"emb-test-{uuid.uuid4().hex}"
    yield group
    await clear_data(neo4j_driver, group_ids=[group])
    await delete_group_records(neo4j_driver, group)


@pytest.fixture
async def other_group(neo4j_driver, group_id):
    """A second group sharing the database, cleaned up like `group_id`."""
    from graphiti_core.utils.maintenance.graph_data_operations import clear_data

    from src.embedding_profile.profile import delete_group_records

    group = group_id + "-b"
    yield group
    await clear_data(neo4j_driver, group_ids=[group])
    await delete_group_records(neo4j_driver, group)


@pytest.fixture
def fake_a():
    """The embedder that wrote the seeded vectors (the old model)."""
    from tests.embedding_fakes import OLD, FakeEmbedder

    return FakeEmbedder(OLD.model, OLD.dimension)


@pytest.fixture
def fake_b():
    """The migration target embedder (the configured model)."""
    from tests.embedding_fakes import CONFIGURED, FakeEmbedder

    return FakeEmbedder(CONFIGURED.model, CONFIGURED.dimension)


@pytest.fixture
async def seeded(neo4j_driver, group_id, fake_a):
    """An active group holding 3 entities and 2 facts, all embedded by A."""
    from tests.embedding_fakes import OLD
    from tests.lease_helpers import seed_profile
    from tests.migration_helpers import seed_graph

    await seed_profile(neo4j_driver, group_id, OLD)
    return await seed_graph(neo4j_driver, group_id, fake_a)
