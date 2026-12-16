"""Startup wires the embedder profile into the server (spec D1 ensure_schema, D8 guard)."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from src.config.embedder_config import GraphitiEmbedderConfig
from src.embedding_profile import guard
from src.initialization import graphiti_client as startup
from src.tools import management_tools, memory_tools
from src.tools import search_tools as search_tools_module

pytestmark = pytest.mark.unit


@pytest.fixture
def started(monkeypatch):
    calls: list[str] = []
    client = Mock(name="graphiti", llm_client=object(), embedder=object())
    client.build_indices_and_constraints = AsyncMock(
        side_effect=lambda: calls.append("build_indices")
    )
    monkeypatch.setattr(
        startup, "create_graphiti_client", AsyncMock(return_value=client)
    )

    async def fake_ensure_schema(driver):
        assert driver is client.driver
        calls.append("ensure_schema")

    monkeypatch.setattr(startup, "ensure_schema", fake_ensure_schema, raising=False)
    for module in (
        memory_tools,
        search_tools_module,
        management_tools,
    ):
        monkeypatch.setattr(
            module,
            "set_globals",
            lambda *a, _m=module, **k: calls.append(f"set_globals:{_m.__name__}"),
        )
    guard.reset()
    real_configure = guard.configure

    def spy_configure(driver, configured, **kwargs):
        calls.append("guard.configure")
        real_configure(driver, configured, **kwargs)
        spy_configure.args = (driver, configured)

    monkeypatch.setattr(guard, "configure", spy_configure)

    config = SimpleNamespace(
        llm=SimpleNamespace(
            provider="openai", use_ollama=False, model="m", temperature=0.0
        ),
        embedder=GraphitiEmbedderConfig(
            provider="ollama",
            ollama_embedding_model="qwen3-embedding:0.6b",
            ollama_embedding_dim=1024,
        ),
        neo4j=SimpleNamespace(uri="bolt://x:7688", user="u", password="p"),
        destroy_graph=False,
        group_id="g",
        use_custom_entities=False,
    )
    yield client, config, calls, spy_configure
    guard.reset()


async def test_startup_creates_the_schema_after_graphiti_indexes_and_configures_the_guard(
    started,
):
    client, config, calls, spy = started

    await startup.initialize_graphiti(config)

    assert calls.index("build_indices") < calls.index("ensure_schema")
    assert spy.args[0] is client.driver
    assert str(spy.args[1]) == "qwen3-embedding:0.6b@1024"


async def test_guard_is_configured_after_the_tool_globals_are_set(started):
    _, config, calls, _ = started

    await startup.initialize_graphiti(config)

    last_globals = max(i for i, c in enumerate(calls) if c.startswith("set_globals"))
    assert calls.index("guard.configure") > last_globals
