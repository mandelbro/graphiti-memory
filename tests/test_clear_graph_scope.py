"""clear_graph must delete exactly one group, never the whole database.

Previously it called graphiti's clear_data(driver) with no group filter, which wipes
every group sharing the Neo4j instance.
"""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from src.embedding_profile import guard
from src.models import ErrorResponse, SuccessResponse
from src.tools import memory_tools

SERVER_GROUP = "server-default-group"


@pytest.fixture
def clear_data(monkeypatch) -> AsyncMock:
    # Given a ready server whose graphiti client has a driver and a default group_id
    driver = Mock(name="driver")
    monkeypatch.setattr(memory_tools, "graphiti_client", Mock(driver=driver))
    monkeypatch.setattr(memory_tools, "config", SimpleNamespace(group_id=SERVER_GROUP))
    monkeypatch.setattr(memory_tools, "initialization_manager", Mock(is_ready=True))
    fake = AsyncMock(name="clear_data")
    fake.driver = driver
    monkeypatch.setattr(memory_tools, "clear_data", fake)

    # The lease and record cleanup are covered against Neo4j (test_clear_graph_embedding_neo4j);
    # here they are stubs so that these tests keep pinning only the group scoping.
    @asynccontextmanager
    async def no_lease(driver, group_id, configured, *, kind):
        yield SimpleNamespace(stop_heartbeat=AsyncMock())

    monkeypatch.setattr(memory_tools, "writer_lease", no_lease)
    monkeypatch.setattr(memory_tools, "delete_group_records", AsyncMock())
    monkeypatch.setattr(guard, "configured_identity", Mock(name="identity"))
    return fake


async def test_clears_only_the_server_default_group_when_none_given(clear_data):
    result = await memory_tools.clear_graph()

    assert isinstance(result, SuccessResponse)
    clear_data.assert_awaited_once_with(clear_data.driver, group_ids=[SERVER_GROUP])


async def test_clears_only_the_requested_group(clear_data):
    result = await memory_tools.clear_graph(group_id="scratch-group")

    assert isinstance(result, SuccessResponse)
    clear_data.assert_awaited_once_with(clear_data.driver, group_ids=["scratch-group"])


async def test_success_message_names_the_cleared_group(clear_data):
    result = await memory_tools.clear_graph(group_id="scratch-group")

    assert isinstance(result, SuccessResponse)
    assert "scratch-group" in result.message


@pytest.mark.parametrize("blank", ["", "   "])
async def test_rejects_blank_group_id_without_deleting(clear_data, blank):
    result = await memory_tools.clear_graph(group_id=blank)

    assert isinstance(result, ErrorResponse)
    clear_data.assert_not_awaited()


async def test_refuses_when_no_group_can_be_resolved(clear_data, monkeypatch):
    # Without a server default, falling back would mean "everything" — refuse instead
    monkeypatch.setattr(memory_tools, "config", SimpleNamespace(group_id=""))

    result = await memory_tools.clear_graph()

    assert isinstance(result, ErrorResponse)
    clear_data.assert_not_awaited()


async def test_mcp_tool_passes_group_id_through(clear_data):
    from src.graphiti_mcp_server import clear_graph as mcp_clear_graph

    await mcp_clear_graph(group_id="scratch-group")

    clear_data.assert_awaited_once_with(clear_data.driver, group_ids=["scratch-group"])
