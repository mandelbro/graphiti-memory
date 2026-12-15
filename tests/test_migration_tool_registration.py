"""The migrate_embeddings tool is registered on the server with the schema D12 promises."""

import inspect

import pytest

from src import graphiti_mcp_server as server
from src.tools import migration_tools


@pytest.fixture
async def listed():
    tools = {tool.name: tool for tool in await server.mcp.list_tools()}
    return tools["migrate_embeddings"]


async def test_the_tool_is_listed_with_only_group_id_and_confirm(listed):
    schema = listed.inputSchema

    assert set(schema["properties"]) == {"group_id", "confirm"}
    assert schema["required"] == ["group_id"]
    assert schema["properties"]["confirm"]["default"] is False


async def test_the_wrapper_matches_the_tool_it_delegates_to(listed):
    wrapper = inspect.signature(server.migrate_embeddings)
    tool = inspect.signature(migration_tools.migrate_embeddings)

    assert list(wrapper.parameters) == list(tool.parameters)
    assert wrapper.parameters["confirm"].default is False
    assert wrapper.parameters["ctx"].kind is inspect.Parameter.KEYWORD_ONLY
    first = lambda f: (f.__doc__ or "").strip().splitlines()[0]  # noqa: E731
    assert first(server.migrate_embeddings) == first(migration_tools.migrate_embeddings)
    assert listed.description.startswith(first(server.migrate_embeddings))
