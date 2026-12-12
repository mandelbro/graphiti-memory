"""Tool payloads never carry embedding attributes (spec Batch 2, test 6; D1 belt and braces)."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode
from graphiti_core.search.search_config import SearchResults

from src.embedding_profile import guard
from src.models import FactSearchResponse, NodeSearchResponse
from src.tools import search_tools

pytestmark = pytest.mark.unit

VEC = [0.1, 0.2]
INJECTED = {
    "name_embedding": VEC,
    "fact_embedding": VEC,
    "name_embedding_pending": VEC,
    "x_embedding_y": VEC,
    "kept": "value",
}


@pytest.fixture
def client(monkeypatch):
    # The guard has its own tests; here every group is clean.
    monkeypatch.setattr(
        guard,
        "check_groups",
        AsyncMock(return_value=guard.GuardDecision(True, True, None)),
    )
    fake = Mock(name="graphiti")
    monkeypatch.setattr(search_tools, "graphiti_client", fake)
    monkeypatch.setattr(search_tools, "config", SimpleNamespace(group_id="g"))
    monkeypatch.setattr(search_tools, "initialization_manager", Mock(is_ready=True))
    return fake


async def test_node_search_payload_drops_every_embedding_attribute(client):
    node = EntityNode(
        name="n",
        group_id="g",
        summary="s",
        created_at=datetime.now(UTC),
        name_embedding=VEC,
        attributes=dict(INJECTED),
    )
    client.search_ = AsyncMock(return_value=SearchResults(nodes=[node]))

    response = await search_tools.search_memory_nodes("q")

    assert isinstance(response, NodeSearchResponse)
    assert response.nodes[0].attributes == {"kept": "value"}
    assert "name_embedding" not in response.nodes[0].model_dump()


async def test_fact_search_payload_drops_every_embedding_attribute(client):
    edge = EntityEdge(
        source_node_uuid="a",
        target_node_uuid="b",
        name="LIKES",
        fact="f",
        group_id="g",
        created_at=datetime.now(UTC),
        fact_embedding=VEC,
        attributes=dict(INJECTED),
    )
    client.search_ = AsyncMock(return_value=SearchResults(edges=[edge]))

    response = await search_tools.search_memory_facts("q")

    assert isinstance(response, FactSearchResponse)
    fact = response.facts[0]
    assert fact["attributes"] == {"kept": "value"}
    assert "fact_embedding" not in fact
