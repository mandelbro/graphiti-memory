"""Fallback search against a real graph with a spying embedder (spec Batch 3a, tests 9 and 11).

Needs the throwaway Neo4j. The embedder spy covers both `create` and `create_batch` of the
embedder object the Graphiti client actually holds.
"""

import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from graphiti_core import Graphiti
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.llm_client.client import LLMClient

from src.embedding_profile import guard
from src.embedding_profile.profile import EmbedderIdentity
from src.models import FactSearchResponse, NodeSearchResponse
from src.tools import search_tools

pytestmark = pytest.mark.integration

CONFIGURED = EmbedderIdentity("ollama", "qwen3-embedding:0.6b", 1024)
VEC = [0.1] * 1024


class SpyEmbedder(EmbedderClient):
    def __init__(self):
        self.calls: list[str] = []

    async def create(self, input_data):
        self.calls.append("create")
        return VEC

    async def create_batch(self, input_data_list):
        self.calls.append("create_batch")
        return [VEC for _ in input_data_list]


@pytest.fixture
def embedder():
    return SpyEmbedder()


@pytest.fixture
async def tools(neo4j_driver, embedder, monkeypatch):
    await neo4j_driver.build_indices_and_constraints()
    client = Graphiti(
        graph_driver=neo4j_driver,
        llm_client=MagicMock(spec=LLMClient),
        embedder=embedder,
        cross_encoder=MagicMock(spec=CrossEncoderClient),
    )
    monkeypatch.setattr(search_tools, "graphiti_client", client)
    monkeypatch.setattr(search_tools, "config", SimpleNamespace(group_id=None))
    monkeypatch.setattr(search_tools, "initialization_manager", Mock(is_ready=True))
    guard.configure(neo4j_driver, CONFIGURED)
    guard.invalidate()
    yield search_tools
    guard.invalidate()


async def seed_group(driver, group, *, profile: tuple[str, int] | None):
    a, b, edge = (str(uuid.uuid4()) for _ in range(3))
    await driver.execute_query(
        """
        CREATE (a:Entity {uuid: $a, group_id: $g, name: 'Zorblax', summary: 's',
                          name_embedding: $v, created_at: datetime()})
        CREATE (b:Entity {uuid: $b, group_id: $g, name: 'Quillfeather', summary: 's',
                          name_embedding: $v, created_at: datetime()})
        CREATE (a)-[:RELATES_TO {uuid: $e, group_id: $g, name: 'LIKES',
                                 fact: 'Zorblax likes Quillfeather',
                                 fact_embedding: $v, episodes: [], created_at: datetime()}]->(b)
        """,
        params={"a": a, "b": b, "e": edge, "g": group, "v": VEC},
    )
    if profile:
        await driver.execute_query(
            """CREATE (:EmbeddingProfile {group_id: $g, provider: 'ollama', model: $m,
                                          dimension: $d, status: 'active', writer_seq: 0})""",
            params={"g": group, "m": profile[0], "d": profile[1]},
        )


# Test 9, for real
async def test_mismatched_group_is_searched_by_keyword_without_embedding(
    neo4j_driver, group_id, tools, embedder
):
    await seed_group(neo4j_driver, group_id, profile=("nomic-embed-text", 768))

    nodes = await tools.search_memory_nodes("Zorblax", group_ids=[group_id])
    facts = await tools.search_memory_facts("Zorblax", group_ids=[group_id])

    assert embedder.calls == []
    assert isinstance(nodes, NodeSearchResponse) and isinstance(
        facts, FactSearchResponse
    )
    assert [n.name for n in nodes.nodes] == ["Zorblax"]
    assert [f["fact"] for f in facts.facts] == ["Zorblax likes Quillfeather"]
    for response in (nodes, facts):
        assert response.notice is not None
        assert response.notice.startswith("Tell the user:")
        assert group_id in response.notice


async def test_control_a_matching_group_embeds_the_query_and_has_no_notice(
    neo4j_driver, group_id, tools, embedder
):
    await seed_group(neo4j_driver, group_id, profile=("qwen3-embedding:0.6b", 1024))

    nodes = await tools.search_memory_nodes("Zorblax", group_ids=[group_id])
    facts = await tools.search_memory_facts("Zorblax", group_ids=[group_id])

    assert (
        embedder.calls
    )  # the spy sees the query embedding, so the assertion above can fail
    assert isinstance(nodes, NodeSearchResponse) and isinstance(
        facts, FactSearchResponse
    )
    assert nodes.notice is None and facts.notice is None
    assert [n.name for n in nodes.nodes][:1] == ["Zorblax"]


# Test 11, for real: one unverified group anywhere makes an unscoped search keyword-only
@pytest.mark.parametrize("scope", [None, []], ids=["none", "empty"])
async def test_unscoped_search_falls_back_when_any_group_is_unverified(
    neo4j_driver, group_id, tools, embedder, scope
):
    await seed_group(neo4j_driver, group_id, profile=None)  # vectors but no profile

    nodes = await tools.search_memory_nodes("Zorblax", group_ids=scope)
    facts = await tools.search_memory_facts("Zorblax", group_ids=scope)

    assert embedder.calls == []
    assert isinstance(nodes, NodeSearchResponse) and isinstance(
        facts, FactSearchResponse
    )
    for response in (nodes, facts):
        assert response.notice is not None and group_id in response.notice


# Test 11, Revision 7: a default group that matches is not affected by another group's state
async def test_server_default_group_that_matches_ignores_other_groups(
    neo4j_driver, group_id, tools, embedder, monkeypatch
):
    other = f"{group_id}-unverified"
    await seed_group(neo4j_driver, group_id, profile=("qwen3-embedding:0.6b", 1024))
    await seed_group(neo4j_driver, other, profile=None)
    monkeypatch.setattr(search_tools, "config", SimpleNamespace(group_id=group_id))
    try:
        nodes = await tools.search_memory_nodes(
            "Zorblax"
        )  # group_ids=None -> default group
    finally:
        await neo4j_driver.execute_query(
            "MATCH (n:Entity {group_id: $g}) DETACH DELETE n", params={"g": other}
        )

    assert isinstance(nodes, NodeSearchResponse)
    assert nodes.notice is None
    assert embedder.calls  # still hybrid: the query was embedded
