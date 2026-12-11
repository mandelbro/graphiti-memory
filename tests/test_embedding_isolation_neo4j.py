"""Shadow storage is invisible to graphiti (spec Batch 2, test 5; D1). Needs the throwaway Neo4j."""

import uuid
from unittest.mock import MagicMock

import pytest
from graphiti_core import Graphiti
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.edges import EntityEdge
from graphiti_core.embedder.client import EmbedderClient
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.nodes import EntityNode
from graphiti_core.search.search_config import (
    EdgeReranker,
    EdgeSearchConfig,
    EdgeSearchMethod,
    NodeReranker,
    NodeSearchConfig,
    NodeSearchMethod,
    SearchConfig,
)
from graphiti_core.search.search_filters import SearchFilters

pytestmark = pytest.mark.integration

VEC = [0.1] * 1024
# Keyword-only, so the search never needs an embedder.
BM25_ONLY = SearchConfig(
    node_config=NodeSearchConfig(
        search_methods=[NodeSearchMethod.bm25], reranker=NodeReranker.rrf
    ),
    edge_config=EdgeSearchConfig(
        search_methods=[EdgeSearchMethod.bm25], reranker=EdgeReranker.rrf
    ),
)


class NeverEmbeds(EmbedderClient):
    async def create(self, input_data):
        raise AssertionError("the keyword-only search must not embed")

    async def create_batch(self, input_data_list):
        raise AssertionError("the keyword-only search must not embed")


@pytest.fixture
async def seeded(neo4j_driver, group_id):
    """An entity pair and a fact, each with a live vector and a pending shadow (D1 layout)."""
    await neo4j_driver.build_indices_and_constraints()
    ids = {name: str(uuid.uuid4()) for name in ("a", "b", "edge")}
    await neo4j_driver.execute_query(
        """
        CREATE (a:Entity {uuid: $a, group_id: $g, name: 'Zorblax', summary: 's',
                          name_embedding: $v, created_at: datetime()})
        CREATE (b:Entity {uuid: $b, group_id: $g, name: 'Quillfeather', summary: 's',
                          name_embedding: $v, created_at: datetime()})
        CREATE (a)-[:RELATES_TO {uuid: $edge, group_id: $g, name: 'LIKES', fact: 'Zorblax likes Quillfeather',
                          fact_embedding: $v, episodes: [], created_at: datetime()}]->(b)
        CREATE (:EmbeddingProfile {group_id: $g, provider: 'ollama', model: 'm', dimension: 1024,
                                   status: 'migrating', writer_seq: 1,
                                   lease_until: datetime() + duration('PT1H')})
        CREATE (:EmbeddingShadow {group_id: $g, kind: 'node', target_uuid: $a, model: 'new',
                                  dimension: 1024, migration_id: 'm1', vec: $v})
        CREATE (:EmbeddingShadow {group_id: $g, kind: 'edge', target_uuid: $edge, model: 'new',
                                  dimension: 1024, migration_id: 'm1', vec: $v})
        """,
        params={**ids, "g": group_id, "v": VEC},
    )
    return ids


def embedding_keys(attributes: dict) -> list[str]:
    return [key for key in attributes if "_embedding" in key]


async def test_entity_and_edge_reads_show_no_embedding_attributes(neo4j_driver, seeded):
    node = await EntityNode.get_by_uuid(neo4j_driver, seeded["a"])
    edge = await EntityEdge.get_by_uuid(neo4j_driver, seeded["edge"])

    assert embedding_keys(node.attributes) == []
    assert embedding_keys(edge.attributes) == []


async def test_search_results_show_no_embedding_attributes_and_no_shadow_nodes(
    neo4j_driver, seeded, group_id
):
    client = Graphiti(
        graph_driver=neo4j_driver,
        llm_client=MagicMock(spec=LLMClient),
        embedder=NeverEmbeds(),
        cross_encoder=MagicMock(spec=CrossEncoderClient),
    )

    results = await client.search_(
        "Zorblax", config=BM25_ONLY, group_ids=[group_id], search_filter=SearchFilters()
    )

    assert {n.uuid for n in results.nodes} == {seeded["a"]}
    assert {e.uuid for e in results.edges} == {seeded["edge"]}
    for item in [*results.nodes, *results.edges]:
        assert embedding_keys(item.attributes) == []


async def test_control_an_embedding_property_on_the_entity_would_be_visible(
    neo4j_driver, seeded
):
    # Proves the assertions above can fail: D1 keeps pending vectors off graphiti's nodes
    # because a property of this kind on :Entity would surface in attributes.
    await neo4j_driver.execute_query(
        "MATCH (e:Entity {uuid: $a}) SET e.name_embedding_pending = $v",
        params={"a": seeded["a"], "v": VEC},
    )
    node = await EntityNode.get_by_uuid(neo4j_driver, seeded["a"])
    assert embedding_keys(node.attributes) == ["name_embedding_pending"]


async def test_control_an_embedding_property_on_the_edge_would_be_visible(
    neo4j_driver, seeded
):
    await neo4j_driver.execute_query(
        "MATCH ()-[r:RELATES_TO {uuid: $e}]->() SET r.fact_embedding_pending = $v",
        params={"e": seeded["edge"], "v": VEC},
    )
    edge = await EntityEdge.get_by_uuid(neo4j_driver, seeded["edge"])
    assert embedding_keys(edge.attributes) == ["fact_embedding_pending"]
