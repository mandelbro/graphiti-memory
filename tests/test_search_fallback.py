"""Search falls back to keyword-only with a notice (spec Batch 3a, tests 9-10; D11)."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode
from graphiti_core.search import search_config_recipes as recipes
from graphiti_core.search.search_config import (
    CommunityReranker,
    CommunitySearchConfig,
    CommunitySearchMethod,
    EdgeReranker,
    EdgeSearchMethod,
    NodeReranker,
    NodeSearchMethod,
    SearchConfig,
    SearchResults,
)

from src.embedding_profile import guard
from src.embedding_profile.profile import EmbedderIdentity
from src.graphiti_mcp_server import GRAPHITI_MCP_INSTRUCTIONS
from src.models import ErrorResponse, FactSearchResponse, NodeSearchResponse
from src.tools import search_tools
from src.tools.search_tools import build_search_config

pytestmark = pytest.mark.unit

CONFIGURED = EmbedderIdentity("ollama", "qwen3-embedding:0.6b", 1024)
NOTICE = "Tell the user: group g has no embedder profile; results are keyword-only."
FALL_BACK = guard.GuardDecision(allow_write=False, vector_search=False, notice=NOTICE)
HYBRID = guard.GuardDecision(allow_write=True, vector_search=True, notice=None)

RECIPES = {
    "node_rrf": recipes.NODE_HYBRID_SEARCH_RRF,
    "node_distance": recipes.NODE_HYBRID_SEARCH_NODE_DISTANCE,
    "node_mmr": recipes.NODE_HYBRID_SEARCH_MMR,
    "node_cross_encoder": recipes.NODE_HYBRID_SEARCH_CROSS_ENCODER,
    "edge_rrf": recipes.EDGE_HYBRID_SEARCH_RRF,
    "edge_distance": recipes.EDGE_HYBRID_SEARCH_NODE_DISTANCE,
    "edge_mmr": recipes.EDGE_HYBRID_SEARCH_MMR,
    "edge_cross_encoder": recipes.EDGE_HYBRID_SEARCH_CROSS_ENCODER,
    "node_episode_mentions": recipes.NODE_HYBRID_SEARCH_EPISODE_MENTIONS,
    "edge_episode_mentions": recipes.EDGE_HYBRID_SEARCH_EPISODE_MENTIONS,
    "combined_rrf": recipes.COMBINED_HYBRID_SEARCH_RRF,
    "combined_mmr": recipes.COMBINED_HYBRID_SEARCH_MMR,
    "combined_cross_encoder": recipes.COMBINED_HYBRID_SEARCH_CROSS_ENCODER,
}

DROPPED_RERANKERS = {
    EdgeReranker.mmr: EdgeReranker.rrf,
    EdgeReranker.cross_encoder: EdgeReranker.rrf,
    NodeReranker.mmr: NodeReranker.rrf,
    NodeReranker.cross_encoder: NodeReranker.rrf,
}


@pytest.mark.parametrize("name", RECIPES)
def test_keyword_only_config_has_exactly_the_bm25_method_for_each_scope_the_recipe_has(
    name,
):
    recipe = RECIPES[name]

    config = build_search_config(recipe, vector_search=False, limit=7)

    assert config.limit == 7
    # No scope may appear or disappear, except communities, which the fallback never searches.
    assert (config.node_config is None) == (recipe.node_config is None)
    assert (config.edge_config is None) == (recipe.edge_config is None)
    assert config.episode_config == recipe.episode_config  # keyword-only already
    assert config.community_config is None
    if config.node_config and recipe.node_config:
        assert config.node_config.search_methods == [NodeSearchMethod.bm25]
        want = DROPPED_RERANKERS.get(
            recipe.node_config.reranker, recipe.node_config.reranker
        )
        assert config.node_config.reranker == want
    if config.edge_config and recipe.edge_config:
        assert config.edge_config.search_methods == [EdgeSearchMethod.bm25]
        want = DROPPED_RERANKERS.get(
            recipe.edge_config.reranker, recipe.edge_config.reranker
        )
        assert config.edge_config.reranker == want


def test_episode_mentions_reranker_is_kept_in_the_fallback():
    # It orders by how often episodes mention a node, and never needs a query vector.
    config = build_search_config(
        recipes.NODE_HYBRID_SEARCH_EPISODE_MENTIONS, vector_search=False, limit=5
    )
    assert config.node_config is not None
    assert config.node_config.reranker == NodeReranker.episode_mentions


def test_node_distance_reranker_is_kept_in_the_keyword_fallback():
    # It orders by graph distance and never needs a query vector.
    config = build_search_config(
        recipes.NODE_HYBRID_SEARCH_NODE_DISTANCE, vector_search=False, limit=5
    )
    assert config.node_config is not None
    assert config.node_config.reranker == NodeReranker.node_distance


def test_mmr_and_cross_encoder_rerankers_become_rrf_in_the_fallback():
    node = build_search_config(
        recipes.NODE_HYBRID_SEARCH_MMR, vector_search=False, limit=5
    )
    edge = build_search_config(
        recipes.EDGE_HYBRID_SEARCH_CROSS_ENCODER, vector_search=False, limit=5
    )
    assert node.node_config is not None and edge.edge_config is not None
    assert node.node_config.reranker == NodeReranker.rrf
    assert edge.edge_config.reranker == EdgeReranker.rrf


def test_community_cosine_or_mmr_is_removed_in_the_fallback():
    recipe = SearchConfig(
        community_config=CommunitySearchConfig(
            search_methods=[CommunitySearchMethod.cosine_similarity],
            reranker=CommunityReranker.mmr,
        )
    )
    assert (
        build_search_config(recipe, vector_search=False, limit=5).community_config
        is None
    )


@pytest.mark.parametrize("name", RECIPES)
def test_building_a_config_never_mutates_the_recipe(name):
    recipe = RECIPES[name]
    before = recipe.model_dump()

    build_search_config(recipe, vector_search=False, limit=3)
    build_search_config(recipe, vector_search=True, limit=3)

    assert recipe.model_dump() == before


def test_hybrid_config_is_the_recipe_with_only_the_limit_changed():
    config = build_search_config(
        recipes.EDGE_HYBRID_SEARCH_RRF, vector_search=True, limit=4
    )
    expected = recipes.EDGE_HYBRID_SEARCH_RRF.model_copy(deep=True)
    expected.limit = 4
    assert config == expected


# Tool level
def make_node():
    return EntityNode(
        name="Zorblax", group_id="g", summary="s", created_at=datetime.now(UTC)
    )


def make_edge():
    return EntityEdge(
        source_node_uuid="a",
        target_node_uuid="b",
        name="LIKES",
        fact="Zorblax likes pie",
        group_id="g",
        created_at=datetime.now(UTC),
    )


@pytest.fixture
def client(monkeypatch):
    fake = Mock(name="graphiti")
    fake.embedder = Mock(create=AsyncMock(), create_batch=AsyncMock())
    fake.search_ = AsyncMock(return_value=SearchResults())
    monkeypatch.setattr(search_tools, "graphiti_client", fake)
    monkeypatch.setattr(search_tools, "config", SimpleNamespace(group_id=None))
    monkeypatch.setattr(search_tools, "initialization_manager", Mock(is_ready=True))
    return fake


@pytest.fixture
def decide(monkeypatch):
    def install(decision):
        check = AsyncMock(return_value=decision)
        monkeypatch.setattr(guard, "check_groups", check)
        return check

    return install


def used_config(client) -> SearchConfig:
    return client.search_.await_args.kwargs["config"]


def never_embedded(client):
    # These checks cannot fail on their own: search_ is mocked, so nothing here could embed.
    # The real-Neo4j file (test_search_fallback_neo4j.py) carries the assertion that matters,
    # with a spy on the embedder the Graphiti client actually holds and a control that trips it.
    client.embedder.create.assert_not_awaited()
    client.embedder.create_batch.assert_not_awaited()


# Test 9
async def test_node_search_on_a_blocked_group_is_keyword_only_with_the_notice(
    client, decide
):
    check = decide(FALL_BACK)
    client.search_.return_value = SearchResults(nodes=[make_node()])

    response = await search_tools.search_memory_nodes("zorblax", group_ids=["g"])

    assert isinstance(response, NodeSearchResponse)
    check.assert_awaited_once_with(["g"])
    config = used_config(client)
    assert config.node_config is not None
    assert config.node_config.search_methods == [NodeSearchMethod.bm25]
    never_embedded(client)
    assert response.notice == NOTICE and response.notice.startswith("Tell the user:")
    assert [n.name for n in response.nodes] == ["Zorblax"]


async def test_fact_search_on_a_blocked_group_is_keyword_only_with_the_notice(
    client, decide
):
    decide(FALL_BACK)
    client.search_.return_value = SearchResults(edges=[make_edge()])

    response = await search_tools.search_memory_facts(
        "pie", group_ids=["g"], max_facts=3
    )

    assert isinstance(response, FactSearchResponse)
    config = used_config(client)
    assert config.edge_config is not None
    assert config.edge_config.search_methods == [EdgeSearchMethod.bm25]
    assert config.limit == 3
    never_embedded(client)
    assert response.notice == NOTICE
    assert [f["fact"] for f in response.facts] == ["Zorblax likes pie"]


async def test_searches_on_clean_groups_stay_hybrid_with_no_notice(client, decide):
    decide(HYBRID)

    nodes = await search_tools.search_memory_nodes("q", group_ids=["g"])
    facts = await search_tools.search_memory_facts("q", group_ids=["g"])

    assert isinstance(nodes, NodeSearchResponse) and isinstance(
        facts, FactSearchResponse
    )
    assert nodes.notice is None and facts.notice is None
    first, second = client.search_.await_args_list
    assert (
        NodeSearchMethod.cosine_similarity
        in first.kwargs["config"].node_config.search_methods
    )
    assert (
        EdgeSearchMethod.cosine_similarity
        in second.kwargs["config"].edge_config.search_methods
    )


async def test_center_node_search_uses_the_node_distance_recipe_in_the_fallback(
    client, decide
):
    decide(FALL_BACK)

    await search_tools.search_memory_facts("q", group_ids=["g"], center_node_uuid="c")
    await search_tools.search_memory_nodes("q", group_ids=["g"], center_node_uuid="c")

    edge_call, node_call = client.search_.await_args_list
    assert edge_call.kwargs["config"].edge_config.reranker == EdgeReranker.node_distance
    assert node_call.kwargs["config"].node_config.reranker == NodeReranker.node_distance
    assert edge_call.kwargs["center_node_uuid"] == "c"


# Test 10
async def test_notice_is_present_when_the_keyword_search_finds_nothing(client, decide):
    decide(FALL_BACK)

    nodes = await search_tools.search_memory_nodes("none", group_ids=["g"])
    facts = await search_tools.search_memory_facts("none", group_ids=["g"])

    assert isinstance(nodes, NodeSearchResponse) and nodes.nodes == []
    assert isinstance(facts, FactSearchResponse) and facts.facts == []
    assert nodes.notice == NOTICE and facts.notice == NOTICE


async def test_notice_is_present_when_the_search_raises(client, decide):
    decide(FALL_BACK)
    client.search_.side_effect = RuntimeError("neo4j down")

    nodes = await search_tools.search_memory_nodes("q", group_ids=["g"])
    facts = await search_tools.search_memory_facts("q", group_ids=["g"])

    for response in (nodes, facts):
        assert isinstance(response, ErrorResponse)
        assert "neo4j down" in response.error
        assert response.notice == NOTICE


async def test_search_scope_passed_to_the_guard_is_the_effective_group_ids(
    client, decide, monkeypatch
):
    check = decide(HYBRID)
    monkeypatch.setattr(
        search_tools, "config", SimpleNamespace(group_id="server-default")
    )

    await search_tools.search_memory_nodes("q")
    await search_tools.search_memory_facts("q", group_ids=[])

    assert [call.args[0] for call in check.await_args_list] == [["server-default"], []]


def test_server_instructions_tell_agents_to_relay_notices():
    assert (
        "If a tool result contains a notice starting 'Tell the user:', relay it verbatim."
        in GRAPHITI_MCP_INSTRUCTIONS
    )


async def test_search_with_an_unconfigured_guard_is_an_error_not_a_hybrid_search(
    client,
):
    guard.reset()

    nodes = await search_tools.search_memory_nodes("q", group_ids=["g"])
    facts = await search_tools.search_memory_facts("q", group_ids=["g"])

    for response in (nodes, facts):
        assert isinstance(response, ErrorResponse)
        assert "not configured" in response.error
    client.search_.assert_not_awaited()


# E11 through the real tools (Zod 3a concern): a failing guard query is a keyword-only
# search with a notice, never an error response and never a hybrid search.
@pytest.fixture
def failing_guard(monkeypatch):
    async def boom(*args, **kwargs):
        raise RuntimeError("neo4j down")

    monkeypatch.setattr(guard, "get_group_status", boom)
    monkeypatch.setattr(guard, "list_group_statuses", boom)
    guard.configure(object(), CONFIGURED)
    yield
    guard.reset()


async def test_node_search_with_a_failing_guard_query_is_keyword_only_with_a_notice(
    client, failing_guard
):
    client.search_.return_value = SearchResults(nodes=[make_node()])

    response = await search_tools.search_memory_nodes("q", group_ids=["g"])

    assert isinstance(response, NodeSearchResponse)
    assert response.notice is not None and response.notice.startswith("Tell the user:")
    assert "unknown" in response.notice
    node_config = used_config(client).node_config
    assert node_config is not None and node_config.search_methods == [
        NodeSearchMethod.bm25
    ]
    assert [n.name for n in response.nodes] == ["Zorblax"]


async def test_fact_search_with_a_failing_guard_query_is_keyword_only_with_a_notice(
    client, failing_guard
):
    client.search_.return_value = SearchResults(edges=[make_edge()])

    response = await search_tools.search_memory_facts("q", group_ids=["g"])

    assert isinstance(response, FactSearchResponse)
    assert response.notice is not None and "unknown" in response.notice
    edge_config = used_config(client).edge_config
    assert edge_config is not None and edge_config.search_methods == [
        EdgeSearchMethod.bm25
    ]
    assert [f["fact"] for f in response.facts] == ["Zorblax likes pie"]
