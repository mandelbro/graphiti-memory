"""
Search-related MCP tools for Graphiti.

This module contains MCP tool logic related to search operations:
- Searching nodes in memory
- Searching facts (edges) in memory
"""

import logging
from typing import cast

from graphiti_core import Graphiti
from graphiti_core.search.search_config import (
    EdgeReranker,
    EdgeSearchMethod,
    NodeReranker,
    NodeSearchMethod,
    SearchConfig,
)
from graphiti_core.search.search_config_recipes import (
    EDGE_HYBRID_SEARCH_NODE_DISTANCE,
    EDGE_HYBRID_SEARCH_RRF,
    NODE_HYBRID_SEARCH_NODE_DISTANCE,
    NODE_HYBRID_SEARCH_RRF,
)
from graphiti_core.search.search_filters import SearchFilters

from src.config import GraphitiConfig
from src.embedding_profile import guard
from src.models import (
    ErrorResponse,
    FactSearchResponse,
    NodeSearchResponse,
)
from src.utils import format_fact_result, format_node_result
from src.utils.initialization_state import initialization_manager

# Get logger for this module
logger = logging.getLogger(__name__)

# These will be imported/set from the main module
graphiti_client: Graphiti | None = None
config: GraphitiConfig | None = None


def set_globals(client: Graphiti | None, server_config: GraphitiConfig) -> None:
    """Set global variables from the main module."""
    global graphiti_client, config
    graphiti_client = client
    config = server_config


_QUERY_VECTOR_RERANKERS = {
    EdgeReranker.mmr: EdgeReranker.rrf,
    EdgeReranker.cross_encoder: EdgeReranker.rrf,
    NodeReranker.mmr: NodeReranker.rrf,
    NodeReranker.cross_encoder: NodeReranker.rrf,
}


def build_search_config(
    recipe: SearchConfig, *, vector_search: bool, limit: int
) -> SearchConfig:
    """Copy a recipe for one call; without vector search it keeps only BM25 (D11).

    Methods other than BM25 are dropped, and MMR and cross-encoder rerankers become RRF. The
    community scope is dropped: there are no Community nodes and communities are out of scope
    (E15), so nothing is lost. The recipe itself is never mutated.
    """
    config = recipe.model_copy(deep=True)
    config.limit = limit
    if vector_search:
        return config
    if config.node_config:
        config.node_config.search_methods = [NodeSearchMethod.bm25]
        config.node_config.reranker = _QUERY_VECTOR_RERANKERS.get(
            config.node_config.reranker, config.node_config.reranker
        )
    if config.edge_config:
        config.edge_config.search_methods = [EdgeSearchMethod.bm25]
        config.edge_config.reranker = _QUERY_VECTOR_RERANKERS.get(
            config.edge_config.reranker, config.edge_config.reranker
        )
    config.community_config = None
    return config


async def search_memory_nodes(
    query: str,
    group_ids: list[str] | None = None,
    max_nodes: int = 10,
    center_node_uuid: str | None = None,
    entity: str = "",
) -> NodeSearchResponse | ErrorResponse:
    """Search the graph memory for relevant node summaries.

    These contain a summary of all of a node's relationships with other nodes.
    """
    global graphiti_client, config

    # Check initialization state first
    if not initialization_manager.is_ready:
        not_ready_info = initialization_manager.get_not_ready_response()
        return ErrorResponse(error=not_ready_info["error"], details=not_ready_info)

    if graphiti_client is None:
        return ErrorResponse(error="Graphiti client not initialized")

    notice: str | None = None
    try:
        # Use the provided group_ids or fall back to the default from config if none provided
        if group_ids is not None:
            effective_group_ids = group_ids
        else:
            effective_group_ids = (
                [config.group_id] if (config and config.group_id) else []
            )

        decision = await guard.check_groups(effective_group_ids)
        notice = decision.notice

        recipe = (
            NODE_HYBRID_SEARCH_NODE_DISTANCE
            if center_node_uuid is not None
            else NODE_HYBRID_SEARCH_RRF
        )
        search_config = build_search_config(
            recipe, vector_search=decision.vector_search, limit=max_nodes
        )

        filters = SearchFilters()
        if entity != "":
            filters.node_labels = [entity]

        # We've already checked that graphiti_client is not None above
        assert graphiti_client is not None

        # Use cast to help the type checker understand that graphiti_client is not None
        client = cast(Graphiti, graphiti_client)

        search_results = await client.search_(
            query=query,
            config=search_config,
            group_ids=effective_group_ids,
            center_node_uuid=center_node_uuid,
            search_filter=filters,
        )

        if not search_results.nodes:
            return NodeSearchResponse(
                message="No relevant nodes found", nodes=[], notice=notice
            )

        # Format the node results
        formatted_nodes = [format_node_result(node) for node in search_results.nodes]

        return NodeSearchResponse(
            message="Nodes retrieved successfully", nodes=formatted_nodes, notice=notice
        )
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Error searching nodes: {error_msg}")
        return ErrorResponse(error=f"Error searching nodes: {error_msg}", notice=notice)


async def search_memory_facts(
    query: str,
    group_ids: list[str] | None = None,
    max_facts: int = 10,
    center_node_uuid: str | None = None,
) -> FactSearchResponse | ErrorResponse:
    """Search the graph memory for relevant facts."""
    global graphiti_client, config

    # Check initialization state first
    if not initialization_manager.is_ready:
        not_ready_info = initialization_manager.get_not_ready_response()
        return ErrorResponse(error=not_ready_info["error"], details=not_ready_info)

    if graphiti_client is None:
        return ErrorResponse(error="Graphiti client not initialized")

    notice: str | None = None
    try:
        # Validate max_facts parameter
        if max_facts <= 0:
            return ErrorResponse(error="max_facts must be a positive integer")

        # Use the provided group_ids or fall back to the default from config if none provided
        if group_ids is not None:
            effective_group_ids = group_ids
        else:
            effective_group_ids = (
                [config.group_id] if (config and config.group_id) else []
            )

        # We've already checked that graphiti_client is not None above
        assert graphiti_client is not None

        # Use cast to help the type checker understand that graphiti_client is not None
        client = cast(Graphiti, graphiti_client)

        decision = await guard.check_groups(effective_group_ids)
        notice = decision.notice

        recipe = (
            EDGE_HYBRID_SEARCH_NODE_DISTANCE
            if center_node_uuid is not None
            else EDGE_HYBRID_SEARCH_RRF
        )
        search_results = await client.search_(
            query=query,
            config=build_search_config(
                recipe, vector_search=decision.vector_search, limit=max_facts
            ),
            group_ids=effective_group_ids,
            center_node_uuid=center_node_uuid,
            search_filter=SearchFilters(),
        )

        if not search_results.edges:
            return FactSearchResponse(
                message="No relevant facts found", facts=[], notice=notice
            )

        facts = [format_fact_result(edge) for edge in search_results.edges]
        return FactSearchResponse(
            message="Facts retrieved successfully", facts=facts, notice=notice
        )
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Error searching facts: {error_msg}")
        return ErrorResponse(error=f"Error searching facts: {error_msg}", notice=notice)
