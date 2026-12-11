"""Formatting utilities for Graphiti MCP Server.

This module contains functions for formatting and transforming data
structures, particularly for API responses and result formatting.
"""

from typing import Any

from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EntityNode

from src.models import NodeResult


def strip_embedding_attributes(attributes: dict[str, Any]) -> dict[str, Any]:
    """Drop every attribute whose key contains `_embedding` (vectors are never tool output)."""
    return {k: v for k, v in attributes.items() if "_embedding" not in k}


def format_node_result(node: EntityNode) -> NodeResult:
    """Format an entity node into a search result, without any embedding attributes."""
    return NodeResult(
        uuid=node.uuid,
        name=node.name,
        summary=getattr(node, "summary", ""),
        labels=getattr(node, "labels", []),
        group_id=node.group_id,
        created_at=node.created_at.isoformat(),
        attributes=strip_embedding_attributes(getattr(node, "attributes", {})),
    )


def format_fact_result(edge: EntityEdge) -> dict[str, Any]:
    """Format an entity edge into a readable result.

    Since EntityEdge is a Pydantic BaseModel, we can use its built-in serialization capabilities.

    Args:
        edge: The EntityEdge to format

    Returns:
        A dictionary representation of the edge with serialized dates and no embeddings
    """
    result = edge.model_dump(mode="json", exclude={"fact_embedding"})
    result["attributes"] = strip_embedding_attributes(result.get("attributes", {}))
    return result
