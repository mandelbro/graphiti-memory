"""
Response Models for Graphiti MCP Server

This module contains response model classes used for API responses
and data transfer between components.
"""

from typing import Any

from pydantic import BaseModel


class ErrorResponse(BaseModel):
    """Standard error response model."""

    error: str
    details: dict[str, Any] | None = None
    notice: str | None = None


class SuccessResponse(BaseModel):
    """Standard success response model."""

    message: str


class NodeResult(BaseModel):
    """Model representing a node search result."""

    uuid: str
    name: str
    summary: str
    labels: list[str]
    group_id: str
    created_at: str
    attributes: dict[str, Any]


class NodeSearchResponse(BaseModel):
    """Response model for node search operations."""

    message: str
    nodes: list[NodeResult]
    notice: str | None = None


class FactSearchResponse(BaseModel):
    """Response model for fact search operations."""

    message: str
    facts: list[dict[str, Any]]
    notice: str | None = None


class EpisodeSearchResponse(BaseModel):
    """Response model for episode search operations."""

    message: str
    episodes: list[dict[str, Any]]


class StatusResponse(BaseModel):
    """Response model for status operations."""

    status: str
    message: str
    details: dict[str, Any] | None = None


class MigrationPlanResponse(BaseModel):
    """What `migrate_embeddings` would rewrite in a group (spec D12)."""

    group_id: str
    source: str | None
    target: str
    entities: int
    facts: int
    estimated_seconds: float | None = None
