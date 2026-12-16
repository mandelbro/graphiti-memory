"""Embedder identity, group state and the storage schema for embedder profiles (spec D1-D3)."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from graphiti_core.driver.driver import GraphDriver

from src.config.embedder_config import GraphitiEmbedderConfig, MissingEmbedderDimension

GroupState = Literal["new", "match", "unverified", "mismatch", "migrating", "stalled"]

_CONSTRAINTS = (
    "CREATE CONSTRAINT embedding_profile_group IF NOT EXISTS "
    "FOR (p:EmbeddingProfile) REQUIRE p.group_id IS UNIQUE",
    "CREATE CONSTRAINT embedding_shadow_target IF NOT EXISTS "
    "FOR (s:EmbeddingShadow) REQUIRE (s.target_uuid, s.kind) IS UNIQUE",
    "CREATE CONSTRAINT embedding_writer_lease_id IF NOT EXISTS "
    "FOR (l:EmbeddingWriterLease) REQUIRE l.lease_id IS UNIQUE",
)
_RECORD_LABELS = ("EmbeddingProfile", "EmbeddingShadow", "EmbeddingWriterLease")


def _normalize_model(model: str) -> str:
    model = model.strip().lower()
    return model.removesuffix(":latest")


@dataclass(frozen=True)
class EmbedderIdentity:
    provider: str  # recorded for humans; never compared
    model: str
    dimension: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "model", _normalize_model(self.model))

    def same_space(self, other: "EmbedderIdentity") -> bool:
        return self.model == other.model and self.dimension == other.dimension

    def __str__(self) -> str:
        return f"{self.model}@{self.dimension}"


@dataclass(frozen=True)
class MigrationProgress:
    migration_id: str
    target: EmbedderIdentity
    phase: Literal["reembed", "swap"]
    owner_id: str
    lease_age_seconds: (
        float | None
    )  # None: neither a renewal nor a start time is recorded
    entities_done: int
    entities_total: int
    facts_done: int
    facts_total: int
    last_error: str | None
    last_error_at: datetime | None


@dataclass(frozen=True)
class GroupStatus:
    group_id: str
    state: GroupState
    stored: EmbedderIdentity | None
    configured: EmbedderIdentity
    stored_dimensions: list[int]
    migration: MigrationProgress | None


def identity_from_config(cfg: GraphitiEmbedderConfig) -> EmbedderIdentity:
    if cfg.provider == "ollama":
        return EmbedderIdentity(
            cfg.provider, cfg.ollama_embedding_model, cfg.ollama_embedding_dim
        )
    if cfg.embedding_dim is None:
        raise MissingEmbedderDimension(cfg.provider)
    return EmbedderIdentity(cfg.provider, cfg.model, cfg.embedding_dim)


def derive_state(
    *,
    configured: EmbedderIdentity,
    stored: EmbedderIdentity | None,
    status: str | None,
    has_vectors: bool,
    lease_expired: bool,
) -> GroupState:
    if status == "migrating":
        return "stalled" if lease_expired else "migrating"
    if status is None or stored is None:
        return "unverified" if has_vectors else "new"
    return "match" if stored.same_space(configured) else "mismatch"


async def ensure_schema(driver: GraphDriver) -> None:
    for statement in _CONSTRAINTS:
        await driver.execute_query(statement)


async def delete_group_records(driver: GraphDriver, group_id: str) -> None:
    for label in _RECORD_LABELS:
        await driver.execute_query(
            f"MATCH (n:{label} {{group_id: $g}}) DETACH DELETE n",
            params={"g": group_id},
        )


# The items a migration re-embeds: one definition for the re-embed loop, plan's counts and
# sample, and the progress totals. Each is a MATCH ... WHERE, so callers may append AND/RETURN.
SELECTABLE = {
    "node": "MATCH (e:Entity {group_id: $g}) WHERE e.name IS NOT NULL AND e.name <> ''",
    "edge": "MATCH ()-[r:RELATES_TO {group_id: $g}]->() "
    "WHERE r.fact IS NOT NULL AND r.fact <> ''",
}

# Every lease comparison happens in Cypher against datetime() (N2); $now is a test override.
_STATE_QUERY = """
OPTIONAL MATCH (p:EmbeddingProfile {group_id: $g})
RETURN p.provider AS provider, p.model AS model, p.dimension AS dimension, p.status AS status,
       coalesce(p.lease_until <= coalesce($now, datetime()), true) AS lease_expired,
       EXISTS { MATCH (e:Entity {group_id: $g}) WHERE e.name_embedding IS NOT NULL }
         OR EXISTS { MATCH ()-[r:RELATES_TO {group_id: $g}]->() WHERE r.fact_embedding IS NOT NULL }
         AS has_vectors
"""

_PROGRESS_QUERY = f"""
MATCH (p:EmbeddingProfile {{group_id: $g}})
RETURN p.migration_id AS migration_id, p.target_provider AS target_provider,
       p.target_model AS target_model, p.target_dimension AS target_dimension,
       p.phase AS phase, p.owner_id AS owner_id,
       p.last_error AS last_error, p.last_error_at AS last_error_at,
       duration.inSeconds(
         coalesce(p.lease_renewed_at, p.migration_started_at), coalesce($now, datetime())
       ).milliseconds / 1000.0 AS lease_age_seconds,
       COUNT {{ {SELECTABLE["node"]} }} AS entities_total,
       COUNT {{ {SELECTABLE["edge"]} }} AS facts_total,
       COUNT {{ MATCH (s:EmbeddingShadow {{group_id: $g, kind: 'node', migration_id: p.migration_id}}) }}
         AS node_shadows,
       COUNT {{ MATCH (s:EmbeddingShadow {{group_id: $g, kind: 'edge', migration_id: p.migration_id}}) }}
         AS edge_shadows
"""

_PROBE_QUERY = """
CALL {
  MATCH (e:Entity {group_id: $g}) WHERE e.name_embedding IS NOT NULL
  RETURN DISTINCT size(e.name_embedding) AS size
  UNION
  MATCH ()-[r:RELATES_TO {group_id: $g}]->() WHERE r.fact_embedding IS NOT NULL
  RETURN DISTINCT size(r.fact_embedding) AS size
}
RETURN size ORDER BY size
"""

_GROUPS_QUERY = """
MATCH (p:EmbeddingProfile) WHERE p.group_id IS NOT NULL RETURN p.group_id AS group_id
UNION
MATCH (e:Entity) WHERE e.group_id IS NOT NULL RETURN DISTINCT e.group_id AS group_id
"""


def _done(phase: str, total: int, shadows: int) -> int:
    """Shadows written so far while re-embedding; total minus the shadows left while swapping."""
    return max(total - shadows, 0) if phase == "swap" else shadows


async def _migration_progress(
    driver: GraphDriver, group_id: str, now: datetime | None
) -> MigrationProgress | None:
    records, _, _ = await driver.execute_query(
        _PROGRESS_QUERY, params={"g": group_id, "now": now}
    )
    row = records[0]
    if (
        row["target_model"] is None
    ):  # a profile without migration fields has no progress to show
        return None
    last_error_at = row["last_error_at"]
    return MigrationProgress(
        migration_id=row["migration_id"],
        target=EmbedderIdentity(
            row["target_provider"], row["target_model"], row["target_dimension"]
        ),
        phase=row["phase"],
        owner_id=row["owner_id"],
        lease_age_seconds=row["lease_age_seconds"],
        entities_done=_done(row["phase"], row["entities_total"], row["node_shadows"]),
        entities_total=row["entities_total"],
        facts_done=_done(row["phase"], row["facts_total"], row["edge_shadows"]),
        facts_total=row["facts_total"],
        last_error=row["last_error"],
        last_error_at=last_error_at.to_native() if last_error_at else None,
    )


async def get_group_status(
    driver: GraphDriver,
    group_id: str,
    configured: EmbedderIdentity,
    *,
    probe: bool = False,
    now: datetime | None = None,
) -> GroupStatus:
    records, _, _ = await driver.execute_query(
        _STATE_QUERY, params={"g": group_id, "now": now}
    )
    row = records[0]
    stored = (
        EmbedderIdentity(row["provider"], row["model"], row["dimension"])
        if row["model"] is not None
        else None
    )
    state = derive_state(
        configured=configured,
        stored=stored,
        status=row["status"],
        has_vectors=row["has_vectors"],
        lease_expired=row["lease_expired"],
    )
    sizes: list[int] = []
    if probe:
        probed, _, _ = await driver.execute_query(_PROBE_QUERY, params={"g": group_id})
        sizes = [record["size"] for record in probed]
    migration = (
        await _migration_progress(driver, group_id, now)
        if state in ("migrating", "stalled")
        else None
    )
    return GroupStatus(group_id, state, stored, configured, sizes, migration)


async def list_group_statuses(
    driver: GraphDriver,
    configured: EmbedderIdentity,
    *,
    probe: bool = False,
    now: datetime | None = None,
) -> list[GroupStatus]:
    records, _, _ = await driver.execute_query(_GROUPS_QUERY)
    groups = sorted(record["group_id"] for record in records)
    return [
        await get_group_status(driver, group, configured, probe=probe, now=now)
        for group in groups
    ]
