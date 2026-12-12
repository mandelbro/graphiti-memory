"""Writer and migration leases (spec D9, D10.1).

Every lease comparison runs in Cypher against Neo4j's `datetime()` (N2).
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

from graphiti_core.driver.driver import GraphDriver

from src.embedding_profile.guard import notice_for
from src.embedding_profile.profile import (
    EmbedderIdentity,
    GroupStatus,
    derive_state,
)


class WriteRefused(Exception):
    def __init__(self, notice: str):
        super().__init__(notice)
        self.notice = notice


class MigrationBusy(Exception):
    def __init__(self, notice: str):
        super().__init__(notice)
        self.notice = notice


# Lock first (the SET takes the exclusive lock on p, ON MATCH too), then read, then write.
_LOCK_AND_READ = """
MERGE (p:EmbeddingProfile {group_id: $g})
  ON CREATE SET p.provider = $provider, p.model = $model, p.dimension = $dimension,
                p.status = 'active', p._created = true
SET p.writer_seq = coalesce(p.writer_seq, 0) + 1
WITH p, coalesce(p._created, false) AS created
REMOVE p._created
WITH p, created
OPTIONAL MATCH (e:Entity {group_id: $g}) WHERE e.name_embedding IS NOT NULL
WITH p, created, count(e) > 0 AS has_entity_vecs
OPTIONAL MATCH ()-[r:RELATES_TO {group_id: $g}]->() WHERE r.fact_embedding IS NOT NULL
WITH p, created, has_entity_vecs, count(r) > 0 AS has_fact_vecs
RETURN p.provider AS provider, p.model AS model, p.dimension AS dimension,
       p.status AS status, coalesce(p.lease_until <= datetime(), true) AS lease_expired,
       created, has_entity_vecs OR has_fact_vecs AS has_vectors
"""

_CREATE_LEASE = """
CREATE (:EmbeddingWriterLease {
  group_id: $g, lease_id: $lease_id, owner_id: $owner_id, kind: $kind,
  until: datetime() + duration('PT5M')})
"""

_ACQUIRE = """
MERGE (p:EmbeddingProfile {group_id: $g})
SET p.writer_seq = coalesce(p.writer_seq, 0) + 1
WITH p, p.status AS prior_status, p.provider AS prior_provider, p.model AS prior_model,
     p.dimension AS prior_dimension
SET p.status = 'migrating', p.migration_id = $migration_id,
    p.target_provider = $target_provider, p.target_model = $target_model,
    p.target_dimension = $target_dimension, p.phase = 'reembed', p.owner_id = $owner_id,
    p.lease_until = datetime() + duration('PT2M'), p.migration_started_at = datetime(),
    p.prior_provider = prior_provider, p.prior_model = prior_model,
    p.prior_dimension = prior_dimension
RETURN prior_status, p.owner_id AS owner_id
"""

_LIVE_LEASES = """
MATCH (l:EmbeddingWriterLease {group_id: $g}) WHERE l.until > datetime()
RETURN count(l) AS live
"""
_DELETE_EXPIRED = """
MATCH (l:EmbeddingWriterLease {group_id: $g}) WHERE l.until <= datetime() DELETE l
"""


async def create_lease(tx: Any, group_id: str, *, owner_id: str, kind: str) -> str:
    lease_id = uuid.uuid4().hex
    result = await tx.run(
        _CREATE_LEASE, g=group_id, lease_id=lease_id, owner_id=owner_id, kind=kind
    )
    await result.consume()
    return lease_id


async def delete_lease(driver: GraphDriver, lease_id: str) -> None:
    await driver.execute_query(
        "MATCH (l:EmbeddingWriterLease {lease_id: $id}) DELETE l",
        params={"id": lease_id},
    )


def _refuse_unless_writable(
    row: Any, group_id: str, configured: EmbedderIdentity
) -> None:
    stored = (
        EmbedderIdentity(row["provider"], row["model"], row["dimension"])
        if row["model"] is not None
        else None
    )
    created = row["created"]
    state = derive_state(
        configured=configured,
        stored=stored,
        status=row["status"],
        has_vectors=row["has_vectors"],
        lease_expired=row["lease_expired"],
    )
    if created and row["has_vectors"]:
        state, stored = "unverified", None  # S2: never promote an unverified group
    if state != "match":
        status = GroupStatus(group_id, state, stored, configured, [], None)
        raise WriteRefused(notice_for([status]))


@asynccontextmanager
async def writer_lease(
    driver: GraphDriver,
    group_id: str,
    configured: EmbedderIdentity,
    *,
    kind: Literal["add", "delete", "clear"],
    before_lease: Callable[[], Awaitable[None]] | None = None,
) -> AsyncIterator[None]:
    if kind != "add":
        # @TODO Batch 4b (delete) and 4c (clear) add their state checks with their own tests.
        raise NotImplementedError(f"writer_lease(kind={kind!r})")
    async with driver.transaction() as tx:
        result = await tx.run(
            _LOCK_AND_READ,
            g=group_id,
            provider=configured.provider,
            model=configured.model,
            dimension=configured.dimension,
        )
        row = await result.single()
        assert row is not None
        _refuse_unless_writable(row, group_id, configured)
        if before_lease:
            await before_lease()
        lease_id = await create_lease(
            tx, group_id, owner_id=f"writer-{uuid.uuid4().hex}", kind=kind
        )
    try:
        yield
    finally:
        await delete_lease(driver, lease_id)


async def acquire_migration(
    driver: GraphDriver,
    group_id: str,
    target: EmbedderIdentity,
    *,
    owner_id: str,
    poll_interval: float = 5.0,
    drain_timeout: float = 1200.0,
    on_drain_poll: Callable[[int], None] | None = None,
) -> str:
    # @TODO Batch 5: resume, takeover and retarget; drain_timeout (E12) arrives with its test.
    migration_id = uuid.uuid4().hex
    async with driver.transaction() as tx:
        result = await tx.run(
            _ACQUIRE,
            g=group_id,
            migration_id=migration_id,
            target_provider=target.provider,
            target_model=target.model,
            target_dimension=target.dimension,
            owner_id=owner_id,
        )
        row = await result.single()
        assert row is not None
        if row["prior_status"] == "migrating":
            raise MigrationBusy(
                f"group {group_id} is already being migrated by {row['owner_id']}"
            )
    while True:
        await driver.execute_query(_DELETE_EXPIRED, params={"g": group_id})
        records, _, _ = await driver.execute_query(_LIVE_LEASES, params={"g": group_id})
        live = records[0]["live"]
        if on_drain_poll:
            on_drain_poll(live)
        if live == 0:
            return migration_id
        await asyncio.sleep(poll_interval)
