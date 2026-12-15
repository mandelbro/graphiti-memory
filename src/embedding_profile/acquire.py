"""Acquiring a migration (spec D10.1): lock-first flip to `migrating`, then draining writers.

Every lease comparison runs in Cypher against Neo4j's `datetime()` (N2).
"""

import asyncio
import uuid
from collections.abc import Callable

from graphiti_core.driver.driver import GraphDriver

from src.embedding_profile.leases import MigrationBusy, millis
from src.embedding_profile.profile import EmbedderIdentity

_RENEW_MIGRATION_LEASE = """
MATCH (p:EmbeddingProfile {group_id: $g}) WHERE p.owner_id = $owner_id
SET p.lease_until = datetime() + duration({milliseconds: $ms}),
    p.lease_renewed_at = datetime()
"""

_LOCK_AND_READ = """
MERGE (p:EmbeddingProfile {group_id: $g})
SET p.writer_seq = coalesce(p.writer_seq, 0) + 1
RETURN p.status AS status, p.owner_id AS owner, p.target_provider AS target_provider,
       p.target_model AS target_model,
       p.target_dimension AS target_dimension, p.migration_id AS migration_id,
       coalesce(p.lease_until <= datetime(), true) AS lease_expired
"""

_START = """
MATCH (p:EmbeddingProfile {group_id: $g})
WITH p, p.provider AS prior_provider, p.model AS prior_model, p.dimension AS prior_dimension
SET p.status = 'migrating', p.migration_id = $migration_id,
    p.target_provider = $target_provider, p.target_model = $target_model,
    p.target_dimension = $target_dimension, p.phase = 'reembed', p.owner_id = $owner_id,
    p.lease_until = datetime() + duration({milliseconds: $ms}), p.lease_renewed_at = datetime(),
    p.migration_started_at = datetime(),
    p.prior_provider = prior_provider, p.prior_model = prior_model,
    p.prior_dimension = prior_dimension
"""

_RESUME = """
MATCH (p:EmbeddingProfile {group_id: $g})
SET p.owner_id = $owner_id,
    p.lease_until = datetime() + duration({milliseconds: $ms}), p.lease_renewed_at = datetime()
"""

_LIVE_LEASES = """
MATCH (l:EmbeddingWriterLease {group_id: $g}) WHERE l.until > datetime()
RETURN count(l) AS live
"""
_DELETE_EXPIRED = """
MATCH (l:EmbeddingWriterLease {group_id: $g}) WHERE l.until <= datetime() DELETE l
"""


async def acquire_migration(
    driver: GraphDriver,
    group_id: str,
    target: EmbedderIdentity,
    *,
    owner_id: str,
    poll_interval: float = 5.0,
    drain_timeout: float = 1200.0,
    lease_seconds: float = 120.0,
    on_drain_poll: Callable[[int], None] | None = None,
) -> str:
    # @TODO 5c: takeover of a live owner, retarget of a different target, drain_timeout (E12).
    lease_ms = millis(lease_seconds)
    async with driver.transaction() as tx:
        locked = await tx.run(_LOCK_AND_READ, g=group_id)
        row = await locked.single()
        assert row is not None
        if row["status"] == "migrating":
            same_target = row["target_model"] is not None and EmbedderIdentity(
                row["target_provider"], row["target_model"], row["target_dimension"]
            ).same_space(target)
            if not (row["lease_expired"] and same_target):
                raise MigrationBusy(
                    f"group {group_id} is already being migrated by {row['owner']}"
                )
            migration_id = row["migration_id"]
            started = await tx.run(_RESUME, g=group_id, owner_id=owner_id, ms=lease_ms)
        else:
            migration_id = uuid.uuid4().hex
            started = await tx.run(
                _START,
                g=group_id,
                migration_id=migration_id,
                target_provider=target.provider,
                target_model=target.model,
                target_dimension=target.dimension,
                owner_id=owner_id,
                ms=lease_ms,
            )
        await started.consume()
    while True:
        await driver.execute_query(_DELETE_EXPIRED, params={"g": group_id})
        records, _, _ = await driver.execute_query(_LIVE_LEASES, params={"g": group_id})
        live = records[0]["live"]
        if on_drain_poll:
            on_drain_poll(live)
        if live == 0:
            return migration_id
        # The migration's own lease is renewed while it waits (D10.1), on Neo4j's clock.
        await driver.execute_query(
            _RENEW_MIGRATION_LEASE,
            params={"g": group_id, "owner_id": owner_id, "ms": lease_ms},
        )
        await asyncio.sleep(poll_interval)
