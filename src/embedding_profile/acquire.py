"""Acquiring a migration (spec D10.1): lock-first flip to `migrating`, then draining writers.

Every lease comparison runs in Cypher against Neo4j's `datetime()` (N2).
"""

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable

from graphiti_core.driver.driver import GraphDriver

from src.embedding_profile.leases import (
    DrainTimeout,
    MigrationBusy,
    Superseded,
    SwapInProgress,
    millis,
)
from src.embedding_profile.profile import EmbedderIdentity

_RENEW_MIGRATION_LEASE = """
MATCH (p:EmbeddingProfile {group_id: $g})
WHERE p.owner_id = $owner_id AND p.migration_id = $migration_id
SET p.writer_seq = p.writer_seq + 1,
    p.lease_until = datetime() + duration({milliseconds: $ms}),
    p.lease_renewed_at = datetime()
RETURN p.writer_seq AS writer_seq
"""

_LOCK_AND_READ = """
MERGE (p:EmbeddingProfile {group_id: $g})
SET p.writer_seq = coalesce(p.writer_seq, 0) + 1
RETURN p.status AS status, p.owner_id AS owner, p.target_provider AS target_provider,
       p.target_model AS target_model,
       p.target_dimension AS target_dimension, p.migration_id AS migration_id,
       coalesce(p.lease_until <= datetime(), true) AS lease_expired,
       p.phase AS phase,
       duration.inSeconds(coalesce(p.lease_renewed_at, p.migration_started_at), datetime())
           .milliseconds / 1000.0 AS lease_age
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
    p.lease_until = datetime() + duration({milliseconds: $ms}), p.lease_renewed_at = datetime(),
    p.last_error = null, p.last_error_at = null
"""

_RETARGET = """
MATCH (s:EmbeddingShadow {group_id: $g}) DELETE s
WITH count(s) AS discarded
MATCH (p:EmbeddingProfile {group_id: $g})
SET p.migration_id = $migration_id,
    p.target_provider = $target_provider, p.target_model = $target_model,
    p.target_dimension = $target_dimension, p.phase = 'reembed', p.owner_id = $owner_id,
    p.lease_until = datetime() + duration({milliseconds: $ms}), p.lease_renewed_at = datetime(),
    p.migration_started_at = datetime(), p.last_error = null, p.last_error_at = null
"""

_RELEASE_LEASE = """
MATCH (p:EmbeddingProfile {group_id: $g})
WHERE p.owner_id = $owner_id AND p.migration_id = $migration_id
SET p.writer_seq = p.writer_seq + 1, p.lease_until = datetime()
RETURN p.writer_seq AS writer_seq
"""

_LIVE_LEASES = """
MATCH (l:EmbeddingWriterLease {group_id: $g}) WHERE l.until > datetime()
RETURN count(l) AS live
"""
_DELETE_EXPIRED = """
MATCH (l:EmbeddingWriterLease {group_id: $g}) WHERE l.until <= datetime() DELETE l
"""


def _busy(group_id: str, row) -> MigrationBusy:
    age = row["lease_age"]
    lease_age = "unknown" if age is None else f"{age:.0f} s"
    return MigrationBusy(
        f"group {group_id} is already being migrated by {row['owner']} "
        f"(phase {row['phase']}, lease age {lease_age})"
    )


async def _fenced_write(
    driver: GraphDriver,
    cypher: str,
    group_id: str,
    owner_id: str,
    migration_id: str,
    **params,
) -> None:
    async with driver.transaction() as tx:
        result = await tx.run(
            cypher, g=group_id, owner_id=owner_id, migration_id=migration_id, **params
        )
        if await result.single() is None:
            raise Superseded(
                f"migration {migration_id} of group {group_id} was superseded (E16)"
            )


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
    takeover: bool = False,
    after_lock: Callable[[], Awaitable[None]] | None = None,
) -> str:
    lease_ms = millis(lease_seconds)
    async with driver.transaction() as tx:
        locked = await tx.run(_LOCK_AND_READ, g=group_id)
        row = await locked.single()
        assert row is not None
        if after_lock:
            await after_lock()
        if row["status"] == "migrating":
            if not (row["lease_expired"] or takeover):
                raise _busy(group_id, row)
            same_target = row["target_model"] is not None and EmbedderIdentity(
                row["target_provider"], row["target_model"], row["target_dimension"]
            ).same_space(target)
            if same_target:
                migration_id = row["migration_id"]
                started = await tx.run(
                    _RESUME, g=group_id, owner_id=owner_id, ms=lease_ms
                )
            elif row["phase"] == "swap":
                raise SwapInProgress(
                    f"group {group_id} is swapping vectors toward "
                    f"{row['target_model']} ({row['target_dimension']}); "
                    f"rerun migrate with that target"
                )
            else:
                migration_id = uuid.uuid4().hex
                started = await tx.run(
                    _RETARGET,
                    g=group_id,
                    migration_id=migration_id,
                    target_provider=target.provider,
                    target_model=target.model,
                    target_dimension=target.dimension,
                    owner_id=owner_id,
                    ms=lease_ms,
                )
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
    deadline = time.monotonic() + drain_timeout
    while True:
        await driver.execute_query(_DELETE_EXPIRED, params={"g": group_id})
        records, _, _ = await driver.execute_query(_LIVE_LEASES, params={"g": group_id})
        live = records[0]["live"]
        if on_drain_poll:
            on_drain_poll(live)
        if live == 0:
            return migration_id
        if time.monotonic() >= deadline:
            await _fenced_write(
                driver, _RELEASE_LEASE, group_id, owner_id, migration_id
            )
            raise DrainTimeout(
                f"group {group_id}: {live} writer lease(s) did not drain "
                f"within {drain_timeout:g} s; rerun to resume"
            )
        # The migration's own lease is renewed while it waits (D10.1), fenced like any
        # post-acquire write so a superseded owner stops here (Z5).
        await _fenced_write(
            driver,
            _RENEW_MIGRATION_LEASE,
            group_id,
            owner_id,
            migration_id,
            ms=lease_ms,
        )
        await asyncio.sleep(poll_interval)
