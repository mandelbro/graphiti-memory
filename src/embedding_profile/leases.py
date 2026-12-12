"""Writer and migration leases (spec D9, D10.1).

Every lease comparison runs in Cypher against Neo4j's `datetime()` (N2).
"""

import asyncio
import logging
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

logger = logging.getLogger(__name__)


class WriteRefused(Exception):
    def __init__(self, notice: str):
        super().__init__(notice)
        self.notice = notice


class Superseded(Exception):
    """A fenced transaction matched no row: another owner took over, or the profile is gone (E16)."""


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

# Deletes use MATCH: they never create a profile, and an absent profile means nothing to lock.
_LOCK_FOR_DELETE = """
MATCH (p:EmbeddingProfile {group_id: $g})
SET p.writer_seq = coalesce(p.writer_seq, 0) + 1
RETURN p.provider AS provider, p.model AS model, p.dimension AS dimension,
       p.status AS status, coalesce(p.lease_until <= datetime(), true) AS lease_expired
"""

_CREATE_LEASE = """
CREATE (:EmbeddingWriterLease {
  group_id: $g, lease_id: $lease_id, owner_id: $owner_id, kind: $kind,
  until: datetime() + duration({milliseconds: $ms})})
"""

_RENEW_LEASE = """
MATCH (l:EmbeddingWriterLease {lease_id: $lease_id})
SET l.until = datetime() + duration({milliseconds: $ms})
RETURN count(l) AS renewed
"""

_RENEW_MIGRATION_LEASE = """
MATCH (p:EmbeddingProfile {group_id: $g}) WHERE p.owner_id = $owner_id
SET p.lease_until = datetime() + duration({milliseconds: $ms}),
    p.lease_renewed_at = datetime()
"""

_READ_PROFILE = """
MATCH (p:EmbeddingProfile {group_id: $g})
RETURN p.model AS model, p.dimension AS dimension, p.status AS status
"""

_ACQUIRE = """
MERGE (p:EmbeddingProfile {group_id: $g})
SET p.writer_seq = coalesce(p.writer_seq, 0) + 1
WITH p, p.status AS prior_status, p.owner_id AS prior_owner, p.provider AS prior_provider,
     p.model AS prior_model, p.dimension AS prior_dimension
SET p.status = 'migrating', p.migration_id = $migration_id,
    p.target_provider = $target_provider, p.target_model = $target_model,
    p.target_dimension = $target_dimension, p.phase = 'reembed', p.owner_id = $owner_id,
    p.lease_until = datetime() + duration({milliseconds: $ms}), p.lease_renewed_at = datetime(),
    p.migration_started_at = datetime(),
    p.prior_provider = prior_provider, p.prior_model = prior_model,
    p.prior_dimension = prior_dimension
RETURN prior_status, prior_owner
"""

_LIVE_LEASES = """
MATCH (l:EmbeddingWriterLease {group_id: $g}) WHERE l.until > datetime()
RETURN count(l) AS live
"""
_DELETE_EXPIRED = """
MATCH (l:EmbeddingWriterLease {group_id: $g}) WHERE l.until <= datetime() DELETE l
"""


def _millis(seconds: float) -> int:
    return int(seconds * 1000)


async def create_lease(
    tx: Any, group_id: str, *, owner_id: str, kind: str, lease_seconds: float = 300.0
) -> str:
    lease_id = uuid.uuid4().hex
    result = await tx.run(
        _CREATE_LEASE,
        g=group_id,
        lease_id=lease_id,
        owner_id=owner_id,
        kind=kind,
        ms=_millis(lease_seconds),
    )
    await result.consume()
    return lease_id


async def delete_lease(driver: GraphDriver, lease_id: str) -> None:
    await driver.execute_query(
        "MATCH (l:EmbeddingWriterLease {lease_id: $id}) DELETE l",
        params={"id": lease_id},
    )


def _stored_identity(row: Any) -> EmbedderIdentity | None:
    if row["model"] is None:
        return None
    return EmbedderIdentity(row["provider"], row["model"], row["dimension"])


def _allowed(kind: str, state: str, row: Any) -> bool:
    if kind == "add":
        return state == "match"
    if (
        kind == "clear"
    ):  # a stalled migration may be cleared away (F2); a live one may not
        return row["status"] == "active" or state == "stalled"
    return row["status"] == "active"


def _refuse_unless_writable(
    row: Any, group_id: str, configured: EmbedderIdentity, kind: str
) -> None:
    stored = _stored_identity(row)
    state = derive_state(
        configured=configured,
        stored=stored,
        status=row["status"],
        has_vectors=row["has_vectors"] if kind == "add" else False,
        lease_expired=row["lease_expired"],
    )
    if kind == "add" and row["created"] and row["has_vectors"]:
        state, stored = "unverified", None  # S2: never promote an unverified group
    allowed = _allowed(kind, state, row)
    if not allowed:
        status = GroupStatus(group_id, state, stored, configured, [], None)
        raise WriteRefused(notice_for([status]))


async def _heartbeat(
    driver: GraphDriver, lease_id: str, group_id: str, lease_ms: int, interval: float
) -> None:
    while True:
        await asyncio.sleep(interval)
        try:
            records, _, _ = await driver.execute_query(
                _RENEW_LEASE, params={"lease_id": lease_id, "ms": lease_ms}
            )
        except Exception as exc:
            logger.error(
                "writer lease heartbeat for group %s could not renew lease %s: %s: %s",
                group_id,
                lease_id,
                type(exc).__name__,
                exc,
            )
            continue
        if records[0]["renewed"] == 0:
            logger.error(
                "writer lease heartbeat for group %s found lease %s gone; stopping",
                group_id,
                lease_id,
            )
            return


def _profile_signature(
    model: str | None, dimension: int | None, status: str | None
) -> tuple[str | None, str | None]:
    if model is None or dimension is None:
        return None, status
    return str(EmbedderIdentity("", model, dimension)), status


async def _log_if_profile_changed(
    driver: GraphDriver, group_id: str, kind: str, before: tuple[str | None, str | None]
) -> None:
    try:
        records, _, _ = await driver.execute_query(
            _READ_PROFILE, params={"g": group_id}
        )
        row = records[0] if records else None
        after = (
            _profile_signature(row["model"], row["dimension"], row["status"])
            if row
            else (None, None)
        )
    except Exception as exc:
        logger.error(
            "could not re-read the embedder profile of group %s after a write "
            "(kind='%s'): %s: %s",
            group_id,
            kind,
            type(exc).__name__,
            exc,
        )
        return
    if after != before:
        logger.error(
            "embedder profile of group %s changed during a write (kind='%s'): "
            "was %s, now %s",
            group_id,
            kind,
            before,
            after,
        )


class LeaseHandle:
    """Yielded by `writer_lease`; lets a body that is about to delete its own lease stop renewing it."""

    def __init__(self, heartbeat: "asyncio.Task[None] | None" = None):
        self._heartbeat = heartbeat

    async def stop_heartbeat(self) -> None:
        if self._heartbeat is not None:
            self._heartbeat.cancel()
            await asyncio.gather(self._heartbeat, return_exceptions=True)


@asynccontextmanager
async def writer_lease(
    driver: GraphDriver,
    group_id: str,
    configured: EmbedderIdentity,
    *,
    kind: Literal["add", "delete", "clear"],
    before_lease: Callable[[], Awaitable[None]] | None = None,
    lease_seconds: float = 300.0,
    heartbeat_seconds: float = 60.0,
) -> AsyncIterator[LeaseHandle]:
    async with driver.transaction() as tx:
        if kind == "add":
            result = await tx.run(
                _LOCK_AND_READ,
                g=group_id,
                provider=configured.provider,
                model=configured.model,
                dimension=configured.dimension,
            )
        else:
            result = await tx.run(_LOCK_FOR_DELETE, g=group_id)
        row = await result.single()
        if row is None:  # F3: a delete on a group with no profile has nothing to lock
            lease_id = None
            before = None
        else:
            _refuse_unless_writable(row, group_id, configured, kind)
            before = _profile_signature(row["model"], row["dimension"], row["status"])
            if before_lease:
                await before_lease()
            lease_id = await create_lease(
                tx,
                group_id,
                owner_id=f"writer-{uuid.uuid4().hex}",
                kind=kind,
                lease_seconds=lease_seconds,
            )
    if lease_id is None or before is None:
        yield LeaseHandle()
        return
    heartbeat = asyncio.create_task(
        _heartbeat(
            driver, lease_id, group_id, _millis(lease_seconds), heartbeat_seconds
        )
    )
    handle = LeaseHandle(heartbeat)
    try:
        yield handle
    finally:
        await handle.stop_heartbeat()
        try:
            await delete_lease(driver, lease_id)
        except Exception as exc:  # never mask the body's own exception
            logger.error(
                "could not delete writer lease %s of group %s (it expires on its own): %s: %s",
                lease_id,
                group_id,
                type(exc).__name__,
                exc,
            )
        if kind != "clear":  # the profile is deliberately gone after a clear (F2)
            await _log_if_profile_changed(driver, group_id, kind, before)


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
    # @TODO Batch 5: resume, takeover and retarget; drain_timeout (E12) arrives with its test.
    migration_id = uuid.uuid4().hex
    lease_ms = _millis(lease_seconds)
    async with driver.transaction() as tx:
        result = await tx.run(
            _ACQUIRE,
            g=group_id,
            migration_id=migration_id,
            target_provider=target.provider,
            target_model=target.model,
            target_dimension=target.dimension,
            owner_id=owner_id,
            ms=lease_ms,
        )
        row = await result.single()
        assert row is not None
        if row["prior_status"] == "migrating":
            raise MigrationBusy(
                f"group {group_id} is already being migrated by {row['prior_owner']}"
            )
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
