"""The migration engine (spec D10).

Every transaction after the acquire starts with the fence (D10.2): it matches the profile on
this run's owner_id and migration_id, and a miss raises `Superseded` before anything is written.
All time decisions (lease renewal, expiry) are Cypher `datetime()`; Python only sleeps.
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.embedder.client import EmbedderClient

from src.embedding_profile import guard
from src.embedding_profile.acquire import acquire_migration, classify_migrating
from src.embedding_profile.leases import (
    CommunityNodesPresent,
    MigrationBusy,
    Superseded,
)
from src.embedding_profile.profile import (
    SELECTABLE,
    EmbedderIdentity,
    GroupStatus,
    get_group_status,
)

logger = logging.getLogger(__name__)

_FENCE = """
MATCH (p:EmbeddingProfile {group_id: $g}) WHERE p.owner_id = $me AND p.migration_id = $mid
SET p.writer_seq = p.writer_seq + 1
RETURN p.writer_seq AS writer_seq
"""
_FENCE_AND_RENEW = """
MATCH (p:EmbeddingProfile {group_id: $g}) WHERE p.owner_id = $me AND p.migration_id = $mid
SET p.writer_seq = p.writer_seq + 1,
    p.lease_until = datetime() + duration({milliseconds: $ms}), p.lease_renewed_at = datetime()
RETURN p.writer_seq AS writer_seq
"""

_NOT_SHADOWED = "AND NOT EXISTS {{ MATCH (:EmbeddingShadow {{target_uuid: {v}.uuid, kind: '{kind}', migration_id: $mid}}) }}"
_UNSHADOWED = {
    "node": f"{SELECTABLE['node']} {_NOT_SHADOWED.format(v='e', kind='node')} "
    "RETURN e.uuid AS uuid, e.name AS text LIMIT $n",
    "edge": f"{SELECTABLE['edge']} {_NOT_SHADOWED.format(v='r', kind='edge')} "
    "RETURN r.uuid AS uuid, r.fact AS text LIMIT $n",
}

# MERGE on (target_uuid, kind) alone is correct only because a retarget deletes every shadow of
# the group first (D10.1, acquire._RETARGET); a lazier retarget must change this key.
_WRITE_SHADOWS = """
UNWIND $rows AS row
MERGE (s:EmbeddingShadow {target_uuid: row.uuid, kind: $kind})
SET s.group_id = $g, s.model = $model, s.dimension = $dimension, s.migration_id = $mid
WITH s, row
CALL db.create.setNodeVectorProperty(s, 'vec', row.vec)
RETURN count(s) AS written
"""

# An unknown start counts as "just started": the whole window is waited, the safe direction (N1).
_ELAPSED = """
MATCH (p:EmbeddingProfile {group_id: $g})
RETURN coalesce(
  duration.inSeconds(p.migration_started_at, datetime()).milliseconds / 1000.0, 0.0
) AS elapsed
"""

_READ_PHASE = "MATCH (p:EmbeddingProfile {group_id: $g}) RETURN p.phase AS phase"

_DELETE_ORPHANS = """
MATCH (s:EmbeddingShadow {group_id: $g, migration_id: $mid})
WHERE (s.kind = 'node'
       AND NOT EXISTS { MATCH (:Entity {uuid: s.target_uuid, group_id: $g}) })
   OR (s.kind = 'edge'
       AND NOT EXISTS { MATCH ()-[:RELATES_TO {uuid: s.target_uuid, group_id: $g}]->() })
DELETE s
RETURN count(s) AS deleted
"""

_SET_SWAP_PHASE = "MATCH (p:EmbeddingProfile {group_id: $g}) SET p.phase = 'swap'"

_RECORD_ERROR = """
MATCH (p:EmbeddingProfile {group_id: $g})
SET p.last_error = $error, p.last_error_at = datetime(), p.lease_until = datetime()
"""

_SWAP_BATCH = """
MATCH (s:EmbeddingShadow {group_id: $g, migration_id: $mid})
WITH s LIMIT $n
CALL {
  WITH s
  WITH s WHERE s.kind = 'node'
  OPTIONAL MATCH (e:Entity {uuid: s.target_uuid, group_id: $g})
  WITH s, e WHERE e IS NOT NULL
  CALL db.create.setNodeVectorProperty(e, 'name_embedding', s.vec)
  RETURN count(*) AS nodes_set
}
CALL {
  WITH s
  WITH s WHERE s.kind = 'edge'
  OPTIONAL MATCH ()-[r:RELATES_TO {uuid: s.target_uuid, group_id: $g}]->()
  WITH s, r WHERE r IS NOT NULL
  CALL db.create.setRelationshipVectorProperty(r, 'fact_embedding', s.vec)
  RETURN count(*) AS edges_set
}
WITH s, nodes_set, edges_set
DELETE s
RETURN count(*) AS swapped
"""

_CLEAR_EMPTY_TEXT_VECTORS = (
    """
MATCH (e:Entity {group_id: $g}) WHERE e.name IS NULL OR e.name = ''
REMOVE e.name_embedding
""",
    """
MATCH ()-[r:RELATES_TO {group_id: $g}]->() WHERE r.fact IS NULL OR r.fact = ''
REMOVE r.fact_embedding
""",
)

_FLIP = """
MATCH (p:EmbeddingProfile {group_id: $g})
SET p.provider = p.target_provider, p.model = p.target_model,
    p.dimension = p.target_dimension, p.status = 'active'
REMOVE p.migration_id, p.phase, p.owner_id, p.lease_until, p.lease_renewed_at,
       p.migration_started_at,
       p.target_provider, p.target_model, p.target_dimension,
       p.prior_provider, p.prior_model, p.prior_dimension, p.last_error, p.last_error_at
"""


_COUNT = {
    "node": f"{SELECTABLE['node']} RETURN count(e) AS n",
    "edge": f"{SELECTABLE['edge']} RETURN count(r) AS n",
}
_SAMPLE = {
    "node": f"{SELECTABLE['node']} RETURN e.name AS text LIMIT $n",
    "edge": f"{SELECTABLE['edge']} RETURN r.fact AS text LIMIT $n",
}


async def _count_communities(driver: GraphDriver, group_id: str) -> int:
    records, _, _ = await driver.execute_query(
        "MATCH (c:Community {group_id: $g}) RETURN count(c) AS n",
        params={"g": group_id},
    )
    return records[0]["n"]


async def _require_no_communities(driver: GraphDriver, group_id: str) -> None:
    communities = await _count_communities(driver, group_id)
    if communities:
        raise CommunityNodesPresent(
            f"group {group_id} has {communities} Community node(s), whose embeddings "
            f"migrate does not rewrite (E15)"
        )


_MIGRATION_ROW = """
MATCH (p:EmbeddingProfile {group_id: $g})
RETURN p.phase AS phase, p.owner_id AS owner, p.target_provider AS target_provider,
       p.target_model AS target_model, p.target_dimension AS target_dimension
"""


async def _migration_row(
    driver: GraphDriver, group_id: str, status: GroupStatus
) -> dict[str, Any]:
    """The fields `classify_migrating` reads, as acquire sees them (a null target included)."""
    records, _, _ = await driver.execute_query(_MIGRATION_ROW, params={"g": group_id})
    progress = status.migration
    return {
        **records[0],
        "lease_expired": status.state == "stalled",
        "lease_age": None if progress is None else progress.lease_age_seconds,
    }


async def precheck(
    driver: GraphDriver, group_id: str, target: EmbedderIdentity
) -> GroupStatus:
    """Read-only: the refusals `migrate` (without takeover) would give before it writes.

    Returns the status when `migrate` would do nothing (match or new, E9). Raises
    CommunityNodesPresent (E15), MigrationBusy (E2, a live migration) or SwapInProgress (E13,
    a retarget of a stalled run that is already swapping). It is advisory: `migrate` decides.
    """
    status = await get_group_status(driver, group_id, target)
    if status.state in ("match", "new"):
        return status
    await _require_no_communities(driver, group_id)
    if status.state in ("migrating", "stalled"):
        row = await _migration_row(driver, group_id, status)
        try:
            classify_migrating(group_id, row, target)
        except MigrationBusy:
            raise MigrationBusy(guard.notice_for([status])) from None
    return status


class EmbedderFailed(Exception):
    """E3 (the embedder raised or returned too few vectors) and E4 (a vector had the wrong length).

    `code` says which, so callers never infer it from the message.
    """

    def __init__(self, message: str, code: str = "E3"):
        super().__init__(message)
        self.code = code


class _Run:
    """One migration run: identity, fence parameters and the embedder."""

    def __init__(
        self,
        driver: GraphDriver,
        embedder: EmbedderClient,
        group_id: str,
        target: EmbedderIdentity,
        owner_id: str,
        migration_id: str,
        lease_seconds: float,
    ):
        self.driver = driver
        self.embedder = embedder
        self.group_id = group_id
        self.target = target
        self.owner_id = owner_id
        self.migration_id = migration_id
        self.lease_ms = int(lease_seconds * 1000)

    async def fenced(
        self, *statements: tuple[str, dict[str, Any]], renew: bool = True
    ) -> list[dict[str, Any]]:
        """Run `statements` in one transaction that first proves this run still owns the group."""
        params = {
            "g": self.group_id,
            "me": self.owner_id,
            "mid": self.migration_id,
            "ms": self.lease_ms,
        }
        async with self.driver.transaction() as tx:
            fence = await tx.run(_FENCE_AND_RENEW if renew else _FENCE, **params)
            if await fence.single() is None:
                raise Superseded(
                    f"migration {self.migration_id} of group {self.group_id} "
                    f"was superseded (E16)"
                )
            rows: list[dict[str, Any]] = []
            for cypher, extra in statements:
                result = await tx.run(cypher, **{**params, **extra})
                rows = await result.data()
            return rows

    async def read(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = await self.driver.execute_query(
            cypher, params={"g": self.group_id, "mid": self.migration_id, **params}
        )
        return [dict(r) for r in records]

    async def fail(
        self, message: str, cause: BaseException | None = None, *, code: str = "E3"
    ):
        logger.error(
            "embedding migration %s of group %s failed: %s",
            self.migration_id,
            self.group_id,
            message,
        )
        await self.fenced((_RECORD_ERROR, {"error": message}), renew=False)
        raise EmbedderFailed(message, code) from cause


async def _reembed_kind(
    run: _Run,
    kind: str,
    batch_size: int,
    before_batch: Callable[[int], Awaitable[None]] | None,
    batch_index: int,
) -> int:
    while True:
        rows = await run.read(_UNSHADOWED[kind], n=batch_size)
        if not rows:
            return batch_index
        if before_batch:
            await before_batch(batch_index)
        batch_index += 1
        texts = [row["text"] for row in rows]
        try:
            vectors = await run.embedder.create_batch(texts)
        except Exception as exc:
            await run.fail(f"embedder failed: {exc}", exc)
        if len(vectors) != len(texts):
            await run.fail(
                f"embedder returned {len(vectors)} vectors for {len(texts)} texts"
            )
        for vector in vectors:
            if len(vector) != run.target.dimension:
                await run.fail(
                    f"embedder returned a vector of length {len(vector)}, "
                    f"expected {run.target.dimension}",
                    code="E4",
                )
        await run.fenced(
            (
                _WRITE_SHADOWS,
                {
                    "kind": kind,
                    "model": run.target.model,
                    "dimension": run.target.dimension,
                    "rows": [
                        {"uuid": row["uuid"], "vec": vector}
                        for row, vector in zip(rows, vectors, strict=True)
                    ],
                },
            )
        )


async def _reembed(
    run: _Run,
    batch_size: int,
    before_batch: Callable[[int], Awaitable[None]] | None,
) -> None:
    """Steps 4 and 5: shadow every item, then repeat until both anti-joins are empty (S4c)."""
    index = 0
    while True:
        for kind in ("node", "edge"):
            index = await _reembed_kind(run, kind, batch_size, before_batch, index)
        orphans = await run.fenced((_DELETE_ORPHANS, {}))
        unshadowed = [
            await run.read(_UNSHADOWED[kind], n=1) for kind in ("node", "edge")
        ]
        if orphans[0]["deleted"] == 0 and not any(unshadowed):
            return


async def _swap(
    run: _Run,
    swap_batch_size: int,
    cache_window_seconds: float,
    sleep: Callable[[float], Awaitable[None]],
    before_swap_batch: Callable[[int], Awaitable[None]] | None,
    before_flip: Callable[[], Awaitable[None]] | None,
) -> None:
    # N1: every server's guard cache must have seen `migrating` before the first vector changes.
    elapsed = (await run.read(_ELAPSED))[0]["elapsed"]
    if elapsed < cache_window_seconds:
        await sleep(cache_window_seconds - elapsed)
    index = 0
    while True:
        if before_swap_batch:
            await before_swap_batch(index)
        index += 1
        rows = await run.fenced((_SWAP_BATCH, {"n": swap_batch_size}))
        if rows[0]["swapped"] == 0:
            break
    if before_flip:
        await before_flip()
    await run.fenced(
        *((cypher, {}) for cypher in _CLEAR_EMPTY_TEXT_VECTORS), (_FLIP, {})
    )


async def migrate(
    driver: GraphDriver,
    embedder: EmbedderClient,
    group_id: str,
    target: EmbedderIdentity,
    *,
    owner_id: str,
    takeover: bool = False,
    batch_size: int = 64,
    swap_batch_size: int = 500,
    poll_interval: float = 5.0,
    drain_timeout: float = 1200.0,
    lease_seconds: float = 120.0,
    cache_window_seconds: float = 35.0,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    before_batch: Callable[[int], Awaitable[None]] | None = None,
    before_swap_batch: Callable[[int], Awaitable[None]] | None = None,
    before_flip: Callable[[], Awaitable[None]] | None = None,
) -> GroupStatus:
    """Re-embed the group's vectors with `embedder` and flip its profile to `target` (D10).

    `before_batch(index)` is awaited before each re-embed batch; the index is 0-based and
    continuous across entities, then edges.
    """
    status = await get_group_status(driver, group_id, target)
    if status.state in ("match", "new"):
        return status  # E9: nothing to migrate, and nothing is written
    await _require_no_communities(driver, group_id)
    migration_id = await acquire_migration(
        driver,
        group_id,
        target,
        owner_id=owner_id,
        poll_interval=poll_interval,
        drain_timeout=drain_timeout,
        lease_seconds=lease_seconds,
        takeover=takeover,
    )
    run = _Run(
        driver, embedder, group_id, target, owner_id, migration_id, lease_seconds
    )
    if (await run.read(_READ_PHASE))[0]["phase"] == "reembed":
        await _reembed(run, batch_size, before_batch)
        await run.fenced((_SET_SWAP_PHASE, {}))
    await _swap(
        run,
        swap_batch_size,
        cache_window_seconds,
        sleep,
        before_swap_batch,
        before_flip,
    )
    guard.invalidate(group_id)
    return await get_group_status(driver, group_id, target)


@dataclass
class MigrationPlan:
    group_id: str
    source: EmbedderIdentity | None
    target: EmbedderIdentity
    entities: int
    facts: int
    estimated_seconds: float | None


async def plan(
    driver: GraphDriver,
    embedder: EmbedderClient,
    group_id: str,
    target: EmbedderIdentity,
    *,
    estimate: bool,
    sample: int = 8,
    clock: Callable[[], float] = time.monotonic,
) -> MigrationPlan:
    """What `migrate` would rewrite in the group, and optionally how long that takes (D12).

    Counts use the selection the re-embed loop uses (named entities, facts with text), whether
    or not an item already has a vector. The estimate embeds up to `sample` of those texts,
    times them with `clock`, and extrapolates over the total. Nothing is written.
    """
    status = await get_group_status(driver, group_id, target)
    entities = await _count(driver, _COUNT["node"], group_id)
    facts = await _count(driver, _COUNT["edge"], group_id)
    total = entities + facts
    seconds: float | None = None
    if estimate:
        seconds = 0.0
        if total:
            texts = await _sample_texts(driver, group_id, sample)
            started = clock()
            await embedder.create_batch(texts)
            seconds = (clock() - started) / len(texts) * total
    return MigrationPlan(group_id, status.stored, target, entities, facts, seconds)


async def _count(driver: GraphDriver, cypher: str, group_id: str) -> int:
    records, _, _ = await driver.execute_query(cypher, params={"g": group_id})
    return records[0]["n"]


async def _sample_texts(driver: GraphDriver, group_id: str, sample: int) -> list[str]:
    texts: list[str] = []
    for kind in ("node", "edge"):
        if len(texts) >= sample:
            break
        records, _, _ = await driver.execute_query(
            _SAMPLE[kind], params={"g": group_id, "n": sample - len(texts)}
        )
        texts += [record["text"] for record in records]
    return texts
