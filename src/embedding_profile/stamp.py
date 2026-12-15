"""Recording the identity of vectors the group already holds (spec D5, Revision 15)."""

import math
import statistics
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from graphiti_core.driver.driver import GraphDriver
from graphiti_core.embedder.client import EmbedderClient
from neo4j.exceptions import Neo4jError

from src.embedding_profile import guard
from src.embedding_profile.leases import MigrationBusy
from src.embedding_profile.profile import (
    EmbedderIdentity,
    GroupStatus,
    get_group_status,
)

SAMPLE_MIN_COSINE = 0.95  # S7: tune on real data during the outcome check
SAMPLES_PER_KIND = 4

_SIZES_QUERY = """
MATCH (e:Entity {group_id: $g}) WHERE e.name_embedding IS NOT NULL
RETURN DISTINCT size(e.name_embedding) AS size
UNION
MATCH ()-[r:RELATES_TO {group_id: $g}]->() WHERE r.fact_embedding IS NOT NULL
RETURN DISTINCT size(r.fact_embedding) AS size
"""


class SizeContradiction(Exception):
    """E5: stored vector sizes contradict the identity, or more than one size is stored."""


class SamplesMismatch(Exception):
    """E5b: the sample check refused (zero samples, or minimum cosine below the threshold)."""


class IdentityConflict(Exception):
    """E8: stamping a different identity over a recorded one without force."""


class SizeQueryTimeout(Exception):
    """E10: the size query did not finish in time."""


@dataclass(frozen=True)
class StampResult:
    status: GroupStatus
    sizes: list[int]
    samples: int
    min_cosine: float | None
    median_cosine: float | None
    sample_check: Literal[
        "passed",
        "failed",
        "not_run",
        "skipped_no_vectors",
        "skipped_explicit_identity",
        "forced",
    ]
    written: bool
    refusal: str | None


_SNAPSHOT = """
OPTIONAL MATCH (p:EmbeddingProfile {group_id: $g})
RETURN coalesce(p.writer_seq, 0) AS seq, p.status AS status,
       EXISTS { MATCH (e:Entity {group_id: $g}) WHERE e.name_embedding IS NOT NULL }
         OR EXISTS { MATCH ()-[r:RELATES_TO {group_id: $g}]->() WHERE r.fact_embedding IS NOT NULL }
         AS has_vectors
"""

_SAMPLE_ENTITIES = f"""
MATCH (e:Entity {{group_id: $g}})
WHERE e.name IS NOT NULL AND e.name <> '' AND e.name_embedding IS NOT NULL
WITH e, rand() AS r ORDER BY r LIMIT {SAMPLES_PER_KIND}
RETURN e.name AS text, e.name_embedding AS vector
"""

_SAMPLE_FACTS = f"""
MATCH ()-[f:RELATES_TO {{group_id: $g}}]->()
WHERE f.fact IS NOT NULL AND f.fact <> '' AND f.fact_embedding IS NOT NULL
WITH f, rand() AS r ORDER BY r LIMIT {SAMPLES_PER_KIND}
RETURN f.fact AS text, f.fact_embedding AS vector
"""

# Lock first (the SET takes the exclusive lock on p), then read what the validation saw.
_LOCK_AND_READ = """
MERGE (p:EmbeddingProfile {group_id: $g})
SET p.writer_seq = coalesce(p.writer_seq, 0) + 1
RETURN p.writer_seq - 1 AS seq, p.status AS status,
       EXISTS { MATCH (e:Entity {group_id: $g}) WHERE e.name_embedding IS NOT NULL }
         OR EXISTS { MATCH ()-[r:RELATES_TO {group_id: $g}]->() WHERE r.fact_embedding IS NOT NULL }
         AS has_vectors
"""

_WRITE = """
MATCH (p:EmbeddingProfile {group_id: $g})
SET p.provider = $provider, p.model = $model, p.dimension = $dimension, p.status = 'active'
"""

_CODES = {
    IdentityConflict: "E8",
    SizeQueryTimeout: "E10",
    SizeContradiction: "E5",
    SamplesMismatch: "E5b",
}


@dataclass
class _Findings:
    sizes: list[int] = field(default_factory=list)
    samples: int = 0
    min_cosine: float | None = None
    median_cosine: float | None = None
    sample_check: str = "not_run"


def _cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm == 0:
        return 0.0
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm


def _refuse_identity(
    status: GroupStatus, identity: EmbedderIdentity, force: bool
) -> None:
    stored = status.stored
    if force or stored is None or stored.same_space(identity):
        return
    raise IdentityConflict(
        f"group {status.group_id} is stamped {stored}; refusing to record {identity} "
        "without --force"
    )


async def _read_sizes(driver: GraphDriver, group_id: str, timeout: float) -> list[int]:
    try:
        session: Any = driver.session()  # the Neo4j driver's AsyncSession
        async with session:
            async with await session.begin_transaction(timeout=timeout) as tx:
                result = await tx.run(_SIZES_QUERY, g=group_id)
                return sorted({row["size"] for row in await result.data()})
    except Neo4jError as exc:
        if "TimedOut" in (exc.code or ""):
            raise SizeQueryTimeout(
                f"the size query timed out after {timeout:g} s"
            ) from exc
        raise


def _refuse_sizes(sizes: list[int], identity: EmbedderIdentity) -> None:
    if len(sizes) > 1:
        raise SizeContradiction(f"the group stores more than one vector size: {sizes}")
    if sizes and sizes[0] != identity.dimension:
        raise SizeContradiction(
            f"stored vectors have {sizes[0]} dimensions, but {identity} has "
            f"{identity.dimension}"
        )


async def _sample(
    driver: GraphDriver,
    embedder: EmbedderClient,
    group_id: str,
    configured: EmbedderIdentity,
    found: _Findings,
) -> None:
    rows = []
    for query in (_SAMPLE_ENTITIES, _SAMPLE_FACTS):
        records, _, _ = await driver.execute_query(query, params={"g": group_id})
        rows.extend(records)
    found.sample_check = "failed"
    if not rows:
        raise SamplesMismatch("no samples to verify")
    fresh = await embedder.create_batch([row["text"] for row in rows])
    found.samples = len(rows)
    for row, vector in zip(rows, fresh, strict=True):
        if len(vector) != len(row["vector"]):
            raise SamplesMismatch(
                f"stored vectors were not written by {configured} (it now returns "
                f"{len(vector)} dimensions, the stored vectors have {len(row['vector'])})"
            )
    scores = [
        _cosine(row["vector"], vector) for row, vector in zip(rows, fresh, strict=True)
    ]
    found.min_cosine = min(scores)
    found.median_cosine = statistics.median(scores)
    if found.min_cosine < SAMPLE_MIN_COSINE:
        raise SamplesMismatch(
            f"stored vectors were not written by {configured} ({found.samples} samples, "
            f"min {found.min_cosine:.3f}, median {found.median_cosine:.3f})"
        )
    found.sample_check = "passed"


async def _validate(
    driver: GraphDriver,
    embedder: EmbedderClient,
    group_id: str,
    identity: EmbedderIdentity,
    *,
    configured: EmbedderIdentity,
    from_config: bool,
    force: bool,
    timeout: float,
    status: GroupStatus,
    has_vectors: bool,
    found: _Findings,
) -> None:
    _refuse_identity(status, identity, force)
    if force:
        found.sample_check = "forced"
        return
    if not has_vectors:
        found.sample_check = "skipped_no_vectors"
        return
    found.sizes = await _read_sizes(driver, group_id, timeout)
    _refuse_sizes(found.sizes, identity)
    if not (from_config or identity.same_space(configured)):
        found.sample_check = "skipped_explicit_identity"
        return
    await _sample(driver, embedder, group_id, configured, found)


async def _write(
    driver: GraphDriver,
    group_id: str,
    identity: EmbedderIdentity,
    seen: tuple[int, str | None, bool],
) -> None:
    async with driver.transaction() as tx:
        locked = await tx.run(_LOCK_AND_READ, g=group_id)
        row = await locked.single()
        if row is None or (row["seq"], row["status"], row["has_vectors"]) != seen:
            raise MigrationBusy("group changed during stamp; rerun")
        await (
            await tx.run(
                _WRITE,
                g=group_id,
                provider=identity.provider,
                model=identity.model,
                dimension=identity.dimension,
            )
        ).consume()


async def stamp(
    driver: GraphDriver,
    embedder: EmbedderClient,
    group_id: str,
    identity: EmbedderIdentity,
    *,
    configured: EmbedderIdentity,
    from_config: bool,
    force: bool = False,
    dry_run: bool = False,
    size_timeout: float = 30.0,
    before_write: Callable[[], Awaitable[None]] | None = None,
) -> StampResult:
    records, _, _ = await driver.execute_query(_SNAPSHOT, params={"g": group_id})
    snapshot = records[0]
    seen = (snapshot["seq"], snapshot["status"], snapshot["has_vectors"])
    status = await get_group_status(driver, group_id, configured)
    if status.state in ("migrating", "stalled"):
        progress = status.migration
        owner = f", owner {progress.owner_id}" if progress else ""
        raise MigrationBusy(f"group {group_id} is {status.state}{owner}; stamp refused")

    found = _Findings()
    try:
        await _validate(
            driver,
            embedder,
            group_id,
            identity,
            configured=configured,
            from_config=from_config,
            force=force,
            timeout=size_timeout,
            status=status,
            has_vectors=snapshot["has_vectors"],
            found=found,
        )
    except (
        IdentityConflict,
        SizeQueryTimeout,
        SizeContradiction,
        SamplesMismatch,
    ) as exc:
        if not dry_run:
            raise
        return _result(status, found, False, f"{_CODES[type(exc)]}: {exc}")

    if dry_run:
        return _result(status, found, False, None)
    if before_write is not None:
        await before_write()
    await _write(driver, group_id, identity, seen)
    guard.invalidate(group_id)
    return _result(
        await get_group_status(driver, group_id, configured), found, True, None
    )


def _result(
    status: GroupStatus, found: _Findings, written: bool, refusal: str | None
) -> StampResult:
    return StampResult(
        status=status,
        sizes=found.sizes,
        samples=found.samples,
        min_cosine=found.min_cosine,
        median_cosine=found.median_cosine,
        sample_check=found.sample_check,  # type: ignore[arg-type]
        written=written,
        refusal=refusal,
    )
