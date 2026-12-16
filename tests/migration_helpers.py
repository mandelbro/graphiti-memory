"""Seeding and reading helpers for the migration engine tests (Neo4j, throwaway DB only)."""

import asyncio

import pytest

from src.embedding_profile.migration import EmbedderFailed, migrate
from tests.embedding_fakes import CONFIGURED, FakeEmbedder

ENTITY_NAMES = ("alpha", "beta", "gamma")
FACT_TEXTS = ("alpha knows beta", "beta likes gamma")


def entity_uuids(texts: dict[str, str], group: str) -> list[str]:
    """The seeded entity uuids, selected by the exact ids seed_graph builds."""
    return [
        u for u in (f"{group}-e{i}" for i in range(len(ENTITY_NAMES))) if u in texts
    ]


def fact_uuids(texts: dict[str, str], group: str) -> list[str]:
    """The seeded fact uuids, selected by the exact ids seed_graph builds."""
    return [u for u in (f"{group}-f{i}" for i in range(len(FACT_TEXTS))) if u in texts]


async def seed_graph(driver, group: str, embedder: FakeEmbedder) -> dict[str, str]:
    """3 entities and 2 facts with distinct texts, vectors written the way graphiti writes them.

    graphiti 0.32.1 stores vectors through db.create.setNodeVectorProperty (float32), so the
    seeds do too: a seeded vector equals `embedder.vector(text)` exactly, with no float64 drift.
    Returns {uuid: text} for every item.
    """
    texts: dict[str, str] = {}
    for i, name in enumerate(ENTITY_NAMES):
        uuid = f"{group}-e{i}"
        texts[uuid] = name
        await driver.execute_query(
            "CREATE (e:Entity {uuid: $u, group_id: $g, name: $n, summary: '', "
            "created_at: datetime()}) "
            "WITH e CALL db.create.setNodeVectorProperty(e, 'name_embedding', $v) RETURN e",
            params={"u": uuid, "g": group, "n": name, "v": embedder.vector(name)},
        )
    for i, fact in enumerate(FACT_TEXTS):
        uuid = f"{group}-f{i}"
        texts[uuid] = fact
        await driver.execute_query(
            "MATCH (a:Entity {uuid: $a}), (b:Entity {uuid: $b}) "
            "CREATE (a)-[r:RELATES_TO {uuid: $u, group_id: $g, fact: $f, "
            "created_at: datetime()}]->(b) "
            "WITH r CALL db.create.setRelationshipVectorProperty(r, 'fact_embedding', $v) "
            "RETURN r",
            params={
                "a": f"{group}-e{i}",
                "b": f"{group}-e{i + 1}",
                "u": uuid,
                "g": group,
                "f": fact,
                "v": embedder.vector(fact),
            },
        )
    return texts


async def read_vectors(driver, group: str) -> dict[str, list[float] | None]:
    """{uuid: vector} for every Entity and RELATES_TO of the group (None when unset)."""
    nodes, _, _ = await driver.execute_query(
        "MATCH (e:Entity {group_id: $g}) RETURN e.uuid AS u, e.name_embedding AS v",
        params={"g": group},
    )
    edges, _, _ = await driver.execute_query(
        "MATCH ()-[r:RELATES_TO {group_id: $g}]->() RETURN r.uuid AS u, r.fact_embedding AS v",
        params={"g": group},
    )
    return {row["u"]: row["v"] for row in [*nodes, *edges]}


def expected_vectors(texts: dict[str, str], embedder: FakeEmbedder):
    return {uuid: embedder.vector(text) for uuid, text in texts.items()}


async def shadow_count(driver, group: str) -> int:
    records, _, _ = await driver.execute_query(
        "MATCH (s:EmbeddingShadow {group_id: $g}) RETURN count(s) AS c",
        params={"g": group},
    )
    return records[0]["c"]


async def profile_row(driver, group: str) -> dict:
    records, _, _ = await driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) RETURN properties(p) AS p",
        params={"g": group},
    )
    return dict(records[0]["p"])


async def run_migrate(driver, embedder, group, **kwargs):
    """`migrate` to CONFIGURED with test-speed polling and no 35 s cache wait (N1) unless asked."""
    kwargs.setdefault("poll_interval", 0.05)
    kwargs.setdefault("cache_window_seconds", 0.0)
    owner_id = kwargs.pop("owner_id", "m1")
    return await migrate(
        driver, embedder, group, CONFIGURED, owner_id=owner_id, **kwargs
    )


LAPSE = 0.3  # lease length of the crashing run
AFTER_LAPSE = 0.5


async def stall_in_reembed(driver, embedder, group):
    embedder.fail_on_call = 2
    with pytest.raises(EmbedderFailed):
        await run_migrate(driver, embedder, group, batch_size=2, lease_seconds=LAPSE)
    await asyncio.sleep(AFTER_LAPSE)
    embedder.fail_on_call = None


class Crash(Exception):
    pass


async def crash_in_swap(driver, embedder, group):
    async def before_swap_batch(index: int) -> None:
        if index == 1:  # swap batch 0 has committed its two items
            raise Crash

    with pytest.raises(Crash):
        await run_migrate(
            driver,
            embedder,
            group,
            swap_batch_size=2,
            lease_seconds=LAPSE,
            before_swap_batch=before_swap_batch,
        )
    await asyncio.sleep(AFTER_LAPSE)
