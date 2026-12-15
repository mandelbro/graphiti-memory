"""Planting vectors and building fixtures for the stamp tests (Neo4j, throwaway DB only)."""

import math
import statistics

from src.embedding_profile.profile import EmbedderIdentity
from src.embedding_profile.stamp import StampResult, stamp
from tests.embedding_fakes import OLD, FakeEmbedder
from tests.lease_helpers import seed_profile
from tests.migration_helpers import seed_graph

OTHER_768 = EmbedderIdentity(
    "ollama", "qwen-b", 768
)  # same size as OLD, different space


def make_other_768() -> FakeEmbedder:
    return FakeEmbedder(OTHER_768.model, OTHER_768.dimension)


def identity_of(embedder: FakeEmbedder) -> EmbedderIdentity:
    return EmbedderIdentity("ollama", embedder.model, embedder.dimension)


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def blend(target: list[float], other: list[float], wanted: float) -> list[float]:
    """A vector whose cosine with `target` is `wanted` (the part of `other` orthogonal to it)."""
    norm = math.sqrt(sum(x * x for x in target))
    unit = [x / norm for x in target]
    along = sum(o * u for o, u in zip(other, unit, strict=True))
    ortho = [o - along * u for o, u in zip(other, unit, strict=True)]
    ortho_norm = math.sqrt(sum(x * x for x in ortho))
    side = math.sqrt(1 - wanted * wanted)
    return [
        wanted * u + side * x / ortho_norm for u, x in zip(unit, ortho, strict=True)
    ]


async def plant_group(driver, group, entities, facts):
    """entities and facts are (uuid, text, vector-or-None) triples; facts hang off two anchors."""
    for uuid, name, vec in entities:
        await driver.execute_query(
            "CREATE (e:Entity {uuid: $u, group_id: $g, name: $n, summary: '', "
            "created_at: datetime()}) WITH e "
            "FOREACH (_ IN CASE WHEN $v IS NULL THEN [] ELSE [1] END | "
            "SET e.name_embedding = $v)",
            params={"u": uuid, "g": group, "n": name, "v": vec},
        )
    if facts:
        await driver.execute_query(
            "CREATE (:Entity {uuid: $a, group_id: $g, name: '', summary: '', "
            "created_at: datetime()}), (:Entity {uuid: $b, group_id: $g, name: '', "
            "summary: '', created_at: datetime()})",
            params={"a": f"{group}-anchor-a", "b": f"{group}-anchor-b", "g": group},
        )
    for uuid, fact, vec in facts:
        await driver.execute_query(
            "MATCH (a:Entity {uuid: $a}), (b:Entity {uuid: $b}) "
            "CREATE (a)-[r:RELATES_TO {uuid: $u, group_id: $g, fact: $f, "
            "created_at: datetime()}]->(b) WITH r "
            "FOREACH (_ IN CASE WHEN $v IS NULL THEN [] ELSE [1] END | "
            "SET r.fact_embedding = $v)",
            params={
                "a": f"{group}-anchor-a",
                "b": f"{group}-anchor-b",
                "u": uuid,
                "g": group,
                "f": fact,
                "v": vec,
            },
        )


def embedded(embedder: FakeEmbedder, texts, prefix):
    """(uuid, text, vector) triples with every vector written by `embedder`."""
    return [(f"{prefix}{i}", t, embedder.vector(t)) for i, t in enumerate(texts)]


async def stored_vectors(driver, group) -> dict[str, list[float]]:
    """{text: stored vector} for entities with a name and facts with vectors."""
    records, _, _ = await driver.execute_query(
        "MATCH (e:Entity {group_id: $g}) WHERE e.name <> '' AND e.name_embedding IS NOT NULL "
        "RETURN e.name AS t, e.name_embedding AS v "
        "UNION MATCH ()-[r:RELATES_TO {group_id: $g}]->() WHERE r.fact_embedding IS NOT NULL "
        "RETURN r.fact AS t, r.fact_embedding AS v",
        params={"g": group},
    )
    return {row["t"]: row["v"] for row in records}


def expected_stats(stored: dict[str, list[float]], embedder: FakeEmbedder):
    """(count, min, median) of the cosine between each stored vector and embedder(text)."""
    scores = [cosine(vec, embedder.vector(text)) for text, vec in stored.items()]
    return len(scores), min(scores), statistics.median(scores)


async def run_stamp(driver, embedder, group, **kwargs) -> StampResult:
    """Stamp the embedder's own identity (the `--from-config` path) unless told otherwise."""
    configured = kwargs.pop("configured", identity_of(embedder))
    identity = kwargs.pop("identity", configured)
    kwargs.setdefault("from_config", identity == configured)
    return await stamp(
        driver, embedder, group, identity, configured=configured, **kwargs
    )


LEGACY = EmbedderIdentity(
    "legacy", OLD.model, OLD.dimension
)  # same space, other provider label


async def stored_by_a_as_legacy(driver, group, fake_a):
    """An active profile whose provider label differs, so a rewrite is visible."""
    await seed_profile(driver, group, LEGACY)
    await seed_graph(driver, group, fake_a)


MIGRATING = {"live": False, "stalled": True}
