"""Cypher helpers shared by the Neo4j lease and tool tests."""


async def count(driver, cypher, **params):
    records, _, _ = await driver.execute_query(cypher, params=params)
    return records[0]["c"]


async def lease_count(driver, group):
    return await count(
        driver,
        "MATCH (l:EmbeddingWriterLease {group_id: $g}) RETURN count(l) AS c",
        g=group,
    )


async def profile_count(driver, group):
    return await count(
        driver,
        "MATCH (p:EmbeddingProfile {group_id: $g}) RETURN count(p) AS c",
        g=group,
    )


async def seed_profile(
    driver, group, identity, *, writer_seq=0, status="active", lease=None
):
    """`lease` is an ISO duration added to Neo4j's now, e.g. 'PT1H' (live) or 'PT-1H' (expired)."""
    await driver.execute_query(
        "CREATE (:EmbeddingProfile {group_id: $g, provider: $p, model: $m, dimension: $d, "
        "status: $s, writer_seq: $seq, "
        "lease_until: CASE WHEN $lease IS NULL THEN null "
        "ELSE datetime() + duration($lease) END})",
        params={
            "g": group,
            "p": identity.provider,
            "m": identity.model,
            "d": identity.dimension,
            "s": status,
            "seq": writer_seq,
            "lease": lease,
        },
    )


async def seed_vector(driver, group, uuid="seed"):
    await driver.execute_query(
        "CREATE (:Entity {uuid: $u, group_id: $g, name: 'x', name_embedding: [0.1, 0.2]})",
        params={"u": uuid, "g": group},
    )
