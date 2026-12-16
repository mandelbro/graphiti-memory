"""Schema and record cleanup that the Neo4j fixtures depend on (K1; spec D1 constraints)."""

import pytest

from src.embedding_profile.profile import delete_group_records, ensure_schema

pytestmark = pytest.mark.integration


async def constraint_labels(driver):
    records, _, _ = await driver.execute_query(
        "SHOW CONSTRAINTS YIELD labelsOrTypes, properties RETURN labelsOrTypes[0] AS label, properties"
    )
    return {(r["label"], tuple(r["properties"])) for r in records}


async def test_ensure_schema_creates_the_three_constraints_and_is_idempotent(
    neo4j_driver,
):
    await ensure_schema(neo4j_driver)
    await ensure_schema(neo4j_driver)
    found = await constraint_labels(neo4j_driver)
    assert {
        ("EmbeddingProfile", ("group_id",)),
        ("EmbeddingShadow", ("target_uuid", "kind")),
        ("EmbeddingWriterLease", ("lease_id",)),
    } <= found


async def test_second_profile_for_the_same_group_is_rejected(neo4j_driver, group_id):
    create = "CREATE (:EmbeddingProfile {group_id: $g})"
    await neo4j_driver.execute_query(create, params={"g": group_id})
    with pytest.raises(Exception, match="(?i)constraint|already exists"):
        await neo4j_driver.execute_query(create, params={"g": group_id})


async def test_delete_group_records_removes_only_that_groups_records(
    neo4j_driver, group_id
):
    other = group_id + "-other"
    seed = """
        CREATE (:EmbeddingProfile {group_id: $g})
        CREATE (:EmbeddingShadow {group_id: $g, kind: 'node', target_uuid: $g + '-n'})
        CREATE (:EmbeddingWriterLease {group_id: $g, lease_id: $g + '-l'})
    """
    await neo4j_driver.execute_query(seed, params={"g": group_id})
    await neo4j_driver.execute_query(seed, params={"g": other})
    try:
        await delete_group_records(neo4j_driver, group_id)
        records, _, _ = await neo4j_driver.execute_query(
            "MATCH (n) WHERE n.group_id IN [$a, $b] RETURN n.group_id AS g, count(n) AS c",
            params={"a": group_id, "b": other},
        )
        assert {r["g"]: r["c"] for r in records} == {other: 3}
    finally:
        await delete_group_records(neo4j_driver, other)
