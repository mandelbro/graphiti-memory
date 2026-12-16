"""Group state read from a real Neo4j (spec Batch 1, tests 3 and 4; N2 clock rule).

Needs the throwaway container: NEO4J_TEST_URI / NEO4J_TEST_USER / NEO4J_TEST_PASSWORD.
"""

import inspect
import time
from datetime import UTC, datetime

import pytest

from src.embedding_profile import profile as profile_module
from src.embedding_profile.profile import EmbedderIdentity, get_group_status

pytestmark = pytest.mark.integration

CONFIGURED = EmbedderIdentity(
    provider="ollama", model="qwen3-embedding:0.6b", dimension=1024
)
VEC = [0.1] * 1024


async def put_profile(
    driver,
    group_id,
    *,
    status="active",
    provider="ollama",
    model="qwen3-embedding:0.6b",
    dimension=1024,
    lease_until=None,
):
    await driver.execute_query(
        """
        CREATE (:EmbeddingProfile {group_id: $g, provider: $p, model: $m, dimension: $d,
          status: $s, writer_seq: 0,
          lease_until: CASE WHEN $lease IS NULL THEN null ELSE datetime($lease) END})
        """,
        params={
            "g": group_id,
            "p": provider,
            "m": model,
            "d": dimension,
            "s": status,
            "lease": lease_until,
        },
    )


async def put_entity_vector(driver, group_id, size=1024):
    await driver.execute_query(
        "CREATE (:Entity {uuid: randomUUID(), group_id: $g, name: 'x', name_embedding: $v})",
        params={"g": group_id, "v": [0.1] * size},
    )


async def put_fact_vector(driver, group_id, size=1024):
    await driver.execute_query(
        """
        CREATE (a:Entity {uuid: randomUUID(), group_id: $g, name: 'a'})
        CREATE (b:Entity {uuid: randomUUID(), group_id: $g, name: 'b'})
        CREATE (a)-[:RELATES_TO {uuid: randomUUID(), group_id: $g, fact: 'f', fact_embedding: $v}]->(b)
        """,
        params={"g": group_id, "v": [0.1] * size},
    )


async def test_group_without_profile_or_vectors_is_new(neo4j_driver, group_id):
    status = await get_group_status(neo4j_driver, group_id, CONFIGURED)
    assert (status.state, status.stored, status.configured) == ("new", None, CONFIGURED)


async def test_active_profile_with_same_space_is_match(neo4j_driver, group_id):
    await put_profile(neo4j_driver, group_id)
    await put_entity_vector(neo4j_driver, group_id)
    status = await get_group_status(neo4j_driver, group_id, CONFIGURED)
    assert status.state == "match"
    assert status.stored == CONFIGURED


async def test_active_profile_with_other_model_is_mismatch(neo4j_driver, group_id):
    await put_profile(
        neo4j_driver,
        group_id,
        provider="openai",
        model="nomic-embed-text",
        dimension=768,
    )
    status = await get_group_status(neo4j_driver, group_id, CONFIGURED)
    assert status.state == "mismatch"
    assert status.stored == EmbedderIdentity("openai", "nomic-embed-text", 768)


# Test 4, against the real graph shape
@pytest.mark.parametrize(
    "writer", [put_entity_vector, put_fact_vector], ids=["entity", "fact"]
)
async def test_vectors_of_the_same_size_without_a_profile_are_unverified(
    neo4j_driver, group_id, writer
):
    await writer(neo4j_driver, group_id)
    status = await get_group_status(neo4j_driver, group_id, CONFIGURED)
    assert (status.state, status.stored, status.stored_dimensions) == (
        "unverified",
        None,
        [],
    )


@pytest.mark.parametrize(
    "writer", [put_entity_vector, put_fact_vector], ids=["entity", "fact"]
)
async def test_vectors_in_another_group_do_not_count(neo4j_driver, group_id, writer):
    await writer(neo4j_driver, group_id + "-other")
    try:
        status = await get_group_status(neo4j_driver, group_id, CONFIGURED)
        assert status.state == "new"
    finally:
        await neo4j_driver.execute_query(
            "MATCH (n:Entity {group_id: $g}) DETACH DELETE n",
            params={"g": group_id + "-other"},
        )


# Test 3, migrating versus stalled decided by Neo4j's clock and the $now override (N2)
async def test_lease_in_the_database_future_is_migrating(neo4j_driver, group_id):
    await put_profile(
        neo4j_driver, group_id, status="migrating", lease_until="2999-01-01T00:00:00Z"
    )
    assert (
        await get_group_status(neo4j_driver, group_id, CONFIGURED)
    ).state == "migrating"


async def test_migration_of_a_group_that_had_no_profile_has_no_stored_identity(
    neo4j_driver, group_id
):
    await put_profile(
        neo4j_driver,
        group_id,
        status="migrating",
        provider=None,
        model=None,
        dimension=None,
        lease_until="2999-01-01T00:00:00Z",
    )
    status = await get_group_status(neo4j_driver, group_id, CONFIGURED)
    assert (status.state, status.stored) == ("migrating", None)


async def test_lease_in_the_database_past_is_stalled(neo4j_driver, group_id):
    await put_profile(
        neo4j_driver, group_id, status="migrating", lease_until="2000-01-01T00:00:00Z"
    )
    assert (
        await get_group_status(neo4j_driver, group_id, CONFIGURED)
    ).state == "stalled"


async def test_now_override_moves_the_comparison_clock(neo4j_driver, group_id):
    await put_profile(
        neo4j_driver, group_id, status="migrating", lease_until="2999-01-01T00:00:00Z"
    )
    later = datetime(3000, 1, 1, tzinfo=UTC)
    assert (
        await get_group_status(neo4j_driver, group_id, CONFIGURED, now=later)
    ).state == "stalled"


async def test_lease_comparison_ignores_the_application_clock(
    neo4j_driver, group_id, monkeypatch
):
    # N2: a Python-side `datetime.now() >= lease_until` would flip this to stalled.
    # Residual: a comparison via `import datetime as dt` or neo4j.time.DateTime.now() is not
    # frozen here; closing that needs a C-level clock freezer (a new dev dependency).
    await put_profile(
        neo4j_driver, group_id, status="migrating", lease_until="2999-01-01T00:00:00Z"
    )
    year_3000 = datetime(3000, 1, 1, tzinfo=UTC)

    class FutureDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return year_3000

        @classmethod
        def utcnow(cls):
            return year_3000.replace(tzinfo=None)

    monkeypatch.setattr(profile_module, "datetime", FutureDatetime, raising=False)
    monkeypatch.setattr(time, "time", lambda: year_3000.timestamp())
    assert (
        await get_group_status(neo4j_driver, group_id, CONFIGURED)
    ).state == "migrating"


def test_now_override_is_keyword_only_and_defaults_to_none():
    for fn in (profile_module.get_group_status, profile_module.list_group_statuses):
        param = inspect.signature(fn).parameters["now"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is None


async def test_probe_reports_entity_and_fact_vector_sizes(neo4j_driver, group_id):
    await put_entity_vector(neo4j_driver, group_id, size=768)
    await put_fact_vector(neo4j_driver, group_id, size=1024)
    status = await get_group_status(neo4j_driver, group_id, CONFIGURED, probe=True)
    assert sorted(status.stored_dimensions) == [768, 1024]


async def test_list_group_statuses_includes_profiled_and_unprofiled_groups(
    neo4j_driver, group_id
):
    await put_profile(neo4j_driver, group_id)
    await put_entity_vector(neo4j_driver, group_id + "-b")
    try:
        statuses = await profile_module.list_group_statuses(neo4j_driver, CONFIGURED)
        by_group = {s.group_id: s.state for s in statuses}
        assert by_group[group_id] == "match"
        assert by_group[group_id + "-b"] == "unverified"
    finally:
        await neo4j_driver.execute_query(
            "MATCH (n:Entity {group_id: $g}) DETACH DELETE n",
            params={"g": group_id + "-b"},
        )
