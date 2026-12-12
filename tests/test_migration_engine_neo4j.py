"""Migration engine happy path, fencing and embedder faults (spec D10; tests 16, 21, 27, 29).

Fake embedders emit float32-exact vectors, so equality is exact per uuid after Neo4j stores them.
"""

import asyncio
import re

import pytest

from src.embedding_profile.leases import Superseded, writer_lease
from src.embedding_profile.migration import EmbedderFailed, migrate
from src.embedding_profile.profile import get_group_status
from tests.embedding_fakes import CONFIGURED, OLD, FakeEmbedder
from tests.lease_helpers import seed_profile
from tests.migration_helpers import (
    expected_vectors,
    profile_row,
    read_vectors,
    seed_graph,
    shadow_count,
)

pytestmark = pytest.mark.integration

SETTLE = 0.3


@pytest.fixture
def fake_a():
    return FakeEmbedder(OLD.model, OLD.dimension)


@pytest.fixture
def fake_b():
    return FakeEmbedder(CONFIGURED.model, CONFIGURED.dimension)


@pytest.fixture
async def seeded(neo4j_driver, group_id, fake_a):
    """An active group holding 3 entities and 2 facts, all embedded by A."""
    await seed_profile(neo4j_driver, group_id, OLD)
    return await seed_graph(neo4j_driver, group_id, fake_a)


async def run_migrate(driver, embedder, group, **kwargs):
    kwargs.setdefault("poll_interval", 0.05)
    return await migrate(driver, embedder, group, CONFIGURED, owner_id="m1", **kwargs)


# --- test 21 ------------------------------------------------------------------------------


async def test_migration_rewrites_every_vector_to_the_target_and_activates_it(
    neo4j_driver, group_id, seeded, fake_a, fake_b
):
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_a
    )

    status = await run_migrate(neo4j_driver, fake_b, group_id)

    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_b
    )
    assert await shadow_count(neo4j_driver, group_id) == 0
    assert status.state == "match"
    final = await get_group_status(neo4j_driver, group_id, CONFIGURED)
    assert final.state == "match"
    assert final.stored == CONFIGURED


async def test_a_finished_migration_leaves_no_migration_fields_on_the_profile(
    neo4j_driver, group_id, seeded, fake_b
):
    await run_migrate(neo4j_driver, fake_b, group_id)

    profile = await profile_row(neo4j_driver, group_id)

    assert profile["status"] == "active"
    assert profile["model"] == CONFIGURED.model
    assert profile["dimension"] == CONFIGURED.dimension
    leftovers = {
        key
        for key in (
            "migration_id",
            "phase",
            "owner_id",
            "lease_until",
            "lease_renewed_at",
            "migration_started_at",
            "target_model",
            "target_dimension",
            "target_provider",
            "prior_model",
            "prior_dimension",
            "prior_provider",
            "last_error",
            "last_error_at",
        )
        if profile.get(key) is not None
    }
    assert leftovers == set()


async def test_entities_are_embedded_before_facts_and_each_call_batches_one_kind(
    neo4j_driver, group_id, seeded, fake_b
):
    await run_migrate(neo4j_driver, fake_b, group_id, batch_size=2)

    assert len(fake_b.calls) == 3
    assert sorted(fake_b.calls[0] + fake_b.calls[1]) == ["alpha", "beta", "gamma"]
    assert [len(call) for call in fake_b.calls[:2]] == [2, 1]
    assert sorted(fake_b.calls[2]) == ["alpha knows beta", "beta likes gamma"]


# --- test 16, final assertion ---------------------------------------------------------------


async def test_a_write_in_flight_across_acquire_ends_up_with_a_target_vector(
    neo4j_driver, group_id, seeded, fake_a, fake_b
):
    in_body, finish_body = asyncio.Event(), asyncio.Event()

    async def slow_writer():
        async with writer_lease(neo4j_driver, group_id, OLD, kind="add"):
            in_body.set()
            await finish_body.wait()
            await neo4j_driver.execute_query(
                "CREATE (e:Entity {uuid: 'late', group_id: $g, name: 'late', summary: '', "
                "created_at: datetime()}) "
                "WITH e CALL db.create.setNodeVectorProperty(e, 'name_embedding', $v) "
                "RETURN e",
                params={"g": group_id, "v": fake_a.vector("late")},
            )

    writer = asyncio.create_task(slow_writer())
    await asyncio.wait_for(in_body.wait(), 10)
    migration = asyncio.create_task(run_migrate(neo4j_driver, fake_b, group_id))
    await asyncio.sleep(SETTLE)
    assert not migration.done()  # still draining the writer
    assert fake_b.calls == []  # and the engine has not started embedding

    finish_body.set()
    await asyncio.wait_for(writer, 10)
    await asyncio.wait_for(migration, 3)

    texts = {**seeded, "late": "late"}
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(texts, fake_b)


# --- test 27 (E4) --------------------------------------------------------------------------


async def test_a_wrong_length_vector_writes_no_shadow_and_names_both_lengths(
    neo4j_driver, group_id, seeded, fake_a, fake_b
):
    fake_b.wrong_length = 7

    with pytest.raises(EmbedderFailed) as failed:
        await run_migrate(neo4j_driver, fake_b, group_id)

    assert re.search(r"\b7\b", str(failed.value))
    assert str(CONFIGURED.dimension) in str(failed.value)
    assert await shadow_count(neo4j_driver, group_id) == 0
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_a
    )
    profile = await profile_row(neo4j_driver, group_id)
    assert profile["status"] == "migrating"
    assert re.search(r"\b7\b", profile["last_error"])
    assert profile["last_error_at"] is not None


# --- test 29 (N4) --------------------------------------------------------------------------


async def test_items_with_empty_text_are_never_embedded_and_lose_their_stale_vector(
    neo4j_driver, group_id, seeded, fake_a, fake_b
):
    await neo4j_driver.execute_query(
        "CREATE (e:Entity {uuid: 'blank', group_id: $g, name: '', summary: '', "
        "created_at: datetime()}) "
        "WITH e CALL db.create.setNodeVectorProperty(e, 'name_embedding', $v) RETURN e",
        params={"g": group_id, "v": fake_a.vector("stale")},
    )
    await neo4j_driver.execute_query(
        "MATCH (a:Entity {uuid: $a}), (b:Entity {uuid: $b}) "
        "CREATE (a)-[r:RELATES_TO {uuid: 'blank-fact', group_id: $g, fact: '', "
        "created_at: datetime()}]->(b) "
        "WITH r CALL db.create.setRelationshipVectorProperty(r, 'fact_embedding', $v) "
        "RETURN r",
        params={
            "a": f"{group_id}-e0",
            "b": f"{group_id}-e2",
            "g": group_id,
            "v": fake_a.vector("stale fact"),
        },
    )

    await neo4j_driver.execute_query(
        "CREATE (e:Entity {uuid: 'nameless', group_id: $g, summary: '', "
        "created_at: datetime()}) "
        "WITH e CALL db.create.setNodeVectorProperty(e, 'name_embedding', $v) RETURN e",
        params={"g": group_id, "v": fake_a.vector("stale")},
    )

    await run_migrate(neo4j_driver, fake_b, group_id)

    vectors = await read_vectors(neo4j_driver, group_id)
    assert vectors["nameless"] is None  # null text, not just empty text
    assert vectors["blank"] is None
    assert vectors["blank-fact"] is None
    del vectors["blank"], vectors["blank-fact"], vectors["nameless"]
    assert vectors == expected_vectors(seeded, fake_b)
    assert "" not in [text for call in fake_b.calls for text in call]


# --- fencing (D10.2, E16) ------------------------------------------------------------------


TAKEOVERS = {
    "owner changed": "SET p.owner_id = 'intruder'",
    "migration_id changed": "SET p.migration_id = 'other'",
}


@pytest.mark.parametrize("takeover", TAKEOVERS.values(), ids=TAKEOVERS.keys())
async def test_a_run_whose_fence_changed_between_batches_raises_superseded_and_writes_nothing(
    neo4j_driver, group_id, seeded, fake_a, fake_b, takeover
):
    shadows_before_takeover: list[int] = []

    async def before_batch(index: int) -> None:
        if index == 1:  # batch 0 has committed its one shadow (batch_size=1)
            shadows_before_takeover.append(await shadow_count(neo4j_driver, group_id))
            await neo4j_driver.execute_query(
                f"MATCH (p:EmbeddingProfile {{group_id: $g}}) {takeover}",
                params={"g": group_id},
            )

    with pytest.raises(Superseded):
        await run_migrate(
            neo4j_driver, fake_b, group_id, batch_size=1, before_batch=before_batch
        )

    assert shadows_before_takeover == [1]
    assert (
        await shadow_count(neo4j_driver, group_id) == 1
    )  # the zombie wrote nothing after
    profile = await profile_row(neo4j_driver, group_id)
    assert profile["status"] == "migrating"
    assert profile.get("last_error") is None  # a zombie's error write is fenced too
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_a
    )


@pytest.mark.parametrize("takeover", TAKEOVERS.values(), ids=TAKEOVERS.keys())
async def test_a_superseded_run_cannot_record_its_embedder_failure(
    neo4j_driver, group_id, seeded, fake_b, takeover
):
    fake_b.fail_on_call = 2  # the batch right after the takeover raises

    async def before_batch(index: int) -> None:
        if index == 1:
            await neo4j_driver.execute_query(
                f"MATCH (p:EmbeddingProfile {{group_id: $g}}) {takeover}",
                params={"g": group_id},
            )

    with pytest.raises(Superseded):
        await run_migrate(
            neo4j_driver, fake_b, group_id, batch_size=1, before_batch=before_batch
        )

    assert (await profile_row(neo4j_driver, group_id)).get("last_error") is None


async def test_the_same_run_without_a_takeover_completes(
    neo4j_driver, group_id, seeded, fake_b
):
    """Positive control for the fencing test: Superseded must come from the takeover alone."""

    async def before_batch(index: int) -> None:
        await shadow_count(neo4j_driver, group_id)  # same hook shape, no takeover

    status = await run_migrate(
        neo4j_driver, fake_b, group_id, batch_size=1, before_batch=before_batch
    )

    assert status.state == "match"
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_b
    )
