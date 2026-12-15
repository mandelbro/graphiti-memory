"""Completeness check, swap, fencing of the swap, cache window and lease upkeep (D10.3-D10.7).

Tests 28 and 23's fence arms; the N1 cache window is timed on Neo4j's clock with an injected sleep.
"""

import asyncio

import pytest

from src.embedding_profile import guard
from src.embedding_profile.leases import Superseded
from src.embedding_profile.profile import get_group_status
from tests.embedding_fakes import CONFIGURED, OLD
from tests.migration_helpers import (
    expected_vectors,
    profile_row,
    read_vectors,
    run_migrate,
    shadow_count,
)

pytestmark = pytest.mark.integration

TAKEOVERS = {
    "owner changed": "SET p.owner_id = 'intruder'",
    "migration_id changed": "SET p.migration_id = 'other'",
}


async def take_over(driver, group, change):
    await driver.execute_query(
        f"MATCH (p:EmbeddingProfile {{group_id: $g}}) {change}", params={"g": group}
    )


async def shadows_for(driver, group, uuids):
    records, _, _ = await driver.execute_query(
        "MATCH (s:EmbeddingShadow {group_id: $g}) WHERE s.target_uuid IN $u "
        "RETURN count(s) AS c",
        params={"g": group, "u": uuids},
    )
    return records[0]["c"]


# --- fencing of the swap batches and the final flip (R3 of 5a1) -------------------------------


@pytest.mark.parametrize("change", TAKEOVERS.values(), ids=TAKEOVERS.keys())
async def test_a_swap_batch_after_a_takeover_raises_superseded_and_swaps_nothing_more(
    neo4j_driver, group_id, seeded, fake_b, change
):
    async def before_swap_batch(index: int) -> None:
        if index == 1:  # batch 0 has swapped 2 of the 5 items
            await take_over(neo4j_driver, group_id, change)

    with pytest.raises(Superseded):
        await run_migrate(
            neo4j_driver,
            fake_b,
            group_id,
            swap_batch_size=2,
            before_swap_batch=before_swap_batch,
        )

    assert await shadow_count(neo4j_driver, group_id) == 3
    profile = await profile_row(neo4j_driver, group_id)
    assert profile["status"] == "migrating"
    assert profile["model"] == OLD.model


@pytest.mark.parametrize("change", TAKEOVERS.values(), ids=TAKEOVERS.keys())
async def test_the_final_flip_after_a_takeover_raises_superseded_and_flips_nothing(
    neo4j_driver, group_id, seeded, fake_a, fake_b, change
):
    await neo4j_driver.execute_query(
        "CREATE (:Entity {uuid: 'blank', group_id: $g, name: '', summary: '', "
        "created_at: datetime()}) "
        "WITH 1 AS one MATCH (e:Entity {uuid: 'blank', group_id: $g}) "
        "CALL db.create.setNodeVectorProperty(e, 'name_embedding', $v) RETURN e",
        params={"g": group_id, "v": fake_a.vector("stale")},
    )

    async def before_flip() -> None:
        await take_over(neo4j_driver, group_id, change)

    with pytest.raises(Superseded):
        await run_migrate(neo4j_driver, fake_b, group_id, before_flip=before_flip)

    profile = await profile_row(neo4j_driver, group_id)
    assert profile["status"] == "migrating"
    assert profile["phase"] == "swap"
    assert profile["model"] == OLD.model
    vectors = await read_vectors(neo4j_driver, group_id)
    assert vectors["blank"] == fake_a.vector(
        "stale"
    )  # the cleanup is part of the fenced flip


# --- test 28 (S4) ----------------------------------------------------------------------------


async def test_the_completeness_check_reembeds_a_late_item_and_deletes_orphan_shadows(
    neo4j_driver, group_id, seeded, fake_b
):
    e0, f0 = f"{group_id}-e0", f"{group_id}-f0"
    orphans_at_swap_start: list[int] = []

    async def before_batch(index: int) -> None:
        if (
            index == 4
        ):  # the last edge batch: both entity and edge loops are about to finish
            await neo4j_driver.execute_query(
                "CREATE (:Entity {uuid: 'late', group_id: $g, name: 'late', summary: '', "
                "created_at: datetime()}) "
                "WITH 1 AS one MATCH (e:Entity {uuid: $e0}) DETACH DELETE e",
                params={"g": group_id, "e0": e0},
            )

    async def before_swap_batch(index: int) -> None:
        if index == 0:
            orphans_at_swap_start.append(
                await shadows_for(neo4j_driver, group_id, [e0, f0])
            )

    await run_migrate(
        neo4j_driver,
        fake_b,
        group_id,
        batch_size=1,
        before_batch=before_batch,
        before_swap_batch=before_swap_batch,
    )

    assert orphans_at_swap_start == [0]  # deleted by the check, not left for the swap
    vectors = await read_vectors(neo4j_driver, group_id)
    survivors = {**seeded, "late": "late"}
    del survivors[e0], survivors[f0]
    assert vectors == expected_vectors(survivors, fake_b)
    assert await shadow_count(neo4j_driver, group_id) == 0


async def test_an_item_created_after_both_loops_finished_is_still_re_embedded(
    neo4j_driver, group_id, seeded, fake_b
):
    """No orphan here, so only the unshadowed anti-join can send the engine back to re-embed."""

    async def before_batch(index: int) -> None:
        if index == 4:  # the last edge batch, after the entity loop has ended
            await neo4j_driver.execute_query(
                "CREATE (:Entity {uuid: 'late', group_id: $g, name: 'late', summary: '', "
                "created_at: datetime()})",
                params={"g": group_id},
            )

    await run_migrate(
        neo4j_driver, fake_b, group_id, batch_size=1, before_batch=before_batch
    )

    vectors = await read_vectors(neo4j_driver, group_id)
    assert vectors == expected_vectors({**seeded, "late": "late"}, fake_b)
    assert await shadow_count(neo4j_driver, group_id) == 0


async def test_a_target_deleted_during_the_swap_is_dropped_without_error(
    neo4j_driver, group_id, seeded, fake_b
):
    e1 = f"{group_id}-e1"

    async def before_swap_batch(index: int) -> None:
        if (
            index == 0
        ):  # phase is already 'swap', so no completeness check will run again
            await neo4j_driver.execute_query(
                "MATCH (e:Entity {uuid: $e}) DETACH DELETE e", params={"e": e1}
            )

    status = await run_migrate(
        neo4j_driver,
        fake_b,
        group_id,
        swap_batch_size=2,
        before_swap_batch=before_swap_batch,
    )

    survivors = {
        u: t
        for u, t in seeded.items()
        if u not in (e1, f"{group_id}-f0", f"{group_id}-f1")
    }
    assert status.state == "match"
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        survivors, fake_b
    )
    assert await shadow_count(neo4j_driver, group_id) == 0


# --- N1: the cache window ---------------------------------------------------------------------


async def backdate_start(driver, group, seconds):
    await driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) "
        "SET p.migration_started_at = datetime() - duration({seconds: $s})",
        params={"g": group, "s": seconds},
    )


async def test_the_engine_waits_out_the_cache_window_before_the_first_swap_batch(
    neo4j_driver, group_id, seeded, fake_b
):
    events: list[tuple] = []

    async def fake_sleep(seconds: float) -> None:
        events.append(("sleep", seconds))

    async def before_batch(index: int) -> None:
        if index == 0:
            await backdate_start(neo4j_driver, group_id, 30)

    async def before_swap_batch(index: int) -> None:
        events.append(("swap", index))

    await run_migrate(
        neo4j_driver,
        fake_b,
        group_id,
        cache_window_seconds=35.0,
        sleep=fake_sleep,
        before_batch=before_batch,
        before_swap_batch=before_swap_batch,
    )

    assert [e[0] for e in events[:2]] == ["sleep", "swap"]
    assert 3.0 < events[0][1] < 5.0  # 35 s from the acquire, 30 s of it already elapsed
    assert [e for e in events if e[0] == "sleep"] == [events[0]]


async def test_no_wait_when_the_window_has_already_passed(
    neo4j_driver, group_id, seeded, fake_b
):
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    async def before_batch(index: int) -> None:
        if index == 0:
            await backdate_start(neo4j_driver, group_id, 60)

    await run_migrate(
        neo4j_driver,
        fake_b,
        group_id,
        cache_window_seconds=35.0,
        sleep=fake_sleep,
        before_batch=before_batch,
    )

    assert slept == []


# --- the flip refreshes the guard -------------------------------------------------------------


async def test_the_guard_cache_is_invalidated_after_the_flip(
    neo4j_driver, group_id, seeded, fake_b
):
    guard.configure(neo4j_driver, CONFIGURED)
    guard.invalidate()
    before = await guard.check_groups([group_id])
    assert not before.allow_write  # the group still holds the old embedder's vectors

    await run_migrate(neo4j_driver, fake_b, group_id)

    after = await guard.check_groups([group_id])
    assert after.allow_write
    assert after.notice is None


# --- lease upkeep while the run is slow ---------------------------------------------------------


async def test_a_slow_re_embed_keeps_the_group_migrating_never_stalled(
    neo4j_driver, group_id, seeded, fake_b
):
    fake_b.delay = 0.7
    states: list[str] = []

    async def before_batch(index: int) -> None:
        states.append(
            (await get_group_status(neo4j_driver, group_id, CONFIGURED)).state
        )

    await run_migrate(
        neo4j_driver,
        fake_b,
        group_id,
        batch_size=1,
        lease_seconds=1.5,
        before_batch=before_batch,
    )

    assert (
        states == ["migrating"] * 5
    )  # 3 entity batches and 2 fact batches, 3.5 s in all


async def test_a_slow_swap_keeps_the_group_migrating_never_stalled(
    neo4j_driver, group_id, seeded, fake_b
):
    states: list[str] = []

    async def before_swap_batch(index: int) -> None:
        states.append(
            (await get_group_status(neo4j_driver, group_id, CONFIGURED)).state
        )
        await asyncio.sleep(0.7)

    await run_migrate(
        neo4j_driver,
        fake_b,
        group_id,
        swap_batch_size=1,
        lease_seconds=1.5,
        before_swap_batch=before_swap_batch,
    )

    assert set(states) == {"migrating"}
    assert len(states) == 6  # five swap batches and the empty one that ends the loop
