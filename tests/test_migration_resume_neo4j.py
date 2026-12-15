"""Crash and resume of the migration engine (spec D10.1, D10.3, D10.4; tests 22, 23).

A run "crashes" by raising from an injected hook or from the embedder; the lease is short so the
group reads `stalled` soon after, and a rerun resumes the same migration.
"""

import asyncio
import re

import pytest

from src.embedding_profile.leases import MigrationBusy
from src.embedding_profile.migration import EmbedderFailed, migrate
from src.embedding_profile.profile import EmbedderIdentity, get_group_status
from tests.embedding_fakes import CONFIGURED
from tests.migration_helpers import (
    expected_vectors,
    profile_row,
    read_vectors,
    run_migrate,
    shadow_count,
)

pytestmark = pytest.mark.integration

LAPSE = 0.3  # lease length of the crashing run
AFTER_LAPSE = 0.5


async def stall_in_reembed(driver, embedder, group):
    embedder.fail_on_call = 2
    with pytest.raises(EmbedderFailed):
        await run_migrate(driver, embedder, group, batch_size=2, lease_seconds=LAPSE)
    await asyncio.sleep(AFTER_LAPSE)
    embedder.fail_on_call = None


# --- test 22 -------------------------------------------------------------------------------


async def test_a_run_that_fails_midway_stalls_and_changes_no_live_vector(
    neo4j_driver, group_id, seeded, fake_a, fake_b
):
    await stall_in_reembed(neo4j_driver, fake_b, group_id)

    status = await get_group_status(neo4j_driver, group_id, CONFIGURED)

    assert status.state == "stalled"
    assert status.migration is not None
    assert status.migration.last_error is not None
    assert "unreachable" in status.migration.last_error
    assert await shadow_count(neo4j_driver, group_id) == 2  # the first batch is kept
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_a
    )


async def test_a_rerun_embeds_only_the_items_that_still_have_no_shadow(
    neo4j_driver, group_id, seeded, fake_b
):
    await stall_in_reembed(neo4j_driver, fake_b, group_id)
    first_run = list(
        fake_b.calls[0]
    )  # the two entities that were shadowed before the failure
    fake_b.calls.clear()

    status = await run_migrate(neo4j_driver, fake_b, group_id, batch_size=2)

    sent = [text for call in fake_b.calls for text in call]
    entities = {text for uuid, text in seeded.items() if "-e" in uuid}
    facts = {text for uuid, text in seeded.items() if "-f" in uuid}
    assert sorted(sent) == sorted([*(entities - set(first_run)), *facts])
    assert status.state == "match"
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_b
    )
    assert await shadow_count(neo4j_driver, group_id) == 0


async def test_resuming_keeps_the_migration_id_and_start_time(
    neo4j_driver, group_id, seeded, fake_b
):
    await stall_in_reembed(neo4j_driver, fake_b, group_id)
    before = await profile_row(neo4j_driver, group_id)
    seen: list[dict] = []
    states: list[str] = []

    async def before_batch(index: int) -> None:
        if not seen:
            seen.append(await profile_row(neo4j_driver, group_id))
            states.append(
                (await get_group_status(neo4j_driver, group_id, CONFIGURED)).state
            )

    await run_migrate(
        neo4j_driver,
        fake_b,
        group_id,
        batch_size=2,
        owner_id="m2",
        before_batch=before_batch,
    )

    assert seen[0]["migration_id"] == before["migration_id"]
    assert seen[0]["migration_started_at"] == before["migration_started_at"]
    assert seen[0]["owner_id"] == "m2"
    assert states == [
        "migrating"
    ]  # the resumed run holds a live lease, not the lapsed one
    assert seen[0]["lease_renewed_at"] > before["lease_renewed_at"]


DIFFERENT_TARGETS = {
    "same model, new dimension": EmbedderIdentity("ollama", CONFIGURED.model, 512),
    "new model, same dimension": EmbedderIdentity(
        "ollama", "some-other-model", CONFIGURED.dimension
    ),
}


@pytest.mark.parametrize(
    "other", DIFFERENT_TARGETS.values(), ids=DIFFERENT_TARGETS.keys()
)
async def test_a_stalled_migration_is_not_resumed_toward_a_different_target(
    neo4j_driver, group_id, seeded, fake_b, other
):
    await stall_in_reembed(neo4j_driver, fake_b, group_id)
    before = await profile_row(neo4j_driver, group_id)

    with pytest.raises(MigrationBusy):
        await migrate(
            neo4j_driver, fake_b, group_id, other, owner_id="m3"
        )  # @TODO 5c: retarget

    assert (await profile_row(neo4j_driver, group_id))["migration_id"] == before[
        "migration_id"
    ]


async def test_a_swap_resumed_without_a_start_time_waits_the_whole_cache_window(
    neo4j_driver, group_id, seeded, fake_b
):
    await crash_in_swap(neo4j_driver, fake_b, group_id)
    await neo4j_driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) REMOVE p.migration_started_at",
        params={"g": group_id},
    )
    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    await run_migrate(
        neo4j_driver, fake_b, group_id, cache_window_seconds=35.0, sleep=fake_sleep
    )

    assert slept == [
        35.0
    ]  # an unknown start counts as "just started", the safe direction


async def test_a_wrong_count_of_vectors_is_an_embedder_failure_with_no_shadow(
    neo4j_driver, group_id, seeded, fake_b
):
    fake_b.short_by = 1

    with pytest.raises(EmbedderFailed) as failed:
        await run_migrate(neo4j_driver, fake_b, group_id)

    # three entity texts were sent and two vectors came back
    assert re.search(r"\b2 vectors for 3 texts\b", str(failed.value))
    assert await shadow_count(neo4j_driver, group_id) == 0
    profile = await profile_row(neo4j_driver, group_id)
    assert re.search(r"\b2 vectors for 3 texts\b", profile["last_error"])


# --- test 23 -------------------------------------------------------------------------------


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


async def test_a_run_that_crashes_in_the_swap_stalls_in_phase_swap(
    neo4j_driver, group_id, seeded, fake_b
):
    await crash_in_swap(neo4j_driver, fake_b, group_id)

    status = await get_group_status(neo4j_driver, group_id, CONFIGURED)

    assert status.state == "stalled"
    assert status.migration is not None
    assert status.migration.phase == "swap"
    assert await shadow_count(neo4j_driver, group_id) == 3  # 5 items, 2 swapped


async def test_a_rerun_in_the_swap_phase_makes_no_embedder_calls_and_finishes_the_swap(
    neo4j_driver, group_id, seeded, fake_b
):
    await crash_in_swap(neo4j_driver, fake_b, group_id)
    fake_b.calls.clear()

    status = await run_migrate(neo4j_driver, fake_b, group_id, swap_batch_size=2)

    assert fake_b.calls == []
    assert status.state == "match"
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_b
    )
    assert await shadow_count(neo4j_driver, group_id) == 0
