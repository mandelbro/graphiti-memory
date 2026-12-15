"""Abort (spec D10.6; tests 30, 19a's abort arm, 23's abort arm; E2, E7, E13)."""

import asyncio

import pytest

from src.embedding_profile import guard
from src.embedding_profile.abort import abort
from src.embedding_profile.acquire import acquire_migration
from src.embedding_profile.leases import (
    MigrationBusy,
    NothingToAbort,
    Superseded,
    SwapInProgress,
    create_lease,
)
from src.embedding_profile.migration import EmbedderFailed
from tests.embedding_fakes import CONFIGURED, OLD
from tests.lease_helpers import profile_count, seed_profile
from tests.migration_helpers import (
    AFTER_LAPSE,
    LAPSE,
    crash_in_swap,
    expected_vectors,
    profile_row,
    read_vectors,
    run_migrate,
    seed_graph,
    shadow_count,
    stall_in_reembed,
)

pytestmark = pytest.mark.integration

MIGRATION_FIELDS = (
    "migration_id",
    "phase",
    "owner_id",
    "lease_until",
    "lease_renewed_at",
    "migration_started_at",
    "target_provider",
    "target_model",
    "target_dimension",
    "prior_provider",
    "prior_model",
    "prior_dimension",
    "last_error",
    "last_error_at",
)


async def plant_foreign_shadow(driver, group):
    await driver.execute_query(
        "CREATE (:EmbeddingShadow {group_id: $g, kind: 'node', target_uuid: 'theirs', "
        "migration_id: 'theirs', model: 'x', dimension: 1, vec: [0.1]})",
        params={"g": group},
    )


async def plant_older_shadow(driver, group):
    await driver.execute_query(
        "CREATE (:EmbeddingShadow {group_id: $g, kind: 'node', target_uuid: 'older', "
        "migration_id: 'an-older-run', model: 'x', dimension: 1, vec: [0.1]})",
        params={"g": group},
    )


async def fail_in_reembed(driver, embedder, group):
    """A migration that wrote one batch of shadows, recorded an error and then lapsed."""
    embedder.fail_on_call = 2
    with pytest.raises(EmbedderFailed):
        await run_migrate(driver, embedder, group, batch_size=2, lease_seconds=LAPSE)
    embedder.fail_on_call = None
    failed = await profile_row(driver, group)
    assert (
        failed["last_error"] and failed["lease_renewed_at"]
    )  # else the cleanup proves nothing


# --- test 30 -----------------------------------------------------------------------------------


async def test_abort_in_reembed_removes_the_shadows_and_restores_the_prior_identity(
    neo4j_driver, group_id, other_group, seeded, fake_a, fake_b
):
    await fail_in_reembed(neo4j_driver, fake_b, group_id)
    await plant_foreign_shadow(neo4j_driver, other_group)
    await plant_older_shadow(
        neo4j_driver, group_id
    )  # abort removes every shadow of the group
    assert await shadow_count(neo4j_driver, group_id) == 3

    status = await abort(neo4j_driver, group_id, CONFIGURED)

    profile = await profile_row(neo4j_driver, group_id)
    assert profile["status"] == "active"
    assert (profile["provider"], profile["model"], profile["dimension"]) == (
        OLD.provider,
        OLD.model,
        OLD.dimension,
    )
    for field in MIGRATION_FIELDS:
        assert field not in profile, field
    assert await shadow_count(neo4j_driver, group_id) == 0
    assert (
        await shadow_count(neo4j_driver, other_group) == 1
    )  # only this group's shadows
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_a
    )
    assert status.state == "mismatch"  # OLD vectors, CONFIGURED embedder
    assert status.stored == OLD
    assert status.migration is None


async def test_abort_deletes_the_profile_when_the_group_had_none_before(
    neo4j_driver, group_id, fake_a, fake_b
):
    texts = await seed_graph(neo4j_driver, group_id, fake_a)  # vectors, but no profile
    await fail_in_reembed(neo4j_driver, fake_b, group_id)
    assert (await profile_row(neo4j_driver, group_id)).get("prior_model") is None

    status = await abort(neo4j_driver, group_id, CONFIGURED)

    assert await profile_count(neo4j_driver, group_id) == 0
    assert await shadow_count(neo4j_driver, group_id) == 0
    assert status.state == "unverified"
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(texts, fake_a)


async def test_a_run_that_was_aborted_cannot_write_another_shadow(
    neo4j_driver, group_id, seeded, fake_a, fake_b
):
    reached, release = asyncio.Event(), asyncio.Event()

    async def pause_at_the_second_batch(index: int) -> None:
        if index == 1:
            reached.set()
            await release.wait()

    zombie = asyncio.create_task(
        run_migrate(
            neo4j_driver,
            fake_b,
            group_id,
            batch_size=2,
            lease_seconds=LAPSE,
            before_batch=pause_at_the_second_batch,
        )
    )
    await asyncio.wait_for(reached.wait(), 10)
    await asyncio.sleep(AFTER_LAPSE)  # the paused run's lease lapses
    await abort(neo4j_driver, group_id, CONFIGURED)

    release.set()
    with pytest.raises(Superseded):
        await asyncio.wait_for(zombie, 10)

    assert await shadow_count(neo4j_driver, group_id) == 0
    assert (await profile_row(neo4j_driver, group_id))["status"] == "active"
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_a
    )


async def test_a_successful_abort_refreshes_a_primed_guard_cache(
    neo4j_driver, group_id, seeded, fake_b
):
    await fail_in_reembed(neo4j_driver, fake_b, group_id)
    guard.configure(neo4j_driver, OLD)  # the identity abort restores
    try:
        before = await guard.check_groups([group_id])
        assert not before.allow_write  # stalled, and now cached for 30 s

        await abort(neo4j_driver, group_id, OLD)

        after = await guard.check_groups([group_id])
        assert after.allow_write
        assert after.notice is None
    finally:
        guard.reset()


async def test_a_refused_abort_leaves_the_guard_cache_alone(
    neo4j_driver, group_id, seeded, fake_b
):
    await seed_profile_live_migration(neo4j_driver, group_id)
    guard.configure(neo4j_driver, OLD)
    try:
        before = await guard.check_groups([group_id])
        assert not before.allow_write
        calls = []
        real = guard.invalidate
        guard.invalidate = lambda *a, **k: (calls.append(a), real(*a, **k))[1]
        try:
            with pytest.raises(MigrationBusy):
                await abort(neo4j_driver, group_id, OLD)
        finally:
            guard.invalidate = real
        assert calls == []
    finally:
        guard.reset()


# --- E7 ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "has_profile", [False, True], ids=["no profile", "active profile"]
)
async def test_abort_with_no_migration_is_refused_and_changes_nothing(
    neo4j_driver, group_id, has_profile
):
    if has_profile:
        await seed_profile(neo4j_driver, group_id, OLD, writer_seq=4)
    before = await profile_row(neo4j_driver, group_id) if has_profile else None

    with pytest.raises(NothingToAbort) as refused:
        await abort(neo4j_driver, group_id, CONFIGURED)

    assert "nothing to abort" in str(refused.value)
    if has_profile:
        assert (
            await profile_row(neo4j_driver, group_id) == before
        )  # not even writer_seq
    else:
        assert (
            await profile_count(neo4j_driver, group_id) == 0
        )  # the lock did not create one


# --- E2: a live owner (D4; tests 19a) ----------------------------------------------------------


async def start_live_migration(driver, group, owner="m1"):
    migration_id = await acquire_migration(
        driver, group, CONFIGURED, owner_id=owner, poll_interval=0.05
    )
    await driver.execute_query(
        "CREATE (:EmbeddingShadow {group_id: $g, kind: 'node', target_uuid: 's1', "
        "migration_id: $m, model: 'x', dimension: 1, vec: [0.1]})",
        params={"g": group, "m": migration_id},
    )
    return migration_id


async def seed_profile_live_migration(driver, group):
    await start_live_migration(driver, group)


async def test_abort_is_refused_while_the_owner_holds_a_live_lease(
    neo4j_driver, group_id
):
    await seed_profile(neo4j_driver, group_id, OLD)
    await start_live_migration(neo4j_driver, group_id)
    before = await profile_row(neo4j_driver, group_id)
    before.pop("writer_seq")

    with pytest.raises(MigrationBusy) as busy:
        await abort(neo4j_driver, group_id, CONFIGURED)

    message = str(busy.value)
    assert "m1" in message and "reembed" in message and "lease age" in message
    after = await profile_row(neo4j_driver, group_id)
    after.pop("writer_seq")
    assert after == before
    assert await shadow_count(neo4j_driver, group_id) == 1


async def test_abort_is_refused_while_a_migration_renews_its_lease_during_the_drain(
    neo4j_driver, group_id
):
    async with neo4j_driver.transaction() as tx:
        writer = await create_lease(
            tx, group_id, owner_id="writer", kind="add", lease_seconds=3600
        )
    draining = asyncio.create_task(
        acquire_migration(
            neo4j_driver,
            group_id,
            CONFIGURED,
            owner_id="m1",
            poll_interval=0.05,
            lease_seconds=LAPSE,  # shorter than the drain, which only renewal keeps live
        )
    )
    await asyncio.sleep(AFTER_LAPSE + 0.3)

    try:
        with pytest.raises(MigrationBusy):
            await abort(neo4j_driver, group_id, CONFIGURED)
    finally:
        draining.cancel()
        await asyncio.gather(draining, return_exceptions=True)
        await neo4j_driver.execute_query(
            "MATCH (l:EmbeddingWriterLease {lease_id: $id}) DELETE l",
            params={"id": writer},
        )


async def test_abort_waits_for_a_resume_in_flight_and_then_sees_the_live_owner(
    neo4j_driver, group_id, seeded, fake_b
):
    await stall_in_reembed(neo4j_driver, fake_b, group_id)
    shadows = await shadow_count(neo4j_driver, group_id)
    paused, release = asyncio.Event(), asyncio.Event()

    async def hold_the_lock() -> None:
        paused.set()
        await release.wait()

    resume = asyncio.create_task(
        acquire_migration(
            neo4j_driver,
            group_id,
            CONFIGURED,
            owner_id="m2",
            poll_interval=0.05,
            after_lock=hold_the_lock,
        )
    )
    await asyncio.wait_for(paused.wait(), 10)
    aborting = asyncio.create_task(abort(neo4j_driver, group_id, CONFIGURED))
    await asyncio.sleep(0.5)
    release.set()
    await asyncio.wait_for(resume, 10)

    with pytest.raises(MigrationBusy) as busy:
        await asyncio.wait_for(aborting, 10)

    assert "m2" in str(busy.value)
    profile = await profile_row(neo4j_driver, group_id)
    assert (profile["status"], profile["owner_id"]) == ("migrating", "m2")
    assert await shadow_count(neo4j_driver, group_id) == shadows


# --- E13 (test 23's abort arm) -----------------------------------------------------------------


async def test_abort_during_the_swap_is_refused_and_leaves_the_migration_resumable(
    neo4j_driver, group_id, seeded, fake_b
):
    await crash_in_swap(neo4j_driver, fake_b, group_id)
    before = await profile_row(neo4j_driver, group_id)
    shadows = await shadow_count(neo4j_driver, group_id)
    vectors = await read_vectors(neo4j_driver, group_id)

    with pytest.raises(SwapInProgress) as refused:
        await abort(neo4j_driver, group_id, CONFIGURED)

    assert CONFIGURED.model in str(
        refused.value
    )  # tells the user which target to rerun with
    after = await profile_row(neo4j_driver, group_id)
    assert (after["phase"], after["migration_id"]) == ("swap", before["migration_id"])
    assert await shadow_count(neo4j_driver, group_id) == shadows
    assert await read_vectors(neo4j_driver, group_id) == vectors
    fake_b.calls.clear()
    status = await run_migrate(neo4j_driver, fake_b, group_id, owner_id="m2")
    assert (
        status.state == "match" and fake_b.calls == []
    )  # the rerun still finishes the swap
