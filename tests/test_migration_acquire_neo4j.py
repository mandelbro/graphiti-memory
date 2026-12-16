"""Acquiring a migration: exclusivity, takeover, retarget, drain timeout (spec D10.1; tests 25, 26).

These call `acquire_migration` directly; the engine-level takeover and retarget tests live in
test_migration_takeover_neo4j.py.
"""

import asyncio

import pytest

from src.embedding_profile.acquire import acquire_migration
from src.embedding_profile.leases import (
    DrainTimeout,
    MigrationBusy,
    Superseded,
    SwapInProgress,
    create_lease,
)
from src.embedding_profile.profile import EmbedderIdentity, get_group_status
from tests.embedding_fakes import CONFIGURED, OLD
from tests.lease_helpers import lease_count, seed_profile
from tests.migration_helpers import profile_row, shadow_count

pytestmark = pytest.mark.integration

OTHER = EmbedderIdentity("ollama", "some-other-model", 512)
# One field differs per arm, so a comparison on model alone or dimension alone is caught (D2).
DIFFERENT_TARGETS = {
    "same model, new dimension": EmbedderIdentity("ollama", CONFIGURED.model, 512),
    "new model, same dimension": EmbedderIdentity(
        "ollama", "some-other-model", CONFIGURED.dimension
    ),
}
LAPSE = 0.3
AFTER_LAPSE = 0.5


async def acquire(driver, group, owner, target=CONFIGURED, **kwargs):
    kwargs.setdefault("poll_interval", 0.05)
    return await acquire_migration(driver, group, target, owner_id=owner, **kwargs)


async def hold_writer_lease(driver, group):
    async with driver.transaction() as tx:
        return await create_lease(
            tx, group, owner_id="writer", kind="add", lease_seconds=3600
        )


async def release_writer_lease(driver, lease_id):
    await driver.execute_query(
        "MATCH (l:EmbeddingWriterLease {lease_id: $id}) DELETE l",
        params={"id": lease_id},
    )


async def add_shadow(driver, group, migration_id, uuid="s1"):
    await driver.execute_query(
        "CREATE (:EmbeddingShadow {group_id: $g, kind: 'node', target_uuid: $u, "
        "migration_id: $m, model: 'x', dimension: 1, vec: [0.1]})",
        params={"g": group, "u": uuid, "m": migration_id},
    )


# --- test 26: exclusive acquire ---------------------------------------------------------------


async def test_two_concurrent_acquires_give_one_winner_and_one_busy(
    neo4j_driver, group_id
):
    await seed_profile(
        neo4j_driver, group_id, OLD
    )  # an existing profile: the lock must be a write
    m1_paused, release_m1, m2_reached = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def m1_after_lock() -> None:
        m1_paused.set()
        await release_m1.wait()

    async def m2_after_lock() -> None:
        m2_reached.set()

    m1 = asyncio.create_task(
        acquire(neo4j_driver, group_id, "m1", after_lock=m1_after_lock)
    )
    await asyncio.wait_for(m1_paused.wait(), 10)
    m2 = asyncio.create_task(
        acquire(neo4j_driver, group_id, "m2", after_lock=m2_after_lock)
    )
    await asyncio.sleep(0.5)
    assert (
        not m2_reached.is_set()
    )  # m2 waits behind m1's lock instead of reading alongside it

    release_m1.set()
    first, second = await asyncio.wait_for(
        asyncio.gather(m1, m2, return_exceptions=True), 10
    )

    assert isinstance(first, str)
    assert isinstance(second, MigrationBusy)
    assert "m1" in str(second)
    assert (await profile_row(neo4j_driver, group_id))["owner_id"] == "m1"


@pytest.mark.parametrize(
    "target", [CONFIGURED, OTHER], ids=["same target", "different target"]
)
async def test_a_live_migration_refuses_another_acquire_naming_owner_phase_and_lease_age(
    neo4j_driver, group_id, target
):
    first = await acquire(neo4j_driver, group_id, "m1")
    await add_shadow(neo4j_driver, group_id, first)
    before = await profile_row(neo4j_driver, group_id)

    with pytest.raises(MigrationBusy) as busy:
        await acquire(neo4j_driver, group_id, "m2", target=target)

    message = str(busy.value)
    assert "m1" in message
    assert "reembed" in message
    assert "lease age" in message
    after = await profile_row(neo4j_driver, group_id)
    for field in (
        "migration_id",
        "owner_id",
        "target_model",
        "target_dimension",
        "phase",
    ):
        assert after[field] == before[field], field
    assert (
        await shadow_count(neo4j_driver, group_id) == 1
    )  # nothing was deleted under the owner


# --- takeover and retarget --------------------------------------------------------------------


async def test_a_takeover_of_a_live_owner_keeps_the_migration_and_changes_the_owner(
    neo4j_driver, group_id
):
    first = await acquire(neo4j_driver, group_id, "m1")

    second = await acquire(neo4j_driver, group_id, "m2", takeover=True)

    profile = await profile_row(neo4j_driver, group_id)
    assert second == first
    assert profile["owner_id"] == "m2"
    assert profile["migration_id"] == first


async def plant_foreign_shadows(driver, group, other_group):
    """A shadow of an older run in this group, and a live shadow in another group."""
    await add_shadow(driver, group, "an-older-run", uuid="foreign")
    await add_shadow(driver, other_group, "their-migration", uuid="theirs")


async def test_a_takeover_toward_a_new_target_retargets_even_against_a_live_owner(
    neo4j_driver, group_id, other_group
):
    first = await acquire(neo4j_driver, group_id, "m1")
    await add_shadow(neo4j_driver, group_id, first)
    await plant_foreign_shadows(neo4j_driver, group_id, other_group)

    second = await acquire(neo4j_driver, group_id, "m2", target=OTHER, takeover=True)

    profile = await profile_row(neo4j_driver, group_id)
    assert second != first
    assert profile["migration_id"] == second
    assert (profile["target_model"], profile["target_dimension"]) == (
        OTHER.model,
        OTHER.dimension,
    )
    assert profile["phase"] == "reembed"
    assert profile["owner_id"] == "m2"
    assert await shadow_count(neo4j_driver, group_id) == 0  # every shadow of the group
    assert await shadow_count(neo4j_driver, other_group) == 1  # and only of the group


@pytest.mark.parametrize(
    "target", DIFFERENT_TARGETS.values(), ids=DIFFERENT_TARGETS.keys()
)
async def test_a_stalled_migration_retargets_with_a_new_id_and_no_old_shadows(
    neo4j_driver, group_id, other_group, target
):
    await seed_profile(neo4j_driver, group_id, OLD)
    first = await acquire(neo4j_driver, group_id, "m1", lease_seconds=LAPSE)
    await add_shadow(neo4j_driver, group_id, first)
    await plant_foreign_shadows(neo4j_driver, group_id, other_group)
    await asyncio.sleep(AFTER_LAPSE)

    second = await acquire(neo4j_driver, group_id, "m2", target=target)

    profile = await profile_row(neo4j_driver, group_id)
    assert second != first
    assert profile["migration_id"] == second
    assert (profile["target_model"], profile["target_dimension"]) == (
        target.model,
        target.dimension,
    )
    assert profile["phase"] == "reembed"
    assert profile["owner_id"] == "m2"
    assert await shadow_count(neo4j_driver, group_id) == 0
    assert await shadow_count(neo4j_driver, other_group) == 1
    assert (profile["prior_model"], profile["prior_dimension"]) == (
        OLD.model,
        OLD.dimension,
    )  # the restore point for abort survives a retarget


@pytest.mark.parametrize(
    "takeover", [False, True], ids=["stalled", "takeover of a live owner"]
)
async def test_a_retarget_during_the_swap_is_refused_and_changes_nothing(
    neo4j_driver, group_id, takeover
):
    first = await acquire(neo4j_driver, group_id, "m1", lease_seconds=LAPSE)
    await add_shadow(neo4j_driver, group_id, first)
    await neo4j_driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) SET p.phase = 'swap'",
        params={"g": group_id},
    )
    if not takeover:
        await asyncio.sleep(AFTER_LAPSE)

    with pytest.raises(SwapInProgress) as refused:
        await acquire(neo4j_driver, group_id, "m2", target=OTHER, takeover=takeover)

    assert CONFIGURED.model in str(
        refused.value
    )  # tells the user which target to rerun with
    profile = await profile_row(neo4j_driver, group_id)
    assert profile["migration_id"] == first
    assert profile["phase"] == "swap"
    assert profile["owner_id"] == "m1"
    assert await shadow_count(neo4j_driver, group_id) == 1


# --- E12: the drain timeout -------------------------------------------------------------------


async def test_a_drain_that_never_finishes_times_out_and_leaves_the_group_resumable(
    neo4j_driver, group_id
):
    writer = await hold_writer_lease(neo4j_driver, group_id)

    with pytest.raises(DrainTimeout) as timeout:
        await asyncio.wait_for(
            acquire(
                neo4j_driver,
                group_id,
                "m1",
                drain_timeout=0.3,
                lease_seconds=LAPSE,
            ),
            10,
        )

    assert group_id in str(timeout.value)
    assert "1 writer" in str(timeout.value)
    profile = await profile_row(neo4j_driver, group_id)
    assert profile["status"] == "migrating"
    await release_writer_lease(neo4j_driver, writer)
    await asyncio.sleep(AFTER_LAPSE)
    assert await acquire(neo4j_driver, group_id, "m2") == profile["migration_id"]
    assert await lease_count(neo4j_driver, group_id) == 0


# --- Z5: the drain renewal is fenced ------------------------------------------------------------

TAKEOVERS = {
    "owner changed": "SET p.owner_id = 'intruder'",
    "migration_id changed": "SET p.migration_id = 'other'",
}


@pytest.mark.parametrize("change", TAKEOVERS.values(), ids=TAKEOVERS.keys())
async def test_a_draining_acquire_that_lost_the_group_stops_with_superseded(
    neo4j_driver, group_id, change
):
    writer = await hold_writer_lease(neo4j_driver, group_id)
    draining = asyncio.create_task(acquire(neo4j_driver, group_id, "m1"))
    try:
        await asyncio.sleep(0.4)  # several drain polls have renewed the lease
        await neo4j_driver.execute_query(
            f"MATCH (p:EmbeddingProfile {{group_id: $g}}) {change}",
            params={"g": group_id},
        )

        with pytest.raises(Superseded):
            await asyncio.wait_for(draining, 3)
    finally:
        draining.cancel()
        await asyncio.gather(draining, return_exceptions=True)
        await release_writer_lease(neo4j_driver, writer)


async def test_a_takeover_of_a_live_owner_clears_the_last_error(neo4j_driver, group_id):
    await acquire(neo4j_driver, group_id, "m1")  # live lease, 120 s
    await neo4j_driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) "
        "SET p.last_error = 'earlier failure XYZ', p.last_error_at = datetime()",
        params={"g": group_id},
    )
    planted = await profile_row(neo4j_driver, group_id)
    assert (
        planted["last_error"] and planted["last_error_at"]
    )  # else the arm proves nothing

    await acquire(neo4j_driver, group_id, "m2", takeover=True)

    profile = await profile_row(neo4j_driver, group_id)
    assert profile.get("last_error") is None
    assert profile.get("last_error_at") is None


async def test_a_drain_timeout_releases_the_lease_so_the_group_is_stalled_at_once(
    neo4j_driver, group_id
):
    writer = await hold_writer_lease(neo4j_driver, group_id)
    with pytest.raises(DrainTimeout):
        await acquire(neo4j_driver, group_id, "m1", drain_timeout=0.3)
    first = (await profile_row(neo4j_driver, group_id))["migration_id"]

    status = await get_group_status(neo4j_driver, group_id, CONFIGURED)
    assert status.state == "stalled"
    await release_writer_lease(neo4j_driver, writer)
    assert (
        await acquire(neo4j_driver, group_id, "m2") == first
    )  # resumes, no lease wait


async def test_a_superseded_drain_does_not_release_the_new_owners_lease(
    neo4j_driver, group_id
):
    await hold_writer_lease(neo4j_driver, group_id)

    async def supersede_during_the_poll_sleep():
        await asyncio.sleep(0.5)  # after the first renewal, before the next wake
        await neo4j_driver.execute_query(
            "MATCH (p:EmbeddingProfile {group_id: $g}) "
            "SET p.owner_id = 'intruder', p.lease_until = datetime() + duration('PT1H')",
            params={"g": group_id},
        )

    intruder = asyncio.create_task(supersede_during_the_poll_sleep())
    with pytest.raises(Superseded):
        await acquire(
            neo4j_driver, group_id, "m1", drain_timeout=0.7, poll_interval=1.0
        )
    await intruder

    status = await get_group_status(neo4j_driver, group_id, CONFIGURED)
    assert status.state == "migrating"  # the intruder's lease was not released
