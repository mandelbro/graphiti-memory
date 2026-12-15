"""Migration progress on the group status (spec D3, Public API `MigrationProgress`; Batch 5a2).

`lease_age_seconds` is the time since the lease was last renewed (spec Revision 10), computed
from `p.lease_renewed_at` on Neo4j's clock (N2) with the `now` test override.

`*_done` counts the migration's shadows while re-embedding, and counts down from the total as
the swap consumes the remaining shadows (floored at 0). `*_total` counts items with text.
"""

import asyncio
import re
from datetime import datetime, timedelta

import pytest

from src.embedding_profile import guard
from src.embedding_profile.leases import create_lease
from src.embedding_profile.migration import EmbedderFailed, migrate
from src.embedding_profile.profile import get_group_status
from tests.embedding_fakes import CONFIGURED, OLD, FakeEmbedder
from tests.lease_helpers import seed_profile
from tests.migration_helpers import entity_uuids, fact_uuids, seed_graph

pytestmark = pytest.mark.integration


def age_of(progress) -> float:
    assert progress is not None
    assert progress.lease_age_seconds is not None
    return progress.lease_age_seconds


async def seed_migration(
    driver,
    group,
    *,
    lease="PT1H",
    renewed="PT0S",
    started="PT0S",
    phase="reembed",
    error=None,
):
    """A `migrating` profile with this group's migration fields.

    `lease`, `renewed` and `started` are ISO durations added to Neo4j's now (lease_until,
    lease_renewed_at, migration_started_at); `renewed=None` leaves lease_renewed_at unset.
    """
    await seed_profile(driver, group, OLD, status="migrating", lease=lease)
    await driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) "
        "SET p.migration_id = 'mig-1', p.owner_id = 'srv-1', p.phase = $phase, "
        "p.lease_renewed_at = CASE WHEN $renewed IS NULL THEN null "
        "ELSE datetime() + duration($renewed) END, "
        "p.migration_started_at = datetime() + duration($started), "
        "p.target_provider = $tp, p.target_model = $tm, p.target_dimension = $td, "
        "p.last_error = $err, p.last_error_at = CASE WHEN $err IS NULL THEN null "
        "ELSE datetime() END",
        params={
            "g": group,
            "phase": phase,
            "renewed": renewed,
            "started": started,
            "tp": CONFIGURED.provider,
            "tm": CONFIGURED.model,
            "td": CONFIGURED.dimension,
            "err": error,
        },
    )


async def seed_shadows(driver, group, kind, uuids, migration_id="mig-1"):
    for uuid in uuids:
        await driver.execute_query(
            "CREATE (:EmbeddingShadow {group_id: $g, target_uuid: $u, kind: $k, "
            "migration_id: $m, model: 'x', dimension: 1})",
            params={"g": group, "u": uuid, "k": kind, "m": migration_id},
        )


async def status_of(driver, group, **kwargs):
    return await get_group_status(driver, group, CONFIGURED, **kwargs)


async def test_a_migrating_group_reports_who_is_migrating_to_what(
    neo4j_driver, group_id
):
    await seed_migration(neo4j_driver, group_id)

    progress = (await status_of(neo4j_driver, group_id)).migration

    assert progress is not None
    assert progress.migration_id == "mig-1"
    assert progress.owner_id == "srv-1"
    assert progress.phase == "reembed"
    assert progress.target == CONFIGURED
    assert progress.last_error is None
    assert progress.last_error_at is None


async def test_re_embed_progress_counts_shadows_against_items_with_text(
    neo4j_driver, group_id, fake_a
):
    texts = await seed_graph(neo4j_driver, group_id, fake_a)
    await neo4j_driver.execute_query(
        "CREATE (:Entity {uuid: 'blank', group_id: $g, name: '', summary: '', "
        "created_at: datetime()})",
        params={"g": group_id},
    )
    await neo4j_driver.execute_query(
        "CREATE (:Entity {uuid: 'nameless', group_id: $g, summary: '', "
        "created_at: datetime()})",
        params={"g": group_id},
    )
    await seed_migration(neo4j_driver, group_id)
    entity_ids = entity_uuids(texts, group_id)
    fact_ids = fact_uuids(texts, group_id)
    assert len(entity_ids) == 3 and len(fact_ids) == 2
    await seed_shadows(neo4j_driver, group_id, "node", entity_ids[:2])
    await seed_shadows(neo4j_driver, group_id, "edge", fact_ids[:1])
    await seed_shadows(neo4j_driver, group_id, "node", entity_ids[2:], "older-run")

    progress = (await status_of(neo4j_driver, group_id)).migration

    assert progress is not None
    assert (progress.entities_done, progress.entities_total) == (2, 3)
    assert (progress.facts_done, progress.facts_total) == (1, 2)


async def test_swap_progress_counts_down_with_the_shadows_still_waiting_to_swap(
    neo4j_driver, group_id, fake_a
):
    texts = await seed_graph(neo4j_driver, group_id, fake_a)
    await seed_migration(neo4j_driver, group_id, phase="swap")
    shadowed = entity_uuids(texts, group_id)[:1]
    assert len(shadowed) == 1
    await seed_shadows(neo4j_driver, group_id, "node", shadowed)

    progress = (await status_of(neo4j_driver, group_id)).migration

    assert progress is not None
    assert progress.phase == "swap"
    assert (progress.entities_done, progress.entities_total) == (2, 3)
    assert (progress.facts_done, progress.facts_total) == (2, 2)


async def test_a_live_lease_reports_the_small_time_since_its_last_renewal(
    neo4j_driver, group_id
):
    await seed_migration(neo4j_driver, group_id, lease="PT1H", renewed="PT-30S")

    status = await status_of(neo4j_driver, group_id)

    assert status.state == "migrating"
    assert status.migration is not None
    assert 30 <= age_of(status.migration) < 90


async def test_a_stalled_group_reports_its_lease_age_and_last_error(
    neo4j_driver, group_id
):
    await seed_migration(
        neo4j_driver,
        group_id,
        lease="PT-1H",
        renewed="PT-3H",
        error="embedder timed out",
    )

    status = await status_of(neo4j_driver, group_id)

    assert status.state == "stalled"
    assert status.migration is not None
    assert 10800 <= age_of(status.migration) < 10860  # far above the lease length
    assert status.migration.last_error == "embedder timed out"
    assert isinstance(status.migration.last_error_at, datetime)


async def test_lease_age_follows_the_now_override_not_a_python_clock(
    neo4j_driver, group_id
):
    await seed_migration(neo4j_driver, group_id, lease="PT1H", renewed="PT0S")
    records, _, _ = await neo4j_driver.execute_query("RETURN datetime() AS now")
    neo4j_now = records[0]["now"].to_native()

    status = await status_of(neo4j_driver, group_id, now=neo4j_now + timedelta(hours=3))

    assert status.state == "stalled"
    assert status.migration is not None
    assert 10800 <= age_of(status.migration) < 10860


async def test_the_guard_notice_for_a_stalled_group_names_owner_error_and_lease_age(
    neo4j_driver, group_id
):
    await seed_migration(
        neo4j_driver,
        group_id,
        lease="PT-1H",
        renewed="PT-2H",
        error="embedder timed out",
    )
    guard.configure(neo4j_driver, CONFIGURED)
    guard.invalidate()

    decision = await guard.check_groups([group_id])

    assert decision.notice is not None
    assert "srv-1" in decision.notice
    assert "embedder timed out" in decision.notice
    assert re.search(r"lease age 72\d\d s", decision.notice)


@pytest.mark.parametrize("state", ["new", "match", "mismatch", "unverified"])
async def test_groups_that_are_not_migrating_carry_no_progress(
    neo4j_driver, group_id, state
):
    if state == "match":
        await seed_profile(neo4j_driver, group_id, CONFIGURED)
    elif state == "mismatch":
        await seed_profile(neo4j_driver, group_id, OLD)
    elif state == "unverified":
        await neo4j_driver.execute_query(
            "CREATE (:Entity {uuid: 'v', group_id: $g, name: 'x', name_embedding: [0.1]})",
            params={"g": group_id},
        )

    status = await status_of(neo4j_driver, group_id)

    assert status.state == state
    assert status.migration is None


async def test_progress_shows_a_real_runs_failure_and_partial_shadows(
    neo4j_driver, group_id, fake_a
):
    await seed_profile(neo4j_driver, group_id, OLD)
    await seed_graph(neo4j_driver, group_id, fake_a)
    broken = FakeEmbedder(CONFIGURED.model, CONFIGURED.dimension)
    broken.fail_on_call = 2

    with pytest.raises(EmbedderFailed):
        await migrate(
            neo4j_driver,
            broken,
            group_id,
            CONFIGURED,
            owner_id="run-1",
            batch_size=1,
            poll_interval=0.05,
            cache_window_seconds=0.0,
        )

    progress = (await status_of(neo4j_driver, group_id)).migration
    assert progress is not None
    assert progress.owner_id == "run-1"
    assert progress.phase == "reembed"
    assert (progress.entities_done, progress.entities_total) == (1, 3)
    assert (progress.facts_done, progress.facts_total) == (0, 2)
    assert progress.last_error is not None
    assert "unreachable" in progress.last_error
    assert 0 <= age_of(progress) < 60


async def test_lease_age_stays_small_while_the_migration_drains_a_live_writer(
    neo4j_driver, group_id, fake_a
):
    await seed_profile(neo4j_driver, group_id, OLD)
    await seed_graph(neo4j_driver, group_id, fake_a)
    async with neo4j_driver.transaction() as tx:
        lease_id = await create_lease(tx, group_id, owner_id="w", kind="add")
    migration = asyncio.create_task(
        migrate(
            neo4j_driver,
            FakeEmbedder(CONFIGURED.model, CONFIGURED.dimension),
            group_id,
            CONFIGURED,
            owner_id="run-1",
            poll_interval=0.05,
            cache_window_seconds=0.0,
        )
    )
    try:
        await asyncio.sleep(1.5)  # the drain has been waiting this long
        progress = (await status_of(neo4j_driver, group_id)).migration
    finally:
        await neo4j_driver.execute_query(
            "MATCH (l:EmbeddingWriterLease {lease_id: $id}) DELETE l",
            params={"id": lease_id},
        )
        await asyncio.wait_for(migration, 20)

    assert progress is not None
    assert age_of(progress) < 1.0  # renewed on every poll, not stamped once


async def test_lease_age_restarts_with_every_fenced_batch(
    neo4j_driver, group_id, fake_a
):
    await seed_profile(neo4j_driver, group_id, OLD)
    await seed_graph(neo4j_driver, group_id, fake_a)
    ages: list[float] = []

    async def before_batch(index: int) -> None:
        await asyncio.sleep(0.8)
        if index == 2:
            # Batch 1's fenced write renewed the lease 0.8 s ago; the acquire was 2.4 s ago.
            progress = (await status_of(neo4j_driver, group_id)).migration
            assert progress is not None
            ages.append(age_of(progress))

    await migrate(
        neo4j_driver,
        FakeEmbedder(CONFIGURED.model, CONFIGURED.dimension),
        group_id,
        CONFIGURED,
        owner_id="run-1",
        batch_size=1,
        poll_interval=0.05,
        cache_window_seconds=0.0,
        before_batch=before_batch,
    )

    assert len(ages) == 1
    assert (
        0.5 < ages[0] < 1.4
    )  # one pause since batch 1's write, not 2.4 s since the acquire


async def test_the_acquire_itself_stamps_the_lease_renewal(
    neo4j_driver, group_id, fake_a
):
    await seed_profile(neo4j_driver, group_id, OLD)
    await seed_graph(neo4j_driver, group_id, fake_a)
    ages: list[float] = []

    async def before_batch(index: int) -> None:
        if index == 0:  # nothing but the acquire has touched the lease yet
            await asyncio.sleep(0.5)
            progress = (await status_of(neo4j_driver, group_id)).migration
            assert progress is not None
            ages.append(age_of(progress))

    await migrate(
        neo4j_driver,
        FakeEmbedder(CONFIGURED.model, CONFIGURED.dimension),
        group_id,
        CONFIGURED,
        owner_id="run-1",
        poll_interval=0.05,
        cache_window_seconds=0.0,
        before_batch=before_batch,
    )

    assert len(ages) == 1
    assert 0.4 < ages[0] < 5


async def test_a_migrating_profile_without_migration_fields_still_reads_as_migrating(
    neo4j_driver, group_id
):
    await seed_profile(neo4j_driver, group_id, OLD, status="migrating", lease="PT1H")

    status = await status_of(neo4j_driver, group_id)

    assert status.state == "migrating"
    assert status.migration is None


async def test_a_missing_renewal_stamp_falls_back_to_the_migration_start(
    neo4j_driver, group_id
):
    await seed_migration(
        neo4j_driver, group_id, lease="PT1H", renewed=None, started="PT-1H"
    )

    progress = (await status_of(neo4j_driver, group_id)).migration

    assert progress is not None
    assert progress.lease_age_seconds is not None
    assert 3600 <= age_of(progress) < 3660  # overstated, never reported as healthy


async def test_with_no_timestamps_at_all_the_age_is_unknown_not_zero(
    neo4j_driver, group_id
):
    await seed_migration(neo4j_driver, group_id, lease="PT-1H", renewed=None)
    await neo4j_driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) REMOVE p.migration_started_at",
        params={"g": group_id},
    )
    guard.configure(neo4j_driver, CONFIGURED)
    guard.invalidate()

    progress = (await status_of(neo4j_driver, group_id)).migration
    decision = await guard.check_groups([group_id])

    assert progress is not None
    assert progress.lease_age_seconds is None
    assert decision.notice is not None
    assert "lease age unknown" in decision.notice
    assert "lease age 0" not in decision.notice
