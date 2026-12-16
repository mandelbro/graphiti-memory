"""Engine-level takeover, retarget, stale shadows and the zombie after a clear (D10; tests 24, 25).

The acquire-level cases are in test_migration_acquire_neo4j.py.
"""

import asyncio
import logging

import pytest
from graphiti_core.utils.maintenance.graph_data_operations import clear_data

from src.embedding_profile import guard
from src.embedding_profile.leases import (
    DrainTimeout,
    Superseded,
    SwapInProgress,
    create_lease,
    writer_lease,
)
from src.embedding_profile.migration import EmbedderFailed, migrate
from src.embedding_profile.profile import (
    EmbedderIdentity,
    delete_group_records,
    get_group_status,
)
from tests.embedding_fakes import CONFIGURED, FakeEmbedder
from tests.lease_helpers import profile_count
from tests.migration_helpers import (
    AFTER_LAPSE,
    LAPSE,
    crash_in_swap,
    expected_vectors,
    profile_row,
    read_vectors,
    run_migrate,
    shadow_count,
    stall_in_reembed,
)

pytestmark = pytest.mark.integration

TARGET_C = EmbedderIdentity("ollama", "qwen-c", 512)


@pytest.fixture
def fake_c():
    return FakeEmbedder(TARGET_C.model, TARGET_C.dimension)


async def migrate_to_c(driver, embedder, group, **kwargs):
    kwargs.setdefault("poll_interval", 0.05)
    kwargs.setdefault("cache_window_seconds", 0.0)
    return await migrate(driver, embedder, group, TARGET_C, owner_id="m3", **kwargs)


# --- test 24: X2 retarget -----------------------------------------------------------------------


async def test_a_stalled_migration_retargeted_to_c_ends_with_c_vectors_and_no_b_shadow(
    neo4j_driver, group_id, seeded, fake_b, fake_c
):
    await stall_in_reembed(neo4j_driver, fake_b, group_id)
    assert await shadow_count(neo4j_driver, group_id) == 2  # B's partial work
    shadows_at_first_batch: list[int] = []

    async def before_batch(index: int) -> None:
        if index == 0:
            shadows_at_first_batch.append(await shadow_count(neo4j_driver, group_id))

    status = await migrate_to_c(
        neo4j_driver, fake_c, group_id, batch_size=2, before_batch=before_batch
    )

    assert shadows_at_first_batch == [0]  # the retarget dropped every B shadow first
    assert status.state == "match"
    assert status.stored == TARGET_C
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_c
    )
    assert await shadow_count(neo4j_driver, group_id) == 0
    profile = await profile_row(neo4j_driver, group_id)
    assert (profile["model"], profile["dimension"]) == (
        TARGET_C.model,
        TARGET_C.dimension,
    )


async def test_a_retarget_during_the_swap_is_refused_with_the_original_target_named(
    neo4j_driver, group_id, seeded, fake_b, fake_c
):
    await crash_in_swap(neo4j_driver, fake_b, group_id)
    before = await profile_row(neo4j_driver, group_id)

    with pytest.raises(SwapInProgress) as refused:
        await migrate_to_c(neo4j_driver, fake_c, group_id)

    assert CONFIGURED.model in str(refused.value)
    assert fake_c.calls == []
    after = await profile_row(neo4j_driver, group_id)
    assert after["migration_id"] == before["migration_id"]
    assert after["phase"] == "swap"
    assert await shadow_count(neo4j_driver, group_id) == 3


# --- test 25: X2 supersede ----------------------------------------------------------------------


async def test_a_takeover_supersedes_the_running_migration_and_finishes_it(
    neo4j_driver, group_id, seeded, fake_b
):
    m1_paused, release_m1 = asyncio.Event(), asyncio.Event()
    m2_paused, release_m2 = asyncio.Event(), asyncio.Event()

    async def m1_hook(index: int) -> None:
        if index == 1:  # batch 0 has committed its one shadow
            m1_paused.set()
            await release_m1.wait()

    async def m2_hook(index: int) -> None:
        if index == 0:
            m2_paused.set()
            await release_m2.wait()

    m1 = asyncio.create_task(
        run_migrate(neo4j_driver, fake_b, group_id, batch_size=1, before_batch=m1_hook)
    )
    m2 = None
    try:
        await asyncio.wait_for(m1_paused.wait(), 10)
        m2 = asyncio.create_task(
            run_migrate(
                neo4j_driver,
                fake_b,
                group_id,
                batch_size=1,
                owner_id="m2",
                takeover=True,
                before_batch=m2_hook,
            )
        )
        await asyncio.wait_for(m2_paused.wait(), 10)  # m2 owns the migration now

        release_m1.set()
        with pytest.raises(Superseded):
            await asyncio.wait_for(m1, 10)

        assert (
            await shadow_count(neo4j_driver, group_id) == 1
        )  # m1 wrote nothing after losing
        profile = await profile_row(neo4j_driver, group_id)
        assert profile["owner_id"] == "m2"
        assert profile["status"] == "migrating"

        release_m2.set()
        status = await asyncio.wait_for(m2, 20)
    finally:
        release_m1.set()
        release_m2.set()
        for task in (m1, m2):
            if task:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    assert status.state == "match"
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_b
    )
    assert await shadow_count(neo4j_driver, group_id) == 0


# --- S4c: a shadow of another migration does not count ---------------------------------------------


async def test_an_item_whose_only_shadow_belongs_to_another_migration_is_re_embedded(
    neo4j_driver, group_id, seeded, fake_b
):
    stale_uuid = f"{group_id}-e0"
    await neo4j_driver.execute_query(
        "CREATE (:EmbeddingShadow {group_id: $g, kind: 'node', target_uuid: $u, "
        "migration_id: 'an-older-run', model: $m, dimension: $d, vec: $v})",
        params={
            "g": group_id,
            "u": stale_uuid,
            "m": CONFIGURED.model,
            "d": CONFIGURED.dimension,
            "v": [0.5] * CONFIGURED.dimension,
        },
    )

    await run_migrate(neo4j_driver, fake_b, group_id)

    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_b
    )
    assert await shadow_count(neo4j_driver, group_id) == 0


# --- E16: the zombie after a stalled clear ------------------------------------------------------------


async def test_a_run_whose_group_was_cleared_while_it_was_stalled_raises_superseded(
    neo4j_driver, group_id, seeded, fake_b
):
    paused, release = asyncio.Event(), asyncio.Event()

    async def before_batch(index: int) -> None:
        if index == 1:
            paused.set()
            await release.wait()

    zombie = asyncio.create_task(
        run_migrate(
            neo4j_driver,
            fake_b,
            group_id,
            batch_size=1,
            lease_seconds=LAPSE,
            before_batch=before_batch,
        )
    )
    try:
        await asyncio.wait_for(paused.wait(), 10)
        await asyncio.sleep(AFTER_LAPSE)
        status = await get_group_status(neo4j_driver, group_id, CONFIGURED)
        assert status.state == "stalled"
        async with writer_lease(
            neo4j_driver, group_id, CONFIGURED, kind="clear"
        ) as lease:
            await clear_data(neo4j_driver, group_ids=[group_id])
            await lease.stop_heartbeat()
            await delete_group_records(neo4j_driver, group_id)

        release.set()
        with pytest.raises(Superseded):
            await asyncio.wait_for(zombie, 10)
    finally:
        release.set()
        zombie.cancel()
        await asyncio.gather(zombie, return_exceptions=True)

    assert await profile_count(neo4j_driver, group_id) == 0
    assert await shadow_count(neo4j_driver, group_id) == 0
    assert await read_vectors(neo4j_driver, group_id) == {}


async def test_migrate_passes_its_drain_timeout_to_the_drain(
    neo4j_driver, group_id, seeded, fake_b
):
    async with neo4j_driver.transaction() as tx:
        await create_lease(
            tx, group_id, owner_id="writer", kind="add", lease_seconds=3600
        )

    with pytest.raises(DrainTimeout) as timeout:
        await asyncio.wait_for(
            run_migrate(neo4j_driver, fake_b, group_id, drain_timeout=0.3), 10
        )

    assert group_id in str(timeout.value)
    assert fake_b.calls == []  # nothing was embedded before the drain finished


async def test_a_failed_run_releases_its_lease_so_a_rerun_resumes_at_once(
    neo4j_driver, group_id, seeded, fake_b
):
    fake_b.fail_on_call = 1
    with pytest.raises(EmbedderFailed):
        await run_migrate(neo4j_driver, fake_b, group_id)  # default 120 s lease (E3)
    failed = await profile_row(neo4j_driver, group_id)

    assert (
        await get_group_status(neo4j_driver, group_id, CONFIGURED)
    ).state == "stalled"
    fake_b.fail_on_call = None
    resumed = []

    async def note_migration(index):
        resumed.append((await profile_row(neo4j_driver, group_id))["migration_id"])

    status = await run_migrate(
        neo4j_driver, fake_b, group_id, owner_id="m2", before_batch=note_migration
    )

    assert status.state == "match"
    assert resumed and set(resumed) == {
        failed["migration_id"]
    }  # a resume, not a new run
    assert await read_vectors(neo4j_driver, group_id) == expected_vectors(
        seeded, fake_b
    )


async def test_an_embedder_failure_is_logged_once_with_group_migration_and_error(
    neo4j_driver, group_id, seeded, fake_b, caplog
):
    fake_b.fail_on_call = 1
    with caplog.at_level(logging.ERROR):
        with pytest.raises(EmbedderFailed):
            await run_migrate(neo4j_driver, fake_b, group_id)

    migration_id = (await profile_row(neo4j_driver, group_id))["migration_id"]
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    message = errors[0].getMessage()
    assert group_id in message
    assert migration_id in message
    assert f"{CONFIGURED.model} is unreachable" in message


async def fail_the_embedder(driver, embedder, group):
    embedder.fail_on_call = 1
    with pytest.raises(EmbedderFailed):
        await run_migrate(driver, embedder, group)
    embedder.fail_on_call = None
    failed = await profile_row(driver, group)
    assert (
        failed["last_error"] and failed["last_error_at"]
    )  # else the arms below prove nothing


async def test_a_resumed_migration_starts_without_the_previous_error(
    neo4j_driver, group_id, seeded, fake_b
):
    await fail_the_embedder(neo4j_driver, fake_b, group_id)
    seen = {}

    async def look(index):
        seen.update(await profile_row(neo4j_driver, group_id))

    await run_migrate(neo4j_driver, fake_b, group_id, owner_id="m2", before_batch=look)

    assert seen["migration_id"]  # the hook fired
    assert seen.get("last_error") is None
    assert seen.get("last_error_at") is None


async def test_a_retarget_starts_without_the_previous_error(
    neo4j_driver, group_id, seeded, fake_b, fake_c
):
    await fail_the_embedder(neo4j_driver, fake_b, group_id)
    seen = {}

    async def look(index):
        seen.update(await profile_row(neo4j_driver, group_id))

    await migrate(
        neo4j_driver,
        fake_c,
        group_id,
        TARGET_C,
        owner_id="m2",
        poll_interval=0.05,
        cache_window_seconds=0.0,
        before_batch=look,
    )

    assert seen["target_model"] == TARGET_C.model
    assert seen.get("last_error") is None
    assert seen.get("last_error_at") is None


async def test_the_guard_notice_for_a_failed_migration_carries_the_embedder_error(
    neo4j_driver, group_id, seeded, fake_b
):
    await fail_the_embedder(neo4j_driver, fake_b, group_id)
    guard.configure(neo4j_driver, CONFIGURED)
    try:
        decision = await guard.check_groups([group_id])
    finally:
        guard.reset()

    assert not decision.allow_write
    assert decision.notice is not None
    assert f"{CONFIGURED.model} is unreachable" in decision.notice
