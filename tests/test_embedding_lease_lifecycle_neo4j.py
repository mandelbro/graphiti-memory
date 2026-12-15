"""Writer lease lifecycle (spec D9 steps 4-5, D10.1; tests 18, 19, 19a) on a real Neo4j.

Lease durations are injected short (`lease_seconds`, `heartbeat_seconds`) so that "past 5 min"
becomes about a second; the comparisons themselves still run on Neo4j's clock (N2).
"""

import asyncio
import logging

import pytest

from src.embedding_profile import guard, leases
from src.embedding_profile.acquire import acquire_migration
from src.embedding_profile.leases import (
    MigrationBusy,
    writer_lease,
)
from src.embedding_profile.profile import EmbedderIdentity, get_group_status
from tests.embedding_fakes import CONFIGURED
from tests.lease_helpers import (
    count,
    lease_count,
    profile_count,
    seed_profile,
)

pytestmark = pytest.mark.integration

TARGET = EmbedderIdentity("ollama", "other-embedder", 512)
SHORT = {"lease_seconds": 1.0, "heartbeat_seconds": 0.2}


async def live_leases(driver, group):
    return await count(
        driver,
        "MATCH (l:EmbeddingWriterLease {group_id: $g}) WHERE l.until > datetime() "
        "RETURN count(l) AS c",
        g=group,
    )


# --- test 18 ---------------------------------------------------------------------------


async def test_first_write_on_a_new_group_stamps_one_active_profile_for_the_configured_embedder(
    neo4j_driver, group_id
):
    async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind="add"):
        pass

    records, _, _ = await neo4j_driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) RETURN properties(p) AS p",
        params={"g": group_id},
    )
    assert len(records) == 1
    stamped = records[0]["p"]
    assert (stamped["model"], stamped["dimension"], stamped["status"]) == (
        CONFIGURED.model,
        CONFIGURED.dimension,
        "active",
    )
    assert "_created" not in stamped  # the creation flag never commits


async def test_two_concurrent_first_writes_still_create_one_profile(
    neo4j_driver, group_id
):
    ran: list[int] = []

    async def write(n):
        async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind="add"):
            await asyncio.sleep(0.1)  # overlap the two bodies
            ran.append(n)

    await asyncio.gather(write(1), write(2))

    assert sorted(ran) == [1, 2]
    assert await profile_count(neo4j_driver, group_id) == 1
    assert await lease_count(neo4j_driver, group_id) == 0


# --- test 19 (S3) ----------------------------------------------------------------------


async def test_a_lease_whose_heartbeat_keeps_running_outlives_its_own_duration(
    neo4j_driver, group_id
):
    async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind="add", **SHORT):
        await asyncio.sleep(2.5)  # two and a half lease durations

        assert await live_leases(neo4j_driver, group_id) == 1


async def test_a_lease_whose_heartbeat_stopped_expires_does_not_block_acquire_and_is_deleted(
    neo4j_driver, group_id
):
    async with writer_lease(
        neo4j_driver,
        group_id,
        CONFIGURED,
        kind="add",
        lease_seconds=1.0,
        heartbeat_seconds=3600.0,  # the heartbeat never fires: a crashed process
    ):
        await asyncio.sleep(1.5)
        assert await live_leases(neo4j_driver, group_id) == 0
        assert await lease_count(neo4j_driver, group_id) == 1  # expired, still there

        polls: list[int] = []
        await asyncio.wait_for(
            acquire_migration(
                neo4j_driver,
                group_id,
                TARGET,
                owner_id="m",
                poll_interval=0.05,
                on_drain_poll=polls.append,
            ),
            10,
        )

        assert polls == [0]
        assert await lease_count(neo4j_driver, group_id) == 0  # the drain deleted it


async def test_a_heartbeat_that_finds_its_lease_gone_logs_one_error_and_stops(
    neo4j_driver, group_id, caplog
):
    caplog.set_level(logging.ERROR, logger="src.embedding_profile.leases")
    finished = False
    async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind="add", **SHORT):
        await neo4j_driver.execute_query(
            "MATCH (l:EmbeddingWriterLease {group_id: $g}) DELETE l",
            params={"g": group_id},
        )
        await asyncio.sleep(
            0.9
        )  # about four ticks: a heartbeat that kept going logs each
        finished = True  # Revision 9: the body is never interrupted

    assert finished
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert group_id in errors[0] and "heartbeat" in errors[0]


class RenewalsFail:
    """Delegates to the real driver, except lease renewals raise while `failing` is set.

    The trigger matches the heartbeat's renewal statement (`SET l.until`, run through
    `execute_query`). If that statement's shape changes, change the trigger with it.
    """

    def __init__(self, driver):
        self._driver = driver
        self.failing = False

    def __getattr__(self, name):
        return getattr(self._driver, name)

    async def execute_query(self, cypher, **kwargs):
        if self.failing and "SET l.until" in cypher:
            raise ConnectionError("renewal failed")
        return await self._driver.execute_query(cypher, **kwargs)


async def test_a_heartbeat_whose_renewal_raises_logs_every_failed_tick_and_never_interrupts_the_body(
    neo4j_driver, group_id, caplog
):
    driver = RenewalsFail(neo4j_driver)
    caplog.set_level(logging.ERROR, logger="src.embedding_profile.leases")
    finished = False

    async with writer_lease(driver, group_id, CONFIGURED, kind="add", **SHORT):
        driver.failing = True
        await asyncio.sleep(0.9)
        driver.failing = False
        finished = True

    assert finished
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) >= 2  # one per failed tick; the exact count depends on timing
    assert all(group_id in m and "heartbeat" in m for m in errors)


# --- D9 step 5: the exit re-read -------------------------------------------------------


@pytest.mark.parametrize("kind", ["add", "delete"])
@pytest.mark.parametrize(
    "change",
    [
        "SET p.status = 'migrating'",
        "SET p.model = 'other-model'",
        "SET p.dimension = 999",
    ],
    ids=["status", "model", "dimension"],
)
async def test_a_profile_changed_under_a_write_logs_one_error_naming_the_operation(
    neo4j_driver, group_id, caplog, change, kind
):
    await seed_profile(neo4j_driver, group_id, CONFIGURED)
    caplog.set_level(logging.ERROR, logger="src.embedding_profile.leases")

    async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind=kind):
        await neo4j_driver.execute_query(
            f"MATCH (p:EmbeddingProfile {{group_id: $g}}) {change}",
            params={"g": group_id},
        )

    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    # "kind='add'" cannot occur inside a hex group id, unlike a bare "add".
    assert f"kind='{kind}'" in errors[0] and group_id in errors[0]
    assert "changed" in errors[0]


@pytest.mark.parametrize("kind", ["add", "delete"])
@pytest.mark.parametrize(
    "change",
    ["SET p.provider = 'openai'", "SET p.model = toUpper(p.model) + ':latest'"],
    ids=["provider-only", "same-model-spelled-differently"],
)
async def test_a_change_that_keeps_the_identity_logs_no_error(
    neo4j_driver, group_id, caplog, change, kind
):
    # D2: the provider is recorded and never compared; the model is normalized.
    await seed_profile(neo4j_driver, group_id, CONFIGURED)
    caplog.set_level(logging.ERROR, logger="src.embedding_profile.leases")

    async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind=kind):
        await neo4j_driver.execute_query(
            f"MATCH (p:EmbeddingProfile {{group_id: $g}}) {change}",
            params={"g": group_id},
        )

    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


async def test_an_unchanged_profile_logs_no_error_on_exit(
    neo4j_driver, group_id, caplog
):
    await seed_profile(neo4j_driver, group_id, CONFIGURED)
    caplog.set_level(logging.ERROR, logger="src.embedding_profile.leases")

    async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind="add"):
        pass

    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


# --- a failing lease delete never hides the body's own exception ------------------------


async def test_a_failing_lease_delete_is_logged_and_the_bodys_exception_still_propagates(
    neo4j_driver, group_id, caplog, monkeypatch
):
    async def broken_delete(driver, lease_id):
        raise ConnectionError("neo4j went away")

    monkeypatch.setattr(leases, "delete_lease", broken_delete)
    caplog.set_level(logging.ERROR, logger="src.embedding_profile.leases")

    with pytest.raises(ValueError, match="body failed"):
        async with writer_lease(
            neo4j_driver, group_id, CONFIGURED, kind="add", **SHORT
        ):
            raise ValueError("body failed")

    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any("neo4j went away" in m and group_id in m for m in messages)
    # The undeleted lease is left to expire: a leaked heartbeat would keep renewing it.
    await asyncio.sleep(1.5)
    assert await live_leases(neo4j_driver, group_id) == 0
    assert await lease_count(neo4j_driver, group_id) == 1


# --- test 19a (Revision 8): the migration's own lease is renewed while it drains ----------


async def test_a_drain_that_outlasts_the_migration_lease_keeps_the_group_migrating(
    neo4j_driver, group_id
):
    guard.configure(neo4j_driver, CONFIGURED)
    guard.invalidate()
    in_body, finish = asyncio.Event(), asyncio.Event()

    async def slow_writer():
        async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind="add"):
            in_body.set()
            await finish.wait()

    w = asyncio.create_task(slow_writer())
    m = None
    try:
        await asyncio.wait_for(in_body.wait(), 10)
        m = asyncio.create_task(
            acquire_migration(
                neo4j_driver,
                group_id,
                TARGET,
                owner_id="first-owner",
                poll_interval=0.1,
                lease_seconds=1.0,  # shorter than the drain below
            )
        )
        for _ in range(3):  # sampled after the original lease would have expired
            await asyncio.sleep(1.0)
            status = await get_group_status(neo4j_driver, group_id, CONFIGURED)
            assert status.state == "migrating"
            assert not m.done()

        guard.invalidate()
        notice = (await guard.check_groups([group_id])).notice
        assert notice is not None
        assert "abort" not in notice and "to resume" not in notice

        with pytest.raises(MigrationBusy) as busy:
            # wait_for: an acquire that ignored the live migration would drain forever.
            await asyncio.wait_for(
                acquire_migration(
                    neo4j_driver,
                    group_id,
                    TARGET,
                    owner_id="second-owner",
                    poll_interval=0.1,
                ),
                5,
            )
        # E2 names the live owner, not the caller.
        assert "first-owner" in busy.value.notice
        assert "second-owner" not in busy.value.notice
    finally:
        finish.set()
        await asyncio.gather(w, *(t for t in (m,) if t), return_exceptions=True)
