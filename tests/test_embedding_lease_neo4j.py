"""Writer lease (spec D9, tests 15-17): lock-first ordering against a real Neo4j.

Test 16 here covers the acquire/drain half only; its final assertion (every vector equals
target(text) after the migration runs) needs the engine and is added with Batch 5a.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass

import pytest

from src.embedding_profile.leases import (
    WriteRefused,
    acquire_migration,
    create_lease,
    delete_lease,
    writer_lease,
)
from src.embedding_profile.profile import EmbedderIdentity, get_group_status
from tests.embedding_fakes import CONFIGURED, OLD

pytestmark = pytest.mark.integration

TARGET = EmbedderIdentity("ollama", "other-embedder", 512)
# Long enough for a blocked lock wait to show up as "not done". It is a timing assumption that
# can only cause a false failure under heavy load (a blocked task looking unblocked is
# impossible; an unblocked one looking blocked is not), never a false pass.
SETTLE = 0.5


async def count(driver, cypher, **params):
    records, _, _ = await driver.execute_query(cypher, params=params)
    return records[0]["c"]


async def lease_count(driver, group):
    return await count(
        driver,
        "MATCH (l:EmbeddingWriterLease {group_id: $g}) RETURN count(l) AS c",
        g=group,
    )


async def profile_count(driver, group):
    return await count(
        driver,
        "MATCH (p:EmbeddingProfile {group_id: $g}) RETURN count(p) AS c",
        g=group,
    )


async def seed_profile(driver, group, identity, *, writer_seq=0):
    await driver.execute_query(
        "CREATE (:EmbeddingProfile {group_id: $g, provider: $p, model: $m, dimension: $d, "
        "status: 'active', writer_seq: $seq})",
        params={
            "g": group,
            "p": identity.provider,
            "m": identity.model,
            "d": identity.dimension,
            "seq": writer_seq,
        },
    )


async def seed_vector(driver, group, uuid="seed"):
    await driver.execute_query(
        "CREATE (:Entity {uuid: $u, group_id: $g, name: 'x', name_embedding: [0.1, 0.2]})",
        params={"u": uuid, "g": group},
    )


# --- the two implementations test 15 runs the same interleaving against -------------------


@asynccontextmanager
async def read_first_writer_lease(
    driver, group_id, configured, *, kind, before_lease=None
):
    """A deliberately wrong writer: it reads the state, then locks (here: not at all) and leases.

    Built from the real `get_group_status`, `create_lease` and `delete_lease`, so the only
    difference from `writer_lease` is the ordering. It exists to prove test 15 can tell
    lock-first from read-first.
    """
    status = await get_group_status(driver, group_id, configured)
    if status.state not in ("new", "match"):
        raise WriteRefused("not writable")
    if before_lease:
        await before_lease()
    async with driver.transaction() as tx:
        lease_id = await create_lease(tx, group_id, owner_id="writer", kind=kind)
    try:
        yield
    finally:
        await delete_lease(driver, lease_id)


async def cancel_all(*tasks: asyncio.Task) -> None:
    """Leave no task (and so no open transaction) behind when an assertion fails mid-test."""
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def until(event: asyncio.Event, *tasks: asyncio.Task) -> None:
    """Wait for `event`, but surface a task's exception at once if one dies first."""
    waiter = asyncio.ensure_future(event.wait())
    try:
        async with asyncio.timeout(10):
            while not event.is_set():
                for task in tasks:
                    if task.done():
                        task.result()  # raises if the task failed; a clean finish is fine
                pending = {waiter, *(t for t in tasks if not t.done())}
                await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
    finally:
        waiter.cancel()


@dataclass(frozen=True)
class Observation:
    m_blocked_while_w_paused: bool
    first_drain_poll_leases: int | None
    m_returned_while_w_in_body: bool


async def interleave(driver, group, lease_impl, *, stamped: bool) -> Observation:
    """W pauses just before creating its lease; M starts acquiring; then W is released."""
    w_paused, release_w = asyncio.Event(), asyncio.Event()
    in_body, finish_body = asyncio.Event(), asyncio.Event()
    polls: list[int] = []
    if (
        stamped
    ):  # an existing profile: the lock must come from the SET, not from a MERGE create
        await seed_profile(driver, group, CONFIGURED)

    async def pause():
        w_paused.set()
        await release_w.wait()

    async def writer():
        async with lease_impl(
            driver, group, CONFIGURED, kind="add", before_lease=pause
        ):
            in_body.set()
            await finish_body.wait()

    w = asyncio.create_task(writer())
    m = None
    try:
        await until(w_paused, w)
        m = asyncio.create_task(
            acquire_migration(
                driver,
                group,
                TARGET,
                owner_id="m",
                poll_interval=0.05,
                on_drain_poll=polls.append,
            )
        )
        await asyncio.sleep(SETTLE)
        blocked = not m.done()
        release_w.set()
        await until(in_body, w, m)
        await asyncio.sleep(SETTLE)
        returned_in_body = m.done()
        finish_body.set()
        await asyncio.wait_for(w, 10)
        await asyncio.wait_for(m, 10)
    finally:
        await cancel_all(*(t for t in (w, m) if t))
    return Observation(blocked, polls[0] if polls else None, returned_in_body)


STAMPED = pytest.mark.parametrize(
    "stamped", [False, True], ids=["new-group", "stamped-group"]
)

# --- test 15 ---------------------------------------------------------------------------


@STAMPED
async def test_acquire_blocks_on_a_paused_writer_and_its_first_drain_poll_sees_the_lease(
    neo4j_driver, group_id, stamped
):
    obs = await interleave(neo4j_driver, group_id, writer_lease, stamped=stamped)

    assert obs == Observation(
        m_blocked_while_w_paused=True,
        first_drain_poll_leases=1,
        m_returned_while_w_in_body=False,
    )


@STAMPED
async def test_the_same_interleaving_against_a_read_first_writer_shows_the_lost_lease(
    neo4j_driver, group_id, stamped
):
    obs = await interleave(
        neo4j_driver, group_id, read_first_writer_lease, stamped=stamped
    )

    assert obs == Observation(
        m_blocked_while_w_paused=False,
        first_drain_poll_leases=0,
        m_returned_while_w_in_body=True,
    )


async def test_a_writer_arriving_after_the_flip_is_refused_and_leaves_no_lease(
    neo4j_driver, group_id
):
    await acquire_migration(neo4j_driver, group_id, TARGET, owner_id="m")
    ran = False

    with pytest.raises(WriteRefused) as refused:
        async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind="add"):
            ran = True

    assert not ran
    assert "migrat" in refused.value.notice
    assert await lease_count(neo4j_driver, group_id) == 0


# --- test 16 (acquire and drain half; the re-embed half arrives with Batch 5a) -----------


async def test_a_write_in_flight_across_acquire_finishes_before_acquire_returns(
    neo4j_driver, group_id
):
    in_body, finish_body = asyncio.Event(), asyncio.Event()

    async def slow_writer():
        async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind="add"):
            in_body.set()
            await finish_body.wait()
            await neo4j_driver.execute_query(
                "CREATE (:Entity {uuid: 'late', group_id: $g, name: 'late', "
                "name_embedding: [0.1, 0.2]})",
                params={"g": group_id},
            )

    w = asyncio.create_task(slow_writer())
    m = None
    try:
        await until(in_body, w)
        assert await lease_count(neo4j_driver, group_id) == 1

        m = asyncio.create_task(
            acquire_migration(
                neo4j_driver, group_id, TARGET, owner_id="m", poll_interval=0.05
            )
        )
        await asyncio.sleep(SETTLE)
        status = await get_group_status(neo4j_driver, group_id, CONFIGURED)
        assert status.state == "migrating"  # the flip is already visible to everyone
        assert not m.done()  # but acquire is still draining W

        finish_body.set()
        await asyncio.wait_for(w, 10)
        migration_id = await asyncio.wait_for(m, 10)

    finally:
        await cancel_all(*(t for t in (w, m) if t))

    assert migration_id
    assert await lease_count(neo4j_driver, group_id) == 0
    late = await count(
        neo4j_driver,
        "MATCH (e:Entity {group_id: $g, uuid: 'late'}) RETURN count(e) AS c",
        g=group_id,
    )
    assert late == 1  # W's item exists before M's re-embed selection can run


# --- test 17 (S2) ----------------------------------------------------------------------


async def test_first_write_on_a_group_with_vectors_and_no_profile_is_refused(
    neo4j_driver, group_id
):
    await seed_vector(neo4j_driver, group_id)
    ran = False

    with pytest.raises(WriteRefused) as refused:
        async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind="add"):
            ran = True

    assert not ran
    assert refused.value.notice.startswith("Tell the user:")
    assert "no embedder profile" in refused.value.notice
    assert group_id in refused.value.notice
    assert await profile_count(neo4j_driver, group_id) == 0
    assert await lease_count(neo4j_driver, group_id) == 0


# --- D9 step 2 (kind='add' also needs same_space; D4 add_memory x mismatch = E1) -------------


async def test_add_on_an_active_group_embedded_by_another_model_is_refused_and_changes_nothing(
    neo4j_driver, group_id
):
    await seed_profile(neo4j_driver, group_id, OLD, writer_seq=7)
    await seed_vector(neo4j_driver, group_id)
    ran = False

    with pytest.raises(WriteRefused) as refused:
        async with writer_lease(neo4j_driver, group_id, CONFIGURED, kind="add"):
            ran = True

    notice = refused.value.notice
    assert not ran
    assert notice.startswith("Tell the user:")
    assert str(OLD) in notice
    assert str(CONFIGURED) in notice
    assert await lease_count(neo4j_driver, group_id) == 0
    records, _, _ = await neo4j_driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) "
        "RETURN p.model AS model, p.dimension AS dimension, p.status AS status, "
        "p.writer_seq AS seq",
        params={"g": group_id},
    )
    assert dict(records[0]) == {
        "model": OLD.model,
        "dimension": OLD.dimension,
        "status": "active",
        "seq": 7,  # the lock-first SET rolled back with the refusal
    }
