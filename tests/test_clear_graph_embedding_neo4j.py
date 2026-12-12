"""clear_graph behind the writer lease (spec D4 row 4, D9 kind='clear', F2; test 7)."""

import asyncio
import functools
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.embedding_profile import guard, leases
from src.models import ErrorResponse, SuccessResponse
from src.tools import memory_tools
from tests.embedding_fakes import CONFIGURED, OLD
from tests.lease_helpers import count, lease_count, profile_count, seed_profile

pytestmark = pytest.mark.integration

STATES = {
    "new": None,
    "unverified": None,
    "match": {"identity": CONFIGURED},
    "mismatch": {"identity": OLD},
    "stalled": {"identity": OLD, "status": "migrating", "lease": "PT-1H"},
    "migrating": {"identity": OLD, "status": "migrating", "lease": "PT1H"},
}


@pytest.fixture
async def tools(neo4j_driver, group_id, monkeypatch):
    client = SimpleNamespace(driver=neo4j_driver)
    monkeypatch.setattr(memory_tools, "graphiti_client", client)
    monkeypatch.setattr(
        memory_tools,
        "config",
        SimpleNamespace(group_id=group_id, use_custom_entities=False),
    )
    monkeypatch.setattr(memory_tools, "initialization_manager", Mock(is_ready=True))
    guard.configure(neo4j_driver, CONFIGURED)
    guard.invalidate()
    return memory_tools


async def seed_group(driver, group, state):
    """An entity with a vector, plus the profile, a shadow and an expired lease for `state`."""
    await driver.execute_query(
        "CREATE (:Entity {uuid: $u, group_id: $g, name: 'n', summary: '', "
        "name_embedding: [0.1, 0.2], created_at: datetime()})",
        params={"u": group + "-entity", "g": group},
    )
    spec = STATES[state]
    if state == "unverified":
        return
    # "new": an entity without vectors and no profile
    if spec is None:
        await driver.execute_query(
            "MATCH (e:Entity {group_id: $g}) REMOVE e.name_embedding",
            params={"g": group},
        )
        return
    await seed_profile(
        driver,
        group,
        spec["identity"],
        status=spec.get("status", "active"),
        lease=spec.get("lease"),
    )
    await driver.execute_query(
        "CREATE (:EmbeddingShadow {group_id: $g, kind: 'node', target_uuid: $u, "
        "model: 'm', dimension: 2, migration_id: 'x', vec: [0.1, 0.2]}) "
        "CREATE (:EmbeddingWriterLease {group_id: $g, lease_id: $g + '-lease', "
        "owner_id: 'dead', kind: 'add', until: datetime() - duration('PT1H')})",
        params={"g": group, "u": group + "-entity"},
    )


async def footprint(driver, group):
    """(entities, profiles, shadows, leases) for the group."""
    return tuple(
        [
            await count(
                driver,
                f"MATCH (n:{label} {{group_id: $g}}) RETURN count(n) AS c",
                g=group,
            )
            for label in (
                "Entity",
                "EmbeddingProfile",
                "EmbeddingShadow",
                "EmbeddingWriterLease",
            )
        ]
    )


# --- test 7 ------------------------------------------------------------------------------


async def test_clear_on_a_stalled_group_removes_everything_of_that_group_and_nothing_else(
    neo4j_driver, group_id, other_group, tools, caplog
):
    await seed_group(neo4j_driver, group_id, "stalled")
    await seed_group(neo4j_driver, other_group, "stalled")
    before_other = await footprint(neo4j_driver, other_group)
    caplog.set_level(logging.ERROR)

    result = await tools.clear_graph(group_id=group_id)

    assert isinstance(result, SuccessResponse)
    assert await footprint(neo4j_driver, group_id) == (0, 0, 0, 0)
    assert await footprint(neo4j_driver, other_group) == before_other == (1, 1, 1, 1)
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []  # F2


async def test_clear_on_a_live_migration_is_refused_and_removes_nothing(
    neo4j_driver, group_id, tools
):
    await seed_group(neo4j_driver, group_id, "migrating")
    before = await footprint(neo4j_driver, group_id)

    result = await tools.clear_graph(group_id=group_id)

    assert isinstance(result, ErrorResponse)
    assert result.notice is not None and result.notice.startswith("Tell the user:")
    assert group_id in result.notice
    assert (
        "abort" not in result.notice
    )  # D4: both resume and abort are E2 while it is live
    assert await footprint(neo4j_driver, group_id) == before


@pytest.mark.parametrize("state", ["new", "unverified", "match", "mismatch"])
async def test_clear_is_allowed_on_every_other_state_and_removes_the_groups_records(
    neo4j_driver, group_id, tools, state
):
    await seed_group(neo4j_driver, group_id, state)

    result = await tools.clear_graph(group_id=group_id)

    assert isinstance(result, SuccessResponse)
    assert await footprint(neo4j_driver, group_id) == (0, 0, 0, 0)


async def test_clear_checks_the_requested_group_not_the_servers_default_group(
    neo4j_driver, group_id, other_group, tools
):
    # The server's default group is `group_id`, and it is migrating; the target is `other_group`.
    await seed_group(neo4j_driver, group_id, "migrating")
    await seed_group(neo4j_driver, other_group, "match")

    allowed = await tools.clear_graph(group_id=other_group)

    assert isinstance(allowed, SuccessResponse)
    assert await footprint(neo4j_driver, other_group) == (0, 0, 0, 0)
    assert (await footprint(neo4j_driver, group_id))[0] == 1

    # And the reverse: the default group is fine, the requested one is migrating.
    await seed_group(neo4j_driver, other_group, "migrating")
    guard.invalidate()
    refused = await tools.clear_graph(group_id=other_group)

    assert isinstance(refused, ErrorResponse)
    assert (await footprint(neo4j_driver, other_group))[0] == 1


async def test_a_stale_cache_cannot_get_a_clear_past_a_live_migration(
    neo4j_driver, group_id, tools
):
    await seed_group(neo4j_driver, group_id, "match")
    await guard.check_groups([group_id])  # the cache now says match
    await neo4j_driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) "
        "SET p.status = 'migrating', p.lease_until = datetime() + duration('PT1H')",
        params={"g": group_id},
    )

    result = await tools.clear_graph(group_id=group_id)

    assert isinstance(result, ErrorResponse)
    assert (await footprint(neo4j_driver, group_id))[0] == 1


async def test_the_clear_itself_runs_while_holding_a_lease_and_before_its_records_go(
    neo4j_driver, group_id, tools, monkeypatch
):
    await seed_group(neo4j_driver, group_id, "match")
    original = memory_tools.clear_data
    leases_seen: list[int] = []
    profiles_seen: list[int] = []

    async def recording_clear(driver, **kwargs):
        # The seeded expired lease is not live; only the clear's own lease is.
        leases_seen.append(
            await count(
                neo4j_driver,
                "MATCH (l:EmbeddingWriterLease {group_id: $g}) WHERE l.until > datetime() "
                "RETURN count(l) AS c",
                g=group_id,
            )
        )
        # The profile (and its record cleanup) goes last: during the clear it is still there.
        profiles_seen.append(await profile_count(neo4j_driver, group_id))
        return await original(driver, **kwargs)

    monkeypatch.setattr(memory_tools, "clear_data", recording_clear)

    result = await tools.clear_graph(group_id=group_id)

    assert isinstance(result, SuccessResponse)
    assert leases_seen == [1]
    assert profiles_seen == [1]
    assert await lease_count(neo4j_driver, group_id) == 0


async def test_clearing_a_group_that_has_no_profile_creates_none(
    neo4j_driver, group_id, tools
):
    await seed_group(neo4j_driver, group_id, "unverified")

    await tools.clear_graph(group_id=group_id)

    assert await profile_count(neo4j_driver, group_id) == 0


@pytest.mark.parametrize(
    ("state", "profile_survives"),
    [("unverified", False), ("match", True)],
    ids=["unverified-stays-unstamped", "match-keeps-its-profile"],
)
async def test_a_clear_that_fails_partway_releases_its_lease_and_never_stamps_or_loses_a_profile(
    neo4j_driver, group_id, tools, monkeypatch, state, profile_survives
):
    await seed_group(neo4j_driver, group_id, state)

    async def failing_clear(driver, **kwargs):
        raise ConnectionError("neo4j went away")

    monkeypatch.setattr(memory_tools, "clear_data", failing_clear)

    result = await tools.clear_graph(group_id=group_id)

    assert isinstance(result, ErrorResponse)
    # An unverified group must not come out stamped with the configured identity (S2);
    # a match group must keep the profile of the data that is still there.
    assert await profile_count(neo4j_driver, group_id) == int(profile_survives)
    live = await count(
        neo4j_driver,
        "MATCH (l:EmbeddingWriterLease {group_id: $g}) WHERE l.until > datetime() "
        "RETURN count(l) AS c",
        g=group_id,
    )
    assert live == 0  # the clear's own lease was released


async def test_a_clear_invalidates_the_guard_cache_so_the_group_is_writable_at_once(
    neo4j_driver, group_id, tools
):
    await seed_group(neo4j_driver, group_id, "mismatch")
    assert (await guard.check_groups([group_id])).allow_write is False  # now cached

    await tools.clear_graph(group_id=group_id)

    assert (await guard.check_groups([group_id])).allow_write is True


async def test_no_heartbeat_tick_can_find_the_lease_gone_after_a_successful_clear(
    neo4j_driver, group_id, tools, monkeypatch, caplog
):
    # F2: a clear that succeeded must not log a lost-lease ERROR. Fast heartbeat ticks, and a
    # pause right after the records (and so the lease row) are gone, give a late tick every chance.
    await seed_group(neo4j_driver, group_id, "stalled")
    monkeypatch.setattr(
        memory_tools,
        "writer_lease",
        functools.partial(
            leases.writer_lease, lease_seconds=1.0, heartbeat_seconds=0.05
        ),
    )
    original = memory_tools.delete_group_records

    async def delete_then_linger(driver, group):
        await original(driver, group)
        await asyncio.sleep(0.3)

    monkeypatch.setattr(memory_tools, "delete_group_records", delete_then_linger)
    caplog.set_level(logging.ERROR)

    result = await tools.clear_graph(group_id=group_id)

    assert isinstance(result, SuccessResponse)
    assert await footprint(neo4j_driver, group_id) == (0, 0, 0, 0)
    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []
