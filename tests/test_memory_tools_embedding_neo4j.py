"""add_memory and the delete tools behind the writer lease (spec D4, D9, D8 fast-fail; test 20)."""

import asyncio
import logging
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from graphiti_core.edges import EntityEdge
from graphiti_core.nodes import EpisodicNode

from src.embedding_profile import guard
from src.models import ErrorResponse, SuccessResponse
from src.tools import memory_tools
from src.utils import episode_queues, queue_workers
from tests.embedding_fakes import CONFIGURED, OLD
from tests.lease_helpers import (
    count,
    lease_count,
    profile_count,
    seed_profile,
    seed_vector,
)

pytestmark = pytest.mark.integration


@pytest.fixture
async def client(neo4j_driver, group_id, monkeypatch):
    fake = SimpleNamespace(driver=neo4j_driver, add_episode=AsyncMock())
    monkeypatch.setattr(memory_tools, "graphiti_client", fake)
    monkeypatch.setattr(
        memory_tools,
        "config",
        SimpleNamespace(group_id=group_id, use_custom_entities=False),
    )
    monkeypatch.setattr(memory_tools, "initialization_manager", Mock(is_ready=True))
    guard.configure(neo4j_driver, CONFIGURED)
    guard.invalidate()
    yield fake
    workers = [
        t for t in asyncio.all_tasks() if "process_episode_queue" in repr(t.get_coro())
    ]
    for task in workers:
        task.cancel()
    await asyncio.gather(*workers, return_exceptions=True)
    episode_queues.clear()
    queue_workers.clear()


async def drain_queue(group):
    await asyncio.wait_for(episode_queues[group].join(), 10)


async def set_profile_state(driver, group, state):
    """Move a stamped profile to `state` behind the guard cache's back."""
    lease = {"migrating": "PT1H", "stalled": "PT-1H"}[state]
    await driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) "
        "SET p.status = 'migrating', p.lease_until = datetime() + duration($lease)",
        params={"g": group, "lease": lease},
    )


# --- add_memory --------------------------------------------------------------------------


async def test_add_episode_runs_while_holding_a_writer_lease(
    neo4j_driver, group_id, client
):
    await seed_profile(neo4j_driver, group_id, CONFIGURED)
    leases_seen: list[int] = []

    async def add_episode(**kwargs):
        leases_seen.append(await lease_count(neo4j_driver, group_id))

    client.add_episode.side_effect = add_episode

    result = await memory_tools.add_memory(name="n", episode_body="b")
    await drain_queue(group_id)

    assert isinstance(result, SuccessResponse)
    assert leases_seen == [1]
    assert await lease_count(neo4j_driver, group_id) == 0


@pytest.mark.parametrize("state", ["unverified", "mismatch", "migrating", "stalled"])
async def test_add_memory_on_a_blocked_group_fails_fast_and_enqueues_nothing(
    neo4j_driver, group_id, client, state
):
    if state == "unverified":
        await seed_vector(neo4j_driver, group_id)
    elif state == "mismatch":
        await seed_profile(neo4j_driver, group_id, OLD)
    else:
        lease = {"migrating": "PT1H", "stalled": "PT-1H"}[state]
        await seed_profile(neo4j_driver, group_id, OLD, status="migrating", lease=lease)

    result = await memory_tools.add_memory(name="n", episode_body="b")

    assert isinstance(result, ErrorResponse)
    assert result.notice is not None and result.notice.startswith("Tell the user:")
    assert group_id in result.notice
    assert group_id not in episode_queues
    client.add_episode.assert_not_awaited()


async def test_a_stale_cache_cannot_get_a_write_past_the_lease_and_the_skip_is_logged(
    neo4j_driver, group_id, client, caplog
):
    await seed_profile(neo4j_driver, group_id, CONFIGURED)
    await guard.check_groups([group_id])  # the cache now says match
    await set_profile_state(neo4j_driver, group_id, "migrating")
    caplog.set_level(logging.ERROR, logger="src.tools.memory_tools")

    result = await memory_tools.add_memory(
        name="Standup", episode_body="b", source_description="chat export"
    )
    await drain_queue(group_id)

    assert isinstance(result, SuccessResponse)  # the caller was told "queued" (N3)
    client.add_episode.assert_not_awaited()
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert "Standup" in errors[0]
    assert "chat export" in errors[0]
    assert group_id in errors[0]


# --- add_memory's group scope: the effective group, not the server's default ---------------


async def test_add_memory_to_a_blocked_explicit_group_fails_fast_though_the_default_is_fine(
    neo4j_driver, group_id, other_group, client
):
    await seed_profile(neo4j_driver, group_id, CONFIGURED)  # default group A: fine
    await seed_profile(neo4j_driver, other_group, OLD)  # explicit group B: mismatch

    result = await memory_tools.add_memory(
        name="n", episode_body="b", group_id=other_group
    )

    assert isinstance(result, ErrorResponse)
    assert result.notice is not None and other_group in result.notice
    assert other_group not in episode_queues
    client.add_episode.assert_not_awaited()


@pytest.mark.parametrize("default_group", ["blocked", "fine"])
async def test_add_memory_to_an_explicit_group_leases_that_group_not_the_default(
    neo4j_driver, group_id, other_group, client, default_group
):
    await seed_profile(
        neo4j_driver, group_id, OLD if default_group == "blocked" else CONFIGURED
    )
    await seed_profile(neo4j_driver, other_group, CONFIGURED)
    leases_seen: list[tuple[int, int]] = []

    async def add_episode(**kwargs):
        leases_seen.append(
            (
                await lease_count(neo4j_driver, other_group),
                await lease_count(neo4j_driver, group_id),
            )
        )

    client.add_episode.side_effect = add_episode

    result = await memory_tools.add_memory(
        name="n", episode_body="b", group_id=other_group
    )
    await drain_queue(other_group)

    assert isinstance(result, SuccessResponse)
    assert leases_seen == [(1, 0)]  # B's lease is held; A's is not touched


# --- delete tools (test 20, D4 row 2) ------------------------------------------------------


async def seed_edge(driver, group):
    edge = str(uuid.uuid4())
    await driver.execute_query(
        """
        CREATE (a:Entity {uuid: $a, group_id: $g, name: 'A', summary: '', created_at: datetime()})
        CREATE (b:Entity {uuid: $b, group_id: $g, name: 'B', summary: '', created_at: datetime()})
        CREATE (a)-[:RELATES_TO {uuid: $e, group_id: $g, name: 'R', fact: 'A r B',
                                 episodes: [], created_at: datetime()}]->(b)
        """,
        params={"a": str(uuid.uuid4()), "b": str(uuid.uuid4()), "e": edge, "g": group},
    )
    return edge


async def seed_episode(driver, group):
    episode = str(uuid.uuid4())
    await driver.execute_query(
        "CREATE (:Episodic {uuid: $u, group_id: $g, name: 'ep', source: 'text', "
        "source_description: '', content: 'c', created_at: datetime(), "
        "valid_at: datetime(), entity_edges: []})",
        params={"u": episode, "g": group},
    )
    return episode


DELETES = [
    pytest.param(
        seed_edge,
        memory_tools.delete_entity_edge,
        "RELATES_TO",
        EntityEdge,
        id="entity-edge",
    ),
    pytest.param(
        seed_episode,
        memory_tools.delete_episode,
        "Episodic",
        EpisodicNode,
        id="episode",
    ),
]


async def exists(driver, label, uuid_):
    pattern = (
        "()-[x:RELATES_TO {uuid: $u}]->()"
        if label == "RELATES_TO"
        else f"(x:{label} {{uuid: $u}})"
    )
    return await count(driver, f"MATCH {pattern} RETURN count(x) AS c", u=uuid_)


@pytest.fixture
async def other_group(neo4j_driver, group_id):
    """A second group sharing the database, cleaned up like `group_id`."""
    from graphiti_core.utils.maintenance.graph_data_operations import clear_data

    from src.embedding_profile.profile import delete_group_records

    group = group_id + "-b"
    yield group
    await clear_data(neo4j_driver, group_ids=[group])
    await delete_group_records(neo4j_driver, group)


@pytest.mark.parametrize("state", ["migrating", "stalled"])
@pytest.mark.parametrize(("seed", "delete", "label", "node_class"), DELETES)
async def test_a_delete_during_a_migration_is_refused_even_when_the_cache_says_match(
    neo4j_driver, group_id, client, seed, delete, label, node_class, state
):
    await seed_profile(neo4j_driver, group_id, CONFIGURED)
    target = await seed(neo4j_driver, group_id)
    await guard.check_groups(
        [group_id]
    )  # the cache now says match (stale by injection)
    await set_profile_state(neo4j_driver, group_id, state)

    result = await delete(target)

    assert isinstance(result, ErrorResponse)
    notice = result.notice
    assert notice is not None and notice.startswith("Tell the user:")
    assert group_id in notice
    assert ("abort" in notice) == (state == "stalled")
    assert await exists(neo4j_driver, label, target) == 1
    assert await lease_count(neo4j_driver, group_id) == 0


@pytest.mark.parametrize(("seed", "delete", "label", "node_class"), DELETES)
async def test_a_delete_checks_the_targets_group_not_the_servers_default_group(
    neo4j_driver, group_id, other_group, client, seed, delete, label, node_class
):
    # The server's default group is `group_id`; the target lives in `other_group`.
    await seed_profile(neo4j_driver, group_id, CONFIGURED)
    await seed_profile(
        neo4j_driver, other_group, CONFIGURED, status="migrating", lease="PT1H"
    )
    in_migrating_group = await seed(neo4j_driver, other_group)

    refused = await delete(in_migrating_group)

    assert isinstance(refused, ErrorResponse)
    assert other_group in (refused.notice or "")
    assert await exists(neo4j_driver, label, in_migrating_group) == 1

    # And the other way round: the default group migrating must not block another group.
    await neo4j_driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $a}) "
        "SET p.status = 'migrating', p.lease_until = datetime() + duration('PT1H')",
        params={"a": group_id},
    )
    await neo4j_driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $b}) "
        "SET p.status = 'active', p.lease_until = null",
        params={"b": other_group},
    )

    guard.invalidate()  # pin the DB rule, not the cache policy

    allowed = await delete(in_migrating_group)

    assert isinstance(allowed, SuccessResponse)
    assert await exists(neo4j_driver, label, in_migrating_group) == 0


@pytest.mark.parametrize(("seed", "delete", "label", "node_class"), DELETES)
async def test_the_delete_itself_runs_while_holding_a_writer_lease(
    neo4j_driver, group_id, client, monkeypatch, seed, delete, label, node_class
):
    await seed_profile(neo4j_driver, group_id, CONFIGURED)
    target = await seed(neo4j_driver, group_id)
    leases_seen: list[int] = []
    original = node_class.delete

    async def recording_delete(self, driver, *args, **kwargs):
        leases_seen.append(await lease_count(neo4j_driver, group_id))
        return await original(self, driver, *args, **kwargs)

    monkeypatch.setattr(node_class, "delete", recording_delete)

    result = await delete(target)

    assert isinstance(result, SuccessResponse)
    assert leases_seen == [1]
    assert await lease_count(neo4j_driver, group_id) == 0


@pytest.mark.parametrize("stored", [CONFIGURED, OLD], ids=["match", "mismatch"])
@pytest.mark.parametrize(("seed", "delete", "label", "node_class"), DELETES)
async def test_a_delete_is_allowed_on_a_match_or_mismatch_group(
    neo4j_driver, group_id, client, seed, delete, label, node_class, stored
):
    await seed_profile(neo4j_driver, group_id, stored)
    target = await seed(neo4j_driver, group_id)

    result = await delete(target)

    assert isinstance(result, SuccessResponse)
    assert await exists(neo4j_driver, label, target) == 0
    assert await lease_count(neo4j_driver, group_id) == 0


@pytest.mark.parametrize("vectors", [False, True], ids=["new", "unverified"])
@pytest.mark.parametrize(("seed", "delete", "label", "node_class"), DELETES)
async def test_a_delete_on_a_group_with_no_profile_works_and_creates_none(
    neo4j_driver, group_id, client, seed, delete, label, node_class, vectors
):
    if vectors:
        await seed_vector(neo4j_driver, group_id)
    target = await seed(neo4j_driver, group_id)

    result = await delete(target)

    assert isinstance(result, SuccessResponse)
    assert await profile_count(neo4j_driver, group_id) == 0
    assert await lease_count(neo4j_driver, group_id) == 0


@pytest.mark.parametrize(
    ("delete", "wording"),
    [
        (memory_tools.delete_entity_edge, "Error deleting entity edge"),
        (memory_tools.delete_episode, "Error deleting episode"),
    ],
)
async def test_deleting_an_unknown_uuid_keeps_the_not_found_error(
    client, delete, wording
):
    result = await delete(str(uuid.uuid4()))

    assert isinstance(result, ErrorResponse)
    assert wording in result.error
