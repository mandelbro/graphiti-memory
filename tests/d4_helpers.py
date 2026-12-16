"""Seeding, snapshots and per-operation drivers for the D4 table test (Neo4j, throwaway DB only)."""

import logging
import uuid
from dataclasses import dataclass
from typing import Any
from unittest.mock import AsyncMock, patch

from src.embedding_profile.abort import abort
from src.embedding_profile.acquire import acquire_migration
from src.embedding_profile.guard import GuardDecision
from src.embedding_profile.leases import (
    MigrationBusy,
    NothingToAbort,
    SwapInProgress,
)
from src.embedding_profile.migration import migrate
from src.embedding_profile.profile import EmbedderIdentity
from src.embedding_profile.stamp import IdentityConflict, stamp
from src.models import SuccessResponse
from src.tools import memory_tools
from src.utils import episode_queues
from tests.embedding_fakes import CONFIGURED, OLD, FakeEmbedder
from tests.lease_helpers import count, seed_profile
from tests.migration_helpers import (
    crash_in_swap,
    expected_vectors,
    read_vectors,
    seed_graph,
    shadow_count,
    stall_in_reembed,
)

STATES = (
    "new",
    "match",
    "unverified",
    "mismatch",
    "migrating",
    "stalled",
    "stalled_swap",
)
TARGET_C = EmbedderIdentity("ollama", "qwen-c", 512)
OTHER = EmbedderIdentity("ollama", "other-model", 1024)  # same size as CONFIGURED


@dataclass
class Ctx:
    driver: Any
    group: str
    fake_a: FakeEmbedder
    fake_b: FakeEmbedder
    fake_c: FakeEmbedder
    client: Any
    texts: dict[str, str]


async def seed_state(driver, group, state, fake_a, fake_b) -> dict[str, str]:
    """Build a group in `state`; returns {uuid: text} of the vectors it holds (empty for new)."""
    if state == "new":
        await driver.execute_query(
            "CREATE (:Entity {uuid: $u, group_id: $g, name: 'n', summary: '', "
            "created_at: datetime()})",
            params={"u": group + "-plain", "g": group},
        )
        return {}
    if state in ("match", "unverified"):
        if state == "match":
            await seed_profile(driver, group, CONFIGURED)
        return await seed_graph(driver, group, fake_b)
    await seed_profile(driver, group, OLD)
    texts = await seed_graph(driver, group, fake_a)
    if state == "migrating":
        await acquire_migration(
            driver, group, CONFIGURED, owner_id="m1", poll_interval=0.05
        )
    elif state == "stalled":
        await stall_in_reembed(driver, fake_b, group)
    elif state == "stalled_swap":
        await crash_in_swap(driver, fake_b, group)
    return texts


async def snapshot(driver, group):
    """Everything an operation could change, writer_seq included: a refusal must not keep its bump."""
    records, _, _ = await driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) RETURN properties(p) AS p",
        params={"g": group},
    )
    profile = records[0]["p"] if records else None
    return (
        profile,
        await read_vectors(driver, group),
        await shadow_count(driver, group),
        await count(
            driver,
            "MATCH (n {group_id: $g}) WHERE NOT n:EmbeddingProfile RETURN count(n) AS c",
            g=group,
        ),
    )


def tool_code(result) -> str:
    if isinstance(result, SuccessResponse):
        return "W"
    notice = result.notice or ""
    if "being migrated" in notice or "has stalled" in notice:
        return "E2"
    if "no embedder profile" in notice or "was embedded with" in notice:
        return "E1"
    return f"?{result.error}"


async def profile_identity(driver, group):
    records, _, _ = await driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) "
        "RETURN p.model AS m, p.dimension AS d, p.status AS s",
        params={"g": group},
    )
    return (records[0]["m"], records[0]["d"], records[0]["s"]) if records else None


async def op_add_memory(ctx: Ctx) -> str:
    before = await snapshot(ctx.driver, ctx.group)
    result = await memory_tools.add_memory(
        name="n", episode_body="b", group_id=ctx.group
    )
    code = tool_code(result)
    if code != "W":
        ok = (
            ctx.group not in episode_queues
            and ctx.client.add_episode.await_count == 0
            and await snapshot(ctx.driver, ctx.group) == before
        )
        return code if ok else f"{code}!changed"
    await episode_queues[ctx.group].join()
    stamped = await profile_identity(ctx.driver, ctx.group)
    ok = ctx.client.add_episode.await_count == 1 and stamped == (
        CONFIGURED.model,
        CONFIGURED.dimension,
        "active",
    )
    return code if ok else "W!no-effect"


class _Captured(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.ERROR)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _logged_code(messages: list[str]) -> str:
    text = " ".join(m for m in messages if "was NOT stored" in m)
    if not text:
        return "W"
    if "being migrated" in text or "has stalled" in text:
        return "E2"
    if "no embedder profile" in text or "was embedded with" in text:
        return "E1"
    return "?refused"


async def op_add_memory_lease_only(ctx: Ctx) -> str:
    """add_memory with the cached fast-fail forced open, so only the lease gate decides (D9)."""
    before = await snapshot(ctx.driver, ctx.group)
    capture = _Captured()
    tools_logger = logging.getLogger(memory_tools.__name__)
    tools_logger.addHandler(capture)
    allow = AsyncMock(return_value=GuardDecision(True, True, None))
    try:
        with patch.object(memory_tools.guard, "check_groups", allow):
            queued = await memory_tools.add_memory(
                name="n", episode_body="b", group_id=ctx.group
            )
            await episode_queues[ctx.group].join()
    finally:
        tools_logger.removeHandler(capture)
    code = _logged_code(capture.messages)
    if not isinstance(queued, SuccessResponse):
        return "?not-queued"
    if code != "W":
        refused = ctx.client.add_episode.await_count == 0
        same = await snapshot(ctx.driver, ctx.group) == before
        return code if refused and same else f"{code}!changed"
    ran = ctx.client.add_episode.await_count == 1
    stamped = await profile_identity(ctx.driver, ctx.group)
    pinned = stamped == (CONFIGURED.model, CONFIGURED.dimension, "active")
    return code if ran and pinned else "W!no-effect"


async def _seed_episode(ctx: Ctx) -> str:
    target = str(uuid.uuid4())
    await ctx.driver.execute_query(
        "CREATE (:Episodic {uuid: $u, group_id: $g, name: 'ep', source: 'text', "
        "source_description: '', content: 'c', created_at: datetime(), "
        "valid_at: datetime(), entity_edges: []})",
        params={"u": target, "g": ctx.group},
    )
    return target


async def _seed_edge(ctx: Ctx) -> str:
    target = str(uuid.uuid4())
    await ctx.driver.execute_query(
        "CREATE (a:Entity {uuid: $a, group_id: $g, name: 'A', summary: '', "
        "created_at: datetime()}) "
        "CREATE (b:Entity {uuid: $b, group_id: $g, name: 'B', summary: '', "
        "created_at: datetime()}) "
        "CREATE (a)-[:RELATES_TO {uuid: $e, group_id: $g, name: 'R', fact: 'A r B', "
        "episodes: [], created_at: datetime()}]->(b)",
        params={
            "a": str(uuid.uuid4()),
            "b": str(uuid.uuid4()),
            "e": target,
            "g": ctx.group,
        },
    )
    return target


async def _delete(ctx: Ctx, seed, tool, pattern) -> str:
    target = await seed(ctx)
    before = await snapshot(ctx.driver, ctx.group)
    code = tool_code(await tool(target))
    present = await count(ctx.driver, f"MATCH {pattern} RETURN count(x) AS c", u=target)
    if code == "W":
        return code if present == 0 else "W!still-there"
    unchanged = present == 1 and await snapshot(ctx.driver, ctx.group) == before
    return code if unchanged else f"{code}!changed"


async def op_delete_episode(ctx: Ctx) -> str:
    return await _delete(
        ctx, _seed_episode, memory_tools.delete_episode, "(x:Episodic {uuid: $u})"
    )


async def op_delete_entity_edge(ctx: Ctx) -> str:
    return await _delete(
        ctx,
        _seed_edge,
        memory_tools.delete_entity_edge,
        "()-[x:RELATES_TO {uuid: $u}]->()",
    )


async def op_clear_graph(ctx: Ctx) -> str:
    before = await snapshot(ctx.driver, ctx.group)
    result = await memory_tools.clear_graph(group_id=ctx.group)
    code = tool_code(result)
    if code == "W":
        left = [
            await count(
                ctx.driver,
                f"MATCH (n:{label} {{group_id: $g}}) RETURN count(n) AS c",
                g=ctx.group,
            )
            for label in (
                "Entity",
                "EmbeddingProfile",
                "EmbeddingShadow",
                "EmbeddingWriterLease",
            )
        ]
        return code if left == [0, 0, 0, 0] else "W!left-records"
    same = await snapshot(ctx.driver, ctx.group) == before
    return code if same else f"{code}!changed"


async def _stamp(ctx: Ctx, identity: EmbedderIdentity, from_config: bool) -> str:
    before = await snapshot(ctx.driver, ctx.group)
    try:
        result = await stamp(
            ctx.driver,
            ctx.fake_b,
            ctx.group,
            identity,
            configured=CONFIGURED,
            from_config=from_config,
        )
    except MigrationBusy:
        code = "E2"
    except IdentityConflict:
        code = "E8"
    else:
        stored = await profile_identity(ctx.driver, ctx.group)
        wrote = result.written and stored == (
            identity.model,
            identity.dimension,
            "active",
        )
        return "W" if wrote else "W!no-effect"
    same = await snapshot(ctx.driver, ctx.group) == before
    return code if same else f"{code}!changed"


async def op_stamp(ctx: Ctx) -> str:
    return await _stamp(ctx, CONFIGURED, True)


async def op_stamp_other(ctx: Ctx) -> str:
    return await _stamp(ctx, OTHER, False)


async def _migrate(ctx: Ctx, target, embedder, *, takeover=False) -> str:
    before = await snapshot(ctx.driver, ctx.group)
    embeds_before = len(embedder.calls)
    try:
        status = await migrate(
            ctx.driver,
            embedder,
            ctx.group,
            target,
            owner_id="m9",
            takeover=takeover,
            poll_interval=0.05,
            cache_window_seconds=0.0,
        )
    except MigrationBusy:
        code = "E2"
    except SwapInProgress:
        code = "E13"
    else:
        if status.state in ("new", "match") and (
            await snapshot(ctx.driver, ctx.group) == before
            and len(embedder.calls) == embeds_before
        ):
            return "E9"
        vectors = await read_vectors(ctx.driver, ctx.group)
        done = status.state == "match" and status.stored == target
        done = done and vectors == expected_vectors(ctx.texts, embedder)
        return "W" if done else "W!no-effect"
    same = await snapshot(ctx.driver, ctx.group) == before
    return code if same else f"{code}!changed"


async def op_migrate(ctx: Ctx) -> str:
    return await _migrate(ctx, CONFIGURED, ctx.fake_b)


async def op_migrate_takeover(ctx: Ctx) -> str:
    return await _migrate(ctx, CONFIGURED, ctx.fake_b, takeover=True)


async def op_migrate_retarget(ctx: Ctx) -> str:
    return await _migrate(ctx, TARGET_C, ctx.fake_c)


async def op_abort(ctx: Ctx) -> str:
    before = await snapshot(ctx.driver, ctx.group)
    try:
        await abort(ctx.driver, ctx.group, CONFIGURED)
    except NothingToAbort:
        code = "E7"
    except MigrationBusy:
        code = "E2"
    except SwapInProgress:
        code = "E13"
    else:
        restored = await profile_identity(ctx.driver, ctx.group)
        shadows = await shadow_count(ctx.driver, ctx.group)
        done = restored == (OLD.model, OLD.dimension, "active") and shadows == 0
        return "W" if done else "W!no-effect"
    same = await snapshot(ctx.driver, ctx.group) == before
    return code if same else f"{code}!changed"


OPERATIONS = {
    "add_memory": op_add_memory,
    "add_memory_lease_only": op_add_memory_lease_only,
    "delete_episode": op_delete_episode,
    "delete_entity_edge": op_delete_entity_edge,
    "clear_graph": op_clear_graph,
    "stamp": op_stamp,
    "stamp_other": op_stamp_other,
    "migrate": op_migrate,
    "migrate_takeover": op_migrate_takeover,
    "migrate_retarget": op_migrate_retarget,
    "abort": op_abort,
}
