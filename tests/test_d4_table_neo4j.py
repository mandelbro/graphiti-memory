"""The D4 operation x state table, one test per cell (spec D4; test 8).

Each cell drives the real operation against a real group in that state and checks both the
outcome code and its effect: a W changed what it should, a refusal changed nothing.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from src.embedding_profile import guard
from src.tools import memory_tools
from src.utils import episode_queues, queue_workers
from tests.d4_helpers import OPERATIONS, STATES, TARGET_C, Ctx, seed_state
from tests.embedding_fakes import CONFIGURED, FakeEmbedder

pytestmark = pytest.mark.integration

# One row per operation, one column per state: new match unverified mismatch migrating stalled
# stalled_swap. W is allowed; E1 unverified/mismatch blocked; E2 a migration owns the group; E7
# nothing to abort; E8 identity conflict; E9 already migrated; E13 swap in progress.
ROWS = {
    "add_memory": "W W E1 E1 E2 E2 E2",
    "add_memory_lease_only": "W W E1 E1 E2 E2 E2",
    "delete_episode": "W W W W E2 E2 E2",
    "delete_entity_edge": "W W W W E2 E2 E2",
    "clear_graph": "W W W W E2 W W",
    "stamp": "W W W E8 E2 E2 E2",
    "stamp_other": "W E8 W E8 E2 E2 E2",
    "migrate": "E9 E9 W W E2 W W",
    "migrate_takeover": "E9 E9 W W W W W",
    "abort": "E7 E7 E7 E7 E2 W E13",
}
# A different target is only ever allowed where a stalled migration can be rebuilt (D10.1).
PARTIAL = {"migrate_retarget": {"stalled": "W", "stalled_swap": "E13"}}

CELLS = [
    pytest.param(op, state, code, id=f"{op}-{state}")
    for op, row in ROWS.items()
    for state, code in zip(STATES, row.split(), strict=True)
] + [
    pytest.param(op, state, code, id=f"{op}-{state}")
    for op, cells in PARTIAL.items()
    for state, code in cells.items()
]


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
    guard.reset()
    workers = [
        t for t in asyncio.all_tasks() if "process_episode_queue" in repr(t.get_coro())
    ]
    for task in workers:
        task.cancel()
    await asyncio.gather(*workers, return_exceptions=True)
    episode_queues.clear()
    queue_workers.clear()


@pytest.mark.parametrize(("operation", "state", "expected"), CELLS)
async def test_the_d4_table_cell_gives_its_listed_outcome(
    neo4j_driver, group_id, client, fake_a, fake_b, operation, state, expected
):
    texts = await seed_state(neo4j_driver, group_id, state, fake_a, fake_b)
    guard.invalidate()
    ctx = Ctx(
        neo4j_driver,
        group_id,
        fake_a,
        fake_b,
        FakeEmbedder(TARGET_C.model, TARGET_C.dimension),
        client,
        texts,
    )

    assert await OPERATIONS[operation](ctx) == expected
