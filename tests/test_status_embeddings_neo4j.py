"""get_status reports embedder state per group and the tool's run-time refusals (spec D11, Rev. 16).

Covers test 38 (a failed run's last_error is visible), E11 (an unreadable listing) and the
per-process `embeddings_tool_runs` map.
"""

import logging
from unittest.mock import AsyncMock

import pytest

from src.models import StatusResponse
from src.tools import management_tools, migration_tools
from src.tools.migration_tools import migrate_embeddings
from tests.d4_helpers import seed_state
from tests.migration_tool_helpers import (
    accepted,
    drain,
    fast_migrate,
    install_tool,
    make_ctx,
    teardown_tool,
)

pytestmark = pytest.mark.integration


@pytest.fixture
async def tool(neo4j_driver, fake_b, monkeypatch):
    client = install_tool(neo4j_driver, fake_b, monkeypatch)
    yield client
    await teardown_tool()


def mine(status: StatusResponse, group: str) -> dict:
    """This test's own group, among whatever else the shared database holds."""
    assert status.details is not None
    rows = [r for r in status.details["embeddings"] if r["group_id"] == group]
    assert len(rows) == 1
    return rows[0]


async def test_status_lists_each_group_with_its_state_and_round_trips_as_json(
    neo4j_driver, group_id, other_group, fake_a, fake_b, tool
):
    await seed_state(neo4j_driver, group_id, "match", fake_a, fake_b)
    await seed_state(neo4j_driver, other_group, "mismatch", fake_a, fake_b)

    status = await management_tools.get_status()

    assert status.status == "ok"
    assert mine(status, group_id)["state"] == "match"
    mismatched = mine(status, other_group)
    assert mismatched["state"] == "mismatch"
    assert mismatched["stored"] == "nomic-embed-text@768"
    assert mismatched["configured"] == "qwen3-embedding:0.6b@1024"
    assert mismatched["stored_dimensions"] == []  # a profiled group is never probed
    again = StatusResponse.model_validate_json(status.model_dump_json())
    assert again == status


async def test_a_failed_migration_shows_its_last_error_in_status(
    neo4j_driver, group_id, fake_a, fake_b, tool, monkeypatch
):
    await seed_state(neo4j_driver, group_id, "mismatch", fake_a, fake_b)
    monkeypatch.setattr(migration_tools, "migrate", fast_migrate([]))
    fake_b.fail_on_call = 1

    await migrate_embeddings(
        group_id, confirm=True, ctx=make_ctx(answer=accepted(True))
    )
    await drain(group_id)
    status = await management_tools.get_status()

    row = mine(status, group_id)
    assert row["state"] == "stalled"
    assert "unreachable" in row["migration"]["last_error"]
    assert row["migration"]["last_error_at"] is not None
    assert StatusResponse.model_validate_json(status.model_dump_json()) == status


async def test_the_tool_run_map_is_always_present_and_empty_when_nothing_failed(tool):
    status = await management_tools.get_status()

    assert status.details is not None
    assert status.details["embeddings_tool_runs"] == {}


async def test_a_refusal_recorded_by_a_queued_run_shows_up_in_status(
    neo4j_driver, group_id, fake_a, fake_b, tool, monkeypatch
):
    from src.embedding_profile.leases import SwapInProgress

    await seed_state(neo4j_driver, group_id, "mismatch", fake_a, fake_b)
    monkeypatch.setattr(
        migration_tools,
        "migrate",
        AsyncMock(side_effect=SwapInProgress("swap running")),
    )

    await migrate_embeddings(
        group_id, confirm=True, ctx=make_ctx(answer=accepted(True))
    )
    await drain(group_id)
    status = await management_tools.get_status()

    assert status.details is not None
    entry = status.details["embeddings_tool_runs"][group_id]
    assert entry["code"] == "E13"
    assert "swap running" in entry["message"]
    assert entry["at"]
    assert StatusResponse.model_validate_json(status.model_dump_json()) == status


async def test_an_unreadable_listing_leaves_the_state_out_and_says_so(
    tool, monkeypatch, caplog
):
    monkeypatch.setattr(
        management_tools,
        "list_group_statuses",
        AsyncMock(side_effect=RuntimeError("neo4j went away")),
    )

    with caplog.at_level(logging.WARNING):
        status = await management_tools.get_status()

    assert status.status == "ok"  # the server itself is fine
    assert status.details is not None
    assert "embeddings" not in status.details
    assert (
        status.details["embeddings_notice"] == "embedder state unknown: neo4j went away"
    )
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("neo4j went away" in r.getMessage() for r in warnings)
