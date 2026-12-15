"""Fixtures and fakes for the migrate_embeddings tool tests (spec D12, Revision 16)."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from mcp.server.elicitation import (
    AcceptedElicitation,
    CancelledElicitation,
    DeclinedElicitation,
)
from pydantic import BaseModel, ConfigDict, ValidationError

from src.embedding_profile import guard
from src.embedding_profile.migration import migrate as real_migrate
from src.tools import management_tools, migration_tools
from src.tools.migration_tools import ConfirmMigration
from src.utils import episode_queues, queue_workers
from tests.embedding_fakes import CONFIGURED


class _StrictConsent(BaseModel):
    """Stands in for ConfirmMigration so the raised error exists whatever the tool defines."""

    model_config = ConfigDict(strict=True)
    proceed: bool


def make_ctx(*, elicitation: bool = True, answer=None, error: Exception | None = None):
    """A stand-in for the FastMCP Context: capability check plus a scripted elicit()."""
    elicit = AsyncMock(return_value=answer, side_effect=error)
    session = SimpleNamespace(check_client_capability=Mock(return_value=elicitation))
    return SimpleNamespace(session=session, elicit=elicit)


def accepted(proceed: bool = True) -> AcceptedElicitation:
    return AcceptedElicitation(data=ConfirmMigration(proceed=proceed))


def declined() -> DeclinedElicitation:
    return DeclinedElicitation()


def cancelled() -> CancelledElicitation:
    return CancelledElicitation()


def accept_without_content() -> ValueError:
    """What mcp 1.16.0 raises when the client accepts but sends no content."""
    return ValueError("Unexpected elicitation action: accept")


def accept_with_invalid_content() -> ValidationError:
    """What mcp 1.16.0 raises when the accepted content fails the schema."""
    try:
        _StrictConsent.model_validate({"proceed": "yes"})
    except ValidationError as error:
        return error
    raise AssertionError("a strict model accepted a string for a bool")


async def drain(group: str) -> None:
    """Wait until the group's queue worker has run everything enqueued so far."""
    await asyncio.wait_for(episode_queues[group].join(), timeout=15)


def queued(group: str) -> int:
    queue = episode_queues.get(group)
    return 0 if queue is None else queue.qsize()


def install_tool(driver, embedder, monkeypatch, *, ready: bool = True):
    """Wire the migration and status tools to the throwaway DB; the client embeds with `embedder`."""
    client = SimpleNamespace(driver=driver, embedder=embedder)
    for module in (migration_tools, management_tools):
        monkeypatch.setattr(module, "graphiti_client", client)
        monkeypatch.setattr(module, "initialization_manager", Mock(is_ready=ready))
    guard.configure(driver, CONFIGURED)
    guard.invalidate()
    migration_tools.tool_runs.clear()
    return client


async def teardown_tool() -> None:
    guard.reset()
    workers = [
        t for t in asyncio.all_tasks() if "process_episode_queue" in repr(t.get_coro())
    ]
    for task in workers:
        task.cancel()
    await asyncio.gather(*workers, return_exceptions=True)
    episode_queues.clear()
    queue_workers.clear()
    migration_tools.tool_runs.clear()


def fast_migrate(calls: list):
    """The real migrate with test-speed polling and no cache wait, recording each call."""

    async def spy(driver, embedder, group, target, **kwargs):
        calls.append(
            SimpleNamespace(
                embedder=embedder, group=group, target=target, kwargs=dict(kwargs)
            )
        )
        options = {"cache_window_seconds": 0.0, "poll_interval": 0.05, **kwargs}
        return await real_migrate(driver, embedder, group, target, **options)

    return spy


def text_of(result) -> str:
    """The human-readable text of whichever response the tool returned."""
    return getattr(result, "error", None) or getattr(result, "message", "")
