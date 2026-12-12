"""Tool-facing guard: decides write permission and search mode per group (spec D4, D7, D8)."""

from dataclasses import dataclass
from typing import Any, NamedTuple

from src.embedding_profile.profile import (
    EmbedderIdentity,
    GroupStatus,
    get_group_status,
    list_group_statuses,
)

README_POINTER = "In Docker, run the command through `docker compose exec`; see the README section Embedding migration."
CLEAN_STATES = ("new", "match")


class GuardDecision(NamedTuple):
    allow_write: bool
    vector_search: bool
    notice: str | None


@dataclass(frozen=True)
class _Context:
    driver: Any
    configured: EmbedderIdentity


_context: _Context | None = None


def configure(driver: Any, configured: EmbedderIdentity) -> None:
    global _context
    _context = _Context(driver, configured)


def reset() -> None:
    """Forget the configuration (test and shutdown hook)."""
    global _context
    _context = None


def invalidate(group_id: str | None = None) -> None:
    """Drop cached statuses. There is no cache yet; Batch 3b adds one."""


def _require_context() -> _Context:
    if _context is None:
        raise RuntimeError(
            "embedding guard not configured: call guard.configure() at startup"
        )
    return _context


async def check_groups(group_ids: list[str] | None) -> GuardDecision:
    ctx = _require_context()
    wanted = [g for g in (group_ids or []) if g]
    if wanted:
        statuses = [
            await get_group_status(ctx.driver, g, ctx.configured) for g in wanted
        ]
    else:
        statuses = await list_group_statuses(ctx.driver, ctx.configured)
    blocked = [s for s in statuses if s.state not in CLEAN_STATES]
    if not blocked:
        return GuardDecision(allow_write=True, vector_search=True, notice=None)
    return GuardDecision(
        allow_write=False, vector_search=False, notice=_notice(blocked)
    )


def _describe(status: GroupStatus) -> str:
    group, configured = status.group_id, status.configured
    progress = status.migration
    if status.state == "unverified":
        return (
            f"group {group} has no embedder profile, so its stored vectors cannot be tied to "
            f"the configured embedder ({configured}). If they were written by {configured}, run "
            f"`graphiti-memory-embeddings stamp --group {group} --from-config --yes` to record "
            f"it; otherwise run `graphiti-memory-embeddings migrate --group {group} --yes` to "
            "re-embed the group."
        )
    if status.state == "mismatch":
        return (
            f"group {group} was embedded with {status.stored} but the configured embedder is "
            f"{configured}. Run `graphiti-memory-embeddings migrate --group {group} --yes` to "
            "re-embed it."
        )
    owner = f" by {progress.owner_id}" if progress else ""
    if status.state == "migrating":
        return (
            f"group {group} is being migrated to {configured}{owner}. Wait for it to finish; "
            f"`graphiti-memory-embeddings status --group {group}` shows progress. If the owner "
            f"died, the group shows as stalled: rerun `graphiti-memory-embeddings migrate "
            f"--group {group} --yes` to resume, or `graphiti-memory-embeddings abort "
            f"--group {group} --yes`."
        )
    details = ""
    if progress:
        details = (
            f" Owner {progress.owner_id}, lease age {progress.lease_age_seconds:.0f} s"
        )
        details += (
            f", last error: {progress.last_error}." if progress.last_error else "."
        )
    return (
        f"the migration of group {group} to {configured} has stalled.{details} Rerun "
        f"`graphiti-memory-embeddings migrate --group {group} --yes` to resume, or "
        f"`graphiti-memory-embeddings abort --group {group} --yes` to cancel it."
    )


def _notice(blocked: list[GroupStatus]) -> str:
    lines = [text[0].upper() + text[1:] for text in map(_describe, blocked)]
    return (
        "Tell the user: "
        + " ".join(lines)
        + " Search results are keyword-only and writes are paused for the affected "
        + ("group" if len(blocked) == 1 else "groups")
        + f" until this is resolved. {README_POINTER}"
    )
