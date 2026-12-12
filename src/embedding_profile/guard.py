"""Tool-facing guard: decides write permission and search mode per group (spec D4, D7, D8)."""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

from src.embedding_profile.profile import (
    EmbedderIdentity,
    GroupStatus,
    get_group_status,
    list_group_statuses,
)

logger = logging.getLogger(__name__)

README_POINTER = "In Docker, run the command through `docker compose exec`; see the README section Embedding migration."
CLEAN_STATES = ("new", "match")


class GuardDecision(NamedTuple):
    allow_write: bool
    vector_search: bool
    notice: str | None


@dataclass
class _Context:
    driver: Any
    configured: EmbedderIdentity
    clock: Callable[[], float]
    ttl: float
    statuses: dict[str, tuple[float, GroupStatus]] = field(default_factory=dict)
    listing: tuple[float, list[GroupStatus]] | None = None


_context: _Context | None = None


def configure(
    driver: Any,
    configured: EmbedderIdentity,
    *,
    clock: Callable[[], float] = time.monotonic,
    ttl: float = 30.0,
) -> None:
    """Set the database and the configured embedder; drops any cached state.

    The cache TTL is measured with a monotonic application clock. The Neo4j-clock rule (N2)
    covers lease and stall decisions only, not this cache.
    """
    global _context
    _context = _Context(driver, configured, clock, ttl)


def reset() -> None:
    """Forget the configuration and the cache (test and shutdown hook)."""
    global _context
    _context = None


def invalidate(group_id: str | None = None) -> None:
    """Drop cached state for one group (and the all-groups listing that contains it), or all."""
    if _context is None:
        return
    if group_id is None:
        _context.statuses.clear()
    else:
        _context.statuses.pop(group_id, None)
    _context.listing = None


def _require_context() -> _Context:
    if _context is None:
        raise RuntimeError(
            "embedding guard not configured: call guard.configure() at startup"
        )
    return _context


def _fresh(ctx: _Context, stamped: float) -> bool:
    return ctx.clock() - stamped < ctx.ttl


async def _status(ctx: _Context, group_id: str) -> GroupStatus:
    cached = ctx.statuses.get(group_id)
    if cached and _fresh(ctx, cached[0]):
        return cached[1]
    # Stamped before the read so the entry never outlives D10.7's bound.
    stamp = ctx.clock()
    status = await get_group_status(ctx.driver, group_id, ctx.configured)
    ctx.statuses[group_id] = (stamp, status)
    return status


async def _listing(ctx: _Context) -> list[GroupStatus]:
    if ctx.listing and _fresh(ctx, ctx.listing[0]):
        return ctx.listing[1]
    stamp = ctx.clock()
    statuses = await list_group_statuses(ctx.driver, ctx.configured)
    ctx.listing = (stamp, statuses)
    return statuses


async def check_groups(group_ids: list[str] | None) -> GuardDecision:
    ctx = _require_context()
    wanted = [g for g in (group_ids or []) if g]
    statuses: list[GroupStatus] = []
    unknown: list[str] = []
    try:
        if wanted:
            for group in wanted:
                try:
                    statuses.append(await _status(ctx, group))
                except Exception as exc:  # E11: a failed read is never cached
                    _warn_unreadable(group, exc)
                    unknown.append(group)
        else:
            statuses = await _listing(ctx)
    except Exception as exc:  # E11 for the all-groups listing
        _warn_unreadable("all groups", exc)
        unknown = ["*"]
    blocked = [s for s in statuses if s.state not in CLEAN_STATES]
    if not blocked and not unknown:
        return GuardDecision(allow_write=True, vector_search=True, notice=None)
    return GuardDecision(
        allow_write=False, vector_search=False, notice=notice_for(blocked, unknown)
    )


def _warn_unreadable(target: str, exc: Exception) -> None:
    logger.warning(
        "embedding guard could not read the state of %s, treating it as unverified: %s: %s",
        target,
        type(exc).__name__,
        exc,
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
    stored = f" (embedded with {status.stored})" if status.stored else ""
    destination = progress.target if progress else "the configured embedder"
    configured_sentence = f" The configured embedder is {configured}."
    if status.state == "migrating":
        owner = f" by {progress.owner_id}" if progress else ""
        return (
            f"group {group}{stored} is being migrated to {destination}{owner}.{configured_sentence}"
            f" Wait for it to finish; `graphiti-memory-embeddings status --group {group}` shows "
            "progress. If the owner died, the group shows as stalled: rerun "
            f"`graphiti-memory-embeddings migrate --group {group} --yes` to resume, or "
            f"`graphiti-memory-embeddings abort --group {group} --yes`."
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
        f"the migration of group {group}{stored} to {destination} has stalled.{details}"
        f"{configured_sentence} Rerun "
        f"`graphiti-memory-embeddings migrate --group {group} --yes` to resume, or "
        f"`graphiti-memory-embeddings abort --group {group} --yes` to cancel it."
    )


def _describe_unreadable(groups: list[str]) -> str:
    if groups == ["*"]:
        return "the embedder state of the groups could not be read, so it is unknown."
    return f"the embedder state of group {', '.join(groups)} could not be read, so it is unknown."


def notice_for(blocked: list[GroupStatus], unknown: list[str] | None = None) -> str:
    unknown = unknown or []
    texts = [_describe(s) for s in blocked]
    if unknown:
        texts.append(_describe_unreadable(unknown))
    lines = [text[0].upper() + text[1:] for text in texts]
    affected = len(blocked) + len(unknown)
    return (
        "Tell the user: "
        + " ".join(lines)
        + " Search results are keyword-only and writes are paused for the affected "
        + ("group" if affected == 1 else "groups")
        + f" until this is resolved. {README_POINTER}"
    )
