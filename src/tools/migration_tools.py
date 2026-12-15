"""The `migrate_embeddings` MCP tool, confirmed through elicitation (spec D12, Revision 16)."""

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from mcp.server.fastmcp import Context
from mcp.types import ClientCapabilities, ElicitationCapability
from pydantic import BaseModel, ConfigDict

from src.config import GraphitiConfig
from src.embedding_profile import guard
from src.embedding_profile.leases import (
    CommunityNodesPresent,
    MigrationBusy,
    SwapInProgress,
)
from src.embedding_profile.migration import MigrationPlan, migrate, plan, precheck
from src.models import ErrorResponse, MigrationPlanResponse, SuccessResponse
from src.utils import episode_queues, process_episode_queue, queue_workers
from src.utils.initialization_state import initialization_manager

logger = logging.getLogger(__name__)

SERVER_INSTANCE_ID = uuid.uuid4().hex
tool_runs: dict[str, dict[str, str]] = {}

graphiti_client: Any = None
config: GraphitiConfig | None = None

_RUN_REFUSALS: tuple[tuple[type[Exception], str], ...] = (
    (MigrationBusy, "E2"),
    (SwapInProgress, "E13"),
    (CommunityNodesPresent, "E15"),
)


def set_globals(client: Any, configuration: GraphitiConfig) -> None:
    global graphiti_client, config
    graphiti_client = client
    config = configuration


class ConfirmMigration(BaseModel):
    model_config = ConfigDict(strict=True)

    proceed: bool


def _plan_response(found: MigrationPlan) -> MigrationPlanResponse:
    return MigrationPlanResponse(
        group_id=found.group_id,
        source=None if found.source is None else str(found.source),
        target=str(found.target),
        entities=found.entities,
        facts=found.facts,
        estimated_seconds=found.estimated_seconds,
    )


def _dialog(found: MigrationPlan, status_state: str, resumes: bool | None) -> str:
    source = "no recorded embedder" if found.source is None else str(found.source)
    lines = [
        f"Re-embed group {found.group_id} from {source} to {found.target}: "
        f"{found.entities} entities and {found.facts} facts.",
    ]
    if status_state == "stalled":
        lines.append(
            "An earlier migration stalled; this will "
            + ("resume it." if resumes else "restart it for the configured embedder.")
        )
    lines.append(
        f"Rewrites every vector in group {found.group_id}. "
        "To revert, migrate back with the old embedder."
    )
    return " ".join(lines)


def _record_refusal(group_id: str, code: str, exc: Exception) -> None:
    logger.error(
        "embedding migration of group %s refused (%s): %s", group_id, code, exc
    )
    tool_runs[group_id] = {
        "code": code,
        "message": str(exc),
        "at": datetime.now(UTC).isoformat(),
    }


def _read_failure(group_id: str, exc: Exception) -> ErrorResponse:
    logger.error("could not read the embedder state of group %s: %s", group_id, exc)
    return ErrorResponse(error=f"Could not read the state of group {group_id}: {exc}")


async def _enqueue(group_id: str, client: Any, target: Any) -> None:
    async def run() -> None:
        try:
            await migrate(
                client.driver,
                client.embedder,
                group_id,
                target,
                owner_id=SERVER_INSTANCE_ID,
            )
        except Exception as exc:
            for kind, code in _RUN_REFUSALS:
                if isinstance(exc, kind):
                    _record_refusal(group_id, code, exc)
                    return
            raise

    tool_runs.pop(group_id, None)
    if group_id not in episode_queues:
        episode_queues[group_id] = asyncio.Queue()
    await episode_queues[group_id].put(run)
    if not queue_workers.get(group_id, False):
        asyncio.create_task(process_episode_queue(group_id))


async def migrate_embeddings(
    group_id: str, confirm: bool = False, *, ctx: Context
) -> MigrationPlanResponse | SuccessResponse | ErrorResponse:
    """Re-embed one group with the configured embedder. confirm=False returns the plan only; confirm=True asks the user to approve first."""
    if not initialization_manager.is_ready:
        info = initialization_manager.get_not_ready_response()
        return ErrorResponse(error=info["error"], details=info)
    if graphiti_client is None:
        return ErrorResponse(error="Graphiti client not initialized")
    if not group_id or not group_id.strip():
        return ErrorResponse(error="group_id is required")

    client = graphiti_client
    try:
        target = guard.configured_identity()
        if not confirm:
            found = await plan(
                client.driver, client.embedder, group_id, target, estimate=False
            )
            return _plan_response(found)
        status = await precheck(client.driver, group_id, target)
        if status.state in ("match", "new"):
            return SuccessResponse(
                message=f"Group {group_id} has nothing to migrate: it already uses {target}."
            )
    except (MigrationBusy, SwapInProgress, CommunityNodesPresent) as refused:
        return ErrorResponse(error=str(refused))
    except Exception as exc:
        return _read_failure(group_id, exc)

    if not ctx.session.check_client_capability(
        ClientCapabilities(elicitation=ElicitationCapability())
    ):
        return ErrorResponse(
            error=(
                "This client cannot ask for confirmation. Run "
                f"`graphiti-memory-embeddings migrate --group {group_id} --yes` instead."
            )
        )

    progress = status.migration
    resumes = None if progress is None else progress.target.same_space(target)
    try:
        found = await plan(
            client.driver, client.embedder, group_id, target, estimate=False
        )
    except Exception as exc:
        return _read_failure(group_id, exc)
    try:
        answer = await ctx.elicit(
            message=_dialog(found, status.state, resumes), schema=ConfirmMigration
        )
    except Exception as exc:
        return ErrorResponse(
            error=f"Migration not started: the confirmation was unusable ({exc})."
        )
    if answer.action != "accept" or not answer.data.proceed:
        return SuccessResponse(message="Migration not started: it was not confirmed.")

    await _enqueue(group_id, client, target)
    return SuccessResponse(
        message=f"Migration of group {group_id} to {target} started; "
        "check get_status for progress."
    )
