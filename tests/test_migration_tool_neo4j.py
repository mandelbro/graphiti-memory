"""The migrate_embeddings tool: plan, consent through elicitation, queueing (spec D12, Revision 16).

Covers tests 36a, 37a-d and the Revision 16 rulings: state checks run first (in migrate's own
order), then E6, then the dialog; consent is strict; run-time refusals are recorded and logged.
"""

import logging
from datetime import datetime
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from src.embedding_profile import guard
from src.embedding_profile.leases import (
    CommunityNodesPresent,
    MigrationBusy,
    SwapInProgress,
)
from src.embedding_profile.profile import get_group_status
from src.models import ErrorResponse, MigrationPlanResponse, SuccessResponse
from src.tools import migration_tools
from src.tools.migration_tools import (
    SERVER_INSTANCE_ID,
    ConfirmMigration,
    migrate_embeddings,
)
from tests.d4_helpers import TARGET_C, seed_state
from tests.embedding_fakes import CONFIGURED, OLD
from tests.migration_tool_helpers import (
    accept_with_invalid_content,
    accept_without_content,
    accepted,
    cancelled,
    declined,
    drain,
    fast_migrate,
    install_tool,
    make_ctx,
    queued,
    teardown_tool,
    text_of,
)

pytestmark = pytest.mark.integration

REVERT = (
    "Rewrites every vector in group {g}. To revert, migrate back with the old embedder."
)


@pytest.fixture
async def tool(neo4j_driver, fake_b, monkeypatch):
    client = install_tool(neo4j_driver, fake_b, monkeypatch)
    yield client
    await teardown_tool()


@pytest.fixture
def migrate_calls(monkeypatch):
    calls: list = []
    monkeypatch.setattr(migration_tools, "migrate", fast_migrate(calls))
    return calls


@pytest.fixture
async def mismatch(neo4j_driver, group_id, fake_a, fake_b, tool):
    """A group embedded by the old model: 3 entities and 2 facts to rewrite."""
    await seed_state(neo4j_driver, group_id, "mismatch", fake_a, fake_b)
    return group_id


async def add_communities(driver, group):
    await driver.execute_query(
        "CREATE (:Community {uuid: $u, group_id: $g, name: 'c', summary: ''})",
        params={"u": group + "-c", "g": group},
    )


async def test_confirm_false_returns_the_plan_and_never_elicits_or_migrates(
    mismatch, fake_b, migrate_calls
):
    ctx = make_ctx()

    result = await migrate_embeddings(mismatch, ctx=ctx)

    assert result == MigrationPlanResponse(
        group_id=mismatch,
        source=str(OLD),
        target=str(CONFIGURED),
        entities=3,
        facts=2,
        estimated_seconds=None,
    )
    assert str(OLD) == "nomic-embed-text@768"
    assert str(CONFIGURED) == "qwen3-embedding:0.6b@1024"
    ctx.elicit.assert_not_awaited()
    assert queued(mismatch) == 0
    assert migrate_calls == []
    assert fake_b.calls == []  # the plan without an estimate embeds nothing


async def test_accepting_runs_one_migration_through_the_worker_as_this_server(
    neo4j_driver, mismatch, fake_b, tool, migrate_calls
):
    ctx = make_ctx(answer=accepted(True))

    result = await migrate_embeddings(mismatch, confirm=True, ctx=ctx)

    assert isinstance(result, SuccessResponse)
    assert "started" in result.message.lower()
    await drain(mismatch)  # a worker-less tool would time out here
    assert len(migrate_calls) == 1
    (call,) = migrate_calls
    assert call.group == mismatch
    assert call.target == CONFIGURED
    assert call.embedder is tool.embedder
    assert call.kwargs["owner_id"] == SERVER_INSTANCE_ID
    assert (await get_group_status(neo4j_driver, mismatch, CONFIGURED)).state == "match"


async def test_every_run_from_one_process_uses_the_same_owner_id(mismatch, monkeypatch):
    spy = AsyncMock()
    monkeypatch.setattr(migration_tools, "migrate", spy)

    for _ in range(2):
        ctx = make_ctx(answer=accepted(True))
        await migrate_embeddings(mismatch, confirm=True, ctx=ctx)
    await drain(mismatch)

    assert spy.await_count == 2
    owners = {call.kwargs["owner_id"] for call in spy.await_args_list}
    assert owners == {SERVER_INSTANCE_ID}
    assert len(SERVER_INSTANCE_ID) == 32  # a uuid4 hex, generated once per process


@pytest.mark.parametrize(
    "answer",
    [declined(), cancelled(), accepted(False)],
    ids=["decline", "cancel", "proceed false"],
)
async def test_anything_but_an_explicit_yes_enqueues_nothing(
    mismatch, migrate_calls, answer
):
    ctx = make_ctx(answer=answer)

    result = await migrate_embeddings(mismatch, confirm=True, ctx=ctx)

    assert not isinstance(result, MigrationPlanResponse)
    assert "not started" in text_of(result).lower()
    assert queued(mismatch) == 0
    assert migrate_calls == []


@pytest.mark.parametrize(
    "error",
    [accept_without_content(), accept_with_invalid_content()],
    ids=["accept without content", "accept with invalid content"],
)
async def test_a_broken_accept_is_an_error_and_enqueues_nothing(
    mismatch, migrate_calls, error
):
    ctx = make_ctx(error=error)

    result = await migrate_embeddings(mismatch, confirm=True, ctx=ctx)

    assert isinstance(result, ErrorResponse)
    assert "the confirmation was unusable" in result.error
    assert "read" not in result.error.lower()
    assert queued(mismatch) == 0
    assert migrate_calls == []


@pytest.mark.parametrize("value", ["yes", "true", 1, 0, None])
def test_only_a_json_true_counts_as_consent(value):
    with pytest.raises(ValidationError):
        ConfirmMigration.model_validate({"proceed": value})
    with pytest.raises(ValidationError):
        ConfirmMigration.model_validate({})
    assert ConfirmMigration.model_validate({"proceed": True}).proceed is True


async def test_a_client_without_elicitation_gets_the_cli_command(
    mismatch, migrate_calls
):
    ctx = make_ctx(elicitation=False)

    result = await migrate_embeddings(mismatch, confirm=True, ctx=ctx)

    assert isinstance(result, ErrorResponse)
    assert (
        f"graphiti-memory-embeddings migrate --group {mismatch} --yes" in result.error
    )
    ctx.elicit.assert_not_awaited()
    assert queued(mismatch) == 0
    assert migrate_calls == []


async def test_the_dialog_shows_the_plan_and_the_revert_advice(mismatch):
    ctx = make_ctx(answer=declined())

    await migrate_embeddings(mismatch, confirm=True, ctx=ctx)

    ctx.elicit.assert_awaited_once()
    message = ctx.elicit.await_args.kwargs["message"]
    assert ctx.elicit.await_args.kwargs["schema"] is ConfirmMigration
    assert "qwen3-embedding:0.6b@1024" in message
    assert "3 entities" in message
    assert "2 facts" in message
    assert REVERT.format(g=mismatch) in message


# migrate's own order is E9, E15, then E2 (a live migration only); the tool tells the user the first one that applies
# (Revision 16), whatever the client can do. Each fixture below also lacks elicitation (E6).
REFUSALS = [
    ("match", False, "nothing to migrate"),
    ("new", False, "nothing to migrate"),
    ("migrating", False, "is being migrated"),
    ("mismatch", True, "community"),
    ("migrating", True, "community"),
    ("match", True, "nothing to migrate"),
]


@pytest.mark.parametrize(
    ("state", "communities", "expected"),
    REFUSALS,
    ids=[f"{s}{'+communities' if c else ''}" for s, c, _ in REFUSALS],
)
async def test_state_refusals_come_before_the_capability_check_and_the_dialog(
    neo4j_driver,
    group_id,
    fake_a,
    fake_b,
    tool,
    migrate_calls,
    state,
    communities,
    expected,
):
    await seed_state(neo4j_driver, group_id, state, fake_a, fake_b)
    if communities:
        await add_communities(neo4j_driver, group_id)
    ctx = make_ctx(elicitation=False)

    result = await migrate_embeddings(group_id, confirm=True, ctx=ctx)

    assert not isinstance(result, MigrationPlanResponse)
    assert expected in text_of(result).lower()
    ctx.elicit.assert_not_awaited()
    assert queued(group_id) == 0
    assert migrate_calls == []


@pytest.mark.parametrize("confirm", [False, True])
@pytest.mark.parametrize("blank", ["", "   "], ids=["empty", "whitespace"])
async def test_a_blank_group_id_is_refused(tool, migrate_calls, blank, confirm):
    ctx = make_ctx(answer=accepted(True))

    result = await migrate_embeddings(blank, confirm=confirm, ctx=ctx)

    assert isinstance(result, ErrorResponse)
    ctx.elicit.assert_not_awaited()
    assert queued(blank) == 0
    assert migrate_calls == []


async def test_a_server_that_is_not_ready_refuses(neo4j_driver, fake_b, monkeypatch):
    install_tool(neo4j_driver, fake_b, monkeypatch)
    monkeypatch.setattr(
        migration_tools,
        "initialization_manager",
        Mock(
            is_ready=False,
            get_not_ready_response=Mock(return_value={"error": "still starting"}),
        ),
    )
    ctx = make_ctx(answer=accepted(True))
    try:
        result = await migrate_embeddings("any-group", confirm=True, ctx=ctx)
    finally:
        await teardown_tool()

    assert isinstance(result, ErrorResponse)
    assert result.error == "still starting"
    ctx.elicit.assert_not_awaited()


RUN_TIME = [
    (MigrationBusy("another process holds the lease"), "E2"),
    (SwapInProgress("a swap is in progress"), "E13"),
    (CommunityNodesPresent("2 Community node(s) appeared"), "E15"),
]


@pytest.mark.parametrize(
    ("refusal", "code"), RUN_TIME, ids=[code for _, code in RUN_TIME]
)
async def test_a_refusal_inside_the_queued_run_is_logged_once_and_recorded(
    mismatch, monkeypatch, caplog, refusal, code
):
    async def refuse(*args, **kwargs):
        raise refusal

    monkeypatch.setattr(migration_tools, "migrate", refuse)
    ctx = make_ctx(answer=accepted(True))

    with caplog.at_level(logging.INFO):
        started = await migrate_embeddings(mismatch, confirm=True, ctx=ctx)
        await drain(mismatch)

    assert isinstance(started, SuccessResponse)
    entry = migration_tools.tool_runs[mismatch]
    assert set(entry) == {"code", "message", "at"}
    assert entry["code"] == code
    assert str(refusal) in entry["message"]
    datetime.fromisoformat(entry["at"])
    errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(errors) == 1
    assert code in errors[0].getMessage()
    assert mismatch in errors[0].getMessage()


async def test_a_failing_embedder_is_left_to_the_profile_not_the_tool_map(
    neo4j_driver, mismatch, fake_b, migrate_calls
):
    fake_b.fail_on_call = 1
    ctx = make_ctx(answer=accepted(True))

    await migrate_embeddings(mismatch, confirm=True, ctx=ctx)
    await drain(mismatch)

    status = await get_group_status(neo4j_driver, mismatch, CONFIGURED)
    assert status.state == "stalled"
    assert status.migration is not None and status.migration.last_error
    assert (
        mismatch not in migration_tools.tool_runs
    )  # E3 lives in the profile (test 38)


STALLED = [
    ("stalled", False, "resume", "restart"),
    ("stalled_swap", False, "resume", "restart"),
    ("stalled", True, "restart", "resume"),
]


@pytest.mark.parametrize(
    ("state", "retarget", "wording", "other"),
    STALLED,
    ids=["reembed same target", "swap same target", "reembed other target"],
)
async def test_a_stalled_group_reaches_the_dialog_and_the_dialog_says_resume_or_restart(
    neo4j_driver, group_id, fake_a, fake_b, tool, state, retarget, wording, other
):
    await seed_state(neo4j_driver, group_id, state, fake_a, fake_b)
    if retarget:
        guard.configure(neo4j_driver, TARGET_C)
        guard.invalidate()
    ctx = make_ctx(answer=declined())

    await migrate_embeddings(group_id, confirm=True, ctx=ctx)

    ctx.elicit.assert_awaited_once()
    message = ctx.elicit.await_args.kwargs["message"].lower()
    assert wording in message
    assert other not in message


async def test_an_unverified_group_reaches_the_dialog(
    neo4j_driver, group_id, fake_a, fake_b, tool, migrate_calls
):
    await seed_state(neo4j_driver, group_id, "unverified", fake_a, fake_b)
    ctx = make_ctx(answer=declined())

    await migrate_embeddings(group_id, confirm=True, ctx=ctx)

    ctx.elicit.assert_awaited_once()
    assert queued(group_id) == 0
    assert migrate_calls == []


async def test_a_retarget_during_a_stalled_swap_is_refused_before_the_dialog(
    neo4j_driver, group_id, fake_a, fake_b, tool, migrate_calls
):
    await seed_state(neo4j_driver, group_id, "stalled_swap", fake_a, fake_b)
    guard.configure(neo4j_driver, TARGET_C)
    guard.invalidate()
    ctx = make_ctx(elicitation=False)

    result = await migrate_embeddings(group_id, confirm=True, ctx=ctx)

    assert not isinstance(result, MigrationPlanResponse)
    assert "swapping" in text_of(result).lower()
    ctx.elicit.assert_not_awaited()
    assert queued(group_id) == 0
    assert migrate_calls == []


async def test_a_new_accepted_run_clears_the_groups_earlier_refusal_when_it_is_enqueued(
    mismatch, monkeypatch
):
    async def refuse(*args, **kwargs):
        raise MigrationBusy("another process holds the lease")

    monkeypatch.setattr(migration_tools, "migrate", refuse)
    await migrate_embeddings(
        mismatch, confirm=True, ctx=make_ctx(answer=accepted(True))
    )
    await drain(mismatch)
    assert mismatch in migration_tools.tool_runs

    monkeypatch.setattr(migration_tools, "migrate", AsyncMock(return_value=None))
    started = await migrate_embeddings(
        mismatch, confirm=True, ctx=make_ctx(answer=accepted(True))
    )

    assert isinstance(started, SuccessResponse)
    assert (
        mismatch not in migration_tools.tool_runs
    )  # cleared at enqueue, not at completion
    await drain(mismatch)
    assert mismatch not in migration_tools.tool_runs  # a successful run leaves none


@pytest.mark.parametrize("confirm", [False, True])
async def test_a_plan_that_fails_to_read_gives_one_error_whether_or_not_it_confirms(
    mismatch, migrate_calls, monkeypatch, caplog, confirm
):
    monkeypatch.setattr(
        migration_tools, "plan", AsyncMock(side_effect=RuntimeError("neo4j went away"))
    )

    with caplog.at_level(logging.ERROR):
        result = await migrate_embeddings(
            mismatch, confirm=confirm, ctx=make_ctx(answer=accepted(True))
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == (
        f"Could not read the state of group {mismatch}: neo4j went away"
    )
    assert "could not read the embedder state" in caplog.text
    assert queued(mismatch) == 0
    assert migrate_calls == []


async def test_a_stalled_swap_with_no_recorded_target_is_refused_like_acquire_does(
    neo4j_driver, group_id, fake_a, fake_b, tool, migrate_calls
):
    await seed_state(neo4j_driver, group_id, "stalled_swap", fake_a, fake_b)
    await neo4j_driver.execute_query(
        "MATCH (p:EmbeddingProfile {group_id: $g}) "
        "REMOVE p.target_provider, p.target_model, p.target_dimension",
        params={"g": group_id},
    )
    ctx = make_ctx()

    result = await migrate_embeddings(group_id, confirm=True, ctx=ctx)

    assert isinstance(result, ErrorResponse)
    assert "swapping" in result.error
    ctx.elicit.assert_not_awaited()
    assert migrate_calls == []
