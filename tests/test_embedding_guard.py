"""Guard decisions and notices (spec Batch 3a, tests 11-12; D4 search column, D7, D8)."""

import pytest

from src.embedding_profile import guard, profile
from src.embedding_profile.profile import EmbedderIdentity
from tests.embedding_fakes import (
    CONFIGURED,
    OLD,
    FakeStore,
    make_progress,
    make_status,
)

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def clean_guard_cache():
    # The cache is module-level by design (D8); never let state leak between tests.
    guard.invalidate()
    yield
    guard.invalidate()


@pytest.fixture
def store(monkeypatch):
    def install(*statuses):
        fake = FakeStore(*statuses)
        monkeypatch.setattr(
            guard, "get_group_status", fake.get_group_status, raising=False
        )
        monkeypatch.setattr(
            guard, "list_group_statuses", fake.list_group_statuses, raising=False
        )
        guard.configure(object(), CONFIGURED)
        return fake

    return install


async def test_all_new_or_match_groups_allow_writes_and_vector_search(store):
    store(make_status("a", "new"), make_status("b", "match", CONFIGURED))

    decision = await guard.check_groups(["a", "b"])

    assert decision == guard.GuardDecision(
        allow_write=True, vector_search=True, notice=None
    )


# Test 12
async def test_one_unverified_group_falls_back_and_the_notice_lists_only_that_group(
    store,
):
    store(
        make_status("good-group", "match", CONFIGURED),
        make_status("legacy-group", "unverified"),
    )

    decision = await guard.check_groups(["good-group", "legacy-group"])

    assert (decision.allow_write, decision.vector_search) == (False, False)
    assert decision.notice is not None
    assert "legacy-group" in decision.notice
    assert "good-group" not in decision.notice


NON_MATCH_STATES = ["unverified", "mismatch", "migrating", "stalled"]


def non_match_status(state):
    stored = None if state == "unverified" else OLD
    migration = make_progress() if state in ("migrating", "stalled") else None
    return make_status(f"g-{state}", state, stored, migration)


async def test_every_non_match_state_falls_back_and_names_its_group(store):
    store(*(non_match_status(state) for state in NON_MATCH_STATES))

    for state in NON_MATCH_STATES:
        decision = await guard.check_groups([f"g-{state}"])
        assert (decision.allow_write, decision.vector_search) == (False, False), state
        assert decision.notice is not None and f"g-{state}" in decision.notice


@pytest.mark.parametrize("state", NON_MATCH_STATES)
async def test_every_notice_names_the_configured_embedder_and_says_keyword_only_writes_paused(
    store, state
):
    store(non_match_status(state))

    decision = await guard.check_groups([f"g-{state}"])

    assert decision.notice is not None
    assert decision.notice.startswith("Tell the user:")
    assert "qwen3-embedding:0.6b@1024" in decision.notice
    assert "keyword" in decision.notice
    assert "writes" in decision.notice


# Until Batch 5 fills in GroupStatus.migration, production reaches the guard with None.
async def test_stalled_without_progress_details_still_offers_resume_and_abort(store):
    store(make_status("g-stalled", "stalled", OLD, None))

    decision = await guard.check_groups(["g-stalled"])

    assert (decision.allow_write, decision.vector_search) == (False, False)
    assert decision.notice is not None
    assert decision.notice.startswith("Tell the user:")
    assert "g-stalled" in decision.notice
    assert "migrate --group g-stalled" in decision.notice
    assert "abort" in decision.notice


# Revision 8 / test 19a: a live migration offers neither resume nor abort (D4 gives both E2).
async def test_a_live_migrating_notice_says_wait_and_offers_no_resume_or_abort(store):
    store(make_status("g-live", "migrating", OLD, None))

    decision = await guard.check_groups(["g-live"])

    notice = decision.notice
    assert notice is not None and notice.startswith("Tell the user:")
    assert "g-live" in notice
    assert "status --group g-live" in notice
    assert "abort" not in notice and "to resume" not in notice
    assert "migrate --group" not in notice


# Test 11, expansion rule of D8
@pytest.mark.parametrize("scope", [None, [], [""]], ids=["none", "empty", "blank"])
async def test_no_group_scope_checks_every_group(store, scope):
    fake = store(
        make_status("fine", "match", CONFIGURED), make_status("legacy", "unverified")
    )

    decision = await guard.check_groups(scope)

    assert fake.list_calls == 1 and fake.get_calls == []
    assert decision.vector_search is False
    assert decision.notice is not None and "legacy" in decision.notice


async def test_explicit_groups_are_checked_one_by_one_without_listing(store):
    fake = store(
        make_status("a", "match", CONFIGURED), make_status("b", "match", CONFIGURED)
    )

    await guard.check_groups(["a", "b"])

    assert sorted(fake.get_calls) == ["a", "b"] and fake.list_calls == 0


# D7 notice content
async def notice_for(store, status):
    store(status)
    decision = await guard.check_groups([status.group_id])
    assert decision.notice is not None
    return decision.notice


async def test_unverified_notice_offers_stamp_and_migrate(store):
    notice = await notice_for(store, make_status("legacy", "unverified"))

    assert notice.startswith("Tell the user:")
    assert "legacy" in notice and "no embedder profile" in notice
    assert "qwen3-embedding:0.6b@1024" in notice
    assert "keyword" in notice and "writes" in notice
    assert "graphiti-memory-embeddings stamp --group legacy --from-config" in notice
    assert "graphiti-memory-embeddings migrate --group legacy" in notice
    assert "Embedding migration" in notice  # the README section for the Docker form


async def test_mismatch_notice_names_both_identities_and_migrate(store):
    notice = await notice_for(store, make_status("old", "mismatch", OLD))

    assert notice.startswith("Tell the user:")
    assert "nomic-embed-text@768" in notice and "qwen3-embedding:0.6b@1024" in notice
    assert "graphiti-memory-embeddings migrate --group old" in notice
    assert "no embedder profile" not in notice


async def test_stalled_notice_adds_owner_lease_age_error_and_resume_or_abort(store):
    progress = make_progress(owner="srv-9", lease_age=125.0, error="embedder timed out")
    notice = await notice_for(store, make_status("stuck", "stalled", OLD, progress))

    assert notice.startswith("Tell the user:")
    assert "srv-9" in notice and "embedder timed out" in notice
    assert "125" in notice
    assert "migrate --group stuck" in notice and "abort" in notice


async def test_migrating_notice_names_the_owner_and_asks_to_wait(store):
    notice = await notice_for(
        store, make_status("busy", "migrating", OLD, make_progress(owner="srv-2"))
    )

    assert notice.startswith("Tell the user:")
    assert "srv-2" in notice and "migrat" in notice


def test_guard_reads_profile_state_only_through_profile_functions():
    assert guard.get_group_status is profile.get_group_status
    assert guard.list_group_statuses is profile.list_group_statuses


# N2: misconfiguration is a startup bug, so it must fail loudly rather than fail open (E11 is for
# a guard query that fails, not for a guard that was never given a database).
async def test_check_groups_before_configure_raises_instead_of_allowing_everything():
    guard.reset()

    with pytest.raises(RuntimeError, match="not configured"):
        await guard.check_groups(["any-group"])


async def test_configuring_the_guard_after_a_reset_makes_it_usable_again(store):
    guard.reset()
    store(make_status("a", "match", CONFIGURED))  # configures the guard again

    assert (await guard.check_groups(["a"])).vector_search is True


# D7 (Zod 3a concerns): the stored identity is named in every state, and a migration's
# destination is its own target, which differs from the configured embedder after a retarget.
@pytest.mark.parametrize("state", ["migrating", "stalled"])
async def test_migration_notices_name_the_stored_identity(store, state):
    notice = await notice_for(
        store, make_status(f"g-{state}", state, OLD, make_progress())
    )

    assert str(OLD) in notice


@pytest.mark.parametrize("state", ["migrating", "stalled"])
async def test_migration_notices_name_the_migration_target_not_just_the_configured_embedder(
    store, state
):
    elsewhere = EmbedderIdentity("ollama", "mid-migration-model", 512)
    status = make_status(f"g-{state}", state, OLD, make_progress(target=elsewhere))

    notice = await notice_for(store, status)

    assert str(elsewhere) in notice
    assert str(OLD) in notice
    assert str(CONFIGURED) in notice  # D7: the configured embedder is always named


@pytest.mark.parametrize("state", ["migrating", "stalled"])
async def test_migration_notices_without_progress_still_name_stored_and_configured(
    store, state
):
    notice = await notice_for(store, make_status(f"g-{state}", state, OLD, None))

    assert str(OLD) in notice and str(CONFIGURED) in notice
