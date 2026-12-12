"""Guard decisions and notices (spec Batch 3a, tests 11-12; D4 search column, D7, D8)."""

from datetime import UTC, datetime

import pytest

from src.embedding_profile import guard, profile
from src.embedding_profile.profile import (
    EmbedderIdentity,
    GroupStatus,
    MigrationProgress,
)

pytestmark = pytest.mark.unit

CONFIGURED = EmbedderIdentity("ollama", "qwen3-embedding:0.6b", 1024)
OLD = EmbedderIdentity("ollama", "nomic-embed-text", 768)


def make_status(group, state, stored=None, migration=None):
    return GroupStatus(group, state, stored, CONFIGURED, [], migration)


def make_progress(owner="srv-1", phase="reembed", lease_age=125.0, error=None):
    return MigrationProgress(
        migration_id="m1",
        target=CONFIGURED,
        phase=phase,
        owner_id=owner,
        lease_age_seconds=lease_age,
        entities_done=1,
        entities_total=3,
        facts_done=0,
        facts_total=2,
        last_error=error,
        last_error_at=datetime.now(UTC) if error else None,
    )


class FakeStore:
    """Stands in for the group-status reads the guard delegates to profile.py."""

    def __init__(self, *statuses):
        self.statuses = {s.group_id: s for s in statuses}
        self.get_calls: list[str] = []
        self.list_calls = 0

    async def get_group_status(self, driver, group_id, configured, **kwargs):
        self.get_calls.append(group_id)
        return self.statuses[group_id]

    async def list_group_statuses(self, driver, configured, **kwargs):
        self.list_calls += 1
        return list(self.statuses.values())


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
@pytest.mark.parametrize("state", ["migrating", "stalled"])
async def test_migrating_and_stalled_without_progress_details_still_give_a_usable_notice(
    store, state
):
    store(make_status(f"g-{state}", state, OLD, None))

    decision = await guard.check_groups([f"g-{state}"])

    assert (decision.allow_write, decision.vector_search) == (False, False)
    assert decision.notice is not None
    assert decision.notice.startswith("Tell the user:")
    assert f"g-{state}" in decision.notice
    assert f"migrate --group g-{state}" in decision.notice
    assert "abort" in decision.notice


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
