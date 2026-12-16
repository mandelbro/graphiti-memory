"""Guard cache and failure handling (spec Batch 3b, tests 13-14; D8, E11)."""

import logging

import pytest

from src.embedding_profile import guard
from tests.embedding_fakes import CONFIGURED, FakeClock, FakeStore, make_status

pytestmark = pytest.mark.unit

GUARD_LOGGER = "src.embedding_profile.guard"


@pytest.fixture(autouse=True)
def clean_guard_cache():
    guard.reset()
    yield
    guard.reset()


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def store(monkeypatch, clock):
    def install(*statuses):
        fake = FakeStore(*statuses)
        monkeypatch.setattr(
            guard, "get_group_status", fake.get_group_status, raising=False
        )
        monkeypatch.setattr(
            guard, "list_group_statuses", fake.list_group_statuses, raising=False
        )
        guard.configure(object(), CONFIGURED, clock=clock, ttl=30.0)
        return fake

    return install


def clean(group):
    return make_status(group, "match", CONFIGURED)


# Test 14
async def test_two_calls_within_30_seconds_make_one_round_trip(store, clock):
    fake = store(clean("a"))

    await guard.check_groups(["a"])
    clock.advance(29)
    await guard.check_groups(["a"])

    assert fake.get_calls == ["a"]


async def test_the_cache_expires_after_30_seconds(store, clock):
    fake = store(clean("a"))

    await guard.check_groups(["a"])
    clock.advance(31)
    await guard.check_groups(["a"])

    assert fake.get_calls == ["a", "a"]


async def test_expiry_is_per_group(store, clock):
    fake = store(clean("a"), clean("b"))
    await guard.check_groups(["a"])
    clock.advance(20)
    await guard.check_groups(["b"])
    clock.advance(11)  # a is 31 s old, b is 11 s old

    await guard.check_groups(["a", "b"])

    assert fake.get_calls == ["a", "b", "a"]


async def test_a_state_change_is_invisible_until_the_cache_is_invalidated(store):
    fake = store(clean("a"))
    first = await guard.check_groups(["a"])
    fake.statuses["a"] = make_status("a", "unverified")

    cached = await guard.check_groups(["a"])
    guard.invalidate("a")
    fresh = await guard.check_groups(["a"])

    assert first.vector_search and cached.vector_search
    assert not fresh.vector_search and fake.get_calls == ["a", "a"]


async def test_invalidating_one_group_leaves_the_others_cached(store):
    fake = store(clean("a"), clean("b"))
    await guard.check_groups(["a", "b"])

    guard.invalidate("a")
    await guard.check_groups(["a", "b"])

    assert fake.get_calls == ["a", "b", "a"]


async def test_invalidate_without_a_group_clears_everything(store):
    fake = store(clean("a"), clean("b"))
    await guard.check_groups(["a", "b"])

    guard.invalidate()
    await guard.check_groups(["a", "b"])

    assert sorted(fake.get_calls) == ["a", "a", "b", "b"]


async def test_the_all_groups_listing_is_cached_too(store, clock):
    fake = store(clean("a"))

    await guard.check_groups(None)
    await guard.check_groups([])
    await guard.check_groups([""])
    clock.advance(31)
    await guard.check_groups(None)

    assert fake.list_calls == 2


async def test_invalidating_a_group_also_drops_the_cached_listing_that_contains_it(
    store,
):
    fake = store(clean("a"))
    await guard.check_groups(None)

    guard.invalidate("a")
    await guard.check_groups(None)

    assert fake.list_calls == 2


async def test_reconfiguring_the_guard_drops_the_cache(store, clock):
    fake = store(clean("a"))
    await guard.check_groups(["a"])

    # Same unadvanced clock, so only dropping the cache can explain a second read.
    guard.configure(object(), CONFIGURED, clock=clock, ttl=30.0)
    await guard.check_groups(["a"])

    assert fake.get_calls == ["a", "a"]


# D10.7 relies on this: a read that started before a migration's acquire must expire within
# 30 s of the acquire, however long the read itself took.
async def test_an_entry_expires_30_seconds_after_its_read_started_not_after_it_finished(
    store, clock
):
    fake = store(clean("a"))
    fake.on_read = lambda: clock.advance(10)  # the read takes 10 s

    await guard.check_groups(["a"])  # starts at t0, returns at t0 + 10
    clock.advance(21)  # t0 + 31
    await guard.check_groups(["a"])

    assert fake.get_calls == ["a", "a"]


async def test_the_listing_expires_30_seconds_after_its_read_started(store, clock):
    fake = store(clean("a"))
    fake.on_read = lambda: clock.advance(10)

    await guard.check_groups(None)
    clock.advance(21)
    await guard.check_groups(None)

    assert fake.list_calls == 2


# Test 13 (E11)
@pytest.mark.parametrize("scope", [["flaky"], None], ids=["explicit", "all-groups"])
async def test_a_failing_guard_query_refuses_writes_and_vector_search_with_a_notice(
    store, caplog, scope
):
    fake = store(clean("flaky"))
    fake.fail_with = RuntimeError("neo4j down")

    with caplog.at_level(logging.WARNING, logger=GUARD_LOGGER):
        decision = await guard.check_groups(scope)

    assert (decision.allow_write, decision.vector_search) == (False, False)
    assert decision.notice is not None
    assert decision.notice.startswith("Tell the user:")
    assert "unknown" in decision.notice
    assert "keyword" in decision.notice and "writes" in decision.notice
    if scope:
        assert "flaky" in decision.notice
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert any("neo4j down" in r.getMessage() for r in warnings)


async def test_a_failing_group_makes_the_whole_call_fall_back_and_only_it_is_named(
    store, monkeypatch
):
    fake = store(clean("fine"), clean("flaky"))

    async def flaky_only(driver, group_id, configured, **kwargs):
        fake.get_calls.append(group_id)
        if group_id == "flaky":
            raise RuntimeError("timeout")
        return fake.statuses[group_id]

    monkeypatch.setattr(guard, "get_group_status", flaky_only)

    decision = await guard.check_groups(["fine", "flaky"])

    assert (decision.allow_write, decision.vector_search) == (False, False)
    assert decision.notice is not None
    assert "flaky" in decision.notice and "fine" not in decision.notice


async def test_failures_are_not_cached_so_the_guard_recovers_on_the_next_call(store):
    fake = store(clean("a"))
    fake.fail_with = RuntimeError("blip")
    failed = await guard.check_groups(["a"])

    fake.fail_with = None
    recovered = await guard.check_groups(["a"])

    assert failed.vector_search is False
    assert recovered == guard.GuardDecision(
        allow_write=True, vector_search=True, notice=None
    )
    assert fake.get_calls == ["a", "a"]


async def test_not_configured_is_still_an_error_and_not_an_e11_fallback():
    with pytest.raises(RuntimeError, match="not configured"):
        await guard.check_groups(["a"])
