"""stamp's gating, dry run, write ordering and cache refresh (spec D4, D5; tests 35, 35a)."""

import asyncio
import re
import time

import pytest

from src.embedding_profile import guard
from src.embedding_profile import stamp as stamp_module
from src.embedding_profile.acquire import acquire_migration
from src.embedding_profile.leases import MigrationBusy, writer_lease
from src.embedding_profile.profile import EmbedderIdentity
from src.embedding_profile.stamp import (
    IdentityConflict,
    SamplesMismatch,
    SizeContradiction,
)
from tests.embedding_fakes import CONFIGURED, OLD
from tests.lease_helpers import profile_count, seed_profile, seed_vector
from tests.migration_helpers import AFTER_LAPSE, LAPSE, profile_row, seed_graph
from tests.stamp_helpers import (
    OTHER_768,
    expected_stats,
    make_other_768,
    run_stamp,
    stored_vectors,
)

pytestmark = pytest.mark.integration

LEGACY = EmbedderIdentity(
    "legacy", OLD.model, OLD.dimension
)  # same space, other provider label


async def stored_by_a_as_legacy(driver, group, fake_a):
    """An active profile whose provider label differs, so a rewrite is visible."""
    await seed_profile(driver, group, LEGACY)
    await seed_graph(driver, group, fake_a)


# --- test 35: D4 gating ------------------------------------------------------------------------


async def test_stamping_a_different_identity_over_a_match_is_refused_without_force(
    neo4j_driver, group_id, fake_a
):
    await stored_by_a_as_legacy(neo4j_driver, group_id, fake_a)
    before = await profile_row(neo4j_driver, group_id)

    with pytest.raises(IdentityConflict) as refused:
        await run_stamp(
            neo4j_driver, fake_a, group_id, identity=OTHER_768, configured=OLD
        )

    assert str(LEGACY) in str(refused.value) and str(OTHER_768) in str(refused.value)
    assert await profile_row(neo4j_driver, group_id) == before


async def test_stamping_over_a_mismatch_is_refused_without_force_and_allowed_with_it(
    neo4j_driver, group_id, fake_a, fake_b
):
    await seed_profile(neo4j_driver, group_id, OLD)  # stored OLD, configured CONFIGURED
    await seed_graph(neo4j_driver, group_id, fake_a)
    before = await profile_row(neo4j_driver, group_id)

    with pytest.raises(IdentityConflict) as refused:
        await run_stamp(
            neo4j_driver, fake_b, group_id, identity=OTHER_768, configured=CONFIGURED
        )
    assert str(OLD) in str(refused.value)
    assert await profile_row(neo4j_driver, group_id) == before

    result = await run_stamp(
        neo4j_driver,
        fake_b,
        group_id,
        identity=OTHER_768,
        configured=CONFIGURED,
        force=True,
    )

    assert result.written and result.sample_check == "forced"
    assert (await profile_row(neo4j_driver, group_id))["model"] == OTHER_768.model


async def test_stamping_the_recorded_identity_again_is_idempotent(
    neo4j_driver, group_id, fake_a
):
    await stored_by_a_as_legacy(neo4j_driver, group_id, fake_a)

    result = await run_stamp(neo4j_driver, fake_a, group_id)

    assert result.written and result.sample_check == "passed"
    assert result.status.state == "match"
    assert (await profile_row(neo4j_driver, group_id))["model"] == OLD.model


MIGRATING = {"live": False, "stalled": True}


@pytest.mark.parametrize("force", [False, True], ids=["no force", "force"])
@pytest.mark.parametrize("lapsed", MIGRATING.values(), ids=MIGRATING.keys())
async def test_a_migrating_or_stalled_group_refuses_stamp_even_with_force(
    neo4j_driver, group_id, fake_a, lapsed, force
):
    await seed_profile(neo4j_driver, group_id, OLD)
    await seed_graph(neo4j_driver, group_id, fake_a)
    await acquire_migration(
        neo4j_driver,
        group_id,
        CONFIGURED,
        owner_id="m1",
        poll_interval=0.05,
        lease_seconds=LAPSE if lapsed else 120,
    )
    if lapsed:
        await asyncio.sleep(AFTER_LAPSE)
    before = await profile_row(neo4j_driver, group_id)

    with pytest.raises(MigrationBusy):
        await run_stamp(neo4j_driver, fake_a, group_id, force=force)

    assert await profile_row(neo4j_driver, group_id) == before
    assert fake_a.calls == []  # refused before any sampling


# --- refusal order: E2, E8 (unless force), E10, E5, E5b (each fixture triggers both) ----------


@pytest.mark.parametrize("lapsed", MIGRATING.values(), ids=MIGRATING.keys())
async def test_e2_is_reported_before_e8_on_a_migrating_group(
    neo4j_driver, group_id, fake_a, lapsed
):
    await seed_profile(neo4j_driver, group_id, OLD)
    await seed_graph(neo4j_driver, group_id, fake_a)
    await acquire_migration(
        neo4j_driver,
        group_id,
        CONFIGURED,
        owner_id="m1",
        poll_interval=0.05,
        lease_seconds=LAPSE if lapsed else 120,
    )
    if lapsed:
        await asyncio.sleep(AFTER_LAPSE)

    with pytest.raises(MigrationBusy):  # not IdentityConflict: OTHER_768 differs
        await run_stamp(
            neo4j_driver, fake_a, group_id, identity=OTHER_768, configured=OLD
        )


@pytest.mark.parametrize("dry_run", [False, True], ids=["raised", "dry run"])
async def test_e8_is_reported_before_e5(neo4j_driver, group_id, fake_a, dry_run):
    await stored_by_a_as_legacy(neo4j_driver, group_id, fake_a)  # 768 vectors
    wide = EmbedderIdentity("ollama", OLD.model, 1024)  # differs and contradicts 768

    if dry_run:
        result = await run_stamp(
            neo4j_driver, fake_a, group_id, identity=wide, configured=wide, dry_run=True
        )
        assert result.refusal is not None and result.refusal.startswith("E8:")
        assert result.sample_check == "not_run"
    else:
        with pytest.raises(IdentityConflict):
            await run_stamp(
                neo4j_driver, fake_a, group_id, identity=wide, configured=wide
            )
    assert fake_a.calls == []


@pytest.mark.parametrize("dry_run", [False, True], ids=["raised", "dry run"])
async def test_e8_is_reported_before_e10_and_spares_the_size_query(
    neo4j_driver, group_id, fake_a, monkeypatch, dry_run
):
    await stored_by_a_as_legacy(neo4j_driver, group_id, fake_a)
    monkeypatch.setattr(
        stamp_module,
        "_SIZES_QUERY",
        "UNWIND range(1, 300000000) AS x WITH x WHERE x % 7 = 0 RETURN count(x) AS size",
    )
    started = time.monotonic()

    if dry_run:
        result = await run_stamp(
            neo4j_driver,
            fake_a,
            group_id,
            identity=OTHER_768,
            configured=OLD,
            dry_run=True,
            size_timeout=5,
        )
        assert result.refusal is not None and result.refusal.startswith("E8:")
        assert result.sample_check == "not_run"
    else:
        with pytest.raises(IdentityConflict):  # not SizeQueryTimeout
            await run_stamp(
                neo4j_driver,
                fake_a,
                group_id,
                identity=OTHER_768,
                configured=OLD,
                size_timeout=5,
            )
    assert time.monotonic() - started < 2  # the slow query never ran


# --- F5: dry run -------------------------------------------------------------------------------


async def test_a_dry_run_reports_without_writing(neo4j_driver, group_id, fake_a):
    await seed_graph(neo4j_driver, group_id, fake_a)

    result = await run_stamp(neo4j_driver, fake_a, group_id, dry_run=True)

    assert not result.written and result.refusal is None
    assert result.sample_check == "passed" and result.samples == 5
    assert result.status.state == "unverified"  # unchanged by a dry run
    assert await profile_count(neo4j_driver, group_id) == 0


async def test_a_dry_run_leaves_an_existing_profile_byte_equal(
    neo4j_driver, group_id, fake_a
):
    await stored_by_a_as_legacy(neo4j_driver, group_id, fake_a)
    before = await profile_row(neo4j_driver, group_id)

    result = await run_stamp(neo4j_driver, fake_a, group_id, dry_run=True)

    assert result.sample_check == "passed" and not result.written
    assert await profile_row(neo4j_driver, group_id) == before  # not even writer_seq


async def test_a_dry_run_returns_the_sample_refusal_with_its_statistics(
    neo4j_driver, group_id, fake_a
):
    await seed_graph(neo4j_driver, group_id, fake_a)
    other = make_other_768()
    count, low, middle = expected_stats(
        await stored_vectors(neo4j_driver, group_id), other
    )

    result = await run_stamp(neo4j_driver, other, group_id, dry_run=True)

    assert not result.written
    assert result.samples == count
    assert result.min_cosine == pytest.approx(low)
    assert result.median_cosine == pytest.approx(middle)
    assert result.refusal is not None and result.refusal.startswith("E5b:")
    assert result.sample_check == "failed"
    assert "stored vectors were not written by" in result.refusal
    assert await profile_count(neo4j_driver, group_id) == 0


async def test_a_dry_run_returns_the_size_refusal_instead_of_raising(
    neo4j_driver, group_id, fake_a
):
    await seed_graph(
        neo4j_driver, group_id, fake_a
    )  # vectors, no profile: only E5 applies
    wrong_size = EmbedderIdentity("ollama", OLD.model, 1024)

    result = await run_stamp(
        neo4j_driver, fake_a, group_id, configured=wrong_size, dry_run=True
    )

    assert not result.written
    assert result.refusal is not None and result.refusal.startswith("E5:")
    assert re.search(r"\b768\b", result.refusal)
    assert result.sample_check == "not_run"
    assert fake_a.calls == []  # E5 comes before E5b: sampling never ran
    assert await profile_count(neo4j_driver, group_id) == 0


async def test_a_dry_run_returns_the_identity_refusal_instead_of_raising(
    neo4j_driver, group_id, fake_a
):
    await stored_by_a_as_legacy(
        neo4j_driver, group_id, fake_a
    )  # 768 matches: only E8 applies
    before = await profile_row(neo4j_driver, group_id)

    result = await run_stamp(
        neo4j_driver,
        fake_a,
        group_id,
        identity=OTHER_768,
        configured=OLD,
        dry_run=True,
    )

    assert not result.written
    assert result.refusal is not None and result.refusal.startswith("E8:")
    assert str(OTHER_768) in result.refusal
    assert result.sample_check == "not_run"
    assert await profile_row(neo4j_driver, group_id) == before


async def test_a_dry_run_returns_the_timeout_refusal_instead_of_raising(
    neo4j_driver, group_id, fake_a, monkeypatch
):
    await seed_graph(neo4j_driver, group_id, fake_a)
    monkeypatch.setattr(
        stamp_module,
        "_SIZES_QUERY",
        "UNWIND range(1, 300000000) AS x WITH x WHERE x % 7 = 0 RETURN count(x) AS size",
    )

    result = await run_stamp(
        neo4j_driver, fake_a, group_id, dry_run=True, size_timeout=0.5
    )

    assert not result.written
    assert result.refusal is not None and result.refusal.startswith("E10:")
    assert "timed out" in result.refusal
    assert result.sample_check == "not_run"
    assert await profile_count(neo4j_driver, group_id) == 0


@pytest.mark.parametrize("lapsed", [False, True], ids=["live", "stalled"])
async def test_a_dry_run_on_a_migrating_group_still_raises(
    neo4j_driver, group_id, fake_a, lapsed
):
    await seed_profile(neo4j_driver, group_id, OLD)
    await acquire_migration(
        neo4j_driver,
        group_id,
        CONFIGURED,
        owner_id="m1",
        poll_interval=0.05,
        lease_seconds=LAPSE if lapsed else 120,
    )
    if lapsed:
        await asyncio.sleep(AFTER_LAPSE)

    with pytest.raises(MigrationBusy):
        await run_stamp(neo4j_driver, fake_a, group_id, dry_run=True)


# --- test 35a: the N1 re-read, one arm per compared field ---------------------------------------


async def test_a_writer_between_validation_and_write_refuses_the_stamp(
    neo4j_driver, group_id, fake_a
):
    await stored_by_a_as_legacy(neo4j_driver, group_id, fake_a)

    async def a_write_slips_in():
        async with writer_lease(neo4j_driver, group_id, OLD, kind="add"):
            pass  # bumps writer_seq and nothing else

    with pytest.raises(MigrationBusy) as refused:
        await run_stamp(neo4j_driver, fake_a, group_id, before_write=a_write_slips_in)

    assert "group changed during stamp" in str(refused.value)
    assert (await profile_row(neo4j_driver, group_id))["provider"] == "legacy"


async def test_a_status_change_between_validation_and_write_refuses_the_stamp(
    neo4j_driver, group_id, fake_a
):
    await stored_by_a_as_legacy(neo4j_driver, group_id, fake_a)

    async def the_status_flips():  # without touching writer_seq
        await neo4j_driver.execute_query(
            "MATCH (p:EmbeddingProfile {group_id: $g}) SET p.status = 'migrating'",
            params={"g": group_id},
        )

    with pytest.raises(MigrationBusy) as refused:
        await run_stamp(neo4j_driver, fake_a, group_id, before_write=the_status_flips)

    assert "group changed during stamp" in str(refused.value)
    assert (await profile_row(neo4j_driver, group_id))["provider"] == "legacy"


async def test_a_first_vector_between_validation_and_write_refuses_the_stamp(
    neo4j_driver, group_id, fake_a
):
    async def a_vector_appears():  # a new group has no profile, so only vector existence moves
        await seed_vector(neo4j_driver, group_id)

    with pytest.raises(MigrationBusy) as refused:
        await run_stamp(neo4j_driver, fake_a, group_id, before_write=a_vector_appears)

    assert "group changed during stamp" in str(refused.value)
    assert await profile_count(neo4j_driver, group_id) == 0


async def test_an_unchanged_group_stamps_through_the_hook(
    neo4j_driver, group_id, fake_a
):
    await stored_by_a_as_legacy(neo4j_driver, group_id, fake_a)

    async def nothing_happens():
        return None

    result = await run_stamp(
        neo4j_driver, fake_a, group_id, before_write=nothing_happens
    )

    assert result.written and result.sample_check == "passed"
    assert (await profile_row(neo4j_driver, group_id))["provider"] == "ollama"


async def a_transaction_is_blocked(driver, within=5.0):
    """Poll the server until some transaction waits on a lock (SHOW TRANSACTIONS, Neo4j 5)."""
    clock = asyncio.get_running_loop()
    deadline = clock.time() + within
    while clock.time() < deadline:
        records, _, _ = await driver.execute_query(
            "SHOW TRANSACTIONS YIELD status WHERE status STARTS WITH 'Blocked' "
            "RETURN count(*) AS blocked"
        )
        if records[0]["blocked"]:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("no transaction ever blocked on the profile lock")


# --- lock-first ordering -----------------------------------------------------------------------


async def test_a_stamp_waits_for_an_acquire_in_flight_and_is_then_refused(
    neo4j_driver, group_id, fake_a
):
    await stored_by_a_as_legacy(neo4j_driver, group_id, fake_a)
    paused, release = asyncio.Event(), asyncio.Event()

    async def hold_the_lock():
        paused.set()
        await release.wait()

    acquiring = asyncio.create_task(
        acquire_migration(
            neo4j_driver,
            group_id,
            CONFIGURED,
            owner_id="m1",
            poll_interval=0.05,
            after_lock=hold_the_lock,
        )
    )
    stamping = None
    try:
        await asyncio.wait_for(paused.wait(), 10)
        validated = asyncio.Event()

        async def validation_is_done():
            validated.set()

        stamping = asyncio.create_task(
            run_stamp(neo4j_driver, fake_a, group_id, before_write=validation_is_done)
        )
        await asyncio.wait_for(validated.wait(), 10)
        await a_transaction_is_blocked(
            neo4j_driver
        )  # the stamp's write waits on the lock
        release.set()
        await asyncio.wait_for(acquiring, 10)

        with pytest.raises(MigrationBusy):
            await asyncio.wait_for(stamping, 10)
    finally:
        release.set()
        pending = [t for t in (acquiring, stamping) if t is not None]
        await asyncio.gather(*pending, return_exceptions=True)

    row = await profile_row(neo4j_driver, group_id)
    assert (row["status"], row["owner_id"], row["provider"]) == (
        "migrating",
        "m1",
        "legacy",
    )


# --- the guard cache ---------------------------------------------------------------------------


async def test_a_stamp_refreshes_a_primed_guard_cache(neo4j_driver, group_id, fake_a):
    await seed_graph(neo4j_driver, group_id, fake_a)  # unverified
    guard.configure(neo4j_driver, OLD)
    try:
        before = await guard.check_groups([group_id])
        assert not before.allow_write  # cached for 30 s

        await run_stamp(neo4j_driver, fake_a, group_id)

        after = await guard.check_groups([group_id])
        assert after.allow_write
        assert after.notice is None
    finally:
        guard.reset()


async def test_a_refused_stamp_does_not_refresh_the_guard_cache(
    neo4j_driver, group_id, fake_a, monkeypatch
):
    await seed_graph(neo4j_driver, group_id, make_other_768())
    calls = []
    monkeypatch.setattr(guard, "invalidate", lambda *a, **k: calls.append(a))

    with pytest.raises(SamplesMismatch):
        await run_stamp(neo4j_driver, fake_a, group_id)
    with pytest.raises(SizeContradiction):
        await run_stamp(
            neo4j_driver,
            fake_a,
            group_id,
            configured=EmbedderIdentity("ollama", OLD.model, 1024),
        )

    assert calls == []
