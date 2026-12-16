"""stamp's refusal order: E2, E8 (unless force), E10, E5, E5b (spec D5, Revision 15)."""

import asyncio
import time

import pytest

from src.embedding_profile import stamp as stamp_module
from src.embedding_profile.acquire import acquire_migration
from src.embedding_profile.leases import MigrationBusy
from src.embedding_profile.profile import EmbedderIdentity
from src.embedding_profile.stamp import IdentityConflict
from tests.embedding_fakes import CONFIGURED, OLD
from tests.lease_helpers import seed_profile
from tests.migration_helpers import AFTER_LAPSE, LAPSE, seed_graph
from tests.stamp_helpers import (
    MIGRATING,
    OTHER_768,
    run_stamp,
    stored_by_a_as_legacy,
)

pytestmark = pytest.mark.integration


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
