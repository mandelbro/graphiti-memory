"""`--all` for stamp and migrate against a throwaway Neo4j (spec D12 CLI block, Revision 17).

Rules pinned here (Revision 17):
- Groups run one after another, in sorted order. A refused group (exit-2 class) is reported and
  the run continues. A run-time failure (exit-1 class) stops the remaining groups.
- The final code is 1 if any group failed while running, else 2 if any was refused, else 0.
- Groups that need nothing (match or new for migrate; not unverified for stamp) and a live
  `migrating` group under `migrate --all` are skipped and reported; they count as 0.
- Every group id appears on stdout, with what happened to it, refused ones included; a
  refusal also goes to stderr.
- `--all` reads every group in the database, so these tests fail loudly on a polluted DB.
"""

import pytest
from graphiti_core.utils.maintenance.graph_data_operations import clear_data

from src.embedding_profile import cli
from src.embedding_profile.profile import (
    delete_group_records,
    get_group_status,
    list_group_statuses,
)
from tests.d4_helpers import seed_state, snapshot
from tests.embedding_fakes import CONFIGURED
from tests.embeddings_cli_helpers import HOST_ONLY, foreign_embedder
from tests.lease_helpers import seed_profile
from tests.migration_helpers import seed_graph

pytestmark = pytest.mark.integration


@pytest.fixture
def runtime(neo4j_driver, fake_b):
    return cli.Runtime(
        driver=neo4j_driver,
        embedder=fake_b,
        configured=CONFIGURED,
        neo4j_uri=HOST_ONLY,
        engine_options={
            "cache_window_seconds": 0.0,
            "poll_interval": 0.05,
            "lease_seconds": 30.0,
        },
    )


@pytest.fixture
async def ids(neo4j_driver, group_id):
    """Four group ids that sort in a known order, cleaned up afterwards."""
    names = [f"{group_id}-{n}" for n in ("1", "2", "3", "4")]
    existing = {s.group_id for s in await list_group_statuses(neo4j_driver, CONFIGURED)}
    if existing:
        pytest.fail(
            f"--all tests need an otherwise empty test database; found {existing}"
        )
    yield names
    for name in names:
        await clear_data(neo4j_driver, group_ids=[name])
        await delete_group_records(neo4j_driver, name)


async def add_community(driver, group):
    await driver.execute_query(
        "CREATE (:Community {uuid: $u, group_id: $g, name: 'c', summary: ''})",
        params={"u": group + "-c", "g": group},
    )


async def state_of(driver, group):
    return (await get_group_status(driver, group, CONFIGURED)).state


async def test_migrate_all_mixes_a_migrated_a_refused_a_matching_and_a_live_group(
    neo4j_driver, ids, fake_a, fake_b, runtime, capsys
):
    migratable, refused, matching, live = ids
    await seed_state(neo4j_driver, migratable, "mismatch", fake_a, fake_b)
    await seed_state(neo4j_driver, refused, "mismatch", fake_a, fake_b)
    await add_community(neo4j_driver, refused)
    await seed_profile(neo4j_driver, matching, CONFIGURED)
    await seed_graph(neo4j_driver, matching, fake_b)
    await seed_state(neo4j_driver, live, "migrating", fake_a, fake_b)
    untouched = {g: await snapshot(neo4j_driver, g) for g in (refused, matching, live)}

    code = await cli.run(["migrate", "--all", "--yes"], runtime=runtime)

    seen = capsys.readouterr()
    out = seen.out
    assert code == 2  # one group was refused
    assert seen.err.startswith(
        "E15: "
    )  # the code first; the engine message names the group
    assert refused in seen.err
    assert await state_of(neo4j_driver, migratable) == "match"
    assert {g: await snapshot(neo4j_driver, g) for g in untouched} == untouched
    assert all(group in out for group in ids)


async def test_migrate_all_skips_a_matching_and_a_live_group_and_exits_0(
    neo4j_driver, ids, fake_a, fake_b, runtime, capsys
):
    migratable, matching, live = ids[0], ids[1], ids[2]
    await seed_state(neo4j_driver, migratable, "mismatch", fake_a, fake_b)
    await seed_profile(neo4j_driver, matching, CONFIGURED)
    await seed_graph(neo4j_driver, matching, fake_b)
    await seed_state(neo4j_driver, live, "migrating", fake_a, fake_b)
    untouched = {g: await snapshot(neo4j_driver, g) for g in (matching, live)}

    code = await cli.run(["migrate", "--all", "--yes"], runtime=runtime)

    out = capsys.readouterr().out
    assert code == 0  # skips count as 0
    assert await state_of(neo4j_driver, migratable) == "match"
    assert {g: await snapshot(neo4j_driver, g) for g in untouched} == untouched
    assert all(group in out for group in (migratable, matching, live))


async def test_a_run_time_failure_stops_the_remaining_groups_and_exits_1(
    neo4j_driver, ids, fake_a, fake_b, runtime, capsys
):
    first, second = ids[0], ids[1]
    await seed_state(neo4j_driver, first, "mismatch", fake_a, fake_b)
    await seed_state(neo4j_driver, second, "mismatch", fake_a, fake_b)
    never_run = await snapshot(neo4j_driver, second)
    runtime.embedder.fail_on_call = 1

    code = await cli.run(["migrate", "--all", "--yes"], runtime=runtime)

    assert code == 1
    assert "unreachable" in capsys.readouterr().err
    assert await snapshot(neo4j_driver, second) == never_run


async def test_migrate_all_dry_run_writes_nothing_anywhere(
    neo4j_driver, ids, fake_a, fake_b, runtime, capsys
):
    await seed_state(neo4j_driver, ids[0], "mismatch", fake_a, fake_b)
    await seed_graph(neo4j_driver, ids[1], fake_a)  # unverified: no profile at all
    before = {g: await snapshot(neo4j_driver, g) for g in ids[:2]}

    code = await cli.run(["migrate", "--all", "--dry-run", "--yes"], runtime=runtime)

    assert code == 0
    assert {g: await snapshot(neo4j_driver, g) for g in ids[:2]} == before
    out = capsys.readouterr().out
    assert ids[0] in out and ids[1] in out


async def test_stamp_all_stamps_only_unverified_groups_and_reports_the_others(
    neo4j_driver, ids, fake_a, fake_b, runtime, capsys
):
    unverified, matching, mismatched = ids[0], ids[1], ids[2]
    await seed_graph(
        neo4j_driver, unverified, fake_b
    )  # written by the configured embedder
    await seed_profile(neo4j_driver, matching, CONFIGURED)
    await seed_graph(neo4j_driver, matching, fake_b)
    await seed_state(neo4j_driver, mismatched, "mismatch", fake_a, fake_b)
    untouched = {g: await snapshot(neo4j_driver, g) for g in (matching, mismatched)}

    code = await cli.run(["stamp", "--all", "--from-config", "--yes"], runtime=runtime)

    out = capsys.readouterr().out
    assert code == 0
    assert await state_of(neo4j_driver, unverified) == "match"
    assert {g: await snapshot(neo4j_driver, g) for g in untouched} == untouched
    assert all(group in out for group in (unverified, matching, mismatched))


async def test_stamp_all_with_a_refused_group_continues_and_exits_2(
    neo4j_driver, ids, fake_a, fake_b, runtime, capsys
):
    foreign, genuine = ids[0], ids[1]
    await seed_graph(neo4j_driver, foreign, foreign_embedder())  # same size: E5b
    await seed_graph(neo4j_driver, genuine, fake_b)
    refused_before = await snapshot(neo4j_driver, foreign)

    code = await cli.run(["stamp", "--all", "--from-config", "--yes"], runtime=runtime)

    assert code == 2
    assert await state_of(neo4j_driver, genuine) == "match"
    assert await snapshot(neo4j_driver, foreign) == refused_before
    assert foreign in capsys.readouterr().out
