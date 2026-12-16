"""The graphiti-memory-embeddings CLI, one group at a time, against a throwaway Neo4j (test 39).

Async tests call `cli.run`, the coroutine `main` wraps in asyncio.run, so the driver stays on
the test's loop. Read-only commands are checked on TWO groups: one with a profile and one
without, because only the profile-less group catches a lock-first MERGE that creates a node.
"""

import pytest

from src.embedding_profile import cli
from src.embedding_profile.profile import get_group_status
from tests.d4_helpers import seed_state, snapshot
from tests.embedding_fakes import CONFIGURED, OLD
from tests.embeddings_cli_helpers import HOST_ONLY, foreign_embedder
from tests.lease_helpers import seed_profile
from tests.migration_helpers import seed_graph

pytestmark = pytest.mark.integration


@pytest.fixture
def runtime(neo4j_driver, fake_b):
    """Engine waits are shortened through engine_options; the production runtime never sets them."""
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
async def mismatch(neo4j_driver, group_id, fake_a, fake_b):
    """A profile that names the old embedder, with vectors it wrote: 3 entities and 2 facts."""
    await seed_state(neo4j_driver, group_id, "mismatch", fake_a, fake_b)
    return group_id


@pytest.fixture
async def profile_less(neo4j_driver, group_id):
    """No profile, same-size vectors from another model: the from-config sample must refuse."""
    await seed_graph(neo4j_driver, f"{group_id}-p", foreign_embedder())
    yield f"{group_id}-p"
    from graphiti_core.utils.maintenance.graph_data_operations import clear_data

    from src.embedding_profile.profile import delete_group_records

    await clear_data(neo4j_driver, group_ids=[f"{group_id}-p"])
    await delete_group_records(neo4j_driver, f"{group_id}-p")


@pytest.fixture
async def config_vectors(neo4j_driver, group_id, fake_b):
    """Unverified, with vectors the configured embedder wrote: the from-config sample passes."""
    await seed_graph(neo4j_driver, group_id, fake_b)
    return group_id


READ_ONLY = [
    ["migrate", "--group", "{g}", "--dry-run"],
    ["migrate", "--group", "{g}", "--dry-run", "--yes"],
    ["stamp", "--group", "{g}", "--from-config", "--dry-run"],
    ["status", "--group", "{g}"],
    ["status", "--group", "{g}", "--probe"],
]
WRITES_WITHOUT_YES = [
    ["migrate", "--group", "{g}"],
    ["stamp", "--group", "{g}", "--from-config"],
    ["abort", "--group", "{g}"],
]


@pytest.mark.parametrize("argv", READ_ONLY, ids=lambda a: " ".join(a[:1] + a[3:]))
async def test_a_read_only_command_changes_nothing_in_any_group(
    neo4j_driver, mismatch, profile_less, runtime, argv, capsys
):
    watched = (mismatch, profile_less)
    before = [await snapshot(neo4j_driver, g) for g in watched]

    for group in watched:
        await cli.run([a.format(g=group) for a in argv], runtime=runtime)

    assert [await snapshot(neo4j_driver, g) for g in watched] == before


@pytest.mark.parametrize("argv", WRITES_WITHOUT_YES, ids=lambda a: a[0])
async def test_a_write_without_yes_exits_2_and_changes_nothing_in_any_group(
    neo4j_driver, mismatch, profile_less, runtime, argv
):
    watched = (mismatch, profile_less)
    before = [await snapshot(neo4j_driver, g) for g in watched]

    codes = [
        await cli.run([a.format(g=g) for a in argv], runtime=runtime) for g in watched
    ]

    assert codes == [2, 2]
    assert [await snapshot(neo4j_driver, g) for g in watched] == before
    assert runtime.embedder.calls == []


async def test_migrate_dry_run_prints_the_plan_and_embeds_only_the_timing_sample(
    mismatch, runtime, capsys
):
    code = await cli.run(["migrate", "--group", mismatch, "--dry-run"], runtime=runtime)

    out = capsys.readouterr().out
    assert code == 0
    assert str(OLD) in out and str(CONFIGURED) in out
    assert "3 entities" in out and "2 facts" in out
    assert 0 < sum(len(batch) for batch in runtime.embedder.calls) <= 8


async def test_stamp_dry_run_that_would_pass_prints_the_statistics_and_exits_0(
    neo4j_driver, config_vectors, runtime, capsys
):
    before = await snapshot(neo4j_driver, config_vectors)

    code = await cli.run(
        ["stamp", "--group", config_vectors, "--from-config", "--dry-run"],
        runtime=runtime,
    )

    out = capsys.readouterr().out
    assert code == 0
    # 3 entities + 2 facts, all under the 4-per-kind cap; the fake writes 1024-long vectors.
    assert f"sizes: {CONFIGURED.dimension}" in out
    assert "samples: 5" in out
    assert "min: 1.000" in out and "median: 1.000" in out
    assert await snapshot(neo4j_driver, config_vectors) == before


async def test_stamp_dry_run_that_would_refuse_prints_the_statistics_and_exits_2(
    neo4j_driver, profile_less, runtime, capsys
):
    before = await snapshot(neo4j_driver, profile_less)

    code = await cli.run(
        ["stamp", "--group", profile_less, "--from-config", "--dry-run"],
        runtime=runtime,
    )

    seen = capsys.readouterr()
    out, err = seen.out, seen.err
    assert code == 2  # a refusal verdict is exit 2, after the statistics are printed
    assert (
        out.count("E5b:") == 1 and err.count("E5b:") == 1
    )  # the code is never doubled
    assert "E5b: E5b" not in out + err
    assert err.startswith("E5b: ")
    assert "samples: 5" in out and "median: " in out
    minimum = float(out.split("min: ")[1].split()[0])
    assert minimum < 0.95  # the S7 calibration number: a foreign embedding is far below
    assert await snapshot(neo4j_driver, profile_less) == before


async def test_stamp_yes_records_the_configured_identity(
    neo4j_driver, config_vectors, runtime
):
    code = await cli.run(
        ["stamp", "--group", config_vectors, "--from-config", "--yes"], runtime=runtime
    )

    assert code == 0
    status = await get_group_status(neo4j_driver, config_vectors, CONFIGURED)
    assert status.state == "match"


async def test_a_refused_stamp_exits_2_and_leaves_the_group_unverified(
    neo4j_driver, profile_less, runtime, capsys
):
    code = await cli.run(
        ["stamp", "--group", profile_less, "--from-config", "--yes"], runtime=runtime
    )

    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("E5b: ") and "were not written by" in err
    assert (
        await get_group_status(neo4j_driver, profile_less, CONFIGURED)
    ).state == "unverified"


async def test_migrate_yes_rewrites_the_group_and_ends_in_match(
    neo4j_driver, mismatch, runtime
):
    code = await cli.run(["migrate", "--group", mismatch, "--yes"], runtime=runtime)

    assert code == 0
    assert (await get_group_status(neo4j_driver, mismatch, CONFIGURED)).state == "match"


async def test_migrate_on_a_matching_group_is_a_no_op_that_exits_0(
    neo4j_driver, group_id, fake_b, runtime, capsys
):
    await seed_profile(neo4j_driver, group_id, CONFIGURED)
    await seed_graph(neo4j_driver, group_id, fake_b)
    before = await snapshot(neo4j_driver, group_id)

    code = await cli.run(["migrate", "--group", group_id, "--yes"], runtime=runtime)

    assert code == 0
    assert "nothing to migrate" in capsys.readouterr().out.lower()
    assert await snapshot(neo4j_driver, group_id) == before


async def test_migrating_a_live_migration_exits_2_and_changes_nothing(
    neo4j_driver, group_id, fake_a, fake_b, runtime, capsys
):
    await seed_state(neo4j_driver, group_id, "migrating", fake_a, fake_b)
    before = await snapshot(neo4j_driver, group_id)

    code = await cli.run(["migrate", "--group", group_id, "--yes"], runtime=runtime)

    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("E2: ") and "being migrated" in err
    assert await snapshot(neo4j_driver, group_id) == before


async def test_an_embedder_failure_exits_1_and_the_profile_stays_migrating(
    neo4j_driver, mismatch, runtime, capsys
):
    runtime.embedder.fail_on_call = 1

    code = await cli.run(["migrate", "--group", mismatch, "--yes"], runtime=runtime)

    assert code == 1
    assert "unreachable" in capsys.readouterr().err
    status = await get_group_status(neo4j_driver, mismatch, CONFIGURED)
    assert status.state in ("migrating", "stalled")


async def test_abort_yes_on_a_stalled_group_restores_the_prior_identity(
    neo4j_driver, group_id, fake_a, fake_b, runtime
):
    await seed_state(neo4j_driver, group_id, "stalled", fake_a, fake_b)

    code = await cli.run(["abort", "--group", group_id, "--yes"], runtime=runtime)

    assert code == 0
    assert (
        await get_group_status(neo4j_driver, group_id, CONFIGURED)
    ).state == "mismatch"


async def test_abort_with_no_migration_exits_2(mismatch, runtime, capsys):
    code = await cli.run(["abort", "--group", mismatch, "--yes"], runtime=runtime)

    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("E7: ") and "nothing to abort" in err


async def test_status_prints_the_header_then_the_group_and_its_state(
    mismatch, runtime, capsys
):
    code = await cli.run(["status", "--group", mismatch], runtime=runtime)

    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    assert lines[0] == f"embedder: {CONFIGURED.provider} {CONFIGURED}"
    assert lines[1] == f"neo4j: {HOST_ONLY}"
    assert any(mismatch in line and "mismatch" in line for line in lines[2:])


@pytest.fixture
async def dropped_constraints(neo4j_driver):
    """Drops the three embedding constraints; the finalizer restores them for other tests."""
    from src.embedding_profile.profile import ensure_schema

    async def names():
        records, _, _ = await neo4j_driver.execute_query(
            "SHOW CONSTRAINTS YIELD name RETURN name"
        )
        return {r["name"] for r in records}

    wanted = {
        "embedding_profile_group",
        "embedding_shadow_target",
        "embedding_writer_lease_id",
    }
    for name in wanted:
        await neo4j_driver.execute_query(f"DROP CONSTRAINT {name} IF EXISTS")
    yield names, wanted
    await ensure_schema(neo4j_driver)


async def test_a_dry_run_leaves_dropped_constraints_dropped(
    mismatch, runtime, dropped_constraints
):
    names, wanted = dropped_constraints

    await cli.run(["migrate", "--group", mismatch, "--dry-run"], runtime=runtime)

    assert not (wanted & await names())


async def test_a_write_recreates_all_three_dropped_constraints_before_writing(
    mismatch, runtime, dropped_constraints
):
    names, wanted = dropped_constraints

    code = await cli.run(["migrate", "--group", mismatch, "--yes"], runtime=runtime)

    assert code == 0
    assert wanted <= await names()
