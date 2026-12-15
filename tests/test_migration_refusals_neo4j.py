"""migrate's no-op and refusal cases (spec E9, E15; test 32)."""

import pytest

from src.embedding_profile.leases import CommunityNodesPresent
from src.embedding_profile.migration import migrate
from tests.embedding_fakes import OLD
from tests.lease_helpers import profile_count
from tests.migration_helpers import profile_row, run_migrate, shadow_count

pytestmark = pytest.mark.integration


async def run_migrate_to(driver, embedder, group, target):
    return await migrate(
        driver, embedder, group, target, owner_id="m1", poll_interval=0.05
    )


async def add_communities(driver, group, count):
    for i in range(count):
        await driver.execute_query(
            "CREATE (:Community {uuid: $u, group_id: $g, name: 'c', summary: ''})",
            params={"u": f"{group}-c{i}", "g": group},
        )


async def test_migrate_on_a_matching_group_is_a_no_op_that_writes_nothing(
    neo4j_driver, group_id, seeded, fake_a
):
    before = await profile_row(neo4j_driver, group_id)

    status = await run_migrate_to(neo4j_driver, fake_a, group_id, OLD)

    assert status.state == "match"
    assert fake_a.calls == []
    assert await profile_row(neo4j_driver, group_id) == before  # not even writer_seq
    assert await shadow_count(neo4j_driver, group_id) == 0


async def test_migrate_on_a_new_group_is_a_no_op_that_creates_no_profile(
    neo4j_driver, group_id, fake_b
):
    status = await run_migrate(neo4j_driver, fake_b, group_id)

    assert status.state == "new"
    assert fake_b.calls == []
    assert await profile_count(neo4j_driver, group_id) == 0


@pytest.mark.parametrize("count", [1, 2])
async def test_migrate_refuses_a_group_with_community_nodes_naming_the_count(
    neo4j_driver, group_id, other_group, seeded, fake_b, count
):
    await add_communities(neo4j_driver, group_id, count)
    before = await profile_row(neo4j_driver, group_id)

    with pytest.raises(CommunityNodesPresent) as refused:
        await run_migrate(neo4j_driver, fake_b, group_id)

    assert f"{count} Community" in str(refused.value)
    assert fake_b.calls == []
    assert (
        await profile_row(neo4j_driver, group_id) == before
    )  # refused before the acquire
    assert await shadow_count(neo4j_driver, group_id) == 0


async def test_community_nodes_of_another_group_do_not_block_a_migration(
    neo4j_driver, group_id, other_group, seeded, fake_b
):
    await add_communities(neo4j_driver, other_group, 3)

    status = await run_migrate(neo4j_driver, fake_b, group_id)

    assert status.state == "match"
