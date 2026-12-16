"""plan(): what a migration would rewrite, and a timed estimate (spec D12, Revision 16; test 36b)."""

import pytest

from src.embedding_profile.migration import plan
from tests.d4_helpers import snapshot
from tests.embedding_fakes import CONFIGURED, OLD, FakeEmbedder
from tests.lease_helpers import profile_count, seed_profile
from tests.migration_helpers import run_migrate, seed_graph

pytestmark = pytest.mark.integration

FACTS = {"alpha knows beta", "beta likes gamma", "fact without vector"}


async def plant_awkward_items(driver, group):
    """Items seed_graph does not make: unnamed, vector-less and empty-text ones."""
    await driver.execute_query(
        "CREATE (:Entity {uuid: $g + '-unnamed', group_id: $g, name: '', summary: '', "
        "created_at: datetime()}) "
        "CREATE (:Entity {uuid: $g + '-novec', group_id: $g, name: 'no vector', "
        "summary: '', created_at: datetime()})",
        params={"g": group},
    )
    await driver.execute_query(
        "MATCH (a:Entity {uuid: $a}), (b:Entity {uuid: $b}) "
        "CREATE (a)-[:RELATES_TO {uuid: $g + '-blank', group_id: $g, fact: '', "
        "created_at: datetime()}]->(b) "
        "CREATE (a)-[:RELATES_TO {uuid: $g + '-novec-fact', group_id: $g, "
        "fact: 'fact without vector', created_at: datetime()}]->(b)",
        params={"a": f"{group}-e0", "b": f"{group}-e1", "g": group},
    )


class TimedEmbedder(FakeEmbedder):
    """Advances an injected clock by one second per text it embeds."""

    def __init__(self, model, dimension):
        super().__init__(model, dimension)
        self.now = 100.0

    def clock(self) -> float:
        return self.now

    async def create_batch(self, input_data_list):
        self.now += len(input_data_list)
        return await super().create_batch(input_data_list)


@pytest.fixture
async def awkward(neo4j_driver, group_id, other_group, fake_a):
    await seed_profile(neo4j_driver, group_id, OLD)
    await seed_graph(neo4j_driver, group_id, fake_a)  # 3 entities, 2 facts
    await plant_awkward_items(neo4j_driver, group_id)
    await seed_graph(neo4j_driver, other_group, fake_a)  # another group: never counted
    return group_id


async def test_the_plan_counts_exactly_what_a_migration_would_rewrite(
    neo4j_driver, awkward, fake_b
):
    result = await plan(neo4j_driver, fake_b, awkward, CONFIGURED, estimate=False)

    # named entities (3 + the vector-less one) and facts with text (2 + the vector-less one)
    assert (result.entities, result.facts) == (4, 3)
    assert fake_b.calls == []  # estimate=False embeds nothing
    assert result.estimated_seconds is None
    assert (result.group_id, result.target) == (awkward, CONFIGURED)
    assert result.source == OLD

    await run_migrate(neo4j_driver, fake_b, awkward)
    rewritten = sum(len(call) for call in fake_b.calls)
    assert (
        rewritten == result.entities + result.facts
    )  # the plan cannot drift from the work


async def test_the_source_is_none_for_a_group_without_a_profile(
    neo4j_driver, group_id, fake_a, fake_b
):
    await seed_graph(neo4j_driver, group_id, fake_a)

    result = await plan(neo4j_driver, fake_b, group_id, CONFIGURED, estimate=False)

    assert result.source is None
    assert (result.entities, result.facts) == (3, 2)


async def test_planning_never_writes(neo4j_driver, awkward):
    timed = TimedEmbedder(CONFIGURED.model, CONFIGURED.dimension)
    before = await snapshot(neo4j_driver, awkward)

    await plan(
        neo4j_driver, timed, awkward, CONFIGURED, estimate=True, clock=timed.clock
    )

    assert await snapshot(neo4j_driver, awkward) == before  # writer_seq included


async def test_planning_an_empty_new_group_creates_no_profile_and_estimates_zero(
    neo4j_driver, group_id
):
    timed = TimedEmbedder(CONFIGURED.model, CONFIGURED.dimension)

    result = await plan(
        neo4j_driver, timed, group_id, CONFIGURED, estimate=True, clock=timed.clock
    )

    assert (result.entities, result.facts) == (0, 0)
    assert result.estimated_seconds == 0.0
    assert timed.calls == []
    assert await profile_count(neo4j_driver, group_id) == 0


@pytest.mark.parametrize(
    ("sample", "embedded"),
    [(2, 2), (4, 4), (50, 7)],
    ids=["sample below the total", "sample beside it", "sample above the total"],
)
async def test_the_estimate_extrapolates_elapsed_time_over_the_total(
    neo4j_driver, awkward, sample, embedded
):
    timed = TimedEmbedder(CONFIGURED.model, CONFIGURED.dimension)

    result = await plan(
        neo4j_driver,
        timed,
        awkward,
        CONFIGURED,
        estimate=True,
        sample=sample,
        clock=timed.clock,
    )

    sent = [text for call in timed.calls for text in call]
    assert (
        len(sent) == embedded
    )  # never more than the sample, never more than the total
    assert "" not in sent
    assert all(text in {"alpha", "beta", "gamma", "no vector"} | FACTS for text in sent)
    assert result.estimated_seconds == pytest.approx(7.0)  # 1 s per text x 7 items
