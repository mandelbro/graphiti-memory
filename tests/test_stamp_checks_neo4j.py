"""stamp's size and sample checks (spec D5; tests 33 and 34; E5, E5b, E10)."""

import re
import time

import pytest

from src.embedding_profile import stamp as stamp_module
from src.embedding_profile.profile import EmbedderIdentity
from src.embedding_profile.stamp import (
    SamplesMismatch,
    SizeContradiction,
    SizeQueryTimeout,
)
from tests.embedding_fakes import OLD, FakeEmbedder
from tests.lease_helpers import profile_count
from tests.migration_helpers import ENTITY_NAMES, FACT_TEXTS, profile_row, seed_graph
from tests.stamp_helpers import (
    OTHER_768,
    blend,
    embedded,
    expected_stats,
    make_other_768,
    plant_group,
    run_stamp,
    stored_vectors,
)

pytestmark = pytest.mark.integration


# --- test 33: sizes ----------------------------------------------------------------------------


async def test_a_single_matching_size_stamps_the_group(neo4j_driver, group_id, fake_a):
    await seed_graph(neo4j_driver, group_id, fake_a)

    result = await run_stamp(neo4j_driver, fake_a, group_id)

    assert result.written
    assert result.sample_check == "passed"
    assert result.sizes == [768]
    assert result.status.state == "match"
    assert result.status.stored == OLD
    row = await profile_row(neo4j_driver, group_id)
    assert (row["status"], row["model"], row["dimension"]) == (
        "active",
        OLD.model,
        768,
    )


async def test_a_size_that_contradicts_the_stamped_dimension_is_refused(
    neo4j_driver, group_id, fake_a
):
    await seed_graph(neo4j_driver, group_id, fake_a)
    wrong = EmbedderIdentity("ollama", OLD.model, 1024)

    with pytest.raises(SizeContradiction) as refused:
        await run_stamp(neo4j_driver, fake_a, group_id, configured=wrong)

    assert re.search(r"\b768\b", str(refused.value))
    assert re.search(r"\b1024\b", str(refused.value))
    assert await profile_count(neo4j_driver, group_id) == 0
    assert fake_a.calls == []  # E5 comes before E5b: sampling never ran


async def test_two_stored_sizes_are_refused_and_listed(neo4j_driver, group_id, fake_a):
    long_facts = FakeEmbedder(OLD.model, 1024)
    await plant_group(
        neo4j_driver,
        group_id,
        embedded(fake_a, ENTITY_NAMES, "e"),
        embedded(long_facts, FACT_TEXTS, "f"),
    )

    with pytest.raises(SizeContradiction) as refused:
        await run_stamp(neo4j_driver, fake_a, group_id)

    assert re.search(r"\b768\b", str(refused.value))
    assert re.search(r"\b1024\b", str(refused.value))
    assert await profile_count(neo4j_driver, group_id) == 0


async def test_a_size_query_that_times_out_is_refused_without_retrying(
    neo4j_driver, group_id, fake_a, monkeypatch
):
    await seed_graph(neo4j_driver, group_id, fake_a)
    monkeypatch.setattr(
        stamp_module,
        "_SIZES_QUERY",
        "UNWIND range(1, 300000000) AS x WITH x WHERE x % 7 = 0 RETURN count(x) AS size",
    )

    started = time.monotonic()
    with pytest.raises(SizeQueryTimeout):
        await run_stamp(neo4j_driver, fake_a, group_id, size_timeout=0.5)

    assert (
        time.monotonic() - started < 4
    )  # a retried timeout would run for 30 s or more
    assert await profile_count(neo4j_driver, group_id) == 0


# --- test 34: samples --------------------------------------------------------------------------


async def test_vectors_written_by_the_configured_model_pass_the_sample_check(
    neo4j_driver, group_id, fake_a
):
    await seed_graph(neo4j_driver, group_id, fake_a)

    result = await run_stamp(neo4j_driver, fake_a, group_id)

    assert result.sample_check == "passed"
    assert result.samples == 5
    assert result.min_cosine == pytest.approx(1.0)
    assert result.median_cosine == pytest.approx(1.0)
    assert sorted(t for call in fake_a.calls for t in call) == sorted(
        [*ENTITY_NAMES, *FACT_TEXTS]
    )


async def test_vectors_from_another_model_are_refused_with_the_numbers(
    neo4j_driver, group_id, fake_a
):
    await seed_graph(neo4j_driver, group_id, fake_a)  # written by A
    other = make_other_768()  # configured: a different model of the same size
    count, low, middle = expected_stats(
        await stored_vectors(neo4j_driver, group_id), other
    )

    with pytest.raises(SamplesMismatch) as refused:
        await run_stamp(neo4j_driver, other, group_id)

    message = str(refused.value)
    assert f"stored vectors were not written by {OTHER_768}" in message
    assert f"{count} samples" in message
    assert f"min {low:.3f}" in message
    assert f"median {middle:.3f}" in message
    assert await profile_count(neo4j_driver, group_id) == 0


@pytest.mark.parametrize(
    ("similarity", "accepted"), [(0.94, False), (0.96, True)], ids=["0.94", "0.96"]
)
async def test_the_threshold_sits_between_0_94_and_0_96(
    neo4j_driver, group_id, fake_a, similarity, accepted
):
    other = make_other_768()
    entities = [
        (f"e{i}", t, blend(fake_a.vector(t), other.vector(t), similarity))
        for i, t in enumerate(ENTITY_NAMES)
    ]
    facts = [
        (f"f{i}", t, blend(fake_a.vector(t), other.vector(t), similarity))
        for i, t in enumerate(FACT_TEXTS)
    ]
    await plant_group(neo4j_driver, group_id, entities, facts)
    _, low, _ = expected_stats(await stored_vectors(neo4j_driver, group_id), fake_a)
    assert low == pytest.approx(similarity, abs=1e-4)  # the fixture is what it claims

    if accepted:
        result = await run_stamp(neo4j_driver, fake_a, group_id)
        assert result.written and result.sample_check == "passed"
        assert result.min_cosine == pytest.approx(low)
    else:
        with pytest.raises(SamplesMismatch):
            await run_stamp(neo4j_driver, fake_a, group_id)
        assert await profile_count(neo4j_driver, group_id) == 0


MIXED = {
    "facts by A, entities by another model": (True, False),
    "entities by A, facts by another model": (False, True),
}


@pytest.mark.parametrize("bad", MIXED.values(), ids=MIXED.keys())
async def test_one_bad_kind_refuses_even_when_most_samples_pass(
    neo4j_driver, group_id, fake_a, bad
):
    other = make_other_768()
    entity_writer, fact_writer = (
        (other if bad[0] else fake_a),
        (other if bad[1] else fake_a),
    )
    await plant_group(
        neo4j_driver,
        group_id,
        embedded(entity_writer, ENTITY_NAMES, "e"),
        embedded(fact_writer, FACT_TEXTS, "f"),
    )
    count, low, middle = expected_stats(
        await stored_vectors(neo4j_driver, group_id), fake_a
    )
    assert low < 0.95
    if bad == (False, True):  # three good entity-style samples dominate the middle
        assert middle >= 0.95

    with pytest.raises(SamplesMismatch) as refused:
        await run_stamp(neo4j_driver, fake_a, group_id)

    assert f"min {low:.3f}" in str(refused.value)
    assert await profile_count(neo4j_driver, group_id) == 0


async def test_at_most_four_entities_and_four_facts_are_sampled_and_empty_text_is_not(
    neo4j_driver, group_id, fake_a
):
    other = make_other_768()
    names = [f"entity {i}" for i in range(6)]
    facts = [f"fact {i}" for i in range(6)]
    stale = [
        (f"es{i}", "", other.vector(f"stale{i}")) for i in range(20)
    ]  # empty names with vectors of another model crowd the random draw
    await plant_group(
        neo4j_driver,
        group_id,
        [*embedded(fake_a, names, "e"), *stale],
        [
            *embedded(fake_a, facts, "f"),
            *[(f"fs{i}", "", other.vector(f"stale{i}")) for i in range(20)],
        ],  # empty-text facts crowd the random draw, so a missing filter is sure to show
    )

    result = await run_stamp(neo4j_driver, fake_a, group_id)

    sent = [t for call in fake_a.calls for t in call]
    assert result.sample_check == "passed"
    assert result.samples == 8
    assert len(sent) == 8
    assert sum(t in names for t in sent) == 4
    assert sum(t in facts for t in sent) == 4
    assert "" not in sent
    assert result.min_cosine == pytest.approx(
        1.0
    )  # the stale vector did not drag it down


@pytest.mark.parametrize("dry_run", [False, True], ids=["raised", "dry run"])
async def test_an_embedder_returning_another_length_fails_the_sample_check(
    neo4j_driver, group_id, fake_a, dry_run
):
    shorter = FakeEmbedder(OLD.model, 512)  # a model swapped under the same tag
    await seed_graph(neo4j_driver, group_id, fake_a)  # 768-long vectors

    if dry_run:
        result = await run_stamp(
            neo4j_driver, shorter, group_id, configured=OLD, dry_run=True
        )
        assert result.refusal is not None and result.refusal.startswith("E5b:")
        assert result.sample_check == "failed" and not result.written
        assert re.search(r"\b512\b", result.refusal)
        assert re.search(r"\b768\b", result.refusal)
    else:
        with pytest.raises(SamplesMismatch) as refused:
            await run_stamp(neo4j_driver, shorter, group_id, configured=OLD)
        assert re.search(r"\b512\b", str(refused.value))
        assert re.search(r"\b768\b", str(refused.value))
    assert await profile_count(neo4j_driver, group_id) == 0


async def test_a_group_with_vectors_but_no_sampleable_text_is_refused(
    neo4j_driver, group_id, fake_a
):
    unnamed = [(f"e{i}", "", fake_a.vector(f"x{i}")) for i in range(2)]
    await plant_group(neo4j_driver, group_id, unnamed, [])

    with pytest.raises(SamplesMismatch) as refused:
        await run_stamp(neo4j_driver, fake_a, group_id)

    assert "no samples to verify" in str(refused.value)
    assert fake_a.calls == []
    assert await profile_count(neo4j_driver, group_id) == 0


async def test_facts_only_vectors_from_another_model_are_refused(
    neo4j_driver, group_id, fake_a
):
    other = make_other_768()
    await plant_group(neo4j_driver, group_id, [], embedded(other, FACT_TEXTS, "f"))

    with pytest.raises(SamplesMismatch):
        await run_stamp(neo4j_driver, fake_a, group_id)

    assert await profile_count(neo4j_driver, group_id) == 0


# --- when the checks are skipped ---------------------------------------------------------------


async def test_a_new_group_stamps_without_sampling(neo4j_driver, group_id, fake_a):
    result = await run_stamp(neo4j_driver, fake_a, group_id)

    assert result.written
    assert result.sample_check == "skipped_no_vectors"
    assert (result.sizes, result.samples, result.min_cosine) == ([], 0, None)
    assert (await profile_row(neo4j_driver, group_id))["model"] == OLD.model
    assert fake_a.calls == []


async def test_force_skips_the_size_and_sample_checks(neo4j_driver, group_id, fake_a):
    other = make_other_768()
    await seed_graph(neo4j_driver, group_id, other)  # sample check would refuse

    result = await run_stamp(neo4j_driver, fake_a, group_id, force=True)

    assert result.written and result.sample_check == "forced"
    assert fake_a.calls == []  # force means no sampling at all


async def test_force_also_skips_the_size_check(neo4j_driver, group_id, fake_a):
    await seed_graph(neo4j_driver, group_id, fake_a)
    wrong = EmbedderIdentity("ollama", OLD.model, 1024)

    result = await run_stamp(
        neo4j_driver, fake_a, group_id, configured=wrong, force=True
    )

    assert result.written and result.sample_check == "forced"
    assert (await profile_row(neo4j_driver, group_id))["dimension"] == 1024


async def test_an_explicit_identity_that_differs_from_the_configured_one_skips_sampling(
    neo4j_driver, group_id, fake_a
):
    await seed_graph(neo4j_driver, group_id, make_other_768())

    result = await run_stamp(
        neo4j_driver,
        fake_a,
        group_id,
        identity=OTHER_768,
        configured=OLD,
        from_config=False,
    )

    assert result.written
    assert result.sample_check == "skipped_explicit_identity"
    assert fake_a.calls == []


async def test_an_explicit_identity_equal_to_the_configured_one_is_sampled(
    neo4j_driver, group_id, fake_a
):
    await seed_graph(neo4j_driver, group_id, make_other_768())  # not written by A

    with pytest.raises(SamplesMismatch):
        await run_stamp(neo4j_driver, fake_a, group_id, identity=OLD, from_config=False)

    assert fake_a.calls  # it did sample


async def test_an_explicit_identity_equal_to_the_configured_one_passes_when_it_matches(
    neo4j_driver, group_id, fake_a
):
    await seed_graph(neo4j_driver, group_id, fake_a)

    result = await run_stamp(
        neo4j_driver, fake_a, group_id, identity=OLD, from_config=False
    )

    assert result.written and result.sample_check == "passed"
    assert result.samples == 5
    assert fake_a.calls  # explicit does not mean unsampled


async def test_an_explicit_identity_is_still_size_checked(
    neo4j_driver, group_id, fake_a
):
    await seed_graph(neo4j_driver, group_id, fake_a)  # 768-long vectors
    long_other = EmbedderIdentity("ollama", "qwen-b", 1024)

    with pytest.raises(SizeContradiction):
        await run_stamp(
            neo4j_driver,
            fake_a,
            group_id,
            identity=long_other,
            configured=OLD,
            from_config=False,
        )

    assert await profile_count(neo4j_driver, group_id) == 0
    assert fake_a.calls == []
