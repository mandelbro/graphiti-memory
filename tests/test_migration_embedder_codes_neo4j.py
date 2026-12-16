"""EmbedderFailed carries its error code: E3 for an embedder fault, E4 for a wrong vector length."""

import pytest

from src.embedding_profile.migration import EmbedderFailed
from tests.migration_helpers import run_migrate

pytestmark = pytest.mark.integration


async def test_a_wrong_length_vector_raises_code_e4(
    neo4j_driver, group_id, seeded, fake_b
):
    fake_b.wrong_length = 7

    with pytest.raises(EmbedderFailed) as failed:
        await run_migrate(neo4j_driver, fake_b, group_id)

    assert failed.value.code == "E4"


async def test_an_embedder_that_raises_is_code_e3(
    neo4j_driver, group_id, seeded, fake_b
):
    fake_b.fail_on_call = 1

    with pytest.raises(EmbedderFailed) as failed:
        await run_migrate(neo4j_driver, fake_b, group_id)

    assert failed.value.code == "E3"


async def test_an_embedder_that_returns_too_few_vectors_is_code_e3(
    neo4j_driver, group_id, seeded, fake_b
):
    fake_b.short_by = 1

    with pytest.raises(EmbedderFailed) as failed:
        await run_migrate(neo4j_driver, fake_b, group_id)

    assert failed.value.code == "E3"
