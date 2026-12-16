"""Shared fixtures and builders for the graphiti-memory-embeddings CLI tests."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

from src.embedding_profile.cli import Runtime
from src.embedding_profile.stamp import StampResult
from tests.embedding_fakes import CONFIGURED, OLD, FakeEmbedder, make_status

# A sentinel that must never appear in any output; built in pieces so it is plainly test data.
SECRET = "sentinel-" + "credential"
USERINFO = f"neo4j:{SECRET}@"
URI_WITH_USERINFO = f"bolt://{USERINFO}db.example:7687"
HOST_ONLY = "bolt://db.example:7687"
HEADER = (f"embedder: {CONFIGURED.provider} {CONFIGURED}", f"neo4j: {HOST_ONLY}")


def untouchable_runtime(uri=URI_WITH_USERINFO) -> Runtime:
    """A runtime whose driver fails the test if anything reads or writes the graph."""
    driver = SimpleNamespace(
        execute_query=AsyncMock(side_effect=AssertionError("the graph was touched")),
        transaction=AsyncMock(side_effect=AssertionError("the graph was touched")),
    )
    embedder = FakeEmbedder(CONFIGURED.model, CONFIGURED.dimension)
    return Runtime(
        driver=driver, embedder=embedder, configured=CONFIGURED, neo4j_uri=uri
    )


def stamp_result(*, refusal=None, written=False) -> StampResult:
    return StampResult(
        status=make_status("g", "unverified"),
        sizes=[CONFIGURED.dimension],
        samples=8,
        min_cosine=0.99,
        median_cosine=1.0,
        sample_check="failed" if refusal else "passed",
        written=written,
        refusal=refusal,
    )


def stored_status(group, state="mismatch"):
    return make_status(group, state, stored=OLD)


def foreign_embedder() -> FakeEmbedder:
    """Another model with the configured dimension: same-size vectors the sample check must refuse (E5b)."""
    return FakeEmbedder("foreign-model", CONFIGURED.dimension)
