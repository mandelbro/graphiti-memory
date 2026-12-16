"""Shared fakes for the embedding guard and migration tests."""

import asyncio
import hashlib
from datetime import UTC, datetime

from graphiti_core.embedder.client import EmbedderClient

from src.embedding_profile.profile import (
    EmbedderIdentity,
    GroupStatus,
    MigrationProgress,
)

CONFIGURED = EmbedderIdentity("ollama", "qwen3-embedding:0.6b", 1024)
OLD = EmbedderIdentity("ollama", "nomic-embed-text", 768)


def make_status(group, state, stored=None, migration=None):
    return GroupStatus(group, state, stored, CONFIGURED, [], migration)


def make_progress(
    owner="srv-1", phase="reembed", lease_age=125.0, error=None, target=CONFIGURED
):
    return MigrationProgress(
        migration_id="m1",
        target=target,
        phase=phase,
        owner_id=owner,
        lease_age_seconds=lease_age,
        entities_done=1,
        entities_total=3,
        facts_done=0,
        facts_total=2,
        last_error=error,
        last_error_at=datetime.now(UTC) if error else None,
    )


class FakeStore:
    """Stands in for the group-status reads the guard delegates to profile.py."""

    def __init__(self, *statuses):
        self.statuses = {s.group_id: s for s in statuses}
        self.get_calls: list[str] = []
        self.list_calls = 0
        self.fail_with: Exception | None = None  # raised by every read while set
        self.on_read = None  # optional callable run in the middle of every read

    async def get_group_status(self, driver, group_id, configured, **kwargs):
        self.get_calls.append(group_id)
        if self.on_read:
            self.on_read()
        if self.fail_with:
            raise self.fail_with
        return self.statuses[group_id]

    async def list_group_statuses(self, driver, configured, **kwargs):
        self.list_calls += 1
        if self.on_read:
            self.on_read()
        if self.fail_with:
            raise self.fail_with
        return list(self.statuses.values())


class FakeClock:
    """Injected monotonic clock for the guard's 30 s cache."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeEmbedder(EmbedderClient):
    """Text-dependent vectors that survive Neo4j's float32 storage exactly.

    Every component is k / 1024 for an integer k below 1024, so a stored vector equals
    `vector(text)` bit for bit, and two different texts (or models) never collide in practice.
    """

    def __init__(self, model: str, dimension: int):
        self.model = model
        self.dimension = dimension
        self.calls: list[list[str]] = []
        self.fail_on_call: int | None = None  # 1-based call number that raises
        self.wrong_length: int | None = None  # every vector gets this length instead
        self.short_by = 0  # drop this many vectors from every reply
        self.delay = 0.0  # seconds each create_batch call takes

    def vector(self, text: str) -> list[float]:
        length = self.wrong_length or self.dimension
        digests = (
            hashlib.sha256(f"{self.model}|{text}|{i}".encode()).digest()
            for i in range(length)
        )
        return [int.from_bytes(d[:4], "big") % 1024 / 1024 for d in digests]

    async def create(self, input_data):  # type: ignore[override]
        return (await self.create_batch([str(input_data)]))[0]

    async def create_batch(self, input_data_list):  # type: ignore[override]
        self.calls.append(list(input_data_list))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail_on_call == len(self.calls):
            raise ConnectionError(f"{self.model} is unreachable")
        vectors = [self.vector(text) for text in input_data_list]
        return vectors[: len(vectors) - self.short_by]
