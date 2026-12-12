"""Shared fakes for the embedding guard tests."""

from datetime import UTC, datetime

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
