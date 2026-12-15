"""Production defaults of the migration engine (spec D10, pinned once)."""

import asyncio
import inspect

from src.embedding_profile.acquire import acquire_migration
from src.embedding_profile.migration import migrate

KEYWORD_ONLY = inspect.Parameter.KEYWORD_ONLY


def defaults(fn):
    return {
        name: p.default
        for name, p in inspect.signature(fn).parameters.items()
        if p.default is not inspect.Parameter.empty
    }


def test_migrate_defaults_match_the_spec():
    found = defaults(migrate)

    assert found["batch_size"] == 64
    assert found["swap_batch_size"] == 500
    assert found["poll_interval"] == 5.0
    assert found["drain_timeout"] == 1200.0
    assert found["lease_seconds"] == 120.0
    assert found["cache_window_seconds"] == 35.0


def test_migrate_injectables_are_keyword_only_and_default_to_none_or_real_sleep():
    params = inspect.signature(migrate).parameters

    for name in (
        "sleep",
        "before_batch",
        "before_swap_batch",
        "before_flip",
        "cache_window_seconds",
        "swap_batch_size",
    ):
        assert params[name].kind is KEYWORD_ONLY, name
    for hook in ("before_batch", "before_swap_batch", "before_flip"):
        assert params[hook].default is None, hook
    assert params["sleep"].default is asyncio.sleep


def test_acquire_defaults_match_the_spec():
    found = defaults(acquire_migration)

    assert found["poll_interval"] == 5.0
    assert found["drain_timeout"] == 1200.0
    assert found["lease_seconds"] == 120.0
