"""The graphiti-memory-embeddings CLI without a database (spec D12 CLI block; tests 39, 40, E14).

Contract pinned here:
- stdout: line 1 `embedder: <provider> <model>@<dim>`, line 2 `neo4j: <uri without userinfo>`,
  then the command's report. stderr: one `error: ...` line per refusal or failure.
- Usage errors (argparse, E14 parse-time) exit 2 BEFORE the header: nothing is resolved yet.
- A write without --yes prints the header, then exits 2 without touching the graph.
- Exit 2 = refused, nothing written. Exit 1 = failed while running. Exit 0 = done or no-op.
- The CLI module imports the engine entry points by name (ensure_schema, get_group_status,
  list_group_statuses, plan, migrate, stamp, abort), so these tests replace them at that boundary.
"""

import subprocess
import sys
from unittest.mock import AsyncMock

import pytest

from src.embedding_profile import cli
from src.embedding_profile.leases import (
    CommunityNodesPresent,
    DrainTimeout,
    MigrationBusy,
    NothingToAbort,
    Superseded,
    SwapInProgress,
)
from src.embedding_profile.migration import EmbedderFailed, MigrationPlan
from src.embedding_profile.stamp import (
    IdentityConflict,
    SamplesMismatch,
    SizeContradiction,
    SizeQueryTimeout,
)
from tests.embedding_fakes import CONFIGURED, OLD, make_status
from tests.embeddings_cli_helpers import (
    HEADER,
    SECRET,
    USERINFO,
    stamp_result,
    stored_status,
    untouchable_runtime,
)

WRITES_WITHOUT_YES = [
    ["stamp", "--group", "g", "--from-config"],
    ["stamp", "--group", "g", "--model", "m", "--dimension", "8"],
    ["migrate", "--group", "g"],
    ["migrate", "--all"],
    ["abort", "--group", "g"],
]

USAGE_ERRORS = [
    ["stamp", "--group", "g", "--all", "--from-config", "--yes"],
    ["stamp", "--from-config", "--yes"],
    ["stamp", "--group", "g", "--yes"],
    [
        "stamp",
        "--group",
        "g",
        "--from-config",
        "--model",
        "m",
        "--dimension",
        "8",
        "--yes",
    ],
    ["stamp", "--group", "g", "--model", "m", "--yes"],
    ["stamp", "--group", "g", "--from-config", "--yes", "--dry-run"],
    ["stamp", "--group", "g", "--model", "m", "--dimension", "0", "--yes"],
    ["stamp", "--group", "g", "--model", "m", "--dimension", "-3", "--yes"],
    ["stamp", "--group", "g", "--model", "m", "--dimension", "x", "--yes"],
    ["migrate", "--group", "g", "--all", "--yes"],
    ["migrate", "--yes"],
    ["migrate", "--group", "g", "--all", "--dry-run"],
    ["migrate", "--group", "g", "--batch-size", "0", "--yes"],
    ["migrate", "--group", "g", "--batch-size", "-1", "--yes"],
    ["migrate", "--group", "g", "--batch-size", "abc", "--yes"],
    ["migrate", "--all", "--takeover", "--yes"],
    ["abort", "--yes"],
    ["abort", "--all", "--yes"],
    ["nonsense"],
    [],
]

EXIT_TABLE = [
    ("migrate", MigrationBusy("group g is already being migrated"), 2, "E2"),
    ("migrate", SwapInProgress("group g is swapping"), 2, "E13"),
    ("migrate", CommunityNodesPresent("group g has 1 Community node(s)"), 2, "E15"),
    ("migrate", EmbedderFailed("embedder unreachable"), 1, "E3"),
    ("migrate", EmbedderFailed("wrong vector length", code="E4"), 1, "E4"),
    ("migrate", DrainTimeout("writers did not drain"), 1, "E12"),
    ("migrate", Superseded("migration m1 of group g was superseded (E16)"), 1, "E16"),
    ("stamp", MigrationBusy("group g is migrating; stamp refused"), 2, "E2"),
    ("stamp", IdentityConflict("E8 different identity"), 2, "E8"),
    ("stamp", SizeContradiction("E5 sizes disagree"), 2, "E5"),
    ("stamp", SamplesMismatch("E5b stored vectors were not written by x"), 2, "E5b"),
    ("stamp", SizeQueryTimeout("E10 size query timed out"), 2, "E10"),
    ("abort", NothingToAbort("nothing to abort in group g"), 2, "E7"),
    ("abort", SwapInProgress("group g is swapping"), 2, "E13"),
    ("abort", MigrationBusy("group g is already being migrated"), 2, "E2"),
    ("migrate", RuntimeError("boom"), 1, "error"),
    ("migrate", ConnectionError("unable to connect to the database"), 1, "error"),
    ("stamp", ConnectionError("unable to connect to the database"), 1, "error"),
    ("abort", ConnectionError("unable to connect to the database"), 1, "error"),
]

COMMANDS = {
    "migrate": ["migrate", "--group", "g", "--yes"],
    "stamp": ["stamp", "--group", "g", "--from-config", "--yes"],
    "abort": ["abort", "--group", "g", "--yes"],
}


@pytest.fixture
def engine(monkeypatch):
    """Replaces the CLI's engine entry points; each succeeds unless a test sets side_effect."""
    plan = MigrationPlan("g", OLD, CONFIGURED, 3, 2, None)
    stubs = {
        "ensure_schema": AsyncMock(return_value=None),
        "get_group_status": AsyncMock(return_value=stored_status("g")),
        "list_group_statuses": AsyncMock(return_value=[stored_status("g")]),
        "plan": AsyncMock(return_value=plan),
        "migrate": AsyncMock(return_value=make_status("g", "match", CONFIGURED)),
        "stamp": AsyncMock(return_value=stamp_result(written=True)),
        "abort": AsyncMock(return_value=stored_status("g")),
    }
    for name, stub in stubs.items():
        monkeypatch.setattr(cli, name, stub)
    return stubs


@pytest.mark.parametrize("argv", WRITES_WITHOUT_YES, ids=lambda a: " ".join(a))
def test_a_write_without_yes_prints_the_header_then_exits_2_and_touches_nothing(
    argv, capsys
):
    runtime = untouchable_runtime()

    code = cli.main(argv, runtime=runtime)

    seen = capsys.readouterr()
    assert code == 2
    assert tuple(seen.out.splitlines()[:2]) == HEADER
    assert seen.err.startswith("E14: ")
    assert "--yes" in seen.err
    runtime.driver.execute_query.assert_not_awaited()
    runtime.driver.transaction.assert_not_awaited()
    assert runtime.embedder.calls == []


@pytest.mark.parametrize(
    "argv", USAGE_ERRORS, ids=lambda a: " ".join(a) or "no command"
)
def test_a_usage_error_exits_2_and_touches_nothing(argv):
    runtime = untouchable_runtime()

    code = cli.main(argv, runtime=runtime)

    assert code == 2
    runtime.driver.execute_query.assert_not_awaited()
    assert runtime.embedder.calls == []


def test_the_header_strips_the_uri_userinfo_and_no_secret_reaches_any_stream(capsys):
    cli.main(["migrate", "--group", "g"], runtime=untouchable_runtime())
    cli.main(["nonsense"], runtime=untouchable_runtime())

    seen = capsys.readouterr()
    for text in (seen.out, seen.err):
        assert SECRET not in text
        assert USERINFO not in text


@pytest.mark.parametrize(
    ("command", "error", "code", "prefix"),
    EXIT_TABLE,
    ids=[f"{c}-{type(e).__name__}-{p}" for c, e, x, p in EXIT_TABLE],
)
def test_each_failure_class_maps_to_its_exit_code_and_error_code_with_one_stderr_line(
    engine, command, error, code, prefix, capsys
):
    engine[command].side_effect = error

    result = cli.main(COMMANDS[command], runtime=untouchable_runtime())

    seen = capsys.readouterr()
    assert result == code
    assert seen.err.startswith(f"{prefix}: ")  # its code, or `error:` when unexpected
    assert str(error) in seen.err  # the exception's own message, nothing invented
    assert len(seen.err.strip().splitlines()) == 1
    assert "Traceback" not in seen.err
    assert SECRET not in seen.err + seen.out


def test_a_run_that_succeeds_exits_0_and_reports_the_new_state(engine, capsys):
    code = cli.main(COMMANDS["migrate"], runtime=untouchable_runtime())

    assert code == 0
    assert "match" in capsys.readouterr().out


def test_migrating_a_group_with_nothing_to_do_exits_0(engine, capsys):
    engine["get_group_status"].return_value = make_status("g", "match", CONFIGURED)

    code = cli.main(COMMANDS["migrate"], runtime=untouchable_runtime())

    assert code == 0
    assert "nothing to migrate" in capsys.readouterr().out.lower()
    engine["migrate"].assert_not_awaited()


def test_the_schema_is_ensured_before_a_write_and_never_on_a_read_only_command(engine):
    cli.main(COMMANDS["migrate"], runtime=untouchable_runtime())
    ensured_for_the_write = engine["ensure_schema"].await_count
    for argv in (
        ["migrate", "--group", "g", "--dry-run"],
        ["stamp", "--group", "g", "--from-config", "--dry-run"],
        ["status"],
    ):
        cli.main(argv, runtime=untouchable_runtime())

    assert ensured_for_the_write == 1
    assert engine["ensure_schema"].await_count == 1


def test_a_dry_run_wins_over_yes_and_runs_no_engine_write(engine):
    code = cli.main(
        ["migrate", "--group", "g", "--dry-run", "--yes"], runtime=untouchable_runtime()
    )

    assert code == 0
    engine["migrate"].assert_not_awaited()
    engine["ensure_schema"].assert_not_awaited()


def test_takeover_and_batch_size_reach_the_engine_for_one_group(engine):
    cli.main(
        ["migrate", "--group", "g", "--takeover", "--yes", "--batch-size", "7"],
        runtime=untouchable_runtime(),
    )

    kwargs = engine["migrate"].await_args.kwargs
    assert kwargs["takeover"] is True
    assert kwargs["batch_size"] == 7
    assert kwargs["owner_id"]


def test_every_invocation_uses_a_fresh_owner_id(engine):
    cli.main(COMMANDS["migrate"], runtime=untouchable_runtime())
    cli.main(COMMANDS["migrate"], runtime=untouchable_runtime())

    first, second = (c.kwargs["owner_id"] for c in engine["migrate"].await_args_list)
    assert first != second


def test_python_dash_m_runs_the_module_and_reports_usage_errors_as_exit_2():
    base = [sys.executable, "-m", "src.embedding_profile.cli"]
    help_run = subprocess.run(base + ["--help"], capture_output=True, text=True)
    bad_run = subprocess.run(base + ["migrate"], capture_output=True, text=True)

    assert help_run.returncode == 0
    assert bad_run.returncode == 2
