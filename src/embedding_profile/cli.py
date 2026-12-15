"""The `graphiti-memory-embeddings` CLI: status, stamp, migrate and abort (spec D12, Revision 17).

Output: stdout opens with `embedder: <provider> <model>@<dim>` and `neo4j: <uri>` (userinfo
stripped, never credentials), then one line per group saying what happened to it, refused groups
included. A refusal or failure also goes to stderr as one line that starts with its error code
(`E5b: stored vectors were not written by ...`), or with `error:` when it is unexpected.
Usage errors keep argparse's own message and carry no code.

Exit codes: 0 done or nothing to do; 2 refused with nothing written (usage, a write without
`--yes` (E14), E2, E5, E5b, E7, E8, E10, E13, E15, E17); 1 failed while running (E3, E4, E12, E16 and
anything unexpected). Usage errors exit before the header, since nothing is resolved yet.

`--all` runs the groups one after another. A refused group is reported and the run continues; a
run-time failure stops the remaining groups. The final code is 1 if any group failed, else 2 if
any was refused, else 0. Groups with nothing to do, and a live `migrating` group, are skipped.
"""

import argparse
import asyncio
import dataclasses
import sys
import uuid
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv
from graphiti_core.driver.neo4j_driver import Neo4jDriver

from src.config.database_config import Neo4jConfig
from src.config.embedder_config import (
    GraphitiEmbedderConfig,
    MissingEmbedderDimension,
)
from src.embedding_profile.abort import abort
from src.embedding_profile.leases import (
    CommunityNodesPresent,
    DrainTimeout,
    MigrationBusy,
    NothingToAbort,
    Superseded,
    SwapInProgress,
)
from src.embedding_profile.migration import EmbedderFailed, MigrationPlan, migrate, plan
from src.embedding_profile.profile import (
    EmbedderIdentity,
    GroupStatus,
    ensure_schema,
    get_group_status,
    identity_from_config,
    list_group_statuses,
)
from src.embedding_profile.stamp import (
    IdentityConflict,
    SamplesMismatch,
    SizeContradiction,
    SizeQueryTimeout,
    StampResult,
    stamp,
)

_REFUSALS = (
    MigrationBusy,
    SwapInProgress,
    CommunityNodesPresent,
    NothingToAbort,
    IdentityConflict,
    SizeContradiction,
    SamplesMismatch,
    SizeQueryTimeout,
)


@dataclass
class Runtime:
    driver: Any
    embedder: Any
    configured: EmbedderIdentity
    neo4j_uri: str
    engine_options: dict[str, Any] = field(default_factory=dict)  # tests only
    neo4j: Neo4jConfig | None = field(default=None, repr=False)


def _connect(neo4j: Neo4jConfig) -> Neo4jDriver:
    return Neo4jDriver(uri=neo4j.uri, user=neo4j.user, password=neo4j.password)


def build_runtime(*, connect: bool = True) -> Runtime:
    """The server's embedder resolution (no LLM role) and Neo4j settings, after loading .env."""
    load_dotenv()
    embedder_config = GraphitiEmbedderConfig.from_yaml_and_env()
    configured = identity_from_config(embedder_config)
    embedder = embedder_config.create_client()
    neo4j = Neo4jConfig.from_env()
    driver = _connect(neo4j) if connect else None
    return Runtime(driver, embedder, configured, neo4j.uri, neo4j=neo4j)


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text} is not a positive integer")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="graphiti-memory-embeddings")
    commands = parser.add_subparsers(dest="command", required=True)

    status_cmd = commands.add_parser("status", help="show each group's embedder state")
    status_cmd.add_argument("--group")
    status_cmd.add_argument("--probe", action="store_true")

    stamp_cmd = commands.add_parser(
        "stamp", help="record which embedder wrote the vectors"
    )
    _group_or_all(stamp_cmd)
    source = stamp_cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--from-config", action="store_true")
    source.add_argument("--model")
    stamp_cmd.add_argument("--dimension", type=_positive_int)
    stamp_cmd.add_argument("--provider")
    stamp_cmd.add_argument("--force", action="store_true")
    mode = stamp_cmd.add_mutually_exclusive_group()
    mode.add_argument("--yes", action="store_true")
    mode.add_argument("--dry-run", action="store_true")

    migrate_cmd = commands.add_parser(
        "migrate", help="re-embed with the configured embedder"
    )
    _group_or_all(migrate_cmd)
    migrate_cmd.add_argument("--dry-run", action="store_true")
    migrate_cmd.add_argument("--batch-size", type=_positive_int, default=64)
    migrate_cmd.add_argument("--takeover", action="store_true")
    migrate_cmd.add_argument("--yes", action="store_true")

    abort_cmd = commands.add_parser("abort", help="abandon a stalled migration")
    abort_cmd.add_argument("--group", required=True)
    abort_cmd.add_argument("--yes", action="store_true")
    return parser


def _group_or_all(command: argparse.ArgumentParser) -> None:
    target = command.add_mutually_exclusive_group(required=True)
    target.add_argument("--group")
    target.add_argument("--all", action="store_true")


def _validated(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.command == "migrate" and args.all and args.takeover:
        parser.error("--takeover applies to one group: use --group")
    if args.command == "stamp" and args.model and not args.dimension:
        parser.error("--model needs --dimension")
    if args.command == "stamp" and args.dimension and not args.model:
        parser.error("--dimension needs --model")


def _strip_userinfo(uri: str) -> str:
    parts = urlsplit(uri)
    return urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[-1]))


def _one_line(text: object) -> str:
    return " ".join(str(text).split())


class _Refusal(Exception):
    """A refusal whose text already starts with its code (a dry run's StampResult.refusal)."""


_CODES: dict[type[Exception], str] = {
    MigrationBusy: "E2",
    SwapInProgress: "E13",
    CommunityNodesPresent: "E15",
    NothingToAbort: "E7",
    IdentityConflict: "E8",
    SizeContradiction: "E5",
    SamplesMismatch: "E5b",
    SizeQueryTimeout: "E10",
    DrainTimeout: "E12",
    Superseded: "E16",
    MissingEmbedderDimension: "E17",
}


def _code_of(exc: Exception) -> str | None:
    if isinstance(exc, EmbedderFailed):
        return exc.code
    return next((_CODES[c] for c in type(exc).__mro__ if c in _CODES), None)


def _describe(exc: Exception) -> str:
    """The one stderr line: `<code>: <engine message>`, or `error: ...` when unexpected."""
    message = _one_line(exc)
    if isinstance(exc, _Refusal):
        return message
    if code := _code_of(exc):
        return f"{code}: {message}"
    if type(exc).__module__.startswith("src."):
        return f"error: {message}"
    return f"error: {type(exc).__name__}: {message}"


def _error(line: str) -> None:
    print(line, file=sys.stderr)


def _writes_without_yes(args: argparse.Namespace) -> bool:
    if args.command == "abort":
        return not args.yes
    if args.command in ("stamp", "migrate"):
        return not (args.yes or args.dry_run)
    return False


def _exit_code(exc: Exception) -> int:
    refused = (*_REFUSALS, _Refusal, MissingEmbedderDimension)
    return 2 if isinstance(exc, refused) else 1


def _report(exc: Exception) -> int:
    _error(_describe(exc))
    return _exit_code(exc)


def _line(group: str, text: str) -> None:
    print(f"{group}: {text}")


async def _groups(args: argparse.Namespace, runtime: Runtime) -> list[GroupStatus]:
    if args.all:
        return await list_group_statuses(runtime.driver, runtime.configured)
    return [await get_group_status(runtime.driver, args.group, runtime.configured)]


class _Tally:
    """Folds per-group outcomes into the final exit code (1 beats 2 beats 0)."""

    def __init__(self) -> None:
        self.code = 0

    def refused(self, group: str, exc: Exception) -> None:
        _line(group, f"refused: {_one_line(exc)}")
        _error(_describe(exc))
        self.code = self.code or 2

    def failed(self, group: str, exc: Exception) -> int:
        _line(group, f"failed: {_one_line(exc)}")
        _report(exc)
        return 1


def _plan_text(found: MigrationPlan) -> str:
    source = "no recorded embedder" if found.source is None else str(found.source)
    text = (
        f"re-embed {source} -> {found.target}: "
        f"{found.entities} entities and {found.facts} facts"
    )
    if found.estimated_seconds is not None:
        text += f", about {found.estimated_seconds:.0f} s"
    return text


async def _status(args: argparse.Namespace, runtime: Runtime) -> int:
    if args.group:
        statuses = [
            await get_group_status(
                runtime.driver, args.group, runtime.configured, probe=args.probe
            )
        ]
    else:
        statuses = await list_group_statuses(
            runtime.driver, runtime.configured, probe=args.probe
        )
    for status in statuses:
        stored = "no recorded embedder" if status.stored is None else status.stored
        _line(status.group_id, f"{status.state} (stored: {stored})")
        if status.migration is not None:
            progress = status.migration
            _line(
                status.group_id,
                f"  {progress.phase} by {progress.owner_id}, "
                f"{progress.entities_done}/{progress.entities_total} entities, "
                f"{progress.facts_done}/{progress.facts_total} facts",
            )
        if args.probe:
            _line(
                status.group_id,
                f"  sizes: {', '.join(map(str, status.stored_dimensions))}",
            )
    return 0


async def _migrate_one(
    args: argparse.Namespace, runtime: Runtime, status: GroupStatus, schema: list[bool]
) -> None:
    if not schema:
        await ensure_schema(runtime.driver)
        schema.append(True)
    done = await migrate(
        runtime.driver,
        runtime.embedder,
        status.group_id,
        runtime.configured,
        owner_id=args.owner_id,
        takeover=args.takeover,
        batch_size=args.batch_size,
        **runtime.engine_options,
    )
    _line(status.group_id, f"migrated, now {done.state}")


async def _migrate(args: argparse.Namespace, runtime: Runtime) -> int:
    tally = _Tally()
    schema: list[bool] = []
    for status in await _groups(args, runtime):
        group = status.group_id
        if status.state in ("match", "new"):
            _line(group, "nothing to migrate (skipped)")
        elif args.all and status.state == "migrating":
            _line(
                group, "skipped: a live migration owns it; use --group with --takeover"
            )
        elif args.dry_run:
            found = await plan(
                runtime.driver,
                runtime.embedder,
                group,
                runtime.configured,
                estimate=True,
            )
            _line(group, _plan_text(found))
        else:
            try:
                await _migrate_one(args, runtime, status, schema)
            except _REFUSALS as exc:
                tally.refused(group, exc)
            except Exception as exc:
                return tally.failed(group, exc)
    return tally.code


def _stamp_identity(args: argparse.Namespace, runtime: Runtime) -> EmbedderIdentity:
    if args.from_config:
        return runtime.configured
    return EmbedderIdentity(
        args.provider or runtime.configured.provider, args.model, args.dimension
    )


def _ratio(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _stamp_text(group: str, result: StampResult) -> None:
    _line(group, f"sizes: {', '.join(map(str, result.sizes)) or 'none'}")
    _line(group, f"samples: {result.samples}")
    _line(group, f"min: {_ratio(result.min_cosine)}")
    _line(group, f"median: {_ratio(result.median_cosine)}")
    _line(group, f"sample check: {result.sample_check}")


async def _stamp(args: argparse.Namespace, runtime: Runtime) -> int:
    tally = _Tally()
    identity = _stamp_identity(args, runtime)
    ensured = False
    for status in await _groups(args, runtime):
        group = status.group_id
        if args.all and status.state != "unverified":
            _line(group, f"skipped: {status.state}, not unverified")
            continue
        try:
            if not args.dry_run and not ensured:
                await ensure_schema(runtime.driver)
                ensured = True
            result = await stamp(
                runtime.driver,
                runtime.embedder,
                group,
                identity,
                configured=runtime.configured,
                from_config=args.from_config,
                force=args.force,
                dry_run=args.dry_run,
            )
        except _REFUSALS as exc:
            tally.refused(group, exc)
            continue
        except Exception as exc:
            return tally.failed(group, exc)
        if args.dry_run:
            _stamp_text(group, result)
        if result.refusal:
            tally.refused(group, _Refusal(result.refusal))
        elif result.written:
            _line(group, f"stamped {identity}, now {result.status.state}")
    return tally.code


async def _abort(args: argparse.Namespace, runtime: Runtime) -> int:
    await ensure_schema(runtime.driver)
    status = await abort(runtime.driver, args.group, runtime.configured)
    _line(args.group, f"aborted, now {status.state}")
    return 0


_COMMANDS: dict[str, Callable[[argparse.Namespace, Runtime], Awaitable[int]]] = {
    "status": _status,
    "stamp": _stamp,
    "migrate": _migrate,
    "abort": _abort,
}


def _print_header(runtime: Runtime) -> None:
    print(f"embedder: {runtime.configured.provider} {runtime.configured}")
    print(f"neo4j: {_strip_userinfo(runtime.neo4j_uri)}")


async def run(argv: Sequence[str] | None, *, runtime: Runtime | None = None) -> int:
    parser = _parser()
    try:
        args = parser.parse_args(argv)
        _validated(parser, args)
    except SystemExit as stop:
        return int(stop.code or 0)
    args.owner_id = f"cli-{uuid.uuid4().hex}"
    owned = runtime is None
    try:
        if runtime is None:
            runtime = build_runtime(connect=False)
        _print_header(runtime)
        if _writes_without_yes(args):
            _error(
                f"E14: {args.command} writes to the graph: pass --yes (or --dry-run)"
            )
            return 2
        if owned and runtime.neo4j is not None:
            runtime = dataclasses.replace(runtime, driver=_connect(runtime.neo4j))
        return await _COMMANDS[args.command](args, runtime)
    except ValueError as exc:
        if runtime is None:  # the configuration did not load: E17, or another refusal
            _error(_describe(exc))
            return 2
        return _report(exc)
    except Exception as exc:
        return _report(exc)
    finally:
        if owned and runtime is not None and runtime.driver is not None:
            await runtime.driver.close()


def main(argv: Sequence[str] | None = None, *, runtime: Runtime | None = None) -> int:
    return asyncio.run(run(argv, runtime=runtime))


if __name__ == "__main__":
    sys.exit(main())
