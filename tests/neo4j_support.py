"""Safe connection settings for tests that need a real Neo4j (the throwaway container only).

The embedding-migration tests rewrite vectors, so they must never reach the live database.
They read NEO4J_TEST_* only (never NEO4J_URI or .env) and refuse the default Bolt port.
"""

from collections.abc import Mapping
from typing import NamedTuple
from urllib.parse import urlparse

DEFAULT_BOLT_PORT = 7687


class UnsafeTestDatabase(Exception):
    """The configured test database could be the live one."""


class Neo4jTestConnection(NamedTuple):
    uri: str
    user: str
    password: str


def _host_port(uri: str) -> tuple[str, int]:
    parsed = urlparse(uri.strip().lower().rstrip("/"))
    return parsed.hostname or "", parsed.port or DEFAULT_BOLT_PORT


def connection_from_env(environ: Mapping[str, str]) -> Neo4jTestConnection | None:
    """Return the test connection, None when unset, or raise when it looks like the live DB."""
    uri = environ.get("NEO4J_TEST_URI")
    if not uri:
        return None
    _, port = _host_port(uri)
    if port == DEFAULT_BOLT_PORT:
        raise UnsafeTestDatabase(
            f"NEO4J_TEST_URI uses the default port {DEFAULT_BOLT_PORT}"
        )
    live = environ.get("NEO4J_URI")
    if live and _host_port(live) == _host_port(uri):
        raise UnsafeTestDatabase(
            "NEO4J_TEST_URI points at the same host and port as NEO4J_URI"
        )
    return Neo4jTestConnection(
        uri=uri,
        user=environ.get("NEO4J_TEST_USER", "neo4j"),
        password=environ.get("NEO4J_TEST_PASSWORD", ""),
    )


def pipeline_connection(environ: Mapping[str, str]) -> Neo4jTestConnection | None:
    """The graphiti pipeline suite's connection: None unless RUN_PIPELINE_TESTS is set.

    That suite also needs Ollama and a slow model, so it stays opt-in. Once opted in it uses
    the same NEO4J_TEST_* settings and live-database refusal as every other Neo4j test.
    """
    if not environ.get("RUN_PIPELINE_TESTS"):
        return None
    return connection_from_env(environ)
