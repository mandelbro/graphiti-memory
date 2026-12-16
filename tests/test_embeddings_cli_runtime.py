"""The CLI's real Runtime builder: the configured embedder is the server's, secrets stay out of
output, E17 is a clean exit 2, and the driver is always closed (spec D12 CLI block, Revision 16).

The injected Runtime used elsewhere bypasses this path, which is where "migrate always targets
the configured embedder" could silently break; so these tests run it for real, with only the
Neo4j driver class replaced.
"""

import os
from unittest.mock import AsyncMock

import pytest

from src.config.embedder_config import GraphitiEmbedderConfig
from src.embedding_profile import cli
from src.embedding_profile.profile import identity_from_config
from src.initialization.server_setup import build_parser
from tests.embeddings_cli_helpers import SECRET

pytestmark = pytest.mark.unit

NEO4J_PASSWORD = "neo4j-" + SECRET
EMBEDDER_KEY = "embedder-" + SECRET
UNREACHABLE_URI = (
    "bolt://127.0.0.1:1"  # never the live :7687; nothing may connect here either
)


DOTENV_CALLS: list = []  # records cli.load_dotenv calls; the real one would read the user's .env


class StubNeo4jDriver:
    instances: list["StubNeo4jDriver"] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.close = AsyncMock()
        self.execute_query = AsyncMock(return_value=([], None, None))
        StubNeo4jDriver.instances = [*StubNeo4jDriver.instances, self]


@pytest.fixture(autouse=True)
def no_real_dotenv(monkeypatch):
    """Every test here runs with a recording no-op loader: the repo's real .env holds live
    credentials and the :7687 URI, and this process must never read it."""
    DOTENV_CALLS.clear()
    monkeypatch.setattr(
        cli, "load_dotenv", lambda *args, **kwargs: DOTENV_CALLS.append((args, kwargs))
    )


@pytest.fixture
def real_runtime(provider_env, monkeypatch):
    """Isolated provider config, an openai embedder with a local override, and a stub driver class."""
    StubNeo4jDriver.instances = []
    monkeypatch.setattr(cli, "Neo4jDriver", StubNeo4jDriver)
    monkeypatch.setenv("NEO4J_URI", UNREACHABLE_URI)
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", NEO4J_PASSWORD)
    monkeypatch.setenv("EMBEDDER_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", EMBEDDER_KEY)
    (provider_env / "providers" / "openai.local.yml").write_text(
        "embedder:\n  model: custom-embed-3\n  dimension: 512\n"
    )
    return provider_env


def server_identity():
    """What the server's own startup path resolves for the embedder."""
    args = build_parser().parse_args([])
    return identity_from_config(GraphitiEmbedderConfig.from_cli_and_env(args))


def test_the_real_runtime_targets_the_embedder_the_server_resolves(real_runtime):
    runtime = cli.build_runtime()

    assert runtime.configured == server_identity()
    assert (runtime.configured.model, runtime.configured.dimension) == (
        "custom-embed-3",
        512,
    )
    assert runtime.neo4j_uri == UNREACHABLE_URI
    assert runtime.engine_options == {}  # the test seam is never set in production
    assert StubNeo4jDriver.instances[0].kwargs["password"] == NEO4J_PASSWORD


def test_a_successful_run_prints_the_resolved_header_leaks_nothing_and_closes_the_driver(
    real_runtime, capsys
):
    code = cli.main(["status"])

    seen = capsys.readouterr()
    lines = seen.out.splitlines()
    assert code == 0
    assert lines[0] == f"embedder: openai {server_identity()}"
    assert lines[1] == f"neo4j: {UNREACHABLE_URI}"
    for text in (seen.out, seen.err):
        assert NEO4J_PASSWORD not in text
        assert EMBEDDER_KEY not in text
    StubNeo4jDriver.instances[0].close.assert_awaited_once()


def test_an_unexpected_failure_is_one_stderr_line_without_secrets_and_still_closes_the_driver(
    real_runtime, monkeypatch, capsys
):
    monkeypatch.setattr(
        cli, "list_group_statuses", AsyncMock(side_effect=ConnectionError("db down"))
    )

    code = cli.main(["status"])

    seen = capsys.readouterr()
    assert code == 1
    assert seen.err.startswith("error: ")
    assert "db down" in seen.err
    assert len(seen.err.strip().splitlines()) == 1
    assert "Traceback" not in seen.err
    for text in (seen.out, seen.err):
        assert NEO4J_PASSWORD not in text
        assert EMBEDDER_KEY not in text
    StubNeo4jDriver.instances[0].close.assert_awaited_once()


def test_azure_without_a_dimension_exits_2_naming_the_provider_and_connects_to_nothing(
    provider_env, monkeypatch, capsys
):
    StubNeo4jDriver.instances = []
    monkeypatch.setattr(cli, "Neo4jDriver", StubNeo4jDriver)
    monkeypatch.setenv("NEO4J_URI", UNREACHABLE_URI)
    monkeypatch.setenv("EMBEDDER_PROVIDER", "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME", "embed")
    monkeypatch.setenv("OPENAI_API_KEY", EMBEDDER_KEY)

    code = cli.main(["status"])

    seen = capsys.readouterr()
    assert code == 2
    assert seen.err.startswith("E17: ")
    assert "azure_openai" in seen.err
    assert "dimension" in seen.err
    assert len(seen.err.strip().splitlines()) == 1
    assert "Traceback" not in seen.err
    assert EMBEDDER_KEY not in seen.out + seen.err
    assert StubNeo4jDriver.instances == []


def test_the_real_runtime_has_no_llm_requirements(real_runtime, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("EMBEDDER_PROVIDER", "ollama")

    runtime = cli.build_runtime()

    assert runtime.configured.provider == "ollama"  # no LLM key needed or validated
    assert os.environ.get("OPENAI_API_KEY") is None  # nothing refilled the deleted key
    assert (
        len(DOTENV_CALLS) == 1
    )  # and the loader that could have is the recording no-op


class ForbiddenNeo4jDriver:
    def __init__(self, **kwargs):
        raise AssertionError(f"a connection was opened to {kwargs.get('uri')}")


def test_a_write_without_yes_is_refused_before_any_connection_is_opened(
    real_runtime, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "Neo4jDriver", ForbiddenNeo4jDriver)

    code = cli.main(["migrate", "--group", "g"])

    seen = capsys.readouterr()
    assert code == 2
    assert seen.err.startswith("E14: ")
    assert "--yes" in seen.err
    for text in (seen.out, seen.err):
        assert NEO4J_PASSWORD not in text
        assert EMBEDDER_KEY not in text


def test_no_driver_in_this_file_ever_targets_the_live_database(real_runtime):
    cli.main(["status"])

    assert StubNeo4jDriver.instances
    for driver in StubNeo4jDriver.instances:
        assert ":7687" not in str(driver.kwargs.get("uri"))
        assert driver.kwargs.get("uri") == UNREACHABLE_URI


def test_dotenv_is_loaded_for_a_built_runtime_like_the_server_does(real_runtime):
    cli.main(["status"])

    assert len(DOTENV_CALLS) == 1


def test_dotenv_is_not_loaded_when_a_runtime_is_injected(real_runtime):
    from tests.embeddings_cli_helpers import untouchable_runtime

    cli.main(["migrate", "--group", "g"], runtime=untouchable_runtime())

    assert DOTENV_CALLS == []
