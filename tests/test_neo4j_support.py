"""The Neo4j test fixture must be unable to reach the live database (K2)."""

import pytest

from tests.neo4j_support import (
    UnsafeTestDatabase,
    connection_from_env,
    pipeline_connection,
)


def test_unset_test_uri_means_skip():
    assert connection_from_env({"NEO4J_URI": "bolt://localhost:7687"}) is None


def test_never_falls_back_to_live_credentials():
    env = {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "live",
    }
    assert connection_from_env(env) is None


def test_throwaway_container_is_accepted():
    env = {
        "NEO4J_TEST_URI": "bolt://localhost:7688",
        "NEO4J_TEST_USER": "neo4j",
        "NEO4J_TEST_PASSWORD": "pw",
    }
    conn = connection_from_env(env)
    assert conn is not None
    assert (conn.uri, conn.user, conn.password) == (
        "bolt://localhost:7688",
        "neo4j",
        "pw",
    )


@pytest.mark.parametrize(
    "uri",
    [
        "bolt://localhost:7687",
        "bolt://localhost",  # no port means the driver default, 7687
        "neo4j://somehost",
        "BOLT://LOCALHOST:7687/",
    ],
)
def test_default_port_is_a_hard_failure(uri):
    with pytest.raises(UnsafeTestDatabase):
        connection_from_env({"NEO4J_TEST_URI": uri})


def test_same_host_and_port_as_live_uri_is_a_hard_failure_after_normalizing():
    env = {
        "NEO4J_TEST_URI": "bolt://LocalHost:7688/",
        "NEO4J_URI": "bolt://localhost:7688",
    }
    with pytest.raises(UnsafeTestDatabase):
        connection_from_env(env)


# The graphiti pipeline suite needs Ollama and a slow model as well as Neo4j, so it is opt-in.
# Once opted in, it gets the same live-database guard as every other Neo4j test.

SAFE = {"NEO4J_TEST_URI": "bolt://localhost:7688", "NEO4J_TEST_PASSWORD": "pw"}


def test_the_pipeline_suite_stays_off_without_its_opt_in():
    assert pipeline_connection(SAFE) is None


def test_the_pipeline_suite_ignores_its_old_unguarded_variables():
    env = {"RUN_PIPELINE_TESTS": "1", "TEST_NEO4J_PASSWORD": "live"}

    assert pipeline_connection(env) is None


def test_the_pipeline_suite_refuses_the_live_database_once_opted_in():
    env = {"RUN_PIPELINE_TESTS": "1", "NEO4J_TEST_URI": "bolt://localhost:7687"}

    with pytest.raises(UnsafeTestDatabase):
        pipeline_connection(env)


def test_the_pipeline_suite_uses_the_throwaway_database_once_opted_in():
    conn = pipeline_connection({"RUN_PIPELINE_TESTS": "1", **SAFE})

    assert conn is not None
    assert conn.uri == "bolt://localhost:7688"
