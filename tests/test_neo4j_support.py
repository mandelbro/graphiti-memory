"""The Neo4j test fixture must be unable to reach the live database (K2)."""

import pytest

from tests.neo4j_support import UnsafeTestDatabase, connection_from_env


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
