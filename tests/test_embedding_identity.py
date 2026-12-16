"""Embedder identity and group-state derivation (spec Batch 1, tests 1-4; D2, D3)."""

import pytest

from src.config.embedder_config import GraphitiEmbedderConfig
from src.embedding_profile.profile import (
    EmbedderIdentity,
    MissingEmbedderDimension,
    derive_state,
    identity_from_config,
)


def ident(model="qwen3-embedding:0.6b", dimension=1024, provider="ollama"):
    return EmbedderIdentity(provider=provider, model=model, dimension=dimension)


# Test 1
def test_same_space_ignores_provider():
    assert ident(provider="ollama").same_space(ident(provider="openai"))


def test_same_space_is_false_when_only_the_dimension_differs():
    assert not ident(dimension=1024).same_space(ident(dimension=768))


# Test 2
def test_model_normalization_strips_whitespace_case_and_latest():
    assert ident(model="nomic-embed-text").same_space(
        ident(model="NOMIC-embed-text:latest ")
    )


def test_quantized_variant_is_a_different_model():
    assert not ident(model="qwen3-embedding:0.6b").same_space(
        ident(model="qwen3-embedding:0.6b-q8_0")
    )


def test_str_is_model_at_dimension():
    assert str(ident()) == "qwen3-embedding:0.6b@1024"


def test_identity_from_ollama_config():
    cfg = GraphitiEmbedderConfig(
        provider="ollama",
        ollama_embedding_model="qwen3-embedding:0.6b",
        ollama_embedding_dim=768,
    )
    identity = identity_from_config(cfg)
    assert (identity.provider, str(identity)) == ("ollama", "qwen3-embedding:0.6b@768")


def test_identity_from_openai_config_uses_the_truncation_size():
    cfg = GraphitiEmbedderConfig(
        provider="openai", model="text-embedding-3-large", embedding_dim=256
    )
    identity = identity_from_config(cfg)
    assert (identity.provider, str(identity)) == (
        "openai",
        "text-embedding-3-large@256",
    )


# Test 3 (pure derivation; the lease-expiry arm runs against Neo4j, see test_embedding_state_neo4j)
@pytest.mark.parametrize(
    ("stored", "status", "has_vectors", "lease_expired", "expected"),
    [
        (None, None, False, False, "new"),
        (ident(), "active", True, False, "match"),
        (
            ident(),
            "active",
            True,
            True,
            "match",
        ),  # a stale lease never affects an active profile
        (ident(), "active", False, False, "match"),  # stamped group with no vectors yet
        (None, None, True, False, "unverified"),
        (
            ident(model="nomic-embed-text", dimension=768),
            "active",
            True,
            False,
            "mismatch",
        ),
        (ident(dimension=768), "active", True, False, "mismatch"),
        (ident(), "migrating", True, False, "migrating"),
        (ident(), "migrating", True, True, "stalled"),
        # A migration begun on a group that had no profile has no stored identity (D10.1).
        (None, "migrating", False, False, "migrating"),
        (None, "migrating", False, True, "stalled"),
    ],
)
def test_all_six_states_are_derived(
    stored, status, has_vectors, lease_expired, expected
):
    state = derive_state(
        configured=ident(),
        stored=stored,
        status=status,
        has_vectors=has_vectors,
        lease_expired=lease_expired,
    )
    assert state == expected


# Test 4 (key regression)
def test_unverified_at_the_same_size_stays_unverified():
    # Stored vectors are 1024 and the configured embedder is 1024, but with no profile
    # nothing proves they came from the same model.
    state = derive_state(
        configured=ident(dimension=1024),
        stored=None,
        status=None,
        has_vectors=True,
        lease_expired=False,
    )
    assert state == "unverified"


# Test 4a (Revision 6, E17)
def azure_config(embedding_dim):
    return GraphitiEmbedderConfig(
        provider="azure_openai",
        model="text-embedding-3-small",
        embedding_dim=embedding_dim,
        azure_openai_endpoint="https://az.test",
        azure_openai_deployment_name="deploy",
        api_key="key",
    )


def test_identity_from_azure_config_without_a_dimension_raises_e17():
    with pytest.raises(MissingEmbedderDimension) as exc:
        identity_from_config(azure_config(None))
    message = str(exc.value)
    assert "azure_openai" in message
    assert "embedder.dimension" in message
    assert "azure_openai.local.yml" in message
    assert "native length" in message


def test_identity_from_azure_config_with_a_dimension_is_resolved():
    assert (
        str(identity_from_config(azure_config(1536))) == "text-embedding-3-small@1536"
    )
