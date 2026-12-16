"""E17 at config load: an embedder with no explicit dimension never starts (Revision 6, test 4a).

Spec: docs/discovery/embedding-migration.md, D2 and E17. The azure credentials are set so the
only defect is the missing dimension.
"""

import re
from pathlib import Path

import pytest
import yaml

from src.config.embedder_config import GraphitiEmbedderConfig, MissingEmbedderDimension
from src.embedding_profile.profile import identity_from_config
from src.initialization.server_setup import build_parser

pytestmark = pytest.mark.unit


def _from_cli():
    return GraphitiEmbedderConfig.from_cli_and_env(build_parser().parse_args([]))


LOADERS = [
    pytest.param(GraphitiEmbedderConfig.from_yaml_and_env, id="from_yaml_and_env"),
    pytest.param(_from_cli, id="from_cli_and_env"),
]


@pytest.fixture
def azure_embedder(provider_env, monkeypatch):
    monkeypatch.setenv("EMBEDDER_PROVIDER", "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_ENDPOINT", "https://az.test")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME", "deploy")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_API_KEY", "key")
    return provider_env


@pytest.mark.parametrize("load", LOADERS)
def test_azure_embedder_without_a_dimension_fails_config_load_naming_the_setting(
    azure_embedder, load
):
    with pytest.raises(MissingEmbedderDimension) as exc:
        load()
    message = str(exc.value)
    assert "embedder.dimension" in message
    assert "azure_openai" in message
    assert "azure_openai.local.yml" in message
    assert "native length" in message


@pytest.mark.parametrize("load", LOADERS)
def test_azure_embedder_with_a_dimension_in_the_local_override_loads(
    azure_embedder, load
):
    local = azure_embedder / "providers" / "azure_openai.local.yml"
    local.write_text(yaml.safe_dump({"embedder": {"dimension": 1536}}))
    config = load()
    assert str(identity_from_config(config)) == "text-embedding-3-small@1536"


# Protects the providers spec's credential tests (E2-E4); E17 itself specifies no order.
def test_the_credential_errors_still_win_over_the_dimension_error(
    azure_embedder, monkeypatch
):
    monkeypatch.delenv("AZURE_OPENAI_EMBEDDING_ENDPOINT")
    with pytest.raises(ValueError, match="AZURE_OPENAI_EMBEDDING_ENDPOINT"):
        GraphitiEmbedderConfig.from_yaml_and_env()


def test_shipped_azure_yaml_leaves_the_dimension_unset_and_says_it_is_required():
    path = (
        Path(__file__).resolve().parent.parent
        / "config"
        / "providers"
        / "azure_openai.yml"
    )
    text = path.read_text()
    shipped = yaml.safe_load(text)
    assert isinstance(shipped, dict)
    assert "dimension" not in shipped["embedder"]
    assert "Unset keeps native length" not in text

    block = text[text.index("\nembedder:") :]
    next_top_level = re.search(r"\n[A-Za-z_]", block[1:])
    if next_top_level:
        block = block[: next_top_level.start() + 1]
    comments = " ".join(
        line for line in block.splitlines() if line.strip().startswith("#")
    )
    assert "required" in comments
    assert "native length" in comments
