"""The default Ollama embedder is qwen3-embedding:0.6b at 1024 (spec Batch 8, tests 41 and 42).

Every config here comes from the `provider_env` fixture's temp config dir: the committed YAML
files only, with the provider environment variables cleared. The repo's real `*.local.yml` and
`.env` are never read, and nothing in these paths loads dotenv.
"""

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from src.config import embedder_config
from src.config.embedder_config import GraphitiEmbedderConfig
from src.embedding_profile.profile import EmbedderIdentity, identity_from_config
from src.initialization import server_setup
from src.initialization.server_setup import build_parser

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parent.parent
QWEN = EmbedderIdentity("ollama", "qwen3-embedding:0.6b", 1024)


def test_41a_the_code_defaults_are_qwen_at_1024():
    config = GraphitiEmbedderConfig(provider="ollama")

    assert identity_from_config(config) == QWEN
    assert str(identity_from_config(config)) == "qwen3-embedding:0.6b@1024"


def test_41b_with_no_yaml_value_no_flag_and_no_env_the_resolved_embedder_is_qwen(
    provider_env,
):
    (provider_env / "providers" / "ollama.yml").write_text("llm:\n  model: x\n")

    from_env = identity_from_config(GraphitiEmbedderConfig.from_yaml_and_env())
    from_cli = identity_from_config(
        GraphitiEmbedderConfig.from_cli_and_env(build_parser().parse_args([]))
    )

    assert from_env == QWEN
    assert from_cli == QWEN


def test_41c_the_shipped_ollama_yml_resolves_to_qwen_at_1024(provider_env):
    config = GraphitiEmbedderConfig.from_yaml_and_env()

    assert identity_from_config(config) == QWEN


def test_41d_a_local_yml_or_an_env_var_still_wins(provider_env, monkeypatch):
    (provider_env / "providers" / "ollama.local.yml").write_text(
        "embedder:\n  model: nomic-embed-text\n  dimension: 768\n"
    )
    assert identity_from_config(GraphitiEmbedderConfig.from_yaml_and_env()) == (
        EmbedderIdentity("ollama", "nomic-embed-text", 768)
    )

    monkeypatch.setenv("OLLAMA_EMBEDDING_MODEL", "other-model")
    monkeypatch.setenv("OLLAMA_EMBEDDING_DIM", "512")
    assert identity_from_config(GraphitiEmbedderConfig.from_yaml_and_env()) == (
        EmbedderIdentity("ollama", "other-model", 512)
    )


def test_41e_the_server_flags_name_the_new_defaults_and_share_one_constant():
    help_text = build_parser().format_help()

    assert "qwen3-embedding:0.6b" in help_text
    assert "(default: 1024)" in help_text
    assert "nomic-embed-text" not in help_text
    assert server_setup.DEFAULT_EMBEDDER_MODEL == embedder_config.DEFAULT_EMBEDDER_MODEL


def shipped_embedder_section() -> dict[str, Any]:
    document = cast(
        dict[str, Any],
        yaml.safe_load((REPO / "config/providers/ollama.yml").read_text()),
    )
    return cast(dict[str, Any], document["embedder"])


def test_41f_the_shipped_yml_names_qwen_at_1024():
    section = shipped_embedder_section()

    assert (section["model"], section["dimension"]) == ("qwen3-embedding:0.6b", 1024)


def test_42_the_shipped_embedder_section_has_no_model_parameters():
    assert "model_parameters" not in shipped_embedder_section()


def test_43a_the_shipped_compose_file_names_the_new_default():
    compose = cast(dict, yaml.safe_load((REPO / "docker-compose.yml").read_text()))
    lines = [
        line
        for service in compose["services"].values()
        for line in service.get("environment", [])
    ]

    assert "OLLAMA_EMBEDDING_MODEL=qwen3-embedding:0.6b" in lines
    assert "OLLAMA_EMBEDDING_DIM=1024" in lines


def test_43b_the_example_compose_file_names_the_new_default():
    text = (REPO / "docker-compose.local.example.yml").read_text()

    assert "OLLAMA_EMBEDDING_MODEL: qwen3-embedding:0.6b" in text
    assert "OLLAMA_EMBEDDING_DIM: 1024" in text
    assert "nomic-embed-text" not in text
