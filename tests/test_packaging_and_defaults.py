"""The shipped defaults: what a PyPI install resolves, and what the docs and examples promise.

A wheel holds only `src/`, so the provider YAML has to travel inside it, and the code
defaults must agree with that YAML for the cases where no file is read at all.
"""

import tomllib
from pathlib import Path
from typing import Any, cast

import yaml

from src import config_loader as config_loader_module
from src.config import llm_config
from src.config_loader import ConfigLoader, default_config_dir
from src.initialization.server_setup import build_parser

REPO = Path(__file__).resolve().parent.parent
PACKAGED_CONFIG = "src/_default_config"


def _help(flag: str) -> str:
    for action in build_parser()._actions:
        if flag in action.option_strings:
            return action.help or ""
    raise AssertionError(f"{flag} is not a server flag")


def _force_include() -> dict[str, str]:
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
    wheel = pyproject["tool"]["hatch"]["build"]["targets"]["wheel"]
    return wheel.get("force-include", {})


# Config directory resolution


def test_a_repo_checkout_reads_its_own_config_dir(tmp_path):
    repo, packaged = tmp_path / "config", tmp_path / "packaged"
    repo.mkdir()
    packaged.mkdir()

    assert default_config_dir(repo, packaged) == repo


def test_an_installed_package_falls_back_to_the_packaged_config(tmp_path):
    repo, packaged = tmp_path / "config", tmp_path / "packaged"
    packaged.mkdir()

    assert default_config_dir(repo, packaged) == packaged


def test_the_loader_looks_for_packaged_config_where_the_wheel_puts_it():
    assert config_loader_module.PACKAGED_CONFIG_DIR == REPO / PACKAGED_CONFIG
    assert ConfigLoader().config_dir == REPO / "config"


# What the wheel ships


def test_the_wheel_ships_every_committed_shared_config_file():
    shared = {"config/models.yml"} | {
        f"config/providers/{path.name}"
        for path in (REPO / "config" / "providers").glob("*.yml")
        if not path.name.endswith(".local.yml")
    }

    assert set(_force_include()) == shared


def test_the_wheel_never_ships_personal_local_files():
    assert not [src for src in _force_include() if ".local." in src]


def test_each_shipped_file_lands_under_the_packaged_config_dir():
    for source, target in _force_include().items():
        assert target == f"{PACKAGED_CONFIG}/{source.removeprefix('config/')}"


# Code defaults agree with the shipped YAML


def test_the_hosted_llm_code_defaults_match_the_shipped_openai_yml():
    openai_llm = cast(
        dict[str, Any],
        yaml.safe_load((REPO / "config/providers/openai.yml").read_text()),
    )["llm"]

    assert llm_config.DEFAULT_LLM_MODEL == openai_llm["model"]
    assert llm_config.SMALL_LLM_MODEL == openai_llm["small_model"]


def test_no_server_flag_advertises_the_retired_deepseek_default():
    assert "deepseek" not in build_parser().format_help()


def test_the_ollama_llm_flag_names_the_real_default():
    assert "gemma4:12b" in _help("--ollama-llm-model")


def test_the_group_id_flag_says_the_default_is_default():
    help_text = _help("--group-id")

    assert "'default'" in help_text
    assert "random" not in help_text


def test_the_temperature_flag_does_not_claim_a_fixed_default():
    assert "0.7" not in _help("--temperature")


# The example compose file


def test_the_example_compose_file_uses_the_default_llm():
    text = (REPO / "docker-compose.local.example.yml").read_text()

    assert "OLLAMA_LLM_MODEL: ${OLLAMA_LLM_MODEL:-gemma4:12b}" in text
    assert "deepseek" not in text


def test_the_example_compose_file_passes_no_ignored_settings():
    text = (REPO / "docker-compose.local.example.yml").read_text()

    assert "oauth_wrapper.py --port" not in text
    assert "GROUP_ID:" not in text


# The OAuth launcher script


def test_the_oauth_launcher_runs_files_that_exist():
    script = (REPO / "run_with_oauth.sh").read_text()
    targets = [
        word
        for line in script.splitlines()
        if not line.lstrip().startswith("#")
        for word in line.split()
        if word.endswith(".py")
    ]

    assert targets
    assert all((REPO / target).is_file() for target in targets)


# Dependency bounds a fresh install resolves


def test_the_mcp_dependency_stays_on_the_1x_api():
    # mcp 2.x renamed FastMCP and changed other APIs; an unbounded pin breaks every new install.
    deps = tomllib.loads((REPO / "pyproject.toml").read_text())["project"][
        "dependencies"
    ]
    mcp = next(dep for dep in deps if dep.split(">")[0].split("<")[0].strip() == "mcp")

    assert "<2" in mcp.replace(" ", "")


def test_the_package_reports_the_version_it_was_built_as():
    import src

    version = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["version"]

    assert src.__version__ == version
