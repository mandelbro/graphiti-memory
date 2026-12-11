# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

MCP server (`montesmakes.graphiti-memory` on PyPI) that exposes [graphiti-core](https://github.com/getzep/graphiti) temporal knowledge graphs as agent memory. Backed by Neo4j (5.26+); LLM + embeddings default to **Ollama** (`gemma4:12b`, `nomic-embed-text`), with OpenAI / Azure OpenAI as alternatives. Python 3.10+ (tooling targets 3.13), managed with `uv`.

## Commands

`just` is the task runner (CI runs `just lint typecheck test`). The `Makefile` is legacy.

```bash
just install-dev                 # uv sync --extra dev
just check                       # fmt + lint + typecheck + test (default target)
just fmt                         # ruff import sort + ruff format
just lint                        # ruff check + pyright
just typecheck                   # pyright only
just test                        # full pytest suite
just test -k "pattern" -q        # pass-through args to pytest
just test-file tests/test_basic.py
uv run pytest tests/test_mcp_tools.py::TestClass::test_name   # single test
```

- `pyproject.toml` `addopts` always adds `--cov=.` with term/html/xml reports, so every run writes `htmlcov/` and `coverage.xml`.
- `asyncio_mode = "auto"` — async tests need no decorator. Markers: `unit`, `integration`, `e2e`, `performance` (`--strict-markers` is on).

Running the server:

```bash
uv run python src/graphiti_mcp_server.py --transport stdio --group-id my-project
uv run python src/graphiti_mcp_server.py --transport sse --port 8021   # default transport is sse, port 8020
just start <group_id>            # docker-compose.local.yml service graphiti-mcp-<group_id>
just logs|stop|restart <group_id>
```

## Architecture

**Entry point** — `src/graphiti_mcp_server.py` creates the `FastMCP` instance and registers each MCP tool as a thin wrapper that delegates to `src/tools/*`. Tool signatures/docstrings live in both places; keep them in sync when changing a tool.

**Startup flow** — `main()` → `initialization/server_setup.run_mcp_server()` → `initialize_server()` parses CLI args → `GraphitiConfig.from_cli_and_env(args)` → `initialization/graphiti_client.initialize_graphiti()` builds the Graphiti client, runs `build_indices_and_constraints()`, then **injects the client and config into the tool modules via `set_globals()`** (`memory_tools`, `search_tools`, `management_tools`). Tools read these module-level globals, so tests must call `set_globals` (or patch the globals) rather than constructing clients. `utils/initialization_state.initialization_manager` tracks readiness; tools return a not-ready response until init completes.

**Episode ingestion is async and per-group serialized** — `add_memory` returns immediately and enqueues a closure into `utils/queue_utils.episode_queues[group_id]`; one worker task per `group_id` (`process_episode_queue`) processes them sequentially to avoid graph write races. Errors inside a queued episode are logged, not returned to the caller. `SEMAPHORE_LIMIT` env (default 10) bounds graphiti's LLM concurrency.

**Configuration hierarchy** (`src/config_loader.py`, `src/config/*`, YAML in `config/`):
- Provider settings (models, URLs, temperature, `model_parameters`): code defaults → `config/providers/<provider>.yml` → `config/providers/<provider>.local.yml` → CLI args. **Provider settings are intentionally not overridable via env vars** — use `*.local.yml` overrides.
- Everything else (Neo4j, server, secrets like `OPENAI_API_KEY`, `NEO4J_*`): defaults → YAML → env vars → CLI.
- `config/README.md` documents the YAML schema and supported Ollama `model_parameters`.

**Ollama integration** — `src/ollama_client.py` (`OllamaClient`, subclass of graphiti's `LLMClient`) calls Ollama's native `/api/chat` via `httpx`, sends the response schema as `format`, and passes `model_parameters` (e.g. `num_ctx`) as `options` (spec: `docs/discovery/ollama-native-chat-client.md`); `utils/ollama_health_validator.py` checks server/model availability. `graphiti_client._detect_ollama_configuration` decides the provider: an explicit `use_ollama` flag (True **or** False) wins; the `:11434` URL check is only a fallback. When using Ollama, a dummy cross-encoder is installed because graphiti's reranker otherwise requires OpenAI (hence the dummy `OPENAI_API_KEY` in Docker configs).

**Custom entity types** — `src/models/entity_types.py` defines `Preference`, `Procedure`, `Requirement` (`ENTITY_TYPES`), used only when `--use-custom-entities` is set.

**OAuth wrapper / multi-group deployment** — `src/oauth_wrapper.py` is a separate FastAPI app that serves the OAuth discovery/registration endpoints Claude Code requires and proxies `/sse` and `/messages` to the internal MCP server. Each deployed group runs as a port pair: wrapper on an even external port, MCP server on external+1 (see `docker-compose.local.yml` and `docs/MULTI_GROUP_SETUP.md`). One shared Neo4j serves all groups; isolation is by `group_id`.

## Repo conventions

- Planned work lives in `tasks/<project>/tasks-index.md` + `tasks-N.md` (Task Workflow System; `tasks/` is gitignored, local only); discovery docs in `docs/discovery/` are committed.
- `docker-compose.local.yml`, `config/providers/*.local.yml`, and `.env` hold personal settings — don't commit changes to them unintentionally.
- `cursor_rules.md` contains the agent-facing usage instructions for this server's memory tools (search nodes/facts before work, store preferences/procedures/requirements); keep it aligned if tool names or semantics change.
