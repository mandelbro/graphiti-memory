# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

MCP server (`sorenai.graphiti-memory` on PyPI) that exposes [graphiti-core](https://github.com/getzep/graphiti) temporal knowledge graphs as agent memory. Backed by Neo4j (5.26+); LLM + embeddings default to **Ollama** (`gemma4:12b`, `qwen3-embedding:0.6b` at 1024 dimensions; groups embedded with another model need `graphiti-memory-embeddings migrate`), with OpenAI / Azure OpenAI as alternatives. Python 3.10+ (tooling targets 3.13), managed with `uv`.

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
just embeddings status|stamp|migrate|abort ...   # embedder migration CLI (graphiti-memory-embeddings)
```

## Architecture

**Entry point** — `src/graphiti_mcp_server.py` creates the `FastMCP` instance and registers each MCP tool as a thin wrapper that delegates to `src/tools/*`. Tool signatures/docstrings live in both places; keep them in sync when changing a tool.

**Startup flow** — `main()` → `initialization/server_setup.run_mcp_server()` → `initialize_server()` parses CLI args → `GraphitiConfig.from_cli_and_env(args)` → `initialization/graphiti_client.initialize_graphiti()` builds the Graphiti client, runs `build_indices_and_constraints()`, then **injects the client and config into the tool modules via `set_globals()`** (`memory_tools`, `search_tools`, `management_tools`). Tools read these module-level globals, so tests must call `set_globals` (or patch the globals) rather than constructing clients. `utils/initialization_state.initialization_manager` tracks readiness; tools return a not-ready response until init completes.

**Episode ingestion is async and per-group serialized** — `add_memory` returns immediately and enqueues a closure into `utils/queue_utils.episode_queues[group_id]`; one worker task per `group_id` (`process_episode_queue`) processes them sequentially to avoid graph write races. Errors inside a queued episode are logged, not returned to the caller. `SEMAPHORE_LIMIT` env (default 10) bounds graphiti's LLM concurrency.

**Configuration hierarchy** (`src/config_loader.py`, `src/config/*`, YAML in `config/`):
- Provider settings (models, URLs, temperature, `model_parameters`): code defaults → `config/providers/<provider>.yml` → `config/providers/<provider>.local.yml` (deep-merged) → CLI args. Use `*.local.yml` for personal settings. **Some keys also have env overrides that win over the YAML** (`OLLAMA_LLM_MODEL`, `OLLAMA_EMBEDDING_MODEL`, `OLLAMA_EMBEDDING_DIM`, `OLLAMA_BASE_URL`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `OPENAI_BASE_URL`, `EMBEDDING_DIM`; see `src/config/*_config.py`), so a stale value in `.env` silently beats `ollama.yml`; Docker passes settings this way. Choosing *which* provider a role uses (`LLM_PROVIDER`, `EMBEDDER_PROVIDER`, `--llm-provider`, `--embedder-provider`) is not a provider setting and may come from env or CLI.
- Everything else (Neo4j, server, secrets like `OPENAI_API_KEY`, `NEO4J_*`): code defaults → env vars → CLI. `config/server.yml` and `config/database/neo4j.yml` exist but are not loaded yet (`load_server_config` / `load_database_config` have no callers).
- `config/README.md` documents the YAML schema and supported Ollama `model_parameters`.

**Ollama integration** — `src/ollama_client.py` (`OllamaClient`, subclass of graphiti's `LLMClient`) calls Ollama's native `/api/chat` via `httpx`, sends the response schema as `format`, and passes `model_parameters` (e.g. `num_ctx`) as `options` (spec: `docs/discovery/ollama-native-chat-client.md`); `utils/ollama_health_validator.py` checks server/model availability. The LLM and embedder pick their provider independently (`ollama`, `openai` or `azure_openai`) through `resolve_provider(role, args)` in `src/config/provider_selection.py`; precedence per role is CLI flag, env var (`LLM_PROVIDER` / `EMBEDDER_PROVIDER`), `config/models.local.yml` then `models.yml`, the deprecated `USE_OLLAMA` alias, then `ollama`. `GraphitiLLMConfig.provider` / `GraphitiEmbedderConfig.provider` are the source of truth (`use_ollama` is a read-only mirror) and there is no URL sniffing. Credentials are validated at config load (`validate_credentials()`). A dummy cross-encoder is installed for every provider because graphiti's default reranker needs OpenAI (hence the dummy `OPENAI_API_KEY` in Docker configs). All OpenAI/Azure SDK clients are built in `src/config/openai_clients.py` (optional `ca_bundle` via `src/config/tls.py`). Spec: `docs/discovery/independent-llm-embedder-providers.md`.

**Custom entity types** — `src/models/entity_types.py` defines `Preference`, `Procedure`, `Requirement` (`ENTITY_TYPES`), used only when `--use-custom-entities` is set.

**OAuth wrapper / multi-group deployment** — `src/oauth_wrapper.py` is a separate FastAPI app that serves the OAuth discovery/registration endpoints Claude Code requires and proxies `/sse` and `/messages` to the internal MCP server. Each deployed group runs as a port pair: wrapper on an even external port, MCP server on external+1 (see `docker-compose.local.yml` and `docs/MULTI_GROUP_SETUP.md`). One shared Neo4j serves all groups; isolation is by `group_id`.

## Repo conventions

- Planned work lives in `tasks/<project>/tasks-index.md` + `tasks-N.md` (Task Workflow System; `tasks/` is gitignored, local only); discovery docs in `docs/discovery/` are committed.
- `docker-compose.local.yml`, `config/providers/*.local.yml`, and `.env` hold personal settings — don't commit changes to them unintentionally.
- `cursor_rules.md` contains the agent-facing usage instructions for this server's memory tools (search nodes/facts before work, store preferences/procedures/requirements); keep it aligned if tool names or semantics change.
