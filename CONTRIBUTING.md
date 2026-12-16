# Contributing to Graphiti Memory

Graphiti Memory is an MCP memory server for AI agents, built on [Graphiti](https://github.com/getzep/graphiti)'s temporal knowledge graph. This repo holds the server, its configuration and its embedding-migration tooling. Changes to the knowledge-graph engine itself (extraction, search, drivers) belong upstream in graphiti-core.

## Issues

File bugs and feature requests in the [issue tracker](https://github.com/mandelbro/graphiti-memory/issues).

For a **bug**, give enough to reproduce it:

- what you ran: transport, `--group-id`, and the LLM and embedder providers and models;
- what you expected and what happened, with the relevant log lines;
- the Neo4j and Ollama versions, if they're involved.

For a **feature**, describe the agent workflow you're trying to support and where the server gets in the way. That's more useful than a proposed API.

For anything larger than a small fix, open an issue before writing code, so the design gets settled before review.

## Setup

You need Python 3.10+ (tooling targets 3.13), [uv](https://docs.astral.sh/uv/getting-started/installation/) and [just](https://github.com/casey/just).

```bash
git clone https://github.com/<your-fork>/graphiti-memory
cd graphiti-memory
just install-dev        # uv sync --extra dev
```

To run the server itself you also need Neo4j 5.26+ and Ollama with `gemma4:12b` and `qwen3-embedding:0.6b` pulled; the [README](README.md) covers that. The unit tests need neither.

## Making changes

```bash
git checkout -b your-branch-name
just check              # fmt + lint + typecheck + test
```

The individual steps are `just fmt`, `just lint` (ruff and pyright), `just typecheck` and `just test`. Arguments after `just test` go straight to pytest:

```bash
just test -k "embedding" -q
just test-file tests/test_basic.py
```

Every pytest run writes coverage reports (`htmlcov/`, `coverage.xml`); that comes from `addopts` in `pyproject.toml`. Async tests need no decorator (`asyncio_mode = "auto"`). Markers are strict, so use the declared ones: `unit`, `integration`, `e2e`, `performance`.

### Tests that need Neo4j or Ollama

No API keys are needed for any test. The services involved are:

- **Neo4j-backed tests** (embedding state, migration, `clear_graph` and others) are skipped unless `NEO4J_TEST_URI` points at a disposable database. They rewrite vectors, so the harness refuses the default Bolt port 7687 and any URI that matches `NEO4J_URI`. Run a separate container on another port:

  ```bash
  docker run -d --name neo4j-test -p 17687:7687 -e NEO4J_AUTH=neo4j/testpassword neo4j:5.26
  export NEO4J_TEST_URI=bolt://localhost:17687
  export NEO4J_TEST_USER=neo4j
  export NEO4J_TEST_PASSWORD=testpassword
  just test -m integration
  ```

- **`tests/test_graphiti_pipeline_integration.py`** is older and uses its own `TEST_NEO4J_URI`, `TEST_NEO4J_USER` and `TEST_NEO4J_PASSWORD`. It is skipped unless `TEST_NEO4J_PASSWORD` is set, and its URI defaults to `bolt://localhost:7687`. Point it at the same disposable database, never your live one.
- **The Ollama client integration tests** run whenever an Ollama answers at `OLLAMA_TEST_URL` (default `http://localhost:11434`). They skip the model-dependent test unless `OLLAMA_TEST_MODEL` (default `gemma4:12b`) is pulled.

## Where things live

- **MCP tools:** `src/graphiti_mcp_server.py` registers each tool as a thin wrapper that delegates to `src/tools/*`. The signature and docstring appear in both places, so change them together.
- **Providers:** provider selection, configuration and the OpenAI and Azure OpenAI client construction live in `src/config/*`. The YAML they read is in `config/` ([config/README.md](config/README.md)).
- **Ollama:** `src/ollama_client.py` is the native Ollama LLM client. It calls `/api/chat` directly rather than going through the OpenAI-compatible endpoint.
- **Embedding migration:** the `graphiti-memory-embeddings` CLI lives in `src/embedding_profile/`.
- **Specs:** designs for larger features go in `docs/discovery/`. A change to specced behavior should update its spec.

A new provider follows the same layout: its config and client construction go in `src/config/`, it gets a `config/providers/<name>.yml`, and its selection goes through `src/config/provider_selection.py`. Discuss it in an issue first.

Keep personal settings out of commits: `.env`, `docker-compose.local.yml` and `config/**/*.local.yml`.

## Pull requests

- Write commits in [Conventional Commits](https://www.conventionalcommits.org/) form, e.g. `fix(embedding): …`.
- Add a test for every behavior change, and a failing test first for a bug fix.
- Run `just check` before you push. CI runs `just lint typecheck test` and must pass.
- Update the docs your change affects, including `cursor_rules.md` if you rename an MCP tool or change what it does.

Open the pull request against `main` at https://github.com/mandelbro/graphiti-memory.

## License

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
