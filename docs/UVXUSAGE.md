# Running Graphiti Memory with uvx

Graphiti Memory is published on PyPI as `sorenai.graphiti-memory`. [uvx](https://docs.astral.sh/uv/guides/tools/) runs it in an isolated, cached environment, so you don't need a clone or a virtualenv to give an agent memory.

By default it runs fully local: the LLM (`gemma4:12b`) and the embeddings (`qwen3-embedding:0.6b`, 1024 dimensions) both go through Ollama, and no API key is needed. You only need Neo4j and Ollama running.

## What you need running

**Ollama**, with both default models pulled:

```bash
brew install ollama && brew services start ollama   # or see https://ollama.com
ollama pull gemma4:12b             # LLM: entity and fact extraction
ollama pull qwen3-embedding:0.6b   # embeddings, 1024 dimensions
```

**Neo4j 5.26 or later:**

```bash
docker run -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:5.26
```

The server's own defaults are `bolt://localhost:7687`, user `neo4j`, password `password`. If yours differ, export `NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD`, or put them in the client's `env` block (see below).

## Run it

```bash
# SSE on port 8020 (the default transport)
uvx sorenai.graphiti-memory --group-id my-project

# stdio, for clients that launch the server themselves
uvx sorenai.graphiti-memory --transport stdio --group-id my-project
```

`--group-id` names the graph partition this server reads and writes. Without it, the group is `default`. Run `uvx sorenai.graphiti-memory --help` for every flag.

To keep it installed instead of resolving it on each run:

```bash
uv tool install sorenai.graphiti-memory
sorenai-graphiti-memory --help
uv tool upgrade sorenai.graphiti-memory
```

## Configuration under uvx

The package carries the shared provider YAML from the repo's `config/` directory, so a uvx install gets the same defaults as a checkout, including the Ollama tuning (`num_ctx`, `keep_alive`) and the OpenAI model names. What it can't take is your own `*.local.yml` overrides, because those live inside the installed package. Override with environment variables and flags instead. The one setting that needs a source checkout is an Azure OpenAI embedder, whose `embedder.dimension` must be set in YAML; see [config/README.md](../config/README.md).

Useful Ollama overrides:

```bash
# Remote Ollama
uvx sorenai.graphiti-memory --ollama-base-url http://gpu-box:11434/v1

# A different LLM, cooler sampling
uvx sorenai.graphiti-memory --ollama-llm-model qwen3:14b --temperature 0.1
```

The same settings are available as `OLLAMA_BASE_URL`, `OLLAMA_LLM_MODEL`, `LLM_TEMPERATURE` and `LLM_MAX_TOKENS`.

### Changing the embedding model

Don't point an existing group at a new embedding model and hope. The server records which embedder wrote each group. If you start it with a different one, that group is protected: search falls back to keyword matching with a notice, and writes pause until the group is migrated. Re-embedding is done with `graphiti-memory-embeddings migrate`; see [Embedding migration](../README.md#changing-the-embedding-model).

Set the embedder with `OLLAMA_EMBEDDING_MODEL` and `OLLAMA_EMBEDDING_DIM` rather than the `--ollama-embedding-*` flags, so the migration CLI resolves the same embedder the server does. The CLI ships as a second console script, `uvx --from sorenai.graphiti-memory graphiti-memory-embeddings …`, starting with the next release. Until then, run it from a source checkout with `just embeddings …`.

## OpenAI or Azure OpenAI instead

The LLM and the embedder choose their providers independently (`ollama`, `openai` or `azure_openai`), so you can extract with OpenAI and keep embeddings on local Ollama, or the reverse.

```bash
export OPENAI_API_KEY=sk-...

# OpenAI for extraction, Ollama for embeddings
uvx sorenai.graphiti-memory --llm-provider openai --model gpt-5-mini --small-model gpt-5-nano

# OpenAI for both
uvx sorenai.graphiti-memory --llm-provider openai --embedder-provider openai \
  --model gpt-5-mini --small-model gpt-5-nano
```

The OpenAI models default to `gpt-5-mini` and `gpt-5-nano`; pass `--model` and `--small-model` to change them. `LLM_PROVIDER` and `EMBEDDER_PROVIDER` work as environment variables too. `--use-ollama` still works but is deprecated.

Switching the embedder provider is an embedder change like any other: migrate existing groups first.

## Connecting a client

**Claude Desktop** (stdio):

```json
{
  "mcpServers": {
    "graphiti-memory": {
      "command": "uvx",
      "args": ["sorenai.graphiti-memory", "--transport", "stdio", "--group-id", "claude-memory"],
      "env": {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "password"
      }
    }
  }
}
```

**Cursor** (SSE): start the server with `uvx sorenai.graphiti-memory --group-id my-project`, then:

```json
{
  "mcpServers": {
    "graphiti-memory": {
      "url": "http://localhost:8020/sse"
    }
  }
}
```

Claude Code over SSE expects OAuth discovery endpoints that the bare server doesn't serve; use the Docker setup with the OAuth wrapper instead ([OAUTH_SETUP.md](OAUTH_SETUP.md)).

## When it doesn't start

- **Neo4j:** `docker ps | grep neo4j`, and check that the password matches `NEO4J_PASSWORD`.
- **Ollama:** `curl http://localhost:11434/v1/models` should list both models.
- **Unreleased code:** run straight from the repo with `uvx --from git+https://github.com/mandelbro/graphiti-memory.git sorenai.graphiti-memory`.

## Testing a local build

```bash
uv build
uvx --from ./dist/sorenai_graphiti_memory-<version>-py3-none-any.whl sorenai.graphiti-memory --help
```
