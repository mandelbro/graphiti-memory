# Graphiti Memory

Long-term memory for AI agents. It runs entirely on your own machine.

Graphiti Memory is an MCP server that gives agents like Claude Code, Claude Desktop and Cursor a memory that outlives the session. Agents write what they learn as episodes. A local LLM turns each episode into entities and facts, and stores them in a temporal knowledge graph in Neo4j. Later sessions search that graph before they start work, so your preferences, procedures and project decisions don't have to be explained twice.

The graph engine is [Graphiti](https://github.com/getzep/graphiti) (`graphiti-core`). This project started as a fork of Graphiti's experimental MCP server and has since been rewritten into its own server: a native Ollama client, per-role providers, per-group write isolation, and embedder tracking with migration.

[![CI](https://github.com/mandelbro/graphiti-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/mandelbro/graphiti-memory/actions/workflows/ci.yml)

## Why use it

**It runs locally by default.** Both the LLM and the embeddings go through [Ollama](https://ollama.com): `gemma4:12b` for extraction and `qwen3-embedding:0.6b` for search vectors. No API key, no per-token bill, and your memories never leave your machine. OpenAI and Azure OpenAI are there when you want them, and you can mix providers: extraction on OpenAI, embeddings on Ollama, or the other way round.

**You can change embedding models without corrupting your memory.** Vectors from two embedding models can't be compared, even when they have the same number of dimensions, so swapping the model under an existing graph quietly ruins search and deduplication. Graphiti Memory records which embedder wrote each group. When the configured one doesn't match, it protects that group: search falls back to keyword matching and tells you why, and writes pause. One command re-embeds the group with the new model. See [Changing the embedding model](#changing-the-embedding-model).

**Memory is temporal.** Graphiti keeps track of when facts became true and when they stopped being true. A fact that changes ("the API moved to v2") supersedes the old one instead of contradicting it.

**Groups keep memories apart.** Every memory belongs to a `group_id`, such as a project, a client or a role. Searches stay inside the groups you ask for, `clear_graph` deletes one group only, and writes to each group are processed one at a time so concurrent agents can't race each other.

## How it works

1. An agent calls `add_memory` with an episode: some text, a chat transcript or a JSON document. The call returns immediately and the episode joins its group's queue.
2. The server sends the episode to the LLM, which extracts entities ("Neo4j", "the deploy script") and the facts linking them ("the deploy script requires Neo4j 5.26").
3. Entity names and facts are embedded and stored in Neo4j, merged with what the group already knows.
4. `search_memory_facts` and `search_memory_nodes` run hybrid search, combining vector similarity with BM25 keyword matching.

Ingestion is the slow part. Expect roughly 20 seconds per episode with `gemma4:12b` on an M4 Max. Agents don't wait for it, but a memory takes that long to become searchable.

## Quick start

You need Python 3.10+, [uv](https://docs.astral.sh/uv/getting-started/installation/), Docker (for Neo4j) and [Ollama](https://ollama.com) 0.40.21 or later.

**1. Pull the models.**

```bash
ollama pull gemma4:12b
ollama pull qwen3-embedding:0.6b
```

**2. Get the code and start Neo4j.**

```bash
git clone https://github.com/mandelbro/graphiti-memory.git
cd graphiti-memory
uv sync
cp .env.example .env     # Docker Compose requires this file
docker compose up neo4j -d
```

Neo4j comes up on `bolt://localhost:7687` with the user `neo4j` and the password `demodemo`, unless you set `NEO4J_PASSWORD` in `.env`.

**3. Connect your client.** Add the server to your MCP client's config. Use absolute paths:

```json
{
  "mcpServers": {
    "graphiti-memory": {
      "transport": "stdio",
      "command": "/Users/<you>/.local/bin/uv",
      "args": [
        "run",
        "--directory",
        "/Users/<you>/dev/graphiti-memory",
        "src/graphiti_mcp_server.py",
        "--transport",
        "stdio",
        "--group-id",
        "my-project"
      ],
      "env": {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "demodemo"
      }
    }
  }
}
```

**4. Tell your agent how to use it.** The server's tools do nothing until the agent calls them. Copy [cursor_rules.md](cursor_rules.md) into your agent's instructions (`CLAUDE.md`, Cursor's User Rules or similar). It tells the agent to search memory before starting a task and to save preferences, procedures and requirements as it learns them.

### Running from PyPI

The server is also published as [`sorenai.graphiti-memory`](https://pypi.org/project/sorenai.graphiti-memory/):

```bash
uvx sorenai.graphiti-memory --transport stdio --group-id my-project
```

The repo checkout is the better default for now. The PyPI package doesn't include the `config/` YAML files, so a uvx install runs on code defaults, environment variables and flags only: Ollama `model_parameters` such as `num_ctx` don't apply, and a hosted provider needs `--model` and `--small-model` set explicitly. The `just` recipes, including the migration CLI, also live in the checkout. See [docs/UVXUSAGE.md](docs/UVXUSAGE.md) for the uvx details.

## Connecting clients

The server speaks two MCP transports. `stdio` runs one server process per client session and suits Claude Desktop and Claude Code. `sse` runs a long-lived HTTP server at `http://localhost:8020/sse`, which several clients can share.

**Claude Code, Claude Desktop and other stdio clients:** use the JSON from the [quick start](#quick-start).

**Cursor and other SSE clients:** start the server, then point the client at the URL:

```bash
uv run src/graphiti_mcp_server.py --transport sse --group-id my-project
```

```json
{
  "mcpServers": {
    "graphiti-memory": { "url": "http://localhost:8020/sse" }
  }
}
```

**Claude Code over SSE (Docker):** Claude Code expects SSE servers to support OAuth discovery. The Docker setup runs the MCP server behind a small OAuth wrapper (`src/oauth_wrapper.py`) that provides those endpoints, so Claude Code connects to `http://localhost:8020/sse` directly. See [docs/OAUTH_SETUP.md](docs/OAUTH_SETUP.md).

**Claude Desktop over SSE:** Claude Desktop only speaks stdio, so bridge it with [`mcp-remote`](https://www.npmjs.com/package/mcp-remote):

```json
{
  "mcpServers": {
    "graphiti-memory": {
      "command": "npx",
      "args": ["mcp-remote", "http://localhost:8020/sse"]
    }
  }
}
```

## Tools

| Tool | What it does |
|---|---|
| `add_memory` | Queue an episode (`source` is `text`, `message` or `json`) for extraction into the group's graph. Returns at once. |
| `search_memory_nodes` | Search entity summaries. Filter by entity type, or center the search on a node. |
| `search_memory_facts` | Search facts, the relationships between entities. |
| `get_episodes` | List a group's most recent episodes. |
| `get_entity_edge` | Fetch one fact by UUID. |
| `delete_episode` / `delete_entity_edge` | Delete one episode or fact. |
| `clear_graph` | Delete everything in one group (the server's group unless you name another). Other groups are never touched. |
| `migrate_embeddings` | Re-embed a group with the configured embedder. `confirm=False` shows the plan; `confirm=True` asks you to approve it first. |

The server also exposes a status resource, `http://graphiti/status`. It reports the Neo4j connection and each group's embedder state.

JSON episodes work well for structured data. The LLM extracts entities and facts from the document's structure:

```python
add_memory(
    name="Customer profile",
    episode_body='{"company": {"name": "Acme Technologies"}, "products": [{"id": "P001", "name": "CloudSync"}]}',
    source="json",
    source_description="CRM export",
)
```

Start the server with `--use-custom-entities` to extract three extra entity types built for agent memory: `Preference`, `Procedure` and `Requirement`.

## Choosing models

### Local models (Ollama)

The default LLM is a deliberate choice. Graphiti's ingestion needs strict structured output on every call, and many local models fail at it. These were tested end to end:

| Model | Speed (M4 Max) | Notes |
|---|---|---|
| `gemma4:12b` (default) | ~20 s per episode | Correct entities; sometimes merges or duplicates facts. |
| `qwen3.8:27b` | ~40 s per episode | More atomic facts and cleaner entity names. Needs about 18 GB. |

Avoid reasoning models such as `deepseek-r1`. The client sends `think: false`, but thinking-only variants ignore it and spend their output budget reasoning, so the client rejects them with `OllamaThinkingOnlyModelError`. Use an instruct tag instead, such as `qwen3-vl:8b-instruct` rather than `qwen3-vl:8b`.

If an MLX model stalls emitting whitespace until it hits the output cap ([Ollama #18567](https://github.com/ollama/ollama/issues/18567)), the client raises `OllamaOutputTruncatedError`. Switch to the model's GGUF tag, for example `qwen3.8:27b-q4_K_M`.

Use Ollama 0.40.21 or later. Earlier Homebrew builds shipped without the xgrammar runtime that structured output needs on Apple-silicon (MLX) models, and they answer HTTP 501 "structured output is unavailable".

For embeddings, `qwen3-embedding:0.6b` at 1024 dimensions is the default: small, fast and multilingual. Any Ollama embedding model works if you set its model name and its native dimension. Changing it on a group that already has memories means migrating that group.

### Hosted models (OpenAI, Azure OpenAI)

The LLM and the embedder choose their providers independently. Each role takes `ollama` (the default), `openai` or `azure_openai`:

```bash
LLM_PROVIDER=openai EMBEDDER_PROVIDER=ollama OPENAI_API_KEY=sk-... \
  uv run src/graphiti_mcp_server.py --transport stdio
```

An `openai` role needs a real `OPENAI_API_KEY`; the server checks at startup. The models come from `config/providers/openai.yml` (`gpt-5-mini` and `gpt-5-nano`), or from `MODEL_NAME` and `SMALL_MODEL_NAME`. Set `base_url` in the provider YAML, or `OPENAI_BASE_URL`, to use a gateway. Behind a corporate CA, point `ca_bundle` at an absolute path to the PEM file. Certificate verification is never turned off.

An `azure_openai` role needs its endpoint, its deployment name, and an API key or managed identity (`AZURE_OPENAI_*` variables). **An Azure embedder must set `embedder.dimension` explicitly** in `config/providers/azure_openai.local.yml`: 1536 for `text-embedding-3-small`, 3072 for `text-embedding-3-large`. Without it the server refuses to start (E17), because it can't learn the native length without an embed call.

## Configuration

Settings come from four places. For a given key, later sources win:

1. Code defaults.
2. Provider YAML, `config/providers/<provider>.yml`, deep-merged with your gitignored `config/providers/<provider>.local.yml`.
3. Environment variables, from your shell, the client's `env` block or `.env`.
4. Command-line flags.

Put personal settings in the `.local.yml` files. They survive `git pull` and keep the shared files clean. For example, to keep the LLM loaded for 30 minutes and allow a longer context:

```yaml
# config/providers/ollama.local.yml
llm:
  model_parameters:
    keep_alive: "30m"
    num_ctx: 32768
```

[config/README.md](config/README.md) documents every YAML key and the Ollama `model_parameters` it passes through.

A few environment variables override the YAML: `OLLAMA_LLM_MODEL`, `OLLAMA_EMBEDDING_MODEL`, `OLLAMA_EMBEDDING_DIM`, `OLLAMA_BASE_URL`, `LLM_TEMPERATURE` and `LLM_MAX_TOKENS`. Docker uses them to pass settings into the container. On a desktop they're a trap: a stale `OLLAMA_EMBEDDING_MODEL` in `.env` silently beats your YAML.

Choosing *which* provider a role uses is separate. It resolves per role, first match wins:
1. `--llm-provider` / `--embedder-provider`.
2. `LLM_PROVIDER` / `EMBEDDER_PROVIDER`.
3. `config/models.local.yml`, then `config/models.yml`.
4. The deprecated `USE_OLLAMA`.
5. `ollama`.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j Bolt URI. Inside Docker Compose, `bolt://neo4j:7687`. |
| `NEO4J_USER` / `NEO4J_PASSWORD` | `neo4j` / `password` | Neo4j credentials. Docker Compose defaults the password to `demodemo`. |
| `LLM_PROVIDER` / `EMBEDDER_PROVIDER` | `ollama` | Provider per role. |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Where Ollama listens. |
| `OLLAMA_LLM_MODEL` | `gemma4:12b` | Extraction model. |
| `OLLAMA_EMBEDDING_MODEL` / `OLLAMA_EMBEDDING_DIM` | `qwen3-embedding:0.6b` / `1024` | Embedding model and its dimension. |
| `SEMAPHORE_LIMIT` | `10` | How many LLM calls ingestion runs at once. Lower it if a hosted provider returns 429s. |
| `MCP_SERVER_PORT` | `8020` | SSE port. |
| `GRAPHITI_TELEMETRY_ENABLED` | `true` | Set `false` to turn off graphiti-core's anonymous telemetry. |

### Command-line flags

| Flag | Purpose |
|---|---|
| `--transport {sse,stdio}` | Transport. Defaults to `sse`. |
| `--group-id` | The group this server reads and writes. Defaults to `default`. |
| `--host`, `--port` | Where SSE listens. |
| `--llm-provider`, `--embedder-provider` | Provider per role. |
| `--ollama-base-url`, `--ollama-llm-model` | Ollama connection and extraction model. |
| `--model`, `--small-model`, `--temperature`, `--max-tokens` | LLM settings for hosted providers. |
| `--use-custom-entities` | Extract `Preference`, `Procedure` and `Requirement` entities. |
| `--destroy-graph` | **Deletes every group in the database** at startup. There is no undo. |

`--ollama-embedding-model` and `--ollama-embedding-dim` exist, but avoid them. The migration CLI can't see server flags, so it would resolve a different embedder than the server. Set the embedder in YAML instead.

## Changing the embedding model

Every group's vectors must come from one embedding model. Two models place the same text in unrelated spaces, so comparing their vectors is noise, and a matching dimension doesn't change that. Graphiti's deduplication compares new vectors against stored ones too, so a silent swap corrupts writes as well as search.

The server writes an embedder profile (model plus dimension) for each group and checks it against the configured embedder:

| State | Meaning | Search | Writes |
|---|---|---|---|
| `new` | The group has no vectors yet. | Hybrid | Allowed; the first write records the profile. |
| `match` | The profile matches the configured embedder. | Hybrid | Allowed |
| `unverified` | Vectors exist but no profile does; the group predates this feature. | Keyword only, with a notice | Refused |
| `mismatch` | The profile names a different embedder. | Keyword only, with a notice | Refused |
| `migrating` / `stalled` | A migration is running or was interrupted. | Keyword only, with a notice | Refused |

The notice is written for the agent to pass on: it names the group and the command that fixes it.

**Back up Neo4j first.** A migration writes the new vectors into shadow nodes, then swaps them in at the end. Until the swap you can abort or resume. After it, the only ways back are your backup or migrating again with the old model.

```bash
just embeddings status --probe                 # every group's state and the vector sizes stored
just embeddings migrate --group my-project --dry-run   # plan: text count, target model, time estimate
just embeddings migrate --group my-project --yes
just embeddings migrate --all --yes            # every group, one at a time
```

`just embeddings` runs the `graphiti-memory-embeddings` CLI from your checkout. In Docker, use `docker compose exec graphiti-mcp uv run python -m src.embedding_profile.cli …`.

| Command | Use it when |
|---|---|
| `status [--group G] [--probe]` | You want to see where things stand. `--probe` also lists the vector sizes stored. |
| `migrate (--group G \| --all)` | You changed the embedder. It re-embeds stored entity names and facts. An interrupted run resumes when you run it again, and `--takeover` (one group only) supersedes a live run. |
| `stamp (--group G \| --all) --from-config` | You did *not* change the embedder and only need the profile written. It re-embeds a sample of stored texts and refuses unless the configured model reproduces them. |
| `abort --group G` | You want to abandon a stalled migration before its swap. |

Every command prints the embedder it resolved and the Neo4j URI (without credentials) before doing anything. Writes require `--yes`, and `--dry-run` writes nothing. The exit code is 0 for done or nothing to do, 2 for refused with nothing written, and 1 for failed while running. Error lines start with their code, such as `E5b:`, which [the spec](docs/discovery/embedding-migration.md#4-error-states) explains.

Agents can migrate too. `migrate_embeddings(group_id, confirm=False)` returns the plan. `confirm=True` asks you to approve in a dialog, and it works only in clients that support MCP elicitation; the others are told to run the CLI.

## Running in Docker

`docker compose up` builds the server from this repo and starts it with Neo4j 5.26:

```bash
cp .env.example .env    # required: Compose refuses to start without it
docker compose up
```

- **Ollama runs on your host.** The container reaches it at `host.docker.internal:11434`, which keeps GPU acceleration; Ollama in a container on macOS has no GPU. Pull the models on the host first.
- **The embedder is set in `docker-compose.yml`:** `OLLAMA_EMBEDDING_MODEL=qwen3-embedding:0.6b`, `OLLAMA_EMBEDDING_DIM=1024`. Change it there, and migrate your groups when you do.
- **Ports:** clients connect to the OAuth wrapper on port 8020, which proxies to the MCP server on 8021 inside the container.
- **Config is baked into the image:** after editing `config/`, rebuild. Variables in `.env` apply on restart.
- **Graphiti's reranker needs an `OPENAI_API_KEY` even on Ollama.** The server installs a no-op reranker, and Compose passes the placeholder `abc`.

To run one container per group against a shared Neo4j (one for work, one for writing, and so on), see [docs/MULTI_GROUP_SETUP.md](docs/MULTI_GROUP_SETUP.md). For live code sync during development, see [docs/DOCKER_WATCH.md](docs/DOCKER_WATCH.md).

## Troubleshooting

**The server won't start on Ollama.** Check that Ollama answers (`curl http://localhost:11434/v1/models`) and that both models appear in `ollama list`. Check that `LLM_PROVIDER` and `EMBEDDER_PROVIDER` are unset or `ollama`.

**HTTP 501 "structured output is unavailable".** Your Ollama build lacks xgrammar. Upgrade to 0.40.21 or later.

**Searches return keyword results with a notice about the embedder.** That's the guard. Run `just embeddings status` to see the group's state, then migrate or stamp it as described in [Changing the embedding model](#changing-the-embedding-model).

**`status` shows an embedder you didn't expect.** Something outranks your YAML. Look for `OLLAMA_EMBEDDING_*` or `EMBEDDER_PROVIDER` in `.env` and in your client's `env` block.

**A memory you just added isn't in search yet.** Extraction is still running. Episodes are processed one at a time per group, at about 20 seconds each on `gemma4:12b`. Errors during extraction go to the server log, not back to the agent.

**429 errors from a hosted provider.** Lower `SEMAPHORE_LIMIT`.

**`Connection refused` to Neo4j from a server on your host.** Use `bolt://localhost:7687`. `bolt://neo4j:7687` only resolves inside Docker Compose.

## Telemetry

graphiti-core collects anonymous usage statistics: an anonymous ID, OS and Python version, the Graphiti version and the provider types configured. It never sends graph content, personal data or keys. Set `GRAPHITI_TELEMETRY_ENABLED=false` to turn it off. Details are in [Graphiti's README](https://github.com/getzep/graphiti).

## Development

```bash
uv sync --extra dev
just check        # format, lint (ruff + pyright), and the test suite
just test -k pattern
```

The Neo4j-backed tests are skipped unless `NEO4J_TEST_URI` points at a disposable database; they create and delete their own groups. Design specs live in [docs/discovery/](docs/discovery/). See [CONTRIBUTING.md](CONTRIBUTING.md) for the workflow.

Releases go to PyPI from GitHub releases; maintainers should read [docs/PYPI_SETUP.md](docs/PYPI_SETUP.md).

## License

Apache 2.0. See [LICENSE](LICENSE).
