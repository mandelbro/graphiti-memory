# Configuration

This directory holds the YAML that picks and tunes the memory server's LLM and embedder. Out of the box both run on Ollama (`gemma4:12b` for extraction, `qwen3-embedding:0.6b` at 1024 dimensions for search vectors), so a fresh checkout needs no API key and no edits here.

A source checkout and the Docker image read these files directly. The PyPI package carries a copy of the shared ones (`models.yml` and `providers/*.yml`, never `*.local.yml`), so a uvx install starts from the same defaults but takes overrides only from environment variables and flags ([docs/UVXUSAGE.md](../docs/UVXUSAGE.md)).

## Layout

```
config/
├── models.yml                        # which provider each role uses (documents keys, sets nothing)
├── models.local.yml                  # your provider choice (gitignored, optional)
└── providers/
    ├── ollama.yml                    # default Ollama settings
    ├── ollama.local.yml.example      # copy to ollama.local.yml
    ├── openai.yml
    └── azure_openai.yml              # plus <provider>.local.yml for any of them (gitignored)
```

`server.yml` and `database/neo4j.yml` are also here, but the server doesn't read them yet. Set the transport, host, port and group with flags (`--transport`, `--host`, `--port`, `--group-id`), and Neo4j with `NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD`.

Every `*.local.yml` is gitignored. That's where personal settings go, so the committed files stay clean.

## Choosing providers

The LLM and the embedder pick their providers independently from `ollama`, `openai` and `azure_openai`. Extraction can run on OpenAI while embeddings stay on local Ollama, or the reverse. Put the choice in `models.local.yml`:

```yaml
llm:
  provider: openai
embedder:
  provider: ollama
```

Precedence per role, highest first:

1. CLI flag: `--llm-provider`, `--embedder-provider`
2. Environment: `LLM_PROVIDER`, `EMBEDDER_PROVIDER` (empty counts as unset)
3. `models.local.yml`
4. `models.yml`
5. The deprecated `USE_OLLAMA` alias
6. Default: `ollama`

A role section that isn't a mapping (`llm: openai`) is an error naming the file and the role, unless a higher-precedence source already decided that role.

## Provider settings

Each role reads its section (`llm:` or `embedder:`) from `providers/<provider>.yml`, then lets `providers/<provider>.local.yml` override it key by key. The full order, lowest to highest:

1. Code defaults
2. `providers/<provider>.yml`
3. `providers/<provider>.local.yml`
4. Environment variables, for the few settings that have one: `OLLAMA_LLM_MODEL`, `OLLAMA_EMBEDDING_MODEL`, `OLLAMA_EMBEDDING_DIM`, `OLLAMA_BASE_URL`, and for the Ollama LLM `LLM_TEMPERATURE` and `LLM_MAX_TOKENS`. On the OpenAI side, `OPENAI_BASE_URL` wins over `base_url` and `EMBEDDER_MODEL_NAME` over the embedder `model`.
5. CLI flags (`--ollama-llm-model`, `--model`, `--temperature`, `--max-tokens`, …)

Everything else, including `model_parameters`, `request_timeout`, `ca_bundle` and the OpenAI and Azure models, comes only from YAML. Secrets never go in YAML: `OPENAI_API_KEY`, `AZURE_OPENAI_*` and `NEO4J_PASSWORD` stay in the environment or `.env`.

Credentials are checked at startup. `openai` needs a real `OPENAI_API_KEY`; `azure_openai` needs an endpoint, a deployment, and a key or managed identity. A placeholder key fails fast instead of failing on the first request.

### Ollama

The shipped `providers/ollama.yml`:

```yaml
llm:
  model: "gemma4:12b"
  base_url: "http://localhost:11434/v1"
  temperature: 0.1
  max_tokens: 8192
  request_timeout: 300      # seconds per /api/chat call, cold model loads included
  model_parameters:
    num_ctx: 16384
    num_predict: 8192
    repeat_penalty: 1.1
    top_k: 40
    top_p: 0.9
    keep_alive: "5m"

embedder:
  model: "qwen3-embedding:0.6b"
  base_url: "http://localhost:11434/v1"
  dimension: 1024
```

The LLM talks to Ollama's native `/api/chat`, and `model_parameters` go into the request's `options`:

- `num_ctx`: context window, default 16384. GGUF models reject longer prompts with `OllamaContextOverflowError`; MLX models don't enforce it.
- `num_predict`: hard ceiling on output tokens per call. Each call sends `min(max_tokens, num_predict)`. `-1`, `0` or unset means the client default of 8192, not unlimited.
- `repeat_penalty`, `top_k`, `top_p`, `seed`, `stop`: standard Ollama sampling options.
- `temperature`: overrides `llm.temperature` when set.
- `keep_alive`: how long Ollama keeps the LLM loaded after a request. It's sent as a top-level request field, not an option. A shorter value frees several GB sooner, but the model reloads after each idle gap, which slows ingestion without blocking the agent, because `add_memory` queues its work. It applies to the LLM only. The embedder doesn't send it, so the embedding model follows the Ollama server's `OLLAMA_KEEP_ALIVE`. The trade-offs are spelled out in the comments in `providers/ollama.yml`.

The embedder uses the OpenAI-compatible `/v1/embeddings` endpoint, which takes no `model_parameters`.

### OpenAI

`providers/openai.yml` sets `gpt-5-mini` and `gpt-5-nano` for the LLM and `text-embedding-3-small` for the embedder. Two settings worth knowing about:

```yaml
# providers/openai.local.yml
llm:
  base_url: "https://gateway.example.com/v1"   # OpenAI-compatible gateway; OPENAI_BASE_URL still wins
  ca_bundle: "/etc/ssl/corp-ca.pem"             # absolute path to a PEM file or CA directory
embedder:
  dimension: 1024                                # truncate vectors to this size
```

`ca_bundle` works for `openai` and `azure_openai` only, and is an error on an `ollama` role. Certificate verification is never turned off. Without a `dimension`, the OpenAI embedder uses `EMBEDDING_DIM`, else 1024.

### Azure OpenAI

The endpoint, deployment, API version and key come from `AZURE_OPENAI_*` and `OPENAI_API_KEY`. `providers/azure_openai.yml` holds the models and parameters. The embedder needs an explicit `dimension`. The server refuses to start without one (E17), because the model's native length can't be known without making an embedding call. Set it in `azure_openai.local.yml`: 1536 for `text-embedding-3-small`, 3072 for `text-embedding-3-large`.

## Changing the embedder

Vectors from different embedders aren't comparable, even at the same dimension. The server records which embedder wrote each group. When it starts with a different one, that group is protected: search falls back to keyword matching with a notice, and writes pause. `graphiti-memory-embeddings migrate` re-embeds the group, and `stamp` records the new embedder when the vectors didn't actually change. From a source checkout, run it as `just embeddings …`. The full procedure is in [Embedding migration](../README.md#changing-the-embedding-model).

Configure the embedder here or with `OLLAMA_EMBEDDING_*`, not with the server's `--ollama-embedding-*` flags. The migration CLI can't see the server's flags, so it would resolve a different embedder than the server.

## Overriding an example setting

To try a different LLM locally, copy `providers/ollama.local.yml.example` to `providers/ollama.local.yml` and set only what changes:

```yaml
llm:
  model: "qwen3:14b"
  model_parameters:
    keep_alive: "30m"
```

Keys you leave out keep their values from `ollama.yml`. Restart the server to apply the change.

## Docker

`config/` is copied into the image at build time. Rebuild after editing `models.local.yml` or any provider `*.local.yml`. The dev override (`docker-compose.dev.yml`) mounts `config/` instead, so a restart is enough there.

The compose files also set `OLLAMA_*` environment variables, and those beat the YAML. Check the service's `environment:` block if a YAML change seems to have no effect.

## Checking what resolved

The server logs its resolved providers and models at startup:

```bash
uv run python src/graphiti_mcp_server.py --transport stdio --group-id scratch
```

`just embeddings status` prints the embedder that the migration CLI resolves, followed by each group's recorded state.
