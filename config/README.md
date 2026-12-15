# Configuration Directory

This directory contains YAML-based configuration files for the Graphiti MCP Server. The configuration system supports different hierarchies for different types of configuration:

## Provider Configuration Hierarchy
For provider-specific settings (models, URLs, parameters):
1. **Default values** (lowest priority) - defined in code
2. **Base YAML files** - e.g., `providers/ollama.yml`
3. **Local override files** - e.g., `providers/ollama.local.yml`
4. **CLI arguments** (highest priority) - passed when starting the server

## Other Configuration Hierarchy
For general settings and sensitive data:
1. **Default values** (lowest priority) - defined in code
2. **YAML configuration files** - defined in this directory
3. **Environment variables** - for sensitive data like API keys
4. **CLI arguments** (highest priority) - passed when starting the server

## Directory Structure

```
config/
├── providers/              # Provider-specific configurations
│   ├── ollama.yml         # Base Ollama configuration
│   ├── ollama.local.yml   # Local Ollama overrides (optional)
│   ├── openai.yml         # Base OpenAI configuration
│   ├── openai.local.yml   # Local OpenAI overrides (optional)
│   ├── azure_openai.yml   # Base Azure OpenAI configuration
│   ├── azure_openai.local.yml # Local Azure OpenAI overrides (optional)
│   └── ollama.local.yml.example # Example local override file
├── database/
│   └── neo4j.yml          # Neo4j database configuration
├── server.yml             # General server configuration
└── README.md              # This file
```

## Local Override Files

Local override files (`.local.yml`) allow you to customize configuration without modifying the base files. This is perfect for:
- Personal development settings
- Environment-specific configurations
- Experimenting with different models or parameters

**Example**: Copy `providers/ollama.local.yml.example` to `providers/ollama.local.yml` and modify as needed.

**Git**: Local override files should be added to `.gitignore` to prevent committing personal settings.

## Provider Configuration

### Ollama (providers/ollama.yml)

The Ollama configuration supports model-specific parameters that are passed directly to the Ollama API:

```yaml
llm:
  model: "gemma4:12b"
  base_url: "http://localhost:11434/v1"
  temperature: 0.1
  max_tokens: 8192
  request_timeout: 300     # Seconds per LLM call
  model_parameters:
    num_ctx: 16384         # Context window size
    num_predict: 8192      # Hard ceiling on output tokens per call
    repeat_penalty: 1.1    # Penalty for repeating tokens
    top_k: 40             # Limit token selection to top K
    top_p: 0.9            # Cumulative probability cutoff
```

**Supported Ollama Model Parameters:**
- `num_ctx`: Context window size (default 16384). GGUF models reject prompts longer than this with `OllamaContextOverflowError`; MLX models do not enforce it.
- `num_predict`: Hard ceiling on output tokens per call. Each call sends `min(max_tokens, num_predict)`; `-1`, `0`, or unset means the client default of 8192, not unlimited.
- `repeat_penalty`: Penalty for repeating tokens (1.0 = no penalty)
- `top_k`: Limit next token selection to K most probable tokens
- `top_p`: Cumulative probability cutoff for token selection
- `temperature`: Model-level temperature; overrides `llm.temperature` when set
- `keep_alive`: How long Ollama keeps the model loaded (sent as a top-level request field, not an option)
- `seed`: Random seed for reproducible outputs
- `stop`: Array of stop sequences

### OpenAI (providers/openai.yml)

Standard OpenAI configuration with model parameters:

```yaml
llm:
  model: "gpt-4o-mini"
  temperature: 0.0
  max_tokens: 8192
  model_parameters:
    presence_penalty: 0.0
    frequency_penalty: 0.0
    top_p: 1.0
```

### Azure OpenAI (providers/azure_openai.yml)

Azure OpenAI configuration (endpoints and keys still use environment variables):

```yaml
llm:
  model: "gpt-4o-mini"
  temperature: 0.0
  max_tokens: 8192
```

## Environment Variables

Environment variables are now primarily used for sensitive credentials and system-level configuration:

```bash
# Required for OpenAI/Azure providers
export OPENAI_API_KEY="your-api-key"
export AZURE_OPENAI_ENDPOINT="https://your-resource.openai.azure.com/"

# System configuration
# Which provider each role uses (not a provider setting; see "Provider selection" below)
export LLM_PROVIDER="ollama"        # ollama | openai | azure_openai
export EMBEDDER_PROVIDER="ollama"
export NEO4J_PASSWORD="your-password"
```

**Note**: Provider-specific settings (models, URLs, parameters) are no longer configurable via environment variables. Use local override files instead. Choosing *which* provider a role uses is not a provider setting, so `LLM_PROVIDER` / `EMBEDDER_PROVIDER` (and the CLI flags) are allowed.

## Provider selection

`config/models.yml` documents the selector keys and sets no values. Put your choice in `config/models.local.yml` (gitignored):

```yaml
llm:
  provider: openai        # ollama | openai | azure_openai
embedder:
  provider: ollama
```

Precedence per role, highest first: CLI flag (`--llm-provider`, `--embedder-provider`), env var (`LLM_PROVIDER`, `EMBEDDER_PROVIDER`; empty means unset), `models.local.yml`, `models.yml`, the deprecated `USE_OLLAMA` alias, then the default `ollama`. A role section that is not a mapping (for example `llm: openai`) is an error naming the file and the role, unless a higher-precedence source already decided the role.

Each role then reads its settings from `providers/<provider>.yml` (`llm:` or `embedder:` section) plus `providers/<provider>.local.yml`:

```yaml
# providers/openai.local.yml
llm:
  base_url: "https://gateway.example.com/v1"   # OPENAI_BASE_URL still wins when set
  ca_bundle: "/etc/ssl/corp-ca.pem"             # absolute path; openai and azure_openai only
embedder:
  dimension: 1024                                # truncate vectors; unset keeps today's behavior
```

- `dimension`: `openai` unset means `EMBEDDING_DIM`, else 1024; `azure_openai` requires it (unset fails at startup, E17: set it in `azure_openai.local.yml` to the model's native length, 1536 for `text-embedding-3-small`, 3072 for `-3-large`); `ollama` uses `OLLAMA_EMBEDDING_DIM` / `--ollama-embedding-dim`, then YAML, then 1024.
- The default Ollama embedder is `qwen3-embedding:0.6b` at 1024 (the shipped `providers/ollama.yml` and the code defaults agree). Its `embedder:` section takes no `model_parameters`: the embedder uses the OpenAI-compatible `/v1/embeddings` endpoint, which ignores them.
- Never change the embedder on a group that already holds vectors without migrating it: groups embedded with another model (for example the previous default, `nomic-embed-text` at 768) need `graphiti-memory-embeddings migrate`; see the README's Embedding migration section. Configure the embedder here or with `OLLAMA_EMBEDDING_*`, not with the server's `--ollama-embedding-*` flags, which the CLI cannot see.
- `ca_bundle`: a PEM file or CA directory; verification is never disabled; an error on an `ollama` role.
- Credentials are validated at startup (real `OPENAI_API_KEY` for `openai`; endpoint, deployment and key or managed identity for `azure_openai`).
- `config/` is baked into the Docker image: rebuild after editing `models.local.yml` or a provider `*.local.yml`.

## Configuration Examples

### Using Local Overrides

1. **Base configuration** (`providers/ollama.yml`):
```yaml
llm:
  model: "gpt-oss:latest"
  temperature: 0.1
  max_tokens: 50000
```

2. **Local override** (`providers/ollama.local.yml`):
```yaml
llm:
  model: "llama3.1:8b"
  temperature: 0.3
```

3. **Result**: Model and temperature from local file, max_tokens from base file.

### CLI Override Example

```bash
# Override any setting via CLI
uv run src/graphiti_mcp_server.py --temperature 0.7
```

CLI arguments always take highest precedence.

## Adding New Providers

To add a new provider:

1. Create `providers/new_provider.yml`
2. Add provider-specific configuration structure
3. Update the ConfigLoader to support the new provider
4. Extend GraphitiLLMConfig to handle the new provider

## Testing Configuration

You can test your configuration by running:

```bash
# Test with current configuration
uv run src/graphiti_mcp_server.py --help

# Test with specific provider
LLM_PROVIDER=ollama EMBEDDER_PROVIDER=ollama uv run src/graphiti_mcp_server.py --transport sse
```

Check the logs to see which configuration values are being used.
