# Graphiti MCP Server

Graphiti is a framework for building and querying temporally-aware knowledge graphs, specifically tailored for AI agents
operating in dynamic environments. Unlike traditional retrieval-augmented generation (RAG) methods, Graphiti
continuously integrates user interactions, structured and unstructured enterprise data, and external information into a
coherent, queryable graph. The framework supports incremental data updates, efficient retrieval, and precise historical
queries without requiring complete graph recomputation, making it suitable for developing interactive, context-aware AI
applications.

This is an experimental Model Context Protocol (MCP) server implementation for Graphiti. The MCP server exposes
Graphiti's key functionality through the MCP protocol, allowing AI assistants to interact with Graphiti's knowledge
graph capabilities.

[![CI](https://github.com/mandelbro/graphiti-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/mandelbro/graphiti-memory/actions/workflows/ci.yml)

## Features

The Graphiti MCP server exposes the following key high-level functions of Graphiti:

- **Episode Management**: Add, retrieve, and delete episodes (text, messages, or JSON data)
- **Entity Management**: Search and manage entity nodes and relationships in the knowledge graph
- **Search Capabilities**: Search for facts (edges) and node summaries using semantic and hybrid search
- **Group Management**: Organize and manage groups of related data with group_id filtering
- **Graph Maintenance**: Clear the graph and rebuild indices
- **Flexible Ollama Configuration**: Fully configurable LLM and embedding models via CLI arguments and environment variables

## Quick Start

### 🚀 Install from PyPI (Recommended)

The fastest way to get started is using `uvx` to install and run from PyPI:

```bash
# Install and run with default settings
uvx montesmakes.graphiti-memory

# Run with custom configuration
uvx montesmakes.graphiti-memory --transport stdio --group-id my-project
```

📖 **For detailed uvx usage and configuration options, see [UVXUSAGE.md](UVXUSAGE.md)**

### 🛠️ Development Installation

For development or to run from source:

```bash
git clone https://github.com/mandelbro/graphiti-memory.git
cd graphiti/mcp_server
```

Or with GitHub CLI:
```bash
gh repo clone mandelbro/graphiti-memory
cd graphiti/mcp_server
```

### For Claude Desktop and other `stdio` only clients

1. Note the full path to this directory.

```
cd graphiti && pwd
```

2. Install the [Graphiti prerequisites](#prerequisites).

3. Configure Claude, Cursor, or other MCP client to use [Graphiti with a `stdio` transport](#integrating-with-mcp-clients). See the client documentation on where to find their MCP configuration files.

### For Cursor and other `sse`-enabled clients

1. Change directory to the `mcp_server` directory

`cd graphiti/mcp_server`

2. Start the service using Docker Compose

`docker compose up`

3. Point your MCP client to `http://localhost:8020/sse`

## Installation

### Quick Start with uvx (Recommended)

The fastest way to get started is using `uvx` to run the server directly:

```bash
# Install and run with default settings
uvx montesmakes.graphiti-memory

# Run with custom configuration
uvx montesmakes.graphiti-memory --transport stdio --group-id my-project

# For detailed uvx usage, see UVXUSAGE.md
```

### Prerequisites

1. Ensure you have Python 3.10 or higher installed.
2. A running Neo4j database (version 5.26 or later required)
3. **Ollama** installed and running (default) OR OpenAI API key for LLM operations

### Ollama Setup (Default)

The server now defaults to using Ollama for LLM operations and embeddings. To set up Ollama:

1. **Install Ollama**: Visit [https://ollama.ai](https://ollama.ai) for installation instructions
2. **Start Ollama**: Run `ollama serve` to start the Ollama server
3. **Pull required models**:
   ```bash
   ollama pull gemma4:12b         # LLM model
   ollama pull qwen3-embedding:0.6b   # Embedding model (1024 dimensions)
   ```

The server will automatically connect to Ollama at `http://localhost:11434/v1` and use these models by default.

> **Ollama version:** use Ollama 0.40.21 or later. Structured output on Apple-silicon (MLX) models needs the xgrammar runtime that earlier Homebrew builds shipped without; those builds return HTTP 501 "structured output is unavailable". See [Recommended models](#available-ollama-models).

### OpenAI Setup (Alternative)

If you prefer to use OpenAI instead of Ollama:

1. Select OpenAI for each role: `LLM_PROVIDER=openai` and `EMBEDDER_PROVIDER=openai` (the two roles are independent; see [Provider selection](#provider-selection-per-role))
2. Configure your OpenAI API key: `OPENAI_API_KEY=your_api_key_here`
3. Optionally customize the models using `MODEL_NAME` and `SMALL_MODEL_NAME` environment variables

### Docker Setup

The project includes Docker Compose configuration for easy deployment. There are several ways to configure Ollama with Docker:

#### Option 1: Use Host Ollama (Recommended)

If you have Ollama running on your host machine:

1. **Start Ollama on your host**:
   ```bash
   ollama serve
   ```

2. **Pull required models**:
   ```bash
   ollama pull gemma4:12b
   ollama pull qwen3-embedding:0.6b
   ```

3. **Start the services**:
   ```bash
   docker compose up
   ```

The server will connect to your host Ollama instance using `host.docker.internal:11434`.

**Note**: The Graphiti core library requires an `OPENAI_API_KEY` environment variable even when using Ollama (for the reranker component). The Docker configuration includes a dummy API key (`abc`) for this purpose.

#### Option 2: Use Containerized Ollama

The base `docker-compose.yml` does not include an Ollama service. To run Ollama in a container, add one yourself, for example in a `docker-compose.override.yml`:

```yaml
services:
  ollama:
    image: ollama/ollama:latest
    ports:
      - "11434:11434"
    volumes:
      - ollama_data:/root/.ollama
  graphiti-mcp:
    environment:
      - OLLAMA_BASE_URL=http://ollama:11434/v1

volumes:
  ollama_data:
```

Then start the services and pull the models inside the container:

```bash
docker compose up -d
docker compose exec ollama ollama pull gemma4:12b
docker compose exec ollama ollama pull qwen3-embedding:0.6b
```

Containerized Ollama on macOS cannot use the GPU, so expect it to be much slower than Option 1.

#### Option 3: Use OpenAI with Docker

To use OpenAI instead of Ollama in Docker:

1. **Create a `.env` file** with your OpenAI configuration:
   ```bash
   LLM_PROVIDER=openai
   EMBEDDER_PROVIDER=openai
   OPENAI_API_KEY=your_openai_api_key_here
   MODEL_NAME=gpt-4o-mini
   ```

2. **Update docker-compose.yml** to use the `.env` file:
   ```yaml
   env_file:
     - .env
   ```

3. **Start the services**:
   ```bash
   docker compose up
   ```

### Local Development Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd mcp_server
   ```

2. **Install dependencies**:
   ```bash
   uv sync
   ```

3. **Set up environment variables** (optional):
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

4. **Start Neo4j** (if using Docker):
   ```bash
   docker compose up neo4j -d
   ```

5. **Run the server**:
   ```bash
   uv run src/graphiti_mcp_server.py --transport sse
   ```

## Configuration

The server supports multiple configuration methods with the following precedence (highest to lowest):
1. **CLI arguments** (highest priority)
2. **Environment variables**
3. **YAML configuration files**
4. **Default values** (lowest priority)

### Configuration Methods

#### YAML Configuration Files (Recommended)

For complex configurations, you can use YAML files in the `config/` directory:

```yaml
# config/providers/ollama.yml
llm:
  model: "gemma4:12b"
  base_url: "http://localhost:11434/v1"
  temperature: 0.1
  max_tokens: 8192
  request_timeout: 300     # Seconds per LLM call (covers cold model loads)
  model_parameters:
    num_ctx: 16384         # Context window size (GGUF models reject longer prompts)
    num_predict: 8192      # Hard ceiling on output tokens per call
    repeat_penalty: 1.1    # Penalty for repeating tokens
    top_k: 40             # Limit token selection to top K
    top_p: 0.9            # Cumulative probability cutoff
```

See the [config/README.md](config/README.md) for detailed information about YAML configuration.

#### Environment Variables

The server uses the following environment variables:

- `NEO4J_URI`: URI for the Neo4j database (default: `bolt://localhost:7687`). Use `bolt://neo4j:7687` only inside Docker Compose, where `neo4j` is the service name; a server running on your host must use `bolt://localhost:7687`, even if your `.env` was written for Docker.
- `NEO4J_USER`: Neo4j username (default: `neo4j`)
- `NEO4J_PASSWORD`: Neo4j password (default: `demodemo`)

### LLM Configuration

The server now defaults to using **Ollama** for LLM operations and embeddings. You can configure it using these environment variables:

#### Provider selection (per role)

The LLM (entity and fact extraction) and the embedder (search vectors) pick their provider independently. For example, run extraction on OpenAI and embeddings on local Ollama.

Precedence per role, highest first:

1. CLI flag (`--llm-provider`, `--embedder-provider`)
2. Env var (`LLM_PROVIDER`, `EMBEDDER_PROVIDER`; an empty value counts as unset)
3. `config/models.local.yml`, then `config/models.yml` (`llm.provider` / `embedder.provider`). The committed `models.yml` sets nothing; put your choice in the gitignored `models.local.yml`.
4. The deprecated `USE_OLLAMA` / `--use-ollama` alias (logs one deprecation warning). `true` selects `ollama`; any other value selects `azure_openai` when that role's Azure endpoint is set, otherwise `openai`.
5. Default: `ollama`

```yaml
# config/models.local.yml
llm:
  provider: openai
embedder:
  provider: ollama
```

Each provider's settings stay in `config/providers/<provider>.yml` (`llm:` and `embedder:` sections), with `*.local.yml` overrides.

- **`base_url`** (`openai` roles): set a gateway in the provider YAML. `OPENAI_BASE_URL` still wins when both are set (a conflict is logged), and the resolved URL is logged at startup (never the key).
- **`dimension`** (embedder): truncates vectors to that size. For `openai`, unset means `EMBEDDING_DIM`, else 1024 (the previous behavior). For `ollama`, `OLLAMA_EMBEDDING_DIM` and `--ollama-embedding-dim` still win over YAML (default 1024, for `qwen3-embedding:0.6b`). **An explicit dimension is now required for `azure_openai`**: leaving `embedder.dimension` unset fails at startup (E17), because the model's native length is not known without an embed call. Set it in `config/providers/azure_openai.local.yml` (1536 for `text-embedding-3-small`, 3072 for `text-embedding-3-large`). **Do not switch the embedder (provider, model or dimension) on a group that already has vectors without migrating it**; vectors from different embedders are not comparable, and a matching dimension does not make them compatible. See [Embedding migration](#embedding-migration).
- **`ca_bundle`** (`openai` and `azure_openai` roles): path to a PEM file or CA directory for a gateway behind a corporate CA. Use an **absolute path**: relative paths resolve against the process working directory (`/app` in Docker). Verification is never disabled. `ca_bundle` on an `ollama` role is an error.
- **Credentials are checked at startup:** an `openai` role needs a real `OPENAI_API_KEY` (the Docker placeholder `abc` is rejected), and an `azure_openai` role needs its endpoint, deployment name, and an API key or managed identity.
- **Docker:** `config/` is baked into the image, so editing `models.local.yml` or a provider `*.local.yml` needs a rebuild (`docker compose -f docker-compose.local.yml build graphiti-mcp-<group>`; `just start` does not rebuild). Env vars set via `.env` do not.
- **Personal `docker-compose.local.yml`:** replace `USE_OLLAMA: ${USE_OLLAMA:-true}` with `LLM_PROVIDER: ${LLM_PROVIDER:-}` and `EMBEDDER_PROVIDER: ${EMBEDDER_PROVIDER:-}` (see `docker-compose.local.example.yml`). The old line keeps working through the alias, with one deprecation warning per container.

#### Ollama Configuration (Default)
- `LLM_PROVIDER` / `EMBEDDER_PROVIDER`: provider per role, one of `ollama` (default), `openai`, `azure_openai`. See [Provider selection](#provider-selection-per-role). `USE_OLLAMA` is deprecated.
- `OLLAMA_BASE_URL`: Ollama base URL (default: `http://localhost:11434/v1`)
- `OLLAMA_LLM_MODEL`: Ollama LLM model name (default: `gemma4:12b`)
- `OLLAMA_EMBEDDING_MODEL`: Ollama embedding model name (default: `qwen3-embedding:0.6b`)
- `OLLAMA_EMBEDDING_DIM`: Ollama embedding dimension (default: `1024`)
- `LLM_MAX_TOKENS`: Maximum tokens for LLM responses (default: `8192`)

**Ollama Model Parameters:** You can now configure Ollama-specific model parameters like `num_ctx`, `top_p`, `repeat_penalty`, etc. using YAML configuration files. This provides fine-grained control over model behavior that wasn't previously available through environment variables alone.

#### OpenAI Configuration (Alternative)
To use OpenAI for a role, set that role's provider to `openai` (`LLM_PROVIDER=openai` and/or `EMBEDDER_PROVIDER=openai`) and configure:
- `OPENAI_API_KEY`: OpenAI API key (required for LLM operations)
- `OPENAI_BASE_URL`: Optional base URL for OpenAI API (overrides a YAML `base_url`)
- `MODEL_NAME`: OpenAI model name to use for LLM operations (default: `gpt-4.1-mini`)
- `SMALL_MODEL_NAME`: OpenAI model name to use for smaller LLM operations (default: `gpt-4.1-nano`)
- `LLM_TEMPERATURE`: Temperature for LLM responses (0.0-2.0)
- `LLM_MAX_TOKENS`: Maximum tokens for LLM responses (default: `8192`)

#### Azure OpenAI Configuration (Alternative)
To use Azure OpenAI for a role, set that role's provider to `azure_openai` and configure:
- `AZURE_OPENAI_ENDPOINT`: Azure OpenAI LLM endpoint URL
- `AZURE_OPENAI_DEPLOYMENT_NAME`: Azure OpenAI LLM deployment name
- `AZURE_OPENAI_API_VERSION`: Azure OpenAI LLM API version
- `AZURE_OPENAI_EMBEDDING_API_KEY`: Azure OpenAI Embedding deployment key (if different from `OPENAI_API_KEY`)
- `AZURE_OPENAI_EMBEDDING_ENDPOINT`: Azure OpenAI Embedding endpoint URL
- `AZURE_OPENAI_EMBEDDING_DEPLOYMENT_NAME`: Azure OpenAI embedding deployment name
- `AZURE_OPENAI_EMBEDDING_API_VERSION`: Azure OpenAI API version
- `AZURE_OPENAI_USE_MANAGED_IDENTITY`: Use Azure Managed Identities for authentication
- `LLM_MAX_TOKENS`: Maximum tokens for LLM responses (default: `8192`)

#### General Configuration
- `SEMAPHORE_LIMIT`: Episode processing concurrency. See [Concurrency and LLM Provider 429 Rate Limit Errors](#concurrency-and-llm-provider-429-rate-limit-errors)
- `MCP_SERVER_PORT`: Port for the MCP server when using SSE transport (default: 8020)

You can set these variables in a `.env` file in the project directory. A sample configuration file (`sample_env.txt`) is provided with all available options and their default values.

## Running the Server

To run the Graphiti MCP server directly using `uv`:

```bash
uv run src/graphiti_mcp_server.py
```

With options:

```bash
uv run src/graphiti_mcp_server.py --model gpt-4.1-mini --transport sse
```

Available arguments:

- `--model`: Overrides the `MODEL_NAME` environment variable (only when not using Ollama).
- `--small-model`: Overrides the `SMALL_MODEL_NAME` environment variable (only when not using Ollama).
- `--temperature`: Overrides the `LLM_TEMPERATURE` environment variable.
- `--max-tokens`: Overrides the `LLM_MAX_TOKENS` environment variable.
- `--transport`: Choose the transport method (sse or stdio, default: sse)
- `--port`: Port to bind the MCP server to (default: 8020)
- `--group-id`: Set a namespace for the graph (optional). If not provided, defaults to "default".
- `--destroy-graph`: If set, destroys all Graphiti graphs on startup.
- `--use-custom-entities`: Enable entity extraction using the predefined ENTITY_TYPES

#### Ollama Configuration Arguments
- `--llm-provider {ollama,openai,azure_openai}` / `--embedder-provider {ollama,openai,azure_openai}`: provider per role
- `--use-ollama`: **Deprecated** alias; `true` selects Ollama for both roles, any other value selects OpenAI (or Azure when an Azure endpoint is set)
- `--ollama-base-url`: Ollama base URL (default: http://localhost:11434/v1)
- `--ollama-llm-model`: Ollama LLM model name (default: gemma4:12b)
- `--ollama-embedding-model`: Ollama embedding model name (default: qwen3-embedding:0.6b)
- `--ollama-embedding-dim`: Ollama embedding dimension (default: 1024)

> The `graphiti-memory-embeddings` CLI cannot see these `--ollama-embedding-*` flags. Configure the embedder with the provider YAML or the `OLLAMA_EMBEDDING_*` environment variables, so the server and the CLI resolve the same one.

### Ollama Configuration Examples

The Graphiti MCP server provides flexible configuration options for Ollama models. Here are some common use cases:

#### Basic Configuration Examples

**Use default models:**
```bash
# With default .env configuration
uv run src/graphiti_mcp_server.py

# Or explicitly set in .env file:
# LLM_PROVIDER=ollama
# EMBEDDER_PROVIDER=ollama
# OLLAMA_LLM_MODEL=gemma4:12b
# OLLAMA_EMBEDDING_MODEL=qwen3-embedding:0.6b
```

**Use a different LLM model:**
```bash
uv run src/graphiti_mcp_server.py --ollama-llm-model llama3.2:3b
```

**Use a different embedding model with custom dimension:**
```bash
uv run src/graphiti_mcp_server.py --ollama-embedding-model all-minilm-l6-v2 --ollama-embedding-dim 384
```

**Use custom max tokens for larger responses:**
```bash
uv run src/graphiti_mcp_server.py --max-tokens 32768
```

**Connect to a remote Ollama server:**
```bash
uv run src/graphiti_mcp_server.py --ollama-base-url http://remote-server:11434/v1 --ollama-llm-model llama3.2:8b
```

#### Environment Variable Configuration

You can also configure Ollama models using environment variables in a `.env` file:

```bash
# Create or edit .env file
nano .env
```

Add the following variables to your `.env` file:

```env
# Ollama Configuration
OLLAMA_LLM_MODEL=mistral:7b
OLLAMA_EMBEDDING_MODEL=all-minilm-l6-v2
OLLAMA_EMBEDDING_DIM=384
LLM_TEMPERATURE=0.1
LLM_MAX_TOKENS=32768
```

Then run the server:

```bash
uv run src/graphiti_mcp_server.py
```

#### Configuration Priority

The configuration system follows this priority order (highest to lowest):

1. **CLI arguments** - Override all other settings
2. **Environment variables** - Provide defaults that can be overridden by CLI
3. **Default values** - Built-in defaults for all settings

#### Available Ollama Models

**Recommended LLM models** (tested end to end with graphiti's ingestion pipeline):
- `gemma4:12b` (default) - About 20s per episode on an M4 Max; correct entities, occasionally merges or duplicates facts
- `qwen3.8:27b` - About 40s per episode; more atomic facts and cleaner entity names; needs about 18 GB

The client sends `think: false`, but thinking-only model variants ignore it and spend their output budget reasoning. The client rejects those with `OllamaThinkingOnlyModelError`; use an instruct tag instead (for example `qwen3-vl:8b-instruct` rather than the bare `qwen3-vl:8b`). Reasoning models such as `deepseek-r1` are not recommended.

If an MLX model stalls emitting whitespace until it hits the output cap (Ollama issue #18567), the client raises `OllamaOutputTruncatedError`; switch to the model's GGUF tag (for example `qwen3.8:27b-q4_K_M`).

**Common Embedding Models:**
- `qwen3-embedding:0.6b` (default, 1024 dimensions) - High-quality multilingual embeddings
- `nomic-embed-text` (768 dimensions) - The previous default; groups embedded with it need `graphiti-memory-embeddings migrate`
- `nomic-embed-text-v2` - Improved version of `nomic-embed-text`
- `all-minilm-l6-v2` - Fast, efficient embeddings
- `all-MiniLM-L6-v2` - Alternative spelling for the same model
- `text-embedding-ada-002` - OpenAI-compatible embeddings

#### Performance Considerations

- **Smaller models** (3B parameters) are faster but may have lower quality
- **Larger models** (7B+ parameters) provide better quality but require more resources
- **Embedding dimensions** affect both performance and storage requirements
- **Remote Ollama servers** can be used for distributed deployments

### Concurrency and LLM Provider 429 Rate Limit Errors

Graphiti's ingestion pipelines are designed for high concurrency, controlled by the `SEMAPHORE_LIMIT` environment variable.
By default, `SEMAPHORE_LIMIT` is set to `10` concurrent operations to help prevent `429` rate limit errors from your LLM provider. If you encounter such errors, try lowering this value.

If your LLM provider allows higher throughput, you can increase `SEMAPHORE_LIMIT` to boost episode ingestion performance.

### Docker Deployment

The Graphiti MCP server can be deployed using Docker. The Dockerfile uses `uv` for package management, ensuring
consistent dependency installation.

#### Environment Configuration

Before running the Docker Compose setup, you need to configure the environment variables. You have two options:

1. **Using a .env file** (recommended):

   - Copy the provided `.env.example` file to create a `.env` file:
     ```bash
     cp .env.example .env
     ```
   - Edit the `.env` file to set your OpenAI API key and other configuration options:
     ```
     # Required for LLM operations
     OPENAI_API_KEY=your_openai_api_key_here
     MODEL_NAME=gpt-4.1-mini
     # Optional: OPENAI_BASE_URL only needed for non-standard OpenAI endpoints
     # OPENAI_BASE_URL=https://api.openai.com/v1
     ```
   - The Docker Compose setup is configured to use this file if it exists (it's optional)

2. **Using environment variables directly**:
   - You can also set the environment variables when running the Docker Compose command:
     ```bash
     OPENAI_API_KEY=your_key MODEL_NAME=gpt-4.1-mini docker compose up
     ```

#### Neo4j Configuration

The Docker Compose setup includes a Neo4j container with the following default configuration:

- Username: `neo4j`
- Password: `demodemo`
- URI: `bolt://neo4j:7687` (from within the Docker network)
- Memory settings optimized for development use

#### Running with Docker Compose

A Graphiti MCP container is available at: `zepai/knowledge-graph-mcp`. The latest build of this container is used by the Compose setup below.

Start the services using Docker Compose:

```bash
docker compose up
```

Or if you're using an older version of Docker Compose:

```bash
docker-compose up
```

This will start both the Neo4j database and the Graphiti MCP server. The Docker setup:

- Uses `uv` for package management and running the server
- Installs dependencies from the `pyproject.toml` file
- Connects to the Neo4j container using the environment variables
- Exposes the server on port 8020 for HTTP-based SSE transport
- Includes a healthcheck for Neo4j to ensure it's fully operational before starting the MCP server

## Integrating with MCP Clients

### Configuration

To use the Graphiti MCP server with an MCP-compatible client, configure it to connect to the server:

> [!IMPORTANT]
> You will need the Python package manager, `uv` installed. Please refer to the [`uv` install instructions](https://docs.astral.sh/uv/getting-started/installation/).
>
> Ensure that you set the full path to the `uv` binary and your Graphiti project folder.

#### Using Ollama (Default)

**Basic Ollama configuration:**
```json
{
  "mcpServers": {
    "graphiti-memory": {
      "transport": "stdio",
      "command": "/Users/<user>/.local/bin/uv",
      "args": [
        "run",
        "--isolated",
        "--directory",
        "/Users/<user>/dev/graphiti-memory",
        "--project",
        ".",
        "src/graphiti_mcp_server.py",
        "--transport",
        "stdio"
      ],
      "env": {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "password"
      }
    }
  }
}
```

**Custom Ollama models via CLI arguments:**
```json
{
  "mcpServers": {
    "graphiti-memory": {
      "transport": "stdio",
      "command": "/Users/<user>/.local/bin/uv",
      "args": [
        "run",
        "--isolated",
        "--directory",
        "/Users/<user>/dev/graphiti-memory",
        "--project",
        ".",
        "src/graphiti_mcp_server.py",
        "--transport",
        "stdio",
        "--ollama-llm-model",
        "llama3.2:3b",
        "--ollama-embedding-model",
        "all-minilm-l6-v2",
        "--ollama-embedding-dim",
        "384"
      ],
      "env": {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "password"
      }
    }
  }
}
```

**Custom Ollama models via environment variables:**
```json
{
  "mcpServers": {
    "graphiti-memory": {
      "transport": "stdio",
      "command": "/Users/<user>/.local/bin/uv",
      "args": [
        "run",
        "--isolated",
        "--directory",
        "/Users/<user>/dev/graphiti-memory",
        "--project",
        ".",
        "src/graphiti_mcp_server.py",
        "--transport",
        "stdio"
      ],
      "env": {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "password",
        "OLLAMA_LLM_MODEL": "mistral:7b",
        "OLLAMA_EMBEDDING_MODEL": "nomic-embed-text-v2",
        "OLLAMA_EMBEDDING_DIM": "768",
        "LLM_TEMPERATURE": "0.1",
        "LLM_MAX_TOKENS": "32768"
      }
    }
  }
}
```

#### Using OpenAI (Alternative)

```json
{
  "mcpServers": {
    "graphiti-memory": {
      "transport": "stdio",
      "command": "/Users/<user>/.local/bin/uv",
      "args": [
        "run",
        "--isolated",
        "--directory",
        "/Users/<user>/dev/graphiti-memory",
        "--project",
        ".",
        "src/graphiti_mcp_server.py",
        "--transport",
        "stdio"
      ],
      "env": {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "password",
        "LLM_PROVIDER": "openai",
        "EMBEDDER_PROVIDER": "openai",
        "OPENAI_API_KEY": "sk-XXXXXXXX",
        "MODEL_NAME": "gpt-4.1-mini"
      }
    }
  }
}
```

For SSE transport (HTTP-based), you can use this configuration:

```json
{
  "mcpServers": {
    "graphiti-memory": {
      "transport": "sse",
      "url": "http://localhost:8020/sse"
    }
  }
}
```

## Available Tools

The Graphiti MCP server exposes the following tools:

- `add_episode`: Add an episode to the knowledge graph (supports text, JSON, and message formats)
- `search_nodes`: Search the knowledge graph for relevant node summaries
- `search_facts`: Search the knowledge graph for relevant facts (edges between entities)
- `delete_entity_edge`: Delete an entity edge from the knowledge graph
- `delete_episode`: Delete an episode from the knowledge graph
- `get_entity_edge`: Get an entity edge by its UUID
- `get_episodes`: Get the most recent episodes for a specific group
- `clear_graph`: Delete all data for one `group_id` (defaults to the server's group); other groups are never touched
- `migrate_embeddings`: Re-embed one group with the configured embedder; `confirm=False` returns the plan, `confirm=True` asks the user to approve first
- `get_status`: Get the status of the Graphiti MCP server and Neo4j connection and the embedder state of each group

## Working with JSON Data

The Graphiti MCP server can process structured JSON data through the `add_episode` tool with `source="json"`. This
allows you to automatically extract entities and relationships from structured data:

```

add_episode(
name="Customer Profile",
episode_body="{\"company\": {\"name\": \"Acme Technologies\"}, \"products\": [{\"id\": \"P001\", \"name\": \"CloudSync\"}, {\"id\": \"P002\", \"name\": \"DataMiner\"}]}",
source="json",
source_description="CRM data"
)

```

## Integrating with the Cursor IDE

To integrate the Graphiti MCP Server with the Cursor IDE, follow these steps:

1. Run the Graphiti MCP server using the SSE transport:

```bash
python src/graphiti_mcp_server.py --transport sse --use-custom-entities --group-id <your_group_id>
```

Hint: specify a `group_id` to namespace graph data. If you do not specify a `group_id`, the server will use "default" as the group_id.

or

```bash
docker compose up
```

2. Configure Cursor to connect to the Graphiti MCP server.

```json
{
  "mcpServers": {
    "graphiti-memory": {
      "url": "http://localhost:8020/sse"
    }
  }
}
```

3. Add the Graphiti rules to Cursor's User Rules. See [cursor_rules.md](cursor_rules.md) for details.

4. Kick off an agent session in Cursor.

The integration enables AI assistants in Cursor to maintain persistent memory through Graphiti's knowledge graph
capabilities.

## Integrating with Claude Desktop (Docker MCP Server)

The Graphiti MCP Server container uses the SSE MCP transport. Claude Desktop does not natively support SSE, so you'll need to use a gateway like `mcp-remote`.

1.  **Run the Graphiti MCP server using SSE transport**:

    ```bash
    docker compose up
    ```

2.  **(Optional) Install `mcp-remote` globally**:
    If you prefer to have `mcp-remote` installed globally, or if you encounter issues with `npx` fetching the package, you can install it globally. Otherwise, `npx` (used in the next step) will handle it for you.

    ```bash
    npm install -g mcp-remote
    ```

3.  **Configure Claude Desktop**:
    Open your Claude Desktop configuration file (usually `claude_desktop_config.json`) and add or modify the `mcpServers` section as follows:

    ```json
    {
      "mcpServers": {
        "graphiti-memory": {
          // You can choose a different name if you prefer
          "command": "npx", // Or the full path to mcp-remote if npx is not in your PATH
          "args": [
            "mcp-remote",
            "http://localhost:8020/sse" // Ensure this matches your Graphiti server's SSE endpoint
          ]
        }
      }
    }
    ```

    If you already have an `mcpServers` entry, add `graphiti-memory` (or your chosen name) as a new key within it.

4.  **Restart Claude Desktop** for the changes to take effect.

## Embedding migration

The server records which embedder wrote each group's vectors. If you change the embedder (the provider, the model or the dimension), a group written by another one reads as `unverified` or `mismatch`: search falls back to keyword results with a notice, and writes to that group are paused, until you resolve it. The default embedder is `qwen3-embedding:0.6b` at 1024 dimensions; a group embedded with another model (for example the previous default, `nomic-embed-text` at 768) needs `graphiti-memory-embeddings migrate`.

**Back up Neo4j before migrating.** Migration rewrites every vector in a group (it writes shadow copies first and swaps them in at the end, and it can be resumed or aborted until the swap). A backup is the only way back after the swap, other than migrating again with the old embedder.

Configure the embedder with the provider YAML (`config/providers/<provider>.yml` and its `*.local.yml`) or the `OLLAMA_EMBEDDING_*` environment variables. The CLI resolves the embedder the same way the server does, but it cannot see the server's `--ollama-embedding-*` flags.

```bash
graphiti-memory-embeddings status [--group G] [--probe]
graphiti-memory-embeddings stamp   (--group G | --all) (--from-config | --model M --dimension N [--provider P]) [--force] (--yes | --dry-run)
graphiti-memory-embeddings migrate (--group G | --all) [--dry-run] [--batch-size 64] [--takeover] [--yes]
graphiti-memory-embeddings abort   --group G --yes
```

- **`status`** lists each group's state (`new`, `match`, `unverified`, `mismatch`, `migrating`, `stalled`); `--probe` also lists the vector sizes stored.
- **`stamp`** records which embedder wrote a group's existing vectors, without changing them. Use it when you did not change embedders. `--from-config` samples stored vectors and refuses unless the configured embedder reproduces them; `--dry-run` prints the sample count, minimum and median and writes nothing.
- **`migrate`** re-embeds a group with the configured embedder. `--dry-run` prints the plan and a time estimate. A stalled run resumes when you run it again; `--takeover` (one group only) supersedes a live run.
- **`abort`** abandons a stalled migration before its swap phase.

Every invocation prints the resolved embedder and the Neo4j URI (without credentials) first. Writes need `--yes`. Exit code 0 means done or nothing to do, 2 means refused with nothing written, 1 means failed while running; error lines start with their code (for example `E5b:`). `--all` goes group by group: a refused group is reported and the run continues, a failure stops the rest.

**From a repo checkout:** `just embeddings migrate --all --dry-run`, then `just embeddings migrate --all --yes`.

**In Docker:** `docker compose exec graphiti-mcp-<group> uv run python -m src.embedding_profile.cli migrate --all --dry-run`.

A client that supports elicitation can also call the `migrate_embeddings` MCP tool, which shows the plan and asks you to confirm; the CLI with `--yes` is the path that does not depend on the client.

## Troubleshooting

### Ollama Configuration Issues

**Server won't start with Ollama:**
- Ensure Ollama is installed and running: `ollama serve`
- Check that required models are pulled: `ollama list`
- Verify Ollama server is accessible: `curl http://localhost:11434/v1/models`
- Check that `LLM_PROVIDER` / `EMBEDDER_PROVIDER` are unset or `ollama` (the default), and that `USE_OLLAMA` (deprecated) is not `false`

**Model not found errors:**
- Pull the required model: `ollama pull <model-name>`
- Check model name spelling (case-sensitive)
- Verify model is available in Ollama library

**Embedding dimension mismatch:**
- Ensure `OLLAMA_EMBEDDING_DIM` matches your embedding model's output dimension
- Common dimensions: 384 (all-minilm-l6-v2), 768 (nomic-embed-text), 1024 (qwen3-embedding:0.6b, the default), 1536 (`text-embedding-3-small`)

**Performance issues:**
- Try smaller models for faster response times
- Adjust `SEMAPHORE_LIMIT` for concurrency control
- Consider using remote Ollama servers for distributed workloads

### General Issues

**Neo4j connection errors:**
- Verify Neo4j is running and accessible
- Check connection credentials and URI
- Ensure Neo4j version is 5.26 or later

**MCP client connection issues:**
- Verify transport method (stdio vs sse) matches client requirements
- Check port configuration for SSE transport
- Ensure firewall allows connections on configured ports

## Requirements

- Python 3.10 or higher
- Neo4j database (version 5.26 or later required)
- **Ollama** installed and running (default) OR OpenAI API key (for LLM operations)
- MCP-compatible client

## Telemetry

The Graphiti MCP server uses the Graphiti core library, which includes anonymous telemetry collection. When you initialize the Graphiti MCP server, anonymous usage statistics are collected to help improve the framework.

### What's Collected

- Anonymous identifier and system information (OS, Python version)
- Graphiti version and configuration choices (LLM provider, database backend, embedder type)
- **No personal data, API keys, or actual graph content is ever collected**

### How to Disable

To disable telemetry in the MCP server, set the environment variable:

```bash
export GRAPHITI_TELEMETRY_ENABLED=false
```

Or add it to your `.env` file:

```
GRAPHITI_TELEMETRY_ENABLED=false
```

For complete details about what's collected and why, see the [Telemetry section in the main Graphiti README](../README.md#telemetry).

## 📦 Distribution and Publishing

This project is automatically published to PyPI using GitHub Actions and trusted publishing:

- **PyPI**: https://pypi.org/project/montesmakes.graphiti-memory/
- **Installation**: `uvx montesmakes.graphiti-memory` or `uv tool install montesmakes.graphiti-memory`

### For Maintainers

- **Release Process**: Use `scripts/prepare-release.sh` to prepare new releases
- **Publishing Setup**: See [docs/PYPI_SETUP.md](docs/PYPI_SETUP.md) for complete PyPI configuration
- **Manual Testing**: Use the "Manual Package Test" GitHub Action workflow

Releases are automatically published to PyPI when a new GitHub release is created. TestPyPI deployment happens automatically on pushes to the `main` branch.

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/mandelbro/graphiti-memory.git
   cd graphiti/mcp_server
   ```

2. **Install dependencies**:
   ```bash
   uv sync --extra dev
   ```

3. **Run tests**:
   ```bash
   uv run pytest
   ```

4. **Format and lint**:
   ```bash
   uv run ruff format
   uv run ruff check
   ```

## License

This project is licensed under the same license as the parent Graphiti project.
