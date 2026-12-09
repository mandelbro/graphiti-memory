# Discovery: Anthropic LLM Provider Support for graphiti-memory-mcp

## Executive Summary

### The One-Liner
Add native Anthropic Claude support to graphiti-memory-mcp, enabling Claude Code users to use their existing API key with zero additional configuration.

### The Problem
The graphiti-memory-mcp project currently supports three LLM providers:
- **Ollama** (default, local)
- **OpenAI** (cloud)
- **Azure OpenAI** (enterprise cloud)

Anthropic's Claude models are not supported despite:
1. graphiti-core v0.21.0 already including a native `AnthropicClient`
2. Claude Code users already having `ANTHROPIC_API_KEY` in their environment
3. Strong demand for Claude model support in MCP-based memory systems

### The Solution
Implement Anthropic as a first-class LLM provider option using graphiti-core's existing `AnthropicClient`, with automatic environment variable detection for seamless Claude Code integration.

### The Work
- **Effort**: 4-6 hours (small, well-scoped change)
- **Timeline**: 1 day
- **Team Needs**: 1 developer familiar with the codebase

### The Risks
1. **Breaking change potential**: Low - additive change, existing providers unchanged
2. **Dependency conflicts**: Low - graphiti-core already supports anthropic extra
3. **Configuration complexity**: Mitigated by auto-detection pattern

---

## Problem Statement

### Why Add Anthropic Support?

1. **Natural Fit for Claude Code**: Claude Code users already have `ANTHROPIC_API_KEY` available in their environment. MCP servers inherit the parent process's environment, meaning graphiti-memory-mcp could use Anthropic with zero additional user configuration.

2. **Model Diversity**: Claude models offer different performance characteristics than OpenAI models, giving users flexibility in choosing their preferred LLM for memory operations.

3. **Enterprise Demand**: Many organizations standardize on Anthropic and need memory systems that work with their existing API credentials.

4. **Upstream Support Ready**: graphiti-core v0.21.0 already includes a fully functional `AnthropicClient` that just needs to be wired up.

---

## Current State Analysis

### Provider Selection Architecture

The current implementation uses a cascading decision tree for provider selection:

```
USE_OLLAMA env var
    |
    +-- true (default) --> OllamaClient
    |
    +-- false
         |
         +-- AZURE_OPENAI_ENDPOINT set --> AzureOpenAILLMClient
         |
         +-- no Azure endpoint --> OpenAIClient
```

**Key Files:**
- `/src/config/llm_config.py` - LLM configuration and client factory (417 lines)
- `/src/config/embedder_config.py` - Embedder configuration (221 lines)
- `/src/config/server_config.py` - Main server configuration (78 lines)
- `/src/initialization/graphiti_client.py` - Graphiti client initialization (333 lines)
- `/src/initialization/server_setup.py` - CLI argument parsing (191 lines)

### Current GraphitiLLMConfig Structure

```python
class GraphitiLLMConfig(BaseModel):
    api_key: str | None = None
    model: str = DEFAULT_LLM_MODEL
    small_model: str = SMALL_LLM_MODEL
    temperature: float = 0.0
    max_tokens: int = 8192
    azure_openai_endpoint: str | None = None
    azure_openai_deployment_name: str | None = None
    azure_openai_api_version: str | None = None
    azure_openai_use_managed_identity: bool = False
    use_ollama: bool = True  # Default to Ollama
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_llm_model: str = DEFAULT_LLM_MODEL
    ollama_model_parameters: dict[str, Any] = Field(default_factory=dict)
```

### Configuration Hierarchy

1. **Base YAML** (`config/providers/*.yml`) - Lowest priority
2. **Local overrides** (`config/providers/*.local.yml`)
3. **Environment variables**
4. **CLI arguments** - Highest priority

### graphiti-core AnthropicClient Analysis

Located at `graphiti_core.llm_client.anthropic_client`:

```python
class AnthropicClient(LLMClient):
    def __init__(
        self,
        config: LLMConfig | None = None,
        cache: bool = False,
        client: AsyncAnthropic | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        if config is None:
            config = LLMConfig()
            config.api_key = os.getenv('ANTHROPIC_API_KEY')  # Auto-detection!
            config.max_tokens = max_tokens

        if config.model is None:
            config.model = DEFAULT_MODEL  # claude-3-7-sonnet-latest
```

**Key Features:**
- Auto-reads `ANTHROPIC_API_KEY` from environment when no config provided
- Default model: `claude-3-7-sonnet-latest`
- Requires `graphiti-core[anthropic]` optional dependency
- Supports tool-based structured output

**Supported Models:**
```python
AnthropicModel = Literal[
    'claude-3-7-sonnet-latest',
    'claude-3-7-sonnet-20250219',
    'claude-3-5-haiku-latest',
    'claude-3-5-haiku-20241022',
    'claude-3-5-sonnet-latest',
    'claude-3-5-sonnet-20241022',
    'claude-3-5-sonnet-20240620',
    'claude-3-opus-latest',
    'claude-3-opus-20240229',
    'claude-3-sonnet-20240229',
    'claude-3-haiku-20240307',
    'claude-2.1',
    'claude-2.0',
]
```

---

## Proposed Solution

### Architecture Decision: Provider Enum Approach

**The Situation:**
The current boolean `use_ollama` flag and implicit Azure detection don't scale well with additional providers.

**Options Considered:**

1. **Extend Current Pattern**: Add `use_anthropic` boolean flag
   - Why it might work: Minimal changes, follows existing pattern
   - Why it might suck: Boolean proliferation, complex precedence rules
   - Effort: 2 hours

2. **LLM_PROVIDER Enum** (Recommended): Explicit provider selection
   - Why it might work: Clear, extensible, explicit provider choice
   - Why it might suck: Breaking change for users relying on USE_OLLAMA
   - Effort: 4 hours

3. **Auto-Detection Only**: Detect provider from which API key is set
   - Why it might work: Zero configuration for users
   - Why it might suck: Ambiguous when multiple keys present
   - Effort: 3 hours

**Decision: Option 2 (LLM_PROVIDER Enum) with Backward Compatibility**

We'll introduce `LLM_PROVIDER` as the primary selection mechanism while maintaining `USE_OLLAMA` backward compatibility:

```python
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "").lower()

# Backward compatibility
if not LLM_PROVIDER:
    if os.environ.get("USE_OLLAMA", "true").lower() == "true":
        LLM_PROVIDER = "ollama"
    elif os.environ.get("AZURE_OPENAI_ENDPOINT"):
        LLM_PROVIDER = "azure_openai"
    elif os.environ.get("ANTHROPIC_API_KEY"):
        LLM_PROVIDER = "anthropic"  # Auto-detect for Claude Code users!
    else:
        LLM_PROVIDER = "openai"
```

### Trade-offs We're Accepting
- Slight increase in configuration complexity in exchange for explicit provider selection
- Additional dependency (`anthropic` package) in exchange for Claude support
- Small code churn in llm_config.py in exchange for cleaner architecture

---

## Implementation Plan

### Phase 1: Foundation (Dependencies and Config Model)

**Goal**: Add Anthropic dependency and update configuration model

**1.1 Update pyproject.toml**
```toml
dependencies = [
    # ... existing deps ...
    "graphiti-core[anthropic]>=0.21.0",  # Note: requires anthropic extra
]
```

**1.2 Add Anthropic fields to GraphitiLLMConfig**
```python
class GraphitiLLMConfig(BaseModel):
    # ... existing fields ...

    # New Anthropic fields
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-3-7-sonnet-latest"
    anthropic_small_model: str = "claude-3-5-haiku-latest"
```

**1.3 Create config/providers/anthropic.yml**
```yaml
# Anthropic Configuration
# API key should be set via ANTHROPIC_API_KEY environment variable

llm:
  model: "claude-3-7-sonnet-latest"
  small_model: "claude-3-5-haiku-latest"
  temperature: 0.0
  max_tokens: 8192

  model_parameters:
    # Anthropic-specific parameters (if any needed)
```

**Success Criteria:**
- [ ] pyproject.toml includes anthropic extra
- [ ] GraphitiLLMConfig has Anthropic fields
- [ ] anthropic.yml config file exists

### Phase 2: Provider Selection Logic

**Goal**: Implement LLM_PROVIDER enum and update configuration loading

**2.1 Add provider enum and detection logic**
```python
from enum import Enum

class LLMProvider(str, Enum):
    OLLAMA = "ollama"
    OPENAI = "openai"
    AZURE_OPENAI = "azure_openai"
    ANTHROPIC = "anthropic"

def detect_llm_provider() -> LLMProvider:
    """Detect LLM provider from environment with backward compatibility."""
    explicit = os.environ.get("LLM_PROVIDER", "").lower()

    if explicit:
        return LLMProvider(explicit)

    # Backward compatibility: USE_OLLAMA takes precedence
    if os.environ.get("USE_OLLAMA", "true").lower() == "true":
        return LLMProvider.OLLAMA

    # Auto-detect from available credentials
    if os.environ.get("AZURE_OPENAI_ENDPOINT"):
        return LLMProvider.AZURE_OPENAI
    if os.environ.get("ANTHROPIC_API_KEY"):
        return LLMProvider.ANTHROPIC
    if os.environ.get("OPENAI_API_KEY"):
        return LLMProvider.OPENAI

    # Default to Ollama
    return LLMProvider.OLLAMA
```

**2.2 Update from_yaml_and_env() method**
```python
@classmethod
def from_yaml_and_env(cls) -> "GraphitiLLMConfig":
    provider = detect_llm_provider()

    if provider == LLMProvider.ANTHROPIC:
        yaml_config = config_loader.load_provider_config("anthropic")
        llm_config = yaml_config.get("llm", {})

        return cls(
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"),
            model=llm_config.get("model", "claude-3-7-sonnet-latest"),
            small_model=llm_config.get("small_model", "claude-3-5-haiku-latest"),
            temperature=llm_config.get("temperature", 0.0),
            max_tokens=llm_config.get("max_tokens", 8192),
            use_ollama=False,
            llm_provider=LLMProvider.ANTHROPIC,
        )
    # ... existing provider logic ...
```

**Success Criteria:**
- [ ] LLMProvider enum defined
- [ ] detect_llm_provider() function works
- [ ] from_yaml_and_env() handles Anthropic path

### Phase 3: Client Instantiation

**Goal**: Wire up AnthropicClient creation

**3.1 Update create_client() method**
```python
def create_client(self) -> LLMClient:
    if self.llm_provider == LLMProvider.ANTHROPIC:
        from graphiti_core.llm_client.anthropic_client import AnthropicClient
        from graphiti_core.llm_client.config import LLMConfig

        config = LLMConfig(
            api_key=self.anthropic_api_key,
            model=self.model,
            small_model=self.small_model,
            max_tokens=self.max_tokens,
        )

        return AnthropicClient(config=config)

    # ... existing provider logic ...
```

**3.2 Update graphiti_client.py detection logic**
```python
def _detect_anthropic_configuration(config: "GraphitiConfig") -> bool:
    """Detect if configuration specifies Anthropic usage."""
    if hasattr(config.llm, "llm_provider"):
        return config.llm.llm_provider == LLMProvider.ANTHROPIC
    return False
```

**Success Criteria:**
- [ ] AnthropicClient instantiated correctly
- [ ] Graphiti client uses Anthropic when configured

### Phase 4: CLI and Logging

**Goal**: Add CLI support and improve logging

**4.1 Add CLI arguments (server_setup.py)**
```python
parser.add_argument(
    "--llm-provider",
    choices=["ollama", "openai", "azure_openai", "anthropic"],
    help="LLM provider to use (default: auto-detect from environment)",
)
parser.add_argument(
    "--anthropic-model",
    help="Anthropic model name (default: claude-3-7-sonnet-latest)",
)
```

**4.2 Update logging in server_setup.py**
```python
if config.llm.llm_provider == LLMProvider.ANTHROPIC:
    logger.info(f"Using Anthropic LLM: {config.llm.model}")
    logger.info(f"LLM temperature: {config.llm.temperature}")
    logger.info(f"LLM max tokens: {config.llm.max_tokens}")
```

**Success Criteria:**
- [ ] --llm-provider CLI argument works
- [ ] --anthropic-model CLI argument works
- [ ] Logging shows Anthropic configuration

---

## Dependencies

### Required Changes to pyproject.toml

```toml
dependencies = [
    "mcp>=1.12.4",
    "openai>=1.99.9",
    "graphiti-core[anthropic]>=0.21.0",  # Changed: added [anthropic] extra
    "azure-identity>=1.24.0",
    "starlette>=0.47.2",
    "uvicorn>=0.35.0",
    "fastapi>=0.116.1",
    "httpx>=0.28.1",
    "aiohttp>=3.12.15",
    "pyyaml>=6.0.1",
    "python-dotenv>=1.1.1",
]
```

The `[anthropic]` extra transitively installs:
- `anthropic>=0.40.0` (Anthropic Python SDK)

### No Impact On
- Neo4j configuration
- Embedder configuration (Anthropic doesn't provide embeddings)
- MCP transport layer
- Tool definitions

---

## Configuration Options

### Environment Variables

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `LLM_PROVIDER` | Explicit provider selection | Auto-detect | No |
| `ANTHROPIC_API_KEY` | Anthropic API key | None | Yes for Anthropic |
| `ANTHROPIC_MODEL` | Model name | claude-3-7-sonnet-latest | No |
| `ANTHROPIC_SMALL_MODEL` | Small model for simpler tasks | claude-3-5-haiku-latest | No |
| `USE_OLLAMA` | Legacy flag (deprecated but supported) | true | No |

### YAML Configuration

**config/providers/anthropic.yml:**
```yaml
llm:
  model: "claude-3-7-sonnet-latest"
  small_model: "claude-3-5-haiku-latest"
  temperature: 0.0
  max_tokens: 8192
```

**config/providers/anthropic.local.yml** (user overrides):
```yaml
llm:
  model: "claude-sonnet-4-5-latest"
  temperature: 0.1
```

### CLI Arguments

```bash
# Explicit provider selection
montesmakes-graphiti-memory --llm-provider anthropic

# With model override
montesmakes-graphiti-memory --llm-provider anthropic --anthropic-model claude-3-5-haiku-latest

# Legacy (still works)
montesmakes-graphiti-memory --use-ollama false
# (will auto-detect Anthropic if ANTHROPIC_API_KEY is set)
```

### Claude Code Zero-Config Experience

For Claude Code users, the experience should be:

```json
// Claude Code MCP settings - NO API KEY NEEDED
{
  "mcpServers": {
    "graphiti-memory": {
      "command": "uvx",
      "args": ["montesmakes.graphiti-memory", "--transport", "stdio"],
      "env": {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "your-password",
        "LLM_PROVIDER": "anthropic"
        // ANTHROPIC_API_KEY inherited automatically!
      }
    }
  }
}
```

---

## Testing Strategy

### Unit Tests

**1. Configuration Tests (test_llm_config.py)**
```python
def test_detect_llm_provider_explicit_anthropic():
    """Test explicit LLM_PROVIDER=anthropic detection."""
    with mock.patch.dict(os.environ, {"LLM_PROVIDER": "anthropic"}):
        assert detect_llm_provider() == LLMProvider.ANTHROPIC

def test_detect_llm_provider_auto_anthropic():
    """Test auto-detection when ANTHROPIC_API_KEY is set."""
    with mock.patch.dict(os.environ, {
        "USE_OLLAMA": "false",
        "ANTHROPIC_API_KEY": "sk-test-key"
    }):
        assert detect_llm_provider() == LLMProvider.ANTHROPIC

def test_graphiti_llm_config_anthropic_from_yaml():
    """Test Anthropic config loading from YAML."""
    with mock.patch.dict(os.environ, {"LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "test"}):
        config = GraphitiLLMConfig.from_yaml_and_env()
        assert config.llm_provider == LLMProvider.ANTHROPIC
        assert config.model == "claude-3-7-sonnet-latest"
```

**2. Client Creation Tests**
```python
def test_create_anthropic_client():
    """Test AnthropicClient creation."""
    config = GraphitiLLMConfig(
        llm_provider=LLMProvider.ANTHROPIC,
        anthropic_api_key="test-key",
        model="claude-3-7-sonnet-latest",
    )
    client = config.create_client()
    assert isinstance(client, AnthropicClient)
```

### Integration Tests

**1. End-to-End Configuration**
```python
@pytest.mark.integration
async def test_graphiti_with_anthropic():
    """Test Graphiti client initialization with Anthropic."""
    with mock.patch.dict(os.environ, {
        "LLM_PROVIDER": "anthropic",
        "ANTHROPIC_API_KEY": os.environ.get("ANTHROPIC_API_KEY", "test"),
    }):
        config = GraphitiConfig.from_yaml_and_env()
        # Should not raise
        client = await create_graphiti_client(config)
        assert client.llm_client is not None
```

**2. Memory Operations with Anthropic**
```python
@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="No API key")
async def test_add_memory_with_anthropic():
    """Test add_memory operation with Anthropic LLM."""
    # ... test implementation
```

### Manual Testing Checklist

- [ ] Start server with `LLM_PROVIDER=anthropic`
- [ ] Verify logs show "Using Anthropic LLM"
- [ ] Add memory and verify entity extraction works
- [ ] Search nodes and verify results
- [ ] Test with Claude Code (verify environment inheritance)

---

## Risks and Mitigations

### Risk 1: Breaking Changes for Existing Users
**Probability**: Low
**Impact**: Medium
**Mitigation**:
- Maintain full backward compatibility with USE_OLLAMA
- Default behavior unchanged (Ollama when no explicit config)
- Document migration path in CHANGELOG

### Risk 2: Anthropic SDK Version Conflicts
**Probability**: Low (graphiti-core manages this)
**Impact**: Low
**Mitigation**:
- Pin to graphiti-core[anthropic]>=0.21.0
- Document minimum anthropic SDK version
- Test with multiple SDK versions in CI

### Risk 3: Rate Limiting with Anthropic
**Probability**: Medium
**Impact**: Medium (degraded performance)
**Mitigation**:
- Inherit graphiti-core's built-in retry logic
- Document SEMAPHORE_LIMIT tuning for Anthropic
- Consider adding Anthropic-specific rate limit handling

### Risk 4: Model Availability Changes
**Probability**: Low (models are stable)
**Impact**: Low
**Mitigation**:
- Use `-latest` model aliases as defaults
- Allow full model override via config
- Document supported models

---

## Existing Components & Reuse Plan

### Services/Modules to Reuse
- `GraphitiLLMConfig` class structure
- `config_loader.load_provider_config()` for YAML loading
- `create_azure_credential_token_provider()` pattern for auth (if needed)
- Existing CLI argument parsing framework
- Logging patterns from other providers

### Libraries Already Used Here
- `graphiti-core` (already v0.21.0 with Anthropic support)
- `pydantic` for config validation
- `pyyaml` for config file loading
- `python-dotenv` for environment loading

### What We Will Reuse
- All existing config infrastructure
- YAML provider config pattern
- CLI argument parsing in server_setup.py
- Graphiti client initialization flow

### What We Will NOT Reuse (Why)
- Nothing - this is purely additive

### Consolidation Opportunities (Rule of Three)
- The current `azure_openai_*` fields could be consolidated into a provider-specific config pattern, but this is out of scope for this change
- Consider future refactor to use discriminated unions for provider configs

---

## Success Metrics

### Technical
- [ ] All existing tests pass
- [ ] New Anthropic tests pass
- [ ] No type errors (pyright clean)
- [ ] No lint errors (ruff clean)

### Delivery
- [ ] Phase 1 complete: Dependencies and config model
- [ ] Phase 2 complete: Provider selection logic
- [ ] Phase 3 complete: Client instantiation
- [ ] Phase 4 complete: CLI and logging

### Quality
- [ ] Documentation updated (README, CHANGELOG)
- [ ] Configuration examples provided
- [ ] Zero-config Claude Code experience verified

---

## Appendix: Code Examples

### Minimal Anthropic Configuration

```bash
# Environment only (auto-detect)
export ANTHROPIC_API_KEY="sk-ant-..."
export USE_OLLAMA=false

# Start server
montesmakes-graphiti-memory --transport stdio
```

### Full Configuration

```bash
# Explicit provider selection
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY="sk-ant-..."

# Optional: Override model
export ANTHROPIC_MODEL="claude-sonnet-4-5-latest"

# Start server
montesmakes-graphiti-memory --transport stdio
```

### Claude Code MCP Settings

```json
{
  "mcpServers": {
    "graphiti-memory": {
      "command": "uvx",
      "args": ["montesmakes.graphiti-memory", "--transport", "stdio"],
      "env": {
        "NEO4J_URI": "bolt://localhost:7687",
        "NEO4J_USER": "neo4j",
        "NEO4J_PASSWORD": "your-password",
        "LLM_PROVIDER": "anthropic"
      }
    }
  }
}
```

---

## References

- [graphiti-core AnthropicClient](https://github.com/getzep/graphiti/blob/main/graphiti_core/llm_client/anthropic_client.py)
- [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python)
- [Claude Models Documentation](https://docs.anthropic.com/en/docs/about-claude/models)
- [MCP Server Environment Inheritance](https://modelcontextprotocol.io/docs/concepts/transports)
