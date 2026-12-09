# Discovery: Ollama Embeddings Compatibility with graphiti-core

**Date**: 2025-12-07
**Author**: Norwood (Discovery Agent)
**Status**: Complete
**Project**: graphiti-memory-mcp

---

## Executive Summary

This discovery analyzes the compatibility between Ollama's embedding APIs and graphiti-core's embedder interface. The investigation reveals that **the current implementation using OpenAIEmbedder with Ollama's OpenAI-compatible `/v1/embeddings` endpoint is architecturally sound**, but potential issues may arise from:

1. Response format edge cases in Ollama's OpenAI compatibility layer
2. Missing response fields that graphiti-core's OpenAIEmbedder expects
3. Model-specific embedding dimension mismatches

**Recommendation**: Continue using the OpenAI-compatible endpoint approach (Option 1) as the primary solution, with enhanced error handling and validation. A custom OllamaEmbedder (Option 2) should be considered only if persistent compatibility issues are documented.

---

## Problem Statement

### The Issue
Users have reported issues with Ollama embeddings in graphiti-memory-mcp, indicating a misalignment between Ollama's embedding response format and what graphiti-core expects.

### Specific Incompatibility Concerns

1. **Response Format Differences**: Ollama's native `/api/embed` endpoint returns embeddings in a different structure than OpenAI's format
2. **OpenAI Compatibility Layer Gaps**: Ollama's `/v1/embeddings` endpoint aims to be OpenAI-compatible, but may have subtle differences
3. **Missing Response Fields**: OpenAI responses include `usage`, `object`, and other metadata that Ollama may omit
4. **Batch Processing Behavior**: Differences in how batch embedding requests are handled

### Impact
- Knowledge graph operations fail silently or produce incorrect embeddings
- Entity and edge similarity searches return poor results
- Memory storage and retrieval reliability is compromised

---

## Current State Analysis

### Current Implementation

**File**: `src/config/embedder_config.py`

```python
def create_client(self) -> EmbedderClient | None:
    if self.use_ollama:
        # Ollama setup - uses OpenAIEmbedder with Ollama's /v1 endpoint
        embedder_config = OpenAIEmbedderConfig(
            api_key="abc",  # Ollama doesn't require a real API key
            embedding_model=self.ollama_embedding_model,
            embedding_dim=self.ollama_embedding_dim,
            base_url=self.ollama_base_url,  # http://localhost:11434/v1
        )
        return OpenAIEmbedder(config=embedder_config)
```

### Configuration

**File**: `config/providers/ollama.yml`

```yaml
embedder:
  model: "nomic-embed-text"
  base_url: "http://localhost:11434/v1"
  dimension: 768
  model_parameters:
    num_ctx: 4096
```

### Current Approach Trade-offs

| Aspect | Current Approach | Assessment |
|--------|-----------------|------------|
| Simplicity | Reuses existing OpenAIEmbedder | Good |
| Maintenance | No custom code required | Good |
| Compatibility | Relies on Ollama's compatibility layer | Moderate Risk |
| Error Handling | Generic OpenAI error handling | May miss Ollama-specific issues |
| Flexibility | Limited to OpenAI-compatible features | Moderate |

### Existing Infrastructure to Reuse

The project already has a custom `OllamaClient` for LLM operations that:
- Extends `BaseOpenAIClient` from graphiti-core
- Uses native Ollama API (`/api/generate`) instead of `/v1` endpoint
- Implements response conversion via `OllamaResponseConverter`
- Includes health checking via `OllamaHealthValidator`

This pattern could be adapted for embeddings if needed.

---

## Technical Investigation Findings

### API Format Comparison

#### Ollama Native API: `/api/embed`

**Request**:
```json
{
  "model": "nomic-embed-text",
  "input": ["Why is the sky blue?", "Why is the grass green?"]
}
```

**Response**:
```json
{
  "model": "nomic-embed-text",
  "embeddings": [
    [0.010071029, -0.0017594862, ...],
    [0.012893045, -0.0023847291, ...]
  ],
  "total_duration": 14143917,
  "load_duration": 1234567,
  "prompt_eval_count": 15
}
```

**Key Characteristics**:
- Returns `embeddings` as array of arrays
- Includes timing metadata
- No `usage` or `object` fields
- Direct, minimal response structure

#### Ollama OpenAI-Compatible API: `/v1/embeddings`

**Request**:
```json
{
  "model": "nomic-embed-text",
  "input": ["Why is the sky blue?"]
}
```

**Response** (expected):
```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "embedding": [0.010071029, -0.0017594862, ...],
      "index": 0
    }
  ],
  "model": "nomic-embed-text",
  "usage": {
    "prompt_tokens": 8,
    "total_tokens": 8
  }
}
```

#### OpenAI API: `/v1/embeddings`

**Request**:
```json
{
  "model": "text-embedding-3-small",
  "input": "The quick brown fox",
  "encoding_format": "float"
}
```

**Response**:
```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "embedding": [0.0023064255, -0.009327292, ...],
      "index": 0
    }
  ],
  "model": "text-embedding-3-small",
  "usage": {
    "prompt_tokens": 5,
    "total_tokens": 5
  }
}
```

### Response Format Comparison Matrix

| Field | OpenAI | Ollama /v1/embeddings | Ollama /api/embed |
|-------|--------|----------------------|-------------------|
| `object: "list"` | Yes | Yes | No |
| `data[].object` | `"embedding"` | `"embedding"` | N/A |
| `data[].embedding` | Array of floats | Array of floats | N/A |
| `data[].index` | Integer | Integer | N/A |
| `embeddings` | No | No | Array of arrays |
| `model` | Yes | Yes | Yes |
| `usage.prompt_tokens` | Yes | May be present | No |
| `usage.total_tokens` | Yes | May be present | No |
| `total_duration` | No | No | Yes |

### graphiti-core Embedder Interface

**Abstract Interface** (from graphiti-core):

```python
class EmbedderClient(ABC):
    @abstractmethod
    async def create(self, input_data: str) -> list[float]:
        """Create embedding for single input."""
        pass

    @abstractmethod
    async def create_batch(self, input_data: list[str]) -> list[list[float]]:
        """Create embeddings for batch of inputs."""
        pass
```

**OpenAIEmbedder Implementation**:
- Uses `openai.AsyncOpenAI` client
- Expects OpenAI-format responses
- Extracts embeddings from `response.data[0].embedding`
- Supports batch operations

### Potential Incompatibility Points

1. **Usage Field Handling**: graphiti-core's OpenAIEmbedder may expect `usage` data that Ollama omits
2. **Error Response Format**: Ollama error responses may differ from OpenAI's structure
3. **Rate Limiting**: Different rate limit headers and behavior
4. **Encoding Format**: OpenAI supports `encoding_format` parameter; Ollama may not
5. **Dimension Validation**: Mismatch between configured dimension and actual model output

---

## Solution Options Analysis

### Option 1: Continue Using OpenAI-Compatible Endpoint (Current Approach)

**Description**: Keep using graphiti-core's `OpenAIEmbedder` with Ollama's `/v1/embeddings` endpoint.

**Implementation**: No code changes; enhance configuration and error handling.

**Pros**:
- Zero additional code to maintain
- Leverages well-tested graphiti-core implementation
- Benefits from Ollama's ongoing OpenAI compatibility improvements
- Consistent with how other OpenAI-compatible services are used

**Cons**:
- Dependent on Ollama's compatibility layer quality
- Cannot access Ollama-native features (timing metadata, etc.)
- Generic error messages may obscure Ollama-specific issues

**Effort**: Minimal (configuration/validation only)

**Risk Level**: Low-Medium

**Recommended When**: Ollama's /v1/embeddings endpoint works reliably for your use case.

### Option 2: Create Custom OllamaEmbedder

**Description**: Build a dedicated `OllamaEmbedder` class that implements graphiti-core's `EmbedderClient` interface using Ollama's native `/api/embed` endpoint.

**Implementation**:

```python
# src/ollama_embedder.py
from graphiti_core.embedder.client import EmbedderClient
import httpx

class OllamaEmbedder(EmbedderClient):
    def __init__(self, base_url: str, model: str, embedding_dim: int):
        self.base_url = base_url.rstrip('/').replace('/v1', '')
        self.model = model
        self.embedding_dim = embedding_dim
        self._http_client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._http_client is None:
            self._http_client = httpx.AsyncClient(timeout=60.0)
        return self._http_client

    async def create(self, input_data: str) -> list[float]:
        client = await self._get_client()
        response = await client.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": input_data}
        )
        response.raise_for_status()
        data = response.json()
        embedding = data["embeddings"][0]

        # Validate dimension
        if len(embedding) != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.embedding_dim}, "
                f"got {len(embedding)}"
            )
        return embedding

    async def create_batch(self, input_data: list[str]) -> list[list[float]]:
        client = await self._get_client()
        response = await client.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": input_data}
        )
        response.raise_for_status()
        data = response.json()
        return data["embeddings"]
```

**Pros**:
- Full control over Ollama communication
- Access to native Ollama features (timing, metadata)
- Better error handling specific to Ollama
- No dependency on Ollama's OpenAI compatibility layer
- Follows existing `OllamaClient` pattern in codebase

**Cons**:
- Additional code to maintain
- Must track graphiti-core interface changes
- Duplicates some functionality from OpenAIEmbedder

**Effort**: Medium (2-3 days including tests)

**Risk Level**: Low (well-understood interface)

**Recommended When**: Persistent issues with OpenAI-compatible endpoint that cannot be resolved.

### Option 3: Response Adapter Pattern

**Description**: Create a response adapter that wraps Ollama's native API and transforms responses to OpenAI format before passing to `OpenAIEmbedder`.

**Implementation**:

```python
# src/utils/ollama_embedding_adapter.py
class OllamaEmbeddingAdapter:
    """Adapts Ollama native embedding responses to OpenAI format."""

    @staticmethod
    def native_to_openai(native_response: dict, model: str) -> dict:
        embeddings = native_response.get("embeddings", [])
        return {
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "embedding": emb,
                    "index": idx
                }
                for idx, emb in enumerate(embeddings)
            ],
            "model": model,
            "usage": {
                "prompt_tokens": native_response.get("prompt_eval_count", 0),
                "total_tokens": native_response.get("prompt_eval_count", 0)
            }
        }
```

**Pros**:
- Keeps using graphiti-core's OpenAIEmbedder internals
- Isolated conversion logic
- Easy to test conversion separately

**Cons**:
- Requires intercepting HTTP responses (complex)
- May break with graphiti-core updates
- Adds indirection layer
- More complex than direct native API usage

**Effort**: Medium-High (requires HTTP client wrapping)

**Risk Level**: Medium (fragile integration point)

**Recommended When**: Need to use OpenAIEmbedder but Ollama's /v1 endpoint is unreliable.

### Option 4: Sentence Transformers Alternative

**Description**: Use local Sentence Transformers library as an alternative to Ollama for embeddings.

**Implementation**: Create a `SentenceTransformersEmbedder` implementing graphiti-core's interface.

**Pros**:
- No external service dependency
- Well-documented, stable library
- Wide model selection

**Cons**:
- Adds heavy dependency (transformers, torch)
- Model loading overhead
- Different from Ollama approach (inconsistency)
- Out of scope for Ollama compatibility investigation

**Effort**: Medium (2-3 days)

**Risk Level**: Low (mature library)

**Recommended When**: Moving away from Ollama entirely for embeddings.

### Solution Comparison Matrix

| Criteria | Option 1 | Option 2 | Option 3 | Option 4 |
|----------|----------|----------|----------|----------|
| Maintenance Effort | None | Medium | High | Medium |
| Implementation Time | 0 days | 2-3 days | 3-4 days | 2-3 days |
| Compatibility Risk | Medium | Low | Medium | Low |
| Code Complexity | None | Low | High | Low |
| Ollama Integration | Indirect | Direct | Indirect | None |
| Follows Existing Patterns | Yes | Yes | No | No |

---

## Recommended Approach

### Primary Recommendation: Enhanced Option 1

**Continue using the OpenAI-compatible endpoint** with the following enhancements:

1. **Add Validation Layer**: Verify embedding dimensions match configuration
2. **Improve Error Handling**: Catch and translate Ollama-specific errors
3. **Add Health Checks**: Verify Ollama embeddings are working at startup
4. **Document Known Limitations**: Track any edge cases discovered

### Implementation Enhancements

**Enhanced Configuration** (`src/config/embedder_config.py`):

```python
def create_client(self) -> EmbedderClient | None:
    if self.use_ollama:
        embedder_config = OpenAIEmbedderConfig(
            api_key="ollama",  # More descriptive placeholder
            embedding_model=self.ollama_embedding_model,
            embedding_dim=self.ollama_embedding_dim,
            base_url=self.ollama_base_url,
        )
        embedder = OpenAIEmbedder(config=embedder_config)

        # Validate embedder is working
        # This could be done in a separate validation step
        return embedder
    # ... rest of method
```

**Add Startup Validation** (new utility):

```python
# src/utils/embedder_validator.py
async def validate_ollama_embeddings(
    embedder: EmbedderClient,
    expected_dim: int
) -> tuple[bool, str]:
    """Validate Ollama embeddings are working correctly."""
    try:
        test_embedding = await embedder.create("test")
        if len(test_embedding) != expected_dim:
            return False, f"Dimension mismatch: expected {expected_dim}, got {len(test_embedding)}"
        return True, "Embeddings validated successfully"
    except Exception as e:
        return False, f"Embedding validation failed: {e}"
```

### Fallback Plan: Option 2 (Custom OllamaEmbedder)

If persistent issues are encountered with the OpenAI-compatible endpoint:

1. Create `OllamaEmbedder` class following the pattern in Option 2
2. Add configuration flag to switch between approaches
3. Maintain both options for flexibility

---

## Implementation Plan

### Phase 1: Validation and Monitoring (1 day)

1. Add embedding validation utility
2. Implement startup health check for embeddings
3. Add logging for embedding operations
4. Document baseline behavior

### Phase 2: Error Handling Enhancement (1 day)

1. Create Ollama-specific exception types
2. Add retry logic for transient failures
3. Improve error messages with Ollama context

### Phase 3: Testing and Documentation (1 day)

1. Add integration tests for Ollama embeddings
2. Test batch operations thoroughly
3. Document configuration options
4. Update README with troubleshooting guide

### Phase 4: Custom Embedder (If Needed) (2-3 days)

Only if Phase 1-3 reveal persistent issues:

1. Implement `OllamaEmbedder` class
2. Add configuration switch
3. Comprehensive testing
4. Migration documentation

---

## Risks and Mitigations

### Risk 1: Ollama OpenAI Compatibility Gaps

**Probability**: Medium
**Impact**: High (embeddings fail)
**Mitigation**:
- Implement validation layer to catch issues early
- Have Option 2 ready as fallback
- Monitor Ollama releases for compatibility changes

### Risk 2: Embedding Dimension Mismatches

**Probability**: Low
**Impact**: Medium (incorrect search results)
**Mitigation**:
- Validate dimensions at startup
- Document correct dimension for each model
- Add runtime dimension checks

### Risk 3: Batch Processing Differences

**Probability**: Low
**Impact**: Medium (performance degradation)
**Mitigation**:
- Test batch operations explicitly
- Implement batch size limits if needed
- Add batch-specific error handling

### Risk 4: Model Availability

**Probability**: Low
**Impact**: High (system non-functional)
**Mitigation**:
- Health check validates model is loaded
- Clear error messages for missing models
- Document model installation requirements

---

## Testing Strategy

### Unit Tests

```python
# tests/test_embedder_config.py
class TestOllamaEmbedderConfig:
    def test_creates_openai_embedder_for_ollama(self):
        """Verify Ollama config creates OpenAIEmbedder with correct settings."""
        config = GraphitiEmbedderConfig(
            use_ollama=True,
            ollama_base_url="http://localhost:11434/v1",
            ollama_embedding_model="nomic-embed-text",
            ollama_embedding_dim=768
        )
        client = config.create_client()
        assert isinstance(client, OpenAIEmbedder)

    def test_embedding_dimension_validation(self):
        """Verify dimension validation catches mismatches."""
        # Test implementation
```

### Integration Tests

```python
# tests/integration/test_ollama_embeddings.py
@pytest.mark.integration
class TestOllamaEmbeddings:
    @pytest.fixture
    async def embedder(self):
        config = GraphitiEmbedderConfig.from_yaml_and_env()
        return config.create_client()

    async def test_single_embedding(self, embedder):
        """Test single text embedding."""
        result = await embedder.create("Hello, world!")
        assert isinstance(result, list)
        assert len(result) == 768  # nomic-embed-text dimension

    async def test_batch_embedding(self, embedder):
        """Test batch text embedding."""
        texts = ["First text", "Second text", "Third text"]
        results = await embedder.create_batch(texts)
        assert len(results) == 3
        assert all(len(emb) == 768 for emb in results)

    async def test_empty_input_handling(self, embedder):
        """Test handling of empty input."""
        with pytest.raises(ValueError):
            await embedder.create("")
```

### Validation Tests

```python
# tests/test_embedder_validator.py
class TestEmbedderValidator:
    async def test_validates_working_embedder(self, mock_embedder):
        """Validator passes for working embedder."""
        mock_embedder.create.return_value = [0.1] * 768
        valid, msg = await validate_ollama_embeddings(mock_embedder, 768)
        assert valid

    async def test_detects_dimension_mismatch(self, mock_embedder):
        """Validator catches dimension mismatches."""
        mock_embedder.create.return_value = [0.1] * 512  # Wrong dimension
        valid, msg = await validate_ollama_embeddings(mock_embedder, 768)
        assert not valid
        assert "mismatch" in msg.lower()
```

### Manual Testing Checklist

- [ ] Start Ollama with `nomic-embed-text` model
- [ ] Run graphiti-memory-mcp server
- [ ] Execute `add_memory` operation and verify embedding storage
- [ ] Execute `search_memory_nodes` and verify similarity results
- [ ] Test with various text lengths (short, medium, long)
- [ ] Test batch operations with 10+ texts
- [ ] Verify error handling with Ollama stopped
- [ ] Test recovery after Ollama restart

---

## Appendix

### Ollama Models and Dimensions

| Model | Dimension | Notes |
|-------|-----------|-------|
| nomic-embed-text | 768 | Default, good general purpose |
| mxbai-embed-large | 1024 | Higher quality, larger dimension |
| all-minilm | 384 | Smaller, faster |
| snowflake-arctic-embed | 1024 | Strong performance |

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `USE_OLLAMA` | Enable Ollama provider | `true` |
| `OLLAMA_BASE_URL` | Ollama server URL | `http://localhost:11434/v1` |
| `OLLAMA_EMBEDDING_MODEL` | Embedding model name | `nomic-embed-text` |
| `OLLAMA_EMBEDDING_DIM` | Expected embedding dimension | `768` |

### Related Files

- `src/config/embedder_config.py` - Embedder configuration
- `src/config/llm_config.py` - LLM configuration (reference pattern)
- `src/ollama_client.py` - Custom Ollama LLM client (reference pattern)
- `config/providers/ollama.yml` - Ollama provider configuration
- `src/utils/ollama_response_converter.py` - Response conversion utilities

### References

- [Ollama Embedding API Documentation](https://github.com/ollama/ollama/blob/main/docs/api.md#generate-embeddings)
- [Ollama OpenAI Compatibility](https://ollama.com/blog/openai-compatibility)
- [OpenAI Embeddings API Reference](https://platform.openai.com/docs/api-reference/embeddings)
- [graphiti-core GitHub Repository](https://github.com/getzep/graphiti)
