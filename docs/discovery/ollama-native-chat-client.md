# Spec: Native Ollama `/api/chat` LLM Client

- **Status**: Final (ratified 2026-12-10). Changes after this point are tracked deltas.
- **Target**: `src/ollama_client.py` (rewrite), plus config wiring in `src/config/llm_config.py`, `src/initialization/graphiti_client.py`, `src/utils/ollama_health_validator.py`, `config/providers/ollama.yml`
- **Built against**: graphiti-core 0.32.1, Ollama 0.40.21 (Homebrew, MLX and llama.cpp/GGUF runners)

## 1. What is it?

`OllamaClient` is the LLM client graphiti uses when the server runs against a local Ollama. Today it subclasses graphiti's `BaseOpenAIClient`. It flattens chat messages into one `/api/generate` prompt, never sends the response schema to Ollama, and returns a hand-built `MockResponse`. graphiti 0.32 reads `response.output_text` from that object, which doesn't exist, so **every structured call fails** (`'MockResponse' object has no attribute 'output_text'`). That's why Ollama mode never worked and the project fell back to OpenAI.

The rewrite implements graphiti's base `LLMClient` directly against Ollama's native `/api/chat`:

- It sends real chat messages.
- It passes the Pydantic response schema as `format`, so Ollama constrains decoding to valid JSON for that schema.
- It disables thinking.
- It passes per-request `options` (including `num_ctx`) that the OpenAI-compatible `/v1` endpoint can't set.
- It returns the parsed `dict` graphiti expects.

**Canonical application:** an agent calls `add_memory("Chris prefers uv over pip for Python projects")`. graphiti then makes about five structured calls (extract entities, dedupe nodes, extract edges, dedupe edges, summarize). Each call must come back as schema-valid JSON from `gemma4:12b` on the user's Mac within seconds, with no OpenAI key involved.

A prototype of this design (`bench_pipeline.py`, scratchpad) ran 3 real `add_episode` calls end to end:

| Model | LLM calls | Bad responses | Time per episode |
|---|---|---|---|
| `gemma4:12b` | 15 | 0 | ~20s |
| `qwen3.8:27b` | 16 | 0 | ~40s |

### Verified Ollama 0.40.21 behavior (2026-12-10, this machine)

| Situation | Observed behavior |
|---|---|
| Unknown model | HTTP 404 |
| Output hits `num_predict` | 200, `done_reason: "length"`, partial content (`'{\n  '`) |
| MLX runner missing xgrammar | HTTP 501 "structured output is unavailable" (Ollama 0.40.16) |
| Thinking-variant model (`qwen3-vl:8b`) | Ignores `think:false`; fills `message.thinking` and can return empty `content` |
| Prompt longer than `num_ctx`, GGUF runner | HTTP **400** `{"error": "the prompt is longer than the context length ..."}`. No silent truncation. |
| Prompt longer than `num_ctx`, MLX runner | `num_ctx` is not enforced. A 5,022-token prompt with `num_ctx: 2048` was fully evaluated (`prompt_eval_count: 5022`) and answered correctly. |

## 2. Public API

```python
# src/ollama_client.py
import httpx
from typing import Any
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.config import LLMConfig, ModelSize
from graphiti_core.prompts.models import Message
from pydantic import BaseModel

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OLLAMA_LLM_MODEL = "gemma4:12b"   # lives here; llm_config imports it (no cycle)
DEFAULT_NUM_CTX = 16384
DEFAULT_NUM_PREDICT_CAP = 8192
DEFAULT_REQUEST_TIMEOUT = 300.0           # seconds, read timeout per call
HTTP_LIMITS = httpx.Limits(max_connections=10, max_keepalive_connections=5, keepalive_expiry=30.0)

class OllamaError(Exception): ...                                  # base, never retried by graphiti
class OllamaModelNotFoundError(OllamaError): ...                   # 404
class OllamaStructuredOutputUnavailableError(OllamaError): ...     # 501
class OllamaContextOverflowError(OllamaError): ...                 # 400 "prompt is longer than the context length"
class OllamaOutputTruncatedError(OllamaError): ...                 # done_reason == "length"
class OllamaThinkingOnlyModelError(OllamaError): ...               # empty content + non-empty thinking

class OllamaClient(LLMClient):
    def __init__(
        self,
        config: LLMConfig | None = None,
        cache: bool = False,
        model_parameters: dict[str, Any] | None = None,
        request_timeout: float = DEFAULT_REQUEST_TIMEOUT,
        http_client: httpx.AsyncClient | None = None,  # injected → never closed by us
    ) -> None: ...

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = ...,  # graphiti DEFAULT_MAX_TOKENS
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None = None,
    ) -> dict[str, Any]: ...

    def _get_provider_type(self) -> str: ...  # returns "ollama" (tracing attribute)
    async def check_health(self) -> tuple[bool, str]: ...                         # delegates to OllamaHealthValidator(native root)
    async def validate_model_available(self, model: str) -> tuple[bool, str]: ...  # delegates
    async def aclose(self) -> None: ...  # closes the owned http client (never an injected one) and the validator
    async def __aenter__(self) -> "OllamaClient": ...
    async def __aexit__(self, *exc) -> None: ...  # calls aclose()
```

**Removed from the constructor:** the `client=` keyword (an AsyncOpenAI instance) and `max_tokens=`. Neither is passed by any caller in `src/`. `max_tokens` comes from `LLMConfig.max_tokens`, as it does in every graphiti client.

`generate_response` is **not** overridden. graphiti's base implementation (verified in 0.32.1 `llm_client/client.py`) still handles a set of cross-cutting steps:

- the attribute-extraction preamble
- appending the schema to the last message, once, before the retry wrapper
- the language instruction
- input cleaning
- caching
- tracing
- tenacity retries: `stop_after_attempt(4)`, `wait_random_exponential(multiplier=10, min=5, max=120)`, on `RateLimitError`, `EmptyResponseError`, `json.JSONDecodeError`, and `httpx.HTTPStatusError` 5xx

### Wire request (one per `_generate_response`)

```json
POST {native_root}/api/chat
{
  "model": "<resolved model>",
  "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}],
  "stream": false,
  "think": false,
  "format": <response_model.model_json_schema()> | "json",
  "options": {"num_ctx": 16384, "num_predict": 8192, "temperature": 0.1, "...": "other model_parameters"},
  "keep_alive": "5m"            // only when present in model_parameters
}
```

### Config surface

These settings live in `config/providers/ollama.yml` and `*.local.yml`.

| Key | Old | New | Meaning |
|---|---|---|---|
| `llm.model` | `llama3.1:8b` | `gemma4:12b` | |
| `llm.max_tokens` | `10000` | `8192` | graphiti's default per-call output request (`LLMConfig.max_tokens`) |
| `llm.request_timeout` | n/a | `300` | **New.** Read timeout in seconds per call. |
| `llm.model_parameters.num_ctx` | `4096` | `16384` | Context window (enforced by GGUF; see D11) |
| `llm.model_parameters.num_predict` | `-1` | `8192` | **Hard ceiling** on output tokens per call (D6) |

With the shipped YAML, the effective `num_predict` is 8192 for every call, including graphiti's edge extraction, which requests 16384.

In code:

- `GraphitiLLMConfig` gains `ollama_request_timeout: float = 300.0`, read from `llm.request_timeout`.
- The Ollama paths use `DEFAULT_OLLAMA_LLM_MODEL`.

## 3. Design Decisions

**D1. Subclass `LLMClient`, not `BaseOpenAIClient` or `OpenAIGenericClient`.** `BaseOpenAIClient` assumes the OpenAI Responses API, and faking `output_text` was the original bug. `OpenAIGenericClient` against `/v1` works for structured output, but it can't set `num_ctx`: on GGUF models, prompts over Ollama's default context are rejected with a 400. `LLMClient` requires only one abstract method and gives us retries and tracing for free. Cost: we own the HTTP layer. Mitigation: it is about 150 lines, and the API contract is small and stable.

**D2. The schema goes to `format` and also stays in the prompt.** `format` enforces structure at decode time. Grammar-constrained decoding only fixes structure; without the schema text the model has no idea what the field names *mean*. The base class already appends the schema text to the prompt, and we leave that alone, which matches the prototype that produced 0 bad calls. When `response_model` is `None`, send `"json"`; every graphiti call parses the result as JSON either way.

**D3. Always send `think: false`.** Thinking-only model variants ignore the flag. When content is empty but `message.thinking` is non-empty, the model is a thinking variant that spent its budget reasoning. That's deterministic, so raise `OllamaThinkingOnlyModelError` (not retried), and name the model with a suggestion to use an instruct tag. When content is present *and* thinking is non-empty, process the content normally and log one WARNING per model. The seen-models set lives **on the client instance** (no module state).

**D4. Messages pass through as real chat roles.** Each `Message(role, content)` maps to `{"role", "content"}` unchanged. There's no prompt flattening and no `ollama_response_converter`.

**D5. Options precedence**, highest first:

1. `num_predict`, computed in D6 and always set by the client
2. keys from `model_parameters`, excluding `keep_alive` and `num_predict`
3. `temperature` from `LLMConfig`, used only when `model_parameters` has no `temperature`
4. client default `num_ctx = 16384`, used only when `model_parameters` has no `num_ctx`

`keep_alive` is sent as a top-level field and is never in `options`. This makes model-level `temperature` override the general one, as the YAML comments already promise. The current code silently does the opposite.

**D6. Output ceiling: `num_predict = min(max_tokens, cap)`.**

- `max_tokens` is the per-call request graphiti passes, defaulting to `LLMConfig.max_tokens`.
- `cap` is `model_parameters["num_predict"]` when it's an int > 0. Otherwise it's `DEFAULT_NUM_PREDICT_CAP` (8192), so `-1`, `0`, or a missing value mean "default cap", not unlimited.
- `model_parameters.num_predict` is the authoritative ceiling. `llm.max_tokens` only lowers it.

Rationale: Ollama issue #18567 (closed, unfixed) means the MLX runner can emit whitespace until it hits `num_predict`, so an uncapped call burns minutes before failing. The benchmark's largest real output was well under 1k tokens.

**D7. Response classification.** Rules are applied in order to a 200 response:

| # | Condition | Raises | Retried? |
|---|---|---|---|
| a | Body isn't JSON | `json.JSONDecodeError`, from `response.json()` | yes |
| b | `message` or `message.content` missing | `EmptyResponseError` | yes |
| c | `done_reason == "length"` | `OllamaOutputTruncatedError` | no |
| d | Content empty or whitespace, `thinking` non-empty | `OllamaThinkingOnlyModelError` | no |
| e | Content empty or whitespace otherwise | `EmptyResponseError` | yes |
| f | Content otherwise | `json.loads(content)`; a `JSONDecodeError` here is retried | |

- **(c) truncation:** the same request with the same cap truncates again, and a retry costs up to 4× the slowest call. The message names the effective `num_predict` and suggests the GGUF tag if the content is mostly whitespace (#18567). If `thinking` is non-empty, the message says thinking consumed the budget.
- **(f) no fence stripping:** `format` is grammar-constrained, so fences can't occur. This differs from `OpenAIGenericClient` on purpose.
- **(f) non-object result:** valid JSON that isn't an object (array, scalar) raises `EmptyResponseError("expected a JSON object")`, which is retried. graphiti always expects a dict.

**D8. HTTP status mapping.** Errors are checked before the body is classified.

| Status | Raises | Retried by base? |
|---|---|---|
| 404 | `OllamaModelNotFoundError` (message includes `ollama pull <model>`) | no |
| 400 whose body `error` contains `"longer than the context length"` | `OllamaContextOverflowError` (message includes the current `num_ctx` and the `model_parameters.num_ctx` key to raise) | no |
| 429 | `RateLimitError` | yes |
| 501 | `OllamaStructuredOutputUnavailableError` (hint: upgrade Ollama / MLX xgrammar runtime) | no |
| other 5xx | `httpx.HTTPStatusError` | yes |
| other 4xx | `httpx.HTTPStatusError` | no |

The 501 case is deterministic, which is why it must not be retried. We hit it on 0.40.16, and the base class would otherwise retry it 4× with 5–120s backoff. Every `OllamaError` subclasses `Exception` directly, so graphiti's retry predicate never matches it.

**D9. Timeouts and pool.** The owned client is created with `httpx.Timeout(connect=5, read=request_timeout, write=30, pool=None)` and `HTTP_LIMITS`.

- **`read`:** the old 60s read timeout is shorter than a cold 18 GB model load plus a 27B generation. The benchmark's slowest single call was 19s warm.
- **`pool=None`:** graphiti issues up to `SEMAPHORE_LIMIT` (default 10) concurrent calls, and the old 2s pool timeout could raise `PoolTimeout` while Ollama is busy.

`httpx.TimeoutException` and `httpx.ConnectError` propagate unwrapped and are not retried. The episode queue logs them.

**D10. Base URL normalization**, a module function `native_root(base_url: str | None) -> str`:

- `None` or empty → `DEFAULT_OLLAMA_URL`.
- Strip trailing `/`, then strip a final `/v1` path segment only.
- `http://h:11434`, `http://h:11434/`, and `http://h:11434/v1` all → `http://h:11434`. `http://v1host:11434/v1` → `http://v1host:11434`.

The client passes the normalized root to `OllamaHealthValidator`, which no longer runs its own `.replace("/v1", "")`. The embedder keeps using the `/v1` URL unchanged.

**D11. Context overflow is an error on GGUF and unbounded on MLX.** GGUF rejects an oversized prompt (D8 → `OllamaContextOverflowError`). MLX ignores `num_ctx` and evaluates the whole prompt, so no detection is needed there, and none is attempted. The previously planned `prompt_eval_count >= num_ctx` warning is dropped: it never fires on GGUF (the request is rejected instead) and would always be a false alarm on MLX. Timing and token counts go to DEBUG logs.

**D12. Return the parsed dict and don't validate against `response_model`.** This matches the other graphiti clients: graphiti validates downstream.

**D13. Model resolution:** `model` kwarg → `self.small_model` when `model_size == ModelSize.small` and `small_model` is truthy → `self.model` → `DEFAULT_OLLAMA_LLM_MODEL`.

**D14. A single construction path.** `GraphitiLLMConfig.create_client()` is the only place an `OllamaClient` is built. It passes `model`, `small_model`, `temperature`, `max_tokens`, `base_url`, `model_parameters`, and `request_timeout`. `_create_enhanced_ollama_client` delegates to it. The Ollama branch of `GraphitiLLMConfig.from_env()` (`llm_config.py:~183`), which passes no `model_parameters` or timeout, also loads `llm.request_timeout` and `model_parameters` from the Ollama YAML so both factory paths agree.

**D15. Lifecycle.** If no `http_client` is injected, the client creates one lazily, owns it, and closes it in `aclose()`. An injected client is never closed. Server shutdown wiring to call `aclose()` is out of scope; the process exit releases sockets, same as today.

**D16. Test-file disposition.** This is agreed before the first red batch, and each delete or rewrite is its own commit with the reason in the body.

| File (tests) | Disposition | Reason |
|---|---|---|
| `test_ollama_client_comprehensive.py` (23) | **Delete** | About 59 references to removed internals (`_create_completion`, `/api/generate`, `AsyncOpenAI`, `MockResponse`). Replaced by the new test file. |
| `test_ollama_structured_responses.py` (8) | **Delete** | Tests `_create_structured_completion` and `MockResponse.parsed`. Replaced by tests 1–5 and 13–20. |
| `test_ollama_mock_message_model_dump.py` (2) | **Delete** | Tests the deleted converter. |
| `test_ollama_context_parameters.py` (5) | **Delete** | Asserts option passthrough via `/api/generate`. Replaced by tests 21–27. |
| `test_keep_alive_parameter.py` (4) | **Delete** | Same; replaced by test 25. |
| `test_ollama_connection_pooling.py` (9) | **Rewrite** to the D9/D15 contract | Asserts `read=60` and `pool=2`. Keep the lifecycle intent, update the values, and cover owned vs injected clients. |
| `test_ollama_health_check.py` (11), `test_ollama_model_validation.py` (13) | **Keep**, adjust construction only | They test the validator behavior, which is unchanged. |
| `test_ollama_config_integration.py` (5), `test_graphiti_config_comprehensive.py` (15) | **Keep**, update assertions that read the shipped YAML | Their `num_ctx` 4096 and old model-name expectations follow the YAML defaults. |
| `tests/README_TEST_COVERAGE.md` | **Update** | Names the deleted files. |

New tests go in `tests/test_ollama_chat_client.py` (unit) and `tests/test_ollama_chat_client_integration.py` (real Ollama). Both stay under 500 lines.

## 4. Error States

| # | Condition | Behavior | Test |
|---|---|---|---|
| E1 | Ollama not running | `httpx.ConnectError`, 1 request | 11 |
| E2 | Model not pulled | 404 → `OllamaModelNotFoundError` with `ollama pull`, 1 request | 7 |
| E3 | Runner can't constrain output | 501 → `OllamaStructuredOutputUnavailableError`, 1 request | 6 |
| E4 | Prompt exceeds `num_ctx` (GGUF) | 400 → `OllamaContextOverflowError`, 1 request | 8 |
| E5 | Other 4xx | `HTTPStatusError`, 1 request | 9 |
| E6 | Server error | 5xx → retried, succeeds if a later attempt succeeds | 14 |
| E7 | Rate limited | 429 → `RateLimitError` (retried) | 10 |
| E8 | Generation exceeds `request_timeout` | `httpx.ReadTimeout`, 1 request | 12 |
| E9 | Output hit the cap | `OllamaOutputTruncatedError`, 1 request | 13 |
| E10 | Thinking-only model | `OllamaThinkingOnlyModelError`, 1 request | 15 |
| E11 | Empty or whitespace content, no thinking | `EmptyResponseError` (retried) | 16 |
| E12 | Content isn't valid JSON | retried; succeeds if a later attempt is valid | 17 |
| E13 | Body has no `message` or `content` | `EmptyResponseError` (retried) | 18 |
| E14 | Content is a JSON array | `EmptyResponseError` (retried) | 19 |
| E15 | Thinking present alongside valid content | One WARNING per model per client, then normal | 20 |

## 5. Test Plan

### Harness

- Unit tests build the client with `http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))`, which mocks at the HTTP boundary.
- The handler records every request, so tests can assert both the body and the request count.
- An **autouse fixture** runs `monkeypatch.setattr(LLMClient._generate_response_with_retry.retry, "wait", wait_none())`. This sets the attribute shared across the class only through monkeypatch, so a failing retry test can't sleep for minutes.
- Each test states which method it calls:
  - **[G]** is `generate_response`, the public graphiti entry, which includes base-class retries and the schema appended to the prompt.
  - **[R]** is `_generate_response`, a single request with no base-class wrapping.

**Failure** is the category that bites hardest for this class of system: a local model server that stalls, truncates, lacks features, or runs a model variant that behaves differently. Those tests come first. **Compatibility** (graphiti's contract, config shapes) comes second.

### Batch 1: request contract

1. [R] POSTs to `{root}/api/chat` with `stream: false` and `think: false`.
2. [R] With a `response_model`, `format` equals `response_model.model_json_schema()`.
3. [R] With no `response_model`, `format == "json"`.
4. [R] Two messages (system, user) are sent as `[{role, content}, {role, content}]` in order, with roles and content unchanged.
5. [R] Content `'{"a": 1}'` returns `{"a": 1}`.

### Batch 2: HTTP failures (D8, D9), all [G], each asserting the exception type and the request count

6. 501 → `OllamaStructuredOutputUnavailableError`, 1 request.
7. 404 → `OllamaModelNotFoundError`, message contains `ollama pull gemma4:12b`, 1 request.
8. 400 with Ollama's context-length error body → `OllamaContextOverflowError`, 1 request.
9. 400 with any other body → `httpx.HTTPStatusError`, 1 request.
10. 429 then a valid response → returns the dict, 2 requests.
11. Transport raises `httpx.ConnectError` → propagates, 1 request.
12. Transport raises `httpx.ReadTimeout` → propagates, 1 request.

### Batch 3: response failures (D3, D7), all [G]

13. `done_reason: "length"` → `OllamaOutputTruncatedError`, 1 request.
14. 500 then a valid response → returns the dict, 2 requests.
15. Empty content with non-empty `thinking` → `OllamaThinkingOnlyModelError`, 1 request; the message names the model.
16. Whitespace-only content (`"\n\n  "`) with `done_reason: "stop"`, then valid → returns the dict, 2 requests.
17. Content `"not json"`, then valid → returns the dict, 2 requests.
18. Body `{"done": true}` (no `message`), then valid → returns the dict, 2 requests.
19. Content `"[1, 2]"`, then valid → returns the dict, 2 requests.
20. [R] Valid content plus non-empty `thinking`, called twice on one client → exactly 1 WARNING naming the model. A fresh client warns again.

### Batch 4: options and limits (D5, D6), all [R], parametrized one case per test id

21. With `model_parameters=None`, `options.num_ctx == 16384`.
22. `model_parameters={"num_ctx": 32768}` gives `options.num_ctx == 32768`.
23. `num_predict` is computed from `(max_tokens, model_parameters.num_predict)`:

    | `max_tokens` | `model_parameters.num_predict` | Expected `num_predict` |
    |---|---|---|
    | 16384 | missing | 8192 |
    | 1000 | missing | 1000 |
    | 16384 | -1 | 8192 |
    | 16384 | 0 | 8192 |
    | 16384 | 4096 | 4096 |
    | 2000 | 4096 | 2000 |

24. A `num_predict` passed in `model_parameters` never appears in `options` with its raw value: `-1` in, `options.num_predict == 8192` out.
25. `model_parameters={"keep_alive": "5m", "top_k": 40}` gives top-level `keep_alive == "5m"`, `"keep_alive" not in options`, and `options.top_k == 40`.
26. Temperature precedence:
    - `LLMConfig(temperature=0.3)` with `model_parameters={"top_k": 40}` (non-empty, no temperature) gives `options.temperature == 0.3`.
    - The same with `model_parameters={"temperature": 0.7}` gives `0.7`.

### Batch 5: compatibility and wiring (D9, D10, D13–D15)

27. `native_root` maps each input to its output (parametrized):

    | Input | Output |
    |---|---|
    | `None` | `http://localhost:11434` |
    | `http://h:11434` | `http://h:11434` |
    | `http://h:11434/` | `http://h:11434` |
    | `http://h:11434/v1` | `http://h:11434` |
    | `http://h:11434/v1/` | `http://h:11434` |
    | `http://v1host:11434/v1` | `http://v1host:11434` |

28. A client built with `base_url="http://h:11434/v1"` passes `"http://h:11434"` to its `OllamaHealthValidator`.
29. Model resolution (parametrized):
    - The `model="x"` kwarg sends `"x"`.
    - `ModelSize.small` with `small_model="s"` sends `"s"`.
    - `ModelSize.small` with `small_model=None` sends `self.model`.
30. An owned client builds an `httpx.AsyncClient` with `timeout.read == request_timeout`, `timeout.pool is None`, and `HTTP_LIMITS`.
31. After `aclose()`, the owned http client is closed but an injected http client is not.
32. `GraphitiLLMConfig.from_yaml_and_env()` with a YAML `llm.request_timeout: 120` gives `ollama_request_timeout == 120`.
33. `create_client()` with non-default values gives an `OllamaClient` whose fields all match config:
    - model `"m1"`, small_model `"m1"`, temperature 0.4, max_tokens 2048
    - root `http://h:1234` (from `/v1`)
    - `model_parameters={"num_ctx": 8192}`
    - request_timeout 120
34. `_create_enhanced_ollama_client(config)` gives a client whose fields equal test 33's.
35. `_get_provider_type() == "ollama"`.

### Batch 6: real Ollama integration (`@pytest.mark.integration`)

Each test skips unless `GET /api/tags` succeeds and the model is listed.

36. [G] With a two-field Pydantic model (`name: str`, `count: int`), the result validates against that model. The model comes from env `OLLAMA_TEST_MODEL`, default `gemma4:12b`.
37. [G] A nonexistent model raises `OllamaModelNotFoundError`.

### Outcome check (manual, before merge)

Start the server with `--transport stdio` against local Ollama (`gemma4:12b`) and Neo4j, call `add_memory` with 3 episodes on a throwaway group, and confirm the following:

- The nodes and facts appear via `search_memory_nodes` and `search_memory_facts`.
- The server log has no errors.
- `clear_graph` on the group leaves 0 nodes.

## 6. Out of Scope

- **Streaming** (`stream: true`). graphiti consumes whole responses, and the D6 cap bounds stalls more simply than stream-level detection.
- **Token usage tracking** via `token_tracker.record`. `_generate_response` has no `prompt_name`. Counts and timings go to DEBUG logs.
- **Shutdown hook calling `aclose()`.** Process exit releases sockets, as it does today.
- **Embedder changes.** `OpenAIEmbedder` against `/v1` with `nomic-embed-text` works (verified 768 dims).
- **Cross-encoder/reranker.** The dummy stays.
- **OpenAI/Azure defaults.** `DEFAULT_LLM_MODEL = "deepseek-r1:7b"` on the OpenAI path is wrong but unrelated.
- **Env-var overrides of provider settings.** `OLLAMA_LLM_MODEL` and similar currently override YAML, contrary to the documented hierarchy. That's a separate fix.
- **Trust edge cases** (hostile responses, oversized bodies). Ollama is a local, user-controlled service.
- **Client-side concurrency limits.** `SEMAPHORE_LIMIT` and Ollama's own queue bound them.
- **Model quality tuning** (gemma's merged facts and duplicate edges). Revisit with longer episodes after this lands.
- **Docs:** the stale README Docker "Option 2" and the `.env` host-vs-container `NEO4J_URI` note are tracked separately.
- **Live-Neo4j integration tests** (`test_graphiti_pipeline_integration.py`). Gating them behind credentials is a separate fix.

## Spec Deltas

Tracked changes made after ratification (2026-12-10).

1. **Test-file split (D16).** D16 names two new test files. The unit tests are split three ways to stay under 500 lines: `tests/test_ollama_chat_client.py` (tests 1-26), `tests/test_ollama_client_wiring.py` (tests 27-29, 32-35, plus 29b, 32b, 34b and a shipped-YAML check), and shared `tests/ollama_harness.py` + `tests/conftest.py` (Recorder, response builders, `make_client`, autouse retry-wait zeroing). Test 30-31 live in `tests/test_ollama_connection_pooling.py`, as D16 specifies.
2. **Order of work.** D6 (`min(max_tokens, cap)`) landed in batch 3 because test 13 asserts the effective `num_predict` in the truncation message. D9 and D10 landed in batch 1 with the pooling rewrite.
3. **Added tests beyond the plan:** 19b (persistent empty content retried, then raised), 25b (`keep_alive` omitted when not configured), 29b (default model when none configured), 32b, 34b (the D14 `from_env` branch).
4. **Kept-test updates (D16).** `tests/test_config_error_handling.py` now expects `gemma4:12b` as the Ollama default model when YAML loading fails.
5. **API addition:** `OllamaHealthValidator.aclose()`. `__aexit__` delegates to it, and `OllamaClient.aclose()` calls it instead of `__aexit__`.
6. **Extra pooling tests** beyond 30-31: owned client reuse, `aclose()` with no request made, and the async context manager.
7. **Known breaks outside scope (section 6):** `tests/test_graphiti_pipeline_integration.py` still calls the removed `_create_completion`, and `docs/invalid_response_fix.md` still describes `_create_completion` and `MockResponse`.
8. **Integration skip rule (batch 6).** Test 37 (nonexistent model) skips only when Ollama is unreachable; requiring the model to be listed would contradict the test. Test 36 skips unless the model is listed.
9. **Outcome check correction (found while running it).** The MCP `clear_graph` tool calls `clear_data(driver)` with no group filter, so it deletes **every group in the database**, not the throwaway group. The outcome check must clean up with `clear_data(driver, group_ids=[group])` instead. The check passed on 2026-12-10 that way. It ran the real server over stdio with `gemma4:12b` and `nomic-embed-text`. Three episodes were ingested in 50s with no errors or warnings in the log, producing 11 entities and 8 facts, and the group was left with 0 nodes. The fact search returned several facts twice (graphiti edge dedupe with gemma4:12b); that's model quality, already out of scope. The unscoped `clear_graph` is a pre-existing hazard for any agent that calls the tool, and needs its own fix.
