# Spec: Independent LLM and Embedder Providers

- **Status**: Revision 4. It addresses Zod round 1 (16 findings) and round 2 (approved with concerns; N1–N7 applied). Revision 4 removes D9, the startup dimension check: a per-group embedder profile in the follow-up spec `docs/discovery/embedding-migration.md` replaces it, because a dimension check can't tell two 1024-dim models apart. It is awaiting user ratification.
- **Replaces**: PR #3 (`feat/dual-support-for-local-and-remote-models`), which was rejected with 4 blockers. This spec rebuilds its intent on the client structure from PR #4.
- **Branch**: `feat/independent-llm-embedder-providers`, cut from `main` at 076a3f0.
- **New files**:
  - `config/models.yml`
  - `src/config/provider_selection.py`
  - `src/config/tls.py`
- **Changed files**:
  - `src/config/llm_config.py`
  - `src/config/embedder_config.py`
  - `src/config/server_config.py`
  - `src/initialization/server_setup.py`
  - `src/initialization/graphiti_client.py`
  - `config/providers/openai.yml`
  - `docker-compose.yml`
  - `CLAUDE.md`, `README.md`, `config/README.md`

## 1. What is it?

Today one switch, `USE_OLLAMA` / `--use-ollama`, picks the provider for **both** roles: the LLM (entity and fact extraction) and the embedder (search vectors). This spec makes the two roles independent. Each role names its own provider (`ollama`, `openai` or `azure_openai`). Its settings come from that role's section of the existing `config/providers/<provider>.yml`.

It also fixes three ways the OpenAI path silently ignores configuration today:

- **`base_url` is dropped.** The configured value never reaches the client, so a gateway can't be targeted from YAML.
- **`dimension` is ignored.** graphiti truncates every vector to its default of 1024. That is why the user's live graph is entirely 1024-dimensional: `text-embedding-3-large` (native 3072) truncated to 1024. This was verified on 14,844 fact embeddings plus entity samples.
- **No custom CA bundle.** A gateway behind a corporate CA can't be reached.

**Canonical application.** Set `llm.provider: openai` and `embedder.provider: ollama` in `config/models.local.yml`. Extraction then runs on OpenAI (or a gateway), and embeddings run on local `nomic-embed-text` at no cost. The reverse works too: a local `gemma4:12b` LLM with hosted embeddings.

## 2. Public API

### Selector file

The selector lives in `config/models.yml`. Overrides go in `config/models.local.yml`, which is already gitignored by the `*.local.yml` rule.

```yaml
# The committed file sets NO values; it only documents the keys (see D3).
# llm:
#   provider: ollama        # ollama | openai | azure_openai
# embedder:
#   provider: ollama
```

### Environment variables and CLI flags

| Role | Env var | CLI flag |
|---|---|---|
| LLM | `LLM_PROVIDER` | `--llm-provider {ollama,openai,azure_openai}` |
| Embedder | `EMBEDDER_PROVIDER` | `--embedder-provider {ollama,openai,azure_openai}` |

For these new variables, an empty string counts as unset.

### Per-role provider settings

These live in the existing provider files. Three keys change behavior:

```yaml
# config/providers/openai.yml (same shape for azure_openai.yml and ollama.yml)
llm:
  model: "gpt-5-mini"
  # base_url: "https://gateway.example.com/v1"   # NOW HONORED (D5); OPENAI_BASE_URL still wins
  # ca_bundle: "/path/to/corp-ca.pem"            # NEW (D7); openai and azure_openai only
embedder:
  model: "text-embedding-3-small"
  # dimension: 1024                               # NOW HONORED when set (D6); unset keeps today's behavior
  # base_url and ca_bundle work the same way as under llm
```

### Code

```python
# src/config/provider_selection.py
Provider = Literal["ollama", "openai", "azure_openai"]
Role = Literal["llm", "embedder"]
def resolve_provider(role: Role, args: argparse.Namespace | None = None) -> Provider: ...
def resolve_openai_base_url(role: Role, yaml_base_url: str | None) -> str | None: ...  # D5

# src/config/tls.py
def ssl_context_for(ca_bundle: str) -> ssl.SSLContext: ...   # uses cafile, or capath for a directory
def openai_http_client(ca_bundle: str | None) -> httpx.AsyncClient | None: ...
    # returns None to let the SDK use its default; otherwise DefaultAsyncHttpxClient(verify=ctx)

# src/config/llm_config.py (GraphitiEmbedderConfig in embedder_config.py has the same shape)
class GraphitiLLMConfig(BaseModel):
    provider: Provider = "ollama"            # replaces use_ollama: bool
    base_url: str | None = None
    ca_bundle: str | None = None
    @property
    def use_ollama(self) -> bool: ...        # read-only mirror of provider == "ollama"
    def validate_credentials(self) -> None: ...   # raises E2/E3/E4/E11; called at config load
    def create_client(self) -> LLMClient: ...     # the single construction path

```

## 3. Design Decisions

**D1. A selector file plus the existing provider files.** `models.yml` records *which* provider each role uses. `providers/<provider>.yml` keeps *how* each provider is configured, in its `llm:` and `embedder:` sections. Existing `*.local.yml` overrides keep working.

**D2. Selection precedence, per role, highest first:**

1. CLI flag
2. Env var
3. `models.local.yml`, then `models.yml`
4. Legacy alias (D4)
5. Default: `ollama`

Precedence applies per role key. Setting only `llm.provider` leaves the embedder to the lower tiers.

Choosing a provider is not a *provider setting*. CLAUDE.md's rule that provider settings (models, URLs, parameters) can't be overridden from env vars still holds. This PR updates CLAUDE.md to state that distinction.

**D3. The committed `models.yml` sets no providers.** If it set one, tier 3 would always beat the alias, and a `USE_OLLAMA=false` user would silently switch to Ollama on upgrade. Only `models.local.yml`, env vars and the CLI set values.

**D4. `USE_OLLAMA` and `--use-ollama` become a deprecated alias.** The alias is consulted only for a role that tiers 1–3 left unset. `--use-ollama` beats `USE_OLLAMA`.

- **Values are interpreted exactly as today.** `true` (case-insensitive) selects `ollama`. **Any other value, including `""`, `1` and `yes`, takes the false path.**
- **The false path** selects `azure_openai` if that role's Azure endpoint env var is set, and `openai` otherwise. The LLM checks `AZURE_OPENAI_ENDPOINT`. The embedder checks `AZURE_OPENAI_EMBEDDING_ENDPOINT`, falling back to `AZURE_OPENAI_ENDPOINT`.
- **One WARNING per process.** Using the alias logs one deprecation WARNING naming the replacement keys, even when both roles use it. The once-flag is module state, so tests reset it with an autouse fixture.
- **This also fixes a bug.** Today, `--use-ollama false` with no env var flips the bool but keeps Ollama model names and `api_key="abc"`. After this change, every alias-resolved role loads its full provider settings.

**D5. `base_url` is honored, but `OPENAI_BASE_URL` still wins.** For an `openai` role, `resolve_openai_base_url` picks:

1. `OPENAI_BASE_URL`, if set and non-empty
2. Otherwise, the role's YAML `base_url` (committed file merged with `*.local.yml`)
3. Otherwise, `None`, which means the SDK default `https://api.openai.com/v1`

If both the env var and the YAML value are set and differ, it logs one WARNING per role naming both values and the winner.

**Rationale:** the env var is how anyone reaches a gateway today. A YAML value that was ignored until now must never redirect a key that already flows elsewhere. That is the class of bug behind PR #3's blocker 1.

The committed `openai.yml` drops its `base_url` line in favor of a comment. Other providers:

- `ollama` keeps `ollama_base_url` and `OLLAMA_BASE_URL`.
- `azure_openai` uses its endpoint env vars and ignores `base_url`.

At startup, the server logs the base URL each OpenAI role resolved to (never the key). When resolution returns `None`, it logs `https://api.openai.com/v1 (SDK default)`.

**D6. Embedding dimension.** Every provider truncates to the resolved dimension. Precedence for each provider, highest first:

| Provider | Precedence |
|---|---|
| `ollama` | `--ollama-embedding-dim` → `OLLAMA_EMBEDDING_DIM` → YAML `dimension` → 768 (unchanged from today) |
| `openai` | YAML `dimension` → graphiti's `EMBEDDING_DIM` env → 1024 |
| `azure_openai` | YAML `dimension` → no truncation (native length, as today) |

- **No committed dimension (Zod N2).** Neither committed `openai.yml` nor `azure_openai.yml` sets `dimension`; it is a comment. With no local value, OpenAI resolves exactly as today (`EMBEDDING_DIM`, else 1024) and Azure keeps native length. Only a user who sets `dimension` gets new behavior.
- **Azure client.** graphiti's `AzureOpenAIEmbedderClient` has no `embedding_dim` and never truncates. With no `dimension`, Azure keeps building `AzureOpenAIEmbedderClient` (today's behavior). With `dimension` set, it is built as `OpenAIEmbedder(client=AsyncAzureOpenAI(...), config=OpenAIEmbedderConfig(embedding_model=<model>, embedding_dim=<dim>))`. Both get the same `AsyncAzureOpenAI(..., http_client=...)`, so D7 still has one client-construction path.
- **`EMBEDDING_DIM` conflicts.** If `EMBEDDING_DIM` is set and differs from the resolved dimension, a WARNING is logged, because graphiti's `search.py:153` still sizes its zero vector from that module global.
- **`EMBEDDER_MODEL_NAME`** still overrides the model for `openai` and `azure_openai`.

**D7. One construction path, with optional CA bundles.**

- **One path.** For every `openai` and `azure_openai` role, the config always builds `AsyncOpenAI(api_key, base_url, http_client=openai_http_client(ca_bundle))` or `AsyncAzureOpenAI(..., http_client=...)`. It passes that client to graphiti as `client=` (`OpenAIClient`, `OpenAIEmbedder`) or `azure_client=` (`AzureOpenAILLMClient`). With no bundle, `http_client=None` and the SDK default applies, so there is no second path to test.
- **Validation.** `ca_bundle` is validated at config load: it must exist and be a readable file or directory.
- **Construction.** It becomes `ssl.create_default_context(cafile=…|capath=…)`, wrapped in `DefaultAsyncHttpxClient`, which keeps the SDK's timeouts and limits.
- **Safety.** Verification is never disabled, and no private SDK attribute is touched.
- **Ollama.** `ca_bundle` on an `ollama` role is an error (E6).

**D8. Explicit detection.** `_detect_ollama_configuration` and its `:11434` URL sniffing are deleted. The dummy cross-encoder is installed for every provider, as today on `main` (both branches install it; §7 keeps reranker selection unchanged). *(Revision 4 correction: an earlier sentence said "exactly when `provider == "ollama"`". That contradicted §7 and would have moved OpenAI and Azure users onto graphiti's `OpenAIRerankerClient`.)* Both configs keep a read-only `use_ollama` property, so existing callers keep working. CLAUDE.md's paragraph about the deleted function is updated.

**D9. Removed in Revision 4.** The startup dimension check moves to the embedding-migration spec as a per-group embedder profile (provider, model, dimension). Matching dimensions don't make two embedders compatible: `qwen3-embedding:0.6b` and the user's truncated `text-embedding-3-large` are both 1024-dim, and a size probe would pass them. Until that spec lands, **don't switch the embedder on a group that already has vectors.**

**D10. Entry points and file size.**

- **One resolution path.** All three entry points (`GraphitiConfig.from_env()`, `from_yaml_and_env()` and `from_cli_and_env()`) call `resolve_provider()`, which removes today's three divergent rules.
- **`from_env()`** is kept for compatibility and routed through the same resolution. It keeps `MODEL_NAME` and `SMALL_MODEL_NAME` as documented LLM-model overrides for `openai` and `azure_openai`.
- **Early failure, on the final config only (Zod N1).** Entry points compose through internal non-validating builders (`from_cli_and_env` no longer calls the public `from_yaml_and_env`). `validate_credentials()` runs once, on the final composed config, so bad credentials fail at config load, before any Neo4j work. **Only the winning value is validated:** a shadowed tier (e.g. `LLM_PROVIDER=bedrock` under `--llm-provider ollama`) is neither validated nor an error.
- **File size.** Selection lives in `provider_selection.py` and TLS in `tls.py`, which keeps `llm_config.py` (439 lines today) under 500.

**D11. Docker.**

- **Compose env.** In `docker-compose.yml`, `USE_OLLAMA=${USE_OLLAMA:-true}` is replaced by `LLM_PROVIDER=${LLM_PROVIDER:-}` and `EMBEDDER_PROVIDER=${EMBEDDER_PROVIDER:-}`. Empty means unset, so the default stays `ollama` and no deprecation warning fires unless the user sets `USE_OLLAMA`. `OLLAMA_EMBEDDING_DIM=768` is unchanged.
- **Rebuild note.** The README notes that `config/` is baked into the image. Editing `models.local.yml` needs a rebuild; setting env vars via `.env` doesn't.

## 4. Settings That Become Live (upgrade hazards)

These keys are ignored today and honored after this change, and a user's `*.local.yml` may already set them:

| Key | Today | After | Guard |
|---|---|---|---|
| `openai.yml` `llm.base_url` / `embedder.base_url` | Ignored: the SDK default or `OPENAI_BASE_URL` applies | Used, unless `OPENAI_BASE_URL` is set | D5: the env var wins, conflicts are logged, and the resolved URL is logged at startup |
| `openai.yml` `embedder.dimension` | Ignored: `EMBEDDING_DIM` or 1024 applies | Truncation size **only when a user sets it**; not set in the committed file | Test 18 WARNING when it disagrees with `EMBEDDING_DIM`; mismatch detection is in the embedding-migration spec |
| `azure_openai.yml` `embedder.dimension` | Ignored: native length applies | Truncation size **only when a user sets it**; the committed `1536` is removed | Embedding-migration spec |
| User's personal `docker-compose.local.yml` (`just start`) | Sets `USE_OLLAMA: ${USE_OLLAMA:-true}` | Still works via the alias, with one deprecation WARNING per container | Not edited by this PR (personal file); the README shows the replacement lines |

**Known instance:** the user's own `openai.local.yml` sets:

- `base_url: https://api.openai.com/v1`, which is harmless because it equals the default.
- `dimension: 3072`, which would start writing 3072-dim vectors into a 1024-dim graph.

The outcome check (§6) requires editing that file to `dimension: 1024` and removing `base_url` **before** the server runs on this branch. Because the Dockerfile copies `config/` into the image, the deployed container only sees the edit after a rebuild (`just start` does **not** rebuild; run `docker compose -f docker-compose.local.yml build graphiti-mcp-<group>` first).

## 5. Error States

All errors are raised at **config load** (D10), before Neo4j is touched, unless noted otherwise.

| # | Condition | Behavior |
|---|---|---|
| E1 | Unknown provider value at the **winning** tier (N1) | `ValueError` naming the role, the value, its source (`cli --llm-provider`, `env LLM_PROVIDER`, `models.local.yml` or `models.yml`) and the valid values |
| E2 | An `openai` role with no `OPENAI_API_KEY`, or with the docker placeholder `abc` (N7) | `ValueError` naming the role and saying the key is missing or a placeholder |
| E3 | An `azure_openai` role with no deployment name | `ValueError` naming the role and the env var |
| E4 | `azure_openai` with neither an API key nor managed identity | `ValueError` naming the role. **Today the embedder silently returns `None`.** |
| E5 | `ca_bundle` missing, unreadable, or not a file or directory | `ValueError` naming the role and the path |
| E6 | `ca_bundle` set on an `ollama` role | `ValueError`: "ca_bundle is only supported for openai and azure_openai" |
| E7 | `models.yml` or `models.local.yml` is malformed | Existing `ConfigLoader` behavior: WARNING, then the file is treated as empty |
| E8 | *(Removed in Revision 4 with D9)* | — |
| E9 | *(Removed in Revision 4 with D9)* | — |
| E10 | The legacy alias is used | One deprecation WARNING per process |
| E11 | `azure_openai` selected with no endpoint env var for that role | `ValueError` naming the role and the missing env var |
| E12 | `OPENAI_BASE_URL` and the YAML `base_url` are both set and differ | One WARNING per role naming both; the env var wins (D5) |

## 6. Test Plan

The categories that bite hardest here are **compatibility** (silently changing someone's provider, URL or vector size on upgrade) and **trust boundary** (a key or traffic going to the wrong host). Those tests come first.

Ground rules for all tests:

- Use a temp config dir and `monkeypatch`.
- Make no network calls.
- Inspect SDK clients after construction, or patch them in the namespace of the module that builds them.
- An autouse fixture resets the D4 once-flag.

### Batch 1: selection precedence (D2–D4), via `resolve_provider`

1. With nothing set, both roles resolve to `ollama`.
2. `models.local.yml` with `llm.provider: openai` gives LLM `openai` and embedder `ollama`.
3. `EMBEDDER_PROVIDER=openai` beats `models.local.yml` `embedder.provider: ollama`.
4. `--llm-provider ollama` beats `LLM_PROVIDER=openai`.
5. `LLM_PROVIDER=""` is treated as unset.
6. `USE_OLLAMA=false` alone gives both roles `openai` and exactly one deprecation record.
7. `USE_OLLAMA=false` plus `AZURE_OPENAI_ENDPOINT` gives both roles `azure_openai`.
8. `USE_OLLAMA=false` plus `models.local.yml` `embedder.provider: ollama` gives LLM `openai` and embedder `ollama`.
9. `--use-ollama false` beats `USE_OLLAMA=true`.
10. `USE_OLLAMA=1` and `USE_OLLAMA=""` (parametrized) both give `openai`, matching today.
11. Loading the committed `models.yml` alone, both roles fall through to the default.
12. E1, parametrized over the CLI, env, `models.local.yml` and `models.yml` sources with the value `bedrock`: the `ValueError` names the role, the value, the matching source string and the valid values.
12a. A shadowed invalid tier is not an error: `LLM_PROVIDER=bedrock` with `--llm-provider ollama` resolves to `ollama` (N1).

### Batch 2: trust boundary and settings that become live (D5, D6, §4)

13. An `openai` LLM with merged YAML (committed file plus a local file setting `base_url: https://yaml.test/v1`) and `OPENAI_BASE_URL=https://env.test/v1`. The client's `base_url` is `https://env.test/v1/`, and exactly one WARNING contains both URLs.
14. The same setup with `OPENAI_BASE_URL` unset gives a client `base_url` of `https://yaml.test/v1/`.
15. With no YAML `base_url` and no env var, the client `base_url` is `https://api.openai.com/v1/`, and the startup log contains `https://api.openai.com/v1 (SDK default)`. The committed `openai.yml` has no active `base_url` or `dimension` key.
16. An `openai` embedder with a YAML `base_url` resolves the same way: the `OpenAIEmbedder`'s client `base_url` matches.
17. The embedder's `embedding_dim`, parametrized:

    | Provider | Setting | Expected `embedding_dim` |
    |---|---|---|
    | `openai` | `dimension: 1024` | 1024 |
    | `openai` | `dimension: 3072` | 3072 |
    | `openai` | no YAML, `EMBEDDING_DIM=512` | 512 |
    | `openai` | committed files only, no env | 1024 (today's default) |
    | `azure_openai` | `dimension: 1536` | 1536, and the client is an `OpenAIEmbedder` wrapping `AsyncAzureOpenAI` |
    | `azure_openai` | committed files only | an `AzureOpenAIEmbedderClient` (no truncation, as today) |
    | `ollama` | `OLLAMA_EMBEDDING_DIM=384` over YAML 768 | 384 |

18. A YAML `dimension` of 1024 with `EMBEDDING_DIM=3072` logs one WARNING naming both values.
19. A mixed config (`openai` LLM, `ollama` embedder) gives an `OpenAIClient` with no Ollama URL, and an `OpenAIEmbedder` pointed at the Ollama `/v1` URL with no gateway URL.
20. `--use-ollama false` with no env vars gives an LLM whose model and key come from `openai.yml` and `OPENAI_API_KEY`, not Ollama names or `"abc"` (the D4 bug fix).

### Batch 3: TLS (D7, E5, E6)

21. `ssl_context_for(<fixture CA file>)`: `get_ca_certs()` includes the fixture CA's subject, `verify_mode == ssl.CERT_REQUIRED`, and `check_hostname is True`.
22. `ssl_context_for(<directory>)` loads via `capath`, with the same `CERT_REQUIRED` and `check_hostname` assertions.
23. `openai_http_client(None)` returns `None`.
24. Parametrized over an `openai` LLM, an `openai` embedder, an `azure_openai` LLM and an `azure_openai` embedder (with `dimension` set, so the `OpenAIEmbedder` wrapper path), each with `ca_bundle`. Patch `AsyncOpenAI`/`AsyncAzureOpenAI` and `openai_http_client` in the building module. Assert that the `http_client=` kwarg `is` the object `openai_http_client` returned.
25. With no `ca_bundle`, the same patch sees `http_client=None`. This proves there is a single path.
26. A missing `ca_bundle` path raises a `ValueError` naming the role and the path.
27. `ca_bundle` on an `ollama` role raises a `ValueError` (E6).
28. Static guard: `src/` contains none of `verify=False`, `verify=0`, `CERT_NONE` or `check_hostname = False`.

### Batch 4: credential errors

29. E2: an `openai` role (parametrized over LLM and embedder, and over `OPENAI_API_KEY` unset vs `abc`) makes `GraphitiConfig.from_yaml_and_env()` raise a `ValueError`.
29a. N1: `LLM_PROVIDER=openai` with no key plus `--llm-provider ollama` makes `from_cli_and_env` succeed with an `ollama` LLM.
30. E3: an `azure_openai` role with no deployment name raises a `ValueError` naming the env var.
31. E4: an `azure_openai` embedder with no key and no managed identity raises a `ValueError` and never returns `None`.
32. E11: `EMBEDDER_PROVIDER=azure_openai` with no Azure endpoint env raises a `ValueError` naming the missing variable.
33. E7: a malformed `models.local.yml` logs a WARNING, and both roles fall through to the lower tiers.
34–38. *(Removed in Revision 4 with D9. Numbers are kept so later references stay stable.)*

### Batch 5: wiring and compatibility (D8, D10, D11)

39. The dummy cross-encoder is installed for each of the 3 LLM providers (parametrized), and graphiti's `OpenAIRerankerClient` is never constructed.
40. `_detect_ollama_configuration` no longer exists. An `openai` LLM whose `base_url` contains `:11434` still builds an `OpenAIClient`.
41. Selecting LLM `openai` and embedder `ollama` gives `config.llm.provider == "openai"` and `config.embedder.provider == "ollama"`. This is parametrized over `from_cli_and_env` (flags), `from_yaml_and_env` (env) and `from_env` (env).
42. `from_env` with an `openai` LLM and `MODEL_NAME=gpt-x` uses `gpt-x` as the LLM model.
43. `config.llm.use_ollama` and `config.embedder.use_ollama` mirror their `provider`.
44. *(Removed in Revision 4 with D9.)*
45. `docker-compose.yml` has no `USE_OLLAMA` line, and has `LLM_PROVIDER=${LLM_PROVIDER:-}` and `EMBEDDER_PROVIDER=${EMBEDDER_PROVIDER:-}`.

### Outcome check (manual, before merge)

0. **Precondition:** the user edits `config/providers/openai.local.yml` to set `embedder.dimension: 1024` and remove both `base_url` lines, then rebuilds the image with `docker compose -f docker-compose.local.yml build graphiti-mcp-<group>` (the Dockerfile copies `config/`, and `just start` does not rebuild).
1. Run `scripts/ollama_outcome_check.py` with `LLM_PROVIDER=ollama EMBEDDER_PROVIDER=ollama`. It should pass, as it does on `main`.
2. **Real-group startup gate.** Use the user's real OpenAI setup (`.env` unchanged) and start the server pointed at the user's **real** `group_id`. Do not call `add_memory`. Expect:
   - one deprecation WARNING;
   - the resolved base URL logged as `https://api.openai.com/v1`.

   Then stop the server. Repeat the same read-only gate through the deployed path, `just start <real group>`, and check its logs with `just logs <real group>`.
3. With the same setup against a throwaway group: `add_memory` works and the stored vectors are 1024-dim. Clean up with `clear_graph(group_id=<throwaway>)`.
4. With `LLM_PROVIDER=ollama EMBEDDER_PROVIDER=ollama` against a throwaway group: `add_memory` works and the stored vectors match the configured Ollama dimension. Clean up with `clear_graph(group_id=<throwaway>)`.

## 7. Out of Scope

- **A native Bedrock SDK.** Only an OpenAI-compatible gateway, via `base_url`, is in scope.
- **mTLS client certificates.** Only server trust (a CA bundle) is in scope.
- **Embedder mismatch detection and re-embedding.** Both move to `docs/discovery/embedding-migration.md`: per-group embedder profiles, a guard on `add_memory` and search, and a migration tool targeting `qwen3-embedding:0.6b`.
- **qwen3-embedding query instruction prefixes.** These will be measured separately.
- **Reranker and cross-encoder selection.** These are unchanged.
- **PR #3's diagnostic scripts, multi-instance compose, unified `config.yml` and SSL utils.** Each still has open Zod defects.
- **New providers such as Anthropic.** `Provider` is the extension point.
- **Removing `USE_OLLAMA`.** It is deprecated here and can be removed after a release.
- **Moving the `OLLAMA_*` env overrides** into the selector scheme.
