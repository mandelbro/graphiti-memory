# Spec: Embedder Profiles and Embedding Migration

- **Status**: Ratified on 2026-12-11 (Draft 4). Zod round 3 approved it with concerns, and its F1–F5 and nits are applied. Revision 5 (2026-12-11, user decision) adds the default-embedder switch as Batch 8. Revision history is in Appendix A.
- **Depends on**: `docs/discovery/independent-llm-embedder-providers.md` (Revision 4), which lands first. Its D9 dimension check was removed in favor of this spec.
- **Target**: move every existing group from OpenAI `text-embedding-3-large` (truncated to 1024) to local Ollama `qwen3-embedding:0.6b`, with the dimension explicitly 1024.
- **New files**:
  - `src/embedding_profile/profile.py`: profile, identity and state.
  - `src/embedding_profile/leases.py`: the lock-first writer leases.
  - `src/embedding_profile/acquire.py`: acquiring the migration lease and draining writers (Revision 12).
  - `src/embedding_profile/migration.py`: re-embed and swap.
  - `src/embedding_profile/abort.py`: abort (Revision 14).
  - `src/embedding_profile/guard.py`: the tool-facing guard.
  - `src/embedding_profile/cli.py`: the CLI.
  - `src/tools/migration_tools.py`: the `migrate_embeddings` MCP tool.
- **Changed files**:
  - `src/tools/memory_tools.py`
  - `src/tools/search_tools.py`
  - `src/tools/management_tools.py`
  - `src/graphiti_mcp_server.py`
  - `src/initialization/graphiti_client.py`
  - `src/utils/formatting_utils.py`
  - `pyproject.toml` (`[project.scripts]`)
  - `Justfile`
  - `README.md`
  - `CLAUDE.md`
  - `cursor_rules.md`

## 1. What is it?

graphiti stores two kinds of vector:
- `Entity.name_embedding`, built from the entity name;
- `RELATES_TO.fact_embedding`, built from the fact text.

`Community.name_embedding` also exists, but there are no Community nodes. Every vector in a group must come from one embedding model. Different models produce different vector spaces, even when the dimensions match, so cosine similarity across them is noise.

Nothing records which model wrote a group. Swapping the embedder therefore silently degrades two things:
- search;
- graphiti's dedup, which compares new vectors against stored ones inside `add_memory`.

This spec adds:
1. **A per-group embedder profile.**
2. **A guard.** When a group's profile doesn't match the configured embedder, the guard refuses writes and falls back to keyword-only (BM25) search, with a notice written for the agent to relay.
3. **A resumable migration.** It re-embeds a group's stored text with the configured embedder into shadow nodes, then swaps the vectors in. It runs from a packaged CLI, or from an MCP tool that the human confirms.

**Canonical application:**
1. The user sets the embedder to `ollama` / `qwen3-embedding:0.6b` / `dimension: 1024` and restarts.
2. Every existing group reports `unverified`. The first `search_memory_facts` still returns keyword results, with a notice: *"Tell the user: group X has no embedder profile… run `graphiti-memory-embeddings migrate --group X`."*
3. The agent relays it.
4. The user runs `migrate --all --dry-run`, sees about 20k texts, the target `qwen3-embedding:0.6b@1024` and an estimate, then runs `migrate --all --yes`.
5. Search is hybrid again.

A user who did *not* change embedders instead runs `stamp --all --from-config --yes`. The command proves, by sampling, that the stored vectors came from the configured model.

## 2. Public API

```python
# src/embedding_profile/profile.py
GroupState = Literal["new", "match", "unverified", "mismatch", "migrating", "stalled"]

@dataclass(frozen=True)
class EmbedderIdentity:
    provider: str            # recorded for humans; never compared (D2)
    model: str               # normalized (D2)
    dimension: int
    def same_space(self, other: "EmbedderIdentity") -> bool: ...   # model and dimension equal
    def __str__(self) -> str: ...                                  # "qwen3-embedding:0.6b@1024"

def identity_from_config(cfg: GraphitiEmbedderConfig) -> EmbedderIdentity: ...

@dataclass(frozen=True)
class MigrationProgress:
    migration_id: str
    target: EmbedderIdentity
    phase: Literal["reembed", "swap"]
    owner_id: str
    lease_age_seconds: float | None        # seconds since the lease was last renewed, from Neo4j datetime(); None = unknown (N2, Revisions 10-11)
    entities_done: int; entities_total: int
    facts_done: int; facts_total: int
    last_error: str | None; last_error_at: datetime | None

@dataclass(frozen=True)
class GroupStatus:
    group_id: str
    state: GroupState
    stored: EmbedderIdentity | None
    configured: EmbedderIdentity
    stored_dimensions: list[int]           # only filled by probe=True
    migration: MigrationProgress | None    # present when migrating or stalled

async def ensure_schema(driver) -> None: ...
async def get_group_status(driver, group_id, configured, *, probe: bool = False) -> GroupStatus: ...
async def list_group_statuses(driver, configured, *, probe: bool = False) -> list[GroupStatus]: ...
@dataclass(frozen=True)
class StampResult:                         # Revision 15
    status: GroupStatus                    # after the write; unchanged on a dry run
    sizes: list[int]
    samples: int; min_cosine: float | None; median_cosine: float | None
    sample_check: Literal["passed", "failed", "not_run", "skipped_no_vectors", "skipped_explicit_identity", "forced"]
    written: bool
    refusal: str | None                    # dry run only: the refusal a real run would raise (code and message)

async def stamp(driver, embedder, group_id, identity, *, configured: EmbedderIdentity,
                from_config: bool, force: bool = False, dry_run: bool = False,
                size_timeout: float = 30.0,
                before_write=None) -> StampResult: ...   # Revision 15; before_write is a test hook
async def delete_group_records(driver, group_id) -> None: ...   # profile, shadows, leases

# src/embedding_profile/guard.py
class GuardDecision(NamedTuple):
    allow_write: bool
    vector_search: bool
    notice: str | None

async def check_groups(group_ids: list[str] | None) -> GuardDecision: ...   # cached; search and fast-fail only
def invalidate(group_id: str | None = None) -> None: ...

# src/embedding_profile/leases.py
class WriteRefused(Exception): notice: str
class MigrationBusy(Exception): notice: str
class Superseded(Exception): ...
class SwapInProgress(MigrationBusy): ...   # E13 (Revision 13)
class DrainTimeout(Exception): ...         # E12 (Revision 13)
class NothingToAbort(Exception): ...       # E7 (Revision 14)
class CommunityNodesPresent(Exception): ... # E15 (Revision 14)

@asynccontextmanager
async def writer_lease(driver, group_id, configured, *, kind: Literal["add", "delete", "clear"]) -> AsyncIterator[None]: ...  # D9

# src/embedding_profile/acquire.py (Revision 12)
async def acquire_migration(driver, group_id, target, *, owner_id: str, takeover: bool = False) -> str: ...  # D10.1; returns migration_id

# src/embedding_profile/abort.py (Revision 14)
async def abort(driver, group_id, configured: EmbedderIdentity) -> GroupStatus: ...   # D10.6, Revision 14

# src/embedding_profile/migration.py
@dataclass
class MigrationPlan:
    group_id: str
    source: EmbedderIdentity | None
    target: EmbedderIdentity
    entities: int
    facts: int
    estimated_seconds: float | None

async def plan(driver, embedder, group_id, target, *, estimate: bool) -> MigrationPlan: ...
async def migrate(driver, embedder, group_id, target, *, owner_id: str, batch_size: int = 64,
                  takeover: bool = False) -> GroupStatus: ...
```

**MCP surface:**
- **New tool `migrate_embeddings(group_id: str, confirm: bool = False)`** (D12).
- **`add_memory`** can return the new errors E1 or E2.
- **`delete_episode`, `delete_entity_edge` and `clear_graph`** can return E2.
- **`search_memory_nodes` and `search_memory_facts`** responses gain an optional `notice: str | None` on every return path, including empty results and errors.
- **`get_status`:** `details.embeddings` lists one `GroupStatus` per group, without the probe.

**CLI:** `src/embedding_profile/cli.py`, with `[project.scripts] graphiti-memory-embeddings = "src.embedding_profile.cli:main"`.
- In a repo checkout: `just embeddings <args>`.
- In Docker: `docker compose exec graphiti-mcp-<g> uv run python -m src.embedding_profile.cli <args>`.

```
status   [--group G] [--probe]
stamp    (--group G | --all) (--model M --dimension N [--provider P] | --from-config) [--force] (--yes | --dry-run)
migrate  (--group G | --all) [--dry-run] [--batch-size 64] [--takeover] [--yes]
abort    --group G --yes
```

Each invocation first prints the resolved embedder identity and the Neo4j URI, never credentials. Writes refuse without `--yes`. `migrate` always targets the configured embedder.

## 3. Design Decisions

**D1. Storage outside graphiti's nodes.** None of these labels is `:Entity`, `:Episodic`, `:Community` or `:Saga`, so graphiti's reads, searches, `properties(n) AS attributes` and its LLM dedup prompts never see them.

- **`:EmbeddingProfile`** is one node per group:
  - `{group_id, provider, model, dimension, status: 'active'|'migrating', writer_seq}` (Revision 15 drops `updated_at`: no reader needs it, and the migration fields carry their own timestamps);
  - while migrating, also `migration_id, target_provider, target_model, target_dimension, phase, owner_id, lease_until, migration_started_at, prior_provider, prior_model, prior_dimension`;
  - `last_error, last_error_at`.
- **`:EmbeddingShadow`** is one node per pending vector: `{group_id, kind: 'node'|'edge', target_uuid, model, dimension, migration_id, vec}`. The `vec` property is written with `db.create.setNodeVectorProperty`.
- **`:EmbeddingWriterLease`** is one node per in-flight write: `{group_id, lease_id, owner_id, kind, until}`.

The constraints are:
- `EmbeddingProfile.group_id` is unique;
- `(EmbeddingShadow.target_uuid, EmbeddingShadow.kind)` is unique;
- `EmbeddingWriterLease.lease_id` is unique.

Additionally:
- **When it runs:** `ensure_schema` runs after `build_indices_and_constraints()`.
- **Belt and braces:** the node formatter in `search_tools` and `formatting_utils.format_fact_result` drop any attribute key containing `_embedding`.

**D2. Identity is the model plus the dimension.**
- **Provider:** recorded, never compared.
- **Normalization** doesn't depend on provider: strip whitespace, lowercase, and drop a trailing `:latest`.
- **Variants:** `qwen3-embedding:0.6b` is not `qwen3-embedding:0.6b-q8_0`. `stamp --force` is the explicit override.
- **The dimension must be explicit (Revision 6).** `azure_openai` treats a missing `dimension` as the model's native length, which isn't known without an embed call. `identity_from_config` raises E17 instead of guessing or probing. Config load fails with E17 when the resolved embedder has no dimension, so the server never starts with an unknown identity. Ollama and OpenAI always resolve a dimension (code default or YAML), so only `azure_openai` without `dimension` is affected, which in practice is every Azure embedder user, because the shipped `azure_openai.yml` leaves it commented out.
  - **Supersedes** the providers spec's "Azure keeps native length" rulings (`independent-llm-embedder-providers.md`, the `azure_openai` dimension row and the Zod N2 bullet in its dimension section, and the `azure_openai.yml embedder.dimension` row of its behavior-change table).
  - **Where:** both loaders, `GraphitiEmbedderConfig.from_yaml_and_env` and `from_cli_and_env`, after CLI overrides are applied.
  - **Value to set:** the model's **native** length (1536 for `text-embedding-3-small`, 3072 for `text-embedding-3-large`). Existing Azure groups hold native-length vectors; truncating to the native length changes nothing, and it is the only value under which `stamp --from-config` passes. The E17 message and the README say this.
  - **Dead branch:** with E17, Azure always has a dimension, so the `embedding_dim is None` → `AzureOpenAIEmbedderClient` branch in `create_client` and its test in `tests/test_provider_clients.py` are removed; Azure is always built as `OpenAIEmbedder` over `AsyncAzureOpenAI`.
  - **Shipped YAML:** `config/providers/azure_openai.yml` keeps `dimension` commented out (a committed value would be wrong for one of the two models) and its comment changes to "required; set it to the model's native length".

**D3. Group state.** The state comes from the profile plus one existence query (any `Entity` with `name_embedding` or `RELATES_TO` with `fact_embedding` in the group). The size probe runs only for `status --probe` and `stamp`.

| State | Condition |
|---|---|
| `new` | No profile, and no vectors in the group |
| `match` | Profile `active` and `same_space(configured)` |
| `unverified` | No profile, but vectors exist |
| `mismatch` | Profile `active` and not `same_space` |
| `migrating` | Profile `migrating` and `lease_until > datetime()` |
| `stalled` | Profile `migrating` and `lease_until <= datetime()`. The owner died |

**Clock (N2):** every lease and stall comparison uses Neo4j's `datetime()` inside the query, never the application clock. Tests pass an optional `$now` override that only the test fixtures set.

Failing closed on `unverified` stays: `text-embedding-3-large@1024` and `qwen3-embedding:0.6b@1024` can't be told apart by size. `stamp --from-config` makes the common case one command, and it is verified (D5).

**D4. Operation × state.** This table, and only this table, defines what each operation may do. W means allowed.

| Operation | new | match | unverified | mismatch | migrating | stalled |
|---|---|---|---|---|---|---|
| `add_memory` | W (stamps; D9) | W | E1 | E1 | E2 | E2 |
| `delete_episode` / `delete_entity_edge` | W | W | W | W | E2 | E2 |
| search | hybrid | hybrid | BM25 + notice | BM25 + notice | BM25 + notice | BM25 + notice |
| `clear_graph(g)` | W | W | W | W | E2 | W (also deletes shadows and leases) |
| `stamp` | W | W if same identity, else E8 without `--force` | W (D5) | E8 without `--force` | E2 | E2 |
| `migrate` | E9 | E9 | W | W | E2; W with `--takeover` (supersedes the owner, D10.1) | W (resume; a different target discards shadows, D10.1) |
| `abort` | E7 | E7 | E7 | E7 | E2 (stop the owner; abort once stalled) | W in `phase='reembed'`; E13 in `phase='swap'` |

Every gate on `add_memory`, deletes and `clear_graph` happens inside `writer_lease`: uncached and lock-first (D9). The cached guard is used only for search and for the call-time fast-fail on `add_memory`.

**D5. `stamp` records the truth and verifies it.** Its final write is lock-first, so a concurrent `acquire_migration` blocks or is refused (E2).
1. **Size check (as in Draft 2).** An unbounded query over all `name_embedding` and `fact_embedding` sizes in the group, with a 30 s timeout. It refuses on timeout (E10), on more than one size (E5), or on a size different from the dimension (E5).
2. **Sample check (S7, F4).** For `--from-config`, sample up to 4 random entities (non-empty `name` with `name_embedding`) and up to 4 random facts (non-empty `fact` with `fact_embedding`). Embed their texts with the configured embedder and compare each with its stored vector by cosine similarity. Refuse with E5b in two cases:
   - **zero samples:** "no samples to verify";
   - **minimum below 0.95:** "stored vectors were not written by `<configured>`".

   The output reports the sample count, the minimum and the median.
   - Why it works: truncation doesn't change cosine direction, so the same model scores about 0.99 or more, while a different model is near 0.
   - The threshold is a constant to tune on real data during the outcome check.
   - For an explicit `--model`/`--dimension` that differs from the configured one, there is no embedder to sample. The sample check is skipped and the output says so.
   - `--force` bypasses both checks.
3. **`--all`** applies to `unverified` groups only. It skips the rest and reports each group.
4. **Order (N1).** Steps 1–2 run **outside** any transaction, so the slow queries and embed calls never hold the profile lock. The write is one lock-first transaction. It re-reads `writer_seq`, status and existence, and if any of them changed since validation, it refuses with E2 ("group changed during stamp; rerun").
5. **`--dry-run` (F5)** runs steps 1–2 and prints the sizes, the sample count, the minimum and the median, plus the verdict. It writes nothing and needs no `--yes`.

Because of the sample check, the `unverified` notice can safely offer both `stamp --from-config` and `migrate`.

**D6. Text sent to the embedder** is the raw `Entity.name` and `RELATES_TO.fact`, sent through `embedder.create_batch`. graphiti's batch paths (`create_entity_node_embeddings` and `create_entity_edge_embeddings`) do the same, and they wrote nearly every stored vector. Items with empty or null text are skipped during re-embed and handled in D10.4.

**D7. Notices** start with `Tell the user:`. Each one names:
- the group;
- the stored identity, or "no embedder profile";
- the configured identity, written `model@dimension`.

It also states that results are keyword-only and that writes are paused. It gives the exact `graphiti-memory-embeddings ...` commands and the README §Embedding migration pointer for the Docker form. A `stalled` notice adds the owner, the lease age, `last_error`, and "rerun `migrate` to resume, or `abort`".

E1 and E2 reuse the same text. FastMCP `instructions` gain one sentence: *"If a tool result contains a notice starting 'Tell the user:', relay it verbatim."*

**D8. Guard scope and cost.**
- **Group scope:** `check_groups(None | [] | [''])` expands to all groups from `list_group_statuses()`.
- **Cache:** 30 s per group. In-process state changes clear it with `invalidate()`.
- **Failures:** a guard query that fails is treated as `unverified` (E11).
- **Staleness:** the cache only decides search mode and the call-time fast-fail. Correctness never depends on it (D4, D9). A stale cache can serve hybrid search on a group that just started migrating, for up to 30 s. D10.4 prevents that window from overlapping a half-swapped group.

**D9. Writer leases are lock-first, fenced, and send heartbeats (X1, S2, S3, S4a).**

`writer_lease` opens one write transaction, and its order is fixed: **lock, then read, then write.**

```cypher
MERGE (p:EmbeddingProfile {group_id:$g})
  ON CREATE SET p.provider=$prov, p.model=$m, p.dimension=$d, p.status='active', p._created=true
SET p.writer_seq = coalesce(p.writer_seq, 0) + 1          // exclusive lock on p (ON MATCH too)
WITH p, coalesce(p._created, false) AS created
REMOVE p._created                                          // unconditional: the flag never commits
WITH p, created
OPTIONAL MATCH (e:Entity {group_id:$g}) WHERE e.name_embedding IS NOT NULL
WITH p, created, count(e) > 0 AS has_entity_vecs
OPTIONAL MATCH ()-[r:RELATES_TO {group_id:$g}]->() WHERE r.fact_embedding IS NOT NULL
RETURN p, created, has_entity_vecs OR count(r) > 0 AS has_vectors
```

**Transaction (F1).** The steps below run inside **one explicit write transaction**: graphiti's `Neo4jDriver.transaction()` or `session.execute_write(fn)`. The function raises `WriteRefused` to roll back. `execute_query` is not used here, because it can't roll back on a check made in Python, and test 15 needs a pause between statements.

1. **New-group check (S2).** If `created` is true and `has_vectors` is true, the function raises `WriteRefused` with the `unverified` notice, and the transaction rolls back. That closes the gap where a stale cache or an old-version container would promote an `unverified` group.
2. **State check.**
   - **`kind='add'`:** `p.status` must be `'active'` and `same_space`, or the call raises `WriteRefused`.
   - **`kind='delete'`:** the transaction uses `MATCH`, not `MERGE`, so deletes never create profiles. `p.status` must be `'active'`.
   - **`kind='clear'`:** `p.status` must be `'active'`, or the profile must be `migrating` with an expired lease (`stalled`, F2). A zombie owner of a cleared stalled migration then fails with `Superseded` (E16).
   - **No profile (F3):** a delete or clear on a group with no profile takes **no lock**; nothing exists to lock. This is safe because:
     - no migration can be running, since acquire creates the profile first;
     - a delete that races a fresh acquire leaves at most an orphan shadow, which D10.5 and D10.6 remove;
     - a clear that races a fresh acquire removes the profile, so the migrator fails with E16.
   - **Resolving the group:** `delete_episode(uuid)` and `delete_entity_edge(uuid)` resolve the target's `group_id` before entering `writer_lease`. If the uuid isn't found, they keep today's not-found error.
3. **Lease creation.** In the same transaction, it creates `:EmbeddingWriterLease {lease_id, owner_id, kind, until: datetime() + duration('PT5M')}`.
4. **Heartbeat (S3).** A background task renews `until` every 60 s, conditional on the lease still existing. If renewal fails, it logs an ERROR. **Cadence (Revision 9):** if the conditional renewal matches no lease (it was deleted), the heartbeat logs exactly one ERROR and stops, because a deleted lease can never be renewed. If the renewal query itself fails (Neo4j unreachable), it logs one ERROR per failed tick and keeps trying. The write body is not interrupted in either case. **Residual risk (N2):** if renewal is impossible for more than 5 min (Neo4j unreachable, or the process suspended), a migration's drain may delete the lease while `add_episode` still runs. The only signal is the ERROR from step 5. This is accepted.
5. **Exit.** In `finally`, it cancels the heartbeat and deletes the lease. For `kind='add'` and `kind='delete'`, it then re-reads the profile, and if the status or identity changed, it logs an ERROR naming the operation. `kind='clear'` skips the re-read, because the profile is deliberately gone (F2).
6. **Refused episodes (N3).** When the queued `add_memory` closure gets `WriteRefused`, it logs an ERROR with the episode `name`, `source_description` and `group_id`, so the user can re-send it. The caller was already told "queued".

**Why the ordering holds.** `acquire_migration` takes the same exclusive lock first (its `SET p.writer_seq = ...` precedes the read). Neo4j orders the two transactions on the lock on `p`:
- If the writer commits first, its lease is already committed before the flip, so the migration's first drain poll sees it.
- If the flip commits first, the writer then reads `migrating` and is refused.

**Expired leases.** A lease whose heartbeat stopped (a crashed process) expires within 5 minutes, is ignored, and the next acquire deletes it.

**Where it's used.** `add_memory`'s queued closure runs `add_episode` inside `writer_lease(kind='add')`. `delete_*` and `clear_graph` run inside `writer_lease(kind='delete'|'clear')`. `clear_graph` deletes the lease and the profile last, via `delete_group_records`.

**D10. The migration engine (X2, S1, S4b/c, S5, N1, N4).**
1. **Acquire.** One transaction, lock-first, like D9.
   - **Fresh start:** if the profile is absent or `active`, set `status='migrating'`, a new `migration_id`, the `target_*` fields, `phase='reembed'`, `owner_id`, `lease_until = datetime() + 2m`, and `prior_* =` the current identity (null if absent).
   - **Resume:** if the profile is `migrating` with an expired lease, or `--takeover` is given (against a live owner too), take ownership: a new `owner_id` and lease, with the same `migration_id` when the target is unchanged.
   - **Retarget (X2):** if the stored target differs from the requested target, set a new `migration_id` and new `target_*`, delete every `:EmbeddingShadow` of the group, and reset `phase='reembed'`. Retargeting during `phase='swap'` is refused (E13): finish the old migration first, then migrate again.
   - **Anything else:** E2, naming the owner and lease age.

   After acquiring, it drains writers: it polls every 5 s, for up to 20 min, until the group has no `:EmbeddingWriterLease` with `until > datetime()`. Expired leases are deleted. The migration's own lease is renewed while it waits. On timeout: E12, and the profile stays `migrating`.
2. **Fencing (X2).** Every later transaction (lease renewal, a shadow write, a swap batch, the final flip) begins with `MATCH (p:EmbeddingProfile {group_id:$g}) WHERE p.owner_id = $me AND p.migration_id = $mid SET p.writer_seq = p.writer_seq + 1`. Zero rows means the run was superseded: it raises `Superseded`, writes nothing more, and the CLI exits 1 with "superseded by `<owner>`".
3. **Phase dispatch (S5).** Resume branches on `phase`:
   - `'reembed'`: run steps 4–5, then 6.
   - `'swap'`: go straight to step 6, without any embedder call.
4. **Re-embed.** Repeat until no rows remain:
   1. Select up to `batch_size` items of the group with non-empty text and no shadow for `(uuid, kind)` with this `migration_id`.
   2. Run `create_batch`.
   3. Check every vector's length equals `target.dimension`, or fail with E4 before writing.
   4. In one fenced transaction, write the shadows (with `model`, `dimension` and `migration_id`), matched by `uuid` and never by position.

   Entities go first, then edges. An embedder error records `last_error` and `last_error_at` and raises E3. The profile stays `migrating`, and it shows `stalled` once the lease lapses.
5. **Completeness check (S4c).** Two anti-joins, both of which must be empty:
   1. items with non-empty text and no shadow carrying this `migration_id`, which loops back to step 4;
   2. shadows whose target no longer exists, which are deleted, then the check is rerun.

   Then set `phase='swap'` (fenced).
6. **Swap (S1, N4).** A Python loop. Each iteration is one fenced `driver.execute_query` (a managed transaction; `CALL {} IN TRANSACTIONS` is not used):
   - Match up to 500 of the group's shadows with this `migration_id`.
   - For each shadow, the statement uses one `CALL` subquery per kind, with an `OPTIONAL MATCH` on the target. A present target gets its `name_embedding` / `fact_embedding` set with `db.create.setNodeVectorProperty` / `setRelationshipVectorProperty`. In both cases the shadow is then deleted, so an orphan never reaches the vector procedure with a null argument (N4).
   - Renew the lease.

   The loop ends when zero shadows remain. Then one fenced transaction:
   - removes `name_embedding` / `fact_embedding` from items in the group whose text is empty or null (N4: such items get no shadow; graphiti never embeds them);
   - sets the identity to the target and `status='active'`;
   - clears the migration fields.

   The process then calls `invalidate()`.

   The swap is idempotent: a crash leaves the remaining shadows, and a rerun resumes in `phase='swap'`.
7. **Cache window (N1).** Before the first swap batch, the engine waits until 35 s have passed since the acquire. Every server's 30 s guard cache then reports `migrating`, so no process serves hybrid search over a half-swapped group.
8. **Abort.** Allowed in `phase='reembed'` only. A lock-first transaction, which also needs the lease to be expired or the caller to be the owner:
   - deletes the group's shadows;
   - restores the profile to `active` with its `prior_*` identity, or deletes it if `prior_*` is null;
   - clears the migration fields.

   During `phase='swap'`: E13.
9. **Reverting a finished migration:** configure the old embedder and run `migrate` again.

**D11. Search fallback.**
- **Config:** a deep copy of the recipe with only BM25 methods. The reranker is kept, unless it is MMR or cross-encoder, which become RRF. The fallback never calls the embedder.
- **Multi-group calls:** if any group is not `match` or `new`, the whole call falls back, and the notice lists every such group.
- **Scope checked (Revision 7):** the guard checks the groups the call actually searches, after the tool resolves `group_ids`. `None` becomes `[config.group_id]` when the server has a default group, so another group's state never affects that server's searches. `[]` (or `None` with no default group) searches every group, so every group in the database is checked; test 11 assumes no default group.
- **Notice:** attached on every return path.
- **`search_memory_facts`** switches from `client.search()` to `client.search_()` with an explicit `EDGE_HYBRID_SEARCH_RRF` (or `_NODE_DISTANCE`) config, so both tools build their config through one function.

**D12. The MCP tool, confirmed through elicitation.**
- **`confirm=False`:** returns the `MigrationPlan`.
- **`confirm=True`:**
  1. Checks `ctx.session.check_client_capability(ClientCapabilities(elicitation=ElicitationCapability()))`. If that fails: E6.
  2. Calls `ctx.elicit(message=<plan + "Rewrites every vector in group G. To revert, migrate back with the old embedder.">, schema=ConfirmMigration)`, where `ConfirmMigration` has one field, `proceed: bool`.
  3. Only `result.action == "accept"` with `result.data.proceed is True` starts the migration.
- **Execution:** the migration runs as one closure on the group's episode queue, with `owner_id = <server instance id>`. The tool returns "started". Progress and errors appear in `get_status` and in notices.
- **Trust assumption:** consent relies on the client showing the dialog to a human. mcp's docstring notes that agent clients may answer by themselves. The CLI with `--yes` is the path that doesn't depend on that.

**D13. Scale (N3).**
- **Volume:** about 4.5k names and 15k facts in 26 groups. At `batch_size=64`, that is about 300 embed calls.
- **Shadow footprint:** the largest group's facts dominate it: about 15k × 4 KB ≈ 60 MB at most, and only one group at a time.
- **Swap batches:** about 2 MB each.
- **`--all`:** groups run one after another.

## 4. Error States

| # | Condition | Behavior |
|---|---|---|
| E1 | `add_memory` on `unverified`/`mismatch`, or a `WriteRefused` from the new-group check | `ErrorResponse` with the D7 notice; nothing is enqueued (call-time) or the episode is skipped with an ERROR (in the closure) |
| E2 | Blocked operation on `migrating`/`stalled` (D4) | `ErrorResponse` / CLI exit 2: owner, phase, lease age, `last_error` |
| E3 | The embedder fails during re-embed | `last_error` is recorded; the profile stays `migrating`. CLI exit 1; the MCP path shows it via `get_status` and notices |
| E4 | A vector length differs from `target.dimension` | As E3, raised before any write in that batch; names both lengths |
| E5 | `stamp` size contradiction, or more than one stored size | Refused; lists the sizes |
| E5b | `stamp --from-config` sample cosine minimum is below 0.95 | Refused: "stored vectors were not written by `<configured>`", with the minimum and median |
| E6 | `confirm=True` and the client lacks elicitation | `ErrorResponse` with the CLI command |
| E7 | `abort` with no migration | Refused: "nothing to abort" |
| E8 | `stamp` over a different identity without `--force` | Refused; names both identities |
| E9 | `migrate` on `match`/`new` | No-op; exit 0 |
| E10 | The `stamp` size query times out | Refused; nothing is written |
| E11 | A guard query fails | Treated as `unverified`; WARNING, plus a notice that the embedder state is unknown |
| E12 | Writer leases don't drain within 20 min | Exit 1; the profile stays `migrating`; a rerun resumes |
| E13 | `abort` or a retarget during `phase='swap'` | Refused; rerun `migrate` with the original target |
| E14 | CLI usage error, or a write without `--yes` | Exit 2 |
| E15 | A Community node exists in the group | `migrate` refuses, naming the count |
| E16 | A fenced transaction returns zero rows | `Superseded`; nothing more is written; exit 1 |
| E17 | The resolved embedder has no dimension (`azure_openai` without `dimension`) | Config load fails naming the provider and telling the user to set `embedder.dimension` in `config/providers/azure_openai.local.yml` to the model's native length (1536 for `-3-small`, 3072 for `-3-large`); nothing starts |

## 5. Test Plan

The priority categories are **failure** (crash, resume, embedder errors) and **concurrency** (writer and migration races, takeover).

- **`(neo4j)` tests** use the `integration` marker and run after `ensure_schema`. Each uses a fresh uuid `group_id`, and cleans up with `clear_data(driver, group_ids=[g])` plus `delete_group_records`; existing groups are never touched. Concurrency tests use two real driver sessions.
- **Interleaving tests** use an injected async hook (an `asyncio.Event`) placed between named steps.
- **Fake embedders** return text-dependent vectors: a hash of the text seeded by the model name. Assertions are per uuid.

### Batch 1: identity and state (D2, D3)
1. `same_space` ignores provider and is false when only the dimension differs.
2. Normalization: `nomic-embed-text` equals `NOMIC-embed-text:latest `, and `qwen3-embedding:0.6b` is not `…-q8_0`.
3. All six states are derived (parametrized). `migrating` versus `stalled` is decided by `lease_until` against the `$now` override.
4. Key regression: `unverified` at stored 1024 with configured 1024 stays `unverified`.
4a. **E17 (Revision 6):** `identity_from_config` on an `azure_openai` config with `embedding_dim=None` raises E17. Each real loader (`from_yaml_and_env`, `from_cli_and_env`) given an Azure config with no `dimension` fails with a message naming `embedder.dimension` and "native length".

### Batch 2: storage isolation (D1) *(neo4j)*
5. With shadows present, `EntityNode.get_by_uuid(...).attributes`, `EntityEdge.get_by_uuid(...).attributes` and graphiti `search_()` results contain no key containing `_embedding`.
6. Tool payloads strip injected `*_embedding*` attributes.
7. `clear_graph(group_id=g)` on a `stalled` group deletes g's profile, shadows and leases, and leaves another group's intact. It logs no "changed" ERROR (F2). `clear_graph` on a `migrating` (live) group gives E2.

### Batch 3: guard and tools (D4, D7, D8, D11)
8. The D4 table, parametrized over every cell for `add_memory`, deletes, `clear_graph`, `stamp`, `migrate` (including `--takeover` on `migrating` and a retarget on `stalled`) and `abort`, gives the listed outcome.
9. Search on `mismatch` uses a BM25-only config, never calls `embedder.create`, and returns a notice starting `Tell the user:`.
10. A notice is present on zero BM25 results and when the search raises.
11. `group_ids=[]`, and `None` on a server with no default `group_id`, with one `unverified` group in the DB, both fall back. With a default `group_id` that is `match`, `None` does not fall back (Revision 7).
12. `[match, unverified]` falls back, and the notice lists only the `unverified` group.
13. A guard that raises gives BM25 plus refused writes and a WARNING (E11).
14. Two calls within 30 s make one round trip, and `invalidate` forces a re-read.

### Batch 4: writer lease (D9) *(neo4j)*
15. **X1 interleaving.** Pause W inside `writer_lease` after its lock-first `SET`, before the lease `CREATE`. Start M's `acquire_migration`.
   - M must block until W commits.
   - M's first drain poll must see W's lease.
   - Separately, with M's flip committed first, W must get `WriteRefused`.
   - Run against a deliberately read-first variant of `writer_lease`, the same interleaving must fail. This proves the test can tell the two apart.
16. **In-flight write across acquire.** W holds its lease, with a slow `add_episode` that creates 1 entity. M acquires, waits, then proceeds. After migration, every vector, including W's new item, equals target(text).
17. **S2.** A group with vectors and no profile, where W runs with the cache bypassed: `WriteRefused` with the `unverified` notice, no profile created, and `add_episode` not called.
18. **First write on a truly `new` group** creates one profile. Two concurrent first writes still create one.
19. **S3.** A lease whose heartbeat runs past 5 min (`$now` advanced) remains unexpired. A lease whose heartbeat stopped expires, doesn't block acquire, and is deleted.
19a. **Migration lease renewal during drain (Revision 8).** With a migration lease duration shorter than the drain (an injectable duration or the `$now` override), a migration still waiting on a live writer lease keeps the group `migrating`, never `stalled`, for the whole drain: the guard notice doesn't offer resume or abort, and a second `migrate` without `--takeover` and an `abort` both get E2.
20. **Fenced delete.** `delete_entity_edge` during `migrating` returns E2, even when the cache says `match` (the cache is stale by injection).

### Batch 5: migration engine (D10) *(neo4j)*
21. **Happy path:** 3 entities and 2 facts with fake A are migrated to fake B. Every vector equals B(text) per uuid, no shadow remains, and the profile is `active` with B.
22. **Crash and resume in reembed:** B raises on the 2nd batch (`batch_size=2`), giving `stalled` with `last_error`, and no live vector has changed. A rerun calls B only for the unshadowed items.
23. **Crash and resume in swap:** stop after one swap batch. The rerun makes **zero** embedder calls and ends identical to test 21. `abort` meanwhile gives E13.
24. **X2 retarget:** a migration to B stalls with partial shadows. Reconfigure to C and run `migrate` (stalled lets it proceed). Every final vector equals C(text), and no B-shadow survives.
25. **X2 supersede:** M1 runs (with a pause hook) and M2 runs `--takeover`. M1's next fenced batch raises `Superseded` and writes nothing. M2 completes, and the vectors equal target(text).
26. **Exclusive acquire:** two concurrent `migrate` calls without `--takeover` give one winner and one E2.
27. **E4:** a wrong length writes no shadows for that batch.
28. **S4 orphan:** one orphan shadow (its target deleted out of band) plus one item without a shadow. The completeness check loops, re-embeds the item and deletes the orphan, so equal counts don't let it pass. **Variant (N4):** an orphan created *mid-swap* (target deleted after `phase='swap'`) is deleted by the swap without error.
29. **N4:** an entity with an empty name and a stale vector has no `name_embedding` after the swap.
30. **Abort in reembed** removes the shadows and restores `prior_*`, or deletes the profile if it was `unverified`.
31. **Revert:** migrate A→B, then `add_memory` (B), then reconfigure to A and migrate. Every vector equals A(text).
32. `migrate` on `match` gives E9. A Community node gives E15.

### Batch 6: stamp (D5)
33. Size checks: a single matching size gives `match`. A contradicting size, two sizes (entities versus facts), or a timeout give E5, E5 and E10 respectively, and nothing is written.
34. **S7, F4:** `--from-config` where the stored vectors come from fake A and the configured embedder is fake A (truncated) stamps. Configured fake B at the same dimension gives E5b, showing the count, the minimum and the median. `--force` overrides. Two more cases:
    - a group with zero sampleable items gives E5b "no samples to verify";
    - a facts-only group written by B, configured as A, gives E5b.
35a. **N1:** a write to the group between validation and the stamp transaction gives E2 "group changed during stamp", and nothing is written.
35. E8 without `--force` over a different identity.

### Batch 7: MCP tool and CLI (D12)
36. `confirm=False` returns the plan with `model@dimension`, and never elicits or migrates.
37. `confirm=True`: `accept`+`proceed=True` enqueues one closure. `decline`, `cancel` and `proceed=False` enqueue none. Without elicitation: E6.
38. An embedder failure inside the queued closure shows `last_error` in `get_status`.
39. The CLI prints the identity and the Neo4j URI, but never secrets. Writes without `--yes` exit 2. `migrate --dry-run` and `stamp --dry-run` issue only reads, apart from the embed calls for sampling.
40. `--group` together with `--all`, or neither, exits 2.

### Batch 8: default embedder switch (Revision 5)
Lands last, after the guard exists, because it changes what an unconfigured install embeds with. A group written by the old default (`nomic-embed-text` at 768) then reads as `unverified` or `mismatch` and is protected by D4 and D11.
41. With no `ollama.local.yml`, no CLI flag and no `OLLAMA_EMBEDDING_*` env var, the resolved Ollama embedder is `qwen3-embedding:0.6b` with dimension 1024, both from the code defaults and from the shipped `config/providers/ollama.yml`.
42. The shipped `ollama.yml` has no `embedder.model_parameters`: the embedder goes through graphiti's OpenAI-compatible client on `/v1/embeddings` and never reads them, so the key misleads.
43. Docs and example configs (`README.md`, `CLAUDE.md`, `config/README.md`, `docker-compose.yml`, `docker-compose.local.example.yml`) name `qwen3-embedding:0.6b` at 1024 as the default, and say that groups embedded with another model need `graphiti-memory-embeddings migrate`. Checked by review, not by a test.

### Outcome check (manual, with the user)
0. **Preconditions:**
   - the providers spec is merged;
   - `ollama pull qwen3-embedding:0.6b`;
   - a Neo4j backup;
   - `config/providers/ollama.local.yml` sets the embedder to `qwen3-embedding:0.6b` **with `dimension: 1024`**.
1. With the current OpenAI config, `just embeddings status --probe` lists all 26 groups as `unverified` at 1024.
2. Calibrate S7 on the smallest real group, still on the OpenAI config: `stamp --group <g> --from-config --dry-run` prints a sample minimum of 0.95 or more. Then switch to qwen, and the same dry run prints a minimum below 0.95. Record both numbers in this spec.
3. Switch the embedder (`EMBEDDER_PROVIDER=ollama`), rebuild, and run `just start`. In Claude Code, through the OAuth wrapper, `search_memory_facts` returns a `Tell the user:` notice, and the agent relays it.
4. In an interactive session, call `migrate_embeddings(<smallest group>, confirm=True)`. The dialog appears through the wrapper. Decline it, which gives "not started".
5. `just embeddings migrate --group <smallest> --dry-run`, then `--yes`. The group shows `match`, and hybrid search is sensible for 3 known queries.
6. `just embeddings migrate --all --yes`, after which every group is `match`.

## 6. Out of Scope

- **qwen3 query instruction prefixes**, measured separately (user decision).
- **Post-swap rollback to the old vectors.** Migrating back replaces it.
- **Ollama digest tracking.** Identity is by name.
- **Cross-group parallel migration.** Also **Neo4j VECTOR indexes**: none exist, and if graphiti adds them, the swap must rebuild them.
- **Community nodes.** `migrate` refuses them (E15).
- **Automatic migration on startup.**
- **Per-vector provenance.**

## Appendix A. Revision history

**Draft 2:**
- Removed `finalize` and the `*_prev` vectors. To revert a migration, you migrate back with the old embedder configured: the texts are still in the graph, a full re-embed takes minutes locally or about $0.05 on OpenAI, and a backup is a precondition.
- Moved shadow vectors off graphiti's nodes.
- Added leases, a batched swap, the operation × state table and a packaged CLI.

**Draft 3:**
- **Leases are lock-first (X1).** Each one locks the profile before reading it.
- **Shadows carry their target identity, and every write by a migration is checked against its owner (X2).**
- **New groups are stamped only when they have no vectors (S2).**
- **Writer leases send heartbeats (S3).**
- **Deletes are fenced, and the completeness check uses anti-joins (S4).**
- **Resume continues from the recorded phase (S5).**
- **`stamp --from-config` is verified by sample cosine similarity (S7).**
- **All lease and stall decisions use the Neo4j clock (N2).**

**Draft 4 (Zod round 3, approved with concerns):**
- F1: an explicit transaction for `writer_lease`.
- F2: `clear_graph` is allowed on `stalled`.
- F3: the no-profile case is stated.
- F4: the sample check covers entities and facts, and refuses with zero samples.
- F5: `stamp --dry-run`.
- N1–N4.

**Revision 5 (2026-12-11, user decision, after ratification):**
- The default Ollama embedder changes from `nomic-embed-text` (768) to `qwen3-embedding:0.6b` (1024) in this PR, as Batch 8 (tests 41–43). It was out of scope in Draft 4.
- The unused `embedder.model_parameters` block is removed from the shipped `ollama.yml`.

**Revision 6 (2026-12-11, lead decision at the Batch 1 red gate, Zod finding):**
- D2: the dimension must be explicit. An `azure_openai` embedder without `dimension` fails config load with E17 (new), and test 4a covers it. This reverses the providers spec's ratified "Azure keeps native length" ruling (Zod review of Revision 6: approve with concerns, all five applied). Changed files add `config/providers/azure_openai.yml` (comment only), `src/config/embedder_config.py` and `tests/test_provider_clients.py`. Chosen over a startup probe (adds a network call and a failure mode at boot) and a native-size table (a deployment name isn't a model name).

**Revision 7 (2026-12-11, lead decision at the Batch 3a red gate, raised by Ada):**
- D11 and test 11: the guard checks the groups a call actually searches, after `group_ids` resolution, so a server's default group isn't put on keyword-only search by another group's state.

**Revision 8 (2026-12-11, lead decision at the Batch 4a green gate, Zod finding):**
- Test 19a: D10.1 already requires the migration's own lease to be renewed while it drains writer leases, but no test covered it. Without renewal, a drain longer than the 2-minute lease made the group read `stalled` while its migrator was alive, so the guard offered resume or abort and D4 allowed both.

**Revision 9 (2026-12-11, lead decision at the Batch 4b red gate, Zod finding):**
- D9 step 4: heartbeat logging cadence. A lease found deleted gives one ERROR and the heartbeat stops; a failing renewal query logs per tick and retries. The write body continues in both cases.

**Revision 10 (2026-12-12, lead decision at the Batch 5a2 red gate, Zod finding):**
- `MigrationProgress.lease_age_seconds` is the seconds since the migration lease was last renewed, not the seconds since it lapsed. The profile stores `lease_renewed_at = datetime()`, set by acquire and by every fenced or drain renewal; the age is `datetime() - lease_renewed_at` on Neo4j's clock. A healthy live migration shows a few seconds, a dying one a growing number, and a stalled one an age above the lease length. `lease_renewed_at` is removed with the other migration fields at the flip, at abort and by `clear_graph`.

**Revision 11 (2026-12-12, lead decision after the Batch 5a2 green gate, Zod finding):**
- A missing renewal time must never read as a healthy lease. When `lease_renewed_at` is absent, the age is measured from `migration_started_at`, which can only overstate it. When both are absent, `lease_age_seconds` is `None` and the stalled notice reads "lease age unknown". `MigrationProgress.lease_age_seconds` widens to `float | None`. A default on a health or freshness value leans toward "unknown" or the unsafe side, never toward the ideal value.

**Revision 12 (2026-12-12, lead decision at the Batch 5b red gate):**
- `acquire_migration` moves from `leases.py` to a new `src/embedding_profile/acquire.py`, a pure move to keep `leases.py` under the 400-line split point. Its signature and behaviour are unchanged.
- `migrate` gains keyword-only test injection points: `before_batch(i)`, `before_swap_batch(i)`, `before_flip()`, `cache_window_seconds` (default 35) and `sleep` (default `asyncio.sleep`). They exist so tests can pause or clock the engine deterministically; the tool and CLI never pass them.
- Build order only: the same-target resume of a stalled migration (keeping `migration_id` and `migration_started_at`) and the phase dispatch land in Batch 5b, because tests 22 and 23 need a rerun to resume. Takeover, retarget, the drain timeout (E12) and the owner check on the drain renewal stay in Batch 5c.

**Revision 13 (2026-12-12, lead decision at the Batch 5c green gate, Zod finding):**
- `last_error` and `last_error_at` describe the run that currently owns the migration. Any acquire that takes ownership (resume of a stalled lease, takeover, or retarget) clears both in the same transaction, because the new run has not failed. The flip and abort remove them with the other migration fields. The failure itself is still logged when it happens (E3), so clearing the field loses no record. Tests pin the clear for resume, takeover and retarget.
- A run that ends in failure releases its lease at once. When the engine records an embedder failure (E3), or acquire gives up on the drain (E12), the same fenced transaction sets `lease_until = datetime()`. The group then reads `stalled` immediately, so the operator can rerun `migrate` to resume without waiting out the 2-minute lease. Tests pin both cases.
- Names and boundaries from Batch 5c: E13 raises `SwapInProgress` (a `MigrationBusy`), and E12 raises `DrainTimeout`. E12 records no `last_error`, because no embedder failed; it only releases the lease. `acquire_migration` gains a keyword-only `after_lock` test hook beside `migrate`'s. Lease release on failure covers E3 and E12 only. Any other failure during a run, such as a Neo4j error mid-swap, leaves the lease to lapse after 2 minutes, as a crashed process would.

**Revision 14 (2026-12-12, lead decision at the Batch 5d red gate):**
- `abort` takes the configured identity, because the `GroupStatus` it returns is derived against it: `abort(driver, group_id, configured)`. It takes no `owner_id`. D4 already says a live migration is never aborted, not even by its owner: stop the owner, then abort once the group reads `stalled`. Under Revision 13 a failed run releases its lease, so its group is abortable at once.
- `abort` lives in `src/embedding_profile/abort.py`. It locks the profile before reading it, refuses with E7 (`NothingToAbort`), E2 or E13 without changing anything, and calls `guard.invalidate(group_id)` only after a successful commit. E15 raises `CommunityNodesPresent` when the group holds one or more Community nodes, counted before acquire. E9 returns the group's status without writing.

**Revision 15 (2026-12-12, lead decision before the Batch 6 red):**
- `stamp` returns a `StampResult`, because a `GroupStatus` can't carry the sizes and sample statistics D5 says the output reports, and it takes `dry_run` for F5. Refusals are exceptions: `SizeContradiction` (E5), `SamplesMismatch` (E5b), `IdentityConflict` (E8) and `SizeQueryTimeout` (E10). E2 reuses `MigrationBusy`.
- "No samples to verify" (E5b) applies only to a group that holds vectors. A `new` group has none, so there is nothing to contradict: D4 lets it be stamped, the size and sample checks are skipped, and `sample_check` reads `skipped_no_vectors`. A group whose vectors all sit on items with empty text still gets E5b, as test 34 says.
- **New group with `--from-config`:** it stamps with `sample_check = skipped_no_vectors`, as above. There is nothing to verify, and D4 allows it.
- **Dry run on a failing verdict:** `dry_run=True` never raises the check refusals E5, E5b, E8 or E10. It returns the `StampResult`, with every statistic it gathered, `written = False` and `refusal` set to the code and message a real run would raise. This is what the outcome check's S7 calibration needs: the qwen dry run must print its minimum even though the verdict is a refusal. E2 (a migrating or stalled group) still raises, because no check runs there.
- **Explicit identity equal to the configured one:** it samples, exactly as `--from-config` does. An embedder is available, and skipping would make `--model/--dimension` a quiet bypass of S7. Only an explicit identity that differs from the configured one skips sampling, with `sample_check = skipped_explicit_identity`.
- **"Existence" in the N1 re-read (test 35a):** whether the group holds vectors, the D3 existence query. The re-read compares `writer_seq`, the profile status (absent counts as a status) and vector existence, and any change gives E2 "group changed during stamp".
- `stamp` also takes the configured identity, which the explicit-identity rulings compare against, and a keyword-only `before_write` test hook that runs between validation and the lock-first write (test 35a). Its size query runs in an explicit transaction with a timeout, never through `execute_query`: the driver retries transient errors there for up to 30 s, which would turn E10 into a silent wait.
- On a dry run that would be refused, `sample_check` reads `failed` when sampling ran and refused (E5b), and `not_run` when an earlier refusal stopped it before sampling (E5, E8, E10).
- **Refusal order.** `stamp` checks in this order and stops at the first refusal: E2 (the group is `migrating` or `stalled`), then E8 (a stored identity differs from the one being stamped, unless `--force`), then E10 (the size query timed out), then E5 (sizes), then E5b (samples). E8 comes before the size query because it needs only the profile read, it is the more fundamental mistake, and it spares an unbounded query whose answer cannot change the outcome. `--force` skips E8, E10, E5 and E5b but never E2. A dry run reports the first refusal in this order.
- `configured` is keyword-only, and `size_timeout` (default 30 s, the E10 bound) is a keyword parameter so tests can shorten it.
- A sampled vector whose length differs from the stored one is E5b: a vector of another length cannot have come from the configured model. The message names both lengths. A dry run reports it in `refusal` like any other E5b.

### Revision 16: the MCP tool (Batch 7a)
- **State before the dialog.** `migrate_embeddings(confirm=True)` reads the group's state before eliciting, so a human is never asked to approve something that cannot run: it refuses exactly what `migrate` (without `--takeover`) would refuse, in `migrate`'s own order: E9 (`match` or `new`, "nothing to migrate"), E15 (Community nodes), E2 (a live `migrating` group, with the guard notice), E13 (a retarget while a stalled migration is in its swap phase). A `stalled` group otherwise goes to the dialog, which says whether the run resumes (same target) or restarts for the configured target, as D4 allows. The tool never takes over a live migration; that stays a CLI `--takeover`. This pre-check is advisory: `migrate` still enforces every refusal itself when the queued closure runs.
- **`plan(..., estimate=True)`** embeds up to `sample` texts (default 8), times them with an injected monotonic clock and extrapolates over the total. It only reads and embeds; it writes nothing. With `estimate=False`, `estimated_seconds` is None. The tool's `confirm=False` path uses `estimate=False`.
- **Response model.** The plan is returned as a pydantic `MigrationPlanResponse` beside `StatusResponse`.
- **Server instance id.** `owner_id` is a uuid generated once per server process. A stable id would let a restarted process treat a dead predecessor's lease as its own; recovery after a crash goes through lease expiry and resume instead.
- **Check order.** The state checks run first, in the order `migrate` itself uses, then the capability check (E6), then the dialog. When nothing can run, the honest answer is the state, whatever the client; E6's remedy (the CLI) would only hit the same refusal.
- **Strict consent.** `ConfirmMigration` is `strict=True`: only a JSON boolean `true` counts. An accept without content, or with content that fails validation, makes `ctx.elicit` raise; the tool catches that, enqueues nothing and returns an ErrorResponse saying the migration was not started.
- **Run-time refusals are visible.** The closure runs later than the tool returns, so `migrate` can still refuse (E2 from a concurrent takeover, E13, E15). The closure catches the refusal, logs one ERROR naming it, and records it in a per-process map `group_id -> {code, message, at}`. `get_status` shows that map as `details.embeddings_tool_runs`. The tool clears the group's entry when it enqueues a new run, so the map only ever shows the refusal of the most recent tool run; a run that completes leaves no entry. It is not written to the profile: the profile belongs to whoever holds the lease, and a live owner never holds an error (Revision 13).
- **E11 in `get_status`.** If the group listing fails, `details.embeddings` is omitted, a WARNING is logged, and `details.embeddings_notice` reads "embedder state unknown: <reason>".
- **Signatures.** `plan(driver, embedder, group_id, target, *, estimate: bool, sample: int = 8, clock=time.monotonic) -> MigrationPlan`; `sample` and `clock` are test seams, and a zero total gives `estimated_seconds = 0.0` with no embed calls. The tool is `migrate_embeddings(group_id: str, confirm: bool = False, *, ctx: Context)`, and `ctx` is not part of the exposed schema. An empty `group_id` is refused.

### Revision 17: the CLI (Batch 7b)
- **Exit codes.** 0 = done or nothing to do (including E9). 2 = refused, nothing written: E2, E5, E5b, E7, E8, E10, E13, E14, E15, E17, a usage error, a write without `--yes`, and `--yes` with `--dry-run`. 1 = failed while running: E3, E12, E16, and any unexpected exception, reported as one stderr line without a traceback.
- **`--all`.** Groups run one after another. A per-group refusal is reported and the run continues; a run-time failure stops the remaining groups. Groups with nothing to do are reported as skipped and count as 0: `match` and `new` for `migrate`, anything but `unverified` for `stamp`. A live `migrating` group under `migrate --all` is skipped and reported. `--takeover` with `--all` exits 2. The final code is 1 if any group failed at run time, else 2 if any was refused, else 0.
- **Dry runs.** `stamp --dry-run` prints the full `StampResult`, then exits 2 if its verdict is a refusal and 0 otherwise, so scripts can tell pass from fail while S7 still gets the minimum. `migrate --dry-run --yes` is a dry run: `--dry-run` wins and nothing is written. `stamp --yes --dry-run` exits 2, because the two are mutually exclusive.
- **Identity line.** Printed as `provider model@dimension` and the Neo4j URI with any credentials stripped.
- **Configuration.** The CLI resolves the embedder through the same provider-selection and embedder-config path as the server, without requiring LLM credentials, and a test pins that both resolve the same identity. It runs `ensure_schema` before any write.
- **Error lines carry the code.** Every refusal or failure the CLI reports is one stderr line that starts with its error code, as a dry run's `refusal` does: for example `E5b: stored vectors were not written by …`. Unexpected exceptions use `error:` instead of a code.
