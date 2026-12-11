# Handoff: Ollama Fact Quality Investigation

- **Status**: Ready to start (written 2026-12-10)
- **Branch to start from**: `feat/multi-group-setup` (or `main` once its PR merges). It has the native Ollama client.
- **Related**: [ollama-native-chat-client.md](ollama-native-chat-client.md) is the client spec (see its Spec Deltas), and `scripts/ollama_outcome_check.py` reproduces the problem.

## Kickoff prompt for the new session

> Read `docs/discovery/ollama-fact-quality-investigation.md` and `CLAUDE.md`. We're investigating why local Ollama models produce redundant facts in graphiti's knowledge graph and deciding how to fix it. Start by running `uv run python scripts/ollama_outcome_check.py` to reproduce the problem, then follow the plan in the doc. Use the TDD-with-AI workflow before changing any code.

## Background

As of 2026-12-10, the MCP server runs graphiti's ingestion pipeline end to end on local Ollama. A native `/api/chat` client sends the response schema as `format`, `think: false`, and per-request `num_ctx` and `num_predict`. The default model is `gemma4:12b`, with `nomic-embed-text` for embeddings.

Structured output is now reliable (0 malformed responses across every run so far). **What the graph contains is the open question.**

### Environment

| Item | Value |
|---|---|
| Machine | Apple M4 Max, 64 GB |
| Ollama | Homebrew 0.40.21 (needed for MLX structured output) |
| Neo4j | 5.26 in Docker at `bolt://localhost:7687`. `.env` uses the Docker hostname `bolt://neo4j:7687`, so scripts on the host override it. |
| Models pulled | `gemma4:12b` (MLX), `qwen3.8:27b` (MLX), `qwen3.8:27b-mlx`, `qwen3-vl:8b` and `qwen3-vl:32b` (thinking-only variants; avoid), `nomic-embed-text` |
| graphiti-core | 0.32.1 |

## The problem, with evidence

`scripts/ollama_outcome_check.py` ingested 3 short episodes with `gemma4:12b` in 50s and produced 11 entities and 8 facts. The 8 facts contain only **4 distinct strings**:

| Fact text | Edge 1 (source→target) | Edge 2 (source→target) |
|---|---|---|
| "Chris prefers uv over pip for managing Python projects." | Chris→uv ✅ | uv→pip ⚠️ |
| "The graphiti-memory project uses Ollama with gemma4:12b for extraction." | project→Ollama ✅ | Ollama→gemma4:12b ⚠️ |
| "The graphiti-memory project runs Neo4j 5.26 in Docker." | project→Neo4j ✅ | project→Docker ⚠️ |
| "Chris uses just as the task runner." | Chris→just ✅ | (no second edge) |

The table covers 7 of the 8 edges. The eighth, "Dana reviews all pull requests for graphiti-memory and requires conventional commit messages." (Dana→project), is also distinct.

### What this rules in and out

- **Not a retrieval bug.** Each row is two distinct edges (different UUIDs) on different node pairs, each from 1 episode.
- **Not a deduplication failure in the normal sense.** graphiti's edge dedupe compares edges between the *same* node pair, so these were never dedupe candidates.
- **The cause is fact granularity.** The model extracts a correct relationship per entity pair, then fills each one's `fact` field with the whole source sentence rather than the part that describes that pair. graphiti's schema asks for "a natural language description of the relationship between the entities, paraphrased from the source text" (`graphiti_core/prompts/extract_edges.py`, field `fact`). The second edge in several rows is also a weak or wrong relationship. uv→pip, for example, is really "uv is preferred over pip".

### Earlier benchmark (prototype client, 3 different episodes)

| Model | Calls | Time per episode | Facts | Entities |
|---|---|---|---|---|
| `gemma4:12b` | 15 | ~20s | Correct, but sometimes merged into one long sentence, plus some duplicates | Correct, plus odd extras ("main", "Storybook stories") |
| `qwen3.8:27b` | 16 | ~40s | More atomic; one duplicate and one wrong fact ("Chris uses uv and pip") | Cleaner names |

The sample is tiny (one run each), so treat these as directional only.

## Hypotheses to test

1. **Model capability.** Smaller models copy the sentence instead of paraphrasing per edge. Test: run the same episodes through `qwen3.8:27b` (`OUTCOME_MODEL=qwen3.8:27b`) and through OpenAI as a reference. Count distinct fact strings per edge and per-edge correctness.
2. **Extraction instructions.** graphiti 0.32 `add_episode` accepts `custom_extraction_instructions`, and this server doesn't pass it today (`src/tools/memory_tools.py`, the `add_episode` call). An instruction like "each fact must describe only the relationship between its source and target entity; never repeat the full sentence" may fix it cheaply. Test against a fixed episode set.
3. **Temperature and sampling.** The YAML sets `temperature: 0.1`, `top_k: 40`, `top_p: 0.9`, `repeat_penalty: 1.1`. `repeat_penalty` in particular may interact badly with constrained JSON decoding. Test `temperature: 0` and no `repeat_penalty`.
4. **Episode length.** The test episodes are single sentences. Real agent memories are longer and multi-fact. The problem may be worse, or different, on realistic input, so build a representative set before tuning.

## Suggested plan

1. **Build an evaluation set.** Write 10–15 realistic episodes (preferences, procedures, requirements, project facts of the kind `cursor_rules.md` asks agents to store), each with hand-written expected edges as (source, target, atomic fact).
2. **Add a scorer.** Extend `scripts/ollama_outcome_check.py`, or add a sibling script, to load the set and report:
   - edges extracted
   - % of distinct fact strings
   - % of facts that mention only their own source and target
   - precision and recall against the expected edges
   - time per episode
3. **Baseline.** Score `gemma4:12b` and `qwen3.8:27b` with current settings. Score OpenAI too if a key is available.
4. **Try fixes cheapest first.** Custom extraction instructions (H2), then sampling settings (H3), then model choice (H1).
5. **Decide.**
   - If a default change is enough, update `config/providers/ollama.yml` and the README's model recommendations.
   - If H2 wins, plumb `custom_extraction_instructions` through config (spec first, per the TDD workflow).
   - Record the numbers in this doc.

## Constraints and gotchas

- **Never use the MCP `clear_graph` tool for cleanup on `main`.** Before commit `8472114` it wiped every group in the database, which holds real memories. On this branch it's scoped to one group. Scripts should use `clear_data(driver, group_ids=[unique_group])` and verify 0 nodes remain, as `ollama_outcome_check.py` does.
- **Avoid thinking-only models.** Bare `qwen3-vl:*` tags ignore `think: false`, and the client raises `OllamaThinkingOnlyModelError`. Use instruct tags.
- **MLX whitespace stall.** MLX models can stall emitting whitespace (ollama#18567), and the client raises `OllamaOutputTruncatedError`. The GGUF fallback is `qwen3.8:27b-q4_K_M` (not pulled yet).
- **MLX ignores `num_ctx`.** GGUF models reject over-long prompts with a 400, which the client maps to `OllamaContextOverflowError`.
- **Unit test command:** `just test`. It's safe now; the Neo4j pipeline tests skip unless `TEST_NEO4J_PASSWORD` is set.
- **Workflow:** spec before code for anything non-trivial (six-section spec → Zod review → confirm → red/green/refactor), Conventional Commits, no Co-Authored-By trailers, files under 500 lines.

## Out of scope

- **The reranker / cross-encoder.** The dummy stays. Search ranking is a separate question.
- **Node deduplication.** No duplicate entities were observed. Revisit only if the evaluation set shows them.
- **Embedding model changes.** `nomic-embed-text` works at 768 dims.
