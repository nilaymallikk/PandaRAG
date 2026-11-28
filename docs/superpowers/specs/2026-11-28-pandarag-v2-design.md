# PandaRAG v2 Design Specification: Bridge-Aware Evidence Compression for Multi-Hop RAG

Date: 2026-11-28
Target Venue: IEEE Access (extending Zhang et al., *SAC-RAG: Semantic Adaptive Context Compression for Retrieval-Augmented Generation*, IEEE Access 2026, DOI `10.1109/ACCESS.2026.3718025`)
Scope: Scope B (`PandaRAG` project) — additive only; Scope A and existing frozen Scope B artifacts (`P0`–`P6`) remain untouched.

---

## 1. Intent and Why

The current PandaRAG implementation (`P6`, hereafter **PandaRAG v1**) ties SAC-RAG Adaptive (`P4`) on pooled answer quality (EM `0.459` vs `0.459`, F1 `0.583` vs `0.583`, 95% CI `[-0.003, +0.003]`) while costing **2.60× more** (`$0.00099/q` vs `$0.00038/q` on the 300-question ablation; `3,428–3,828` input tokens/q vs `1,459–1,810`).

Direct diagnosis of `results/sac_rag_adaptive/*.jsonl` and `src/pipelines/pandarag/` reveals both a major empirical opportunity and the exact causes of PandaRAG v1's failure:

1. **The 40% Bridge Gap in SAC-RAG:** SAC-RAG classifies 72–90% of multi-hop questions as `Fact` (423/500 HotpotQA, 358/500 2Wiki, 452/500 MuSiQue) and executes single-shot retrieval once. As a result, **600 / 1,500 questions (40.0%)** retrieve Hop-1 in top-10 yet miss Hop-2+ — **11.8%** on HotpotQA, **36.2%** on 2Wiki (with 0% zero-gold), and **72.0%** on MuSiQue (with only 3.6% zero-gold). When Hop-2+ is missing, EM collapses from `0.643 → 0.322` (HotpotQA), `0.759 → 0.144` (2Wiki), and `0.492 → 0.158` (MuSiQue).
2. **Why PandaRAG v1 missed this gap and blew up cost:**
   - `evidence_planner.py` disabled planning for `Fact` and `Definition` (`simple_types=("Fact", "Definition")`), leaving 85%+ of multi-hop questions with 1 dummy requirement.
   - `controller.py` never extracted bridge entities from round-0 passages; it re-ran the same original question on BM25 or widened dense top-k from 10 to 15 (`0.0%–1.0%` recovery rate).
   - `evidence_evaluator.py` ran a separate full-10-passage LLM call on every question (~63% of total cost), while `compression.enabled: false` still sent ~1,500 uncompressed tokens to the generator.
   - `context_builder.py` evaluated only `EVALUATION_POOL = 10` and restored reranker order, leaving 90%+ of generator prompts identical to `P4`.
3. **Why Full SAC-RAG (`P5`) degrades on 2Wiki Fact (`0.481 → 0.433` F1):** Indiscriminate single-shot compression strips passages down to only Hop-1 (23–85 tokens) when Hop-2 is absent, or truncates disambiguating dates/entities, while never triggering a second hop.

**Goal of PandaRAG v2:** Replace the separate planner + evaluator + blind-retry + uncompressed-generator pipeline with a single **Extract-Verify-Bridge (EVB)** loop that simultaneously (a) compresses retrieved passages into a grounded Evidence Bank, (b) verifies whether all hops are covered, and (c) emits a **bridge-entity-conditioned query** only when a hop is missing — delivering substantially higher accuracy on multi-hop datasets (especially 2Wiki and MuSiQue) at total cost well below PandaRAG v1 and generation context tokens matching Full SAC-RAG (`P5`).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **Beat SAC-RAG (`P4` and `P5`) significantly on EM, F1, and retrieval completeness (`all-gold`, `R@ctx`)**, especially on 2WikiMultiHopQA and MuSiQue, measured via paired McNemar and paired bootstrap 95% CI on the exact same 500×3 questions.
- **Maintain SAC-RAG-level generation context compression** (~100–200 generator context tokens/q, ~85–90% reduction vs `P4`) and **cut total cost sharply vs PandaRAG v1** (targeting near-`P5` cost on sufficient questions and ≤1.5× `P5` overall across all 3 datasets).
- **Maintain or improve faithfulness/groundedness** relative to `P4` (0.625) and `P5` (0.666) under the frozen `faithfulness-judge/1.0` protocol.
- **Produce IEEE Access-ready comparative and ablation evidence**, retaining `P6-v1` as an explicit negative-control/predecessor ablation showing why bridge-conditioned queries + fused compression matter.

### Non-Goals
- No new datasets, no corpus changes, no new embeddings or reranker models (strictly controlled against `P0`–`P6` on the exact frozen pooled corpora and `BAAI/bge-small-en-v1.5` + `BAAI/bge-reranker-base` + `deepseek-flash`).
- No learned/fine-tuned controllers, no external frameworks (LangChain/LlamaIndex), no hosted vector stores, no Docker.
- No modifications to Scope A files (`src/pipelines/{no_rag,standard_rag,hybrid_rag,adaptive_rag}.py`, `results/*.jsonl`) or existing Scope B result directories (`results/sac_rag_adaptive/`, `results/sac_rag_full/`, `results/pandarag/`).

### Anti-Goals (Failure Conditions)
- Any gold-label leakage (answers, supporting titles, gold doc ids, or hop counts) into runtime retrieval, EVB prompts, or stopping logic.
- Tuning thresholds or prompts on the final 500-question evaluation metrics (all configs/prompts must be frozen after engineering pilot sanity checks and before final 3×500 runs).
- Hiding auxiliary EVB tokens/cost: both headline generation-only tokens (for SAC-RAG Table parity) and full auxiliary + total tokens/USD cost must be reported side by side.
- Silently dropping API errors or reporting replayed cached runs as live spend.

---

## 3. Approaches Considered

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **A. PandaRAG v2: Unified Extract-Verify-Bridge (EVB) Compression** | Fuse extractive compression, hop-sufficiency check, and bridge-entity query formulation into 1 compact LLM call per round; run hybrid BM25+Dense+BGE rerank only on missing-bridge hops (up to 2 hops); generate from the compressed Evidence Bank. | Requires additive pipeline (`~250 LOC`), engineering pilot, freeze, and 3×500 run (~$0.80–$1.40 live API cost). Directly attacks the 40% bridge gap while slashing v1 cost. | **Selected** |
| **B. Efficiency-First Adaptive Compression + Dynamic-K** | Drop iterative retrieval; use free BGE reranker scores to pick dynamic `K` and skip compression when disambiguation risk is high. | Very low API cost and fast to build, but cannot break SAC-RAG's retrieval ceiling on 2Wiki (36% partial gold) or MuSiQue (72% partial gold); only yields marginal EM gains. | Rejected (insufficient accuracy lift for IEEE Access) |
| **C. Publish Negative Result (v1 as-is)** | Keep `final_research_report.md` as an empirical audit of SAC-RAG + v1 failure. | Zero API cost, but reviewers will reject v1's obvious implementation flaws (planning skipped on 85% of questions, no bridge-entity query rewriting). | Rejected |

---

## 4. Architecture: PandaRAG v2 (`P7` / `pandarag_v2`)

### 4.1 Pipeline Flow

```
Question q + frozen semantic_type
        │
        ▼
[Stage 1] Initial Retrieval (IDENTICAL to SAC-RAG Adaptive P4)
        │  retrieve_for_type(service, q, semantic_type, sac_config)
        │  -> admitted_0 = top-10 (Fact/Reasoning) or top-8 (Definition)
        │  -> seen_doc_ids = {d.doc_id for d in admitted_0}
        │  -> evidence_bank = []
        ▼
[Stage 2] Unified Extract-Verify-Bridge (EVB) Loop (round t = 0 .. max_additional_hops)
        │
        │  Call EVB(q, evidence_bank, new_docs_t) -> JSON:
        │    {
        │      "snippets": [{"doc_id": "...", "text": "..."}],
        │      "sufficient": true | false,
        │      "missing_fact": "...",
        │      "bridge_query": "..."
        │    }
        │  -> Validate doc_ids strictly against new_docs_t
        │  -> Append deduplicated snippets to evidence_bank
        │
        │  Stop Controller (deterministic, rule-based):
        │    STOP if:
        │      - sufficient == True
        │      - hops_used >= max_additional_hops (default: 2)
        │      - bridge_query is empty or normalized-duplicate of prior query
        │      - len(seen_doc_ids) >= max_cumulative_unique_documents (default: 20)
        │      - EVB call failed (fallback cleanly to generation)
        │
        │  Bridge-Hop Hybrid Retrieval (only if continuing):
        │    - BM25(bridge_query, top_k=8) ∪ Dense(bridge_query, top_k=8)
        │    - Filter out doc_ids already in seen_doc_ids
        │    - If fresh is empty -> STOP (no_new_documents)
        │    - Rerank fresh with BGE cross-encoder(bridge_query, fresh)
        │    - new_docs_{t+1} = fresh[:hop_top_k] (default hop_top_k = 5)
        │    - Update seen_doc_ids, admitted pool, hops_used += 1
        │    - Loop back to EVB with ONLY new_docs_{t+1} + compact evidence_bank
        ▼
[Stage 3] Context Assembly & Answer Generation (IDENTICAL frozen generator)
        │  - Default (compressed mode): ContextBlock from evidence_bank
        │    (ordered by round then doc rank, capped at max_generator_context_tokens=4000)
        │  - Fallback if evidence_bank is empty or EVB failed:
        │    top-K raw passages from admitted (same budget)
        │  - Call generate_answer(client, q, context_block, usage=usage, insufficiency_note=False)
        ▼
Record written via shared run_pipeline() (schema_version=2)
```

### 4.2 Design Decisions (Explicitly Marked)

| Component | Decision | Rationale |
|---|---|---|
| **Initial retrieval** | Identical to `P4` (`retrieve_for_type` using frozen semantic types). | Guarantees strict controlled comparison against `P4` and `P5`; reuses BGE rerank cache at zero latency. |
| **Unified EVB call** | Single JSON call (`prompt_version = "pandarag-evb/1.0"`, `temperature = 0.0`, `max_tokens = 650`) returning `snippets`, `sufficient`, `missing_fact`, `bridge_query`. | Eliminates separate planner + separate evaluator + separate compressor. On sufficient questions, LLM call count = 2 (identical to `P5`). On hop rounds, EVB only reads 5 fresh passages + tiny evidence bank (~60–150 tokens), never re-reading prior full passages. |
| **Snippet preservation rules** | Verbatim extraction preserving exact entity names, dates, numbers, relationships, and disambiguating qualifiers (specifically addressing `P5`'s 2Wiki `Fact` date/entity loss). | Prevents the over-compression failure observed in `P5` while keeping generator context compact (~100–200 tokens). |
| **Bridge-hop retrieval** | Hybrid `BM25(top_k=8) + Dense(top_k=8)` → deduplicate against `seen_doc_ids` → `BGE-reranker-base` → `hop_top_k = 5`. | Bridge queries name specific proper nouns (people, films, institutions, places) where BM25 exact match + dense + cross-encoder excels. |
| **Budget caps** (frozen in `configs/pandarag_v2.json`) | `max_additional_hops = 2`, `hop_bm25_top_k = 8`, `hop_dense_top_k = 8`, `hop_top_k = 5`, `max_cumulative_unique_documents = 20`, `max_total_retriever_executions = 8`, `doc_char_limit = 1000`, `max_generator_context_tokens = 4000`. | Covers 2-hop HotpotQA/2Wiki (needs 1 extra hop) and 2–4 hop MuSiQue (up to 2 extra hops) while strictly bounding latency and USD spend. |
| **Generator surface** | Exact same `src/pipelines/shared/generator.py` (`generate_answer`, `insufficiency_note=False`). | Zero prompt confound against `P1c`–`P6`. |
| **Failure handling** | Strict `doc_id` whitelist on EVB snippets; JSON/API failure on round 0 falls back to raw `admitted[:initial_k]` (recorded in trace); failure on hop $t \ge 1$ stops hopping and generates from existing `evidence_bank` (or raw fallback if empty). | No silent data loss; every fallback is logged and counted in metadata. |

### 4.3 Built-In Ablation Modes (for IEEE Access Table)

Controlled by declarative flags (same pattern as `P6-v1`), runnable on the exact same 300-question stratified sample (`seed=42`, identical question IDs to `results/ablations/A0..A5`):

| Variant | EVB Compression | Bridge Hops (`max_additional_hops`) | Context to Generator | What it isolates |
|---|---:|---:|---|---|
| `V0` (`P4` ref) | off | 0 | Raw top-10 | SAC-RAG Adaptive baseline (already run) |
| `V1` (`P5` ref) | SAC-RAG uniform | 0 | Compressed | Full SAC-RAG baseline (already run) |
| `V2` (`P6-v1` ref) | off (planner+eval) | 2 (blind) | Raw top-10 | PandaRAG v1 negative control (already run) |
| `B1` (`evb_0hop`) | EVB | 0 | Evidence Bank | EVB extraction quality vs `P5` uniform compression |
| `B2` (`evb_1hop`) | EVB | 1 | Evidence Bank | Marginal gain & cost of 1st bridge hop (2-hop QA) |
| `B3` (`evb_2hop`, **Full PandaRAG v2**) | EVB | 2 | Evidence Bank | Marginal gain & cost of 2nd bridge hop (3–4 hop MuSiQue) |
| `B4` (`bridge_raw_ctx`) | EVB (query only) | 2 | Raw admitted passages (up to 10, prioritizing snippet-cited docs) | Isolates whether Evidence Bank compression helps/hurts vs raw passages once bridge docs are retrieved |

---

## 5. File Layout & Integration Boundaries

All additions are strictly additive and follow existing repo conventions:

- **Config & Schema:**
  - `configs/pandarag_v2.json` — frozen hyperparameters, budget caps, parameter provenance.
  - `configs/schemas/pandarag_v2.schema.json` — JSON schema validation matching `src/experiment_config.py`.
- **Implementation (modular, under 500 lines per file):**
  - `src/pipelines/pandarag_v2/__init__.py`
  - `src/pipelines/pandarag_v2/evb.py` — Unified Extract-Verify-Bridge prompt, strict JSON validator, `EVBResult` dataclass, and Evidence Bank manager.
  - `src/pipelines/pandarag_v2/controller.py` — Deterministic hop budget & stop-reason controller (query normalization/dedup, budget checks, bridge-hop hybrid retrieval helper).
  - `src/pipelines/pandarag_v2/pipeline.py` — `execute_question()`, `build()`, CLI entry point, and `AblationFlags` (`B1`–`B4`), wired into `src/pipelines/shared/runner.py`.
- **Tests (offline, mocked LLM + fake/stub retriever, zero API spend):**
  - `tests/test_pandarag_v2.py` — covers EVB JSON validation & `doc_id` whitelisting, Evidence Bank accumulation & dedup, stop conditions (sufficient, max_hops, duplicate query, empty fresh docs, doc budget, EVB fallback), ablation flags (`B1`–`B4`), zero-gold isolation, and config schema validation.
- **Shared Runner (1-line additive touch):**
  - `src/pipelines/shared/runner.py` — add `"pandarag_v2"` to the passthrough metadata tuple `("sac_rag", "pandarag", "pandarag_v2", "baseline")` so `pandarag_v2` traces persist in JSONL records without altering any existing pipeline's schema.
- **Experiment & Analysis Integration (additive):**
  - Register `P7` (`pandarag_v2`) in `src/analysis/loaders.py`, `src/analysis/tables.py`, `src/analysis/figures.py`, `src/analysis/faithfulness_scope_b.py`, `src/analysis/error_analysis.py`, `src/analysis/report.py`, and `src/experiments/run_ablations.py` (additive — preserving all existing `P0`–`P6` rows).
- **Results Output Paths (additive):**
  - Pilot: `results/pandarag_v2/pilot/{hotpotqa,2wiki,musique}.jsonl` (explicitly excluded from final tables).
  - Full runs (500×3): `results/pandarag_v2/{hotpotqa,2wiki,musique}.jsonl` + `.meta.json`.
  - Ablations (100×3 stratified, seed 42): `results/ablations_v2/{B1,B2,B3,B4}/{hotpotqa,2wiki,musique}.jsonl`.

---

## 6. Execution & Verification Protocol

1. **Offline Tests First:** Implement `pandarag_v2` + full offline pytest suite (`pytest tests/test_pandarag_v2.py` + existing suite to verify zero regressions).
2. **Small Engineering Pilot (30–50 questions per dataset, e.g. `--limit 30` or stratified 30):**
   - Purpose: engineering verification only (JSON validity rate, fallback rate, bridge-query sanity, hop execution latency, token/cost budget verification).
   - Inspect pilot traces (never optimizing on gold answers) to verify the EVB prompt works cleanly with `deepseek-flash` without JSON formatting failures or runaway loops.
3. **Freeze:** Lock `configs/pandarag_v2.json` and `evb.py` (`PROMPT_VERSION = "pandarag-evb/1.0"`), record fingerprints in `docs/pandarag/engineering_log.md`.
4. **Full 3×500 Evaluation:** Run `pandarag_v2` across `hotpotqa`, `2wiki`, and `musique` (500 questions each, resumable, concurrency 3–4 to minimize HTTP 429s).
5. **Ablations + Faithfulness Judge:**
   - Run `B1`, `B2`, `B4` on the frozen 300-question stratified sample (`B3` reuses the matching 300 IDs from full `pandarag_v2` or runs identically via cache).
   - Run `faithfulness-judge/1.0` on the exact same 180-question faithfulness sample used for `P1c`–`P6`.
6. **Analysis & IEEE Access Artifacts:**
   - Re-run `src/analysis/` to regenerate tables, paired statistical tests (McNemar + bootstrap 95% CI + Holm correction for `P7 vs P4`, `P7 vs P5`, `P7 vs P6-v1`), Pareto figures (Accuracy vs Tokens & Accuracy vs Cost), per-question-type breakdown (SAC-RAG Table 5 parity), bridge-recovery breakdown, and updated research report.

---

## 7. Open Calls Left to Builder (Minor)
- **Estimated live API cost (`deepseek-flash`):** ~`$0.05–$0.08` for the 90-question pilot (30×3); ~`$0.80–$1.20` for the full 1,500-question evaluation (500×3); ~`$0.30–$0.50` for the 300-question ablations + 180-question faithfulness judge. Total budget ~`$1.50–$2.00`.
- Exact ordering of bridge-hop documents in `retrieved_doc_ids` for `Recall@stop` vs `Recall@10` reporting: Round-0 top-10 remains at ranks 1–10 (so `Recall@10` stays strictly comparable to `P4`/`P5` initial retrieval), while newly retrieved bridge-hop passages append at ranks 11+ and are reflected in `Recall@stop`, `all-gold@stop`, and `Recall@ctx` (and `all-gold@ctx`) — making the retrieval gain from bridge hops cleanly separated from Round-0 retrieval.
