# PandaRAG: Architecture Walkthrough and Figure Guide

A companion to `docs/figures/`. Two parts:

- **Part A** walks through `fig0_pandarag_architecture.png` panel by panel, and traces
  one real question through it.
- **Part B** explains every other figure in `docs/figures/` — what it plots, which
  direction is "better", what PandaRAG's number is, and what the figure does *not*
  prove.

Every number below is read from the frozen per-question records in `results/`. Nothing
is estimated.

---

## Naming, before anything else

The repository has two systems whose names are easy to confuse, and the figure labels
predate the paper's naming. Read this table once and the figures stop being ambiguous.

| In `docs/figures/` | In the paper | ID | What it is |
|---|---|---|---|
| **PandaRAG v2** | **PandaRAG** | **P7** | **the proposed system** — the Extract–Verify–Bridge loop |
| **PandaRAG** | PandaRAG-Blind | P6 | the earlier design, kept as a **negative control** (ties SAC-RAG at 2.96× cost) |
| SAC-RAG Adaptive | SAC-RAG Adaptive | P4 | base-paper reimplementation, no compression |
| Full SAC-RAG | Full SAC-RAG | P5 | P4 + post-hoc LLM compression |
| Dense RAG (corpus) | Naive RAG | P1c / P1n | single dense pass over the pooled corpus |
| Hybrid RAG (fusion depth 5/10) | Hybrid RAG | P2c / P2c10 | dense + BM25 fused with RRF |
| Adaptive RAG (transferred) | Adaptive RAG | P3c | dynamic-K policy carried over from Study 1 |
| No-RAG | No-RAG | P0 | closed book |

Wherever this guide says "PandaRAG" it means P7, the proposed system.

---

# Part A — The architecture diagram, step by step

**File:** `docs/figures/fig0_pandarag_architecture.png` (vector: `.svg`)
**What it shows:** the four stages of one PandaRAG answer, the loop that makes it
different, and the shared knowledge base underneath every stage.

Read it left to right. Arrows carry data; the dashed red frame is the only part that
differs from SAC-RAG.

---

## Stage 1 — Query Routing (leftmost column)

```
User query q
    │
    ▼
Frozen LLM classifier   (temperature 0, cached once per question)
    │
    ├── Fact        "entities, dates, attributes"
    ├── Definition  "concepts & entity identity"
    └── Reasoning   "explicit multi-step / causal"
```

**What happens.** The question is labelled Fact, Definition or Reasoning by one LLM
call. The label is written to a sidecar file, so every system in the study reads the
same label and no system can quietly re-classify a question it got wrong. Temperature
is 0 and the call is cached, so the label is deterministic.

**Why the percentages matter.** The coloured pills carry measured class frequencies:
Fact 72–90% of questions, Definition 0–5%, Reasoning 7–28%. Those numbers are the
entire premise of the paper. A question like *"Where was the director of film Munchie
born?"* begins with **Where**, so it looks like a fact lookup; it is labelled **Fact**;
and it is routed to a single retrieval pass that cannot finish it. See
[`fig2`](#fig2--exact-match-by-dataset) and [Table 1 of the report](pandarag/pandarag_v2_report.md)
for the consequence: 40% of all questions land in this trap.

**What is deliberately unchanged.** This stage is byte-identical to SAC-RAG. If
routing *and* retrieval *and* compression all changed at once, no result could be
attributed to any one of them.

---

## Stage 2 — Initial Retrieval, Round 0 (second column)

Three boxes, one per semantic type. This is SAC-RAG's retrieval, reused exactly.

### (a) Fact → Hybrid + rerank

```
BM25(top-10)  ∪  Dense(top-10)  →  union & deduplicate  →  BGE cross-encoder rerank
                                                          →  D₀ (top-10)
```

Lexical matching catches exact names and dates (BM25); dense retrieval catches
paraphrase; the cross-encoder re-scores the union. Output is `D₀`, the ten passages the
rest of the pipeline starts from, plus `S₀ = {ids of D₀}` — the set of documents already
seen, which is what stops the loop from re-fetching its own evidence later.

### (b) Definition → Dense only

```
FAISS dense(top-8)  →  BGE rerank  →  D₀ (top-8)
```

Definitional questions revolve around one concept, so lexical matching adds noise
rather than recall.

### (c) Reasoning → Decompose, retrieve, merge

```
LLM sub-questions {q₁ … qₖ}  →  parallel dense(top-10 each)  →  merge & rerank
                             →  D₀ (top-10)
```

Multi-step questions are split into sub-questions, each retrieved independently, then
merged. This is also why the *Reasoning* row of the per-type table barely moves later:
these questions were already handled sensibly.

**The caption matters:** *"Exact Round-0 parity with SAC-RAG."* Everything PandaRAG
adds happens after this box. The diagram labels `D₀` leaving Stage 2 and entering
Stage 3 — that arrow is where the contribution begins.

---

## Stage 3 — The EVB loop (dashed red frame) — the contribution

Four components inside one frame. Read them in this order: **module → bank →
controller → hop retrieval → back to module.**

### 3.1 Unified Extract–Verify–Bridge module — one LLM call per round

```
Input:  ( q ,  Evidence Bank Eₜ₋₁ ,  Fresh docs Dₜ )
Output: {
          snippets      verbatim grounded spans  → ΔEₜ
          sufficient    true | false
          missing_fact  what is still unknown     (short)
          bridge_query  a search query naming the missing entity
        }
```

Three jobs, one call:

1. **Extract** — pull the exact sentences that matter, verbatim. Names, dates, numbers
   and disambiguating qualifiers are preserved, not paraphrased. Paraphrasing is what
   turned Full SAC-RAG's *"Bellingham Review"* answer into "1886" instead of "1893".
2. **Verify** — can every hop of the question be answered from the bank so far, without
   guessing?
3. **Bridge** — if not, name the specific missing entity and turn it into a search
   query. The diagram's example is the whole idea:

   > the passages say *Munchie was directed by Jim Wynorski* →
   > `bridge_query = "Jim Wynorski birthplace"`

   The original question never contained the word "Wynorski". Only a step that reads
   the evidence can produce that query.

**Why one call and not three.** The older design used three separate calls (plan,
evaluate, compress), each re-reading the same full passages. PandaRAG asks all three
at once because the answers come from the same reading. On a question that is already
answerable this totals two calls — EVB plus the answer-writer — which is the same count
as Full SAC-RAG, not more.

**Why the output is strict JSON.** Every field is validated. `snippets` entries must
cite a `doc_id` from the passages actually supplied this round; an invented or
stale id is dropped and logged, while valid snippets from the same response survive.
Across 1,500 questions this never fired: 0 format failures, 0 fallbacks.

### 3.2 Persistent Evidence Bank (teal box)

```
Eₜ = Eₜ₋₁ ∪ ΔEₜ        (deduplicated, whitelisted, ordered)
```

- **Strict `doc_id` whitelist** — a snippet must come from a passage the model was
  given. This is the anti-hallucination clamp on the evidence itself.
- **Deduplicated** — the same span retrieved twice is stored once, so the bank does not
  grow across hops.
- **Compact** — the bank averages ~85 tokens, which is where the −94.6% compression
  figure in the box comes from.
- **Persistent across rounds** — this is what lets round 2 see round 1's facts without
  re-reading round 1's passages.

**The two-way arrow is the important one.** The bank feeds the next EVB round (as
`Eₜ₋₁`) and eventually feeds the generator (as `E_final`). Earlier retrieved documents
are *not* re-sent; only newly fetched documents `Dₜ` are. That is why a three-round
question does not cost three times the input tokens of a one-round question.

### 3.3 Deterministic Hop Controller

```
STOP if any of:
    sₜ = true                 the question is answerable
    the EVB call failed       fall back safely
    hops used ≥ 2             budget
    unique docs ≥ 20          budget
    retriever calls ≥ 8       budget
    query already asked       no repeats
    query empty               nothing to ask
    fetch returned nothing    dead end
```

No learned policy, no agent loop, no hidden state. Every stop is one of the eight
conditions above, and the reason is written into the result record for every question,
which is what makes the behaviour auditable rather than merely plausible.

The duplicate-query guard is the one that matters most in practice: 63 of 500 2Wiki
questions and 64 of 500 MuSiQue questions stop because the model proposed a query it
had already run. Left unguarded, those would be silent wasted retrievals.

### 3.4 Bridge-Hop Hybrid Retrieval (bottom box, triggered only when `sₜ = false`)

```
BM25(q_bridge, 8)  ∪  Dense(q_bridge, 8)  →  filter unseen (∉ Sₜ)  →  BGE rerank
                                          →  admit 5 fresh passages  Dₜ₊₁
```

Two design choices are visible in that line:

- **The query is `q_bridge`, not the original question.** This is the difference
  between the failed design and this one, and it is measurable: re-running the original
  query gained +0.006 F1 (p = 1.0, indistinguishable from noise); naming the bridge
  entity gained +0.105 F1 (p = 5×10⁻⁶). Same number of extra retrievals, twenty times
  the effect.
- **Only unseen documents are admitted.** `Sₜ` (built in Stage 2) filters out everything
  already fetched, so a hop cannot spend its budget re-admitting page one.

**The red feedback arrow on the left** — *"Only fresh Dₜ₊₁"* — is the loop closing. The
five new passages, plus the compact bank, are what round `t+1` reads. Nothing else.

**The hop budget is 2, and that is a measured choice, not a guess.** HotpotQA questions
(2-hop) resolve in 0.27 extra hops on average; MuSiQue (2–4 hop) needs 1.23. See
[`fig12`](#fig12--adaptive-bridge-hop-allocation).

---

## Stage 4 — Answer Generation (rightmost column)

```
Frozen generator LLM    DeepSeek-Flash, T = 0, shared prompt (gen/1.1)
Input:  q  +  Evidence Bank E_final
Output: the answer
```

The generator is **the same function every system in the study calls**, with the same
prompt, the same temperature, and the same refusal policy (there is none). The only
thing that changes between systems is the context block handed to it. That is what
makes the grounding numbers in [`fig9`](#fig9--grounding-faithfulness-and-hallucination)
attributable to the context rather than to a prompt tweak.

`E_final` is ~84.5 tokens on average, against 1,575.5 for SAC-RAG Adaptive. The answer
is produced from a page of evidence instead of a chapter.

Below the generator, the evaluation box lists what is recorded for every question:
EM and token-F1, `R@stop` / `all-gold@stop` / `R@ctx`, and faithfulness, tokens and
cost. Recording all of them is why the figures in Part B can be re-derived from the
result files.

---

## The bottom strip — shared local knowledge base

```
content-hashed corpus → BGE-small-en-v1.5 + FAISS → BM25Okapi index → BGE-reranker-base
```

One isolated corpus per dataset, built from the paragraphs shipped with each dataset
split, deduplicated by `sha1(title + text)`. Document ids are **content-derived**, never
positional — on MuSiQue, 6,356 titles carry 7,192 distinct texts, so a title-keyed
corpus would have silently merged 836 documents and corrupted every recall number.

Both Stage 2 and the bridge-hop box draw from this strip. That is what makes the two
searches comparable: same index, same reranker, same corpus, different query.

---

## One question, traced through the diagram

**Question:** *"Where was the director of film Munchie born?"* (2Wiki, labelled **Fact**)
**Gold answer:** New York

| Step | Where on the diagram | What actually happens |
|---|---|---|
| 1 | Stage 1 | Classifier returns **Fact** — the question starts with "Where". |
| 2 | Stage 2(a) | BM25 + dense retrieve 10 passages; reranker puts the film *Munchie* first: *"Munchie is a 1992 comedy film directed by Jim Wynorski."* `D₀` has no Wynorski biography, because the word is not in the query. |
| 3 | Stage 3.1, round 0 | EVB extracts *"Munchie was directed by Jim Wynorski"* → `ΔE₀`. It reports `sufficient = false`, `missing_fact = "birthplace of Jim Wynorski"`, `bridge_query = "Jim Wynorski birthplace"`. |
| 4 | Stage 3.3 | Controller: not sufficient, 0 hops used, under every budget, query is new → **continue**. |
| 5 | Stage 3.4 | BM25 + dense on the bridge query; filter against `S₀`; rerank → 5 fresh passages, headed by the Wynorski biography. |
| 6 | Stage 3.1, round 1 | EVB reads only the bank plus those 5 passages. It extracts *"born in New York"* and returns `sufficient = true`. |
| 7 | Stage 3.3 | Controller: `sₜ = true` → **STOP** (`stop_reason = sufficient`). |
| 8 | Stage 4 | Generator receives the two-snippet bank (~74 tokens) and answers **New York**. 1.0 EM. |

SAC-RAG stops after step 2 and answers *"The context does not identify…"* or, worse,
substitutes a wrong date. That single difference, repeated 600 times, is the paper.

Two more real traces, same shape:

- *"When is Karl, Prince of Leiningen's father's birthday?"* — SAC-RAG answers
  `13 February 1898` (that is Karl's own birthday). PandaRAG extracts the father's name
  (*Emich, 5th Prince of Leiningen*), searches `"Emich, 5th Prince of Leiningen
  birthday"`, and answers `18 January 1866`.
- *"What company is Zena Tsarfin's school a part of?"* — SAC-RAG answers `Brooklyn
  College` (the intermediate hop). PandaRAG bridges `"Brooklyn College university
  system"` and answers `City University of New York`.

---

# Part B — Every figure, what it means, and where PandaRAG lands

Each entry gives: what is plotted, which direction is better, the number that matters,
and the caveat. Figures are grouped so you can skip the ones you don't need.

## B.1 The legacy figures (`f1`–`f6`) — Study 1, not PandaRAG

These six predate the whole SAC-RAG/PandaRAG line. They describe the frozen four-pipeline
HotpotQA experiment (No-RAG, dense, hybrid, adaptive-K, 500 questions) where retrieval ran
over each question's ten distractor paragraphs — which is why Recall@10 is pinned at 1.0
and why Study 2 had to build a pooled corpus. **No PandaRAG number appears in them.**
They are kept because the adaptive-K pilot is the seed of the whole project.

| File | Plots | Better | Note |
|---|---|---|---|
| `f1_overall.svg` | EM, F1, relaxed accuracy for the four Study-1 pipelines | higher | dense RAG 0.51 EM beats adaptive-K 0.48 |
| `f2_cost_quality.svg` | EM vs mean cost per question, one bubble per pipeline | upper-left | adaptive-K sits left (cheaper) not higher |
| `f3_retrieval.svg` | document Recall@K for dense / BM25 / hybrid | higher | flat at 1.0 by K=5 → the degenerate-corpus problem |
| `f4_faithfulness.svg` | faithfulness vs hallucination, 1,500 answers | higher / lower | 0.85 for the best retrieval pipeline |
| `f5_adaptive_k.svg` | K=3 (n=371) vs K=5 (n=129) subsets | higher | K=3 and K=5 are statistically indistinguishable |
| `f6_error_taxonomy.svg` | error classes per pipeline, n=500 each | lower errors | retrieval failure dominates; no-RAG is almost all parametric error |

---

## B.2 Cross-system figures (Study 2)

### `fig1_overall_em_f1.svg` — Answer quality by system

**Plots:** pooled EM and F1 over all three datasets, n = 1,500 per bar. Horizontal bars,
so the full system names fit.
**Better:** longer bar.

| System | EM | F1 |
|---|---:|---:|
| No-RAG | 0.222 | 0.309 |
| Dense RAG (corpus) | 0.433 | 0.548 |
| Hybrid RAG (fusion depth 5) | 0.416 | 0.532 |
| Hybrid RAG (fusion depth 10) | 0.422 | 0.537 |
| Adaptive RAG (transferred) | 0.392 | 0.513 |
| Naive RAG (paper 10→5) | 0.433 | 0.548 |
| SAC-RAG Adaptive | 0.459 | 0.583 |
| Full SAC-RAG | 0.453 | 0.575 |
| PandaRAG (P6, blind) | 0.459 | 0.583 |
| **PandaRAG v2 (P7)** | **0.555** | **0.689** |

**How PandaRAG appears:** the top pair of bars in the figure, and the only system
above 0.65 F1. `PandaRAG` (the blind control) sits exactly level with SAC-RAG Adaptive —
the visual version of "this design achieved nothing".
**Caveat:** pooled numbers hide that the gain is concentrated on 2Wiki and MuSiQue.
See `fig2`.

---

### `fig2_per_dataset_em.svg` — Exact match by dataset

**Plots:** grouped EM bars, one group per dataset, one bar per system.
**Better:** taller.

| Dataset | SAC-RAG Adaptive | Full SAC-RAG | PandaRAG (P6) | **PandaRAG v2** |
|---|---:|---:|---:|---:|
| HotpotQA | 0.606 | 0.610 | 0.606 | **0.634** |
| 2WikiMultiHopQA | 0.536 | 0.510 | 0.534 | **0.636** |
| MuSiQue | 0.236 | 0.240 | 0.236 | **0.394** |

**How PandaRAG appears:** the rightmost bar of every group, and the tallest in every
group.
**The pattern is the evidence.** The gain is smallest on HotpotQA (where SAC-RAG already
covers 88% of questions) and largest on MuSiQue (2–4 hops, 72% bridge-gap questions). A
system that improved every dataset by the same amount would look like a tuning artifact;
improvement ordered by hop difficulty is what a bridge fix should produce. Note also
that Full SAC-RAG *falls* on 2Wiki (0.536 → 0.510) — compressing an already-incomplete
retrieval set removes the last distinguishing detail.

---

### `fig3_cost_quality_pareto.svg` — Cost vs answer quality

**Plots:** log-scale x = mean API cost per question (USD, replayed from the stored
records), y-value shown as an annotation = pooled F1. Sorted by F1.
**Better:** upper-left — high F1 at low cost.

| System | $/q (replay) | F1 |
|---|---:|---:|
| No-RAG | $0.000032 | 0.308 |
| Adaptive RAG (transferred) | $0.000128 | 0.512 |
| Hybrid RAG (depth 5) | $0.000194 | 0.532 |
| Hybrid RAG (depth 10) | $0.000156 | 0.537 |
| Dense / Naive RAG | $0.000203 | 0.548 |
| Full SAC-RAG | $0.000471 | 0.575 |
| **PandaRAG (P6, blind)** | **$0.000987** | **0.583** |
| SAC-RAG Adaptive | $0.000389 | 0.583 |
| **PandaRAG v2 (P7)** | **$0.000482** | **0.689** |

**How PandaRAG appears:** the top bar with F1 0.69, at roughly the same cost as Full
SAC-RAG and *half* the cost of the blind control.
**Read the two PandaRAG rows together — they are the whole story.** Same F1, and the new
design does it at 49% of the old design's cost. And the blind control (F1 0.583 at
$0.000987) versus SAC-RAG Adaptive (F1 0.583 at $0.000389): identical quality, 2.5× the
price.
**Caveat, and it matters:** these dollar figures are the *recorded* spend normalised
for cache replay. The provider charges 2× at peak hours, and the runs happened at
different clock times, so the ordering between two systems within ~20% of each other is
not trustworthy here. The paper and the README therefore use **uniform peak rates**
($0.30/1M in, $1.20/1M out): P4 $0.00050, P5 $0.00071, P6 $0.00147, P7 $0.00108 — a
2.16× multiple over P4, not the 1.24× this figure suggests. Trust the direction
(P7 is cheaper than P6, dearer than P5), not the digit.

---

### `fig4_input_tokens.svg` — Mean input tokens per question (HotpotQA)

**Plots:** total input tokens per question on HotpotQA only — every LLM call summed,
auxiliary work included.
**Better:** lower, *if* quality holds.

| System | tokens/q |
|---|---:|
| No-RAG | 104 |
| Adaptive RAG (transferred) | 502 |
| Hybrid / Dense RAG | ~724–737 |
| SAC-RAG Adaptive | 1,459 |
| Full SAC-RAG | 1,763 |
| **PandaRAG v2 (P7)** | **2,278** |
| PandaRAG (P6, blind) | 3,428 |

**How PandaRAG appears:** between Full SAC-RAG and the blind control — 34% cheaper than
the design it replaces, 29% dearer than single-shot compression.
**This is the figure that keeps the paper honest.** PandaRAG wins on *quality*, on
*retrieval completeness*, on *grounding*, and on *prompt size given to the generator* —
but it does **not** win on total tokens. Iteration costs tokens, and this chart shows it
without flinching. The honest reading: the loop buys +0.106 F1 for roughly two-thirds
more input than Full SAC-RAG, and 34% less input than the blind design that bought
nothing.

---

### `fig5_recall_at_k.svg` — Candidate Recall@K (fixed depth)

**Plots:** for each system, the fraction of gold documents found within the top K of its
own retrieved list, K ∈ {1, 3, 5, 8, 10}. Gaps where a system never retrieved that many
documents.
**Better:** higher, and flatter.

| System | R@1 | R@3 | R@5 | R@10 |
|---|---:|---:|---:|---:|
| Dense / Naive RAG | 0.402 | 0.656 | 0.716 | 0.771 |
| Hybrid, depth 10 | 0.395 | 0.630 | 0.705 | 0.775 |
| SAC-RAG Adaptive | 0.407 | 0.679 | 0.727 | 0.787 |
| Full SAC-RAG | 0.407 | 0.679 | 0.727 | 0.787 |
| PandaRAG (P6) | 0.407 | 0.679 | 0.727 | 0.787 |
| **PandaRAG v2 (P7)** | **0.407** | **0.679** | **0.727** | **0.789** |

**How PandaRAG appears:** the curves for P4, P5, P6 and P7 lie on top of each other.
That is not a bug and it is not a disappointment — **PandaRAG's Round 0 is SAC-RAG's
Round 0 by construction**, so its first-pass recall must be identical.
**Read it as a control, not a result.** This figure proves the comparison is fair: the
new system did not get better first-pass retrieval. Whatever it gains later comes from
the loop, which is why the loop has its own figure (`fig11`).

---

### `fig6_all_gold_at_k.svg` — All-gold coverage@K (fixed depth)

**Plots:** the stricter version of `fig5` — did the top-K contain *every* gold document,
binary per question. K ∈ {1, 3, 5, 8, 10}.
**Better:** higher.

| System | K=3 | K=5 | K=8 | K=10 |
|---|---:|---:|---:|---:|
| Dense RAG | 0.413 | 0.501 | — | — |
| Hybrid, depth 10 | 0.362 | 0.471 | 0.547 | 0.572 |
| SAC-RAG Adaptive | 0.445 | 0.507 | 0.571 | **0.588** |
| PandaRAG v2 (P7) | 0.445 | 0.507 | 0.571 | **0.588** |

**How PandaRAG appears:** identical to SAC-RAG again, for the same reason.
**The lesson this figure teaches:** the ceiling is real. Even with perfect reranking,
only 58.8% of questions have all their evidence inside a top-10 list. That is the number
that motivated going *beyond* fixed depth — and it is why `fig11` counts over every
round, not over one list. If you remember one caveat from this guide, make it this one:
**`fig5`/`fig6` cannot show PandaRAG's improvement; `fig11` can.**

---

### `fig9_faithfulness.svg` — Grounding: faithfulness and hallucination

**Plots:** two bars per system from a blind claim-level judge over 180 stratified
questions: fraction of checkable claims supported by the supplied context, and the
complement.
**Better:** faithfulness higher, hallucination lower.

| System | Faithfulness | Hallucination |
|---|---:|---:|
| Dense RAG (corpus) | 0.606 | 0.394 |
| Hybrid RAG | 0.577 | 0.423 |
| Adaptive RAG (transferred) | 0.582 | 0.418 |
| SAC-RAG Adaptive | 0.626 | 0.375 |
| Full SAC-RAG | 0.666 | 0.334 |
| PandaRAG (P6) | 0.626 | 0.375 |
| **PandaRAG v2 (P7)** | **0.742** | **0.258** |

**How PandaRAG appears:** the best pair in the figure — the tallest faithfulness bar and
the shortest hallucination bar, +11.6 points over SAC-RAG Adaptive and +7.6 over Full
SAC-RAG.
**The control inside the figure:** the blind control (P6) scores *exactly* the same as
SAC-RAG Adaptive, 0.626. It added a planner, an evaluator and a controller and changed
nothing about grounding, because it never changed what the generator read. P7 changes
what the generator reads, and the bar moves. Same corpus, same model, same prompt.
**Caveat:** the judge is an LLM under a frozen protocol with 0 parse failures, but it
has no human-labelled validation set. It is consistent, not necessarily correct.

---

## B.3 Figures specific to the blind control (`fig7`, `fig8`, `fig10`)

These document **P6**, the design that failed. They are kept because the failure is part
of the argument: they show exactly *where* the old loop stopped paying.

### `fig7_pandarag_coverage.svg` — Coverage before and after recovery rounds

**Plots:** per dataset, requirement coverage at the start of the loop, at the end, and
the fraction of questions where every requirement ended up covered.
**Better:** higher, and — more importantly — **final should exceed initial**.

| Dataset | initial coverage | final coverage | all requirements covered |
|---|---:|---:|---:|
| HotpotQA | 0.763 | 0.766 | 0.582 |
| 2Wiki | 0.669 | 0.669 | 0.414 |
| MuSiQue | 0.479 | 0.486 | 0.220 |

**What it shows:** the gap between the first pair of bars is nearly invisible — the
recovery rounds moved coverage by 0.3, 0.0 and 0.7 points respectively. This is the
picture of a loop that runs and does not work: 41–78% of questions triggered targeted
retrieval, and a round converted an uncovered requirement into a covered one in
1.0% / 0.0% / 0.8% of rounds.
**Why:** the recovery query was the *original question again*. Coverage cannot improve
when the second search asks what the first search already asked.
**PandaRAG's replacement for this figure** is `fig11`, which counts gold documents
recovered rather than evaluator verdicts changed — a stronger, label-based measure.

---

### `fig8_retrieval_rounds.svg` — Rounds per question (blind control)

**Plots:** share of questions reaching 1, 2 or 3 retrieval rounds.
**Better:** not a quality axis — it shows *spend distribution*.

| Dataset | 1 round | 2 rounds | 3 rounds |
|---|---:|---:|---:|
| HotpotQA | 59.4% | 40.6% | 0% |
| 2Wiki | 41.4% | 58.6% | 0% |
| MuSiQue | 21.6% | 78.2% | 0.2% |

**What it shows:** the control *did* spend the extra retrieval — 40–78% of questions got
a second round — and coverage still did not move (`fig7`). Effort without direction.
**Contrast with `fig12`:** PandaRAG reaches the same datasets with a *lower* hop count
(0.27 / 0.59 hops per question versus P6's 0.41 / 0.59 extra rounds), and converts them.

---

### `fig10_ablations.svg` — Ablation ladder for the blind control (A0–A5)

**Plots:** EM and F1 for six cumulative configurations on a fixed stratified sample
(n = 300, 100 per dataset, seed 42), starting from SAC-RAG Adaptive.
**Better:** taller.

| Variant | Configuration | EM | F1 |
|---|---|---:|---:|
| A0 | SAC-RAG Adaptive | 0.430 | 0.563 |
| A1 | + evidence planner | 0.433 | 0.570 |
| A2 | + evidence evaluator | 0.433 | 0.570 |
| A3 | + gap controller | 0.433 | 0.570 |
| A4 | + evidence-preserving context | 0.433 | 0.570 |
| A5 | + compression | 0.433 | 0.562 |

**What it shows:** the ladder is **flat** — +0.006 F1 for the entire component stack, at
2.60× the cost. A3 and A4 are *identical* because the context builder only saw the same
ten documents the evaluator had already read (299/300 byte-identical prompts).
**Why this figure is in the repository:** a flat ablation is a gift. It says the design
was wrong in one specific way — paying for judgements that cannot change any action —
and that is precisely what PandaRAG removes. `fig13` is the ladder after the redesign.

---

## B.4 The PandaRAG figures (`fig11`–`fig14`)

These four are where the proposed system's evidence lives.

### `fig11_pandarag_v2_bridge_recovery.svg` — Full evidence completeness

**Plots:** `all-gold@stop` — did the system fetch **every** gold document, counting all
rounds — per dataset, for SAC-RAG, Full SAC-RAG, the blind control and PandaRAG.
**Better:** taller. This is the figure that proves the mechanism.

| Dataset | SAC-RAG | Full SAC-RAG | PandaRAG (P6) | **PandaRAG v2** |
|---|---:|---:|---:|---:|
| HotpotQA | 0.880 | 0.880 | 0.888 | **0.972** |
| 2WikiMultiHopQA | 0.638 | 0.638 | 0.662 | **0.980** |
| MuSiQue | 0.244 | 0.244 | 0.266 | **0.644** |
| **Pooled** | 0.587 | 0.587 | 0.605 | **0.865** |

**How PandaRAG appears:** the third bar in every group, and the only one that clears
0.9 on two of three datasets. On 2Wiki it reaches **0.980** — 98% of questions now have
their complete evidence set, against 63.8% before.
**The direct test, stated as a ratio:** of the 600 questions that were one hop short
under SAC-RAG, PandaRAG completed **415 (69.2%)** — 76.3% HotpotQA, **94.5% 2Wiki**,
55.3% MuSiQue.
**Why MuSiQue stops at 55.3%:** the frozen 2-hop budget. 44.4% of MuSiQue questions
exhaust it, and a 3rd hop is untested future work. Reported, not hidden.
**Read this against `fig6`:** fixed-depth all-gold@10 is 0.588 for both systems. The
difference between 0.588 and 0.865 is entirely what the loop adds.

---

### `fig12_pandarag_v2_hops.svg` — Adaptive bridge-hop allocation

**Plots:** stacked share of questions by how many bridge hops PandaRAG used — 0, 1 or 2.
**Better:** not a quality axis. It shows the system *adapting*.

| Dataset | 0 hops | 1 hop | 2 hops | mean hops/q |
|---|---:|---:|---:|---:|
| HotpotQA | 80.0% | 13.2% | 6.8% | 0.27 |
| 2WikiMultiHopQA | 52.8% | 35.0% | 12.2% | 0.59 |
| MuSiQue | 21.4% | 34.2% | 44.4% | 1.23 |

**How PandaRAG appears:** the shape of the three stacks. HotpotQA (2-hop) is 80%
resolved with no extra hop at all; MuSiQue (2–4 hop) spends two hops on 44.4% of
questions.
**Why this is the adaptivity claim, measured:** 2,845.8 mean input tokens pooled is not
a flat per-dataset constant — it is 2,278 on HotpotQA and 3,542 on MuSiQue, because the
budget follows the question. No dataset-specific switch exists in the code.
**The cost story in one line:** the loop is cheap where it can be, and expensive only
where the question genuinely needs it.

---

### `fig13_pandarag_v2_ablations.svg` — The ladder after the redesign

**Plots:** EM and F1 for six configurations on the *same* fixed stratified sample as
`fig10` (n = 300, seed 42, identical question ids), with the old design and the new
variants side by side.
**Better:** taller.

| Variant | Configuration | EM | F1 | ΔF1 vs A0 | prompt tokens |
|---|---|---:|---:|---|---:|
| A0 | SAC-RAG Adaptive | 0.430 | 0.563 | — | 1,560 |
| A4 | PandaRAG (P6, blind) | 0.433 | 0.570 | +0.006 (p = 1.0) | 1,539 |
| B1 | EVB compression only, 0 hops | 0.440 | 0.573 | +0.010 (p = .66) | 72.8 |
| B2 | EVB + 1 bridge hop | 0.530 | 0.678 | +0.115 (p = 5e-6) | 82.6 |
| **B3** | **PandaRAG v2 full (2 hops)** | **0.533** | **0.679** | **+0.116 (p = 3e-6)** | **88.4** |
| B4 | bridge hops + raw context | 0.537 | 0.689 | +0.125 (p = 4e-7) | 1,526 |

**How to read the three steps:**

1. **A0 → A4:** the old design, +0.006, p = 1.0. Nothing.
2. **A4 → B1 → B2:** the redesign. Compression alone is worth +0.010; **the bridge hop
   is worth +0.105**, the single largest step in the ladder.
3. **B3 vs B4:** compressed context (88.4 tokens) reaches 0.679 F1 against 0.689 for raw
   passages (1,526 tokens). **98.7% of the accuracy at 5.8% of the prompt length.**

**The comparison that settles the argument is B2 against A4.** Both spend one extra
retrieval. A4 re-runs the original query and gains 0.006. B2 names the bridge entity and
gains 0.115 — twenty times more, from the same budget. That is why the design changed,
and it is visible in a single pair of rows.

---

### `fig14_quality_gen_tokens_pareto.svg` — Quality vs generator prompt size

**Plots:** x = mean generator context tokens per query (lower is better),
y = pooled F1 (higher is better). Upper-left is optimal.
**Better:** up and to the left.

| System | prompt tokens | pooled F1 |
|---|---:|---:|
| SAC-RAG Adaptive | 1,575.5 | 0.583 |
| PandaRAG (P6, blind) | 1,546.2 | 0.583 |
| Hybrid / Dense RAG | ~723–738 | 0.532–0.548 |
| Adaptive RAG (transferred) | 484.2 | 0.513 |
| Full SAC-RAG | 94.2 | 0.575 |
| **PandaRAG v2 (P7)** | **84.5** | **0.689** |

**How PandaRAG appears:** alone in the top-left corner. **Highest F1 of any system, and
the smallest prompt of any retrieval system** — smaller even than Full SAC-RAG's already
aggressive compression, which is the part that surprises people: the accurate system is
also the terse one.
**Why both can be true at once:** PandaRAG compresses *after* the hops are complete, so
every token in the bank is evidence the question needs. Full SAC-RAG compresses *before*
it knows what is missing, which is why it occasionally compresses away the one detail
that disambiguated the answer (the Bellingham Review case).
**The form of the claim:** this is a Pareto plot, so the honest statement is
"dominates", not "best on one axis" — no other system reaches this F1 at any prompt
size.
**Caveat:** this axis is generator prompt only. It excludes the auxiliary EVB calls.
Total-token reality is `fig4`: PandaRAG uses *more* total tokens than Full SAC-RAG.

---

# Part C — Quick reference

| Figure | Axis that improves | PandaRAG (P7) | Best competitor | Where P7 wins? |
|---|---|---|---|---|
| `fig1_overall_em_f1` | EM / F1 ↑ | 0.555 / 0.689 | 0.459 / 0.583 (P4, P6) | yes, both |
| `fig2_per_dataset_em` | EM ↑ | .634 / .636 / .394 | .610 / .536 / .240 | yes, all three |
| `fig3_cost_quality_pareto` | F1 ↑, $ ↓ | 0.689 @ $0.00048 | 0.583 @ $0.00039 | quality yes, cost no |
| `fig4_input_tokens` | tokens ↓ | 2,278 | 1,763 (P5) | no — costs more |
| `fig5_recall_at_k` | R@K ↑ | ≈ P4 (0.787 → 0.789 @10) | tie by construction | n/a (control) |
| `fig6_all_gold_at_k` | all-gold@K ↑ | = P4 (0.588 @10) | tie by construction | n/a (control) |
| `fig7_pandarag_coverage` | coverage ↑ | n/a (P6 only) | P6: 0.766 / 0.669 / 0.486 | n/a |
| `fig8_retrieval_rounds` | spend distribution | n/a (P6 only) | 40–78% took 2 rounds | n/a |
| `fig9_faithfulness` | faithfulness ↑, halluc. ↓ | 0.742 / 0.258 | 0.666 / 0.334 (P5) | yes, both |
| `fig10_ablations` | EM / F1 ↑ | n/a (P6 only) | A0→A5 flat (+0.006) | n/a |
| `fig11_bridge_recovery` | all-gold@stop ↑ | 0.865 pooled | 0.605 (P6) | yes, decisively |
| `fig12_hops` | adaptivity | 0.27 / 0.59 / 1.23 hops | n/a | n/a |
| `fig13_ablations_v2` | EM / F1 ↑ | 0.533 / 0.679 | 0.430 / 0.563 (A0) | yes |
| `fig14_pareto` | F1 ↑, prompt ↓ | 0.689 @ 84.5 tok | 0.575 @ 94.2 (P5) | yes, dominates |

The four figures where PandaRAG does **not** dominate are stated as such:
`fig4` (more total tokens), `fig3` (not the cheapest), and `fig5`/`fig6` (identical by
construction — they are the fairness control).

---

# Part D — What the figures do not show

1. **Absolute recall is not comparable to the base paper.** The corpus is a pooled pool
   of 3,246–7,192 passages per dataset, not open-domain Wikipedia. Every comparison here
   is internal and controlled; none of it is a claim about Recall@10 on Wikipedia.
2. **The cost axes disagree, on purpose.** `fig3` uses replayed recorded spend (sensitive
   to peak/off-peak timing); the paper and README use uniform peak rates. Where they
   disagree, the uniform figure is the defensible one.
3. **`fig5`/`fig6` are flatlines for P4–P7.** That is the control, not a null result.
   The improvement lives in `fig11`.
4. **MuSiQue is capped.** 44.4% of its questions exhaust the frozen 2-hop budget, so
   0.644 `all-gold@stop` is a budget limit, not a corpus limit.
5. **n = 300 for every ablation** (`fig10`, `fig13`). Ablations never enter the
   full-sample numbers in `fig1`–`fig14`.
6. **One model, one language.** All figures come from DeepSeek-Flash at temperature 0 on
   English benchmarks.

---

## Rebuilding these figures

```bash
python -m src.analysis.figures          # writes every file in docs/figures/
python3 paper/make_paper_figures.py     # writes the paper-resolution set in paper/figures/
```

Both read only from `results/`, so a figure cannot disagree with the tables.
