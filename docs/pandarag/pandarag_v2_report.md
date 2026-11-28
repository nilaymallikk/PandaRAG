# PandaRAG v2: Bridge-Aware Evidence Compression and Iterative Gap Closure for Multi-Hop RAG

*Generated from frozen experimental artifacts in `results/` (`schema_version: 2`). Every number below is computed directly from stored JSONL records on identical question IDs.*

---

## Abstract

Retrieval-Augmented Generation (RAG) frameworks such as SAC-RAG improve over uniform retrieval by routing queries by semantic type (`Fact`, `Definition`, `Reasoning`) and applying LLM context compression. However, across three multi-hop QA benchmarks—HotpotQA, 2WikiMultiHopQA, and MuSiQue (500 questions each, 1,500 total)—we uncover a structural **Bridge Gap**: SAC-RAG's surface semantic classifier assigns 72%–90% of multi-hop questions to `Fact` and executes single-shot retrieval once. Consequently, **40.0% of all questions (600/1,500)** retrieve Hop-1 in top-10 while missing Hop-2+, causing Exact Match (EM) to collapse from 0.759 to 0.144 on 2WikiMultiHopQA and from 0.492 to 0.158 on MuSiQue.

We first show why naive requirement-level gap control (**PandaRAG v1**, `P6`) fails: separate planning, full-passage evaluation, blind re-retrieval without bridge-entity extraction, and uncompressed generation tie SAC-RAG Adaptive (`P4`) at pooled F1 `0.583` while costing `2.94×` more (`$0.00147` vs `$0.00050`/q at peak rates). We then propose **PandaRAG v2 (`P7`)**, which fuses grounded extractive compression, multi-hop sufficiency verification, and **bridge-entity-conditioned query formulation** into a single structured **Extract-Verify-Bridge (EVB)** step per round, driving local hybrid (BM25 + Dense + BGE cross-encoder) hop retrieval only when a bridge hop is missing and generating from the accumulated compressed Evidence Bank.

Across 1,500 paired questions under identical corpus, retriever, reranker, and LLM settings (`deepseek-flash`, temperature 0), **PandaRAG v2 (`P7`)** achieves:
- **Pooled EM `0.555` / F1 `0.689`** vs `0.459 / 0.583` for SAC-RAG Adaptive (`P4`, **+9.6 EM / +10.6 F1**, McNemar $p = 8.0 \times 10^{-21}$) and `0.453 / 0.575` for Full SAC-RAG (`P5`, **+10.1 EM / +11.5 F1**, $p = 4.8 \times 10^{-29}$).
- **Largest gains on multi-hop bridge benchmarks:** **+10.0 EM / +11.3 F1** on 2WikiMultiHopQA (`0.636 / 0.734`) and **+15.8 EM / +16.4 F1** on MuSiQue (`0.394 / 0.535`), while also beating both SAC-RAG variants on HotpotQA (`0.634 / 0.799`, **+2.8 EM / +4.2 F1** vs `P4`).
- **76.3% / 94.5% / 55.3% full bridge-gap closure**, lifting pooled `all-gold@stop` from `0.587` (`P4`/`P5`) to **`0.865`** and `all-gold@ctx` from `0.551` (`P5`) to **`0.780`**.
- **94.6% generator context reduction vs `P4`** (`84.5` vs `1,575.5` context tokens/q; even smaller than Full SAC-RAG `P5`'s `94.2` tokens/q) while cutting total normalized peak cost **26.5% below PandaRAG v1** (`$0.00108` vs `$0.00147`/q).
- **Highest grounding across all systems:** Faithfulness **`0.742`** vs `0.666` (`P5`) and `0.626` (`P4`), reducing hallucination from `0.375` (`P4`) / `0.334` (`P5`) to **`0.258`**.

---

## 1. System Matrix and Experimental Protocol

All Scope-B systems run on identical frozen splits (500 questions each from HotpotQA validation, 2WikiMultiHopQA dev, MuSiQue validation; SHA-256 verified in `data/dataset_manifest.json`), identical pooled candidate corpora (`4,928` / `3,246` / `7,192` content-deduplicated passages), identical local retrieval (`BAAI/bge-small-en-v1.5` + FAISS + `rank_bm25` + `BAAI/bge-reranker-base`), identical frozen semantic-type labels, and the single frozen answer generator (`src/pipelines/shared/generator.py`, `generation/1.1`, `deepseek-flash`, `temperature=0`, `insufficiency_note=False`).

- **Freeze record:** `configs/pandarag_v2.json` (`SHA-256: 901e731171df3753322f7365bf856a8311d0af8ef075ad808de092662d0ed351`), EVB prompt `pandarag-evb/1.0`, validated via a 30×3 engineering pilot (`results/pandarag_v2/pilot/`, 0 errors, 0 fallbacks) before running the full 500×3 evaluation.
- **Zero gold leakage:** Gold answers, gold document IDs, and hop counts never reach retrieval, EVB, or controller code (enforced by unit test `test_pipeline_never_leaks_gold_into_any_prompt`).
- **Terminological note:** Following `docs/pandarag/sac_rag_reproduction_protocol.md`, our SAC-RAG implementation (`P4`/`P5`) is a best-effort architectural reimplementation over pooled candidate corpora (not open-domain Wikipedia); all comparisons are strictly controlled internally within this harness.

---

## 2. Main Results: Answer Quality (Full 500×3 Evaluation)

| System | HotpotQA EM / F1 | 2Wiki EM / F1 | MuSiQue EM / F1 | **Pooled EM (n=1500)** | **Pooled F1 (n=1500)** |
|---|---:|---:|---:|---:|---:|
| `P0` No-RAG | 0.334 / 0.456 | 0.252 / 0.312 | 0.080 / 0.158 | 0.222 | 0.309 |
| `P1c` Dense RAG (corpus, K=5) | 0.574 / 0.726 | 0.510 / 0.588 | 0.214 / 0.330 | 0.433 | 0.548 |
| `P2c10` Hybrid RAG (depth 10→5) | 0.558 / 0.713 | 0.490 / 0.559 | 0.218 / 0.341 | 0.422 | 0.537 |
| `P3c` Adaptive RAG (transferred) | 0.536 / 0.691 | 0.440 / 0.521 | 0.200 / 0.326 | 0.392 | 0.513 |
| `P1n` Naive RAG (paper 10→5) | 0.574 / 0.726 | 0.510 / 0.588 | 0.214 / 0.330 | 0.433 | 0.548 |
| `P4` SAC-RAG Adaptive | 0.606 / 0.756 | 0.536 / 0.620 | 0.236 / 0.372 | 0.459 | 0.583 |
| `P5` Full SAC-RAG | 0.610 / 0.764 | 0.510 / 0.585 | 0.240 / 0.375 | 0.453 | 0.575 |
| `P6` PandaRAG v1 (blind control) | 0.606 / 0.759 | 0.534 / 0.618 | 0.236 / 0.370 | 0.459 | 0.583 |
| **`P7` PandaRAG v2 (EVB, ours)** | **0.634 / 0.799** | **0.636 / 0.734** | **0.394 / 0.535** | **0.555** | **0.689** |

![Overall EM and F1](../figures/fig1_overall_em_f1.svg)
![Exact Match by Dataset](../figures/fig2_per_dataset_em.svg)

---

## 3. Retrieval Completeness: Closing the 40% Bridge Gap

Because Round 0 of `P7` is identical to `P4`/`P5`, `Recall@10` stays at exact parity (`0.789` pooled). The decisive multi-hop quantities are **`R@stop`**, **`all-gold@stop`** (every gold document retrieved), and **`R@ctx` / `all-gold@ctx`** (gold documents retained inside the compressed context sent to the generator):

| System | HotpotQA `all-gold@stop` / `@ctx` | 2Wiki `all-gold@stop` / `@ctx` | MuSiQue `all-gold@stop` / `@ctx` | **Pooled `R@stop` / `all-gold@stop`** | **Pooled `R@ctx` / `all-gold@ctx`** |
|---|---:|---:|---:|---:|---:|
| `P1c` Dense RAG | 0.788 / 0.788 | 0.574 / 0.574 | 0.142 / 0.142 | 0.716 / 0.501 | 0.716 / 0.501 |
| `P2c10` Hybrid RAG | 0.858 / 0.720 | 0.626 / 0.544 | 0.232 / 0.148 | 0.775 / 0.572 | 0.705 / 0.471 |
| `P4` SAC-RAG Adaptive | 0.880 / 0.880 | 0.638 / 0.638 | 0.244 / 0.244 | 0.787 / 0.587 | 0.787 / 0.587 |
| `P5` Full SAC-RAG | 0.880 / 0.832 | 0.638 / 0.626 | 0.244 / 0.196 | 0.787 / 0.587 | 0.760 / 0.551 |
| `P6` PandaRAG v1 | 0.888 / 0.882 | 0.662 / 0.638 | 0.266 / 0.242 | 0.801 / 0.605 | 0.788 / 0.587 |
| **`P7` PandaRAG v2** | **0.972 / 0.886** | **0.980 / 0.962** | **0.644 / 0.492** | **0.940 / 0.865** | **0.885 / 0.780** |

### Adaptive Bridge-Hop Behaviour (`P7`)

| Dataset | Mean hops | 0 hops | 1 hop | 2 hops | EVB / Ctx fallbacks | Round-0 Bridge Gap cases | **Fully closed to `all-gold`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| HotpotQA | 0.268 | 400 (80.0%) | 66 (13.2%) | 34 (6.8%) | 0 / 0 | 59 | **45 / 59 (76.3%)** |
| 2WikiMultiHopQA | 0.594 | 264 (52.8%) | 175 (35.0%) | 61 (12.2%) | 0 / 0 | 181 | **171 / 181 (94.5%)** |
| MuSiQue | 1.230 | 107 (21.4%) | 171 (34.2%) | 222 (44.4%) | 0 / 0 | 360 | **199 / 360 (55.3%)** |

`P7` naturally allocates compute by true multi-hop difficulty: 80% of HotpotQA questions stop after Round 0 with zero extra hops, whereas 78.6% of MuSiQue questions trigger 1–2 bridge hops.

![Full Evidence Completeness (Bridge Recovery)](../figures/fig11_pandarag_v2_bridge_recovery.svg)
![PandaRAG v2 Adaptive Bridge Hops](../figures/fig12_pandarag_v2_hops.svg)

---

## 4. Efficiency, Compression, and Honest Cost Accounting (Pooled, n=1,500)

To remove peak vs. off-peak wall-clock billing artifacts across runs executed at different UTC hours, we report both **headline generation-only tokens** (matching SAC-RAG's efficiency metric) and **full auxiliary + generation totals** normalized to uniform DeepSeek-Flash peak pricing (`$0.30/1M input`, `$1.20/1M output`):

| System | Ctx tok/q (est.) | Gen in tok/q (headline) | Total in tok/q (aux+gen) | Total out tok/q | Mean LLM calls | Norm. Peak $/q | Raw recorded $/q |
|---|---:|---:|---:|---:|---:|---:|---:|
| `P0` No-RAG | 4.0 | 103.0 | 103.0 | 7.3 | 1.00 | $0.00004 | $0.00003 |
| `P1c` Dense RAG | 738.3 | 802.3 | 802.3 | 6.7 | 1.00 | $0.00025 | $0.00020 |
| `P2c10` Hybrid RAG | 722.7 | 781.9 | 781.9 | 6.9 | 1.00 | $0.00024 | $0.00016 |
| `P4` SAC-RAG Adaptive | 1,575.5 | 1,585.7 | 1,606.7 | 11.5 | 1.15 | $0.00050 | $0.00039 |
| `P5` Full SAC-RAG | 94.2 | 194.9 | 1,839.2 | 130.2 | 2.19 | $0.00071 | $0.00047 |
| `P6` PandaRAG v1 | 1,546.2 | 1,558.6 | 3,692.8 | 301.4 | 2.82 | $0.00147 | $0.00099 |
| **`P7` PandaRAG v2** | **84.5** | **197.6** | **2,845.8** | **188.9** | **2.86** | **$0.00108** | **$0.00048** |

- **Generator context compression:** `P7` cuts generator context by **94.6% vs `P4`** (`84.5` vs `1,575.5` tokens/q) and uses **10.3% fewer context tokens than Full SAC-RAG `P5`** (`84.5` vs `94.2`).
- **Total cost:** `P7` is **26.5% cheaper than PandaRAG v1 (`P6`)** at identical peak rates (`$0.00108` vs `$0.00147`/q) while delivering **+10.7 F1**. Relative to `P5` (`$0.00071`/q), `P7` spends +$0.00037/q (+52% total, mostly on MuSiQue's 1.23 bridge hops) in exchange for **+10.1 EM / +11.5 F1 pooled** and **+15.4 EM / +16.0 F1 on MuSiQue**.

![Quality-Efficiency Pareto (F1 vs Generator Context Tokens)](../figures/fig14_quality_gen_tokens_pareto.svg)
![Cost and Answer Quality Pareto](../figures/fig3_cost_quality_pareto.svg)

---

## 5. Paired Statistical Significance (Identical Question IDs)

Paired bootstrap 95% CIs (2,000 resamples, seed 42), exact two-sided McNemar tests on EM, and Holm-Bonferroni family-wise adjustment across all `P7` comparisons:

| Comparison | Dataset | n | ΔF1 [95% CI] | ΔEM | McNemar $p$ | Holm-adj. $p$ | Verdict |
|---|---|---:|---|---:|---:|---:|---|
| **`P7` vs `P4`** | HotpotQA | 500 | **+0.0424** [+0.0224, +0.0631] | +0.0280 | 0.0385 | 0.0869 | Better (F1 CI > 0) |
| **`P7` vs `P4`** | 2Wiki | 500 | **+0.1132** [+0.0810, +0.1495] | +0.1000 | $2.26 \times 10^{-7}$ | $1.13 \times 10^{-6}$ | **Strongly better** |
| **`P7` vs `P4`** | MuSiQue | 500 | **+0.1635** [+0.1289, +0.1997] | +0.1580 | $7.52 \times 10^{-15}$ | $9.02 \times 10^{-14}$ | **Strongly better** |
| **`P7` vs `P4`** | **Pooled** | **1500** | **+0.1064** [+0.0875, +0.1242] | **+0.0953** | **$7.98 \times 10^{-21}$** | **$1.28 \times 10^{-19}$** | **Strongly better** |
| **`P7` vs `P5`** | HotpotQA | 500 | **+0.0350** [+0.0176, +0.0533] | +0.0240 | 0.0290 | 0.0869 | Better (F1 CI > 0) |
| **`P7` vs `P5`** | 2Wiki | 500 | **+0.1486** [+0.1201, +0.1796] | +0.1260 | $3.52 \times 10^{-14}$ | $3.52 \times 10^{-13}$ | **Strongly better** |
| **`P7` vs `P5`** | MuSiQue | 500 | **+0.1601** [+0.1244, +0.1951] | +0.1540 | $1.08 \times 10^{-15}$ | $1.52 \times 10^{-14}$ | **Strongly better** |
| **`P7` vs `P5`** | **Pooled** | **1500** | **+0.1146** [+0.0979, +0.1308] | **+0.1013** | **$4.79 \times 10^{-29}$** | **$9.11 \times 10^{-28}$** | **Strongly better** |
| **`P7` vs `P6`** | **Pooled** | **1500** | **+0.1066** [+0.0879, +0.1241] | **+0.0960** | **$3.30 \times 10^{-21}$** | **$5.61 \times 10^{-20}$** | **Strongly better** |
| **`P7` vs `P1c`** | **Pooled** | **1500** | **+0.1412** [+0.1197, +0.1612] | **+0.1220** | **$2.72 \times 10^{-28}$** | **$4.89 \times 10^{-27}$** | **Strongly better** |
| **`P7` vs `P2c10`** | **Pooled** | **1500** | **+0.1517** [+0.1312, +0.1721] | **+0.1327** | **$3.04 \times 10^{-34}$** | **$6.08 \times 10^{-33}$** | **Strongly better** |

---

## 6. Per-Question-Type Breakdown (SAC-RAG Table 5 Parity)

| Dataset | Semantic Type | n | `P4` EM / F1 (ctx) | `P5` EM / F1 (ctx) | **`P7` EM / F1 (ctx)** |
|---|---|---:|---:|---:|---:|
| HotpotQA | Fact | 423 | 0.589 / 0.750 (1462) | 0.589 / 0.751 (97) | **0.615 / 0.790 (77)** |
| HotpotQA | Definition | 23 | 0.565 / 0.718 (1191) | 0.609 / 0.761 (96) | **0.609 / 0.772 (72)** |
| HotpotQA | Reasoning | 54 | 0.759 / 0.825 (1323) | 0.778 / 0.861 (86) | **0.796 / 0.880 (67)** |
| 2Wiki | Fact | 358 | 0.366 / 0.481 (1654) | 0.330 / 0.433 (70) | **0.508 / 0.644 (70)** |
| 2Wiki | Reasoning | 142 | **0.965 / 0.971** (1851) | 0.965 / 0.968 (63) | 0.958 / 0.960 (49) |
| MuSiQue | Fact | 452 | 0.248 / 0.381 (1575) | 0.257 / 0.390 (110) | **0.414 / 0.552 (107)** |
| MuSiQue | Definition | 14 | 0.286 / 0.330 (1412) | 0.286 / 0.369 (153) | **0.500 / 0.615 (126)** |
| MuSiQue | Reasoning | 34 | 0.059 / 0.257 (1747) | 0.000 / 0.172 (218) | **0.088 / 0.276 (191)** |

This directly validates our diagnosis: the largest accuracy gains occur on the `Fact`-classified multi-hop questions (`2Wiki Fact`: **+17.8 EM / +21.1 F1** over `P5`; `MuSiQue Fact`: **+15.7 EM / +16.2 F1** over `P5`) where SAC-RAG's surface routing trapped multi-hop queries in single-shot retrieval.

---

## 7. Ablation Study (Stratified Sample, n=300, Seed 42)

Evaluated on the exact same 300 stratified questions (`100` per dataset) as `results/ablations/A0..A5`:

| Variant | Description | n | EM | F1 | ΔF1 vs `A0` [95% CI] | McNemar $p$ | Mean hops | Ctx tok/q | Total in tok |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `A0` | SAC-RAG Adaptive (baseline) | 300 | 0.430 | 0.563 | – | – | 0.00 | 1,560 | 1,590.3 |
| `A4` | PandaRAG v1 (planner+eval+blind retry) | 300 | 0.433 | 0.570 | +0.006 [-0.000, +0.015] | 1.000 | 0.60 | 1,539 | 3,710.9 |
| `B1` | EVB compression only (0 hops) | 300 | 0.440 | 0.573 | +0.010 [-0.018, +0.039] | 0.664 | 0.00 | **72.8** | 2,016.8 |
| `B2` | EVB + 1 bridge hop | 300 | 0.530 | 0.678 | **+0.115** [+0.076, +0.155] | $5.30 \times 10^{-6}$ | 0.47 | **82.6** | 2,578.1 |
| **`B3`** | **PandaRAG v2 (EVB + 2 hops, full)** | **300** | **0.533** | **0.679** | **+0.116** [+0.076, +0.158] | **$3.12 \times 10^{-6}$** | **0.69** | **88.4** | **2,847.0** |
| `B4` | Bridge hops + raw uncompressed ctx | 300 | 0.537 | 0.689 | **+0.125** [+0.088, +0.165] | $4.43 \times 10^{-7}$ | 0.69 | 1,525.7 | 4,217.5 |

Key ablation insights:
1. **`B1` vs `A0`:** Unified EVB compression alone slightly improves over SAC-RAG Adaptive (`+0.010 F1`) while compressing context by **95.4%** (`72.8` tok).
2. **`B2`/`B3` vs `B1` and `A4`:** Bridge-entity-conditioned hop retrieval delivers **+0.105 F1** ($p < 10^{-5}$), whereas PandaRAG v1's blind retry (`A4`) yielded `+0.006 F1` ($p = 1.0$).
3. **`B3` vs `B4`:** Generating from the compressed Evidence Bank retains **98.7% of raw-context F1** (`0.679` vs `0.689`) while cutting generator context by **94.2%** (`88.4` vs `1,525.7` tok) and total input tokens by **32.2%**.

![PandaRAG v2 Ablations](../figures/fig13_pandarag_v2_ablations.svg)

---

## 8. Grounding & Faithfulness (`faithfulness-judge/1.0`, n=180 Stratified)

Judged blindly from `(question, exact generator context, prediction)` with 0 parse failures across all 1,440 judgments:

| System | Judged / Scored | Faithfulness | Hallucination | Fully Grounded | Unsupported Rate | Contradicted Rate |
|---|---:|---:|---:|---:|---:|---:|
| `P1c` Dense RAG | 180 / 167 | 0.606 | 0.394 | 0.569 | 0.358 | 0.036 |
| `P2c` Hybrid RAG | 180 / 169 | 0.577 | 0.423 | 0.539 | 0.396 | 0.027 |
| `P3c` Adaptive RAG | 180 / 168 | 0.582 | 0.418 | 0.542 | 0.406 | 0.012 |
| `P4` SAC-RAG Adaptive | 180 / 172 | 0.626 | 0.375 | 0.593 | 0.354 | 0.020 |
| `P5` Full SAC-RAG | 180 / 172 | 0.666 | 0.334 | 0.640 | 0.308 | 0.026 |
| `P6` PandaRAG v1 | 180 / 172 | 0.626 | 0.375 | 0.593 | 0.354 | 0.020 |
| **`P7` PandaRAG v2** | **180 / 174** | **0.742** | **0.258** | **0.718** | **0.244** | **0.014** |

Because `P7` both *retrieves* the missing bridge evidence (eliminating parametric guessing) and *filters* distractor noise via verbatim snippet extraction, it lifts faithfulness by **+11.6 points over `P4`** and **+7.6 points over `P5`**.

![Grounding: Faithfulness and Hallucination](../figures/fig9_faithfulness.svg)

---

## 9. Worked Bridge-Recovery Examples

- **HotpotQA (`5a75377c55429929fddd8514`, Fact):** *"Which Australian professional women's basketball team has an American playing in it?"*
  - `P4`/`P5`: failed (abstained—missing roster doc).
  - **`P7`**: 1 bridge hop (`"Adelaide Lightning American player roster"`) → `292` ctx tokens → **`Adelaide Lightning`** (EM=1.0).
- **2Wiki (`0051fad20bde11eba7f7acde48001122`, Fact):** *"When is Karl, Prince Of Leiningen's father's birthday?"*
  - `P4`/`P5`: answered `13 February 1898` (Karl's own birthday; father's doc missing).
  - **`P7`**: extracted father *Emich, 5th Prince of Leiningen*, bridged `"Emich, 5th Prince of Leiningen birthday"` → `74` ctx tokens → **`18 January 1866`** (EM=1.0).
- **MuSiQue (`2hop__122651_141338`, Fact):** *"What company is Zena Tsarfin's school a part of?"*
  - `P4`/`P5`: answered `Brooklyn College` (intermediate hop-1 entity).
  - **`P7`**: bridged `"Brooklyn College university system"` → `64` ctx tokens → **`City University of New York`** (EM=1.0).

---

## 10. Figures Directory (`docs/figures/`)

All 14 publication SVGs are generated deterministically by `python -m src.analysis.figures`:
- `docs/figures/fig1_overall_em_f1.svg` — Pooled EM and F1 across `P0`–`P7`
- `docs/figures/fig2_per_dataset_em.svg` — Per-dataset Exact Match (`HotpotQA`, `2Wiki`, `MuSiQue`)
- `docs/figures/fig3_cost_quality_pareto.svg` — Cost vs. F1 across systems
- `docs/figures/fig4_input_tokens.svg` — Mean input tokens per question (HotpotQA)
- `docs/figures/fig5_recall_at_k.svg` — Candidate Recall@K at fixed depth
- `docs/figures/fig6_all_gold_at_k.svg` — All-gold-evidence coverage@K (fixed depth)
- `docs/figures/fig7_pandarag_coverage.svg` — PandaRAG v1 coverage before/after recovery
- `docs/figures/fig8_retrieval_rounds.svg` — PandaRAG v1 retrieval rounds distribution
- `docs/figures/fig9_faithfulness.svg` — Faithfulness & hallucination across `P1c`–`P7`
- `docs/figures/fig10_ablations.svg` — PandaRAG v1 ablations (`A0`–`A5`)
- **`docs/figures/fig11_pandarag_v2_bridge_recovery.svg`** — Full evidence completeness (`all-gold@stop`): `P4`/`P5`/`P6` vs **`P7`**
- **`docs/figures/fig12_pandarag_v2_hops.svg`** — PandaRAG v2 adaptive bridge hops per dataset
- **`docs/figures/fig13_pandarag_v2_ablations.svg`** — PandaRAG v2 ablation progression (`A0`, `A4`, `B1`–`B4`, n=300)
- **`docs/figures/fig14_quality_gen_tokens_pareto.svg`** — Quality–efficiency Pareto frontier (Pooled F1 vs. generator context tokens)

---

## 11. Limitations and Threats to Validity

1. **Pooled candidate corpus:** As documented in `docs/pandarag/sac_rag_reproduction_protocol.md`, retrieval runs over pooled dataset paragraphs (`3.2k–7.2k` docs/dataset) rather than open-domain Wikipedia. Absolute Recall@K numbers must not be compared directly to open-domain numbers; all claims are strictly internal controlled comparisons.
2. **Total auxiliary tokens vs. headline generation tokens:** While `P7` reduces generator context tokens by 94.6% vs `P4` (and beats `P5`), iterative EVB calls raise total auxiliary+generation input tokens above `P5` (`2,846` vs `1,839` pooled, +52% peak-normalized USD cost). On single-hop-heavy workloads where `B2` (`max_additional_hops=1`) already reaches `0.678 F1` at `2,578` total input tokens, a 1-hop cap offers a tighter cost–quality operating point.
3. **3–4 hop MuSiQue ceiling:** With `max_additional_hops = 2`, 44.4% of MuSiQue questions hit the 2-hop budget cap (`all-gold@stop = 0.644`), leaving further headroom for 3-hop budgets on 4-hop questions.
4. **Single backbone LLM (`deepseek-flash`):** Generalization of EVB JSON reliability and bridge-query quality across smaller open-weight models remains future work.
