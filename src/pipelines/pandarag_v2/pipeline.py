"""PandaRAG v2 pipeline (P7): bridge-aware unified Extract-Verify-Bridge compression.

Flow::

    question + frozen semantic_type
      -> SAC-RAG initial retrieval (exact parity with P4/P5)
      -> Unified EVB loop (round 0 .. max_additional_hops):
           extract grounded snippets into EvidenceBank
           verify multi-hop sufficiency
           if missing bridge hop -> hybrid BM25+Dense+BGE rerank (fresh docs only)
      -> frozen generate_answer() over compressed EvidenceBank

Zero gold data ever reaches runtime. All auxiliary EVB calls are recorded under
``component="evb"`` separately from ``component="generation"``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from src import config
from src.datasets import QAExample
from src.experiment_config import fingerprint, load_config
from src.llm import DeepSeekClient
from src.pipelines.pandarag_v2 import controller as controller_module
from src.pipelines.pandarag_v2.evb import (
    PROMPT_VERSION as EVB_PROMPT_VERSION,
    EvidenceBank,
    extract_verify_bridge,
)
from src.pipelines.sac_rag import classifier, decomposition
from src.pipelines.sac_rag.pipeline import load_sac_config
from src.pipelines.sac_rag.retrieval_strategies import retrieve_for_type
from src.pipelines.shared.generator import ContextBlock, estimate_tokens, generate_answer
from src.pipelines.shared.llm_json import Usage
from src.pipelines.shared.retriever import RetrievalService, RetrievedDoc
from src.pipelines.shared.runner import RunSpec, run_pipeline

PIPELINE = "pandarag_v2"
INITIAL_ADMISSION = {"Fact": 10, "Definition": 8, "Reasoning": 10}


@dataclass(frozen=True)
class AblationFlags:
    max_additional_hops: int | None = None
    compress_context: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "max_additional_hops": self.max_additional_hops,
            "compress_context": self.compress_context,
        }


ABLATIONS: dict[str, AblationFlags] = {
    "B1": AblationFlags(max_additional_hops=0, compress_context=True),
    "B2": AblationFlags(max_additional_hops=1, compress_context=True),
    "B3": AblationFlags(max_additional_hops=None, compress_context=True),
    "B4": AblationFlags(max_additional_hops=None, compress_context=False),
}
FULL = ABLATIONS["B3"]


def load_pandarag_v2_config() -> dict[str, Any]:
    return load_config(config.REPO_ROOT / "configs" / "pandarag_v2.json")


def _budget(config_payload: dict[str, Any], ablation: AblationFlags) -> controller_module.Budget:
    b = config_payload["budget"]
    max_hops = (
        int(ablation.max_additional_hops)
        if ablation.max_additional_hops is not None
        else int(b["max_additional_hops"])
    )
    return controller_module.Budget(
        max_additional_hops=max_hops,
        hop_bm25_top_k=int(b["hop_bm25_top_k"]),
        hop_dense_top_k=int(b["hop_dense_top_k"]),
        hop_top_k=int(b["hop_top_k"]),
        max_cumulative_unique_documents=int(b["max_cumulative_unique_documents"]),
        max_total_retriever_executions=int(b["max_total_retriever_executions"]),
        max_generator_context_tokens=int(b["max_generator_context_tokens"]),
    )


def _raw_context_documents(
    admitted: Sequence[RetrievedDoc],
    prioritized_ids: Sequence[str],
    *,
    max_docs: int,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], int]:
    """Assemble raw passages, prioritizing snippet-cited docs (used by B4 & fallback)."""
    by_id = {doc.doc_id: doc for doc in admitted}
    ordered: list[RetrievedDoc] = []
    seen: set[str] = set()
    for doc_id in prioritized_ids:
        if doc_id in by_id and doc_id not in seen:
            ordered.append(by_id[doc_id])
            seen.add(doc_id)
    for doc in admitted:
        if doc.doc_id not in seen:
            ordered.append(doc)
            seen.add(doc.doc_id)

    docs: list[dict[str, Any]] = []
    used_tokens = 0
    for doc in ordered[:max_docs]:
        cost = estimate_tokens(f"Title: {doc.title}\n{doc.text}")
        if docs and used_tokens + cost > max_tokens:
            break
        docs.append({"doc_id": doc.doc_id, "title": doc.title, "text": doc.text})
        used_tokens += cost
    return docs, used_tokens


def execute_question(
    example: QAExample,
    service: RetrievalService,
    client: DeepSeekClient,
    *,
    semantic_type: str,
    pandarag_v2_config: dict[str, Any],
    sac_config: dict[str, Any],
    ablation: AblationFlags = FULL,
) -> dict[str, Any]:
    usage = Usage()
    budget = _budget(pandarag_v2_config, ablation)
    evb_cfg = pandarag_v2_config["evb"]
    doc_char_limit = int(evb_cfg["doc_char_limit"])
    max_evb_tokens = int(evb_cfg["max_output_tokens"])

    rerank_latency_before = (
        service._reranker.latency_seconds if service._reranker is not None else 0.0
    )

    # -- Stage 1: Initial retrieval (identical to SAC-RAG Adaptive P4) --------
    decomposition_info: dict[str, Any] | None = None

    def _decompose(question: str) -> list[str]:
        nonlocal decomposition_info
        result = decomposition.decompose(client, question, usage=usage)
        decomposition_info = result.as_dict()
        return result.subquestions

    initial = retrieve_for_type(
        service,
        example.question,
        semantic_type,
        config=sac_config,
        decompose_fn=_decompose,
    )
    admission = INITIAL_ADMISSION.get(semantic_type, 10)
    admitted: list[RetrievedDoc] = list(initial.selected[:admission])
    seen_ids: set[str] = {doc.doc_id for doc in admitted}

    state = controller_module.HopState(
        hops_used=0,
        unique_documents=len(admitted),
        retriever_executions=initial.retrieval_executions,
        issued_queries={
            controller_module.normalise_query(q)
            for q in [example.question, *initial.queries]
            if controller_module.normalise_query(q)
        },
    )
    bank = EvidenceBank()
    rounds: list[dict[str, Any]] = []

    # -- Stage 2: Unified Extract-Verify-Bridge loop --------------------------
    round_docs: list[RetrievedDoc] = list(admitted)
    round_index = 0
    stop_reason = "unknown"

    while True:
        evb_result = extract_verify_bridge(
            client,
            example.question,
            round_docs,
            bank,
            round_index=round_index,
            usage=usage,
            doc_char_limit=doc_char_limit,
            max_output_tokens=max_evb_tokens,
        )
        added = bank.add(evb_result.snippets)
        decision = controller_module.decide_next_hop(evb_result, state, budget)

        round_record: dict[str, Any] = {
            "round": round_index,
            "kind": "initial" if round_index == 0 else "bridge_hop",
            "evaluated_doc_ids": [doc.doc_id for doc in round_docs],
            "evb": evb_result.as_dict(),
            "snippets_added": added,
            "decision": decision.as_dict(),
        }
        if round_index == 0:
            round_record["strategy"] = initial.as_dict()

        if decision.action == controller_module.STOP:
            stop_reason = decision.stop_reason or "stopped"
            rounds.append(round_record)
            break

        bridge_query = decision.query or ""
        state.issued_queries.add(controller_module.normalise_query(bridge_query))
        fresh, n_raw, execs = controller_module.retrieve_bridge_hop(
            service,
            bridge_query,
            seen_doc_ids=seen_ids,
            budget=budget,
            top_k=decision.top_k,
        )
        state.retriever_executions += execs
        round_record["bridge_n_raw_candidates"] = n_raw
        round_record["bridge_fresh_doc_ids"] = [doc.doc_id for doc in fresh]
        rounds.append(round_record)

        if not fresh:
            stop_reason = "no_new_documents"
            break

        admitted.extend(fresh)
        seen_ids.update(doc.doc_id for doc in fresh)
        state.unique_documents = len(seen_ids)
        state.hops_used += 1
        round_docs = fresh
        round_index += 1

    # -- Stage 3: Context assembly & frozen generation ------------------------
    context_fallback = False
    dropped_snippets = 0
    if ablation.compress_context:
        context_documents, context_tokens, dropped_snippets = bank.to_context_documents(
            budget.max_generator_context_tokens
        )
        if context_documents:
            context_mode = "evidence_bank"
        else:
            context_fallback = True
            context_mode = "raw_fallback"
            context_documents, context_tokens = _raw_context_documents(
                admitted,
                (),
                max_docs=admission,
                max_tokens=budget.max_generator_context_tokens,
            )
    else:
        context_mode = "raw_bridge_prioritized"
        context_documents, context_tokens = _raw_context_documents(
            admitted,
            bank.doc_ids(),
            max_docs=admission,
            max_tokens=budget.max_generator_context_tokens,
        )

    block = ContextBlock(documents=context_documents)
    generation = generate_answer(
        client, example.question, block, usage=usage, insufficiency_note=False
    )

    return {
        "prediction": generation.prediction,
        "retrieved_documents": [doc.as_record() for doc in admitted],
        "candidate_document_ids": [doc.doc_id for doc in admitted],
        "context_documents": [
            {"doc_id": doc["doc_id"], "title": doc["title"]} for doc in context_documents
        ],
        "context_text": block.text,
        "context_tokens_estimate": context_tokens,
        "retrieval_rounds": state.hops_used + 1,
        "retrieval_executions": state.retriever_executions,
        "rerank_latency_seconds": (
            (service._reranker.latency_seconds if service._reranker is not None else 0.0)
            - rerank_latency_before
        ),
        "generation_latency_seconds": generation.latency_seconds,
        "usage": usage,
        "error": generation.error,
        "pandarag_v2": {
            "semantic_type": semantic_type,
            "evb_prompt_version": EVB_PROMPT_VERSION,
            "decomposition": decomposition_info,
            "ablation": ablation.as_dict(),
            "hops_used": state.hops_used,
            "stop_reason": stop_reason,
            "context_mode": context_mode,
            "context_fallback": context_fallback,
            "evidence_bank_n_snippets": len(bank.snippets),
            "evidence_bank_dropped_snippets": dropped_snippets,
            "evidence_bank_doc_ids": bank.doc_ids(),
            "rounds": rounds,
            "budget": {
                "max_additional_hops": budget.max_additional_hops,
                "max_cumulative_unique_documents": budget.max_cumulative_unique_documents,
                "max_total_retriever_executions": budget.max_total_retriever_executions,
                "max_generator_context_tokens": budget.max_generator_context_tokens,
                "used_additional_hops": state.hops_used,
                "used_unique_documents": state.unique_documents,
                "used_retriever_executions": state.retriever_executions,
            },
        },
    }


def build(
    *,
    dataset: str,
    split: str | None = None,
    limit: int | None = None,
    concurrency: int = 3,
    ablation_name: str = "B3",
    sample_ids: set[str] | None = None,
    sample_size: int | None = None,
    results_dir: Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    if ablation_name not in ABLATIONS:
        raise SystemExit(f"unknown ablation {ablation_name!r}; choose {sorted(ABLATIONS)}")
    ablation = ABLATIONS[ablation_name]
    if sample_size and sample_ids is None:
        from src.pipelines.shared.sampling import stratified_sample

        sample_ids = set(stratified_sample(dataset, sample_size))

    v2_config = load_pandarag_v2_config()
    sac_config = load_sac_config()
    labels = classifier.load_frozen_labels(dataset)

    def question_fn(
        example: QAExample, service: RetrievalService, client: DeepSeekClient
    ) -> dict[str, Any]:
        label = labels.get(example.example_id, {"question_type": classifier.FALLBACK_LABEL})
        return execute_question(
            example,
            service,
            client,
            semantic_type=label["question_type"],
            pandarag_v2_config=v2_config,
            sac_config=sac_config,
            ablation=ablation,
        )

    spec = RunSpec(
        pipeline=PIPELINE if ablation_name == "B3" else f"{PIPELINE}_{ablation_name}",
        dataset=dataset,
        split=split,
        limit=limit,
        concurrency=concurrency,
        config_fingerprint=fingerprint(v2_config),
        extra_meta={
            "pipeline_family": "pandarag_v2",
            "resolved_pandarag_v2_config": v2_config,
            "resolved_sac_rag_config": sac_config,
            "budget": v2_config["budget"],
            "ablation": ablation_name,
            "ablation_flags": ablation.as_dict(),
            "n_sample_ids": len(sample_ids) if sample_ids is not None else None,
        },
        sample_ids=sample_ids,
    )
    base_dir = Path(results_dir).resolve() if results_dir else (config.RESULTS_DIR / PIPELINE)
    results_file = base_dir / f"{dataset}.jsonl"
    spec.results_file = results_file
    spec.meta_file = results_file.with_suffix(".meta.json")
    return run_pipeline(
        spec,
        question_fn,
        semantic_types={k: v["question_type"] for k, v in labels.items()},
        quiet=quiet,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run PandaRAG v2 (EVB bridge-aware compression)")
    parser.add_argument("--dataset", required=True, choices=["hotpotqa", "2wiki", "musique"])
    parser.add_argument("--split", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--ablation", default="B3", choices=sorted(ABLATIONS))
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    build(
        dataset=args.dataset,
        split=args.split,
        limit=args.limit,
        concurrency=args.concurrency,
        ablation_name=args.ablation,
        sample_size=args.sample_size,
        results_dir=args.results_dir,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
