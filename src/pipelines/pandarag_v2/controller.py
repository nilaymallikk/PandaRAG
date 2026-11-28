"""Deterministic bridge-hop controller and hybrid hop retriever for PandaRAG v2.

Every stop/hop decision is rule-based, auditable, and strictly bounded by frozen
budgets. No gold signal ever reaches this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from src.pipelines.pandarag_v2.evb import EVBResult
from src.pipelines.shared.retriever import RetrievalService, RetrievedDoc

STOP = "STOP"
BRIDGE_HOP = "BRIDGE_HOP"

_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)


def normalise_query(query: str) -> str:
    cleaned = _PUNCT_RE.sub(" ", query.lower())
    return re.sub(r"\s+", " ", cleaned).strip()


@dataclass(frozen=True)
class Budget:
    max_additional_hops: int = 2
    hop_bm25_top_k: int = 8
    hop_dense_top_k: int = 8
    hop_top_k: int = 5
    max_cumulative_unique_documents: int = 20
    max_total_retriever_executions: int = 8
    max_generator_context_tokens: int = 4000


@dataclass
class HopState:
    hops_used: int = 0
    unique_documents: int = 0
    retriever_executions: int = 0
    issued_queries: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class HopDecision:
    action: str
    query: str | None = None
    stop_reason: str | None = None
    top_k: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "query": self.query,
            "stop_reason": self.stop_reason,
            "top_k": self.top_k,
        }


def decide_next_hop(evb: EVBResult, state: HopState, budget: Budget) -> HopDecision:
    """Decide whether to issue a bridge-conditioned hop or stop."""
    if evb.fallback:
        return HopDecision(STOP, stop_reason="evb_fallback")
    if evb.sufficient:
        return HopDecision(STOP, stop_reason="sufficient")
    if state.hops_used >= budget.max_additional_hops:
        return HopDecision(STOP, stop_reason="max_hops")
    if state.unique_documents >= budget.max_cumulative_unique_documents:
        return HopDecision(STOP, stop_reason="max_documents")
    # Hybrid bridge hop runs 1 BM25 + 1 Dense search = 2 retriever executions.
    if state.retriever_executions + 2 > budget.max_total_retriever_executions:
        return HopDecision(STOP, stop_reason="max_retriever_executions")

    query = evb.bridge_query.strip()
    norm = normalise_query(query)
    if not norm:
        return HopDecision(STOP, stop_reason="empty_bridge_query")
    if norm in state.issued_queries:
        return HopDecision(STOP, stop_reason="duplicate_query")

    remaining = budget.max_cumulative_unique_documents - state.unique_documents
    top_k = max(1, min(budget.hop_top_k, remaining))
    return HopDecision(BRIDGE_HOP, query=query, stop_reason=None, top_k=top_k)


def retrieve_bridge_hop(
    service: RetrievalService,
    query: str,
    *,
    seen_doc_ids: set[str],
    budget: Budget,
    top_k: int,
) -> tuple[list[RetrievedDoc], int, int]:
    """Retrieve fresh candidates for a bridge query via BM25 + Dense + BGE rerank.

    Returns ``(admitted_fresh, n_raw_candidates, retriever_executions_used)``.
    """
    bm25_hits = service.search(query, "bm25", budget.hop_bm25_top_k)
    dense_hits = service.search(query, "dense", budget.hop_dense_top_k)
    merged = service.dedupe([*bm25_hits, *dense_hits])
    fresh = [doc for doc in merged if doc.doc_id not in seen_doc_ids]
    if not fresh:
        return [], len(merged), 2
    reranked = service.rerank(query, fresh, top_k=top_k)
    return list(reranked[:top_k]), len(merged), 2
