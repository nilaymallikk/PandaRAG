"""Unified Extract-Verify-Bridge (EVB) module for PandaRAG v2.

Fuses three operations into a single deterministic structured LLM call per round:
1. Grounded extractive compression into a persistent :class:`EvidenceBank`.
2. Multi-hop sufficiency verification over existing + newly extracted evidence.
3. Bridge-entity-conditioned query formulation when a required hop is missing.

Zero gold information ever enters this module. Every extracted snippet is validated
against the current round's ``doc_id`` whitelist; unknown ids are dropped and logged.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from src.llm import DeepSeekClient
from src.pipelines.shared.generator import estimate_tokens
from src.pipelines.shared.llm_json import Usage, call_json
from src.pipelines.shared.retriever import RetrievedDoc

PROMPT_VERSION = "pandarag-evb/1.0"
DEFAULT_DOC_CHAR_LIMIT = 1000
DEFAULT_MAX_OUTPUT_TOKENS = 650

SYSTEM_PROMPT = (
    "You extract grounded verbatim evidence, check whether all reasoning hops "
    "needed to answer a question are supported, and write a bridge-entity search "
    "query only when a hop is missing. Never answer the question. Never add "
    "outside knowledge. Return JSON only."
)

USER_PROMPT = """Analyze the question using ONLY the existing evidence and new passages below.

Task:
1. Extract concise verbatim evidence snippets from "New passages" that either
   directly answer the question OR identify an intermediate bridge entity/fact
   needed to find the final answer.
2. Decide whether the combined Existing evidence + newly extracted snippets
   contain ALL facts needed to answer every hop of the question without guessing.
3. If a hop is still missing, state the missing fact (<15 words) and write ONE
   focused search query ("bridge_query") naming the specific intermediate entity
   discovered in the evidence (never just repeat the original question when a
   bridge entity is known).

Rules:
- Copy exact entity names, dates, numbers, locations, and disambiguating facts
  verbatim from the passages. Do NOT paraphrase dates or drop qualifiers when
  multiple dates or entities appear.
- Cite ONLY doc_ids from "New passages" in "snippets". Omit unrelated passages.
- Never use outside knowledge. Never answer the question.
- If "sufficient" is true, set "missing_fact" and "bridge_query" to "".
- If "sufficient" is false, "bridge_query" MUST name the discovered bridge entity
  plus the missing attribute (e.g., "Jim Wynorski birthplace" or "Brooklyn College university system").

Question: {question}

Existing evidence:
{existing_evidence}

New passages:
{new_passages}

Return JSON exactly like:
{{"snippets": [{{"doc_id": "<id from New passages>", "text": "<verbatim grounded span>"}}], "sufficient": true, "missing_fact": "", "bridge_query": ""}}"""


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@dataclass(frozen=True)
class EvidenceSnippet:
    doc_id: str
    title: str
    text: str
    round_index: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "round_index": self.round_index,
        }


class EvidenceBank:
    """Persistent, deduplicated bank of grounded snippets accumulated across hops."""

    def __init__(self) -> None:
        self.snippets: list[EvidenceSnippet] = []
        self._seen: set[tuple[str, str]] = set()

    def add(self, snippets: Sequence[EvidenceSnippet]) -> int:
        added = 0
        for snippet in snippets:
            key = (snippet.doc_id, _norm_key(snippet.text))
            if not key[1] or key in self._seen:
                continue
            self._seen.add(key)
            self.snippets.append(snippet)
            added += 1
        return added

    def render_for_prompt(self) -> str:
        if not self.snippets:
            return "(none)"
        # Omit raw doc_ids here so the model only cites doc_ids from New passages.
        return "\n".join(
            f"- ({snippet.title}) {snippet.text}" for snippet in self.snippets
        )

    def doc_ids(self) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for snippet in self.snippets:
            if snippet.doc_id not in seen:
                seen.add(snippet.doc_id)
                ordered.append(snippet.doc_id)
        return ordered

    def to_context_documents(self, max_tokens: int) -> tuple[list[dict[str, Any]], int, int]:
        """Build generator context docs within ``max_tokens``.

        Returns ``(documents, tokens_estimate, dropped_count)``.
        """
        docs: list[dict[str, Any]] = []
        used_tokens = 0
        dropped = 0
        for snippet in self.snippets:
            block_text = f"Title: {snippet.title}\n{snippet.text}"
            cost = estimate_tokens(block_text)
            if docs and used_tokens + cost > max_tokens:
                dropped += 1
                continue
            if not docs and cost > max_tokens:
                trimmed = snippet.text[: max(40, max_tokens * 4 - len(snippet.title) - 16)]
                docs.append({"doc_id": snippet.doc_id, "title": snippet.title, "text": trimmed})
                used_tokens = estimate_tokens(f"Title: {snippet.title}\n{trimmed}")
                continue
            docs.append({"doc_id": snippet.doc_id, "title": snippet.title, "text": snippet.text})
            used_tokens += cost
        return docs, used_tokens, dropped


@dataclass
class EVBResult:
    snippets: list[EvidenceSnippet]
    sufficient: bool
    missing_fact: str
    bridge_query: str
    dropped_unknown_doc_ids: list[str] = field(default_factory=list)
    fallback: bool = False
    error: str | None = None
    prompt_version: str = PROMPT_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt_version": self.prompt_version,
            "n_snippets": len(self.snippets),
            "snippet_doc_ids": [s.doc_id for s in self.snippets],
            "sufficient": self.sufficient,
            "missing_fact": self.missing_fact,
            "bridge_query": self.bridge_query,
            "dropped_unknown_doc_ids": list(self.dropped_unknown_doc_ids),
            "fallback": self.fallback,
            "error": self.error,
        }


def _render_passages(documents: Sequence[RetrievedDoc], doc_char_limit: int) -> str:
    return "\n\n".join(
        f"[{document.doc_id}] {document.title}\n{document.text[:doc_char_limit]}"
        for document in documents
    )


def extract_verify_bridge(
    client: DeepSeekClient,
    question: str,
    new_documents: Sequence[RetrievedDoc],
    evidence_bank: EvidenceBank,
    *,
    round_index: int,
    usage: Usage,
    doc_char_limit: int = DEFAULT_DOC_CHAR_LIMIT,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> EVBResult:
    """Run one unified Extract-Verify-Bridge step over ``new_documents``."""
    if not new_documents:
        return EVBResult(
            snippets=[],
            sufficient=True,
            missing_fact="",
            bridge_query="",
            fallback=True,
            error="no new documents to evaluate",
        )

    known = {document.doc_id: document for document in new_documents}

    def _validate(payload: Any) -> Mapping[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("expected a JSON object")
        sufficient = payload.get("sufficient")
        if not isinstance(sufficient, bool):
            raise ValueError("'sufficient' must be a boolean")
        raw_snippets = payload.get("snippets")
        if not isinstance(raw_snippets, list):
            raise ValueError("'snippets' must be a list")

        cleaned: list[dict[str, str]] = []
        dropped_ids: list[str] = []
        for item in raw_snippets:
            if not isinstance(item, dict):
                continue
            doc_id = str(item.get("doc_id", "")).strip()
            text = str(item.get("text", "")).strip()
            if not doc_id or doc_id not in known:
                if doc_id:
                    dropped_ids.append(doc_id)
                continue
            if not text:
                continue
            cleaned.append({"doc_id": doc_id, "title": known[doc_id].title, "text": text})

        missing_fact = "" if sufficient else str(payload.get("missing_fact") or "").strip()
        bridge_query = "" if sufficient else str(payload.get("bridge_query") or "").strip()
        return {
            "snippets": cleaned,
            "sufficient": sufficient,
            "missing_fact": missing_fact,
            "bridge_query": bridge_query,
            "dropped_unknown_doc_ids": dropped_ids,
        }

    result = call_json(
        client,
        prompt=USER_PROMPT.format(
            question=question.strip(),
            existing_evidence=evidence_bank.render_for_prompt(),
            new_passages=_render_passages(new_documents, doc_char_limit),
        ),
        system=SYSTEM_PROMPT,
        validator=_validate,
        component="evb",
        usage=usage,
        max_tokens=max_output_tokens,
    )

    if not result.ok or not result.data:
        return EVBResult(
            snippets=[],
            sufficient=True,
            missing_fact="",
            bridge_query="",
            fallback=True,
            error=result.error or "evb call failed",
        )

    snippets = [
        EvidenceSnippet(
            doc_id=item["doc_id"],
            title=item["title"],
            text=item["text"],
            round_index=round_index,
        )
        for item in result.data["snippets"]
    ]
    return EVBResult(
        snippets=snippets,
        sufficient=bool(result.data["sufficient"]),
        missing_fact=str(result.data["missing_fact"]),
        bridge_query=str(result.data["bridge_query"]),
        dropped_unknown_doc_ids=list(result.data["dropped_unknown_doc_ids"]),
        fallback=False,
        error=None,
    )
