"""Tests for PandaRAG v2: unified Extract-Verify-Bridge compression and hop control."""

from __future__ import annotations

import json
import pytest

from src import config
from src.experiment_config import load_config, validate
from src.pipelines.shared import runner as runner_module


# ---------------------------------------------------------------------------
# Task 1: Config, schema, and runner passthrough
# ---------------------------------------------------------------------------


def test_pandarag_v2_config_validates_against_schema() -> None:
    cfg = load_config(config.REPO_ROOT / "configs" / "pandarag_v2.json")
    assert cfg["schema"] == "pandarag_v2"
    assert cfg["budget"]["max_additional_hops"] == 2
    assert cfg["budget"]["hop_top_k"] == 5
    assert cfg["budget"]["hop_bm25_top_k"] == 8
    assert cfg["budget"]["hop_dense_top_k"] == 8
    assert cfg["budget"]["max_cumulative_unique_documents"] == 20
    assert cfg["budget"]["max_total_retriever_executions"] == 8
    assert cfg["budget"]["max_generator_context_tokens"] == 4000
    assert cfg["evb"]["prompt_version"] == "pandarag-evb/1.0"
    assert cfg["evb"]["doc_char_limit"] == 1000
    assert cfg["evb"]["max_output_tokens"] == 650
    assert cfg["evb"]["temperature"] == 0.0


def test_pandarag_v2_schema_rejects_negative_hops() -> None:
    schema = json.loads(
        (config.REPO_ROOT / "configs" / "schemas" / "pandarag_v2.schema.json").read_text(
            encoding="utf-8"
        )
    )
    bad = load_config(config.REPO_ROOT / "configs" / "pandarag_v2.json")
    bad["budget"]["max_additional_hops"] = -1
    errors = validate(bad, schema)
    assert errors


def test_runner_preserves_pandarag_v2_payload_key() -> None:
    source = (config.REPO_ROOT / "src" / "pipelines" / "shared" / "runner.py").read_text(
        encoding="utf-8"
    )
    assert '"pandarag_v2"' in source


# ---------------------------------------------------------------------------
# Task 2: Unified Extract-Verify-Bridge (evb.py)
# ---------------------------------------------------------------------------


def _doc(doc_id: str, title: str, text: str, rank: int = 1) -> object:
    from src.pipelines.shared.retriever import RetrievedDoc

    return RetrievedDoc(doc_id=doc_id, title=title, text=text, rank=rank)


def test_evb_parses_sufficient_response() -> None:
    from src.pipelines.pandarag_v2.evb import EvidenceBank, extract_verify_bridge
    from src.pipelines.shared.llm_json import Usage
    from tests.conftest import FakeClient

    payload = json.dumps(
        {
            "snippets": [{"doc_id": "d1", "text": "Jim Wynorski was born in New York."}],
            "sufficient": True,
            "missing_fact": "",
            "bridge_query": "",
        }
    )
    client = FakeClient([payload])
    usage = Usage()
    bank = EvidenceBank()
    result = extract_verify_bridge(
        client,
        "Where was Jim Wynorski born?",
        [_doc("d1", "Jim Wynorski", "Jim Wynorski was born in New York.")],
        bank,
        round_index=0,
        usage=usage,
    )
    assert not result.fallback
    assert result.sufficient is True
    assert result.missing_fact == ""
    assert result.bridge_query == ""
    assert len(result.snippets) == 1
    assert result.snippets[0].doc_id == "d1"
    assert result.snippets[0].title == "Jim Wynorski"
    assert usage.llm_calls == 1
    assert "evb" in usage.by_component


def test_evb_parses_missing_bridge_and_bridge_query() -> None:
    from src.pipelines.pandarag_v2.evb import EvidenceBank, extract_verify_bridge
    from src.pipelines.shared.llm_json import Usage
    from tests.conftest import FakeClient

    payload = json.dumps(
        {
            "snippets": [{"doc_id": "d1", "text": "Munchie is a 1992 film directed by Jim Wynorski."}],
            "sufficient": False,
            "missing_fact": "Where Jim Wynorski was born",
            "bridge_query": "Jim Wynorski born birthplace",
        }
    )
    result = extract_verify_bridge(
        FakeClient([payload]),
        "Where was the director of film Munchie born?",
        [_doc("d1", "Munchie", "Munchie is a 1992 film directed by Jim Wynorski.")],
        EvidenceBank(),
        round_index=0,
        usage=Usage(),
    )
    assert not result.fallback
    assert result.sufficient is False
    assert result.missing_fact == "Where Jim Wynorski was born"
    assert result.bridge_query == "Jim Wynorski born birthplace"
    assert len(result.snippets) == 1


def test_evb_drops_unknown_doc_ids_without_failing_valid_snippets() -> None:
    from src.pipelines.pandarag_v2.evb import EvidenceBank, extract_verify_bridge
    from src.pipelines.shared.llm_json import Usage
    from tests.conftest import FakeClient

    payload = json.dumps(
        {
            "snippets": [
                {"doc_id": "d1", "text": "Directed by Jim Wynorski."},
                {"doc_id": "fake-id-999", "text": "Hallucinated passage."},
            ],
            "sufficient": False,
            "missing_fact": "Birthplace of Jim Wynorski",
            "bridge_query": "Jim Wynorski birthplace",
        }
    )
    result = extract_verify_bridge(
        FakeClient([payload]),
        "Where was the director of film Munchie born?",
        [_doc("d1", "Munchie", "Directed by Jim Wynorski.")],
        EvidenceBank(),
        round_index=0,
        usage=Usage(),
    )
    assert not result.fallback
    assert [s.doc_id for s in result.snippets] == ["d1"]
    assert result.dropped_unknown_doc_ids == ["fake-id-999"]


def test_evb_fallback_on_malformed_json() -> None:
    from src.pipelines.pandarag_v2.evb import EvidenceBank, extract_verify_bridge
    from src.pipelines.shared.llm_json import Usage
    from tests.conftest import FakeClient

    result = extract_verify_bridge(
        FakeClient(["not json", "still not json"]),
        "Where was X born?",
        [_doc("d1", "X", "Some text")],
        EvidenceBank(),
        round_index=0,
        usage=Usage(),
    )
    assert result.fallback is True
    assert result.sufficient is True
    assert result.snippets == []
    assert result.error


def test_evb_renders_existing_bank_not_old_passages_on_round_1() -> None:
    from src.pipelines.pandarag_v2.evb import EvidenceBank, EvidenceSnippet, extract_verify_bridge
    from src.pipelines.shared.llm_json import Usage
    from tests.conftest import FakeClient

    bank = EvidenceBank()
    bank.add([EvidenceSnippet("d1", "Munchie", "Munchie was directed by Jim Wynorski.", 0)])
    client = FakeClient(
        [
            json.dumps(
                {
                    "snippets": [{"doc_id": "d2", "text": "Jim Wynorski was born in New York."}],
                    "sufficient": True,
                    "missing_fact": "",
                    "bridge_query": "",
                }
            )
        ]
    )
    result = extract_verify_bridge(
        client,
        "Where was the director of film Munchie born?",
        [_doc("d2", "Jim Wynorski", "Jim Wynorski was born in New York.")],
        bank,
        round_index=1,
        usage=Usage(),
    )
    assert not result.fallback
    sent_prompt = client.prompts[-1]
    assert "Munchie was directed by Jim Wynorski." in sent_prompt
    assert "[d2] Jim Wynorski" in sent_prompt
    assert "[d1]" not in sent_prompt


def test_evidence_bank_deduplicates_and_enforces_token_budget() -> None:
    from src.pipelines.pandarag_v2.evb import EvidenceBank, EvidenceSnippet

    bank = EvidenceBank()
    added1 = bank.add(
        [
            EvidenceSnippet("d1", "Doc One", "Fact alpha about entity one.", 0),
            EvidenceSnippet("d1", "Doc One", "  fact alpha about entity one. ", 0),
        ]
    )
    assert added1 == 1
    assert len(bank.snippets) == 1

    bank.add(
        [
            EvidenceSnippet("d2", "Doc Two", "B" * 200, 1),
            EvidenceSnippet("d3", "Doc Three", "C" * 200, 1),
        ]
    )
    docs, tok_est, dropped = bank.to_context_documents(max_tokens=40)
    assert len(docs) == 1
    assert docs[0]["doc_id"] == "d1"
    assert tok_est <= 40
    assert dropped == 2


# ---------------------------------------------------------------------------
# Task 3: Deterministic Hop Controller & Bridge-Hop Retrieval (controller.py)
# ---------------------------------------------------------------------------


def test_controller_stops_when_sufficient() -> None:
    from src.pipelines.pandarag_v2.controller import Budget, HopState, STOP, decide_next_hop
    from src.pipelines.pandarag_v2.evb import EVBResult

    evb = EVBResult(snippets=[], sufficient=True, missing_fact="", bridge_query="")
    decision = decide_next_hop(evb, HopState(unique_documents=10, retriever_executions=2), Budget())
    assert decision.action == STOP
    assert decision.stop_reason == "sufficient"


def test_controller_stops_on_evb_fallback() -> None:
    from src.pipelines.pandarag_v2.controller import Budget, HopState, STOP, decide_next_hop
    from src.pipelines.pandarag_v2.evb import EVBResult

    evb = EVBResult(
        snippets=[], sufficient=False, missing_fact="x", bridge_query="some query", fallback=True, error="bad json"
    )
    decision = decide_next_hop(evb, HopState(unique_documents=10, retriever_executions=2), Budget())
    assert decision.action == STOP
    assert decision.stop_reason == "evb_fallback"


def test_controller_stops_on_max_hops_doc_budget_and_retriever_budget() -> None:
    from src.pipelines.pandarag_v2.controller import Budget, HopState, STOP, decide_next_hop
    from src.pipelines.pandarag_v2.evb import EVBResult

    evb = EVBResult(snippets=[], sufficient=False, missing_fact="birthplace", bridge_query="Jim Wynorski born")
    budget = Budget(max_additional_hops=2, max_cumulative_unique_documents=20, max_total_retriever_executions=8)

    d_hops = decide_next_hop(evb, HopState(hops_used=2, unique_documents=10, retriever_executions=2), budget)
    assert d_hops.action == STOP and d_hops.stop_reason == "max_hops"

    d_docs = decide_next_hop(evb, HopState(hops_used=0, unique_documents=20, retriever_executions=2), budget)
    assert d_docs.action == STOP and d_docs.stop_reason == "max_documents"

    d_ret = decide_next_hop(evb, HopState(hops_used=0, unique_documents=10, retriever_executions=7), budget)
    assert d_ret.action == STOP and d_ret.stop_reason == "max_retriever_executions"


def test_controller_stops_on_duplicate_or_empty_bridge_query() -> None:
    from src.pipelines.pandarag_v2.controller import (
        Budget,
        HopState,
        STOP,
        decide_next_hop,
        normalise_query,
    )
    from src.pipelines.pandarag_v2.evb import EVBResult

    state = HopState(
        unique_documents=10,
        retriever_executions=2,
        issued_queries={normalise_query("Jim Wynorski birthplace")},
    )
    dup_evb = EVBResult(
        snippets=[], sufficient=False, missing_fact="birthplace", bridge_query="  jim wynorski, birthplace?! "
    )
    d_dup = decide_next_hop(dup_evb, state, Budget())
    assert d_dup.action == STOP and d_dup.stop_reason == "duplicate_query"

    empty_evb = EVBResult(snippets=[], sufficient=False, missing_fact="birthplace", bridge_query="   ")
    d_empty = decide_next_hop(empty_evb, state, Budget())
    assert d_empty.action == STOP and d_empty.stop_reason == "empty_bridge_query"


def test_controller_emits_bridge_hop_and_caps_top_k_by_remaining_doc_budget() -> None:
    from src.pipelines.pandarag_v2.controller import (
        BRIDGE_HOP,
        Budget,
        HopState,
        decide_next_hop,
    )
    from src.pipelines.pandarag_v2.evb import EVBResult

    evb = EVBResult(snippets=[], sufficient=False, missing_fact="birthplace", bridge_query="Jim Wynorski born")
    state = HopState(hops_used=1, unique_documents=17, retriever_executions=4)
    decision = decide_next_hop(evb, state, Budget(hop_top_k=5, max_cumulative_unique_documents=20))
    assert decision.action == BRIDGE_HOP
    assert decision.query == "Jim Wynorski born"
    assert decision.top_k == 3
    assert decision.stop_reason is None


def test_retrieve_bridge_hop_filters_seen_docs_and_reranks_fresh() -> None:
    from src.pipelines.pandarag_v2.controller import Budget, retrieve_bridge_hop
    from tests.conftest import FakeService

    service = FakeService()
    service.add_documents(
        [
            ("d1", "Munchie", "Directed by Jim Wynorski."),
            ("d2", "Jim Wynorski", "Jim Wynorski was born in New York."),
            ("d3", "Other", "Unrelated filler text."),
        ]
    )
    fresh, n_raw, execs = retrieve_bridge_hop(
        service,
        "Jim Wynorski born",
        seen_doc_ids={"d1"},
        budget=Budget(hop_bm25_top_k=8, hop_dense_top_k=8, hop_top_k=5),
        top_k=5,
    )
    assert execs == 2
    assert n_raw >= 2
    assert "d1" not in [d.doc_id for d in fresh]
    assert "d2" in [d.doc_id for d in fresh]

    fresh_none, _, execs2 = retrieve_bridge_hop(
        service,
        "Jim Wynorski born",
        seen_doc_ids={"d1", "d2", "d3"},
        budget=Budget(),
        top_k=5,
    )
    assert fresh_none == []
    assert execs2 == 2


# ---------------------------------------------------------------------------
# Task 4: Full PandaRAG v2 Pipeline, Ablations (B1-B4), and Runner Integration
# ---------------------------------------------------------------------------


def _sample_example() -> object:
    from src.datasets.base import GoldEvidence, QAExample

    return QAExample(
        example_id="q-test-1",
        question="Where was the director of film Munchie born?",
        answer="SECRET_GOLD_NEW_YORK",
        dataset="2wiki",
        split="dev",
        question_type="compositional",
        context_titles=("Munchie", "Jim Wynorski"),
        context_sentences=(("Munchie is a film.",), ("Jim Wynorski was born in New York.",)),
        gold_evidence=(
            GoldEvidence(kind="sentence", doc_id="d1", title="Munchie", sent_id=0, text="Munchie is a film."),
            GoldEvidence(kind="sentence", doc_id="d2", title="Jim Wynorski", sent_id=0, text="Born in New York."),
        ),
    )


def _two_hop_service():
    from tests.conftest import FakeService

    service = FakeService()
    service.add_documents(
        [
            ("d1", "Munchie", "Munchie is a 1992 comedy film directed by Jim Wynorski."),
            ("d2", "Jim Wynorski", "Jim Wynorski was born in New York on August 14, 1950."),
            ("d3", "Distractor", "Tibor Takacs directed other films in Canada."),
        ]
    )
    q0 = "Where was the director of film Munchie born?"
    # Round 0 retrieves ONLY d1 and d3 (missing hop-2 doc d2!)
    service.search_results[(q0, "dense")] = ["d1", "d3"]
    service.search_results[(q0, "bm25")] = ["d1", "d3"]
    # Bridge hop query retrieves d2!
    service.search_results[("Jim Wynorski birthplace", "dense")] = ["d2", "d1"]
    service.search_results[("Jim Wynorski birthplace", "bm25")] = ["d2"]
    return service


def test_pipeline_sufficient_round0_uses_2_llm_calls_and_compressed_context() -> None:
    from src.pipelines.pandarag_v2.pipeline import (
        execute_question,
        load_pandarag_v2_config,
    )
    from src.pipelines.sac_rag.pipeline import load_sac_config
    from tests.conftest import FakeClient

    service = _two_hop_service()
    client = FakeClient(
        [
            json.dumps(
                {
                    "snippets": [{"doc_id": "d1", "text": "Munchie was directed by Jim Wynorski."}],
                    "sufficient": True,
                    "missing_fact": "",
                    "bridge_query": "",
                }
            ),
            "New York",
        ]
    )
    payload = execute_question(
        _sample_example(),
        service,
        client,
        semantic_type="Fact",
        pandarag_v2_config=load_pandarag_v2_config(),
        sac_config=load_sac_config(),
    )
    assert payload["prediction"] == "New York"
    assert payload["usage"].llm_calls == 2
    assert payload["retrieval_rounds"] == 1
    assert payload["pandarag_v2"]["hops_used"] == 0
    assert payload["pandarag_v2"]["stop_reason"] == "sufficient"
    assert payload["pandarag_v2"]["context_mode"] == "evidence_bank"
    assert [d["doc_id"] for d in payload["context_documents"]] == ["d1"]


def test_pipeline_bridge_hop_retrieves_hop2_doc_and_combines_evidence_bank() -> None:
    from src.pipelines.pandarag_v2.pipeline import (
        execute_question,
        load_pandarag_v2_config,
    )
    from src.pipelines.sac_rag.pipeline import load_sac_config
    from tests.conftest import FakeClient

    service = _two_hop_service()
    client = FakeClient(
        [
            json.dumps(
                {
                    "snippets": [{"doc_id": "d1", "text": "Munchie was directed by Jim Wynorski."}],
                    "sufficient": False,
                    "missing_fact": "Birthplace of Jim Wynorski",
                    "bridge_query": "Jim Wynorski birthplace",
                }
            ),
            json.dumps(
                {
                    "snippets": [{"doc_id": "d2", "text": "Jim Wynorski was born in New York."}],
                    "sufficient": True,
                    "missing_fact": "",
                    "bridge_query": "",
                }
            ),
            "New York",
        ]
    )
    payload = execute_question(
        _sample_example(),
        service,
        client,
        semantic_type="Fact",
        pandarag_v2_config=load_pandarag_v2_config(),
        sac_config=load_sac_config(),
    )
    assert payload["prediction"] == "New York"
    assert payload["usage"].llm_calls == 3
    assert payload["retrieval_rounds"] == 2
    assert payload["pandarag_v2"]["hops_used"] == 1
    assert payload["pandarag_v2"]["stop_reason"] == "sufficient"
    assert [d["doc_id"] for d in payload["context_documents"]] == ["d1", "d2"]
    # Round-0 docs stay at leading positions; bridge doc d2 appended after.
    retrieved_ids = [d["doc_id"] for d in payload["retrieved_documents"]]
    assert retrieved_ids[:2] == ["d1", "d3"] or set(retrieved_ids[:2]) == {"d1", "d3"}
    assert retrieved_ids[-1] == "d2"
    # Hop-1 EVB prompt saw d2, not raw d3.
    assert "[d2]" in client.prompts[1]
    assert "[d3]" not in client.prompts[1]


def test_pipeline_preserves_round0_bank_if_hop1_evb_fails() -> None:
    from src.pipelines.pandarag_v2.pipeline import (
        execute_question,
        load_pandarag_v2_config,
    )
    from src.pipelines.sac_rag.pipeline import load_sac_config
    from tests.conftest import FakeClient

    service = _two_hop_service()
    client = FakeClient(
        [
            json.dumps(
                {
                    "snippets": [{"doc_id": "d1", "text": "Munchie was directed by Jim Wynorski."}],
                    "sufficient": False,
                    "missing_fact": "Birthplace of Jim Wynorski",
                    "bridge_query": "Jim Wynorski birthplace",
                }
            ),
            "not valid json",
            "still not valid json",
            "Jim Wynorski",
        ]
    )
    payload = execute_question(
        _sample_example(),
        service,
        client,
        semantic_type="Fact",
        pandarag_v2_config=load_pandarag_v2_config(),
        sac_config=load_sac_config(),
    )
    assert payload["pandarag_v2"]["stop_reason"] == "evb_fallback"
    assert [d["doc_id"] for d in payload["context_documents"]] == ["d1"]
    assert payload["pandarag_v2"]["context_fallback"] is False


def test_pipeline_falls_back_to_raw_passages_when_evb_returns_empty_bank() -> None:
    from src.pipelines.pandarag_v2.pipeline import (
        execute_question,
        load_pandarag_v2_config,
    )
    from src.pipelines.sac_rag.pipeline import load_sac_config
    from tests.conftest import FakeClient

    service = _two_hop_service()
    client = FakeClient(
        [
            json.dumps(
                {"snippets": [], "sufficient": True, "missing_fact": "", "bridge_query": ""}
            ),
            "New York",
        ]
    )
    payload = execute_question(
        _sample_example(),
        service,
        client,
        semantic_type="Fact",
        pandarag_v2_config=load_pandarag_v2_config(),
        sac_config=load_sac_config(),
    )
    assert payload["pandarag_v2"]["context_fallback"] is True
    assert payload["pandarag_v2"]["context_mode"] == "raw_fallback"
    assert len(payload["context_documents"]) == 2


def test_pipeline_ablation_B1_and_B4_modes() -> None:
    from src.pipelines.pandarag_v2.pipeline import (
        ABLATIONS,
        execute_question,
        load_pandarag_v2_config,
    )
    from src.pipelines.sac_rag.pipeline import load_sac_config
    from tests.conftest import FakeClient

    # B1: 0 hops — must NOT issue bridge retrieval even when sufficient=False.
    service_b1 = _two_hop_service()
    client_b1 = FakeClient(
        [
            json.dumps(
                {
                    "snippets": [{"doc_id": "d1", "text": "Munchie was directed by Jim Wynorski."}],
                    "sufficient": False,
                    "missing_fact": "Birthplace",
                    "bridge_query": "Jim Wynorski birthplace",
                }
            ),
            "New York",
        ]
    )
    p_b1 = execute_question(
        _sample_example(),
        service_b1,
        client_b1,
        semantic_type="Fact",
        pandarag_v2_config=load_pandarag_v2_config(),
        sac_config=load_sac_config(),
        ablation=ABLATIONS["B1"],
    )
    assert p_b1["pandarag_v2"]["hops_used"] == 0
    assert p_b1["pandarag_v2"]["stop_reason"] == "max_hops"
    assert p_b1["usage"].llm_calls == 2

    # B4: bridge retrieval ON, raw uncompressed context prioritizing snippet-cited docs.
    service_b4 = _two_hop_service()
    client_b4 = FakeClient(
        [
            json.dumps(
                {
                    "snippets": [{"doc_id": "d1", "text": "short snippet"}],
                    "sufficient": False,
                    "missing_fact": "Birthplace",
                    "bridge_query": "Jim Wynorski birthplace",
                }
            ),
            json.dumps(
                {
                    "snippets": [{"doc_id": "d2", "text": "short snippet 2"}],
                    "sufficient": True,
                    "missing_fact": "",
                    "bridge_query": "",
                }
            ),
            "New York",
        ]
    )
    p_b4 = execute_question(
        _sample_example(),
        service_b4,
        client_b4,
        semantic_type="Fact",
        pandarag_v2_config=load_pandarag_v2_config(),
        sac_config=load_sac_config(),
        ablation=ABLATIONS["B4"],
    )
    assert p_b4["pandarag_v2"]["hops_used"] == 1
    assert p_b4["pandarag_v2"]["context_mode"] == "raw_bridge_prioritized"
    ctx_ids = [d["doc_id"] for d in p_b4["context_documents"]]
    assert ctx_ids[:2] == ["d1", "d2"]
    assert "August 14, 1950" in p_b4["context_text"]


def test_pipeline_never_leaks_gold_into_any_prompt() -> None:
    from src.pipelines.pandarag_v2.pipeline import (
        execute_question,
        load_pandarag_v2_config,
    )
    from src.pipelines.sac_rag.pipeline import load_sac_config
    from tests.conftest import FakeClient

    example = _sample_example()
    client = FakeClient(
        [
            json.dumps(
                {
                    "snippets": [{"doc_id": "d1", "text": "Munchie was directed by Jim Wynorski."}],
                    "sufficient": False,
                    "missing_fact": "Birthplace",
                    "bridge_query": "Jim Wynorski birthplace",
                }
            ),
            json.dumps(
                {
                    "snippets": [{"doc_id": "d2", "text": "Jim Wynorski was born in New York."}],
                    "sufficient": True,
                    "missing_fact": "",
                    "bridge_query": "",
                }
            ),
            "New York",
        ]
    )
    execute_question(
        example,
        _two_hop_service(),
        client,
        semantic_type="Fact",
        pandarag_v2_config=load_pandarag_v2_config(),
        sac_config=load_sac_config(),
    )
    for prompt in client.prompts:
        assert example.answer not in prompt


def test_runner_persists_pandarag_v2_record_end_to_end() -> None:
    from src.pipelines.pandarag_v2.pipeline import (
        execute_question,
        load_pandarag_v2_config,
    )
    from src.pipelines.sac_rag.pipeline import load_sac_config
    from src.pipelines.shared.runner import RunSpec, build_record
    from tests.conftest import FakeClient

    example = _sample_example()
    service = _two_hop_service()
    client = FakeClient(
        [
            json.dumps(
                {
                    "snippets": [{"doc_id": "d1", "text": "Munchie was directed by Jim Wynorski."}],
                    "sufficient": True,
                    "missing_fact": "",
                    "bridge_query": "",
                }
            ),
            "New York",
        ]
    )
    payload = execute_question(
        example,
        service,
        client,
        semantic_type="Fact",
        pandarag_v2_config=load_pandarag_v2_config(),
        sac_config=load_sac_config(),
    )
    record = build_record(
        spec=RunSpec(pipeline="pandarag_v2", dataset="2wiki"),
        example=example,
        service=service,
        payload=payload,
        semantic_type="Fact",
        prompt_fp="fp-test",
        latency_seconds=0.1,
    )
    assert "pandarag_v2" in record
    assert record["pandarag_v2"]["stop_reason"] == "sufficient"


# ---------------------------------------------------------------------------
# Task 5: Analysis loader registration & v2 ablation driver
# ---------------------------------------------------------------------------


def test_p7_registered_in_loaders_safely() -> None:
    from src.analysis import loaders

    assert "P7" in loaders.SYSTEMS
    assert loaders.SYSTEMS["P7"].directory == "pandarag_v2"
    assert ("P7", "P4") in loaders.PRIMARY_COMPARISONS
    assert ("P7", "P5") in loaders.PRIMARY_COMPARISONS
    assert ("P7", "P6") in loaders.PRIMARY_COMPARISONS


def test_run_ablations_v2_exposes_B1_to_B4_variants() -> None:
    from src.experiments import run_ablations_v2

    assert tuple(run_ablations_v2.VARIANTS) == ("B1", "B2", "B3", "B4")
    assert run_ablations_v2.SAMPLE_SIZE == 100
    assert run_ablations_v2.SEED == 42


def test_build_resolves_relative_results_dir(monkeypatch, tmp_path) -> None:
    from pathlib import Path
    from src.pipelines.pandarag_v2 import pipeline as p2

    captured = {}

    def _fake_run(spec, question_fn, **kwargs):
        captured["results_file"] = spec.results_file
        return {"ok": True}

    monkeypatch.setattr(p2, "run_pipeline", _fake_run)
    p2.build(dataset="hotpotqa", limit=1, results_dir=Path("results/pandarag_v2/pilot"), quiet=True)
    assert captured["results_file"].is_absolute()
    assert captured["results_file"].is_relative_to(config.REPO_ROOT)
