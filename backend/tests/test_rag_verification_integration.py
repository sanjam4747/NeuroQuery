"""Integration and unit tests for Phase 6.1 Task 4: RAG Orchestrator Claim Verification Integration."""

import asyncio
import json
import threading
import time
import uuid
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.orm import Session

from app.main import app
from app.models.chunk import Chunk
from app.models.document import Document
from app.schemas.rag import (
    RAGClaimVerificationSummary,
    RAGDiagnostics,
    RAGGenerationMetadata,
    RAGQueryRequest,
    RAGQueryResponse,
)
from app.schemas.retrieval import RetrievalMetadata
from app.services.embeddings import embedding_service
from app.services.llm.factory import set_default_llm_provider
from app.services.llm.mock_provider import MockLLMProvider
from app.services.rag.orchestrator import RAGOrchestrator
from app.services.rag.semantic_verifier import (
    ClaimVerifierService,
    NLIClassIndexMap,
    NLIInferenceError,
    NLIServiceStatus,
    VerificationStatus,
    get_claim_verifier_service,
)
from tests.test_semantic_verifier import MockFastTokenizer


def _seed_two_chunk_corpus(db: Session) -> tuple[Document, Chunk, Chunk]:
    """Seeds one document with two distinct chunks carrying metadata_json."""
    doc = Document(
        id=uuid.uuid4(),
        filename="rag_verify_guide.pdf",
        original_filename="rag_verify_guide.pdf",
        file_type="pdf",
        file_size=1024,
        storage_path="storage/rag_verify_guide.pdf",
        status="completed",
        embedding_status="completed",
    )
    db.add(doc)
    db.flush()

    text1 = "Hybrid search combines dense vector search with sparse BM25 retrieval."
    text2 = "Reciprocal rank fusion uses constant k=60 to merge candidate lists."

    c1 = Chunk(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        text=text1,
        character_count=len(text1),
        page_start=2,
        page_end=2,
        metadata_json={"version": "2.0", "section": "retrieval"},
        embedding=embedding_service.embed_text(text1),
        embedding_model="BAAI/bge-small-en-v1.5",
    )
    c2 = Chunk(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=1,
        text=text2,
        character_count=len(text2),
        page_start=5,
        page_end=6,
        metadata_json={"year": 2025, "section": "fusion"},
        embedding=embedding_service.embed_text(text2),
        embedding_model="BAAI/bge-small-en-v1.5",
    )
    db.add_all([c1, c2])
    db.commit()
    db.refresh(doc)
    db.refresh(c1)
    db.refresh(c2)
    return doc, c1, c2


def _make_mocked_verifier() -> ClaimVerifierService:
    """Creates an isolated ClaimVerifierService with mocked model and fast tokenizer (no weights downloaded)."""
    srv = ClaimVerifierService()
    srv._status = NLIServiceStatus.READY
    srv._tokenizer = MockFastTokenizer()
    srv._class_map = NLIClassIndexMap(contradiction_idx=0, entailment_idx=1, neutral_idx=2)
    srv._device = "cpu"
    srv._model = MagicMock()
    return srv


@pytest.mark.asyncio
async def test_rag_end_to_end_verification_distinct_claims_and_provenance(test_db: Session):
    """
    Verifies end-to-end orchestrator integration with mocked NLI logits:
    - Each claim is verified strictly against its own cited passage(s), not unrelated chunks.
    - Metadata, document ID, chunk ID, and page provenance are preserved.
    - Phase 5 citation validity remains distinct from NLI semantic status.
    """
    doc, chunk1, chunk2 = _seed_two_chunk_corpus(test_db)

    def custom_llm(_prompt: str) -> str:
        return json.dumps(
            {
                "answer": "Hybrid search combines dense vector and sparse BM25 search [S1]. Fusion uses constant k=100 [S2].",
                "is_answered": True,
                "claims": [
                    {
                        "claim_text": "Hybrid search combines dense vector and sparse BM25 retrieval.",
                        "citation_ids": ["S1"],
                    },
                    {
                        "claim_text": "Reciprocal rank fusion uses constant k=100.",
                        "citation_ids": ["S2"],
                    },
                ],
                "insufficient_evidence_reason": None,
            }
        )

    mock_llm = MockLLMProvider(mock_response_generator=custom_llm)
    verifier = _make_mocked_verifier()

    observed_inputs: List[List[tuple[str, str]]] = []

    def inspect_predict(inputs, **kwargs):
        observed_inputs.append(list(inputs))
        # Return ENTAILED for pair 0 (S1) and CONTRADICTED for pair 1 (S2)
        return np.array(
            [
                [0.03, 0.92, 0.05],  # S1: entailment=0.92
                [0.88, 0.04, 0.08],  # S2: contradiction=0.88
            ],
            dtype=np.float32,
        )

    verifier._model.predict.side_effect = inspect_predict

    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
    req = RAGQueryRequest(
        question="How do hybrid search and RRF work?",
        document_ids=[doc.id],
        top_k=5,
        enable_reranking=False,
    )

    resp = await orchestrator.answer_question(db=test_db, request=req)

    # Phase 5 citation validation preserved: BOTH claims have valid DB citations
    assert resp.is_answered is True
    assert len(resp.claims) == 2
    assert resp.claims[0].is_supported is True
    assert resp.claims[1].is_supported is True

    # Strictly 2 NLI pairs (one per claim-cited-chunk edge, NOT cross-product of 2x2=4!)
    assert len(observed_inputs) == 1
    assert len(observed_inputs[0]) == 2
    premise_0, hypo_0 = observed_inputs[0][0]
    premise_1, hypo_1 = observed_inputs[0][1]
    assert "dense vector" in premise_0 and "k=60" not in premise_0
    assert "k=60" in premise_1 and "dense vector" not in premise_1
    assert "Hybrid search" in hypo_0
    assert "k=100" in hypo_1

    # Phase 6.1 verification summary assertions
    cv = resp.claim_verification
    assert cv is not None
    assert cv.enabled is True
    assert cv.verifier_status == "ready"
    assert cv.is_ready is True
    assert cv.total_claims == 2
    assert cv.status_counts == {"entailed": 1, "contradicted": 1}
    assert resp.diagnostics.claim_verification_ms >= 0.0

    # Claim 1: ENTAILED (despite same Phase 5 citation validity flag is_supported=True)
    c1_expected_chunk_id = resp.claims[0].citations[0].chunk_id
    c2_expected_chunk_id = resp.claims[1].citations[0].chunk_id
    assert c1_expected_chunk_id != c2_expected_chunk_id

    c1_ver = cv.claims[0]
    assert c1_ver.claim_id == "C1"
    assert c1_ver.status == VerificationStatus.ENTAILED.value
    assert c1_ver.max_support_score == pytest.approx(0.92, abs=1e-4)
    assert c1_ver.strongest_support is not None
    assert c1_ver.strongest_support.chunk_id == c1_expected_chunk_id
    assert c1_ver.strongest_support.chunk_id != c2_expected_chunk_id
    assert c1_ver.unique_chunk_ids == [c1_expected_chunk_id]
    assert c1_ver.strongest_support.document_id == doc.id
    assert c1_ver.strongest_support.filename == "rag_verify_guide.pdf"
    assert c1_ver.strongest_support.page_start == resp.claims[0].citations[0].page_start
    assert c1_ver.strongest_support.metadata_json is not None

    # Claim 2: CONTRADICTED even though Phase 5 citation validity was is_supported=True
    c2_ver = cv.claims[1]
    assert c2_ver.claim_id == "C2"
    assert c2_ver.status == VerificationStatus.CONTRADICTED.value
    assert c2_ver.max_contradiction_score == pytest.approx(0.88, abs=1e-4)
    assert c2_ver.strongest_contradiction is not None
    assert c2_ver.strongest_contradiction.chunk_id == c2_expected_chunk_id
    assert c2_ver.strongest_contradiction.chunk_id != c1_expected_chunk_id
    assert c2_ver.unique_chunk_ids == [c2_expected_chunk_id]
    assert c2_ver.strongest_contradiction.document_id == doc.id
    assert c2_ver.strongest_contradiction.page_start == resp.claims[1].citations[0].page_start

    # JSON serialization produces pure primitives without Python-specific internal objects
    serialized = resp.model_dump(mode="json")
    json_str = json.dumps(serialized)
    roundtrip = json.loads(json_str)
    assert roundtrip["claim_verification"]["status_counts"] == {"entailed": 1, "contradicted": 1}


@pytest.mark.asyncio
async def test_uncited_or_hallucinated_claim_receives_insufficient_evidence(test_db: Session):
    """Claims citing only non-existent tags receive 0 evidence passages -> INSUFFICIENT_EVIDENCE (not unrelated chunks)."""
    doc, _, _ = _seed_two_chunk_corpus(test_db)

    mock_llm = MockLLMProvider()
    mock_llm.simulate_hallucinated_citation = True
    verifier = _make_mocked_verifier()

    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
    req = RAGQueryRequest(
        question="Does hybrid search scale linearly?",
        document_ids=[doc.id],
        top_k=5,
        enable_reranking=False,
    )

    resp = await orchestrator.answer_question(db=test_db, request=req)

    # Phase 5 invalidated [S99]
    assert resp.invalid_citation_ids == ["S99"]
    assert resp.claims[0].is_supported is False

    # Verifier must NOT run against unrelated retrieved chunks; yields INSUFFICIENT_EVIDENCE
    verifier._model.predict.assert_not_called()
    cv = resp.claim_verification
    assert cv is not None
    assert cv.total_claims == 1
    assert cv.claims[0].status == VerificationStatus.INSUFFICIENT_EVIDENCE.value


@pytest.mark.asyncio
async def test_disabled_claim_verification_never_loads_model_and_returns_unverified(test_db: Session):
    """When ENABLE_CLAIM_VERIFICATION=False, model is never loaded and explicit UNVERIFIED is returned."""
    doc, chunk1, _ = _seed_two_chunk_corpus(test_db)

    def single_claim_llm(_prompt: str) -> str:
        return json.dumps(
            {
                "answer": "Hybrid search uses dense and BM25 search [S1].",
                "is_answered": True,
                "claims": [
                    {
                        "claim_text": "Hybrid search uses dense and BM25 search.",
                        "citation_ids": ["S1"],
                    }
                ],
                "insufficient_evidence_reason": None,
            }
        )

    mock_llm = MockLLMProvider(mock_response_generator=single_claim_llm)
    verifier = ClaimVerifierService()

    with patch("app.core.config.settings.ENABLE_CLAIM_VERIFICATION", False):
        with patch.object(verifier, "load_model") as mock_load:
            orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
            req = RAGQueryRequest(
                question="What does hybrid search use?",
                document_ids=[doc.id],
                top_k=5,
                enable_reranking=False,
            )
            resp = await orchestrator.answer_question(db=test_db, request=req)

            mock_load.assert_not_called()

    # Phase 5 output completely preserved
    assert resp.is_answered is True
    assert len(resp.citations) == 1
    assert resp.claims[0].is_supported is True

    cv = resp.claim_verification
    assert cv is not None
    assert cv.enabled is False
    assert cv.verifier_status == "disabled"
    assert cv.is_ready is False
    assert cv.total_claims == 1
    assert cv.status_counts == {"unverified": 1}
    assert cv.claims[0].status == VerificationStatus.UNVERIFIED.value
    assert len(cv.claims[0].unique_chunk_ids) == 1


@pytest.mark.asyncio
async def test_failed_verifier_returns_unverified_and_preserves_phase5_answer(test_db: Session):
    """When verifier is in FAILED state, claims are marked UNVERIFIED (never NEUTRAL/ENTAILED) and answer is preserved."""
    doc, _, _ = _seed_two_chunk_corpus(test_db)
    mock_llm = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": "Hybrid search uses dense vectors [S1].",
                "is_answered": True,
                "claims": [{"claim_text": "Hybrid search uses dense vectors.", "citation_ids": ["S1"]}],
                "insufficient_evidence_reason": None,
            }
        )
    )
    verifier = _make_mocked_verifier()
    verifier._status = NLIServiceStatus.FAILED
    verifier._load_error = "Simulated NLI model weights missing"

    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
    req = RAGQueryRequest(
        question="What does hybrid search use?",
        document_ids=[doc.id],
        enable_reranking=False,
    )
    resp = await orchestrator.answer_question(db=test_db, request=req)

    # Answer and citation validation preserved
    assert resp.is_answered is True
    assert resp.answer == "Hybrid search uses dense vectors [S1]."
    assert resp.claims[0].is_supported is True

    cv = resp.claim_verification
    assert cv is not None
    assert cv.enabled is True
    assert cv.verifier_status == "failed"
    assert cv.is_ready is False
    assert "weights missing" in (cv.error_message or "")
    assert cv.claims[0].status == VerificationStatus.UNVERIFIED.value
    assert cv.claims[0].status != VerificationStatus.NEUTRAL.value
    assert cv.claims[0].status != VerificationStatus.INSUFFICIENT_EVIDENCE.value


@pytest.mark.asyncio
async def test_inference_exception_handled_safely_returns_unverified(test_db: Session):
    """Inference exceptions during verify_claims do not crash the RAG request and return UNVERIFIED."""
    doc, _, _ = _seed_two_chunk_corpus(test_db)
    mock_llm = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": "Hybrid search uses dense vectors [S1].",
                "is_answered": True,
                "claims": [{"claim_text": "Hybrid search uses dense vectors.", "citation_ids": ["S1"]}],
                "insufficient_evidence_reason": None,
            }
        )
    )
    verifier = _make_mocked_verifier()
    verifier._model.predict.side_effect = RuntimeError("CPU kernel panic during NLI inference")

    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
    req = RAGQueryRequest(
        question="What does hybrid search use?",
        document_ids=[doc.id],
        enable_reranking=False,
    )
    resp = await orchestrator.answer_question(db=test_db, request=req)

    assert resp.is_answered is True
    assert resp.claims[0].is_supported is True
    cv = resp.claim_verification
    assert cv is not None
    assert cv.claims[0].status == VerificationStatus.UNVERIFIED.value
    assert "CPU kernel panic" in (cv.claims[0].error_message or "")

    # Also test unexpected top-level exception from verifier.verify_claims
    with patch.object(verifier, "verify_claims", side_effect=NLIInferenceError("Unexpected verifier failure")):
        resp2 = await orchestrator.answer_question(db=test_db, request=req)
        assert resp2.is_answered is True
        assert resp2.claim_verification.claims[0].status == VerificationStatus.UNVERIFIED.value
        assert "Unexpected verifier failure" in (resp2.claim_verification.error_message or "")


@pytest.mark.asyncio
async def test_empty_claims_and_abstentions_do_not_load_model(test_db: Session):
    """Early abstention, budget-exhaustion abstention, and LLM abstention do not load the NLI model."""
    verifier = ClaimVerifierService()

    with patch.object(verifier, "load_model") as mock_load:
        orchestrator = RAGOrchestrator(
            llm_provider=MockLLMProvider(),
            claim_verifier_service=verifier,
        )

        # 1. Early abstention (zero retrieved chunks)
        req_empty = RAGQueryRequest(
            question="Anything?",
            document_ids=[uuid.uuid4()],
            enable_reranking=False,
        )
        resp_empty = await orchestrator.answer_question(db=test_db, request=req_empty)
        assert resp_empty.is_answered is False
        assert resp_empty.claim_verification is not None
        assert resp_empty.claim_verification.total_claims == 0
        assert resp_empty.claim_verification.claims == []
        mock_load.assert_not_called()

        # 2. LLM explicit abstention with existing corpus
        doc, _, _ = _seed_two_chunk_corpus(test_db)
        mock_abstain = MockLLMProvider()
        mock_abstain.simulate_insufficient_evidence = True
        orchestrator_abstain = RAGOrchestrator(
            llm_provider=mock_abstain,
            claim_verifier_service=verifier,
        )
        req_abstain = RAGQueryRequest(
            question="Unrelated topic?",
            document_ids=[doc.id],
            enable_reranking=False,
        )
        resp_abstain = await orchestrator_abstain.answer_question(db=test_db, request=req_abstain)
        assert resp_abstain.is_answered is False
        assert resp_abstain.claim_verification.total_claims == 0
        mock_load.assert_not_called()


@pytest.mark.asyncio
async def test_singleton_reused_without_duplicate_model_loading(test_db: Session):
    """Default orchestrator reuses the existing global singleton ClaimVerifierService without reloading."""
    doc, _, _ = _seed_two_chunk_corpus(test_db)
    mock_llm = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": "Hybrid search uses dense vectors [S1].",
                "is_answered": True,
                "claims": [{"claim_text": "Hybrid search uses dense vectors.", "citation_ids": ["S1"]}],
                "insufficient_evidence_reason": None,
            }
        )
    )

    singleton = get_claim_verifier_service()
    orig_status = singleton._status
    orig_model = singleton._model
    orig_tok = singleton._tokenizer
    orig_cmap = singleton._class_map
    orig_dev = singleton._device

    try:
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[0.05, 0.90, 0.05]], dtype=np.float32)

        singleton._status = NLIServiceStatus.READY
        singleton._model = mock_model
        singleton._tokenizer = MockFastTokenizer()
        singleton._class_map = NLIClassIndexMap(contradiction_idx=0, entailment_idx=1, neutral_idx=2)
        singleton._device = "cpu"

        orchestrator = RAGOrchestrator(llm_provider=mock_llm)
        assert orchestrator.get_claim_verifier() is singleton

        req = RAGQueryRequest(
            question="What does hybrid search use?",
            document_ids=[doc.id],
            enable_reranking=False,
        )

        with patch("app.services.rag.semantic_verifier.CrossEncoder") as mock_ce_ctor:
            resp1 = await orchestrator.answer_question(db=test_db, request=req)
            resp2 = await orchestrator.answer_question(db=test_db, request=req)
            mock_ce_ctor.assert_not_called()

        assert resp1.claim_verification.claims[0].status == "entailed"
        assert resp2.claim_verification.claims[0].status == "entailed"
    finally:
        singleton._status = orig_status
        singleton._model = orig_model
        singleton._tokenizer = orig_tok
        singleton._class_map = orig_cmap
        singleton._device = orig_dev


@pytest.mark.asyncio
async def test_retrieval_and_reranking_unchanged_with_verification_toggled(test_db: Session):
    """Retrieval results, retrieval metadata, and evidence_sources are identical whether verification is enabled or disabled."""
    doc, _, _ = _seed_two_chunk_corpus(test_db)
    mock_llm = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": "Hybrid search uses dense vectors [S1].",
                "is_answered": True,
                "claims": [{"claim_text": "Hybrid search uses dense vectors.", "citation_ids": ["S1"]}],
                "insufficient_evidence_reason": None,
            }
        )
    )
    verifier = _make_mocked_verifier()
    verifier._model.predict.return_value = np.array([[0.05, 0.90, 0.05]], dtype=np.float32)
    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)

    req = RAGQueryRequest(
        question="What does hybrid search use?",
        document_ids=[doc.id],
        enable_reranking=False,
    )

    resp_on = await orchestrator.answer_question(db=test_db, request=req)
    with patch("app.core.config.settings.ENABLE_CLAIM_VERIFICATION", False):
        resp_off = await orchestrator.answer_question(db=test_db, request=req)

    assert [s.chunk_id for s in resp_on.evidence_sources] == [s.chunk_id for s in resp_off.evidence_sources]
    assert [s.rrf_score for s in resp_on.evidence_sources] == [s.rrf_score for s in resp_off.evidence_sources]
    assert resp_on.retrieval_metadata.fused_candidates == resp_off.retrieval_metadata.fused_candidates
    assert resp_on.claim_verification.claims[0].status == "entailed"
    assert resp_off.claim_verification.claims[0].status == "unverified"


def test_backward_compatible_schema_instantiation():
    """Pre-Task-4 callers constructing RAGDiagnostics and RAGQueryResponse without verification fields continue to succeed."""
    diag = RAGDiagnostics(
        query_validation_ms=1.0,
        retrieval_latency_ms=10.0,
        context_building_ms=2.0,
        inference_latency_ms=50.0,
        citation_validation_ms=1.0,
        total_latency_ms=64.0,
        evidence_chunks_retrieved=2,
        evidence_chunks_selected=2,
        context_tokens_used=100,
    )
    assert diag.claim_verification_ms == 0.0

    resp = RAGQueryResponse(
        question="Q",
        answer="A",
        is_answered=True,
        claims=[],
        citations=[],
        evidence_sources=[],
        retrieval_metadata=RetrievalMetadata(
            dense_candidates=1,
            bm25_candidates=1,
            fused_candidates=1,
            reranked_candidates=0,
            returned_results=1,
            reranking_enabled=False,
            dense_latency_ms=1.0,
            bm25_latency_ms=1.0,
            rrf_latency_ms=0.5,
            reranker_latency_ms=0.0,
            total_latency_ms=2.5,
        ),
        generation_metadata=RAGGenerationMetadata(
            provider="mock",
            model="mock-v1",
            generation_latency_ms=10.0,
        ),
        diagnostics=diag,
    )
    assert resp.claim_verification is None


@pytest.mark.asyncio
async def test_assistant_ask_api_includes_claim_verification(test_db: Session):
    """End-to-end /api/v1/assistant/ask HTTP test verifying claim_verification JSON structure."""
    from app.db.session import get_db

    doc, _, _ = _seed_two_chunk_corpus(test_db)

    provider = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": "Hybrid search uses dense and BM25 [S1].",
                "is_answered": True,
                "claims": [{"claim_text": "Hybrid search uses dense and BM25.", "citation_ids": ["S1"]}],
                "insufficient_evidence_reason": None,
            }
        )
    )
    set_default_llm_provider(provider)
    app.dependency_overrides[get_db] = lambda: test_db

    singleton = get_claim_verifier_service()
    orig_status = singleton._status
    orig_model = singleton._model
    orig_tok = singleton._tokenizer
    orig_cmap = singleton._class_map
    orig_dev = singleton._device

    try:
        mock_model = MagicMock()
        mock_model.predict.return_value = np.array([[0.02, 0.94, 0.04]], dtype=np.float32)

        singleton._status = NLIServiceStatus.READY
        singleton._model = mock_model
        singleton._tokenizer = MockFastTokenizer()
        singleton._class_map = NLIClassIndexMap(contradiction_idx=0, entailment_idx=1, neutral_idx=2)
        singleton._device = "cpu"

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            res = await client.post(
                "/api/v1/assistant/ask",
                json={
                    "question": "How does hybrid search work?",
                    "document_ids": [str(doc.id)],
                    "top_k": 3,
                    "enable_reranking": False,
                },
            )
        assert res.status_code == 200
        data = res.json()
        assert "claim_verification" in data
        assert data["claim_verification"]["enabled"] is True
        assert data["claim_verification"]["total_claims"] == 1
        assert data["claim_verification"]["claims"][0]["status"] == "entailed"
        assert data["claim_verification"]["claims"][0]["max_support_score"] == pytest.approx(0.94, abs=1e-4)
        assert "claim_verification_ms" in data["diagnostics"]
    finally:
        singleton._status = orig_status
        singleton._model = orig_model
        singleton._tokenizer = orig_tok
        singleton._class_map = orig_cmap
        singleton._device = orig_dev
        set_default_llm_provider(None)
        app.dependency_overrides.clear()


# ===========================================================================
# Phase 6.1 Task 4.1: Hardening Integration, Edge-Case & Concurrency Tests
# ===========================================================================

def _seed_conflicting_version_corpus(db: Session) -> tuple[Document, Chunk, Chunk]:
    """Seeds one document with two passages carrying differing version and year metadata."""
    doc = Document(
        id=uuid.uuid4(),
        filename="release_notes.pdf",
        original_filename="release_notes.pdf",
        file_type="pdf",
        file_size=2048,
        storage_path="storage/release_notes.pdf",
        status="completed",
        embedding_status="completed",
    )
    db.add(doc)
    db.flush()

    text_v1 = "In 2024 release v1.5, cosine similarity threshold filtering is enabled by default."
    text_v2 = "In 2025 release v2.0, cosine similarity threshold filtering is disabled by default."

    c1 = Chunk(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        text=text_v1,
        character_count=len(text_v1),
        page_start=3,
        page_end=3,
        metadata_json={"version": "1.5", "year": 2024},
        embedding=embedding_service.embed_text(text_v1),
        embedding_model="BAAI/bge-small-en-v1.5",
    )
    c2 = Chunk(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=1,
        text=text_v2,
        character_count=len(text_v2),
        page_start=8,
        page_end=8,
        metadata_json={"version": "2.0", "year": 2025},
        embedding=embedding_service.embed_text(text_v2),
        embedding_model="BAAI/bge-small-en-v1.5",
    )
    db.add_all([c1, c2])
    db.commit()
    db.refresh(doc)
    db.refresh(c1)
    db.refresh(c2)
    return doc, c1, c2


@pytest.mark.asyncio
async def test_multi_citation_conflicting_evidence_with_context_divergence_api(test_db: Session):
    """
    One claim citing [S1, S2] with supporting and contradicting passages carrying differing
    version/date metadata yields CONFLICTING_EVIDENCE with populated context_divergence
    preserved in the serialized API response without resolving the conflict.
    """
    from app.db.session import get_db

    doc, c1, c2 = _seed_conflicting_version_corpus(test_db)

    provider = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": "Cosine similarity threshold filtering is enabled by default [S1][S2].",
                "is_answered": True,
                "claims": [
                    {
                        "claim_text": "Cosine similarity threshold filtering is enabled by default.",
                        "citation_ids": ["S1", "S2"],
                    }
                ],
                "insufficient_evidence_reason": None,
            }
        )
    )
    set_default_llm_provider(provider)
    app.dependency_overrides[get_db] = lambda: test_db

    observed_pairs: List[tuple[str, str]] = []

    def score_conflict_pairs(inputs, **kwargs):
        observed_pairs.extend(inputs)
        rows = []
        for premise, _hypo in inputs:
            if "enabled by default" in premise:
                rows.append([0.04, 0.91, 0.05])  # Entailment
            else:
                rows.append([0.89, 0.05, 0.06])  # Contradiction
        return np.array(rows, dtype=np.float32)

    verifier = _make_mocked_verifier()
    verifier._model.predict.side_effect = score_conflict_pairs

    try:
        with patch("app.services.rag.orchestrator.get_claim_verifier_service", return_value=verifier):
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                res = await client.post(
                    "/api/v1/assistant/ask",
                    json={
                        "question": "Is cosine similarity threshold filtering enabled by default?",
                        "document_ids": [str(doc.id)],
                        "top_k": 5,
                        "enable_reranking": False,
                    },
                )

        assert res.status_code == 200
        data = res.json()

        # Both citations must reach NLI verifier
        assert len(observed_pairs) == 2

        cv = data["claim_verification"]
        assert cv["status_counts"] == {"conflicting_evidence": 1}
        claim_ver = cv["claims"][0]
        assert claim_ver["status"] == VerificationStatus.CONFLICTING_EVIDENCE.value
        assert claim_ver["max_support_score"] == pytest.approx(0.91, abs=1e-4)
        assert claim_ver["max_contradiction_score"] == pytest.approx(0.89, abs=1e-4)

        supp = claim_ver["strongest_support"]
        contra = claim_ver["strongest_contradiction"]
        assert supp["chunk_id"] == str(c1.id)
        assert supp["page_start"] == 3
        assert supp["metadata_json"] == {"version": "1.5", "year": 2024}
        assert contra["chunk_id"] == str(c2.id)
        assert contra["page_start"] == 8
        assert contra["metadata_json"] == {"version": "2.0", "year": 2025}

        div = claim_ver["context_divergence"]
        assert div is not None
        assert div["detected"] is True
        assert set(div["differing_categories"]) == {"date", "version"}
        assert "does not automatically resolve the conflict" in div["note"]
    finally:
        set_default_llm_provider(None)
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_budget_exhaustion_abstention_never_loads_model_or_infers(test_db: Session):
    """Real retrieval hits combined with max_output_tokens=4096 trigger budget exhaustion without loading NLI."""
    doc, _, _ = _seed_two_chunk_corpus(test_db)
    verifier = ClaimVerifierService()
    mock_llm = MockLLMProvider()

    with patch.object(verifier, "load_model") as mock_load, \
         patch.object(verifier, "verify_claims") as mock_verify:
        orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
        req = RAGQueryRequest(
            question="How does hybrid search work?",
            document_ids=[doc.id],
            top_k=5,
            enable_reranking=False,
            max_output_tokens=4096,  # Exhausts 4096 window together with system/question/safety overhead
        )
        resp = await orchestrator.answer_question(db=test_db, request=req)

    mock_load.assert_not_called()
    mock_verify.assert_not_called()
    assert mock_llm.call_count == 0
    assert resp.is_answered is False
    assert resp.parsing_status == "valid_abstention"
    assert resp.diagnostics.evidence_chunks_retrieved >= 1
    assert resp.diagnostics.evidence_chunks_selected == 0
    assert resp.claim_verification is not None
    assert resp.claim_verification.total_claims == 0
    assert resp.claim_verification.claims == []


@pytest.mark.asyncio
async def test_partial_per_claim_failure_preserves_valid_claim(test_db: Session):
    """If C1 succeeds and C2 exceeds the 70-token NLI hypothesis limit, C1 stays ENTAILED while C2 is UNVERIFIED."""
    doc, _, _ = _seed_two_chunk_corpus(test_db)
    oversized_claim = " ".join(f"w{i}" for i in range(85))  # > 70 tokens

    mock_llm = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": f"Hybrid search uses dense vectors [S1]. {oversized_claim} [S2].",
                "is_answered": True,
                "claims": [
                    {"claim_text": "Hybrid search uses dense vectors.", "citation_ids": ["S1"]},
                    {"claim_text": oversized_claim, "citation_ids": ["S2"]},
                ],
                "insufficient_evidence_reason": None,
            }
        )
    )
    verifier = _make_mocked_verifier()
    verifier._model.predict.return_value = np.array([[0.03, 0.91, 0.06]], dtype=np.float32)

    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
    req = RAGQueryRequest(
        question="Explain hybrid search and fusion.",
        document_ids=[doc.id],
        top_k=5,
        enable_reranking=False,
    )
    resp = await orchestrator.answer_question(db=test_db, request=req)

    assert resp.is_answered is True
    cv = resp.claim_verification
    assert cv is not None
    assert cv.total_claims == 2
    assert cv.claims[0].claim_id == "C1"
    assert cv.claims[0].status == VerificationStatus.ENTAILED.value
    assert cv.claims[0].max_support_score == pytest.approx(0.91, abs=1e-4)

    assert cv.claims[1].claim_id == "C2"
    assert cv.claims[1].status == VerificationStatus.UNVERIFIED.value
    assert "exceeds reserved budget" in (cv.claims[1].error_message or "")


@pytest.mark.asyncio
async def test_deleted_chunk_purged_before_verification(test_db: Session):
    """A chunk deleted after retrieval is purged by verify_chunk_persistence() and never sent to NLI verifier."""
    doc, c1, c2 = _seed_two_chunk_corpus(test_db)

    def generate_and_delete_c2(_prompt: str) -> str:
        # Simulate deletion of c2 occurring before persistence verification
        obj = test_db.get(Chunk, c2.id)
        if obj is not None:
            test_db.delete(obj)
            test_db.commit()
        return json.dumps(
            {
                "answer": "Hybrid search uses dense vectors [S1] and RRF uses k=60 [S2].",
                "is_answered": True,
                "claims": [
                    {"claim_text": "Claim about first passage.", "citation_ids": ["S1"]},
                    {"claim_text": "Claim about deleted passage.", "citation_ids": ["S2"]},
                ],
                "insufficient_evidence_reason": None,
            }
        )

    mock_llm = MockLLMProvider(mock_response_generator=generate_and_delete_c2)
    verifier = _make_mocked_verifier()
    seen_premises: List[str] = []

    def inspect_predict(inputs, **kwargs):
        seen_premises.extend(p for p, _h in inputs)
        return np.array([[0.04, 0.91, 0.05] for _ in inputs], dtype=np.float32)

    verifier._model.predict.side_effect = inspect_predict

    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
    req = RAGQueryRequest(
        question="How do hybrid search and RRF work?",
        document_ids=[doc.id],
        top_k=5,
        enable_reranking=False,
    )
    resp = await orchestrator.answer_question(db=test_db, request=req)

    # Deleted chunk must NOT appear in verified NLI inputs
    assert len(seen_premises) == 1
    assert c2.text not in seen_premises

    # Identify which claim had c2 vs surviving chunk
    statuses_by_idx = [c.status for c in resp.claim_verification.claims]
    assert sorted(statuses_by_idx) == [
        VerificationStatus.ENTAILED.value,
        VerificationStatus.INSUFFICIENT_EVIDENCE.value,
    ]
    assert len(resp.invalid_citation_ids) == 1


@pytest.mark.asyncio
async def test_duplicate_citation_tags_deduplicated_before_verification(test_db: Session):
    """Duplicate tags like ['S1', 'S1'] generate only one NLI pair and count 1 unique chunk/document."""
    doc, _, _ = _seed_two_chunk_corpus(test_db)
    mock_llm = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": "Hybrid search uses dense vectors [S1][S1].",
                "is_answered": True,
                "claims": [
                    {"claim_text": "Hybrid search uses dense vectors.", "citation_ids": ["S1", "S1"]},
                ],
                "insufficient_evidence_reason": None,
            }
        )
    )
    verifier = _make_mocked_verifier()
    verifier._model.predict.return_value = np.array([[0.04, 0.91, 0.05]], dtype=np.float32)

    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
    req = RAGQueryRequest(
        question="What does hybrid search use?",
        document_ids=[doc.id],
        top_k=5,
        enable_reranking=False,
    )
    resp = await orchestrator.answer_question(db=test_db, request=req)

    assert resp.claims[0].citation_ids == ["S1"]
    assert verifier._model.predict.call_count == 1
    passed_inputs = verifier._model.predict.call_args[0][0]
    assert len(passed_inputs) == 1

    c_ver = resp.claim_verification.claims[0]
    assert c_ver.total_segments_evaluated == 1
    assert c_ver.unique_chunk_count == 1
    assert c_ver.unique_document_count == 1


@pytest.mark.asyncio
async def test_concurrent_rag_requests_do_not_block_event_loop_and_respect_semaphore(test_db: Session):
    """
    Concurrent answer_question() calls offload CPU NLI execution via asyncio.to_thread without
    blocking event-loop coroutines and respect the verifier's concurrency semaphore limit.
    """
    doc, _, _ = _seed_two_chunk_corpus(test_db)
    mock_llm = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": "Hybrid search uses dense vectors [S1].",
                "is_answered": True,
                "claims": [{"claim_text": "Hybrid search uses dense vectors.", "citation_ids": ["S1"]}],
                "insufficient_evidence_reason": None,
            }
        )
    )

    verifier = ClaimVerifierService(max_concurrent_requests=2)
    verifier._status = NLIServiceStatus.READY
    verifier._tokenizer = MockFastTokenizer()
    verifier._class_map = NLIClassIndexMap(contradiction_idx=0, entailment_idx=1, neutral_idx=2)
    verifier._device = "cpu"
    verifier._model = MagicMock()

    state_lock = threading.Lock()
    in_flight = 0
    max_in_flight = 0
    two_active_event = threading.Event()
    release_workers_event = threading.Event()

    def controlled_predict(inputs, **kwargs):
        nonlocal in_flight, max_in_flight
        with state_lock:
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            if in_flight == 2:
                two_active_event.set()
        release_workers_event.wait(timeout=5.0)
        with state_lock:
            in_flight -= 1
        return np.array([[0.05, 0.90, 0.05] for _ in inputs], dtype=np.float32)

    verifier._model.predict.side_effect = controlled_predict

    # Prepare retrieval mock so concurrent threads do not share one SQLite session concurrently
    from app.schemas.retrieval import RetrievedChunkResult, RetrievalQueryResponse
    fake_chunk = RetrievedChunkResult(
        chunk_id=uuid.uuid4(),
        document_id=doc.id,
        filename=doc.filename,
        text="Hybrid search combines dense vector search with sparse BM25 retrieval.",
        character_count=68,
        page_start=1,
        page_end=1,
        rrf_score=0.03,
        rrf_rank=1,
        final_rank=1,
    )
    fake_retrieval = RetrievalQueryResponse(
        query="q",
        results=[fake_chunk],
        retrieval_metadata=RetrievalMetadata(
            dense_candidates=1,
            bm25_candidates=1,
            fused_candidates=1,
            reranked_candidates=0,
            returned_results=1,
            reranking_enabled=False,
            dense_latency_ms=1.0,
            bm25_latency_ms=1.0,
            rrf_latency_ms=0.5,
            reranker_latency_ms=0.0,
            total_latency_ms=2.5,
        ),
    )

    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
    req = RAGQueryRequest(question="What does hybrid search use?", document_ids=[doc.id], enable_reranking=False)

    with patch("app.services.rag.orchestrator.retrieval_service.search", return_value=fake_retrieval), \
         patch("app.services.rag.citation_validator.CitationValidator.verify_chunk_persistence", side_effect=lambda db, result: result):
        # Launch 3 concurrent requests while semaphore limit is 2
        tasks = [asyncio.create_task(orchestrator.answer_question(db=test_db, request=req)) for _ in range(3)]

        # Wait on threadpool wait inside asyncio.to_thread until 2 workers are simultaneously in predict()
        entered_two = await asyncio.to_thread(two_active_event.wait, 5.0)
        assert entered_two is True

        # Confirm event loop remains completely responsive while 2 NLI threads are blocked
        heartbeat_ran = False

        async def event_loop_heartbeat():
            nonlocal heartbeat_ran
            await asyncio.sleep(0)
            heartbeat_ran = True

        await asyncio.wait_for(event_loop_heartbeat(), timeout=1.0)
        assert heartbeat_ran is True
        assert max_in_flight == 2

        # Release worker threads so queued 3rd request can complete
        release_workers_event.set()
        responses = await asyncio.gather(*tasks)

    assert len(responses) == 3
    assert max_in_flight <= 2
    assert verifier._concurrency_semaphore._value == 2
    assert all(r.claim_verification.claims[0].status == "entailed" for r in responses)


@pytest.mark.asyncio
async def test_semaphore_timeout_returns_unverified_and_preserves_permits(test_db: Session):
    """When semaphore acquisition times out under saturation, claims become UNVERIFIED and permits stay consistent."""
    doc, _, _ = _seed_two_chunk_corpus(test_db)
    mock_llm = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": "Hybrid search uses dense vectors [S1].",
                "is_answered": True,
                "claims": [{"claim_text": "Hybrid search uses dense vectors.", "citation_ids": ["S1"]}],
                "insufficient_evidence_reason": None,
            }
        )
    )

    class ShortTimeoutSemaphore:
        """Wraps a real BoundedSemaphore(1) to test actual acquire timeout cleanly without waiting 60s."""

        def __init__(self):
            self._inner = threading.BoundedSemaphore(1)

        def acquire(self, blocking: bool = True, timeout: float = 60.0) -> bool:
            return self._inner.acquire(blocking=blocking, timeout=0.05)

        def release(self) -> None:
            self._inner.release()

        @property
        def _value(self) -> int:
            return self._inner._value

    verifier = ClaimVerifierService(max_concurrent_requests=1)
    verifier._concurrency_semaphore = ShortTimeoutSemaphore()
    verifier._status = NLIServiceStatus.READY
    verifier._tokenizer = MockFastTokenizer()
    verifier._class_map = NLIClassIndexMap(contradiction_idx=0, entailment_idx=1, neutral_idx=2)
    verifier._device = "cpu"
    verifier._model = MagicMock()

    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
    req = RAGQueryRequest(question="What does hybrid search use?", document_ids=[doc.id], enable_reranking=False)

    # Occupy the sole permit externally
    assert verifier._concurrency_semaphore.acquire() is True
    try:
        resp = await orchestrator.answer_question(db=test_db, request=req)
    finally:
        verifier._concurrency_semaphore.release()

    assert verifier._concurrency_semaphore._value == 1
    assert resp.is_answered is True
    assert resp.claim_verification.claims[0].status == VerificationStatus.UNVERIFIED.value
    assert "timed out waiting for semaphore" in (resp.claim_verification.claims[0].error_message or "")


@pytest.mark.asyncio
async def test_semaphore_permits_released_after_task_cancellation(test_db: Session):
    """Cancelling an in-flight async RAG task does not leak semaphore permits once the worker thread exits."""
    doc, _, _ = _seed_two_chunk_corpus(test_db)
    mock_llm = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": "Hybrid search uses dense vectors [S1].",
                "is_answered": True,
                "claims": [{"claim_text": "Hybrid search uses dense vectors.", "citation_ids": ["S1"]}],
                "insufficient_evidence_reason": None,
            }
        )
    )

    verifier = ClaimVerifierService(max_concurrent_requests=2)
    verifier._status = NLIServiceStatus.READY
    verifier._tokenizer = MockFastTokenizer()
    verifier._class_map = NLIClassIndexMap(contradiction_idx=0, entailment_idx=1, neutral_idx=2)
    verifier._device = "cpu"
    verifier._model = MagicMock()

    entered_predict = threading.Event()
    allow_exit = threading.Event()
    worker_exited = threading.Event()

    def slow_predict(inputs, **kwargs):
        entered_predict.set()
        allow_exit.wait(timeout=5.0)
        worker_exited.set()
        return np.array([[0.05, 0.90, 0.05]], dtype=np.float32)

    verifier._model.predict.side_effect = slow_predict

    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
    req = RAGQueryRequest(question="What does hybrid search use?", document_ids=[doc.id], enable_reranking=False)

    task = asyncio.create_task(orchestrator.answer_question(db=test_db, request=req))
    entered = await asyncio.to_thread(entered_predict.wait, 5.0)
    assert entered is True
    assert verifier._concurrency_semaphore._value == 1

    # Cancel async caller while worker thread holds semaphore inside predict()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Let worker thread complete its finally block cleanly
    allow_exit.set()
    exited = await asyncio.to_thread(worker_exited.wait, 5.0)
    assert exited is True
    # Give worker thread a brief yield to finish executing finally: release()
    for _ in range(50):
        if verifier._concurrency_semaphore._value == 2:
            break
        await asyncio.sleep(0.01)

    assert verifier._concurrency_semaphore._value == 2


@pytest.mark.asyncio
async def test_concurrent_first_requests_initialize_model_once(test_db: Session):
    """Multiple concurrent first requests against an uninitialized service instantiate CrossEncoder exactly once."""
    doc, _, _ = _seed_two_chunk_corpus(test_db)
    mock_llm = MockLLMProvider(
        mock_response_generator=lambda _: json.dumps(
            {
                "answer": "Hybrid search uses dense vectors [S1].",
                "is_answered": True,
                "claims": [{"claim_text": "Hybrid search uses dense vectors.", "citation_ids": ["S1"]}],
                "insufficient_evidence_reason": None,
            }
        )
    )

    from app.schemas.retrieval import RetrievedChunkResult, RetrievalQueryResponse
    fake_chunk = RetrievedChunkResult(
        chunk_id=uuid.uuid4(),
        document_id=doc.id,
        filename=doc.filename,
        text="Hybrid search combines dense vector search with sparse BM25 retrieval.",
        character_count=68,
        page_start=1,
        page_end=1,
        rrf_score=0.03,
        rrf_rank=1,
        final_rank=1,
    )
    fake_retrieval = RetrievalQueryResponse(
        query="q",
        results=[fake_chunk],
        retrieval_metadata=RetrievalMetadata(
            dense_candidates=1,
            bm25_candidates=1,
            fused_candidates=1,
            reranked_candidates=0,
            returned_results=1,
            reranking_enabled=False,
            dense_latency_ms=1.0,
            bm25_latency_ms=1.0,
            rrf_latency_ms=0.5,
            reranker_latency_ms=0.0,
            total_latency_ms=2.5,
        ),
    )

    verifier = ClaimVerifierService()
    assert verifier.status == NLIServiceStatus.UNINITIALIZED

    init_count = 0
    count_lock = threading.Lock()
    mock_model = MagicMock()
    mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
    mock_model.tokenizer = MockFastTokenizer()
    mock_model.predict.return_value = np.array([[0.05, 0.90, 0.05]], dtype=np.float32)

    def slow_ctor(*args, **kwargs):
        nonlocal init_count
        with count_lock:
            init_count += 1
        time.sleep(0.03)
        return mock_model

    orchestrator = RAGOrchestrator(llm_provider=mock_llm, claim_verifier_service=verifier)
    req = RAGQueryRequest(question="What does hybrid search use?", document_ids=[doc.id], enable_reranking=False)

    with patch("app.services.rag.semantic_verifier.CrossEncoder", side_effect=slow_ctor), \
         patch("app.services.rag.orchestrator.retrieval_service.search", return_value=fake_retrieval), \
         patch("app.services.rag.citation_validator.CitationValidator.verify_chunk_persistence", side_effect=lambda db, result: result):
        responses = await asyncio.gather(
            *[orchestrator.answer_question(db=test_db, request=req) for _ in range(4)]
        )

    assert init_count == 1
    assert verifier.status == NLIServiceStatus.READY
    assert all(r.claim_verification.claims[0].status == "entailed" for r in responses)
