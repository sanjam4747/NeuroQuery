"""Central RAG Orchestrator coordinating retrieval, context engineering, LLM inference, and citation verification."""

import asyncio
import time
from typing import Any, Dict, List, Optional
import uuid
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import logger
from app.schemas.rag import (
    ClaimContextDivergence,
    RAGCitationItem,
    RAGClaimItem,
    RAGClaimVerificationItem,
    RAGClaimVerificationSummary,
    RAGDiagnostics,
    RAGGenerationMetadata,
    RAGQueryRequest,
    RAGQueryResponse,
    VerifiedEvidencePassage,
)
from app.schemas.retrieval import RetrievalMetadata, RetrievalQueryRequest, RetrievedChunkResult
from app.services.llm.base import GenerationConfig, LLMProvider
from app.services.llm.factory import get_llm_provider
from app.services.rag.citation_validator import CitationValidator, ValidatedCitation, ValidatedClaim
from app.services.rag.context_builder import ContextBuilder, context_builder, estimate_token_count
from app.services.rag.prompt_builder import PromptBuilder
from app.services.rag.semantic_verifier import (
    ClaimVerificationResult,
    ClaimVerifierService,
    NLIPairPrediction,
    NLIServiceStatus,
    VerificationStatus,
    get_claim_verifier_service,
)
from app.services.retrieval import retrieval_service


class RAGOrchestrator:
    """
    Coordinates the complete end-to-end question answering pipeline:
    1. Query normalization and document scope verification
    2. Hybrid Retrieval (Dense Vector + LuceneBM25 + RRF)
    3. Cross-Encoder Reranking
    4. Evidence Selection, Deduplication, and Token-Aware Context Engineering
    5. Grounded Prompt Construction with Prompt-Injection Defenses
    6. LLM Inference via Provider Abstraction
    7. Structured Output Parsing and Citation Verification
    8. Claim-Level Semantic Verification (NLI)
    9. Diagnostic Profiling and Response Assembly
    """

    def __init__(
        self,
        llm_provider: Optional[LLMProvider] = None,
        context_builder_service: Optional[ContextBuilder] = None,
        claim_verifier_service: Optional[ClaimVerifierService] = None,
    ):
        self._custom_provider = llm_provider
        self._context_builder = context_builder_service or context_builder
        self._custom_claim_verifier = claim_verifier_service

    def get_provider(self) -> LLMProvider:
        """Returns the active or injected LLM provider."""
        if self._custom_provider:
            return self._custom_provider
        return get_llm_provider()

    def get_claim_verifier(self) -> ClaimVerifierService:
        """Returns the injected or global singleton ClaimVerifierService."""
        if self._custom_claim_verifier is not None:
            return self._custom_claim_verifier
        return get_claim_verifier_service()

    @staticmethod
    def _to_verified_passage(pred: Optional[NLIPairPrediction]) -> Optional[VerifiedEvidencePassage]:
        """Converts an internal NLIPairPrediction into the API-safe VerifiedEvidencePassage schema."""
        if pred is None:
            return None
        pair = pred.pair
        return VerifiedEvidencePassage(
            premise=pair.premise,
            entailment_score=float(pred.entailment_prob),
            contradiction_score=float(pred.contradiction_prob),
            neutral_score=float(pred.neutral_prob),
            chunk_id=pair.chunk_id,
            document_id=pair.document_id,
            filename=pair.filename,
            segment_index=pair.segment_index,
            total_segments=pair.total_segments,
            char_start=pair.char_start,
            char_end=pair.char_end,
            page_start=pair.page_start,
            page_end=pair.page_end,
            metadata_json=pair.metadata_json,
        )

    @classmethod
    def _to_claim_verification_item(cls, res: ClaimVerificationResult) -> RAGClaimVerificationItem:
        """Converts an internal ClaimVerificationResult into an API-safe RAGClaimVerificationItem."""
        div_schema = None
        if res.context_divergence is not None:
            div_schema = ClaimContextDivergence(
                detected=res.context_divergence.detected,
                differing_categories=list(res.context_divergence.differing_categories),
                support_markers=res.context_divergence.support_markers,
                contradiction_markers=res.context_divergence.contradiction_markers,
                differences=res.context_divergence.differences,
                note=res.context_divergence.note,
            )

        return RAGClaimVerificationItem(
            claim_id=res.claim_id,
            claim_text=res.claim_text,
            status=res.status.value,
            max_support_score=float(res.max_support_score),
            max_contradiction_score=float(res.max_contradiction_score),
            strongest_support=cls._to_verified_passage(res.strongest_support),
            strongest_contradiction=cls._to_verified_passage(res.strongest_contradiction),
            unique_chunk_ids=list(res.unique_chunk_ids),
            unique_document_ids=list(res.unique_document_ids),
            unique_chunk_count=len(res.unique_chunk_ids),
            unique_document_count=len(res.unique_document_ids),
            total_segments_evaluated=len(res.all_predictions),
            context_divergence=div_schema,
            explanation=res.explanation,
            error_message=res.error_message,
        )

    @staticmethod
    def _build_unverified_items(
        claims: List[ValidatedClaim],
        explanation: str,
        error_message: str,
    ) -> List[RAGClaimVerificationItem]:
        """Builds explicit UNVERIFIED outcomes while preserving cited provenance."""
        items: List[RAGClaimVerificationItem] = []
        for idx, claim in enumerate(claims):
            chunk_ids = list(dict.fromkeys(c.chunk_id for c in claim.citations))
            doc_ids = list(dict.fromkeys(c.document_id for c in claim.citations))
            items.append(
                RAGClaimVerificationItem(
                    claim_id=f"C{idx + 1}",
                    claim_text=claim.claim_text,
                    status=VerificationStatus.UNVERIFIED.value,
                    max_support_score=0.0,
                    max_contradiction_score=0.0,
                    strongest_support=None,
                    strongest_contradiction=None,
                    unique_chunk_ids=chunk_ids,
                    unique_document_ids=doc_ids,
                    unique_chunk_count=len(chunk_ids),
                    unique_document_count=len(doc_ids),
                    total_segments_evaluated=0,
                    context_divergence=None,
                    explanation=explanation,
                    error_message=error_message,
                )
            )
        return items

    @staticmethod
    def _compute_status_counts(items: List[RAGClaimVerificationItem]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for item in items:
            counts[item.status] = counts.get(item.status, 0) + 1
        return counts

    async def _verify_claims(
        self,
        claims: List[ValidatedClaim],
        retrieved_chunks: List[RetrievedChunkResult],
    ) -> tuple[RAGClaimVerificationSummary, float]:
        """
        Runs claim-level NLI verification over validated claims and their cited passages.
        Preserves Phase 5 outputs even if verification is disabled or fails.
        """
        verif_start = time.perf_counter()
        verifier = self.get_claim_verifier()

        # Feature flag disabled: do NOT load model or run inference
        if not settings.ENABLE_CLAIM_VERIFICATION or not verifier.is_enabled:
            msg = "Claim verification is disabled (ENABLE_CLAIM_VERIFICATION=False)."
            unverified_items = self._build_unverified_items(
                claims=claims,
                explanation="Claim verification is disabled in configuration.",
                error_message=msg,
            )
            latency_ms = (time.perf_counter() - verif_start) * 1000
            return (
                RAGClaimVerificationSummary(
                    enabled=False,
                    verifier_status=NLIServiceStatus.DISABLED.value,
                    is_ready=False,
                    model_name=verifier.model_name,
                    model_revision=verifier.model_revision,
                    verification_latency_ms=round(latency_ms, 2),
                    total_claims=len(unverified_items),
                    status_counts=self._compute_status_counts(unverified_items),
                    claims=unverified_items,
                    error_message=msg,
                ),
                latency_ms,
            )

        # Empty claim set (e.g. abstention or claimless response): do NOT load model unnecessarily
        if not claims:
            latency_ms = (time.perf_counter() - verif_start) * 1000
            is_failed = verifier.status == NLIServiceStatus.FAILED
            return (
                RAGClaimVerificationSummary(
                    enabled=True,
                    verifier_status=verifier.status.value,
                    is_ready=verifier.is_ready,
                    model_name=verifier.model_name,
                    model_revision=verifier.model_revision,
                    verification_latency_ms=round(latency_ms, 2),
                    total_claims=0,
                    status_counts={},
                    claims=[],
                    error_message=verifier._load_error if is_failed else None,
                ),
                latency_ms,
            )

        # Verifier previously failed to initialize: return UNVERIFIED explicitly
        if verifier.status == NLIServiceStatus.FAILED:
            err_msg = verifier._load_error or "Claim verifier model initialization previously failed."
            logger.error("Skipping claim verification because verifier is in FAILED state: %s", err_msg)
            unverified_items = self._build_unverified_items(
                claims=claims,
                explanation=f"Claim verification unavailable: service initialization failed ({err_msg}).",
                error_message=err_msg,
            )
            latency_ms = (time.perf_counter() - verif_start) * 1000
            return (
                RAGClaimVerificationSummary(
                    enabled=True,
                    verifier_status=NLIServiceStatus.FAILED.value,
                    is_ready=False,
                    model_name=verifier.model_name,
                    model_revision=verifier.model_revision,
                    verification_latency_ms=round(latency_ms, 2),
                    total_claims=len(unverified_items),
                    status_counts=self._compute_status_counts(unverified_items),
                    claims=unverified_items,
                    error_message=err_msg,
                ),
                latency_ms,
            )

        # Map chunk metadata from retrieved_chunks so context divergence markers are retained
        chunk_meta_map: Dict[uuid.UUID, Dict[str, Any]] = {
            c.chunk_id: c.metadata_json for c in retrieved_chunks if getattr(c, "metadata_json", None)
        }

        claims_payload: List[Dict[str, Any]] = []
        for idx, claim in enumerate(claims):
            evidence_list = []
            for cit in claim.citations:
                evidence_list.append(
                    {
                        "text": cit.text_snippet,
                        "chunk_id": cit.chunk_id,
                        "document_id": cit.document_id,
                        "filename": cit.filename,
                        "page_start": cit.page_start,
                        "page_end": cit.page_end,
                        "metadata_json": chunk_meta_map.get(cit.chunk_id),
                    }
                )
            claims_payload.append(
                {
                    "claim_id": f"C{idx + 1}",
                    "claim_text": claim.claim_text,
                    "evidence": evidence_list,
                }
            )

        try:
            results = await asyncio.to_thread(
                verifier.verify_claims,
                claims_payload,
                raise_on_failure=False,
            )
            items = [self._to_claim_verification_item(r) for r in results]
            unverified_errors = [it.error_message for it in items if it.status == VerificationStatus.UNVERIFIED.value and it.error_message]
            summary_err = unverified_errors[0] if unverified_errors else None
            if summary_err:
                logger.warning("Claim verification returned UNVERIFIED outcome(s): %s", summary_err)

            latency_ms = (time.perf_counter() - verif_start) * 1000
            return (
                RAGClaimVerificationSummary(
                    enabled=True,
                    verifier_status=verifier.status.value,
                    is_ready=verifier.is_ready,
                    model_name=verifier.model_name,
                    model_revision=verifier.model_revision,
                    verification_latency_ms=round(latency_ms, 2),
                    total_claims=len(items),
                    status_counts=self._compute_status_counts(items),
                    claims=items,
                    error_message=summary_err,
                ),
                latency_ms,
            )

        except Exception as exc:
            logger.error(
                "Claim verification failed unexpectedly; preserving Phase 5 answer and returning UNVERIFIED claims: %s",
                exc,
                exc_info=True,
            )
            err_msg = str(exc)
            unverified_items = self._build_unverified_items(
                claims=claims,
                explanation=f"Claim verification failed during execution: {err_msg}",
                error_message=err_msg,
            )
            latency_ms = (time.perf_counter() - verif_start) * 1000
            return (
                RAGClaimVerificationSummary(
                    enabled=True,
                    verifier_status=verifier.status.value,
                    is_ready=verifier.is_ready,
                    model_name=verifier.model_name,
                    model_revision=verifier.model_revision,
                    verification_latency_ms=round(latency_ms, 2),
                    total_claims=len(unverified_items),
                    status_counts=self._compute_status_counts(unverified_items),
                    claims=unverified_items,
                    error_message=err_msg,
                ),
                latency_ms,
            )

    async def answer_question(
        self,
        db: Session,
        request: RAGQueryRequest,
    ) -> RAGQueryResponse:
        """
        Executes the full RAG pipeline asynchronously without blocking the event loop.
        """
        overall_start = time.perf_counter()
        question = request.question.strip()

        # Step 1: Query Validation & Normalization
        val_start = time.perf_counter()
        if not question:
            raise ValueError("Question cannot be empty.")

        q_tokens = estimate_token_count(question)
        if q_tokens > 1000:
            raise ValueError(f"Question exceeds maximum allowed input token capacity (estimated {q_tokens} tokens > 1000 limit).")

        val_latency_ms = (time.perf_counter() - val_start) * 1000

        # Step 2: Hybrid Retrieval and Cross-Encoder Reranking (executed in threadpool to prevent event loop blocking)
        retrieval_start = time.perf_counter()
        retrieval_req = RetrievalQueryRequest(
            query=question,
            top_k=request.top_k or settings.RAG_MAX_EVIDENCE_CHUNKS,
            document_ids=request.document_ids,
            enable_reranking=request.enable_reranking,
            similarity_threshold=request.similarity_threshold,
        )

        retrieval_response = await asyncio.to_thread(
            retrieval_service.search,
            db=db,
            request=retrieval_req,
        )
        retrieval_latency_ms = (time.perf_counter() - retrieval_start) * 1000
        retrieved_chunks = retrieval_response.results

        # Fast-Path: Early Abstention if zero candidates found in the corpus
        if not retrieved_chunks:
            claim_verification, verif_latency_ms = await self._verify_claims(
                claims=[],
                retrieved_chunks=[],
            )
            total_time_ms = (time.perf_counter() - overall_start) * 1000
            provider = self.get_provider()
            logger.info("Zero retrieval candidates found for question '%s'. Returning early abstention.", question[:30])

            diagnostics = RAGDiagnostics(
                query_validation_ms=round(val_latency_ms, 2),
                retrieval_latency_ms=round(retrieval_latency_ms, 2),
                context_building_ms=0.0,
                inference_latency_ms=0.0,
                citation_validation_ms=0.0,
                claim_verification_ms=round(verif_latency_ms, 2),
                total_latency_ms=round(total_time_ms, 2),
                evidence_chunks_retrieved=0,
                evidence_chunks_selected=0,
                context_tokens_used=0,
            )

            gen_meta = RAGGenerationMetadata(
                provider=provider.provider_name,
                model=provider.model_name,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                generation_latency_ms=0.0,
            )

            return RAGQueryResponse(
                question=question,
                answer="No relevant document passages were found in the selected collection to answer this question.",
                is_answered=False,
                claims=[],
                citations=[],
                evidence_sources=[],
                insufficient_evidence_reason="No matching text passages were retrieved from the document corpus.",
                invalid_citation_ids=[],
                parsing_status="valid_abstention",
                retrieval_metadata=retrieval_response.retrieval_metadata,
                generation_metadata=gen_meta,
                diagnostics=diagnostics,
                claim_verification=claim_verification,
            )

        # Step 3: Evidence Selection, Deduplication, and Token-Aware Context Engineering
        ctx_start = time.perf_counter()
        system_prompt = PromptBuilder.get_system_prompt()
        max_out = request.max_output_tokens or settings.LLM_MAX_OUTPUT_TOKENS

        context_result = self._context_builder.build_context(
            retrieved_chunks=retrieved_chunks,
            question=question,
            system_prompt=system_prompt,
            max_output_tokens=max_out,
        )
        ctx_latency_ms = (time.perf_counter() - ctx_start) * 1000

        # If context budget could accommodate zero evidence
        if not context_result.sources:
            claim_verification, verif_latency_ms = await self._verify_claims(
                claims=[],
                retrieved_chunks=retrieved_chunks,
            )
            total_time_ms = (time.perf_counter() - overall_start) * 1000
            provider = self.get_provider()
            logger.warning("Context builder selected 0 sources due to budget limit for question '%s'", question[:30])

            diagnostics = RAGDiagnostics(
                query_validation_ms=round(val_latency_ms, 2),
                retrieval_latency_ms=round(retrieval_latency_ms, 2),
                context_building_ms=round(ctx_latency_ms, 2),
                inference_latency_ms=0.0,
                citation_validation_ms=0.0,
                claim_verification_ms=round(verif_latency_ms, 2),
                total_latency_ms=round(total_time_ms, 2),
                evidence_chunks_retrieved=len(retrieved_chunks),
                evidence_chunks_selected=0,
                context_tokens_used=0,
            )

            gen_meta = RAGGenerationMetadata(
                provider=provider.provider_name,
                model=provider.model_name,
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                generation_latency_ms=0.0,
            )

            return RAGQueryResponse(
                question=question,
                answer="The available model context budget was insufficient to include evidence passages for this question.",
                is_answered=False,
                claims=[],
                citations=[],
                evidence_sources=[],
                insufficient_evidence_reason="Context budget exhausted by input prompt and output token reservation.",
                invalid_citation_ids=[],
                parsing_status="valid_abstention",
                retrieval_metadata=retrieval_response.retrieval_metadata,
                generation_metadata=gen_meta,
                diagnostics=diagnostics,
                claim_verification=claim_verification,
            )

        # Step 4: Grounded Prompt Construction
        user_prompt = PromptBuilder.build_user_prompt(
            question=question,
            formatted_context=context_result.formatted_context,
        )
        json_schema = PromptBuilder.get_json_schema()

        # Step 5: LLM Generation via Provider Abstraction
        inf_start = time.perf_counter()
        provider = self.get_provider()
        gen_config = GenerationConfig(
            temperature=request.temperature if request.temperature is not None else settings.LLM_TEMPERATURE,
            max_tokens=max_out,
            timeout_seconds=settings.LLM_REQUEST_TIMEOUT_SECONDS,
        )

        gen_result = await provider.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            json_schema=json_schema,
            config=gen_config,
        )
        inf_latency_ms = (time.perf_counter() - inf_start) * 1000

        # Step 6: Structured Response Parsing and Citation Verification
        cit_start = time.perf_counter()
        validation_res = CitationValidator.parse_and_validate(
            raw_output=gen_result.raw_text,
            source_map=context_result.source_map,
        )

        # Persistence check: verify cited chunks actually exist in database
        validation_res = CitationValidator.verify_chunk_persistence(
            db=db,
            result=validation_res,
        )
        cit_latency_ms = (time.perf_counter() - cit_start) * 1000

        # Step 6.5: Claim-Level Semantic Verification (NLI)
        claim_verification, verif_latency_ms = await self._verify_claims(
            claims=validation_res.claims,
            retrieved_chunks=retrieved_chunks,
        )

        total_latency_ms = (time.perf_counter() - overall_start) * 1000

        # Step 7: Map to API Schemas
        def to_citation_item(c: ValidatedCitation) -> RAGCitationItem:
            return RAGCitationItem(
                source_id=c.source_id,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                page_start=c.page_start,
                page_end=c.page_end,
                text_snippet=c.text_snippet,
                dense_score=c.dense_score,
                bm25_score=c.bm25_score,
                rrf_score=c.rrf_score,
                reranker_score=c.reranker_score,
                final_rank=c.final_rank,
            )

        citation_items = [to_citation_item(c) for c in validation_res.citations]
        evidence_items = [to_citation_item(c) for c in validation_res.evidence_sources]

        claim_items: List[RAGClaimItem] = []
        for claim in validation_res.claims:
            claim_items.append(
                RAGClaimItem(
                    claim_text=claim.claim_text,
                    citation_ids=claim.citation_ids,
                    citations=[to_citation_item(c) for c in claim.citations],
                    is_supported=claim.is_supported,
                    unsupported_citation_ids=claim.unsupported_citation_ids,
                )
            )

        diagnostics = RAGDiagnostics(
            query_validation_ms=round(val_latency_ms, 2),
            retrieval_latency_ms=round(retrieval_latency_ms, 2),
            context_building_ms=round(ctx_latency_ms, 2),
            inference_latency_ms=round(inf_latency_ms, 2),
            citation_validation_ms=round(cit_latency_ms, 2),
            claim_verification_ms=round(verif_latency_ms, 2),
            total_latency_ms=round(total_latency_ms, 2),
            evidence_chunks_retrieved=len(retrieved_chunks),
            evidence_chunks_selected=len(context_result.sources),
            context_tokens_used=context_result.total_context_tokens,
        )

        gen_meta = RAGGenerationMetadata(
            provider=provider.provider_name,
            model=gen_result.model,
            prompt_tokens=gen_result.prompt_tokens,
            completion_tokens=gen_result.completion_tokens,
            total_tokens=gen_result.total_tokens,
            generation_latency_ms=round(gen_result.duration_ms, 2),
        )

        return RAGQueryResponse(
            question=question,
            answer=validation_res.answer,
            is_answered=validation_res.is_answered,
            claims=claim_items,
            citations=citation_items,
            evidence_sources=evidence_items,
            insufficient_evidence_reason=validation_res.insufficient_evidence_reason,
            invalid_citation_ids=validation_res.invalid_citation_ids,
            parsing_status=validation_res.parsing_status,
            retrieval_metadata=retrieval_response.retrieval_metadata,
            generation_metadata=gen_meta,
            diagnostics=diagnostics,
            claim_verification=claim_verification,
        )


# Singleton instance
rag_orchestrator = RAGOrchestrator()
