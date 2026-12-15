"""Tests for Phase 6.2 Task 3 cross-document candidate generation, filtering, and alignment."""

import math
from typing import Dict, List
from unittest.mock import MagicMock, patch
import uuid
import numpy as np
import pytest
from sqlalchemy import select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.chunk import Chunk
from app.models.document import Document
from app.services.contradiction.candidate_generator import (
    CandidateGeneratorService,
    ContradictionValidationError,
    _BoundedTopKSelector,
    _is_meaningful_statement,
)
from app.services.contradiction.statement_segmenter import StatementSegmenter
from app.services.rag.semantic_verifier import claim_verifier_service
from tests.test_semantic_verifier import MockFastTokenizer


def _unit_vec(weights: List[float], dim: int = 384) -> List[float]:
    """Builds a deterministic L2-normalized 384-d unit vector from low-dimensional basis weights."""
    vec = np.zeros(dim, dtype=np.float32)
    for idx, val in enumerate(weights):
        vec[idx] = float(val)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec.tolist()


def _make_doc(
    db: Session,
    filename: str,
    status: str = "completed",
    embedding_status: str = "completed",
    doc_id: uuid.UUID = None,
) -> Document:
    doc = Document(
        id=doc_id or uuid.uuid4(),
        filename=filename,
        original_filename=filename,
        file_type="txt",
        file_size=100,
        storage_path=f"storage/{filename}",
        status=status,
        embedding_status=embedding_status,
    )
    db.add(doc)
    db.flush()
    return doc


def _make_chunk(
    db: Session,
    doc: Document,
    text: str,
    embedding: List[float] = None,
    chunk_index: int = 0,
    page_start: int = 1,
    page_end: int = 1,
    metadata_json: Dict = None,
) -> Chunk:
    ch = Chunk(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=chunk_index,
        text=text,
        character_count=len(text),
        page_start=page_start,
        page_end=page_end,
        metadata_json=metadata_json or {},
        embedding=embedding,
        embedding_model="BAAI/bge-small-en-v1.5" if embedding is not None else None,
    )
    db.add(ch)
    db.flush()
    return ch


def _make_service(embed_map: Dict[str, List[float]], **kwargs) -> CandidateGeneratorService:
    def _mock_embed_batch(texts: List[str]) -> List[List[float]]:
        out: List[List[float]] = []
        for t in texts:
            if t in embed_map:
                out.append(embed_map[t])
            else:
                # Deterministic orthogonal-ish hash vector if unspecified
                h = abs(hash(t)) % 100 + 10
                out.append(_unit_vec([1.0 if i == h else 0.0 for i in range(120)]))
        return out

    segmenter = StatementSegmenter(tokenizer=MockFastTokenizer())
    return CandidateGeneratorService(
        segmenter=segmenter,
        embed_batch_fn=_mock_embed_batch,
        **kwargs,
    )


class TestCandidateGenerationValidationAndScope:
    """Tests scope resolution, document validation, and empty corpus handling."""

    def test_empty_corpus_returns_empty_result(self, test_db: Session):
        svc = _make_service({})
        res = svc.generate_candidates(test_db, document_ids=None)

        assert res.scope_document_ids == []
        assert res.chunk_candidates == []
        assert res.near_duplicate_decisions == []
        assert res.aligned_statement_pairs == []
        assert res.stats.scope_mode == "corpus"
        assert res.stats.documents_considered == 0

    def test_single_doc_in_corpus_returns_empty_pairs(self, test_db: Session):
        d1 = _make_doc(test_db, "only.txt")
        _make_chunk(test_db, d1, "Only one document exists.", _unit_vec([1.0, 0.0]))
        test_db.commit()

        svc = _make_service({})
        res = svc.generate_candidates(test_db, document_ids=None)

        assert res.chunk_candidates == []
        assert res.aligned_statement_pairs == []
        assert res.stats.documents_considered == 1

    def test_rejects_fewer_than_two_selected_documents(self, test_db: Session):
        d1 = _make_doc(test_db, "a.txt")
        _make_chunk(test_db, d1, "Hello world.", _unit_vec([1.0]))
        test_db.commit()

        svc = _make_service({})
        with pytest.raises(ContradictionValidationError, match="at least 2"):
            svc.generate_candidates(test_db, document_ids=[d1.id])

        # Duplicate identical document ID still counts as 1 distinct doc
        with pytest.raises(ContradictionValidationError, match="at least 2"):
            svc.generate_candidates(test_db, document_ids=[d1.id, d1.id])

    def test_rejects_missing_document_id_and_incomplete_documents(self, test_db: Session):
        d_ok = _make_doc(test_db, "ok.txt")
        _make_chunk(test_db, d_ok, "Completed chunk.", _unit_vec([1.0]))

        d_proc = _make_doc(test_db, "processing.txt", status="processing", embedding_status="pending")
        _make_chunk(test_db, d_proc, "Still extracting.", None)

        d_unembedded = _make_doc(test_db, "no_emb.txt", status="completed", embedding_status="completed")
        _make_chunk(test_db, d_unembedded, "Chunk with emb.", _unit_vec([1.0]), chunk_index=0)
        _make_chunk(test_db, d_unembedded, "Chunk missing emb.", None, chunk_index=1)

        d_emb_pending = _make_doc(test_db, "emb_pending.txt", status="completed", embedding_status="pending")
        _make_chunk(test_db, d_emb_pending, "Has text.", _unit_vec([1.0]))
        test_db.commit()

        svc = _make_service({})

        with pytest.raises(ContradictionValidationError, match="not found"):
            svc.generate_candidates(test_db, document_ids=[d_ok.id, uuid.uuid4()])

        with pytest.raises(ContradictionValidationError, match="status is 'processing'"):
            svc.generate_candidates(test_db, document_ids=[d_ok.id, d_proc.id])

        with pytest.raises(ContradictionValidationError, match="missing embeddings"):
            svc.generate_candidates(test_db, document_ids=[d_ok.id, d_unembedded.id])

        with pytest.raises(ContradictionValidationError, match="embedding_status is 'pending'"):
            svc.generate_candidates(test_db, document_ids=[d_ok.id, d_emb_pending.id])

        # Corpus scope also rejects rather than silently omitting incomplete documents
        with pytest.raises(ContradictionValidationError):
            svc.generate_candidates(test_db, document_ids=None)


class TestChunkCandidateGenerationAndDeduplication:
    """Tests cross-doc pairing, threshold/cap behavior, determinism, near-dup gating, and SQLite/pgvector paths."""

    def test_cross_document_only_and_similarity_threshold_behavior(self, test_db: Session):
        d1 = _make_doc(test_db, "doc1.txt", doc_id=uuid.UUID("a1111111-1111-4111-8111-111111111111"))
        d2 = _make_doc(test_db, "doc2.txt", doc_id=uuid.UUID("b2222222-2222-4222-8222-222222222222"))

        # Two chunks inside doc1 share identical vectors -> MUST NOT be paired against each other
        v_topic_a = _unit_vec([1.0, 0.0, 0.0])
        v_topic_a_similar = _unit_vec([0.9, 0.43589, 0.0])  # cosine with [1,0,0] = 0.90 >= 0.62
        v_orthogonal = _unit_vec([0.0, 0.0, 1.0])          # cosine = 0.0 < 0.62

        c1a = _make_chunk(test_db, d1, "The project deadline is 30 June 2026.", v_topic_a, chunk_index=0)
        _make_chunk(test_db, d1, "Duplicate internal deadline note is 30 June 2026.", v_topic_a, chunk_index=1)

        c2_match = _make_chunk(test_db, d2, "The project deadline is 31 July 2026.", v_topic_a_similar, chunk_index=0)
        _make_chunk(test_db, d2, "Unrelated cafeteria lunch menu details.", v_orthogonal, chunk_index=1)
        test_db.commit()

        s1 = "The project deadline is 30 June 2026."
        s2 = "The project deadline is 31 July 2026."
        svc = _make_service({s1: v_topic_a, s2: v_topic_a_similar})

        res = svc.generate_candidates(test_db, document_ids=[d2.id, d1.id])  # intentionally reversed doc order

        assert res.scope_document_ids == [d1.id, d2.id]
        # Both c1a and d1[1] match c2_match (similarity 0.90), neither matches d1 internal chunks or orthogonal chunk
        for pair in res.chunk_candidates:
            assert pair.chunk_a.document_id != pair.chunk_b.document_id
            assert pair.chunk_a.document_id == d1.id
            assert pair.chunk_b.document_id == d2.id
            assert pair.chunk_b.chunk_id == c2_match.id
            assert pair.cosine_similarity >= 0.62
        assert len(res.chunk_candidates) == 2

    def test_multi_document_caps_truncation_and_determinism(self, test_db: Session):
        docs = [
            _make_doc(test_db, "d1.txt", doc_id=uuid.UUID("a1000000-0000-4000-8000-000000000001")),
            _make_doc(test_db, "d2.txt", doc_id=uuid.UUID("b2000000-0000-4000-8000-000000000002")),
            _make_doc(test_db, "d3.txt", doc_id=uuid.UUID("c3000000-0000-4000-8000-000000000003")),
        ]
        vecs = [
            _unit_vec([1.0, 0.1]),
            _unit_vec([0.99, 0.2]),
            _unit_vec([0.97, 0.3]),
            _unit_vec([0.95, 0.35]),
        ]
        stmt_map = {}
        for idx, doc in enumerate(docs):
            for c_idx in range(3):
                s_one = f"Doc {idx} policy version {c_idx + 1}.0 requires {c_idx + 10} days retention."
                s_two = f"Doc {idx} audit interval rule {c_idx + 1}.0 enforces {c_idx + 20} hours logging."
                txt = f"{s_one} {s_two}"
                v = vecs[(idx + c_idx) % len(vecs)]
                stmt_map[s_one] = v
                stmt_map[s_two] = v
                _make_chunk(
                    test_db,
                    doc,
                    txt,
                    v,
                    chunk_index=c_idx,
                )
        test_db.commit()

        svc = _make_service(stmt_map)
        res1 = svc.generate_candidates(
            test_db,
            document_ids=[docs[2].id, docs[0].id, docs[1].id],
            max_chunk_pairs_per_doc=2,
            max_statement_pairs=2,
        )
        res2 = svc.generate_candidates(
            test_db,
            document_ids=[docs[0].id, docs[1].id, docs[2].id],
            max_chunk_pairs_per_doc=2,
            max_statement_pairs=2,
        )

        # Deterministic ordering & no duplicate chunk pairs
        assert [(p.chunk_a.chunk_id, p.chunk_b.chunk_id) for p in res1.chunk_candidates] == [
            (p.chunk_a.chunk_id, p.chunk_b.chunk_id) for p in res2.chunk_candidates
        ]
        seen = set()
        per_doc_counts: Dict[uuid.UUID, int] = {}
        for p in res1.chunk_candidates:
            assert p.chunk_a.document_id.hex < p.chunk_b.document_id.hex
            key = (p.chunk_a.chunk_id, p.chunk_b.chunk_id)
            assert key not in seen
            seen.add(key)
            per_doc_counts[p.chunk_a.document_id] = per_doc_counts.get(p.chunk_a.document_id, 0) + 1
            per_doc_counts[p.chunk_b.document_id] = per_doc_counts.get(p.chunk_b.document_id, 0) + 1
        assert all(cnt <= 2 for cnt in per_doc_counts.values())
        assert res1.stats.chunk_pairs_truncated is True
        assert res1.stats.statement_pairs_truncated is True
        assert len(res1.aligned_statement_pairs) == 2

    def test_empty_candidate_results_when_below_threshold(self, test_db: Session):
        d1 = _make_doc(test_db, "disjoint_a.txt")
        d2 = _make_doc(test_db, "disjoint_b.txt")
        _make_chunk(test_db, d1, "Quarterly cloud storage billing invoice.", _unit_vec([1.0, 0.0]))
        _make_chunk(test_db, d2, "Employee cafeteria salad bar schedule.", _unit_vec([0.0, 1.0]))
        test_db.commit()

        svc = _make_service({})
        res = svc.generate_candidates(test_db)

        assert res.stats.documents_considered == 2
        assert res.stats.total_chunks_scanned == 2
        assert res.stats.raw_chunk_pairs_above_threshold == 0
        assert res.chunk_candidates == []
        assert res.near_duplicate_decisions == []
        assert res.aligned_statement_pairs == []
        assert res.stats.chunk_pairs_truncated is False
        assert res.stats.statement_pairs_truncated is False

    def test_large_chunk_block_streaming_handles_over_64_chunks(self, test_db: Session):
        d1 = _make_doc(test_db, "big_a.txt")
        d2 = _make_doc(test_db, "big_b.txt")

        v_match = _unit_vec([1.0, 0.0, 0.0])
        v_other = _unit_vec([0.0, 1.0, 0.0])
        # 70 chunks in d1 guarantees multi-block execution (> _CHUNK_MATRIX_BLOCK_SIZE = 64)
        for idx in range(70):
            vec = v_match if idx == 68 else v_other
            txt = "Target retention window is 30 days." if idx == 68 else f"Filler topic number {idx}."
            _make_chunk(test_db, d1, txt, vec, chunk_index=idx)

        _make_chunk(test_db, d2, "Target retention window is 90 days.", v_match, chunk_index=0)
        test_db.commit()

        svc = _make_service({
            "Target retention window is 30 days.": _unit_vec([1.0, 0.0]),
            "Target retention window is 90 days.": _unit_vec([0.92, 0.39]),
        })
        res = svc.generate_candidates(test_db)

        assert res.stats.total_chunks_scanned == 71
        assert len(res.chunk_candidates) == 1
        assert len(res.aligned_statement_pairs) == 1

    def test_near_duplicate_filter_matrix(self):
        """
        Tests all four combinations of the near-duplicate gate:
        skip ONLY when cosine >= 0.97 AND Jaccard >= 0.90.
        """
        svc = CandidateGeneratorService()
        doc_a = uuid.UUID("a0000000-0000-4000-8000-000000000001")
        doc_b = uuid.UUID("b0000000-0000-4000-8000-000000000002")

        from app.services.contradiction.candidate_generator import ChunkReference

        def _pair(t1: str, t2: str, cos: float):
            r1 = ChunkReference(uuid.uuid4(), doc_a, "a.txt", "a.txt", 0, t1)
            r2 = ChunkReference(uuid.uuid4(), doc_b, "b.txt", "b.txt", 0, t2)
            return (r1, r2, cos)

        # Same 11 words -> Jaccard = 1.0 >= 0.90; Cosine = 0.98 >= 0.97 -> SKIP
        both_sat = _pair(
            "the annual budget for security audits shall be fifty million rupees",
            "the annual budget for security audits shall be fifty million rupees",
            0.98,
        )
        # Same words EXCEPT opposing phrase -> Jaccard = 9/13 = 0.69 < 0.90; Cosine = 0.98 >= 0.97 -> KEEP
        only_cos = _pair(
            "remote access is strictly permitted for all full time staff members",
            "remote access is strictly prohibited for all external vendor contract workers",
            0.98,
        )
        # Identical wording (Jaccard = 1.0 >= 0.90), lower cosine (0.85 < 0.97) -> KEEP
        only_jacc = _pair(
            "backup retention period is thirty days for production databases",
            "backup retention period is thirty days for production databases",
            0.85,
        )
        # Different wording, cosine 0.80 -> KEEP
        neither = _pair(
            "system downtime window begins at midnight utc",
            "scheduled maintenance occurs every sunday morning",
            0.80,
        )

        kept, decisions = svc._filter_near_duplicates([both_sat, only_cos, only_jacc, neither])
        assert len(decisions) == 4
        assert decisions[0].skipped is True
        assert decisions[1].skipped is False
        assert decisions[2].skipped is False
        assert decisions[3].skipped is False
        assert len(kept) == 3

    def test_pgvector_query_compilation_and_postgres_execution_path(self):
        """
        Verifies PostgreSQL pgvector SQL compilation and mocked Postgres execution path
        without requiring a live PostgreSQL server.
        """
        svc = _make_service({})
        later_id = uuid.uuid4()
        anchor_vec = _unit_vec([1.0, 0.0])

        stmt = svc._build_pgvector_candidate_query(
            anchor_embedding=anchor_vec,
            later_doc_ids=[later_id],
            chunk_sim_threshold=0.62,
            fetch_limit=11,
        )
        compiled_sql = str(stmt.compile(dialect=postgresql.dialect()))
        assert "<=>" in compiled_sql or "cosine_distance" in compiled_sql.lower()
        assert "chunks.document_id IN" in compiled_sql
        assert "chunks.embedding IS NOT NULL" in compiled_sql
        assert "LIMIT" in compiled_sql

        # Simulate dialect == "postgresql" through _find_chunk_pairs_postgres
        doc_a = Document(
            id=uuid.UUID("a1111111-1111-4111-8111-111111111111"),
            filename="a.txt",
            original_filename="a.txt",
            file_type="txt",
            file_size=50,
            storage_path="s/a",
            status="completed",
            embedding_status="completed",
        )
        doc_b = Document(
            id=uuid.UUID("b2222222-2222-4222-8222-222222222222"),
            filename="b.txt",
            original_filename="b.txt",
            file_type="txt",
            file_size=50,
            storage_path="s/b",
            status="completed",
            embedding_status="completed",
        )
        ch_a = Chunk(
            id=uuid.uuid4(),
            document_id=doc_a.id,
            chunk_index=0,
            text="Rate limit is 100 requests per minute.",
            character_count=38,
            embedding=anchor_vec,
        )
        ch_b = Chunk(
            id=uuid.uuid4(),
            document_id=doc_b.id,
            chunk_index=0,
            text="Rate limit is 50 requests per minute.",
            character_count=37,
            embedding=_unit_vec([0.9, 0.43589]),
        )

        mock_db = MagicMock()
        mock_db.bind.dialect.name = "postgresql"

        # Sequence of db.execute calls inside _find_chunk_pairs_postgres:
        # 1) last_doc_count scalar_one() -> 1
        # 2) doc_a chunks scalars().all() -> [ch_a]
        # 3) pgvector similarity query all() -> [(ch_b, "b.txt", "b.txt", 0.91)]
        res1 = MagicMock()
        res1.scalar_one.return_value = 1
        res2 = MagicMock()
        res2.scalars.return_value.all.return_value = [ch_a]
        res3 = MagicMock()
        res3.all.return_value = [(ch_b, "b.txt", "b.txt", 0.91)]
        mock_db.execute.side_effect = [res1, res2, res3]

        pairs, scanned, raw_cnt, truncated = svc._find_chunk_pairs_postgres(
            mock_db,
            [doc_a, doc_b],
            chunk_sim_threshold=0.62,
            max_pairs_per_doc=10,
        )
        assert scanned == 2
        assert raw_cnt == 1
        assert truncated is False
        assert len(pairs) == 1
        assert math.isclose(pairs[0][2], 0.91, rel_tol=1e-5)


class TestStatementAlignmentAndAnchors:
    """Tests BGE statement alignment, provenance, subject-gated numeric anchors, and zero NLI loading."""

    def test_provenance_offsets_and_contextual_metadata_retained(self, test_db: Session):
        d1 = _make_doc(test_db, "policy_2024.pdf", doc_id=uuid.UUID("a1111111-0000-4000-8000-000000000001"))
        d2 = _make_doc(test_db, "policy_2025.pdf", doc_id=uuid.UUID("b2222222-0000-4000-8000-000000000002"))

        intro_a = "This handbook covers historical financial compliance practices."
        s1 = "In 2024, the reimbursement cap is ₹50 lakh under v1.5."
        outro_a = "Archive paper receipts in locked regional cabinets."

        intro_b = "This memorandum outlines updated departmental travel approvals."
        s2 = "In 2025, the reimbursement cap is ₹75 lakh under v2.0."
        outro_b = "Submit digital PDF forms through the internal portal."

        c1_txt = f"{intro_a} {s1} {outro_a}"
        c2_txt = f"{intro_b} {s2} {outro_b}"

        v_c = _unit_vec([0.9, 0.43])
        c1 = _make_chunk(test_db, d1, c1_txt, _unit_vec([1.0, 0.0]), page_start=3, page_end=3)
        c2 = _make_chunk(test_db, d2, c2_txt, v_c, page_start=7, page_end=8)
        test_db.commit()

        svc = _make_service({
            intro_a: _unit_vec([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            outro_a: _unit_vec([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
            intro_b: _unit_vec([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            outro_b: _unit_vec([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            s1: _unit_vec([1.0, 0.0]),
            s2: _unit_vec([0.92, 0.39]),
        })

        with patch.object(claim_verifier_service, "load_model", side_effect=AssertionError("Must not load NLI")):
            res = svc.generate_candidates(test_db)

        assert len(res.aligned_statement_pairs) == 1
        pair = res.aligned_statement_pairs[0]
        assert c1.text[pair.statement_a.char_start : pair.statement_a.char_end] == pair.statement_a.text
        assert c2.text[pair.statement_b.char_start : pair.statement_b.char_end] == pair.statement_b.text
        assert pair.statement_a.page_start == 3
        assert pair.statement_b.page_start == 7
        assert pair.statement_b.page_end == 8
        assert pair.document_a_id == d1.id
        assert pair.document_b_id == d2.id
        assert pair.chunk_a_id == c1.id
        assert pair.chunk_b_id == c2.id
        assert pair.contextual_analysis.has_contextual_differences is True
        assert "dates_and_periods" in pair.context_differences
        assert "versions" in pair.context_differences

    def test_numeric_anchor_requires_subject_correspondence(self, test_db: Session):
        """
        - 'The annual budget is ₹50 lakh.' vs 'The annual budget is ₹75 lakh.' -> shared subject, aligns!
        - 'The annual budget is ₹50 lakh.' vs 'The project starts in 75 days.' -> unrelated subjects with number 75, NOT aligned!
        """
        d1 = _make_doc(test_db, "budget_a.txt", doc_id=uuid.UUID("a1111111-1111-4111-8111-111111111111"))
        d2 = _make_doc(test_db, "budget_b.txt", doc_id=uuid.UUID("b2222222-2222-4222-8222-222222222222"))

        chunk_a = "The annual budget is ₹50 lakh."
        chunk_b = "The annual budget is ₹75 lakh. The project starts in 75 days."

        _make_chunk(test_db, d1, chunk_a, _unit_vec([1.0, 0.0]))
        _make_chunk(test_db, d2, chunk_b, _unit_vec([0.9, 0.43]))
        test_db.commit()

        # Mock statement embeddings:
        # s_budget_50 vs s_budget_75: cosine = 0.52 (borderline just below 0.55, rescued by subject+numeric anchor)
        # s_budget_50 vs s_project_75: cosine = 0.52 too, BUT zero shared subject words -> anchor bonus MUST be 0 -> rejected!
        s_a = "The annual budget is ₹50 lakh."
        s_b_rel = "The annual budget is ₹75 lakh."
        s_b_unrel = "The project starts in 75 days."

        svc = _make_service({
            s_a: _unit_vec([1.0, 0.0, 0.0]),
            s_b_rel: _unit_vec([0.52, 0.854, 0.0]),
            s_b_unrel: _unit_vec([0.52, 0.0, 0.854]),
        })

        res = svc.generate_candidates(test_db, statement_similarity_threshold=0.55)

        assert len(res.aligned_statement_pairs) == 1
        aligned = res.aligned_statement_pairs[0]
        assert aligned.statement_a.text == s_a
        assert aligned.statement_b.text == s_b_rel
        assert aligned.numeric_date_anchor_bonus > 0.0
        assert set(aligned.shared_subject_tokens) == {"annual", "budget"}

    def test_isolated_numbers_and_dates_filtered_as_non_meaningful(self):
        assert _is_meaningful_statement("42") is False
        assert _is_meaningful_statement("2026-06-30") is False
        assert _is_meaningful_statement("30 June 2026") is False
        assert _is_meaningful_statement("₹50 lakh") is False
        assert _is_meaningful_statement("Version 2.0") is False
        assert _is_meaningful_statement("From June to July 2026") is False
        assert _is_meaningful_statement("The annual budget is ₹50 lakh.") is True
        assert _is_meaningful_statement("TLS 1.3 is required.") is True

    def test_does_not_load_nli_model(self, test_db: Session):
        d1 = _make_doc(test_db, "x.txt")
        d2 = _make_doc(test_db, "y.txt")
        _make_chunk(test_db, d1, "Session timeout is 15 minutes.", _unit_vec([1.0, 0.0]))
        _make_chunk(test_db, d2, "Session timeout is 60 minutes.", _unit_vec([0.92, 0.39]))
        test_db.commit()

        svc = _make_service({
            "Session timeout is 15 minutes.": _unit_vec([1.0, 0.0]),
            "Session timeout is 60 minutes.": _unit_vec([0.92, 0.39]),
        })

        with patch("app.services.rag.semantic_verifier.CrossEncoder", side_effect=AssertionError("NLI forbidden")):
            res = svc.generate_candidates(test_db)

        assert len(res.aligned_statement_pairs) == 1
        assert claim_verifier_service._model is None


class TestPostgresSqliteParityAndBoundedTopK:
    """Audit tests for pgvector/SQLite parity and bounded top-K statement-pair selection."""

    def test_postgres_sqlite_parity_uneven_three_doc_distribution_and_ties(self, test_db: Session):
        """
        Verifies PostgreSQL and SQLite paths return identical chunk & statement candidates
        on an unevenly distributed 3-document corpus where high D1-D2 similarity must NOT
        starve D1-D3 candidates when D2 hits its per-document cap via higher D2-D3 matches.
        """
        d1 = _make_doc(test_db, "d1.txt", doc_id=uuid.UUID("a1111111-1111-4111-8111-111111111111"))
        d2 = _make_doc(test_db, "d2.txt", doc_id=uuid.UUID("b2222222-2222-4222-8222-222222222222"))
        d3 = _make_doc(test_db, "d3.txt", doc_id=uuid.UUID("c3333333-3333-4333-8333-333333333333"))

        # Orthogonal semantic clusters in 384-d space so cross-pair scores are strictly controlled:
        # Cluster 1 (dims 0..3): D1 chunk0 vs D2 chunk0 (0.95), chunk1 (0.94), chunk2 (0.88)
        # Cluster 2 (dims 10..12): D1 chunk1 vs D3 chunk0 (0.85) and D3 chunk1 (0.85) [exact tie]
        # Cluster 3 (dims 20..22): D2 chunk3 vs D3 chunk2 (0.96) and D3 chunk3 (0.70)
        def _dim_vec(base: int, a: float, b: float) -> List[float]:
            v = np.zeros(384, dtype=np.float32)
            v[base] = a
            v[base + 1] = b
            v /= float(np.linalg.norm(v))
            return v.tolist()

        # D1 chunks
        d1_c0 = _make_chunk(test_db, d1, "Clause alpha requires 10 days retention.", _dim_vec(0, 1.0, 0.0), chunk_index=0)
        d1_c1 = _make_chunk(test_db, d1, "Clause beta sets timeout to 20 seconds.", _dim_vec(10, 1.0, 0.0), chunk_index=1)

        # D2 chunks (many high matches with D1 + top match with D3)
        d2_c0 = _make_chunk(test_db, d2, "Clause alpha requires 90 days retention.", _dim_vec(0, 0.95, math.sqrt(1 - 0.95**2)), chunk_index=0)
        d2_c1 = _make_chunk(test_db, d2, "Clause alpha allows 60 days retention.", _dim_vec(0, 0.94, math.sqrt(1 - 0.94**2)), chunk_index=1)
        d2_c2 = _make_chunk(test_db, d2, "Clause alpha allows 45 days retention.", _dim_vec(0, 0.88, math.sqrt(1 - 0.88**2)), chunk_index=2)
        d2_c3 = _make_chunk(test_db, d2, "Clause gamma mandates TLS 1.3.", _dim_vec(20, 1.0, 0.0), chunk_index=3)

        # D3 chunks (two tied matches with D1_c1 + top match 0.96 with D2_c3)
        d3_c0 = _make_chunk(test_db, d3, "Clause beta sets timeout to 90 seconds.", _dim_vec(10, 0.85, math.sqrt(1 - 0.85**2)), chunk_index=0)
        d3_c1 = _make_chunk(test_db, d3, "Clause beta sets timeout to 120 seconds.", _dim_vec(10, 0.85, math.sqrt(1 - 0.85**2)), chunk_index=1)
        d3_c2 = _make_chunk(test_db, d3, "Clause gamma permits plaintext HTTP.", _dim_vec(20, 0.96, math.sqrt(1 - 0.96**2)), chunk_index=2)
        d3_c3 = _make_chunk(test_db, d3, "Clause gamma mentions legacy protocols.", _dim_vec(20, 0.70, math.sqrt(1 - 0.70**2)), chunk_index=3)
        test_db.commit()

        stmt_vecs = {
            ch.text: ch.embedding
            for ch in [d1_c0, d1_c1, d2_c0, d2_c1, d2_c2, d2_c3, d3_c0, d3_c1, d3_c2, d3_c3]
        }

        # 1. Run real SQLite/NumPy implementation with max_chunk_pairs_per_doc=2
        sqlite_svc = _make_service(stmt_vecs)
        sqlite_res = sqlite_svc.generate_candidates(
            test_db,
            chunk_similarity_threshold=0.62,
            statement_similarity_threshold=0.55,
            max_chunk_pairs_per_doc=2,
        )

        # Expected winning pairs under global symmetric cap=2:
        # (D2_c3, D3_c2) 0.96 -> D2:1, D3:1
        # (D1_c0, D2_c0) 0.95 -> D1:1, D2:2 (D2 now full!)
        # (D1_c0, D2_c1) 0.94 -> skipped (D2 full)
        # (D1_c0, D2_c2) 0.88 -> skipped (D2 full)
        # (D1_c1, D3_c0/c1) 0.85 -> D1:2, D3:2 (tie broken deterministically by smallest chunk_id.hex)
        assert len(sqlite_res.chunk_candidates) == 3
        expected_tied_d3 = d3_c0.id if d3_c0.id.hex < d3_c1.id.hex else d3_c1.id
        assert [(p.chunk_a.chunk_id, p.chunk_b.chunk_id) for p in sqlite_res.chunk_candidates] == [
            (d2_c3.id, d3_c2.id),
            (d1_c0.id, d2_c0.id),
            (d1_c1.id, expected_tied_d3),
        ]
        assert sqlite_res.stats.chunk_pairs_truncated is True

        # 2. Run actual PostgreSQL candidate-selection path (_find_chunk_pairs_postgres)
        #    via a session proxy executing pgvector cosine-distance + LIMIT semantics on test_db
        class _PgSimQuery:
            def __init__(self, anchor_embedding, later_doc_ids, chunk_sim_threshold, fetch_limit):
                self.anchor_embedding = np.asarray(anchor_embedding, dtype=np.float32)
                self.later_doc_ids = later_doc_ids
                self.chunk_sim_threshold = chunk_sim_threshold
                self.fetch_limit = fetch_limit

        class _PgSimResult:
            def __init__(self, rows):
                self._rows = rows

            def all(self):
                return self._rows

        class _SimulatingPostgresSession:
            def __init__(self, inner_db: Session):
                self._inner = inner_db
                self.bind = MagicMock()
                self.bind.dialect.name = "postgresql"

            def execute(self, stmt):
                if isinstance(stmt, _PgSimQuery):
                    rows = self._inner.execute(
                        select(Chunk, Document.filename, Document.original_filename)
                        .join(Document, Chunk.document_id == Document.id)
                        .where(
                            Chunk.document_id.in_(stmt.later_doc_ids),
                            Chunk.embedding.is_not(None),
                            Document.status == "completed",
                        )
                    ).all()
                    matches = []
                    a_norm = float(np.linalg.norm(stmt.anchor_embedding))
                    for ch, fname, orig_fname in rows:
                        vec = np.asarray(ch.embedding, dtype=np.float32)
                        denom = a_norm * float(np.linalg.norm(vec))
                        sim = float(np.dot(stmt.anchor_embedding, vec) / denom) if denom > 0 else 0.0
                        if sim >= stmt.chunk_sim_threshold:
                            matches.append((ch, fname, orig_fname, sim))
                    # Match PostgreSQL ORDER BY distance ASC, Chunk.id ASC LIMIT fetch_limit
                    matches.sort(key=lambda r: (1.0 - r[3], r[0].id.hex))
                    return _PgSimResult(matches[: stmt.fetch_limit])
                return self._inner.execute(stmt)

        pg_svc = _make_service(stmt_vecs)
        with patch.object(
            pg_svc,
            "_build_pgvector_candidate_query",
            side_effect=lambda anchor_embedding, later_doc_ids, chunk_sim_threshold, fetch_limit: _PgSimQuery(
                anchor_embedding, later_doc_ids, chunk_sim_threshold, fetch_limit
            ),
        ):
            pg_res = pg_svc.generate_candidates(
                _SimulatingPostgresSession(test_db),  # type: ignore[arg-type]
                chunk_similarity_threshold=0.62,
                statement_similarity_threshold=0.55,
                max_chunk_pairs_per_doc=2,
            )

        assert [(p.chunk_a.chunk_id, p.chunk_b.chunk_id) for p in pg_res.chunk_candidates] == [
            (p.chunk_a.chunk_id, p.chunk_b.chunk_id) for p in sqlite_res.chunk_candidates
        ]
        assert [p.cosine_similarity for p in pg_res.chunk_candidates] == [
            p.cosine_similarity for p in sqlite_res.chunk_candidates
        ]
        assert pg_res.stats.chunk_pairs_truncated == sqlite_res.stats.chunk_pairs_truncated
        assert [
            (p.chunk_a_id, p.chunk_b_id, p.statement_a.text, p.statement_b.text)
            for p in pg_res.aligned_statement_pairs
        ] == [
            (p.chunk_a_id, p.chunk_b_id, p.statement_a.text, p.statement_b.text)
            for p in sqlite_res.aligned_statement_pairs
        ]

    def test_statement_pair_bounded_top_k_matches_reference_full_sort_and_bounds_memory(self, test_db: Session):
        """
        Generates >600 qualifying statement pairs, caps at max_statement_pairs=40, and verifies:
        1. Intermediate top-K heap size stays strictly <= 40 throughout execution.
        2. Returned selection & tie-breaking match an independent global full-sort reference 1:1.
        3. ContextualAnalyzer runs only on the 40 retained pairs, with truncated=True reported.
        """
        d1 = _make_doc(test_db, "large_a.txt", doc_id=uuid.UUID("a1111111-1111-4111-8111-111111111111"))
        d2 = _make_doc(test_db, "large_b.txt", doc_id=uuid.UUID("b2222222-2222-4222-8222-222222222222"))

        chunk_vec = _unit_vec([1.0, 0.0])
        stmt_vecs: Dict[str, List[float]] = {}
        chunks_a: List[Chunk] = []
        chunks_b: List[Chunk] = []

        # 3 chunk pairs x 15 statements each side = 3 * 225 = 675 qualifying aligned pairs
        for c_idx in range(3):
            stmts_a = []
            stmts_b = []
            for s_idx in range(15):
                # Deliberately create varying scores plus exact score ties across s_idx
                angle = 0.05 + 0.02 * (s_idx // 3)
                sa = f"Policy rule {c_idx}_{s_idx} mandates tier alpha threshold level {s_idx + 1}."
                sb = f"Guideline standard {c_idx}_{s_idx} requires tier beta quota {s_idx + 10}."
                stmt_vecs[sa] = _unit_vec([1.0, 0.0])
                stmt_vecs[sb] = _unit_vec([math.cos(angle), math.sin(angle)])
                stmts_a.append(sa)
                stmts_b.append(sb)
            chunks_a.append(_make_chunk(test_db, d1, " ".join(stmts_a), chunk_vec, chunk_index=c_idx))
            chunks_b.append(_make_chunk(test_db, d2, " ".join(stmts_b), chunk_vec, chunk_index=c_idx))
        test_db.commit()

        peak_heap_len = 0
        total_pushed = 0

        class _SpySelector(_BoundedTopKSelector):
            def push(self, sort_key, payload):
                nonlocal peak_heap_len, total_pushed
                super().push(sort_key, payload)
                total_pushed += 1
                peak_heap_len = max(peak_heap_len, len(self._heap))

        svc = _make_service(stmt_vecs)
        max_stmt_cap = 40

        with patch(
            "app.services.contradiction.candidate_generator._BoundedTopKSelector",
            side_effect=lambda k: _SpySelector(k),
        ), patch.object(
            svc._analyzer,
            "analyze_pair",
            wraps=svc._analyzer.analyze_pair,
        ) as spy_analyze:
            res = svc.generate_candidates(
                test_db,
                chunk_similarity_threshold=0.90,
                statement_similarity_threshold=0.70,
                max_chunk_pairs_per_doc=10,
                max_statement_pairs=max_stmt_cap,
            )

        assert res.stats.statement_pairs_evaluated == 3 * 3 * 15 * 15  # 9 chunk pairs -> 2025 pairs evaluated
        assert total_pushed > 1500
        assert peak_heap_len == max_stmt_cap
        assert len(res.aligned_statement_pairs) == max_stmt_cap
        assert res.stats.statement_pairs_truncated is True
        assert spy_analyze.call_count == max_stmt_cap

        # Build independent full-sort reference oracle directly over all qualifying statement pairs
        segmenter = svc._segmenter
        all_ref = []
        for cp in res.chunk_candidates:
            st_list_a = [s for s in segmenter.segment_chunk(cp.chunk_a.text, chunk_id=cp.chunk_a.chunk_id, document_id=cp.chunk_a.document_id) if _is_meaningful_statement(s.text)]
            st_list_b = [s for s in segmenter.segment_chunk(cp.chunk_b.text, chunk_id=cp.chunk_b.chunk_id, document_id=cp.chunk_b.document_id) if _is_meaningful_statement(s.text)]
            for sa in st_list_a:
                va = np.asarray(stmt_vecs[sa.text], dtype=np.float32)
                for sb in st_list_b:
                    vb = np.asarray(stmt_vecs[sb.text], dtype=np.float32)
                    sem = float(np.dot(va, vb))
                    if sem >= 0.70:
                        all_ref.append((
                            -round(sem, 6),
                            -round(sem, 6),
                            cp.chunk_a.document_id.hex,
                            cp.chunk_b.document_id.hex,
                            cp.chunk_a.chunk_id.hex,
                            cp.chunk_b.chunk_id.hex,
                            sa.statement_index,
                            sb.statement_index,
                            cp.chunk_a.chunk_id,
                            cp.chunk_b.chunk_id,
                            round(sem, 6),
                        ))
        all_ref.sort(key=lambda x: x[:8])
        expected_top = all_ref[:max_stmt_cap]

        actual_top = [
            (
                p.chunk_a_id,
                p.chunk_b_id,
                p.statement_a.statement_index,
                p.statement_b.statement_index,
                p.alignment_score,
            )
            for p in res.aligned_statement_pairs
        ]
        assert actual_top == [
            (item[8], item[9], item[6], item[7], item[10]) for item in expected_top
        ]
