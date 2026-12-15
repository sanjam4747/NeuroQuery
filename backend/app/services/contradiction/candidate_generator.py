"""Cross-document candidate generation, near-duplicate filtering, and statement alignment."""

from dataclasses import dataclass, field
import heapq
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import uuid
import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logging import logger
from app.models.chunk import Chunk
from app.models.contradiction import canonicalize_document_pair
from app.models.document import Document
from app.services.contradiction.contextual_analyzer import (
    ContextualAnalysisResult,
    ContextualAnalyzer,
    contextual_analyzer,
)
from app.services.contradiction.statement_segmenter import (
    ExtractedStatement,
    StatementSegmenter,
    statement_segmenter,
)
from app.services.embeddings import EmbeddingService, embedding_service
from app.services.rag.context_builder import STOPWORDS, compute_word_jaccard_overlap


# Conservative chunk-level near-duplicate skip criteria (BOTH must hold)
DEFAULT_NEAR_DUPLICATE_COSINE_THRESHOLD = 0.97
DEFAULT_NEAR_DUPLICATE_JACCARD_THRESHOLD = 0.90

# Bounded NumPy block size so large corpora never materialize an O(N^2) matrix
_CHUNK_MATRIX_BLOCK_SIZE = 64

# Bounded numeric/date anchor adjustment when subject correspondence is confirmed
_NUMERIC_DATE_ANCHOR_BONUS = 0.06
_SUBJECT_SEMANTIC_FLOOR = 0.35

_DATE_OR_UNIT_ONLY_WORDS: Set[str] = {
    "jan", "january", "feb", "february", "mar", "march", "apr", "april",
    "may", "jun", "june", "jul", "july", "aug", "august", "sep", "sept",
    "september", "oct", "october", "nov", "november", "dec", "december",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "day", "days", "week", "weeks", "month", "months", "year", "years",
    "hour", "hours", "hr", "hrs", "minute", "minutes", "min", "mins",
    "second", "seconds", "sec", "secs", "ms", "kb", "mb", "gb", "tb",
    "usd", "eur", "inr", "gbp", "lakh", "lakhs", "crore", "crores",
    "thousand", "million", "billion", "percent", "version", "ver", "rev",
    "release", "am", "pm", "fy", "q1", "q2", "q3", "q4",
}

_ALPHA_WORD_RE = re.compile(r"[A-Za-z]+")
_SUBJECT_WORD_RE = re.compile(r"[a-z]{3,}")
_NUMERIC_OR_DATE_ANCHOR_RE = re.compile(
    r"(?i)(?:\b\d{4}-\d{2}-\d{2}\b|\b(?:19|20)\d{2}\b|\b\d+(?:[.,]\d+)*\b|"
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b)"
)


class ContradictionValidationError(ValueError):
    """Raised when document scope or embeddings cannot support valid contradiction detection."""


@dataclass(frozen=True)
class ChunkReference:
    """Chunk snapshot and provenance retained for candidate pairing and persistence."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    filename: str
    original_filename: str
    chunk_index: int
    text: str
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    metadata_json: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NearDuplicateDecision:
    """Auditable near-duplicate filtering decision for a candidate chunk pair."""

    chunk_a_id: uuid.UUID
    chunk_b_id: uuid.UUID
    document_a_id: uuid.UUID
    document_b_id: uuid.UUID
    cosine_similarity: float
    jaccard_similarity: float
    skipped: bool
    reason: Optional[str] = None


@dataclass(frozen=True)
class ChunkCandidatePair:
    """Canonically ordered cross-document chunk candidate pair."""

    chunk_a: ChunkReference
    chunk_b: ChunkReference
    cosine_similarity: float
    jaccard_similarity: float


@dataclass(frozen=True)
class AlignedStatementPair:
    """Aligned cross-document statements with provenance, scores, and contextual comparison."""

    statement_a: ExtractedStatement
    statement_b: ExtractedStatement
    document_a_id: uuid.UUID
    document_b_id: uuid.UUID
    chunk_a_id: uuid.UUID
    chunk_b_id: uuid.UUID
    filename_a: str
    filename_b: str
    semantic_similarity: float
    numeric_date_anchor_bonus: float
    alignment_score: float
    shared_subject_tokens: List[str]
    chunk_similarity: float
    context_markers_a: Dict[str, Any]
    context_markers_b: Dict[str, Any]
    context_differences: Dict[str, Any]
    contextual_analysis: ContextualAnalysisResult


@dataclass(frozen=True)
class CandidateGenerationStats:
    """Bounded execution statistics and active thresholds for a candidate generation run."""

    scope_mode: str
    documents_considered: int
    total_chunks_scanned: int
    raw_chunk_pairs_above_threshold: int
    chunk_pairs_skipped_near_duplicate: int
    chunk_pairs_kept: int
    chunk_pairs_truncated: bool
    statements_extracted: int
    statement_pairs_evaluated: int
    statement_pairs_aligned: int
    statement_pairs_truncated: bool
    contextual_differences_found: int
    chunk_similarity_threshold: float
    statement_similarity_threshold: float
    near_duplicate_cosine_threshold: float
    near_duplicate_jaccard_threshold: float
    max_chunk_pairs_per_doc: int
    max_statement_pairs: int


@dataclass
class CandidateGenerationResult:
    """Complete typed output from cross-document candidate generation and contextual analysis."""

    scope_document_ids: List[uuid.UUID]
    chunk_candidates: List[ChunkCandidatePair]
    near_duplicate_decisions: List[NearDuplicateDecision]
    aligned_statement_pairs: List[AlignedStatementPair]
    stats: CandidateGenerationStats


def _is_meaningful_statement(text: str) -> bool:
    """
    Filters out isolated numbers, bare dates, or punctuation-only fragments
    so standalone values like '2026-06-30' or '₹50 lakh' are not paired as full claims.
    """
    if not text or not text.strip():
        return False
    alpha_tokens = [tok.lower() for tok in _ALPHA_WORD_RE.findall(text)]
    if len(alpha_tokens) < 2:
        return False
    non_date_unit_words = [
        tok
        for tok in alpha_tokens
        if tok not in _DATE_OR_UNIT_ONLY_WORDS and tok not in STOPWORDS
    ]
    return len(non_date_unit_words) >= 1


def _extract_subject_tokens(text: str) -> Set[str]:
    """Extracts non-stopword, non-date/unit alphabetic subject words for correspondence checks."""
    tokens = _SUBJECT_WORD_RE.findall((text or "").lower())
    return {
        tok
        for tok in tokens
        if tok not in STOPWORDS and tok not in _DATE_OR_UNIT_ONLY_WORDS
    }


def _extract_numeric_date_tokens(text: str) -> Set[str]:
    """Extracts normalized numeric and date anchor tokens from a statement."""
    return {m.group(0).lower() for m in _NUMERIC_OR_DATE_ANCHOR_RE.finditer(text or "")}


def _normalize_vector_rows(raw_vectors: List[Sequence[float]], expected_dim: int) -> np.ndarray:
    """Converts chunk embeddings into L2-normalized float32 rows, guarding against zero norms."""
    if not raw_vectors:
        return np.zeros((0, expected_dim), dtype=np.float32)

    for idx, vec in enumerate(raw_vectors):
        if len(vec) != expected_dim:
            raise ContradictionValidationError(
                f"Chunk embedding dimension mismatch at index {idx}: "
                f"expected {expected_dim}, got {len(vec)}."
            )

    mat = np.asarray(raw_vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0.0, norms, 1.0)
    normalized = mat / safe_norms
    # Keep zero-norm rows as exact zeros rather than dividing by tiny noise
    zero_mask = (norms.squeeze(axis=1) == 0.0)
    if np.any(zero_mask):
        normalized[zero_mask] = 0.0
    return normalized


class _MaxKeyHeapItem:
    """
    Min-heap entry placing the LARGEST `sort_key` (worst candidate) at index 0 so
    bounded top-K eviction matches `sorted(..., key=sort_key)[:k]` identically.
    """

    __slots__ = ("sort_key", "payload")

    def __init__(self, sort_key: Tuple[Any, ...], payload: Any):
        self.sort_key = sort_key
        self.payload = payload

    def __lt__(self, other: "_MaxKeyHeapItem") -> bool:
        return self.sort_key > other.sort_key


class _BoundedTopKSelector:
    """
    Deterministic bounded top-K container keeping peak memory O(max_items) while
    producing results identical to sorting all pushed entries by `sort_key` ascending.
    """

    def __init__(self, max_items: int):
        if max_items < 1:
            raise ValueError(f"max_items must be >= 1, got {max_items}")
        self.max_items = max_items
        self._heap: List[_MaxKeyHeapItem] = []
        self.truncated: bool = False
        self.total_pushed: int = 0

    def push(self, sort_key: Tuple[Any, ...], payload: Any) -> None:
        self.total_pushed += 1
        entry = _MaxKeyHeapItem(sort_key=sort_key, payload=payload)
        if len(self._heap) < self.max_items:
            heapq.heappush(self._heap, entry)
        else:
            self.truncated = True
            if sort_key < self._heap[0].sort_key:
                heapq.heapreplace(self._heap, entry)

    def items(self) -> List[Any]:
        """Returns retained payloads in best-first deterministic `sort_key` order."""
        return [entry.payload for entry in sorted(self._heap, key=lambda e: e.sort_key)]


def _chunk_pair_rank_key(
    ref_a: ChunkReference,
    ref_b: ChunkReference,
    similarity: float,
) -> Tuple[float, str, str, str, str]:
    """Canonical descending-similarity, ascending-UUID tie-break key for chunk pairs."""
    return (
        -round(similarity, 6),
        ref_a.document_id.hex,
        ref_b.document_id.hex,
        ref_a.chunk_id.hex,
        ref_b.chunk_id.hex,
    )


class CandidateGeneratorService:
    """
    Deterministic cross-document candidate generation, near-duplicate filtering,
    BGE statement alignment, and contextual analysis service.

    Guarantees:
    - Generates strictly cross-document pairs (`document_a_id < document_b_id`).
    - Rejects incomplete or unembedded documents explicitly rather than silently skipping them.
    - Uses pgvector database-level cosine similarity when connected to PostgreSQL and bounded
      block-wise NumPy similarity on SQLite without loading an all-pairs matrix into RAM.
    - Never loads or invokes NLI model weights (`ClaimVerifierService`).
    """

    def __init__(
        self,
        embedding_svc: Optional[EmbeddingService] = None,
        segmenter: Optional[StatementSegmenter] = None,
        analyzer: Optional[ContextualAnalyzer] = None,
        embed_batch_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
        near_dup_cosine_threshold: float = DEFAULT_NEAR_DUPLICATE_COSINE_THRESHOLD,
        near_dup_jaccard_threshold: float = DEFAULT_NEAR_DUPLICATE_JACCARD_THRESHOLD,
    ):
        self._embedding_service = embedding_svc or embedding_service
        self._segmenter = segmenter or statement_segmenter
        self._analyzer = analyzer or contextual_analyzer
        self._embed_batch_fn = embed_batch_fn
        self._near_dup_cosine_threshold = near_dup_cosine_threshold
        self._near_dup_jaccard_threshold = near_dup_jaccard_threshold

    def _embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generates normalized BGE embeddings in batches using the configured embedding service."""
        if not texts:
            return []
        if self._embed_batch_fn is not None:
            return self._embed_batch_fn(texts)
        vectors, _ = self._embedding_service.embed_batch(texts, batch_size=settings.EMBEDDING_BATCH_SIZE)
        return vectors

    @staticmethod
    def _resolve_and_validate_scope(
        db: Session,
        document_ids: Optional[Sequence[uuid.UUID]],
    ) -> Tuple[List[Document], str]:
        """
        Resolves scoped documents (explicit selection >= 2 or full corpus) and rejects any
        document that is incomplete, missing chunks, or missing chunk embeddings.
        """
        if document_ids is not None:
            unique_ids = sorted(set(document_ids), key=lambda uid: uid.hex)
            if len(unique_ids) < 2:
                raise ContradictionValidationError(
                    "Cross-document contradiction detection requires at least 2 distinct documents."
                )

            docs = db.execute(select(Document).where(Document.id.in_(unique_ids))).scalars().all()
            found_map = {doc.id: doc for doc in docs}
            missing_ids = [str(uid) for uid in unique_ids if uid not in found_map]
            if missing_ids:
                raise ContradictionValidationError(
                    f"Selected document(s) not found: {', '.join(missing_ids)}"
                )

            ordered_docs = [found_map[uid] for uid in unique_ids]
            scope_mode = "selected"
        else:
            ordered_docs = sorted(
                db.execute(select(Document)).scalars().all(),
                key=lambda d: d.id.hex,
            )
            scope_mode = "corpus"
            if not ordered_docs:
                return [], scope_mode

        doc_ids_to_check = [d.id for d in ordered_docs]
        counts_rows = db.execute(
            select(
                Chunk.document_id,
                func.count(Chunk.id),
                func.count(Chunk.embedding),
            )
            .where(Chunk.document_id.in_(doc_ids_to_check))
            .group_by(Chunk.document_id)
        ).all()
        counts_by_doc: Dict[uuid.UUID, Tuple[int, int]] = {
            row[0]: (int(row[1]), int(row[2])) for row in counts_rows
        }

        invalid_reasons: List[str] = []
        for doc in ordered_docs:
            label = f"{doc.original_filename} ({doc.id})"
            if doc.status != "completed":
                invalid_reasons.append(f"{label}: document status is '{doc.status}' (expected 'completed')")
                continue
            if doc.embedding_status != "completed":
                invalid_reasons.append(
                    f"{label}: embedding_status is '{doc.embedding_status}' (expected 'completed')"
                )
                continue

            total_chunks, embedded_chunks = counts_by_doc.get(doc.id, (0, 0))
            if total_chunks == 0:
                invalid_reasons.append(f"{label}: has no extracted chunks available for comparison")
            elif embedded_chunks < total_chunks:
                invalid_reasons.append(
                    f"{label}: missing embeddings ({embedded_chunks}/{total_chunks} chunks embedded)"
                )

        if invalid_reasons:
            raise ContradictionValidationError(
                "One or more documents in scope cannot be analyzed: " + "; ".join(invalid_reasons)
            )

        return ordered_docs, scope_mode

    @staticmethod
    def _to_chunk_ref(chunk: Chunk, filename: str, original_filename: str) -> ChunkReference:
        return ChunkReference(
            chunk_id=chunk.id,
            document_id=chunk.document_id,
            filename=filename,
            original_filename=original_filename,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            page_start=chunk.page_start,
            page_end=chunk.page_end,
            metadata_json=chunk.metadata_json or {},
        )

    @staticmethod
    def _build_pgvector_candidate_query(
        anchor_embedding: List[float],
        later_doc_ids: List[uuid.UUID],
        chunk_sim_threshold: float,
        fetch_limit: int,
    ):
        """Constructs deterministic pgvector cosine-similarity query for cross-document chunks."""
        distance_expr = Chunk.embedding.cosine_distance(anchor_embedding)
        similarity_expr = 1.0 - distance_expr
        return (
            select(
                Chunk,
                Document.filename,
                Document.original_filename,
                similarity_expr.label("similarity"),
            )
            .join(Document, Chunk.document_id == Document.id)
            .where(
                Chunk.document_id.in_(later_doc_ids),
                Chunk.embedding.is_not(None),
                Document.status == "completed",
                similarity_expr >= chunk_sim_threshold,
            )
            .order_by(distance_expr.asc(), Chunk.id.asc())
            .limit(fetch_limit)
        )

    def _find_chunk_pairs_postgres(
        self,
        db: Session,
        docs: List[Document],
        chunk_sim_threshold: float,
        max_pairs_per_doc: int,
    ) -> Tuple[List[Tuple[ChunkReference, ChunkReference, float]], int, int, bool]:
        """
        Executes database-level pgvector similarity search per canonical (doc_a, doc_b) pair.
        Evaluating per target document ensures one counterpart document cannot starve
        other document pairs via the query LIMIT before global per-doc cap resolution.
        """
        collected: List[Tuple[ChunkReference, ChunkReference, float]] = []
        total_chunks_scanned = 0
        raw_above_threshold = 0
        truncated_in_query = False
        expected_dim = settings.EMBEDDING_DIMENSION

        # Count chunks across all docs (including final doc in scope)
        last_doc_count = db.execute(
            select(func.count(Chunk.id)).where(Chunk.document_id == docs[-1].id)
        ).scalar_one()
        total_chunks_scanned += int(last_doc_count)

        fetch_limit = max_pairs_per_doc + 1

        for idx, doc_a in enumerate(docs[:-1]):
            doc_a_chunks = (
                db.execute(
                    select(Chunk)
                    .where(Chunk.document_id == doc_a.id, Chunk.embedding.is_not(None))
                    .order_by(Chunk.chunk_index.asc(), Chunk.id.asc())
                )
                .scalars()
                .all()
            )
            total_chunks_scanned += len(doc_a_chunks)

            valid_chunks_a: List[Tuple[Chunk, List[float], ChunkReference]] = []
            for chunk_a in doc_a_chunks:
                if chunk_a.embedding is None or len(chunk_a.embedding) != expected_dim:
                    raise ContradictionValidationError(
                        f"Chunk {chunk_a.id} in document {doc_a.id} has invalid embedding dimensionality."
                    )
                valid_chunks_a.append(
                    (
                        chunk_a,
                        [float(x) for x in chunk_a.embedding],
                        self._to_chunk_ref(chunk_a, doc_a.filename, doc_a.original_filename),
                    )
                )

            if not valid_chunks_a:
                continue

            for doc_b in docs[idx + 1 :]:
                # Bounded top-K selector per canonical (doc_a, doc_b) pair matches SQLite parity
                pair_selector = _BoundedTopKSelector(max_pairs_per_doc)
                target_ids = [doc_b.id]

                for _, anchor_vec, ref_a in valid_chunks_a:
                    stmt = self._build_pgvector_candidate_query(
                        anchor_embedding=anchor_vec,
                        later_doc_ids=target_ids,
                        chunk_sim_threshold=chunk_sim_threshold,
                        fetch_limit=fetch_limit,
                    )
                    rows = db.execute(stmt).all()
                    if len(rows) > max_pairs_per_doc:
                        truncated_in_query = True
                        rows = rows[:max_pairs_per_doc]

                    for chunk_b, fname_b, orig_fname_b, sim in rows:
                        raw_above_threshold += 1
                        score = float(sim)
                        ref_b = self._to_chunk_ref(chunk_b, fname_b, orig_fname_b)
                        pair_selector.push(
                            _chunk_pair_rank_key(ref_a, ref_b, score),
                            (ref_a, ref_b, score),
                        )

                if pair_selector.truncated:
                    truncated_in_query = True
                collected.extend(pair_selector.items())

        return collected, total_chunks_scanned, raw_above_threshold, truncated_in_query

    def _find_chunk_pairs_sqlite(
        self,
        db: Session,
        docs: List[Document],
        chunk_sim_threshold: float,
        max_pairs_per_doc: int,
    ) -> Tuple[List[Tuple[ChunkReference, ChunkReference, float]], int, int, bool]:
        """
        Bounded block-wise NumPy cosine similarity fallback for SQLite.
        Streams per-document chunks in row blocks without allocating a corpus-wide N x N matrix.
        """
        expected_dim = settings.EMBEDDING_DIMENSION

        refs_by_doc: Dict[uuid.UUID, List[ChunkReference]] = {}
        mats_by_doc: Dict[uuid.UUID, np.ndarray] = {}
        total_chunks_scanned = 0

        for doc in docs:
            chunks = (
                db.execute(
                    select(Chunk)
                    .where(Chunk.document_id == doc.id, Chunk.embedding.is_not(None))
                    .order_by(Chunk.chunk_index.asc(), Chunk.id.asc())
                )
                .scalars()
                .all()
            )
            doc_refs: List[ChunkReference] = []
            doc_vecs: List[Sequence[float]] = []
            for ch in chunks:
                doc_refs.append(self._to_chunk_ref(ch, doc.filename, doc.original_filename))
                doc_vecs.append(ch.embedding or [])
            refs_by_doc[doc.id] = doc_refs
            mats_by_doc[doc.id] = _normalize_vector_rows(doc_vecs, expected_dim)
            total_chunks_scanned += len(doc_refs)

        collected: List[Tuple[ChunkReference, ChunkReference, float]] = []
        raw_above_threshold = 0
        truncated_in_heap = False

        for i in range(len(docs) - 1):
            doc_a = docs[i]
            refs_a = refs_by_doc[doc_a.id]
            mat_a = mats_by_doc[doc_a.id]
            if mat_a.shape[0] == 0:
                continue

            for j in range(i + 1, len(docs)):
                doc_b = docs[j]
                refs_b = refs_by_doc[doc_b.id]
                mat_b = mats_by_doc[doc_b.id]
                if mat_b.shape[0] == 0:
                    continue

                # Bounded top-K selector per canonical (doc_a, doc_b) pair matches PostgreSQL parity
                pair_selector = _BoundedTopKSelector(max_pairs_per_doc)

                for start_a in range(0, mat_a.shape[0], _CHUNK_MATRIX_BLOCK_SIZE):
                    end_a = min(start_a + _CHUNK_MATRIX_BLOCK_SIZE, mat_a.shape[0])
                    sim_block = mat_a[start_a:end_a] @ mat_b.T  # shape: (<=64, len(chunks_b))

                    match_rows, match_cols = np.where(sim_block >= (chunk_sim_threshold - 1e-6))
                    for r_off, c_idx in zip(match_rows.tolist(), match_cols.tolist()):
                        sim_val = float(sim_block[r_off, c_idx])
                        if sim_val < chunk_sim_threshold:
                            continue
                        raw_above_threshold += 1
                        ref_a = refs_a[start_a + r_off]
                        ref_b = refs_b[c_idx]
                        pair_selector.push(
                            _chunk_pair_rank_key(ref_a, ref_b, sim_val),
                            (ref_a, ref_b, sim_val),
                        )

                if pair_selector.truncated:
                    truncated_in_heap = True
                collected.extend(pair_selector.items())

        return collected, total_chunks_scanned, raw_above_threshold, truncated_in_heap

    def _apply_global_chunk_cap_and_dedup(
        self,
        raw_pairs: List[Tuple[ChunkReference, ChunkReference, float]],
        max_pairs_per_doc: int,
        prior_truncated: bool,
    ) -> Tuple[List[Tuple[ChunkReference, ChunkReference, float]], bool]:
        """Deduplicates, enforces canonical ordering, sorts deterministically, and caps pairs per doc."""
        canonical_unique: Dict[Tuple[uuid.UUID, uuid.UUID], Tuple[ChunkReference, ChunkReference, float]] = {}

        for ref_a, ref_b, sim_val in raw_pairs:
            if ref_a.document_id == ref_b.document_id:
                continue
            doc_a_id, doc_b_id, swapped = canonicalize_document_pair(ref_a.document_id, ref_b.document_id)
            if swapped:
                ref_a, ref_b = ref_b, ref_a
            key = (ref_a.chunk_id, ref_b.chunk_id)
            existing = canonical_unique.get(key)
            if existing is None or sim_val > existing[2]:
                canonical_unique[key] = (ref_a, ref_b, sim_val)

        ordered = sorted(
            canonical_unique.values(),
            key=lambda item: _chunk_pair_rank_key(item[0], item[1], item[2]),
        )

        doc_counts: Dict[uuid.UUID, int] = {}
        kept: List[Tuple[ChunkReference, ChunkReference, float]] = []
        truncated = prior_truncated

        for ref_a, ref_b, sim_val in ordered:
            if (
                doc_counts.get(ref_a.document_id, 0) >= max_pairs_per_doc
                or doc_counts.get(ref_b.document_id, 0) >= max_pairs_per_doc
            ):
                truncated = True
                continue
            kept.append((ref_a, ref_b, sim_val))
            doc_counts[ref_a.document_id] = doc_counts.get(ref_a.document_id, 0) + 1
            doc_counts[ref_b.document_id] = doc_counts.get(ref_b.document_id, 0) + 1

        return kept, truncated

    def _filter_near_duplicates(
        self,
        chunk_pairs: List[Tuple[ChunkReference, ChunkReference, float]],
    ) -> Tuple[List[ChunkCandidatePair], List[NearDuplicateDecision]]:
        """
        Conservative near-duplicate filter:
        skips a pair ONLY when cosine similarity >= 0.97 AND word Jaccard >= 0.90.
        """
        kept: List[ChunkCandidatePair] = []
        decisions: List[NearDuplicateDecision] = []

        for ref_a, ref_b, cos_sim in chunk_pairs:
            jaccard = compute_word_jaccard_overlap(ref_a.text, ref_b.text)
            is_near_dup = (
                cos_sim >= self._near_dup_cosine_threshold
                and jaccard >= self._near_dup_jaccard_threshold
            )
            reason = (
                f"Near-duplicate skipped (cosine={cos_sim:.4f} >= {self._near_dup_cosine_threshold:.2f} "
                f"and jaccard={jaccard:.4f} >= {self._near_dup_jaccard_threshold:.2f})"
                if is_near_dup
                else None
            )
            decisions.append(
                NearDuplicateDecision(
                    chunk_a_id=ref_a.chunk_id,
                    chunk_b_id=ref_b.chunk_id,
                    document_a_id=ref_a.document_id,
                    document_b_id=ref_b.document_id,
                    cosine_similarity=round(cos_sim, 6),
                    jaccard_similarity=round(jaccard, 6),
                    skipped=is_near_dup,
                    reason=reason,
                )
            )
            if not is_near_dup:
                kept.append(
                    ChunkCandidatePair(
                        chunk_a=ref_a,
                        chunk_b=ref_b,
                        cosine_similarity=round(cos_sim, 6),
                        jaccard_similarity=round(jaccard, 6),
                    )
                )

        return kept, decisions

    def _extract_and_align_statements(
        self,
        kept_chunk_pairs: List[ChunkCandidatePair],
        statement_sim_threshold: float,
        max_statement_pairs: int,
    ) -> Tuple[List[AlignedStatementPair], int, int, bool]:
        """
        Extracts bounded statements from surviving chunks, embeds unique statements in batches,
        and aligns cross-document statement pairs with strict subject correspondence before
        applying any numeric/date anchor adjustment.
        """
        if not kept_chunk_pairs:
            return [], 0, 0, False

        # 1. Segment each unique chunk at most once
        unique_chunks: Dict[uuid.UUID, ChunkReference] = {}
        for pair in kept_chunk_pairs:
            unique_chunks[pair.chunk_a.chunk_id] = pair.chunk_a
            unique_chunks[pair.chunk_b.chunk_id] = pair.chunk_b

        statements_by_chunk: Dict[uuid.UUID, List[ExtractedStatement]] = {}
        total_statements_extracted = 0
        unique_texts_order: List[str] = []
        text_to_idx: Dict[str, int] = {}

        for cid in sorted(unique_chunks.keys(), key=lambda u: u.hex):
            cref = unique_chunks[cid]
            raw_stmts = self._segmenter.segment_chunk(
                chunk_text=cref.text,
                chunk_id=cref.chunk_id,
                document_id=cref.document_id,
                page_start=cref.page_start,
                page_end=cref.page_end,
                metadata_json=cref.metadata_json,
            )
            meaningful = [st for st in raw_stmts if _is_meaningful_statement(st.text)]
            statements_by_chunk[cid] = meaningful
            total_statements_extracted += len(meaningful)

            for st in meaningful:
                if st.text not in text_to_idx:
                    text_to_idx[st.text] = len(unique_texts_order)
                    unique_texts_order.append(st.text)

        if not unique_texts_order:
            return [], total_statements_extracted, 0, False

        # 2. Batch-embed all unique meaningful statements with existing BGE model
        raw_embeddings = self._embed_texts(unique_texts_order)
        if len(raw_embeddings) != len(unique_texts_order):
            raise RuntimeError(
                f"Statement embedding count mismatch: expected {len(unique_texts_order)}, got {len(raw_embeddings)}."
            )
        emb_matrix = _normalize_vector_rows(raw_embeddings, settings.EMBEDDING_DIMENSION)

        # Precompute subject and numeric/date anchor tokens per unique statement text
        subj_cache: Dict[str, Set[str]] = {t: _extract_subject_tokens(t) for t in unique_texts_order}
        num_date_cache: Dict[str, Set[str]] = {t: _extract_numeric_date_tokens(t) for t in unique_texts_order}

        # 3. Align statement pairs into a bounded top-K heap (O(max_statement_pairs) peak RAM)
        statement_selector = _BoundedTopKSelector(max_statement_pairs)
        statement_pairs_evaluated = 0
        anchor_floor = max(_SUBJECT_SEMANTIC_FLOOR, statement_sim_threshold - 0.10)

        for chunk_pair in kept_chunk_pairs:
            stmts_a = statements_by_chunk.get(chunk_pair.chunk_a.chunk_id, [])
            stmts_b = statements_by_chunk.get(chunk_pair.chunk_b.chunk_id, [])
            if not stmts_a or not stmts_b:
                continue

            idx_a = [text_to_idx[st.text] for st in stmts_a]
            idx_b = [text_to_idx[st.text] for st in stmts_b]
            sim_mat = emb_matrix[idx_a] @ emb_matrix[idx_b].T

            for r_i, st_a in enumerate(stmts_a):
                subj_a = subj_cache[st_a.text]
                anchors_a = num_date_cache[st_a.text]
                for c_j, st_b in enumerate(stmts_b):
                    statement_pairs_evaluated += 1
                    sem_sim = float(sim_mat[r_i, c_j])

                    subj_b = subj_cache[st_b.text]
                    shared_subj = sorted(subj_a & subj_b)
                    union_count = len(subj_a | subj_b)
                    subj_jaccard = (len(shared_subj) / union_count) if union_count > 0 else 0.0

                    anchors_b = num_date_cache[st_b.text]
                    has_both_anchors = bool(anchors_a and anchors_b)
                    has_subject_correspondence = (
                        len(shared_subj) >= 2
                        or (len(shared_subj) >= 1 and subj_jaccard >= 0.50)
                    )

                    anchor_bonus = 0.0
                    if has_both_anchors and has_subject_correspondence and sem_sim >= anchor_floor:
                        anchor_bonus = _NUMERIC_DATE_ANCHOR_BONUS

                    alignment_score = min(1.0, max(-1.0, sem_sim + anchor_bonus))
                    if alignment_score >= statement_sim_threshold:
                        rank_key = (
                            -round(alignment_score, 6),
                            -round(sem_sim, 6),
                            chunk_pair.chunk_a.document_id.hex,
                            chunk_pair.chunk_b.document_id.hex,
                            chunk_pair.chunk_a.chunk_id.hex,
                            chunk_pair.chunk_b.chunk_id.hex,
                            st_a.statement_index,
                            st_b.statement_index,
                        )
                        statement_selector.push(
                            rank_key,
                            (
                                alignment_score,
                                sem_sim,
                                anchor_bonus,
                                shared_subj,
                                chunk_pair,
                                st_a,
                                st_b,
                            ),
                        )

        truncated = statement_selector.truncated
        capped_items = statement_selector.items()

        # 4. Run conservative contextual analysis on surviving aligned statement pairs
        aligned_pairs: List[AlignedStatementPair] = []
        for (
            align_score,
            sem_sim,
            anchor_bonus,
            shared_subj,
            chunk_pair,
            st_a,
            st_b,
        ) in capped_items:
            ctx_res = self._analyzer.analyze_pair(
                statement_a=st_a,
                statement_b=st_b,
                metadata_a=chunk_pair.chunk_a.metadata_json,
                metadata_b=chunk_pair.chunk_b.metadata_json,
            )
            aligned_pairs.append(
                AlignedStatementPair(
                    statement_a=st_a,
                    statement_b=st_b,
                    document_a_id=chunk_pair.chunk_a.document_id,
                    document_b_id=chunk_pair.chunk_b.document_id,
                    chunk_a_id=chunk_pair.chunk_a.chunk_id,
                    chunk_b_id=chunk_pair.chunk_b.chunk_id,
                    filename_a=chunk_pair.chunk_a.original_filename,
                    filename_b=chunk_pair.chunk_b.original_filename,
                    semantic_similarity=round(sem_sim, 6),
                    numeric_date_anchor_bonus=round(anchor_bonus, 6),
                    alignment_score=round(align_score, 6),
                    shared_subject_tokens=shared_subj,
                    chunk_similarity=chunk_pair.cosine_similarity,
                    context_markers_a=ctx_res.markers_a,
                    context_markers_b=ctx_res.markers_b,
                    context_differences=ctx_res.differences,
                    contextual_analysis=ctx_res,
                )
            )

        return aligned_pairs, total_statements_extracted, statement_pairs_evaluated, truncated

    def generate_candidates(
        self,
        db: Session,
        document_ids: Optional[Sequence[uuid.UUID]] = None,
        chunk_similarity_threshold: Optional[float] = None,
        statement_similarity_threshold: Optional[float] = None,
        max_chunk_pairs_per_doc: Optional[int] = None,
        max_statement_pairs: Optional[int] = None,
    ) -> CandidateGenerationResult:
        """
        Executes bounded cross-document chunk candidate generation, near-duplicate filtering,
        BGE statement alignment, and contextual divergence analysis.
        """
        eff_chunk_thresh = (
            settings.CONTRADICTION_CHUNK_SIMILARITY_THRESHOLD
            if chunk_similarity_threshold is None
            else float(chunk_similarity_threshold)
        )
        eff_stmt_thresh = (
            settings.CONTRADICTION_STATEMENT_SIMILARITY_THRESHOLD
            if statement_similarity_threshold is None
            else float(statement_similarity_threshold)
        )
        eff_max_chunk_pairs = (
            settings.CONTRADICTION_MAX_CHUNK_PAIRS_PER_DOC
            if max_chunk_pairs_per_doc is None
            else int(max_chunk_pairs_per_doc)
        )
        eff_max_stmt_pairs = (
            settings.CONTRADICTION_MAX_STATEMENT_PAIRS
            if max_statement_pairs is None
            else int(max_statement_pairs)
        )

        if not (0.0 <= eff_chunk_thresh <= 1.0):
            raise ValueError(f"chunk_similarity_threshold must be in [0.0, 1.0], got {eff_chunk_thresh}")
        if not (0.0 <= eff_stmt_thresh <= 1.0):
            raise ValueError(f"statement_similarity_threshold must be in [0.0, 1.0], got {eff_stmt_thresh}")
        if eff_max_chunk_pairs < 1:
            raise ValueError(f"max_chunk_pairs_per_doc must be >= 1, got {eff_max_chunk_pairs}")
        if eff_max_stmt_pairs < 1:
            raise ValueError(f"max_statement_pairs must be >= 1, got {eff_max_stmt_pairs}")

        scoped_docs, scope_mode = self._resolve_and_validate_scope(db, document_ids)
        scope_ids = [d.id for d in scoped_docs]

        if len(scoped_docs) < 2:
            return CandidateGenerationResult(
                scope_document_ids=scope_ids,
                chunk_candidates=[],
                near_duplicate_decisions=[],
                aligned_statement_pairs=[],
                stats=CandidateGenerationStats(
                    scope_mode=scope_mode,
                    documents_considered=len(scoped_docs),
                    total_chunks_scanned=0,
                    raw_chunk_pairs_above_threshold=0,
                    chunk_pairs_skipped_near_duplicate=0,
                    chunk_pairs_kept=0,
                    chunk_pairs_truncated=False,
                    statements_extracted=0,
                    statement_pairs_evaluated=0,
                    statement_pairs_aligned=0,
                    statement_pairs_truncated=False,
                    contextual_differences_found=0,
                    chunk_similarity_threshold=eff_chunk_thresh,
                    statement_similarity_threshold=eff_stmt_thresh,
                    near_duplicate_cosine_threshold=self._near_dup_cosine_threshold,
                    near_duplicate_jaccard_threshold=self._near_dup_jaccard_threshold,
                    max_chunk_pairs_per_doc=eff_max_chunk_pairs,
                    max_statement_pairs=eff_max_stmt_pairs,
                ),
            )

        dialect_name = db.bind.dialect.name if db.bind else "sqlite"
        if dialect_name == "postgresql":
            raw_pairs, total_chunks, raw_above_thresh, pre_truncated = self._find_chunk_pairs_postgres(
                db=db,
                docs=scoped_docs,
                chunk_sim_threshold=eff_chunk_thresh,
                max_pairs_per_doc=eff_max_chunk_pairs,
            )
        else:
            raw_pairs, total_chunks, raw_above_thresh, pre_truncated = self._find_chunk_pairs_sqlite(
                db=db,
                docs=scoped_docs,
                chunk_sim_threshold=eff_chunk_thresh,
                max_pairs_per_doc=eff_max_chunk_pairs,
            )

        capped_pairs, chunk_pairs_truncated = self._apply_global_chunk_cap_and_dedup(
            raw_pairs=raw_pairs,
            max_pairs_per_doc=eff_max_chunk_pairs,
            prior_truncated=pre_truncated,
        )
        kept_chunks, near_dup_decisions = self._filter_near_duplicates(capped_pairs)
        skipped_near_dup = sum(1 for dec in near_dup_decisions if dec.skipped)

        (
            aligned_statements,
            total_stmts_extracted,
            stmt_pairs_evaluated,
            stmt_pairs_truncated,
        ) = self._extract_and_align_statements(
            kept_chunk_pairs=kept_chunks,
            statement_sim_threshold=eff_stmt_thresh,
            max_statement_pairs=eff_max_stmt_pairs,
        )

        contextual_diff_count = sum(
            1 for pair in aligned_statements if pair.contextual_analysis.has_contextual_differences
        )

        logger.debug(
            "Candidate generation complete: docs=%d chunks=%d chunk_kept=%d near_dup_skipped=%d "
            "stmt_aligned=%d contextual_diffs=%d",
            len(scoped_docs),
            total_chunks,
            len(kept_chunks),
            skipped_near_dup,
            len(aligned_statements),
            contextual_diff_count,
        )

        return CandidateGenerationResult(
            scope_document_ids=scope_ids,
            chunk_candidates=kept_chunks,
            near_duplicate_decisions=near_dup_decisions,
            aligned_statement_pairs=aligned_statements,
            stats=CandidateGenerationStats(
                scope_mode=scope_mode,
                documents_considered=len(scoped_docs),
                total_chunks_scanned=total_chunks,
                raw_chunk_pairs_above_threshold=raw_above_thresh,
                chunk_pairs_skipped_near_duplicate=skipped_near_dup,
                chunk_pairs_kept=len(kept_chunks),
                chunk_pairs_truncated=chunk_pairs_truncated,
                statements_extracted=total_stmts_extracted,
                statement_pairs_evaluated=stmt_pairs_evaluated,
                statement_pairs_aligned=len(aligned_statements),
                statement_pairs_truncated=stmt_pairs_truncated,
                contextual_differences_found=contextual_diff_count,
                chunk_similarity_threshold=eff_chunk_thresh,
                statement_similarity_threshold=eff_stmt_thresh,
                near_duplicate_cosine_threshold=self._near_dup_cosine_threshold,
                near_duplicate_jaccard_threshold=self._near_dup_jaccard_threshold,
                max_chunk_pairs_per_doc=eff_max_chunk_pairs,
                max_statement_pairs=eff_max_stmt_pairs,
            ),
        )


candidate_generator = CandidateGeneratorService()
