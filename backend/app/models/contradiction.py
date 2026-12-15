"""SQLAlchemy ORM models for Phase 6.2 Cross-Document Contradiction Detection."""

from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple
import uuid
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import JSON
from app.db.base import Base

if TYPE_CHECKING:
    from app.models.chunk import Chunk
    from app.models.document import Document


def canonicalize_document_pair(
    doc_id_1: uuid.UUID,
    doc_id_2: uuid.UUID,
) -> Tuple[uuid.UUID, uuid.UUID, bool]:
    """
    Orders two distinct document UUIDs canonically (smaller UUID first) to prevent
    symmetric duplicate ContradictionRecord entries.

    Returns:
        (canonical_doc_a, canonical_doc_b, swapped)
        where swapped is True if (doc_id_1, doc_id_2) had to be reordered.
    """
    if doc_id_1 == doc_id_2:
        raise ValueError("ContradictionRecord requires two distinct documents (document_a_id != document_b_id).")
    if doc_id_1.hex < doc_id_2.hex:
        return doc_id_1, doc_id_2, False
    return doc_id_2, doc_id_1, True


class ContradictionRun(Base):
    """Persists execution telemetry, scope, configuration, and staleness state for a contradiction scan."""

    __tablename__ = "contradiction_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        index=True,
    )
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="pending",
        index=True,
        comment="Lifecycle status: pending, running, completed, failed, stale",
    )
    scope_document_ids: Mapped[List[str]] = mapped_column(
        JSON,
        nullable=False,
        default=list,
        comment="Sorted list of document UUID strings included in this scan scope",
    )
    corpus_fingerprint: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
        comment="SHA-256 fingerprint combining document versions, model revision, and detection config",
    )
    chunk_pairs_evaluated: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    statement_pairs_evaluated: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    contradictions_found: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    contextual_differences_found: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )
    truncated: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        comment="True if candidate statement pairs exceeded CONTRADICTION_MAX_STATEMENT_PAIRS",
    )
    model_name: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )
    model_revision: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
    )
    config_snapshot: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
        comment="Snapshot of similarity thresholds, NLI thresholds, and caps active during run",
    )
    duration_ms: Mapped[Optional[float]] = mapped_column(
        Float,
        nullable=True,
    )
    error_message: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    records: Mapped[List["ContradictionRecord"]] = relationship(
        "ContradictionRecord",
        back_populates="run",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        return (
            f"<ContradictionRun id={self.id} status={self.status} "
            f"contradictions={self.contradictions_found}>"
        )


class ContradictionRecord(Base):
    """Persists a detected cross-document disagreement or contextual divergence with provenance."""

    __tablename__ = "contradiction_records"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
        index=True,
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("contradiction_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    document_a_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    document_b_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_a_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chunks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_b_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chunks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Conflicting statements and exact chunk-relative offsets
    statement_a: Mapped[str] = mapped_column(Text, nullable=False)
    statement_b: Mapped[str] = mapped_column(Text, nullable=False)
    char_start_a: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    char_end_a: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    char_start_b: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    char_end_b: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    page_start_a: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    page_end_a: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    page_start_b: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    page_end_b: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Classification & bidirectional NLI scores
    category: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
        index=True,
    )
    severity: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        index=True,
    )
    directionality: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )
    forward_scores_json: Mapped[Dict[str, float]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    reverse_scores_json: Mapped[Dict[str, float]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    max_contradiction_score: Mapped[float] = mapped_column(Float, nullable=False)
    min_contradiction_score: Mapped[float] = mapped_column(Float, nullable=False)
    max_entailment_score: Mapped[float] = mapped_column(Float, nullable=False)
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)

    # Contextual metadata and explanation
    context_markers_a: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    context_markers_b: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    context_differences: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        nullable=False,
        default=dict,
    )
    explanation: Mapped[str] = mapped_column(Text, nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
        index=True,
    )

    run: Mapped["ContradictionRun"] = relationship(
        "ContradictionRun",
        back_populates="records",
    )
    document_a: Mapped["Document"] = relationship(
        "Document",
        foreign_keys=[document_a_id],
        passive_deletes=True,
    )
    document_b: Mapped["Document"] = relationship(
        "Document",
        foreign_keys=[document_b_id],
        passive_deletes=True,
    )
    chunk_a: Mapped["Chunk"] = relationship(
        "Chunk",
        foreign_keys=[chunk_a_id],
        passive_deletes=True,
    )
    chunk_b: Mapped["Chunk"] = relationship(
        "Chunk",
        foreign_keys=[chunk_b_id],
        passive_deletes=True,
    )

    __table_args__ = (
        CheckConstraint("document_a_id < document_b_id", name="ck_contradiction_canonical_doc_order"),
        Index("ix_contradiction_records_doc_pair", "document_a_id", "document_b_id"),
    )

    def __repr__(self) -> str:
        return (
            f"<ContradictionRecord id={self.id} category={self.category} "
            f"docs=({self.document_a_id}, {self.document_b_id})>"
        )
