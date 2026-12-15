"""Add contradiction_runs and contradiction_records tables for Phase 6.2.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-15 15:00:00.000000

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0004"
down_revision: Union[str, None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Create contradiction_runs table
    op.create_table(
        "contradiction_runs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("status", sa.String(length=20), server_default="pending", nullable=False),
        sa.Column("scope_document_ids", sa.JSON(), server_default="[]", nullable=False),
        sa.Column("corpus_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("chunk_pairs_evaluated", sa.Integer(), server_default="0", nullable=False),
        sa.Column("statement_pairs_evaluated", sa.Integer(), server_default="0", nullable=False),
        sa.Column("contradictions_found", sa.Integer(), server_default="0", nullable=False),
        sa.Column("contextual_differences_found", sa.Integer(), server_default="0", nullable=False),
        sa.Column("truncated", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("model_name", sa.String(length=200), nullable=False),
        sa.Column("model_revision", sa.String(length=64), nullable=True),
        sa.Column("config_snapshot", sa.JSON(), server_default="{}", nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(op.f("ix_contradiction_runs_id"), "contradiction_runs", ["id"], unique=False)
    op.create_index(op.f("ix_contradiction_runs_status"), "contradiction_runs", ["status"], unique=False)
    op.create_index(
        op.f("ix_contradiction_runs_corpus_fingerprint"),
        "contradiction_runs",
        ["corpus_fingerprint"],
        unique=False,
    )
    op.create_index(op.f("ix_contradiction_runs_created_at"), "contradiction_runs", ["created_at"], unique=False)

    # 2. Create contradiction_records table
    op.create_table(
        "contradiction_records",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("contradiction_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "document_a_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "document_b_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "chunk_a_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chunks.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "chunk_b_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chunks.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("statement_a", sa.Text(), nullable=False),
        sa.Column("statement_b", sa.Text(), nullable=False),
        sa.Column("char_start_a", sa.Integer(), nullable=True),
        sa.Column("char_end_a", sa.Integer(), nullable=True),
        sa.Column("char_start_b", sa.Integer(), nullable=True),
        sa.Column("char_end_b", sa.Integer(), nullable=True),
        sa.Column("page_start_a", sa.Integer(), nullable=True),
        sa.Column("page_end_a", sa.Integer(), nullable=True),
        sa.Column("page_start_b", sa.Integer(), nullable=True),
        sa.Column("page_end_b", sa.Integer(), nullable=True),
        sa.Column("category", sa.String(length=50), nullable=False),
        sa.Column("severity", sa.String(length=20), nullable=False),
        sa.Column("directionality", sa.String(length=30), nullable=False),
        sa.Column("forward_scores_json", sa.JSON(), server_default="{}", nullable=False),
        sa.Column("reverse_scores_json", sa.JSON(), server_default="{}", nullable=False),
        sa.Column("max_contradiction_score", sa.Float(), nullable=False),
        sa.Column("min_contradiction_score", sa.Float(), nullable=False),
        sa.Column("max_entailment_score", sa.Float(), nullable=False),
        sa.Column("similarity_score", sa.Float(), nullable=False),
        sa.Column("context_markers_a", sa.JSON(), server_default="{}", nullable=False),
        sa.Column("context_markers_b", sa.JSON(), server_default="{}", nullable=False),
        sa.Column("context_differences", sa.JSON(), server_default="{}", nullable=False),
        sa.Column("explanation", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("document_a_id < document_b_id", name="ck_contradiction_canonical_doc_order"),
    )
    op.create_index(op.f("ix_contradiction_records_id"), "contradiction_records", ["id"], unique=False)
    op.create_index(op.f("ix_contradiction_records_run_id"), "contradiction_records", ["run_id"], unique=False)
    op.create_index(
        op.f("ix_contradiction_records_document_a_id"),
        "contradiction_records",
        ["document_a_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_contradiction_records_document_b_id"),
        "contradiction_records",
        ["document_b_id"],
        unique=False,
    )
    op.create_index(op.f("ix_contradiction_records_chunk_a_id"), "contradiction_records", ["chunk_a_id"], unique=False)
    op.create_index(op.f("ix_contradiction_records_chunk_b_id"), "contradiction_records", ["chunk_b_id"], unique=False)
    op.create_index(op.f("ix_contradiction_records_category"), "contradiction_records", ["category"], unique=False)
    op.create_index(op.f("ix_contradiction_records_severity"), "contradiction_records", ["severity"], unique=False)
    op.create_index(op.f("ix_contradiction_records_created_at"), "contradiction_records", ["created_at"], unique=False)
    op.create_index(
        "ix_contradiction_records_doc_pair",
        "contradiction_records",
        ["document_a_id", "document_b_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_contradiction_records_doc_pair", table_name="contradiction_records")
    op.drop_index(op.f("ix_contradiction_records_created_at"), table_name="contradiction_records")
    op.drop_index(op.f("ix_contradiction_records_severity"), table_name="contradiction_records")
    op.drop_index(op.f("ix_contradiction_records_category"), table_name="contradiction_records")
    op.drop_index(op.f("ix_contradiction_records_chunk_b_id"), table_name="contradiction_records")
    op.drop_index(op.f("ix_contradiction_records_chunk_a_id"), table_name="contradiction_records")
    op.drop_index(op.f("ix_contradiction_records_document_b_id"), table_name="contradiction_records")
    op.drop_index(op.f("ix_contradiction_records_document_a_id"), table_name="contradiction_records")
    op.drop_index(op.f("ix_contradiction_records_run_id"), table_name="contradiction_records")
    op.drop_index(op.f("ix_contradiction_records_id"), table_name="contradiction_records")
    op.drop_table("contradiction_records")

    op.drop_index(op.f("ix_contradiction_runs_created_at"), table_name="contradiction_runs")
    op.drop_index(op.f("ix_contradiction_runs_corpus_fingerprint"), table_name="contradiction_runs")
    op.drop_index(op.f("ix_contradiction_runs_status"), table_name="contradiction_runs")
    op.drop_index(op.f("ix_contradiction_runs_id"), table_name="contradiction_runs")
    op.drop_table("contradiction_runs")
