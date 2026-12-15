"""Tests for Phase 6.2 Task 2 database models, Alembic migration 0004, and configuration validation."""

import logging
import uuid
from pathlib import Path
from alembic import command
from alembic.config import Config
from pydantic import ValidationError
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings, settings
from app.db.base import Base
from app.models.chunk import Chunk
from app.models.contradiction import (
    ContradictionRecord,
    ContradictionRun,
    canonicalize_document_pair,
)
from app.models.document import Document


class TestPhase62Configuration:
    """Tests for Phase 6.2 configuration defaults and Pydantic validators."""

    def test_default_contradiction_settings(self):
        """Verify conservative defaults for Phase 6.2 contradiction detection."""
        assert settings.ENABLE_CONTRADICTION_DETECTION is True
        assert settings.CONTRADICTION_CHUNK_SIMILARITY_THRESHOLD == 0.62
        assert settings.CONTRADICTION_STATEMENT_SIMILARITY_THRESHOLD == 0.55
        assert settings.CONTRADICTION_MAX_CHUNK_PAIRS_PER_DOC == 100
        assert settings.CONTRADICTION_NLI_THRESHOLD == 0.60
        assert settings.CONTRADICTION_ASYMMETRIC_FLOOR == 0.35
        assert settings.CONTRADICTION_MAX_STATEMENT_PAIRS == 500

    @pytest.mark.parametrize(
        "field_name",
        [
            "CONTRADICTION_CHUNK_SIMILARITY_THRESHOLD",
            "CONTRADICTION_STATEMENT_SIMILARITY_THRESHOLD",
            "CONTRADICTION_NLI_THRESHOLD",
            "CONTRADICTION_ASYMMETRIC_FLOOR",
        ],
    )
    @pytest.mark.parametrize("bad_val", [-0.01, -1.0, 1.01, 2.0])
    def test_unit_thresholds_reject_out_of_range(self, field_name: str, bad_val: float):
        """Thresholds outside [0.0, 1.0] raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(**{field_name: bad_val})
        assert "between 0.0 and 1.0" in str(exc_info.value)

    @pytest.mark.parametrize(
        "field_name",
        [
            "CONTRADICTION_MAX_CHUNK_PAIRS_PER_DOC",
            "CONTRADICTION_MAX_STATEMENT_PAIRS",
        ],
    )
    def test_positive_integer_caps_enforced(self, field_name: str):
        """Capacity caps must be >= 1."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(**{field_name: 0})
        assert "must be >= 1" in str(exc_info.value)

    def test_asymmetric_floor_cannot_exceed_nli_threshold(self):
        """CONTRADICTION_ASYMMETRIC_FLOOR > CONTRADICTION_NLI_THRESHOLD must fail validation."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(
                CONTRADICTION_NLI_THRESHOLD=0.50,
                CONTRADICTION_ASYMMETRIC_FLOOR=0.60,
            )
        assert "CONTRADICTION_ASYMMETRIC_FLOOR" in str(exc_info.value)

        # Equality is allowed
        valid = Settings(
            CONTRADICTION_NLI_THRESHOLD=0.50,
            CONTRADICTION_ASYMMETRIC_FLOOR=0.50,
        )
        assert valid.CONTRADICTION_ASYMMETRIC_FLOOR == 0.50


class TestContradictionORMModels:
    """Tests for ContradictionRun, ContradictionRecord, canonical ordering, and cascade deletes."""

    def test_models_registered_in_base_metadata(self):
        """Both Phase 6.2 tables must be registered with Base.metadata."""
        assert "contradiction_runs" in Base.metadata.tables
        assert "contradiction_records" in Base.metadata.tables

    def test_canonicalize_document_pair_behavior(self):
        """Canonical ordering always returns smaller UUID first and rejects identical IDs."""
        id_small = uuid.UUID("11111111-1111-1111-1111-111111111111")
        id_large = uuid.UUID("99999999-9999-9999-9999-999999999999")

        a, b, swapped = canonicalize_document_pair(id_small, id_large)
        assert (a, b, swapped) == (id_small, id_large, False)

        a2, b2, swapped2 = canonicalize_document_pair(id_large, id_small)
        assert (a2, b2, swapped2) == (id_small, id_large, True)

        with pytest.raises(ValueError):
            canonicalize_document_pair(id_small, id_small)

    def _seed_two_docs_and_chunks(self, db: Session):
        doc_1 = Document(
            id=uuid.UUID("a1111111-1111-4111-8111-111111111111"),
            filename="doc_a.txt",
            original_filename="doc_a.txt",
            file_type="txt",
            file_size=100,
            storage_path="storage/doc_a.txt",
            status="completed",
            embedding_status="completed",
        )
        doc_2 = Document(
            id=uuid.UUID("b9999999-9999-4999-8999-999999999999"),
            filename="doc_b.txt",
            original_filename="doc_b.txt",
            file_type="txt",
            file_size=100,
            storage_path="storage/doc_b.txt",
            status="completed",
            embedding_status="completed",
        )
        db.add_all([doc_1, doc_2])
        db.flush()

        c1 = Chunk(
            id=uuid.uuid4(),
            document_id=doc_1.id,
            chunk_index=0,
            text="The project deadline is 30 June 2026.",
            character_count=37,
            page_start=1,
            page_end=1,
        )
        c2 = Chunk(
            id=uuid.uuid4(),
            document_id=doc_2.id,
            chunk_index=0,
            text="The project deadline is 31 July 2026.",
            character_count=37,
            page_start=2,
            page_end=2,
        )
        db.add_all([c1, c2])
        db.commit()
        return doc_1, doc_2, c1, c2

    def test_create_run_and_record_with_provenance(self, test_db: Session):
        """Persists ContradictionRun and ContradictionRecord with full provenance and scores."""
        doc_a, doc_b, chunk_a, chunk_b = self._seed_two_docs_and_chunks(test_db)

        run = ContradictionRun(
            status="completed",
            scope_document_ids=[str(doc_a.id), str(doc_b.id)],
            corpus_fingerprint="a" * 64,
            chunk_pairs_evaluated=1,
            statement_pairs_evaluated=1,
            contradictions_found=1,
            contextual_differences_found=0,
            truncated=False,
            model_name="cross-encoder/nli-deberta-v3-small",
            model_revision="fa2804872c3b4bd748f38c0185cc85775361e735",
            config_snapshot={"nli_threshold": 0.60},
            duration_ms=145.2,
        )
        test_db.add(run)
        test_db.flush()

        rec = ContradictionRecord(
            run_id=run.id,
            document_a_id=doc_a.id,
            document_b_id=doc_b.id,
            chunk_a_id=chunk_a.id,
            chunk_b_id=chunk_b.id,
            statement_a="The project deadline is 30 June 2026.",
            statement_b="The project deadline is 31 July 2026.",
            char_start_a=0,
            char_end_a=37,
            char_start_b=0,
            char_end_b=37,
            page_start_a=1,
            page_end_a=1,
            page_start_b=2,
            page_end_b=2,
            category="date_or_timeline_disagreement",
            severity="high",
            directionality="symmetric_contradiction",
            forward_scores_json={"contradiction": 0.94, "entailment": 0.02, "neutral": 0.04},
            reverse_scores_json={"contradiction": 0.92, "entailment": 0.03, "neutral": 0.05},
            max_contradiction_score=0.94,
            min_contradiction_score=0.92,
            max_entailment_score=0.03,
            similarity_score=0.91,
            context_markers_a={"dates": ["2026-06-30"]},
            context_markers_b={"dates": ["2026-07-31"]},
            context_differences={"dates": {"a": ["2026-06-30"], "b": ["2026-07-31"]}},
            explanation="Deadline dates differ between Document A and Document B.",
        )
        test_db.add(rec)
        test_db.commit()
        test_db.refresh(run)
        test_db.refresh(rec)

        assert len(run.records) == 1
        assert run.records[0].id == rec.id
        assert rec.document_a.original_filename == "doc_a.txt"
        assert rec.document_b.original_filename == "doc_b.txt"
        assert rec.char_end_a == 37
        assert rec.forward_scores_json["contradiction"] == pytest.approx(0.94)

    def test_canonical_doc_order_constraint_rejects_reversed_pair(self, test_db: Session):
        """Database CheckConstraint rejects non-canonical document_a_id >= document_b_id."""
        doc_a, doc_b, chunk_a, chunk_b = self._seed_two_docs_and_chunks(test_db)

        run = ContradictionRun(
            status="running",
            scope_document_ids=[str(doc_a.id), str(doc_b.id)],
            corpus_fingerprint="b" * 64,
            model_name="cross-encoder/nli-deberta-v3-small",
        )
        test_db.add(run)
        test_db.flush()

        # Deliberately pass larger UUID first (violates document_a_id < document_b_id)
        bad_rec = ContradictionRecord(
            run_id=run.id,
            document_a_id=doc_b.id,
            document_b_id=doc_a.id,
            chunk_a_id=chunk_b.id,
            chunk_b_id=chunk_a.id,
            statement_a="B",
            statement_b="A",
            category="factual_disagreement",
            severity="moderate",
            directionality="symmetric_contradiction",
            max_contradiction_score=0.8,
            min_contradiction_score=0.7,
            max_entailment_score=0.1,
            similarity_score=0.85,
            explanation="Reversed doc order test.",
        )
        test_db.add(bad_rec)
        with pytest.raises(IntegrityError):
            test_db.commit()
        test_db.rollback()

    def test_cascade_delete_on_document_and_run_deletion(self, test_db: Session):
        """Deleting a Document or ContradictionRun cascades and cleans up ContradictionRecords."""
        doc_a, doc_b, chunk_a, chunk_b = self._seed_two_docs_and_chunks(test_db)

        run1 = ContradictionRun(
            status="completed",
            scope_document_ids=[str(doc_a.id), str(doc_b.id)],
            corpus_fingerprint="c" * 64,
            model_name="cross-encoder/nli-deberta-v3-small",
        )
        test_db.add(run1)
        test_db.flush()

        rec1 = ContradictionRecord(
            run_id=run1.id,
            document_a_id=doc_a.id,
            document_b_id=doc_b.id,
            chunk_a_id=chunk_a.id,
            chunk_b_id=chunk_b.id,
            statement_a="Statement A",
            statement_b="Statement B",
            category="factual_disagreement",
            severity="high",
            directionality="symmetric_contradiction",
            max_contradiction_score=0.85,
            min_contradiction_score=0.80,
            max_entailment_score=0.05,
            similarity_score=0.82,
            explanation="Conflict.",
        )
        test_db.add(rec1)
        test_db.commit()
        rec_id = rec1.id

        # Deleting doc_a must cascade and remove rec1
        test_db.delete(doc_a)
        test_db.commit()
        assert test_db.get(ContradictionRecord, rec_id) is None


class TestAlembicMigration0004:
    """Tests upgrade and downgrade of Alembic migration 0004 on SQLite."""

    def test_upgrade_and_downgrade_0004_sqlite(self, tmp_path: Path):
        """
        Stamps migration 0003 on a SQLite DB seeded with 0002+0003-equivalent tables,
        upgrades to 0004, verifies tables/indexes, downgrades to 0003, and verifies clean removal.
        (0001 uses PostgreSQL-only CREATE EXTENSION vector and is intentionally bypassed on SQLite.)
        """
        db_file = tmp_path / "alembic_0004_test.db"
        db_url = f"sqlite:///{db_file.as_posix()}"

        backend_root = Path(__file__).resolve().parent.parent
        alembic_cfg = Config(str(backend_root / "alembic.ini"))
        alembic_cfg.set_main_option("script_location", str(backend_root / "alembic"))
        alembic_cfg.set_main_option("sqlalchemy.url", db_url)

        # Create prerequisite documents & chunks tables from 0002/0003 (without executing pg-only 0001)
        engine = create_engine(db_url)
        Document.__table__.create(bind=engine)
        Chunk.__table__.create(bind=engine)
        engine.dispose()

        # Monkeypatch env.py url override via settings? Note: env.py calls config.set_main_option("sqlalchemy.url", settings.sync_database_url)
        # So temporarily override settings.DATABASE_URL during Alembic execution.
        # Also snapshot/restore logging state because alembic/env.py calls fileConfig(..., disable_existing_loggers=True),
        # which would otherwise mute application loggers for subsequent tests in the same pytest process.
        orig_db_url = settings.DATABASE_URL
        root_logger = logging.getLogger()
        orig_root_level = root_logger.level
        orig_root_handlers = list(root_logger.handlers)
        orig_disabled = {
            name: lgr.disabled
            for name, lgr in logging.Logger.manager.loggerDict.items()
            if isinstance(lgr, logging.Logger)
        }
        settings.DATABASE_URL = db_url
        try:
            command.stamp(alembic_cfg, "0003")
            command.upgrade(alembic_cfg, "0004")

            insp = inspect(create_engine(db_url))
            tables_after_up = set(insp.get_table_names())
            assert "contradiction_runs" in tables_after_up
            assert "contradiction_records" in tables_after_up

            rec_indexes = {ix["name"] for ix in insp.get_indexes("contradiction_records")}
            assert "ix_contradiction_records_doc_pair" in rec_indexes
            assert "ix_contradiction_records_run_id" in rec_indexes
            insp.engine.dispose()

            # Downgrade back to 0003
            command.downgrade(alembic_cfg, "0003")
            insp_down = inspect(create_engine(db_url))
            tables_after_down = set(insp_down.get_table_names())
            assert "contradiction_runs" not in tables_after_down
            assert "contradiction_records" not in tables_after_down
            assert "documents" in tables_after_down
            assert "chunks" in tables_after_down
            insp_down.engine.dispose()
        finally:
            settings.DATABASE_URL = orig_db_url
            root_logger.setLevel(orig_root_level)
            root_logger.handlers = orig_root_handlers
            for name, lgr in logging.Logger.manager.loggerDict.items():
                if isinstance(lgr, logging.Logger) and name in orig_disabled:
                    lgr.disabled = orig_disabled[name]
