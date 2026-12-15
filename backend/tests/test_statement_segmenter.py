"""Unit tests for Phase 6.2 Task 2 deterministic StatementSegmenter."""

import uuid
from unittest.mock import patch
import pytest

from app.services.contradiction.statement_segmenter import (
    ExtractedStatement,
    StatementSegmenter,
    statement_segmenter,
)
from app.services.rag.semantic_verifier import claim_verifier_service
from tests.test_semantic_verifier import MockFastTokenizer


class TestStatementSegmenter:
    """Comprehensive tests for deterministic chunk-to-statement decomposition."""

    @pytest.fixture
    def segmenter(self) -> StatementSegmenter:
        return StatementSegmenter(tokenizer=MockFastTokenizer(), max_tokens=70)

    def _assert_exact_offsets(self, chunk_text: str, statements: list[ExtractedStatement]) -> None:
        for idx, stmt in enumerate(statements):
            assert stmt.statement_index == idx
            assert chunk_text[stmt.char_start : stmt.char_end] == stmt.text
            assert 0 < stmt.token_count <= 70

    def test_basic_multi_sentence_segmentation_and_exact_offsets(self, segmenter: StatementSegmenter):
        """Splits standard sentences and guarantees exact chunk-relative offsets."""
        chunk = (
            "The project deadline is 30 June 2026. "
            "All engineering teams must submit deliverables by 5:00 PM! "
            "Are external contractors included in this schedule?"
        )
        stmts = segmenter.segment_chunk(chunk)
        self._assert_exact_offsets(chunk, stmts)
        assert [s.text for s in stmts] == [
            "The project deadline is 30 June 2026.",
            "All engineering teams must submit deliverables by 5:00 PM!",
            "Are external contractors included in this schedule?",
        ]

    def test_abbreviations_do_not_cause_false_splits(self, segmenter: StatementSegmenter):
        """Standard abbreviations (Dr., Mr., Inc., Jan., e.g., i.e., U.S., Fig., etc.) stay intact."""
        chunk = (
            "Dr. Jane Smith from Acme Inc. met Mr. Bob Lee on Jan. 15, 2026. "
            "The U.S. policy covers approved formats, e.g. PDF and DOCX files, per Fig. 2."
        )
        stmts = segmenter.segment_chunk(chunk)
        self._assert_exact_offsets(chunk, stmts)
        assert len(stmts) == 2
        assert stmts[0].text == "Dr. Jane Smith from Acme Inc. met Mr. Bob Lee on Jan. 15, 2026."
        assert stmts[1].text == "The U.S. policy covers approved formats, e.g. PDF and DOCX files, per Fig. 2."

    def test_decimals_versions_and_dates_stay_intact(self, segmenter: StatementSegmenter):
        """Decimals, semantic version strings, currencies, and dates do not break mid-token."""
        chunk = (
            "Version v1.5 enforces a 25.5 MB upload limit and threshold 0.60 as of 30 June 2026. "
            "Release 2.0.1 raised the limit to $1.25M for enterprise tier."
        )
        stmts = segmenter.segment_chunk(chunk)
        self._assert_exact_offsets(chunk, stmts)
        assert len(stmts) == 2
        assert "v1.5" in stmts[0].text
        assert "25.5 MB" in stmts[0].text
        assert "2.0.1" in stmts[1].text
        assert "$1.25M" in stmts[1].text

    def test_numbered_lists_and_bullet_points(self, segmenter: StatementSegmenter):
        """Numbered lists and bullets separate cleanly without breaking after list prefixes."""
        chunk = (
            "Security policy requirements:\n"
            "- Maximum upload size is 25 MB for all accounts.\n"
            "* All API traffic must enforce TLS 1.3 encryption.\n"
            "1. Passwords must rotate every 90 days.\n"
            "2) Audit logs must be retained for 365 days."
        )
        stmts = segmenter.segment_chunk(chunk)
        self._assert_exact_offsets(chunk, stmts)
        assert len(stmts) >= 4
        assert any("Maximum upload size is 25 MB" in s.text for s in stmts)
        assert any("All API traffic must enforce TLS 1.3" in s.text for s in stmts)
        assert any("1. Passwords must rotate every 90 days." == s.text for s in stmts)
        assert any("2) Audit logs must be retained for 365 days." == s.text for s in stmts)

    def test_short_fragment_merging_within_budget(self, segmenter: StatementSegmenter):
        """Very short fragments are merged cleanly with adjacent sentences while preserving offsets."""
        chunk = (
            "Note: Policy updated. "
            "The maximum document upload limit is strictly enforced at 25 megabytes across all tiers."
        )
        stmts = segmenter.segment_chunk(chunk)
        self._assert_exact_offsets(chunk, stmts)
        # "Note: Policy updated." is < 25 chars and merges forward cleanly
        assert len(stmts) == 1
        assert stmts[0].text == chunk

    def test_long_statement_split_at_clause_boundaries(self, segmenter: StatementSegmenter):
        """Oversized multi-clause sentence (>70 tokens) splits at clause delimiters without silent truncation."""
        long_clause_1 = " ".join(f"alpha{i}" for i in range(45))
        long_clause_2 = " ".join(f"beta{i}" for i in range(45))
        chunk = f"{long_clause_1}; {long_clause_2}."

        assert segmenter.count_tokens(chunk) > 70
        stmts = segmenter.segment_chunk(chunk)
        self._assert_exact_offsets(chunk, stmts)
        assert len(stmts) >= 2
        # Combined statements cover all words without silent truncation
        rejoined = " ".join(s.text for s in stmts)
        assert "alpha0" in rejoined and "alpha44" in rejoined
        assert "beta0" in rejoined and "beta44" in rejoined

    def test_exact_70_token_boundary_and_71_token_split(self, segmenter: StatementSegmenter):
        """A 70-token statement stays single; a 75-token statement splits so every piece is <= 70 tokens."""
        words_70 = " ".join(f"c{i:02d}" for i in range(70))
        assert segmenter.count_tokens(words_70) == 70
        stmts_70 = segmenter.segment_chunk(words_70)
        self._assert_exact_offsets(words_70, stmts_70)
        assert len(stmts_70) == 1
        assert stmts_70[0].token_count == 70

        words_75 = " ".join(f"c{i:02d}" for i in range(75))
        assert segmenter.count_tokens(words_75) == 75
        stmts_75 = segmenter.segment_chunk(words_75)
        self._assert_exact_offsets(words_75, stmts_75)
        assert len(stmts_75) >= 2
        assert all(s.token_count <= 70 for s in stmts_75)
        # Verify c74 is NOT dropped
        assert "c74" in stmts_75[-1].text

    def test_empty_whitespace_and_punctuation_only_chunks(self, segmenter: StatementSegmenter):
        """Empty, whitespace-only, or punctuation-only chunks return an empty list."""
        assert segmenter.segment_chunk("") == []
        assert segmenter.segment_chunk("   \n\t\r\n  \u00a0 ") == []
        assert segmenter.segment_chunk("--- ... ! ?") == []

    def test_unicode_and_unusual_whitespace_preserves_exact_offsets(self, segmenter: StatementSegmenter):
        """Non-breaking spaces, zero-width edges, smart quotes, and accented text preserve exact char slicing."""
        chunk = (
            "\u200bThe café\u00a0deadline is “30 June 2026” — confirmed by management.\n\n"
            "The backup\u00a0site remains in Zürich!"
        )
        stmts = segmenter.segment_chunk(chunk)
        self._assert_exact_offsets(chunk, stmts)
        assert len(stmts) == 2
        assert "café\u00a0deadline" in stmts[0].text
        assert not stmts[0].text.startswith("\u200b")
        assert "Zürich!" in stmts[1].text

    def test_duplicate_statements_within_chunk_deduplicated(self, segmenter: StatementSegmenter):
        """Exact repeated statements within one chunk are emitted once."""
        chunk = "The limit is 25 MB. The limit is 25 MB. Latency target is 200 ms."
        stmts = segmenter.segment_chunk(chunk)
        self._assert_exact_offsets(chunk, stmts)
        assert len(stmts) == 2

    def test_surrounding_context_and_provenance_preserved(self, segmenter: StatementSegmenter):
        """Statements preserve chunk/doc/page provenance and surrounding context including chunk header."""
        cid = uuid.uuid4()
        did = uuid.uuid4()
        chunk = (
            "Q1 2026 Financial Targets\n"
            + ("Background preamble sentence that fills context window. " * 6)
            + "Revenue target is $12 million for Q1."
        )
        stmts = segmenter.segment_chunk(
            chunk,
            chunk_id=cid,
            document_id=did,
            page_start=4,
            page_end=5,
            metadata_json={"section": "finance"},
        )
        self._assert_exact_offsets(chunk, stmts)
        last = stmts[-1]
        assert "Revenue target is $12 million for Q1." in last.text
        assert "Q1 2026 Financial Targets" in last.surrounding_context
        assert last.chunk_id == cid
        assert last.document_id == did
        assert last.page_start == 4
        assert last.page_end == 5
        assert last.metadata_json == {"section": "finance"}

    def test_deterministic_repeated_execution(self, segmenter: StatementSegmenter):
        """Repeated calls produce identical statements, offsets, and token counts."""
        chunk = (
            "Policy A mandates 30-day log retention. "
            "However, Dr. Lee noted exceptions for staging environments (v1.5)!"
        )
        run1 = segmenter.segment_chunk(chunk)
        run2 = segmenter.segment_chunk(chunk)
        assert run1 == run2

    def test_does_not_load_cross_encoder_weights_for_tokenization(self):
        """Segmenter must load only AutoTokenizer (never CrossEncoder model weights)."""
        assert statement_segmenter._tokenizer is None
        assert claim_verifier_service._model is None

        mock_tok = MockFastTokenizer()
        with patch("app.services.contradiction.statement_segmenter.AutoTokenizer.from_pretrained", return_value=mock_tok) as mock_auto, \
             patch("app.services.rag.semantic_verifier.CrossEncoder") as mock_ce:
            seg = StatementSegmenter(model_name="cross-encoder/nli-deberta-v3-small", model_revision="fa2804872c3b4bd748f38c0185cc85775361e735")
            stmts = seg.segment_chunk("Document A states the limit is 25 MB.")

            assert len(stmts) == 1
            mock_auto.assert_called_once_with(
                "cross-encoder/nli-deberta-v3-small",
                revision="fa2804872c3b4bd748f38c0185cc85775361e735",
            )
            mock_ce.assert_not_called()
            assert claim_verifier_service._model is None
