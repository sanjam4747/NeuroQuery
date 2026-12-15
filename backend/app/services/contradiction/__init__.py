"""Cross-document contradiction detection package (Phase 6.2)."""

from app.services.contradiction.statement_segmenter import (
    ExtractedStatement,
    StatementSegmenter,
    statement_segmenter,
)

__all__ = [
    "ExtractedStatement",
    "StatementSegmenter",
    "statement_segmenter",
]
