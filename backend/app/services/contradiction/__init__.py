"""Cross-document contradiction detection package (Phase 6.2)."""

from app.services.contradiction.candidate_generator import (
    AlignedStatementPair,
    CandidateGenerationResult,
    CandidateGenerationStats,
    CandidateGeneratorService,
    ChunkCandidatePair,
    ChunkReference,
    ContradictionValidationError,
    DEFAULT_NEAR_DUPLICATE_COSINE_THRESHOLD,
    DEFAULT_NEAR_DUPLICATE_JACCARD_THRESHOLD,
    NearDuplicateDecision,
    candidate_generator,
)
from app.services.contradiction.contextual_analyzer import (
    ALL_CONTEXT_CATEGORIES,
    EXPLANATORY_CONTEXT_CATEGORIES,
    ContextualAnalysisResult,
    ContextualAnalyzer,
    contextual_analyzer,
)
from app.services.contradiction.statement_segmenter import (
    ExtractedStatement,
    StatementSegmenter,
    statement_segmenter,
)

__all__ = [
    "ALL_CONTEXT_CATEGORIES",
    "AlignedStatementPair",
    "CandidateGenerationResult",
    "CandidateGenerationStats",
    "CandidateGeneratorService",
    "ChunkCandidatePair",
    "ChunkReference",
    "ContextualAnalysisResult",
    "ContextualAnalyzer",
    "ContradictionValidationError",
    "DEFAULT_NEAR_DUPLICATE_COSINE_THRESHOLD",
    "DEFAULT_NEAR_DUPLICATE_JACCARD_THRESHOLD",
    "EXPLANATORY_CONTEXT_CATEGORIES",
    "ExtractedStatement",
    "NearDuplicateDecision",
    "StatementSegmenter",
    "candidate_generator",
    "contextual_analyzer",
    "statement_segmenter",
]
