"""Tests for Phase 6.2 Task 3 deterministic ContextualAnalyzer."""

from app.services.contradiction.contextual_analyzer import (
    ContextualAnalyzer,
    contextual_analyzer,
)
from app.services.contradiction.statement_segmenter import ExtractedStatement


def _stmt(
    text: str,
    surrounding_context: str = "",
    metadata_json=None,
    idx: int = 0,
) -> ExtractedStatement:
    return ExtractedStatement(
        text=text,
        statement_index=idx,
        char_start=0,
        char_end=len(text),
        token_count=max(1, len(text.split())),
        surrounding_context=surrounding_context or text,
        metadata_json=metadata_json,
    )


class TestContextualAnalyzer:
    """Validates conservative marker extraction and contextual difference detection."""

    def test_different_effective_dates_and_periods(self):
        a = _stmt("In 2024, the standard reimbursement limit was ₹50 lakh per year.")
        b = _stmt("Effective from 2025, the standard reimbursement limit is ₹75 lakh per year.")

        res = contextual_analyzer.analyze_pair(a, b)

        assert res.has_contextual_differences is True
        assert "dates_and_periods" in res.explanatory_categories
        assert res.differences["dates_and_periods"]["a"] == ["2024"]
        assert "2025" in res.differences["dates_and_periods"]["b"]
        assert res.differences["dates_and_periods"]["relation"] == "disjoint"
        assert res.summary_note is not None
        assert "inspect both source passages" in res.summary_note

    def test_version_differences_and_metadata_enrichment(self):
        a = _stmt("Authentication uses OAuth tokens in v1.5.")
        b = _stmt("Authentication uses signed JWT keys in version 2.0.")

        res = contextual_analyzer.analyze_pair(a, b)

        assert res.has_contextual_differences is True
        assert "versions" in res.explanatory_categories
        assert res.differences["versions"]["a"] == ["1.5"]
        assert res.differences["versions"]["b"] == ["2.0"]

    def test_scope_differences_production_vs_staging_and_department(self):
        a = _stmt("API requests are capped at 100 req/min in production.")
        b = _stmt("API requests are capped at 500 req/min in staging.")

        res = contextual_analyzer.analyze_pair(a, b)

        assert res.has_contextual_differences is True
        assert "scopes" in res.explanatory_categories
        assert res.differences["scopes"]["relation"] == "disjoint"
        assert "production" in res.differences["scopes"]["a"]
        assert "staging" in res.differences["scopes"]["b"]

        # One-sided phase/region scope vs general rule
        c = _stmt("The architecture report is due by 30 June 2026.")
        d = _stmt("For Phase 1, the architecture report is due by 15 May 2026.")
        res2 = contextual_analyzer.analyze_pair(c, d)
        assert "scopes" in res2.explanatory_categories
        assert res2.differences["scopes"]["relation"] == "one_sided_b"
        assert "phase 1" in res2.differences["scopes"]["b"]

    def test_exceptions_conditions_and_supersession(self):
        a = _stmt("Permanent employees receive 20 days of annual paid leave.")
        b = _stmt("Except contractors, employees receive 20 days of annual paid leave unless overruled by HR.")

        res = contextual_analyzer.analyze_pair(a, b)

        assert res.has_contextual_differences is True
        assert "conditions_and_exceptions" in res.explanatory_categories
        assert res.differences["conditions_and_exceptions"]["relation"] == "one_sided_b"
        assert any("except contractors" in c for c in res.markers_b["conditions_and_exceptions"])

        c = _stmt("Reimbursement claims must be submitted within 30 days.")
        d = _stmt("Policy POL-204 supersedes prior policy and extends submission to 45 days.")
        res2 = contextual_analyzer.analyze_pair(c, d)

        assert res2.has_contextual_differences is True
        assert "supersession_cues" in res2.explanatory_categories
        assert res2.markers_b["policy_references"] == ["policy pol-204"]
        assert "supersedes" in res2.markers_b["supersession_cues"]

        # Differing policy references across two statements
        e = _stmt("Under Policy POL-101, reimbursement claims require manager sign-off.")
        f = _stmt("Under Policy POL-204, reimbursement claims require VP sign-off.")
        res3 = contextual_analyzer.analyze_pair(e, f)
        assert "policy_references" in res3.explanatory_categories
        assert res3.differences["policy_references"]["a"] == ["policy pol-101"]
        assert res3.differences["policy_references"]["b"] == ["policy pol-204"]

    def test_header_context_recovers_date_without_polluting_numbers(self):
        """
        Leading section headers from surrounding_context may supply missing date/scope/version,
        while numbers/negations in adjacent sentences do NOT bleed into the target statement.
        """
        a = _stmt(
            "Maximum cache memory is 4 GB.",
            surrounding_context="## Linux Production Guide (v1.2)\n...\nMaximum cache memory is 4 GB. Earlier draft used 99 GB.",
        )
        b = _stmt(
            "Maximum cache memory is 8 GB.",
            surrounding_context="## Windows Production Guide (v2.0)\n...\nMaximum cache memory is 8 GB.",
        )

        res = ContextualAnalyzer().analyze_pair(a, b)

        assert "versions" in res.explanatory_categories
        assert res.differences["versions"]["a"] == ["1.2"]
        assert res.differences["versions"]["b"] == ["2.0"]
        assert "scopes" in res.explanatory_categories
        assert "linux" in res.markers_a["scopes"]
        assert "windows" in res.markers_b["scopes"]
        # Statement-local number isolation: "99 GB" from adjacent sentence must NOT appear in statement A markers
        assert res.markers_a["numbers_and_units"] == ["4 gb"]
        assert res.markers_b["numbers_and_units"] == ["8 gb"]

    def test_missing_context_does_not_fabricate_metadata(self):
        a = _stmt("The system supports single sign-on.")
        b = _stmt("The system requires manual password login.")

        res = contextual_analyzer.analyze_pair(a, b)

        assert res.markers_a == {}
        assert res.markers_b == {}
        assert res.differences == {}
        assert res.explanatory_categories == []
        assert res.has_contextual_differences is False
        assert res.summary_note is None
