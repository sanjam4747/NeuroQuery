"""Deterministic contextual analysis for aligned cross-document statements."""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from app.services.contradiction.statement_segmenter import ExtractedStatement


# ---------------------------------------------------------------------------
# Extraction patterns (conservative: only explicit textual/metadata cues)
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_ISO_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NAMED_DATE_RE = re.compile(
    r"\b(?:\d{1,2}\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
    r"(?:\s+\d{1,2}(?:st|nd|rd|th)?)?(?:,?\s+\d{4})?\b",
    re.IGNORECASE,
)
_PERIOD_RE = re.compile(
    r"\b(?:Q[1-4]\s*(?:19\d{2}|20\d{2})|FY\s*(?:19\d{2}|20\d{2})(?:-\d{2,4})?|"
    r"(?:effective\s+(?:from|as\s+of|on)|valid\s+(?:until|through|from)|"
    r"prior\s+to|starting\s+from|as\s+of)\s+[A-Za-z0-9,./ -]{3,35})",
    re.IGNORECASE,
)

_VERSION_RE = re.compile(
    r"(?i)\b(?:v(?:ersion)?|release|rev(?:ision)?|edition)\s*[:=#]?\s*(\d+(?:\.\d+)*(?:-[a-z0-9]+)?|[A-Z]\b)"
    r"|\bv(\d+(?:\.\d+)+)\b"
)

_NUMBER_UNIT_RE = re.compile(
    r"(?i)(?:[₹$€£]\s*\d+(?:[.,]\d+)*(?:\s*(?:lakh|crore|thousand|million|billion|k|m|b))?|"
    r"\b(?:USD|EUR|INR|GBP)\s*\d+(?:[.,]\d+)*(?:\s*(?:thousand|million|billion))?|"
    r"\b\d+(?:[.,]\d+)*\s*(?:%|percent|days?|business\s+days?|weeks?|months?|years?|"
    r"hours?|hrs?|minutes?|mins?|seconds?|secs?|ms|kb|mb|gb|tb|tokens?|requests?|req/min|users?|"
    r"lakh|crore|million|billion|km|m|kg|mg|items?|seats?|licenses?)\b)"
)

# Multi-word Title Case / All-Caps acronyms (conservative subject/entity cues)
_ACRONYM_ENTITY_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,8}(?:-\d+)?\b")
_PROPER_PHRASE_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9]+(?:\s+(?:of|for|and|&)\s+)?){1,3}[A-Z][a-zA-Z0-9]+\b"
)
_COMMON_SENTENCE_STARTERS: Set[str] = {
    "The", "This", "That", "These", "Those", "There", "Here", "When", "Where",
    "While", "Whereas", "However", "Although", "Unless", "Except", "For", "In",
    "On", "At", "By", "From", "To", "With", "Without", "Under", "During",
    "After", "Before", "All", "Some", "Many", "Most", "Each", "Every", "No",
    "Not", "If", "Only", "Both", "Either", "Neither", "Section", "Clause",
    "Article", "Policy", "Appendix", "Table", "Figure", "Version",
}
_UNIT_MONTH_ACRONYMS: Set[str] = {
    "USD", "EUR", "INR", "GBP", "KB", "MB", "GB", "TB", "MS", "FY", "AM", "PM",
}

_SCOPE_KEYWORD_RE = re.compile(
    r"(?i)\b(?:linux|windows|macos|darwin|ios|android|staging|production|development|sandbox|"
    r"on-premise|on-prem|cloud|saas|enterprise(?:\s+tier)?|standard\s+tier|free\s+tier|"
    r"pro\s+tier|phase\s+\d+|milestone\s+\d+|emea|apac|americas|north\s+america|"
    r"eu|europe|india|us|uk|internal\s+(?:users?|staff|teams?)|external\s+(?:users?|contractors?|vendors?)|"
    r"(?:hr|engineering|finance|legal|security|sales|operations)\s+department)\b"
)
_APPLICABILITY_PHRASE_RE = re.compile(
    r"(?i)\b(?:applies\s+(?:only\s+)?(?:to|in|for)|applicable\s+(?:only\s+)?(?:to|in|for)|"
    r"limited\s+to|restricted\s+to|specific\s+to|for\s+(?:the\s+)?(?:purposes\s+of|all))\s+"
    r"([A-Za-z0-9][A-Za-z0-9\s/-]{2,45})(?=[.,;:]|$)"
)

_CONDITION_EXCEPTION_RE = re.compile(
    r"(?i)\b(?:unless|except(?:\s+for|\s+when|\s+where)?|excluding|other\s+than|"
    r"provided\s+that|subject\s+to|only\s+if|only\s+when|contingent\s+upon|"
    r"in\s+the\s+event\s+(?:of|that)|with\s+the\s+exception\s+of)"
    r"\s+([^.;]{3,75})(?=[.,;]|$)"
)

_POLICY_REF_RE = re.compile(
    r"\b(?:(?i:section|sec\.?|clause|article|art\.?|appendix|annex|schedule|table|fig\.?)\s+"
    r"(?:\d+(?:\.[0-9A-Za-z]+)*|[A-Z](?:\.[0-9A-Za-z]+)*)(?:\([a-z0-9]+\))?|"
    r"(?i:policy|sop|rfc|iso|standard|guideline|regulation)\s*[-#:]?\s*"
    r"(?:[A-Z]{2,}-\d+[A-Za-z0-9.-]*|\d+(?:[-.]\d+)*))\b"
)

_SUPERSESSION_RE = re.compile(
    r"(?i)\b(?:supersedes?|superseded\s+by|replaces?|replaced\s+by|"
    r"deprecated(?:\s+in\s+favor\s+of)?|obsolete|no\s+longer\s+(?:applies|valid|in\s+effect)|"
    r"amended\s+by|overridden\s+by|overrides?|prior\s+version|previous\s+(?:policy|guideline|version))\b"
)

_NEGATION_QUALIFIER_RE = re.compile(
    r"(?i)\b(?:must\s+not|shall\s+not|cannot|can't|will\s+not|won't|do\s+not|does\s+not|did\s+not|"
    r"is\s+not|are\s+not|was\s+not|were\s+not|not|never|no\s+longer|prohibited|forbidden|"
    r"disallowed|exempt|without|none|at\s+least|at\s+most|approximately|approx\.?|up\s+to|"
    r"no\s+more\s+than|no\s+less\s+than|minimum|maximum|mandatory|optional|recommended|required|always)\b"
)

# Categories whose divergence may help explain an apparent conflict rather than just restating the conflict
EXPLANATORY_CONTEXT_CATEGORIES: Tuple[str, ...] = (
    "dates_and_periods",
    "versions",
    "scopes",
    "conditions_and_exceptions",
    "policy_references",
    "supersession_cues",
)

ALL_CONTEXT_CATEGORIES: Tuple[str, ...] = (
    "dates_and_periods",
    "versions",
    "numbers_and_units",
    "subjects_and_entities",
    "scopes",
    "conditions_and_exceptions",
    "policy_references",
    "supersession_cues",
    "negation_and_qualifiers",
)

_ONE_SIDED_SIGNIFICANT_CATEGORIES: Set[str] = {
    "scopes",
    "conditions_and_exceptions",
    "supersession_cues",
}


def _clean_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def _extract_header_context(surrounding_context: Optional[str], statement_text: str) -> str:
    """
    Extracts non-statement header / leading context cues conservatively.
    Avoids pulling unrelated full sentences for numeric/negation checks while still
    preserving explicit section headings or leading qualifiers from Task 2 context.
    """
    if not surrounding_context:
        return ""
    # Task 2 prepends `<header>\n...\n<window>` when a leading heading is outside the window
    if "\n...\n" in surrounding_context:
        header_part, _, _ = surrounding_context.partition("\n...\n")
        return header_part.strip()
    # If the chunk begins with a short header line before statement_text, capture lines before statement_text
    idx = surrounding_context.find(statement_text)
    if idx > 0:
        prefix = surrounding_context[:idx].strip()
        # Keep only up to last 180 chars of preceding context so distant prose doesn't leak
        return prefix[-180:].strip()
    return ""


@dataclass
class ContextualAnalysisResult:
    """Structured contextual comparison between two aligned candidate statements."""

    markers_a: Dict[str, List[str]] = field(default_factory=dict)
    markers_b: Dict[str, List[str]] = field(default_factory=dict)
    differences: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    differing_categories: List[str] = field(default_factory=list)
    explanatory_categories: List[str] = field(default_factory=list)
    has_contextual_differences: bool = False
    summary_note: Optional[str] = None


class ContextualAnalyzer:
    """
    Deterministically extracts and compares explicit contextual cues from two aligned statements.

    Design invariants:
    - Never invents or extrapolates context absent from statement text, surrounding context headers,
      or chunk `metadata_json`.
    - Keeps statement-local numbers/units and negations isolated to each statement (never pulled from
      unrelated neighboring sentences).
    - Separates explanatory context differences (e.g., effective dates, versions, scopes, exceptions,
      supersession language) from conflict signals without claiming a conflict is resolved.
    """

    def extract_markers(
        self,
        statement_text: str,
        surrounding_context: Optional[str] = None,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, List[str]]:
        """Extracts conservative contextual marker sets for one statement."""
        buckets: Dict[str, Set[str]] = {cat: set() for cat in ALL_CONTEXT_CATEGORIES}
        text = statement_text or ""
        header_ctx = _extract_header_context(surrounding_context, text)

        # 1. Inspect explicit metadata_json when supplied
        if metadata_json and isinstance(metadata_json, dict):
            self._extract_from_metadata(metadata_json, buckets)

        # 2. Extract statement-local cues (all categories)
        self._extract_dates_and_periods(text, buckets["dates_and_periods"])
        self._extract_versions(text, buckets["versions"])
        self._extract_numbers_and_units(text, buckets["numbers_and_units"])
        self._extract_subjects_and_entities(text, buckets["subjects_and_entities"])
        self._extract_scopes(text, buckets["scopes"])
        self._extract_conditions(text, buckets["conditions_and_exceptions"])
        self._extract_policy_refs(text, buckets["policy_references"])
        self._extract_supersession(text, buckets["supersession_cues"])
        self._extract_negation_qualifiers(text, buckets["negation_and_qualifiers"])

        # 3. Conservatively enrich date/version/scope/condition/policy/supersession from
        #    leading section header or immediate preceding context when present
        if header_ctx:
            if not buckets["dates_and_periods"]:
                self._extract_dates_and_periods(header_ctx, buckets["dates_and_periods"])
            if not buckets["versions"]:
                self._extract_versions(header_ctx, buckets["versions"])
            if not buckets["scopes"]:
                self._extract_scopes(header_ctx, buckets["scopes"])
            if not buckets["policy_references"]:
                self._extract_policy_refs(header_ctx, buckets["policy_references"])
            self._extract_supersession(header_ctx, buckets["supersession_cues"])
            self._extract_conditions(header_ctx, buckets["conditions_and_exceptions"])

        return {cat: sorted(vals) for cat, vals in buckets.items() if vals}

    @staticmethod
    def _extract_from_metadata(metadata_json: Dict[str, Any], buckets: Dict[str, Set[str]]) -> None:
        date_keys = ("date", "dates", "year", "years", "timestamp", "temporal", "time_period", "effective_date")
        ver_keys = ("version", "versions", "ver", "release", "revision", "v")
        scope_keys = (
            "scope", "scopes", "environment", "env", "target", "os", "platform",
            "module", "system", "component", "applies_to", "department", "phase", "region",
        )
        cond_keys = ("condition", "conditions", "exception", "prerequisite", "prerequisites", "mode", "config")
        subj_keys = ("subject", "entity", "topic", "policy_id", "section")

        for k in date_keys:
            if metadata_json.get(k) is not None:
                val = _clean_whitespace(str(metadata_json[k]))
                if val:
                    found = _ISO_DATE_RE.findall(val) + _YEAR_RE.findall(val)
                    buckets["dates_and_periods"].update(found if found else [val.lower()])

        for k in ver_keys:
            if metadata_json.get(k) is not None:
                val = _clean_whitespace(str(metadata_json[k])).lower()
                if val.startswith("v") and len(val) > 1 and val[1].isdigit():
                    val = val[1:]
                if val:
                    buckets["versions"].add(val)

        for k in scope_keys:
            if metadata_json.get(k) is not None:
                val = _clean_whitespace(str(metadata_json[k])).lower()
                if val:
                    buckets["scopes"].add(val)

        for k in cond_keys:
            if metadata_json.get(k) is not None:
                val = _clean_whitespace(str(metadata_json[k])).lower()
                if val:
                    buckets["conditions_and_exceptions"].add(val)

        for k in subj_keys:
            if metadata_json.get(k) is not None:
                val = _clean_whitespace(str(metadata_json[k]))
                if val:
                    buckets["subjects_and_entities"].add(val)

    @staticmethod
    def _extract_dates_and_periods(text: str, out: Set[str]) -> None:
        for iso in _ISO_DATE_RE.findall(text):
            out.add(iso)
        for named in _NAMED_DATE_RE.findall(text):
            cleaned = _clean_whitespace(named).lower()
            # Require either a day/year number or month name alongside another token so bare "may" isn't treated as a date
            if cleaned == "may" and not re.search(r"\bMay\b", text):
                continue
            if re.search(r"\d", cleaned):
                out.add(cleaned)
        for yr in _YEAR_RE.findall(text):
            out.add(yr)
        for per in _PERIOD_RE.findall(text):
            out.add(_clean_whitespace(per).lower())

    @staticmethod
    def _extract_versions(text: str, out: Set[str]) -> None:
        for m in _VERSION_RE.finditer(text):
            ver = m.group(1) or m.group(2)
            if ver:
                clean = _clean_whitespace(ver).lower()
                if clean.startswith("v") and len(clean) > 1 and clean[1].isdigit():
                    clean = clean[1:]
                if clean:
                    out.add(clean)

    @staticmethod
    def _extract_numbers_and_units(text: str, out: Set[str]) -> None:
        for m in _NUMBER_UNIT_RE.finditer(text):
            val = _clean_whitespace(m.group(0)).lower()
            if val:
                out.add(val)

    @staticmethod
    def _extract_subjects_and_entities(text: str, out: Set[str]) -> None:
        for m in _ACRONYM_ENTITY_RE.finditer(text):
            tok = m.group(0)
            if tok not in _UNIT_MONTH_ACRONYMS:
                out.add(tok)
        for m in _PROPER_PHRASE_RE.finditer(text):
            phrase = _clean_whitespace(m.group(0))
            parts = phrase.split()
            # Drop leading common sentence-starter words if capitalized merely at start
            if parts and parts[0] in _COMMON_SENTENCE_STARTERS:
                parts = parts[1:]
            if len(parts) >= 2:
                out.add(" ".join(parts))

    @staticmethod
    def _extract_scopes(text: str, out: Set[str]) -> None:
        for m in _SCOPE_KEYWORD_RE.finditer(text):
            out.add(_clean_whitespace(m.group(0)).lower())
        for m in _APPLICABILITY_PHRASE_RE.finditer(text):
            phrase = _clean_whitespace(m.group(1)).lower()
            if len(phrase) >= 3:
                out.add(phrase)

    @staticmethod
    def _extract_conditions(text: str, out: Set[str]) -> None:
        for m in _CONDITION_EXCEPTION_RE.finditer(text):
            full_clause = _clean_whitespace(m.group(0)).lower()
            if full_clause:
                out.add(full_clause)

    @staticmethod
    def _extract_policy_refs(text: str, out: Set[str]) -> None:
        for m in _POLICY_REF_RE.finditer(text):
            ref = _clean_whitespace(m.group(0)).lower()
            if ref:
                out.add(ref)

    @staticmethod
    def _extract_supersession(text: str, out: Set[str]) -> None:
        for m in _SUPERSESSION_RE.finditer(text):
            cue = _clean_whitespace(m.group(0)).lower()
            if cue:
                out.add(cue)

    @staticmethod
    def _extract_negation_qualifiers(text: str, out: Set[str]) -> None:
        for m in _NEGATION_QUALIFIER_RE.finditer(text):
            tok = _clean_whitespace(m.group(0)).lower()
            if tok:
                out.add(tok)

    def analyze_pair(
        self,
        statement_a: ExtractedStatement,
        statement_b: ExtractedStatement,
        metadata_a: Optional[Dict[str, Any]] = None,
        metadata_b: Optional[Dict[str, Any]] = None,
    ) -> ContextualAnalysisResult:
        """
        Compares contextual markers across two aligned statements conservatively.
        """
        eff_meta_a = metadata_a if metadata_a is not None else statement_a.metadata_json
        eff_meta_b = metadata_b if metadata_b is not None else statement_b.metadata_json

        markers_a = self.extract_markers(
            statement_a.text,
            surrounding_context=statement_a.surrounding_context,
            metadata_json=eff_meta_a,
        )
        markers_b = self.extract_markers(
            statement_b.text,
            surrounding_context=statement_b.surrounding_context,
            metadata_json=eff_meta_b,
        )

        differences: Dict[str, Dict[str, Any]] = {}
        differing_categories: List[str] = []
        explanatory_categories: List[str] = []

        for cat in ALL_CONTEXT_CATEGORIES:
            vals_a = set(markers_a.get(cat, []))
            vals_b = set(markers_b.get(cat, []))

            if not vals_a and not vals_b:
                continue

            if vals_a and vals_b:
                if vals_a != vals_b:
                    relation = "disjoint" if vals_a.isdisjoint(vals_b) else "partial_overlap"
                    differences[cat] = {
                        "a": sorted(vals_a),
                        "b": sorted(vals_b),
                        "relation": relation,
                    }
                    differing_categories.append(cat)
                    if cat in EXPLANATORY_CONTEXT_CATEGORIES:
                        explanatory_categories.append(cat)
            elif cat in _ONE_SIDED_SIGNIFICANT_CATEGORIES:
                relation = "one_sided_a" if vals_a else "one_sided_b"
                differences[cat] = {
                    "a": sorted(vals_a),
                    "b": sorted(vals_b),
                    "relation": relation,
                }
                differing_categories.append(cat)
                if cat in EXPLANATORY_CONTEXT_CATEGORIES:
                    explanatory_categories.append(cat)

        has_contextual_differences = len(explanatory_categories) > 0
        summary_note: Optional[str] = None

        if has_contextual_differences:
            parts: List[str] = []
            for cat in explanatory_categories:
                diff = differences[cat]
                a_str = ", ".join(diff["a"]) if diff["a"] else "none stated"
                b_str = ", ".join(diff["b"]) if diff["b"] else "none stated"
                parts.append(f"{cat} (A=[{a_str}] vs B=[{b_str}])")
            summary_note = (
                "Potential contextual differences detected: "
                + "; ".join(parts)
                + ". Statements may reflect different effective periods, versions, scopes, "
                "conditions/exceptions, or superseding guidance rather than a direct factual conflict; "
                "inspect both source passages."
            )

        return ContextualAnalysisResult(
            markers_a=markers_a,
            markers_b=markers_b,
            differences=differences,
            differing_categories=differing_categories,
            explanatory_categories=explanatory_categories,
            has_contextual_differences=has_contextual_differences,
            summary_note=summary_note,
        )


contextual_analyzer = ContextualAnalyzer()
