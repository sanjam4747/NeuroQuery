"""Deterministic statement segmentation for cross-document contradiction analysis."""

from dataclasses import dataclass
import re
import threading
from typing import Any, Dict, List, Optional, Set, Tuple
import uuid
from transformers import AutoTokenizer

from app.core.config import settings
from app.services.rag.semantic_verifier import DEFAULT_MAX_HYPOTHESIS_TOKENS


# Zero-width and invisible formatting characters stripped only at span edges
_EDGE_STRIP_CHARS = frozenset({"\u200b", "\u200c", "\u200d", "\ufeff"})

# Common abbreviations whose trailing period should NOT terminate a statement
_ABBREVIATIONS: Set[str] = {
    "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "inc", "ltd", "corp", "co",
    "vs", "etc", "fig", "eq", "sec", "ch", "no", "vol", "rev", "approx", "est",
    "jan", "feb", "mar", "apr", "aug", "sept", "sep", "oct", "nov", "dec",
    "st", "ave", "rd", "dept", "govt", "e.g", "i.e", "u.s", "u.k", "ph.d",
    "a.m", "p.m", "al",
}

# List / bullet line prefix pattern at start of a line
_LIST_LINE_START_RE = re.compile(
    r"^[ \t]*(?:[-*•▪◦‣]|\d+[.)]|\([a-zA-Z0-9]{1,3}\)|[a-zA-Z]\)|\[\d+\])[ \t]+"
)

# Paragraph break (\n\n with optional spaces)
_PARA_BREAK_RE = re.compile(r"\r?\n[ \t]*\r?\n")

# Line break possibly starting a list item or bullet
_LINE_BREAK_RE = re.compile(r"\r?\n")

# Standalone list marker like "1." or "a." at the start of a span
_LEADING_LIST_MARKER_RE = re.compile(r"^[ \t]*(?:\d+|[a-zA-Z])\.$")

# Clause boundary split patterns ordered from strongest semantic break to weakest
_CLAUSE_PATTERNS: List[re.Pattern[str]] = [
    re.compile(r";\s+"),
    re.compile(r":\s+"),
    re.compile(r"\s+(?:—|--|-)\s+"),
    re.compile(r",\s+(?:and|but|or|while|whereas|however|although|yet|so)\s+", re.IGNORECASE),
    re.compile(r"\)\s+"),
    re.compile(r",\s+"),
]


@dataclass(frozen=True)
class ExtractedStatement:
    """A single bounded statement segmented from a chunk with exact provenance offsets."""

    text: str
    statement_index: int
    char_start: int
    char_end: int
    token_count: int
    surrounding_context: str
    chunk_id: Optional[uuid.UUID] = None
    document_id: Optional[uuid.UUID] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    metadata_json: Optional[Dict[str, Any]] = None


class StatementSegmenter:
    """
    Deterministically decomposes document chunks into NLI-ready statements.

    Design guarantees:
    - Uses the active NLI tokenizer (`cross-encoder/nli-deberta-v3-small`) to enforce
      the strict 70-token hypothesis budget without loading NLI model weights.
    - Preserves exact chunk-relative character offsets such that
      `chunk_text[stmt.char_start:stmt.char_end] == stmt.text`.
    - Handles abbreviations, decimals/versions, dates, numbered lists, bullets, and
      unicode whitespace safely.
    - Merges very short fragments cleanly when bounded within the token limit.
    - Splits oversized sentences cleanly at clause/word boundaries without silent truncation.
    - Captures surrounding chunk context for downstream contextual difference analysis.
    """

    def __init__(
        self,
        tokenizer: Optional[Any] = None,
        model_name: Optional[str] = None,
        model_revision: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_HYPOTHESIS_TOKENS,
        min_fragment_chars: int = 25,
        min_fragment_tokens: int = 5,
        context_window_chars: int = 250,
    ):
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        self._tokenizer = tokenizer
        self._model_name = model_name or settings.NLI_MODEL_NAME
        self._model_revision = (
            model_revision if model_revision is not None else settings.NLI_MODEL_REVISION
        )
        self.max_tokens = max_tokens
        self.min_fragment_chars = min_fragment_chars
        self.min_fragment_tokens = min_fragment_tokens
        self.context_window_chars = context_window_chars
        self._tok_lock = threading.RLock()

    def _get_tokenizer(self) -> Any:
        """
        Lazily returns the NLI tokenizer without loading CrossEncoder model weights.
        Reuses the tokenizer already attached to ClaimVerifierService if initialized.
        """
        if self._tokenizer is not None:
            return self._tokenizer

        with self._tok_lock:
            if self._tokenizer is not None:
                return self._tokenizer

            # Check if ClaimVerifierService singleton already holds a tokenizer (do NOT trigger load_model)
            from app.services.rag.semantic_verifier import get_claim_verifier_service

            verifier = get_claim_verifier_service()
            if (
                verifier._tokenizer is not None
                and verifier.model_name == self._model_name
                and verifier.model_revision == self._model_revision
            ):
                self._tokenizer = verifier._tokenizer
                return self._tokenizer

            # Load ONLY tokenizer config/vocab files (no PyTorch weights loaded)
            tok_kwargs: Dict[str, Any] = {}
            if self._model_revision:
                tok_kwargs["revision"] = self._model_revision
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name, **tok_kwargs)
            return self._tokenizer

    def count_tokens(self, text: str) -> int:
        """Counts exact non-special NLI tokens for text using the NLI tokenizer."""
        if not text or not text.strip():
            return 0
        tokenizer = self._get_tokenizer()
        encoded = tokenizer.encode(text, add_special_tokens=False)
        return len(encoded)

    @staticmethod
    def _is_whitespace_or_edge(ch: str) -> bool:
        return ch.isspace() or ch in _EDGE_STRIP_CHARS

    @classmethod
    def _trim_span(cls, text: str, start: int, end: int) -> Tuple[int, int]:
        """Shrinks [start, end) to exclude leading/trailing whitespace and zero-width edges."""
        while start < end and cls._is_whitespace_or_edge(text[start]):
            start += 1
        while end > start and cls._is_whitespace_or_edge(text[end - 1]):
            end -= 1
        return start, end

    @staticmethod
    def _has_alnum(text: str) -> bool:
        return any(ch.isalnum() for ch in text)

    @staticmethod
    def _extract_word_before_period(text: str, block_start: int, period_idx: int) -> str:
        """Extracts token immediately preceding a period for abbreviation detection."""
        idx = period_idx - 1
        while idx >= block_start and (text[idx].isalnum() or text[idx] == "."):
            idx -= 1
        return text[idx + 1 : period_idx].lower()

    @classmethod
    def _is_sentence_boundary(cls, text: str, block_start: int, block_end: int, punct_idx: int) -> bool:
        """Determines whether punctuation at punct_idx ends a sentence/statement."""
        ch = text[punct_idx]
        if ch not in (".", "!", "?"):
            return False

        # Must not split inside ellipsis "..."
        if ch == "." and (
            (punct_idx + 1 < block_end and text[punct_idx + 1] == ".")
            or (punct_idx - 1 >= block_start and text[punct_idx - 1] == ".")
        ):
            return False

        # Advance past optional closing quotes / brackets immediately after punctuation
        after_idx = punct_idx + 1
        while after_idx < block_end and text[after_idx] in ('"', "'", "”", "’", ")", "]"):
            after_idx += 1

        # End of block is a boundary
        if after_idx >= block_end:
            return True

        # Must be followed by whitespace to break a sentence (prevents splitting decimals/URLs/v1.5)
        if not cls._is_whitespace_or_edge(text[after_idx]):
            return False

        # Skip whitespace to inspect next non-space token
        next_tok_idx = after_idx
        while next_tok_idx < block_end and cls._is_whitespace_or_edge(text[next_tok_idx]):
            next_tok_idx += 1

        if next_tok_idx >= block_end:
            return True

        next_ch = text[next_tok_idx]

        # For '.', apply abbreviation, list-marker, and lowercase-continuation checks
        if ch == ".":
            prefix_slice = text[block_start : punct_idx + 1]
            # List prefix like "1." or "a." at block start should stay joined to its item body
            if _LEADING_LIST_MARKER_RE.match(prefix_slice):
                return False

            # Number/decimal followed immediately by lowercase word or number is not sentence end
            if punct_idx > block_start and text[punct_idx - 1].isdigit():
                # e.g. "30 June 2026." -> uppercase/next sentence starts; "Fig. 2.1" handled below
                pass

            word_before = cls._extract_word_before_period(text, block_start, punct_idx)
            if word_before in _ABBREVIATIONS:
                # Exception: if end-of-sentence abbreviation like "etc." is followed by newline + uppercase
                has_newline = "\n" in text[after_idx:next_tok_idx]
                if not (has_newline and next_ch.isupper()):
                    return False

            # Single-letter initial (e.g., "J. Smith", "U.S. policy") followed by non-sentence-start
            if len(word_before) == 1 and word_before.isalpha():
                if not ("\n" in text[after_idx:next_tok_idx]):
                    return False

            # Lowercase continuation after period (e.g., "e.g. for example")
            if next_ch.islower():
                return False

        return True

    def _split_structural_blocks(self, text: str) -> List[Tuple[int, int, bool]]:
        """
        Splits text into coarse structural blocks separated by paragraph breaks or list items.

        Returns:
            List of (start_idx, end_idx, is_hard_paragraph_break_before)
        """
        total_len = len(text)
        blocks: List[Tuple[int, int, bool]] = []

        # Track paragraph segments first
        para_spans: List[Tuple[int, int]] = []
        last_pos = 0
        for m in _PARA_BREAK_RE.finditer(text):
            if m.start() > last_pos:
                para_spans.append((last_pos, m.start()))
            last_pos = m.end()
        if last_pos < total_len:
            para_spans.append((last_pos, total_len))

        for p_start, p_end in para_spans:
            # Within a paragraph, split whenever a newline begins a bullet or numbered list item
            para_text = text[p_start:p_end]
            line_offsets = [0]
            for lm in _LINE_BREAK_RE.finditer(para_text):
                line_offsets.append(lm.end())

            cur_start = p_start
            first_sub = True
            for l_off in line_offsets[1:]:
                abs_line_start = p_start + l_off
                line_slice = text[abs_line_start:p_end]
                if _LIST_LINE_START_RE.match(line_slice):
                    if abs_line_start > cur_start:
                        blocks.append((cur_start, abs_line_start, first_sub))
                        first_sub = False
                    cur_start = abs_line_start
            if p_end > cur_start:
                blocks.append((cur_start, p_end, first_sub))

        return blocks

    def _split_block_sentences(self, text: str, block_start: int, block_end: int) -> List[Tuple[int, int]]:
        """Splits a structural block into raw trimmed sentence spans (start, end)."""
        spans: List[Tuple[int, int]] = []
        seg_start = block_start

        for idx in range(block_start, block_end):
            if self._is_sentence_boundary(text, seg_start, block_end, idx):
                end_pos = idx + 1
                while end_pos < block_end and text[end_pos] in ('"', "'", "”", "’", ")", "]"):
                    end_pos += 1
                s_trim, e_trim = self._trim_span(text, seg_start, end_pos)
                if s_trim < e_trim and self._has_alnum(text[s_trim:e_trim]):
                    spans.append((s_trim, e_trim))
                seg_start = end_pos

        if seg_start < block_end:
            s_trim, e_trim = self._trim_span(text, seg_start, block_end)
            if s_trim < e_trim and self._has_alnum(text[s_trim:e_trim]):
                spans.append((s_trim, e_trim))

        return spans

    def _merge_short_fragments(
        self,
        text: str,
        raw_spans: List[Tuple[int, int, int]],
    ) -> List[Tuple[int, int]]:
        """
        Merges very short fragments with an adjacent span in the same paragraph/list block
        as long as the combined span fits within self.max_tokens.

        raw_spans entries: (char_start, char_end, block_group_id)
        """
        if not raw_spans:
            return []

        merged: List[Tuple[int, int, int]] = list(raw_spans)
        idx = 0

        while idx < len(merged):
            s_start, s_end, grp = merged[idx]
            frag = text[s_start:s_end]
            is_short = (
                len(frag) < self.min_fragment_chars
                or self.count_tokens(frag) < self.min_fragment_tokens
                or frag.endswith(":")
            )
            if not is_short or len(merged) == 1:
                idx += 1
                continue

            # Prefer merging forward if fragment ends with ':' or is the first item in its block
            prefer_forward = frag.endswith(":") or idx == 0 or merged[idx - 1][2] != grp

            did_merge = False
            if prefer_forward and idx + 1 < len(merged) and merged[idx + 1][2] == grp:
                cand_start = s_start
                cand_end = merged[idx + 1][1]
                if self.count_tokens(text[cand_start:cand_end]) <= self.max_tokens:
                    merged[idx : idx + 2] = [(cand_start, cand_end, grp)]
                    did_merge = True

            if not did_merge and idx - 1 >= 0 and merged[idx - 1][2] == grp:
                cand_start = merged[idx - 1][0]
                cand_end = s_end
                if self.count_tokens(text[cand_start:cand_end]) <= self.max_tokens:
                    merged[idx - 1 : idx + 1] = [(cand_start, cand_end, grp)]
                    idx -= 1
                    did_merge = True

            if not did_merge and idx + 1 < len(merged) and merged[idx + 1][2] == grp:
                cand_start = s_start
                cand_end = merged[idx + 1][1]
                if self.count_tokens(text[cand_start:cand_end]) <= self.max_tokens:
                    merged[idx : idx + 2] = [(cand_start, cand_end, grp)]
                    did_merge = True

            if not did_merge:
                idx += 1

        return [(s, e) for s, e, _ in merged]

    def _split_oversized_span(self, text: str, start: int, end: int) -> List[Tuple[int, int]]:
        """
        Recursively splits any span exceeding `self.max_tokens` at safe clause, word,
        or tokenizer-offset boundaries without silent truncation.
        """
        s_trim, e_trim = self._trim_span(text, start, end)
        if s_trim >= e_trim:
            return []

        span_str = text[s_trim:e_trim]
        if self.count_tokens(span_str) <= self.max_tokens:
            return [(s_trim, e_trim)]

        # 1. Try clause-level split closest to midpoint
        for pattern in _CLAUSE_PATTERNS:
            matches = list(pattern.finditer(span_str))
            if matches:
                mid = len(span_str) // 2
                # Choose split point nearest midpoint (keep delimiter on left or right cleanly)
                best_m = min(matches, key=lambda m: abs(m.end() - mid))
                split_pt = s_trim + best_m.end()
                if s_trim < split_pt < e_trim:
                    # Keep punctuation at end of left clause, start right clause cleanly
                    left_spans = self._split_oversized_span(text, s_trim, split_pt)
                    right_spans = self._split_oversized_span(text, split_pt, e_trim)
                    if left_spans and right_spans:
                        return left_spans + right_spans

        # 2. Try newline split if embedded newline remains
        nl_matches = list(_LINE_BREAK_RE.finditer(span_str))
        if nl_matches:
            mid = len(span_str) // 2
            best_nl = min(nl_matches, key=lambda m: abs(m.start() - mid))
            split_pt = s_trim + best_nl.end()
            if s_trim < split_pt < e_trim:
                return (
                    self._split_oversized_span(text, s_trim, split_pt)
                    + self._split_oversized_span(text, split_pt, e_trim)
                )

        # 3. Word-level greedy packing using exact NLI tokenizer counts
        word_spans = [(s_trim + m.start(), s_trim + m.end()) for m in re.finditer(r"\S+", span_str)]
        if len(word_spans) > 1:
            packed: List[Tuple[int, int]] = []
            cur_w_start: Optional[int] = None
            cur_w_end: Optional[int] = None

            for w_start, w_end in word_spans:
                if cur_w_start is None:
                    if self.count_tokens(text[w_start:w_end]) > self.max_tokens:
                        packed.extend(self._split_by_token_offsets(text, w_start, w_end))
                    else:
                        cur_w_start, cur_w_end = w_start, w_end
                    continue

                candidate = text[cur_w_start:w_end]
                if self.count_tokens(candidate) <= self.max_tokens:
                    cur_w_end = w_end
                else:
                    packed.append((cur_w_start, cur_w_end))
                    if self.count_tokens(text[w_start:w_end]) > self.max_tokens:
                        packed.extend(self._split_by_token_offsets(text, w_start, w_end))
                        cur_w_start, cur_w_end = None, None
                    else:
                        cur_w_start, cur_w_end = w_start, w_end

            if cur_w_start is not None and cur_w_end is not None:
                packed.append((cur_w_start, cur_w_end))

            return packed

        # 4. Single unbroken token exceeding max_tokens: split via tokenizer offset_mapping
        return self._split_by_token_offsets(text, s_trim, e_trim)

    def _split_by_token_offsets(self, text: str, start: int, end: int) -> List[Tuple[int, int]]:
        """Fallback split for single unbroken tokens exceeding max_tokens via offset_mapping."""
        tokenizer = self._get_tokenizer()
        sub = text[start:end]
        try:
            enc = tokenizer(sub, add_special_tokens=False, return_offsets_mapping=True)
            offsets = enc.get("offset_mapping")
        except TypeError:
            offsets = None

        if offsets:
            result: List[Tuple[int, int]] = []
            idx = 0
            while idx < len(offsets):
                win_end_tok = min(idx + self.max_tokens, len(offsets))
                c_start = start + offsets[idx][0]
                c_end = start + offsets[win_end_tok - 1][1]
                s_t, e_t = self._trim_span(text, c_start, c_end)
                if s_t < e_t:
                    result.append((s_t, e_t))
                if win_end_tok >= len(offsets):
                    break
                idx = win_end_tok
            return result

        # Character-step fallback only if custom mock tokenizer lacks offset_mapping
        result = []
        pos = start
        while pos < end:
            hi = end
            lo = pos + 1
            best = lo
            while lo <= hi:
                mid = (lo + hi) // 2
                if self.count_tokens(text[pos:mid]) <= self.max_tokens:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            s_t, e_t = self._trim_span(text, pos, best)
            if s_t < e_t:
                result.append((s_t, e_t))
            pos = max(pos + 1, best)
        return result

    def _extract_surrounding_context(self, chunk_text: str, char_start: int, char_end: int) -> str:
        """
        Captures surrounding chunk text around [char_start, char_end) (plus any leading
        chunk header line) so downstream context analysis preserves scope, period, and heading cues.
        """
        ctx_start = max(0, char_start - self.context_window_chars)
        ctx_end = min(len(chunk_text), char_end + self.context_window_chars)

        # Snap outward/inward to clean word boundaries when inside a word
        while ctx_start > 0 and not chunk_text[ctx_start - 1].isspace():
            ctx_start -= 1
        while ctx_end < len(chunk_text) and not chunk_text[ctx_end].isspace():
            ctx_end += 1

        window = chunk_text[ctx_start:ctx_end].strip()

        # If chunk starts with a short header line not already inside window, prepend it
        first_nl = chunk_text.find("\n")
        if first_nl != -1 and ctx_start > first_nl:
            first_line = chunk_text[:first_nl].strip()
            if 0 < len(first_line) <= 120 and self._has_alnum(first_line):
                return f"{first_line}\n...\n{window}"
        return window

    def segment_chunk(
        self,
        chunk_text: str,
        chunk_id: Optional[uuid.UUID] = None,
        document_id: Optional[uuid.UUID] = None,
        page_start: Optional[int] = None,
        page_end: Optional[int] = None,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> List[ExtractedStatement]:
        """
        Segments a chunk's text into deterministic, bounded statements with exact character offsets
        and preserved surrounding context.
        """
        if not chunk_text or not chunk_text.strip():
            return []

        blocks = self._split_structural_blocks(chunk_text)
        if not blocks:
            return []

        # Collect raw sentences tagged with block group ID so merges never cross list/paragraph boundaries
        raw_spans: List[Tuple[int, int, int]] = []
        for grp_id, (b_start, b_end, _) in enumerate(blocks):
            for s_start, s_end in self._split_block_sentences(chunk_text, b_start, b_end):
                raw_spans.append((s_start, s_end, grp_id))

        if not raw_spans:
            return []

        # Merge tiny fragments cleanly within their structural block
        merged_spans = self._merge_short_fragments(chunk_text, raw_spans)

        # Enforce strict max_tokens ceiling on every statement
        bounded_spans: List[Tuple[int, int]] = []
        for s_start, s_end in merged_spans:
            bounded_spans.extend(self._split_oversized_span(chunk_text, s_start, s_end))

        # Deduplicate identical normalized statements & construct ExtractedStatement objects
        statements: List[ExtractedStatement] = []
        seen_normalized: Set[str] = set()

        for s_start, s_end in bounded_spans:
            stmt_text = chunk_text[s_start:s_end]
            if not stmt_text or not self._has_alnum(stmt_text):
                continue

            norm_key = re.sub(r"\s+", " ", stmt_text).strip()
            if norm_key in seen_normalized:
                continue
            seen_normalized.add(norm_key)

            tok_count = self.count_tokens(stmt_text)
            ctx_text = self._extract_surrounding_context(chunk_text, s_start, s_end)

            statements.append(
                ExtractedStatement(
                    text=stmt_text,
                    statement_index=len(statements),
                    char_start=s_start,
                    char_end=s_end,
                    token_count=tok_count,
                    surrounding_context=ctx_text,
                    chunk_id=chunk_id,
                    document_id=document_id,
                    page_start=page_start,
                    page_end=page_end,
                    metadata_json=metadata_json,
                )
            )

        return statements


# Lazy singleton (does NOT load tokenizer or NLI model at import time)
statement_segmenter = StatementSegmenter()
