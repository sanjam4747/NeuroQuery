"""Claim-level Natural Language Inference (NLI) semantic verification service."""

from dataclasses import dataclass, field
from enum import Enum
import re
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import uuid
import numpy as np
import torch
from sentence_transformers import CrossEncoder

from app.core.config import settings
from app.core.logging import logger


# ---------------------------------------------------------------------------
# Token Budgeting & Segmentation Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_PREMISE_TOKENS: int = 430
DEFAULT_MAX_HYPOTHESIS_TOKENS: int = 70
DEFAULT_SEGMENT_OVERLAP_TOKENS: int = 40


# ---------------------------------------------------------------------------
# Exception Hierarchy
# ---------------------------------------------------------------------------

class NLIException(Exception):
    """Base exception for all NLI and claim verification errors."""
    pass


class NLIModelConfigurationError(NLIException):
    """Raised when model configuration, labels, or revision are invalid, unverified, or ambiguous."""
    pass


class NLIModelLoadError(NLIException):
    """Raised when loading model weights, configuration, or tokenizer fails."""
    pass


class NLIServiceDisabledError(NLIException):
    """Raised when an operation is requested on a disabled claim verification service."""
    pass


class NLIInferenceError(NLIException):
    """Raised when NLI model execution fails during inference."""
    pass


# ---------------------------------------------------------------------------
# Service Lifecycle & Enums
# ---------------------------------------------------------------------------

class NLIServiceStatus(str, Enum):
    """Explicit lifecycle states for the ClaimVerifierService."""
    UNINITIALIZED = "uninitialized"
    READY = "ready"
    FAILED = "failed"
    DISABLED = "disabled"


class VerificationStatus(str, Enum):
    """Six distinct semantic verification statuses for claim-level NLI aggregation."""
    ENTAILED = "entailed"
    CONTRADICTED = "contradicted"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    NEUTRAL = "neutral"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNVERIFIED = "unverified"


# ---------------------------------------------------------------------------
# Class Mapping & Registry Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NLIClassIndexMap:
    """Explicit mapping from 3-class NLI semantics to model output logit indices."""

    contradiction_idx: int
    entailment_idx: int
    neutral_idx: int

    def to_dict(self) -> Dict[str, int]:
        """Convert class indices to dictionary format."""
        return {
            "contradiction": self.contradiction_idx,
            "entailment": self.entailment_idx,
            "neutral": self.neutral_idx,
        }

    def get_probabilities(self, probs: Union[List[float], np.ndarray]) -> Dict[str, float]:
        """Extract labeled probabilities from a 3-element probability array or list."""
        if len(probs) != 3:
            raise ValueError(f"Expected 3-element probability vector, got {len(probs)}")
        return {
            "contradiction": float(probs[self.contradiction_idx]),
            "entailment": float(probs[self.entailment_idx]),
            "neutral": float(probs[self.neutral_idx]),
        }


@dataclass(frozen=True)
class NLIModelRegistration:
    """Registered metadata and immutable verified commit revisions for known NLI models."""

    model_name: str
    verified_revisions: Set[str]
    class_mapping: NLIClassIndexMap
    description: str = ""


# ---------------------------------------------------------------------------
# Evidence Segment & Pair Data Structures (Phase 6.1 Task 2)
# ---------------------------------------------------------------------------

@dataclass
class EvidenceSegment:
    """A bounded segment of an evidence passage produced by tokenizer-based segmentation."""

    text: str
    token_count: int
    segment_index: int
    total_segments: int
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    chunk_id: Optional[uuid.UUID] = None
    document_id: Optional[uuid.UUID] = None
    filename: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    metadata_json: Optional[Dict[str, Any]] = None


@dataclass
class NLIPair:
    """
    Represents a directional (premise=evidence, hypothesis=claim) input pair for NLI inference.

    Premise is strictly the evidence passage segment.
    Hypothesis is strictly the claim being verified.
    """

    premise: str
    hypothesis: str
    claim_id: Optional[str] = None
    chunk_id: Optional[uuid.UUID] = None
    document_id: Optional[uuid.UUID] = None
    filename: Optional[str] = None
    segment_index: int = 0
    total_segments: int = 1
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    metadata_json: Optional[Dict[str, Any]] = None

    def to_model_tuple(self) -> Tuple[str, str]:
        """Returns directional (premise, hypothesis) tuple for CrossEncoder input."""
        return (self.premise, self.hypothesis)


@dataclass
class NLIPairPrediction:
    """NLI inference prediction result for an individual premise-hypothesis pair."""

    pair: NLIPair
    contradiction_prob: float
    entailment_prob: float
    neutral_prob: float

    @property
    def probabilities(self) -> Dict[str, float]:
        """Dictionary of normalized probabilities keyed by semantic label."""
        return {
            "contradiction": self.contradiction_prob,
            "entailment": self.entailment_prob,
            "neutral": self.neutral_prob,
        }

    def __getitem__(self, key: str) -> float:
        """Enables dictionary-style indexing (e.g. pred['entailment'])."""
        if key == "contradiction":
            return self.contradiction_prob
        elif key == "entailment":
            return self.entailment_prob
        elif key == "neutral":
            return self.neutral_prob
        raise KeyError(key)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes prediction and provenance metadata to dictionary."""
        return {
            "contradiction": self.contradiction_prob,
            "entailment": self.entailment_prob,
            "neutral": self.neutral_prob,
            "premise": self.pair.premise,
            "hypothesis": self.pair.hypothesis,
            "claim_id": self.pair.claim_id,
            "chunk_id": str(self.pair.chunk_id) if self.pair.chunk_id else None,
            "document_id": str(self.pair.document_id) if self.pair.document_id else None,
            "filename": self.pair.filename,
            "segment_index": self.pair.segment_index,
            "total_segments": self.pair.total_segments,
            "char_start": self.pair.char_start,
            "char_end": self.pair.char_end,
            "page_start": self.pair.page_start,
            "page_end": self.pair.page_end,
            "metadata_json": self.pair.metadata_json,
        }


# ---------------------------------------------------------------------------
# Claim-Level Verification Structures (Phase 6.1 Task 3)
# ---------------------------------------------------------------------------

@dataclass
class ContextDivergenceInfo:
    """Detailed contextual divergence analysis between conflicting evidence passages."""

    detected: bool
    differing_categories: List[str]  # e.g. ["date", "version", "scope", "condition"]
    support_markers: Dict[str, Any]
    contradiction_markers: Dict[str, Any]
    differences: Dict[str, Any]
    note: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes contextual divergence details to dictionary."""
        return {
            "detected": self.detected,
            "differing_categories": list(self.differing_categories),
            "support_markers": self.support_markers,
            "contradiction_markers": self.contradiction_markers,
            "differences": self.differences,
            "note": self.note,
        }


@dataclass
class ClaimVerificationResult:
    """
    Structured claim-level verification result aggregating pair predictions while
    preserving complete evidence provenance, audit trail, and context analysis.
    """

    claim_text: str
    status: VerificationStatus
    claim_id: Optional[str] = None
    strongest_support: Optional[NLIPairPrediction] = None
    strongest_contradiction: Optional[NLIPairPrediction] = None
    max_support_score: float = 0.0
    max_contradiction_score: float = 0.0
    all_predictions: List[NLIPairPrediction] = field(default_factory=list)
    unique_chunk_ids: List[uuid.UUID] = field(default_factory=list)
    unique_document_ids: List[uuid.UUID] = field(default_factory=list)
    context_divergence: Optional[ContextDivergenceInfo] = None
    explanation: str = ""
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes result to a dictionary suitable for API and UI consumption."""
        return {
            "claim_id": self.claim_id,
            "claim_text": self.claim_text,
            "status": self.status.value,
            "max_support_score": round(self.max_support_score, 4),
            "max_contradiction_score": round(self.max_contradiction_score, 4),
            "strongest_support": self.strongest_support.to_dict() if self.strongest_support else None,
            "strongest_contradiction": (
                self.strongest_contradiction.to_dict() if self.strongest_contradiction else None
            ),
            "all_predictions": [p.to_dict() for p in self.all_predictions],
            "total_segments_evaluated": len(self.all_predictions),
            "unique_chunk_count": len(self.unique_chunk_ids),
            "unique_document_count": len(self.unique_document_ids),
            "unique_chunk_ids": [str(cid) for cid in self.unique_chunk_ids],
            "unique_document_ids": [str(did) for did in self.unique_document_ids],
            "context_divergence": self.context_divergence.to_dict() if self.context_divergence else None,
            "explanation": self.explanation,
            "error_message": self.error_message,
        }


# ---------------------------------------------------------------------------
# Known NLI Model Registry (Strictly Immutable Commit SHAs)
# ---------------------------------------------------------------------------

KNOWN_NLI_MODEL_REGISTRY: Dict[str, NLIModelRegistration] = {
    "cross-encoder/nli-deberta-v3-small": NLIModelRegistration(
        model_name="cross-encoder/nli-deberta-v3-small",
        verified_revisions={
            "fa2804872c3b4bd748f38c0185cc85775361e735",
            "569da8ad6d0b64d36eb788b75f8f01b3128a3bd4",
        },
        class_mapping=NLIClassIndexMap(
            contradiction_idx=0,
            entailment_idx=1,
            neutral_idx=2,
        ),
        description="Cross-encoder DeBERTa-v3 Small NLI (primary verification model)",
    ),
    "cross-encoder/nli-deberta-v3-base": NLIModelRegistration(
        model_name="cross-encoder/nli-deberta-v3-base",
        verified_revisions={
            "6c749ce3425cd33b46d187e45b92bbf96ee12ec7",
            "8121666e14713dc2dd8671457199c4ff433b006a",
            "351a8080f48f6c56b4da7f5e8b4cb4659b0f4438",
        },
        class_mapping=NLIClassIndexMap(
            contradiction_idx=0,
            entailment_idx=1,
            neutral_idx=2,
        ),
        description="Cross-encoder DeBERTa-v3 Base NLI (generic labels verified via registry)",
    ),
}


# ---------------------------------------------------------------------------
# Label Resolution & Strict Validation
# ---------------------------------------------------------------------------

def resolve_label_mapping(
    id2label: Optional[Dict[Any, str]],
    model_name: str,
    revision: Optional[str] = None,
) -> NLIClassIndexMap:
    """
    Resolves and strictly validates the 3-class NLI mapping (entailment, contradiction, neutral)
    from a model's id2label dictionary or the known NLI model registry.

    Rules:
    1. If id2label provides unambiguous semantic names ('entailment', 'contradiction', 'neutral'),
       validates that exactly one index exists for each class and returns the resolved mapping.
    2. If generic labels (e.g., 'LABEL_0', 'LABEL_1', '0', etc.) or empty/missing labels are present:
       - Requires the model to be explicitly registered in KNOWN_NLI_MODEL_REGISTRY.
       - Strictly rejects mutable branch names ('main', 'master', etc.) or unverified revisions.
       - Validates that the specified revision matches an immutable commit SHA in verified_revisions.
       - Returns the registered verified mapping.
    3. If labels are ambiguous, missing, duplicate, unexpected, or from an unregistered generic model,
       immediately raises NLIModelConfigurationError. Never guesses label order.

    Args:
        id2label: Model's id2label configuration mapping, if available.
        model_name: HuggingFace model identifier.
        revision: Immutable commit SHA of the model.

    Returns:
        NLIClassIndexMap with contradiction_idx, entailment_idx, neutral_idx.

    Raises:
        NLIModelConfigurationError: If label mapping cannot be verified or is invalid.
    """
    if not id2label:
        # No id2label provided; check registry
        if model_name in KNOWN_NLI_MODEL_REGISTRY:
            reg = KNOWN_NLI_MODEL_REGISTRY[model_name]
            if not revision or revision in {"main", "master", "head", "latest"} or revision not in reg.verified_revisions:
                raise NLIModelConfigurationError(
                    f"Model '{model_name}' has unverified or mutable revision '{revision}'. "
                    f"Registry requires an immutable verified commit SHA from: {sorted(list(reg.verified_revisions))}."
                )
            return reg.class_mapping
        raise NLIModelConfigurationError(
            f"Model '{model_name}' provides no id2label configuration and is not in the known NLI model registry."
        )

    # Normalize id2label keys to integers and values to lowercase strings
    normalized: Dict[int, str] = {}
    for raw_k, raw_v in id2label.items():
        try:
            k = int(raw_k)
            v = str(raw_v).strip().lower()
            normalized[k] = v
        except (ValueError, TypeError):
            continue

    if len(normalized) != 3:
        raise NLIModelConfigurationError(
            f"Expected exactly 3 classes for NLI verification, got {len(normalized)}: {id2label}"
        )

    # Check if generic labels are present (e.g. 'label_0', 'label_1', 'label0', '0')
    generic_pattern = re.compile(r"^(label_?\d+|\d+)$", re.IGNORECASE)
    has_generic_labels = any(generic_pattern.match(lbl) for lbl in normalized.values())

    if has_generic_labels:
        # Generic labels require explicit verified registry match with immutable commit SHA
        if model_name not in KNOWN_NLI_MODEL_REGISTRY:
            raise NLIModelConfigurationError(
                f"Model '{model_name}' provides generic labels {normalized} and is not present in "
                f"the known NLI model registry. Automated label guessing is strictly forbidden."
            )
        reg = KNOWN_NLI_MODEL_REGISTRY[model_name]
        if not revision or revision in {"main", "master", "head", "latest"} or revision not in reg.verified_revisions:
            raise NLIModelConfigurationError(
                f"Model '{model_name}' revision '{revision}' is not an immutable verified commit SHA in the registry. "
                f"Mutable branch names ('main', 'master') and unverified revisions are strictly forbidden for generic-label models. "
                f"Verified commit SHAs: {sorted(list(reg.verified_revisions))}."
            )
        return reg.class_mapping

    # Semantic labels present: extract indices
    contradiction_idx: Optional[int] = None
    entailment_idx: Optional[int] = None
    neutral_idx: Optional[int] = None

    for idx, label in normalized.items():
        if "contradict" in label:
            if contradiction_idx is not None:
                raise NLIModelConfigurationError(
                    f"Duplicate contradiction label detected in id2label: {normalized}"
                )
            contradiction_idx = idx
        elif "entail" in label:
            if entailment_idx is not None:
                raise NLIModelConfigurationError(
                    f"Duplicate entailment label detected in id2label: {normalized}"
                )
            entailment_idx = idx
        elif "neutral" in label:
            if neutral_idx is not None:
                raise NLIModelConfigurationError(
                    f"Duplicate neutral label detected in id2label: {normalized}"
                )
            neutral_idx = idx
        else:
            raise NLIModelConfigurationError(
                f"Unexpected semantic label '{label}' in id2label: {normalized}. "
                f"Expected 3-class NLI labels (entailment, contradiction, neutral)."
            )

    missing: List[str] = []
    if contradiction_idx is None:
        missing.append("contradiction")
    if entailment_idx is None:
        missing.append("entailment")
    if neutral_idx is None:
        missing.append("neutral")

    if missing:
        raise NLIModelConfigurationError(
            f"Incomplete NLI label mapping in id2label: {normalized}. Missing required classes: {missing}."
        )

    resolved_indices = {contradiction_idx, entailment_idx, neutral_idx}
    if len(resolved_indices) != 3 or resolved_indices != {0, 1, 2}:
        raise NLIModelConfigurationError(
            f"Invalid class index range in id2label: {normalized}. Expected indices {{0, 1, 2}}, got {resolved_indices}."
        )

    return NLIClassIndexMap(
        contradiction_idx=contradiction_idx,
        entailment_idx=entailment_idx,
        neutral_idx=neutral_idx,
    )


# ---------------------------------------------------------------------------
# Context Marker Extraction & Divergence Detection (Phase 6.1 Task 3)
# ---------------------------------------------------------------------------

YEAR_PATTERN = re.compile(r"\b(19\d{2}|20\d{2})\b")
DATE_ISO_PATTERN = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
VERSION_PATTERN = re.compile(
    r"(?i)\b(?:v(?:ersion)?|release|rev(?:ision)?)\s*[:=]?\s*(\d+(?:\.\d+)*)\b|\bv(\d+(?:\.\d+)*)\b"
)
SCOPE_TEXT_PATTERN = re.compile(
    r"(?i)\b(linux|windows|macos|darwin|ios|android|staging|production|development)\b"
)


def extract_context_markers(
    text: str,
    metadata_json: Optional[Dict[str, Any]] = None,
) -> Dict[str, Set[str]]:
    """
    Extracts explicit date, version, scope, and condition markers from metadata and text.
    Does not guess or fabricate missing markers.
    """
    markers: Dict[str, Set[str]] = {
        "dates": set(),
        "versions": set(),
        "scopes": set(),
        "conditions": set(),
    }

    # 1. Metadata inspection
    if metadata_json and isinstance(metadata_json, dict):
        # Dates in metadata
        for k in (
            "date", "dates", "year", "years", "timestamp", "created_at",
            "temporal", "time_period", "effective_date"
        ):
            if k in metadata_json and metadata_json[k] is not None:
                val = str(metadata_json[k]).strip()
                if val:
                    for y in YEAR_PATTERN.findall(val):
                        markers["dates"].add(y)
                    for d in DATE_ISO_PATTERN.findall(val):
                        markers["dates"].add(d)
                    if not YEAR_PATTERN.findall(val) and not DATE_ISO_PATTERN.findall(val):
                        markers["dates"].add(val)

        # Versions in metadata
        for k in ("version", "versions", "ver", "release", "revision", "v"):
            if k in metadata_json and metadata_json[k] is not None:
                val = str(metadata_json[k]).strip().lower()
                if val.startswith("v") and len(val) > 1 and val[1].isdigit():
                    val = val[1:]
                if val:
                    markers["versions"].add(val)

        # Scopes in metadata
        for k in (
            "scope", "scopes", "environment", "env", "target", "os", "platform",
            "module", "system", "component", "applies_to"
        ):
            if k in metadata_json and metadata_json[k] is not None:
                val = str(metadata_json[k]).strip().lower()
                if val:
                    markers["scopes"].add(val)

        # Conditions in metadata
        for k in (
            "condition", "conditions", "prerequisite", "prerequisites", "state",
            "mode", "config", "configuration", "setting", "flag"
        ):
            if k in metadata_json and metadata_json[k] is not None:
                val = str(metadata_json[k]).strip().lower()
                if val:
                    markers["conditions"].add(val)

    # 2. Text inspection
    if text:
        # Years / Dates in text
        for y in YEAR_PATTERN.findall(text):
            markers["dates"].add(y)
        for d in DATE_ISO_PATTERN.findall(text):
            markers["dates"].add(d)

        # Versions in text
        for match in VERSION_PATTERN.finditer(text):
            v_val = match.group(1) or match.group(2)
            if v_val:
                v_clean = v_val.strip().lower()
                if v_clean.startswith("v") and len(v_clean) > 1 and v_clean[1].isdigit():
                    v_clean = v_clean[1:]
                markers["versions"].add(v_clean)

        # Scopes in text
        for s_match in SCOPE_TEXT_PATTERN.findall(text):
            markers["scopes"].add(s_match.strip().lower())

    return markers


def detect_context_divergence(
    support_pair: NLIPair,
    contradiction_pair: NLIPair,
) -> ContextDivergenceInfo:
    """
    Detects contextual differences (dates, versions, scopes, conditions) between
    conflicting evidence passages.

    Guarantees:
    - Inspects metadata_json and premise text for dates, versions, scopes, and conditions.
    - Requires BOTH passages to supply comparable markers before declaring a difference.
    - Never fabricates missing context.
    - If differences are detected, records differing categories and structured values.
    - Does NOT claim to have resolved the conflict.
    """
    s_markers = extract_context_markers(support_pair.premise, support_pair.metadata_json)
    c_markers = extract_context_markers(contradiction_pair.premise, contradiction_pair.metadata_json)

    differing_categories: List[str] = []
    differences: Dict[str, Any] = {}

    for cat in ("date", "version", "scope", "condition"):
        cat_key = f"{cat}s"
        s_vals = s_markers.get(cat_key, set())
        c_vals = c_markers.get(cat_key, set())

        # Both must be present to detect a difference
        if s_vals and c_vals and s_vals.isdisjoint(c_vals):
            differing_categories.append(cat)
            differences[cat] = {
                "support": sorted(list(s_vals)),
                "contradiction": sorted(list(c_vals)),
            }

    detected = len(differing_categories) > 0
    note = None

    if detected:
        summary_parts = []
        for cat in differing_categories:
            s_str = ", ".join(differences[cat]["support"])
            c_str = ", ".join(differences[cat]["contradiction"])
            summary_parts.append(f"{cat} (support='{s_str}' vs contradiction='{c_str}')")
        details_str = "; ".join(summary_parts)
        note = (
            f"Differing contextual markers detected: {details_str}. "
            f"The passages may refer to different versions, dates, scopes, or conditions. "
            f"This contextual difference does not automatically resolve the conflict; "
            f"inspect both cited passages."
        )

    return ContextDivergenceInfo(
        detected=detected,
        differing_categories=differing_categories,
        support_markers={k: sorted(list(v)) for k, v in s_markers.items() if v},
        contradiction_markers={k: sorted(list(v)) for k, v in c_markers.items() if v},
        differences=differences,
        note=note,
    )


def select_strongest_support(predictions: List[NLIPairPrediction]) -> Optional[NLIPairPrediction]:
    """
    Selects the prediction with the highest entailment probability.
    Tie-breaking is strictly deterministic:
    1. Highest entailment probability (-prob)
    2. Alphabetical chunk_id (empty string if None)
    3. Ascending segment_index
    4. Ascending char_start (0 if None)
    5. Alphabetical premise text
    """
    if not predictions:
        return None
    sorted_preds = sorted(
        predictions,
        key=lambda pred: (
            -pred.entailment_prob,
            str(pred.pair.chunk_id or ""),
            pred.pair.segment_index,
            pred.pair.char_start if pred.pair.char_start is not None else 0,
            pred.pair.premise,
        ),
    )
    return sorted_preds[0]


def select_strongest_contradiction(predictions: List[NLIPairPrediction]) -> Optional[NLIPairPrediction]:
    """
    Selects the prediction with the highest contradiction probability.
    Tie-breaking is strictly deterministic:
    1. Highest contradiction probability (-prob)
    2. Alphabetical chunk_id (empty string if None)
    3. Ascending segment_index
    4. Ascending char_start (0 if None)
    5. Alphabetical premise text
    """
    if not predictions:
        return None
    sorted_preds = sorted(
        predictions,
        key=lambda pred: (
            -pred.contradiction_prob,
            str(pred.pair.chunk_id or ""),
            pred.pair.segment_index,
            pred.pair.char_start if pred.pair.char_start is not None else 0,
            pred.pair.premise,
        ),
    )
    return sorted_preds[0]


# ---------------------------------------------------------------------------
# ClaimVerifierService
# ---------------------------------------------------------------------------

class ClaimVerifierService:
    """
    Manages loading, lifecycle, concurrency control, passage segmentation, and
    batched Natural Language Inference (NLI) inference on CPU.

    Design details:
    - Default Model: 'cross-encoder/nli-deberta-v3-small' (512 max token sequence length).
    - Default Device: Strictly 'cpu' to preserve GPU VRAM for the primary LLM generation runtime.
    - Concurrency Control: Bound to settings.NLI_MAX_CONCURRENT_REQUESTS via threading semaphore.
    - Fail-Safe Registry: Enforces verified label mappings and rejects unverified generic models.
    - Lazy Loading: Weights are not loaded at import time or initialization.
    - Lifecycle: Explicit state machine (UNINITIALIZED, READY, FAILED, DISABLED).
    - Segmentation: Token-bounded evidence windowing (max 430 tokens, 40 overlap, exact offsets).
    - Batch Inference: Synchronous CPU execution with torch.inference_mode() and probability validation.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        model_revision: Optional[str] = None,
        device: Optional[str] = None,
        entailment_threshold: Optional[float] = None,
        contradiction_threshold: Optional[float] = None,
        batch_size: Optional[int] = None,
        max_sequence_length: Optional[int] = None,
        max_concurrent_requests: Optional[int] = None,
        max_premise_tokens: Optional[int] = None,
        max_hypothesis_tokens: Optional[int] = None,
        segment_overlap_tokens: Optional[int] = None,
    ):
        self._model_name = model_name or settings.NLI_MODEL_NAME
        self._model_revision = model_revision if model_revision is not None else settings.NLI_MODEL_REVISION
        self._device_pref = device or settings.NLI_DEVICE
        self._entailment_threshold = (
            entailment_threshold if entailment_threshold is not None else settings.NLI_ENTAILMENT_THRESHOLD
        )
        self._contradiction_threshold = (
            contradiction_threshold if contradiction_threshold is not None else settings.NLI_CONTRADICTION_THRESHOLD
        )
        self._batch_size = batch_size or settings.NLI_BATCH_SIZE
        self._max_sequence_length = max_sequence_length or settings.NLI_MAX_SEQUENCE_LENGTH
        self._max_concurrent_requests = max_concurrent_requests or settings.NLI_MAX_CONCURRENT_REQUESTS

        # Token budget limits
        self._max_premise_tokens = max_premise_tokens or DEFAULT_MAX_PREMISE_TOKENS
        self._max_hypothesis_tokens = max_hypothesis_tokens or DEFAULT_MAX_HYPOTHESIS_TOKENS
        self._segment_overlap_tokens = segment_overlap_tokens or DEFAULT_SEGMENT_OVERLAP_TOKENS

        # Threading primitives
        self._init_lock = threading.RLock()
        self._concurrency_semaphore = threading.BoundedSemaphore(self._max_concurrent_requests)

        # Service state
        self._model: Optional[CrossEncoder] = None
        self._tokenizer: Optional[Any] = None
        self._device: Optional[str] = None
        self._class_map: Optional[NLIClassIndexMap] = None
        self._load_error: Optional[str] = None

        if not settings.ENABLE_CLAIM_VERIFICATION:
            self._status = NLIServiceStatus.DISABLED
        else:
            self._status = NLIServiceStatus.UNINITIALIZED

    @property
    def is_enabled(self) -> bool:
        """Whether claim verification is globally enabled in settings."""
        return settings.ENABLE_CLAIM_VERIFICATION

    @property
    def is_ready(self) -> bool:
        """Whether model, tokenizer, and class mapping are successfully loaded and ready for inference."""
        return (
            self._status == NLIServiceStatus.READY
            and self._model is not None
            and self._tokenizer is not None
            and self._class_map is not None
        )

    @property
    def status(self) -> NLIServiceStatus:
        """Current lifecycle status of the service."""
        return self._status

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model_revision(self) -> Optional[str]:
        return self._model_revision

    @property
    def device(self) -> Optional[str]:
        return self._device

    @property
    def class_mapping(self) -> Optional[NLIClassIndexMap]:
        return self._class_map

    @property
    def tokenizer(self) -> Any:
        """Returns loaded tokenizer instance or triggers lazy model loading."""
        if self._tokenizer is None:
            self.load_model()
        return self._tokenizer

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def max_sequence_length(self) -> int:
        return self._max_sequence_length

    @property
    def max_concurrent_requests(self) -> int:
        return self._max_concurrent_requests

    @property
    def max_premise_tokens(self) -> int:
        return self._max_premise_tokens

    @property
    def max_hypothesis_tokens(self) -> int:
        return self._max_hypothesis_tokens

    @property
    def segment_overlap_tokens(self) -> int:
        return self._segment_overlap_tokens

    @property
    def entailment_threshold(self) -> float:
        return self._entailment_threshold

    @property
    def contradiction_threshold(self) -> float:
        return self._contradiction_threshold

    def resolve_device(self) -> str:
        """
        Determines target execution device for NLI inference.
        Strictly CPU to avoid VRAM contention with LLM generation.
        """
        configured = self._device_pref.strip().lower()
        if configured != "cpu":
            raise NLIModelConfigurationError(
                f"NLI device must be strictly 'cpu' to reserve GPU resources for Ollama LLM inference; got '{configured}'."
            )
        return "cpu"

    def load_model(self) -> CrossEncoder:
        """
        Thread-safely loads the CrossEncoder NLI model, reads its actual id2label configuration,
        resolves its class mapping, verifies consistency with the model registry, and initializes
        the model's native tokenizer. Reuses singleton model if already loaded.
        """
        if not self.is_enabled:
            self._status = NLIServiceStatus.DISABLED
            raise NLIServiceDisabledError(
                "Claim verification is currently disabled (ENABLE_CLAIM_VERIFICATION=False)."
            )

        with self._init_lock:
            if self._model is not None and self._status == NLIServiceStatus.READY and self._tokenizer is not None:
                return self._model

            if self._status == NLIServiceStatus.FAILED:
                raise NLIModelLoadError(
                    f"Claim verifier model initialization previously failed: {self._load_error}"
                )

            self._device = self.resolve_device()
            logger.info(
                "Loading NLI cross-encoder model '%s' (revision=%s) on device '%s'...",
                self.model_name,
                self.model_revision,
                self._device,
            )
            start_time = time.perf_counter()

            try:
                load_kwargs: Dict[str, Any] = {
                    "device": self._device,
                    "max_length": self.max_sequence_length,
                }
                if self.model_revision:
                    load_kwargs["revision"] = self.model_revision

                model = CrossEncoder(self.model_name, **load_kwargs)

                # 1. Read loaded model's actual config.id2label
                id2label = self._extract_id2label(model)
                if not id2label:
                    raise NLIModelConfigurationError(
                        f"Model '{self.model_name}' has no id2label configuration. Label verification cannot proceed."
                    )

                # 2. Resolve semantic mapping using strict resolver
                resolved_map = resolve_label_mapping(
                    id2label=id2label,
                    model_name=self.model_name,
                    revision=self.model_revision,
                )

                # 3. Verify loaded mapping matches registry mapping if registered
                if self.model_name in KNOWN_NLI_MODEL_REGISTRY:
                    reg = KNOWN_NLI_MODEL_REGISTRY[self.model_name]
                    if resolved_map != reg.class_mapping:
                        raise NLIModelConfigurationError(
                            f"Loaded model id2label mapping {resolved_map.to_dict()} does not match "
                            f"registered verified mapping {reg.class_mapping.to_dict()} for model '{self.model_name}'."
                        )

                # 4. Verify tokenizer initialization & compatibility
                tokenizer = getattr(model, "tokenizer", None)
                if tokenizer is None:
                    raise NLIModelLoadError(
                        f"Model '{self.model_name}' did not expose a functional tokenizer."
                    )

                self._model = model
                self._tokenizer = tokenizer
                self._class_map = resolved_map
                self._status = NLIServiceStatus.READY
                self._load_error = None

                load_ms = (time.perf_counter() - start_time) * 1000
                logger.info(
                    "NLI verifier model loaded successfully in %.1f ms. Verified class map: %s",
                    load_ms,
                    self._class_map.to_dict(),
                )
                return self._model

            except NLIModelConfigurationError as conf_err:
                self._status = NLIServiceStatus.FAILED
                self._load_error = str(conf_err)
                raise
            except Exception as exc:
                self._status = NLIServiceStatus.FAILED
                self._load_error = str(exc)
                logger.error(
                    "Failed to initialize NLI verifier model '%s': %s",
                    self.model_name,
                    exc,
                    exc_info=True,
                )
                raise NLIModelLoadError(
                    f"Failed to load NLI verifier model '{self.model_name}': {exc}"
                ) from exc

    def get_model(self) -> CrossEncoder:
        """Alias for load_model() for consistency with other services."""
        return self.load_model()

    @staticmethod
    def _extract_id2label(model: Any) -> Optional[Dict[Any, str]]:
        """Safely extracts id2label from CrossEncoder instance or its underlying HuggingFace model."""
        config = getattr(model, "config", None)
        if config and hasattr(config, "id2label") and config.id2label:
            return config.id2label
        inner_model = getattr(model, "model", None)
        if inner_model:
            inner_config = getattr(inner_model, "config", None)
            if inner_config and hasattr(inner_config, "id2label") and inner_config.id2label:
                return inner_config.id2label
        return None

    def get_metadata(self) -> Dict[str, Any]:
        """Provides metadata about active verifier configuration, lifecycle, and model status."""
        from app.core.torch_threads import get_pytorch_thread_config
        thread_cfg = get_pytorch_thread_config()

        return {
            "status": self._status.value,
            "is_ready": self.is_ready,
            "is_enabled": self.is_enabled,
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "device": self._device or self.resolve_device(),
            "class_mapping": self._class_map.to_dict() if self._class_map else None,
            "batch_size": self.batch_size,
            "max_sequence_length": self.max_sequence_length,
            "max_concurrent_requests": self.max_concurrent_requests,
            "max_premise_tokens": self.max_premise_tokens,
            "max_hypothesis_tokens": self.max_hypothesis_tokens,
            "segment_overlap_tokens": self.segment_overlap_tokens,
            "entailment_threshold": self.entailment_threshold,
            "contradiction_threshold": self.contradiction_threshold,
            "load_error": self._load_error,
            "pytorch_threads": thread_cfg.to_dict() if thread_cfg else None,
        }

    # -----------------------------------------------------------------------
    # Evidence Segmentation & Pair Construction (Phase 6.1 Task 2)
    # -----------------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        """Returns the content token count of text according to the loaded NLI tokenizer."""
        clean = text.strip() if text else ""
        if not clean:
            return 0
        tokenizer = self.tokenizer
        encoded = tokenizer.encode(clean, add_special_tokens=False)
        return len(encoded)

    def segment_evidence(
        self,
        text: str,
        chunk_id: Optional[uuid.UUID] = None,
        document_id: Optional[uuid.UUID] = None,
        filename: Optional[str] = None,
        page_start: Optional[int] = None,
        page_end: Optional[int] = None,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> List[EvidenceSegment]:
        """
        Segments an evidence text passage into overlapping token windows using the model's tokenizer.

        Guarantees:
        - Deterministic token-bounded segmentation (target maximum of 430 premise tokens per segment).
        - 40 tokens of overlap between consecutive segments.
        - Preserves exact character offsets (char_start, char_end) without token decoding corruption.
        - Short passages (<= 430 tokens) produce exactly 1 segment without unnecessary splitting.
        - Empty or whitespace-only evidence returns an empty list.
        - Source provenance (chunk_id, document_id, filename, pages, metadata) is preserved on each segment.
        """
        if not text or not text.strip():
            return []

        tokenizer = self.tokenizer
        if tokenizer is None:
            raise NLIModelLoadError("Tokenizer is not available for evidence segmentation.")

        # Tokenize with offsets
        try:
            encoded = tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            token_ids = encoded["input_ids"]
            offset_mapping = encoded.get("offset_mapping")
        except TypeError:
            encoded = tokenizer(text, add_special_tokens=False)
            token_ids = encoded["input_ids"] if isinstance(encoded, dict) else encoded
            offset_mapping = None

        total_tokens = len(token_ids)
        if total_tokens == 0:
            return []

        max_premise = self.max_premise_tokens
        overlap = self.segment_overlap_tokens
        step = max(1, max_premise - overlap)

        # Precompute window token bounds
        window_slices: List[Tuple[int, int]] = []
        w_start = 0
        while w_start < total_tokens:
            w_end = min(w_start + max_premise, total_tokens)
            window_slices.append((w_start, w_end))
            if w_end >= total_tokens:
                break
            w_start += step

        total_windows = len(window_slices)
        segments: List[EvidenceSegment] = []

        for seg_idx, (start_idx, end_idx) in enumerate(window_slices):
            seg_token_count = end_idx - start_idx
            sub_token_ids = token_ids[start_idx:end_idx]

            char_start = None
            char_end = None
            if offset_mapping and len(offset_mapping) == total_tokens:
                char_start = offset_mapping[start_idx][0]
                char_end = offset_mapping[end_idx - 1][1]
                seg_text = text[char_start:char_end]
            else:
                seg_text = tokenizer.decode(sub_token_ids, skip_special_tokens=True)

            segments.append(
                EvidenceSegment(
                    text=seg_text,
                    token_count=seg_token_count,
                    segment_index=seg_idx,
                    total_segments=total_windows,
                    char_start=char_start,
                    char_end=char_end,
                    chunk_id=chunk_id,
                    document_id=document_id,
                    filename=filename,
                    page_start=page_start,
                    page_end=page_end,
                    metadata_json=metadata_json,
                )
            )

        return segments

    def build_pairs_for_claim(
        self,
        claim_text: str,
        evidence_text: str,
        claim_id: Optional[str] = None,
        chunk_id: Optional[uuid.UUID] = None,
        document_id: Optional[uuid.UUID] = None,
        filename: Optional[str] = None,
        page_start: Optional[int] = None,
        page_end: Optional[int] = None,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> List[NLIPair]:
        """
        Segments evidence text and constructs directional (premise=evidence, hypothesis=claim) NLIPair objects.

        Guarantees:
        - Premise is strictly evidence, Hypothesis is strictly claim.
        - Validates that claim hypothesis does not exceed max_hypothesis_tokens (70 tokens).
        - Generates independently traceable NLIPair objects for each evidence segment.
        - Preserves chunk, document, page, and character offset provenance.
        - Missing optional provenance remains None.
        """
        clean_claim = claim_text.strip() if claim_text else ""
        if not clean_claim:
            raise ValueError("Claim hypothesis cannot be empty or whitespace-only.")

        clean_evidence = evidence_text.strip() if evidence_text else ""
        if not clean_evidence:
            return []

        # Validate claim hypothesis token count
        claim_token_count = self.count_tokens(clean_claim)
        if claim_token_count > self.max_hypothesis_tokens:
            raise NLIInferenceError(
                f"Claim hypothesis exceeds reserved budget of {self.max_hypothesis_tokens} tokens "
                f"({claim_token_count} tokens). Silent truncation is forbidden."
            )

        # Segment evidence into bounded token windows
        segments = self.segment_evidence(
            text=clean_evidence,
            chunk_id=chunk_id,
            document_id=document_id,
            filename=filename,
            page_start=page_start,
            page_end=page_end,
            metadata_json=metadata_json,
        )

        pairs: List[NLIPair] = []
        for seg in segments:
            pairs.append(
                NLIPair(
                    premise=seg.text,
                    hypothesis=clean_claim,
                    claim_id=claim_id,
                    chunk_id=seg.chunk_id,
                    document_id=seg.document_id,
                    filename=seg.filename,
                    segment_index=seg.segment_index,
                    total_segments=seg.total_segments,
                    char_start=seg.char_start,
                    char_end=seg.char_end,
                    page_start=seg.page_start,
                    page_end=seg.page_end,
                    metadata_json=seg.metadata_json,
                )
            )

        return pairs

    # -----------------------------------------------------------------------
    # Batch NLI Inference (Phase 6.1 Task 2)
    # -----------------------------------------------------------------------

    def predict_pairs(
        self,
        pairs: Union[List[NLIPair], List[Tuple[str, str]]],
    ) -> List[NLIPairPrediction]:
        """
        Performs batched NLI inference on CPU using CrossEncoder and maps outputs to verified semantics.

        Guarantees:
        - CPU only execution.
        - Batches controlled by self.batch_size.
        - Respects self.max_concurrent_requests using concurrency semaphore.
        - Always releases semaphore permits in finally block.
        - Executes inside torch.inference_mode() with zero gradients.
        - Maps outputs using self._class_map.get_probabilities() (never assumes class order).
        - Validates finite numbers, shapes, and [0.0, 1.0] probability ranges.
        - Preserves input pair ordering.
        - Fails fast with NLIInferenceError on malformed inputs or outputs.
        """
        if not pairs:
            return []

        # Ensure service is enabled
        if not self.is_enabled:
            raise NLIServiceDisabledError(
                "Claim verification is currently disabled (ENABLE_CLAIM_VERIFICATION=False)."
            )

        # Ensure model is ready (triggers load_model if not already loaded)
        model = self.load_model()
        tokenizer = self.tokenizer
        class_map = self._class_map

        if class_map is None:
            raise NLIInferenceError("Class mapping is uninitialized. Cannot run inference.")

        # Normalize pairs to List[NLIPair]
        normalized_pairs: List[NLIPair] = []
        for idx, item in enumerate(pairs):
            if isinstance(item, NLIPair):
                normalized_pairs.append(item)
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                p_text = str(item[0]).strip()
                h_text = str(item[1]).strip()
                if not p_text or not h_text:
                    raise NLIInferenceError(f"Pair at index {idx} contains empty premise or hypothesis.")
                normalized_pairs.append(NLIPair(premise=p_text, hypothesis=h_text))
            else:
                raise NLIInferenceError(
                    f"Invalid pair format at index {idx}. Expected NLIPair or (premise, hypothesis) tuple."
                )

        # Validate sequence lengths: do not allow sequence length > max_sequence_length
        if tokenizer is not None:
            for idx, np_pair in enumerate(normalized_pairs):
                try:
                    enc = tokenizer.encode(
                        np_pair.premise,
                        np_pair.hypothesis,
                        add_special_tokens=True,
                    )
                    if len(enc) > self.max_sequence_length:
                        raise NLIInferenceError(
                            f"Pair at index {idx} combined length ({len(enc)} tokens) exceeds "
                            f"max sequence length {self.max_sequence_length}. Truncation is forbidden."
                        )
                except Exception as enc_err:
                    if isinstance(enc_err, NLIInferenceError):
                        raise
                    logger.debug("Tokenizer encoding validation skipped or failed: %s", enc_err)

        # Concurrency control
        acquired = self._concurrency_semaphore.acquire(timeout=60.0)
        if not acquired:
            raise NLIInferenceError(
                f"NLI verifier concurrency limit ({self.max_concurrent_requests}) reached and timed out waiting for semaphore."
            )

        predictions: List[NLIPairPrediction] = []

        try:
            with torch.inference_mode():
                # Process in explicit batches
                for batch_start in range(0, len(normalized_pairs), self.batch_size):
                    batch_pairs = normalized_pairs[batch_start : batch_start + self.batch_size]
                    model_inputs = [p.to_model_tuple() for p in batch_pairs]

                    # Call model.predict on CPU
                    raw_scores = model.predict(
                        model_inputs,
                        batch_size=self.batch_size,
                        show_progress_bar=False,
                        apply_softmax=True,
                        convert_to_numpy=True,
                    )

                    # Validate array structure
                    scores_arr = np.asarray(raw_scores, dtype=np.float32)
                    if scores_arr.ndim == 1:
                        if len(model_inputs) == 1 and scores_arr.shape[0] == 3:
                            scores_arr = scores_arr.reshape(1, 3)
                        else:
                            raise NLIInferenceError(
                                f"Unexpected 1D output shape from model: {scores_arr.shape} for batch of {len(model_inputs)}"
                            )

                    if scores_arr.shape != (len(model_inputs), 3):
                        raise NLIInferenceError(
                            f"Model output dimension mismatch: expected ({len(model_inputs)}, 3), got {scores_arr.shape}"
                        )

                    # Validate finite values
                    if np.isnan(scores_arr).any() or np.isinf(scores_arr).any():
                        raise NLIInferenceError("Model output contains NaN or infinite values.")

                    # Reject non-probability values outside [0.0, 1.0]
                    if (scores_arr < 0.0).any() or (scores_arr > 1.0).any():
                        raise NLIInferenceError(
                            "Model output contains out-of-range probability values outside [0.0, 1.0]."
                        )

                    # Reject probability rows that do not sum approximately to 1.0
                    row_sums = scores_arr.sum(axis=1)
                    if not np.allclose(row_sums, 1.0, atol=1e-2):
                        raise NLIInferenceError(
                            f"Model output probabilities must sum to ~1.0 per row; got row sums {row_sums.tolist()}."
                        )

                    prob_matrix = scores_arr

                    # Map to class probabilities and construct predictions
                    for p_idx, pair_obj in enumerate(batch_pairs):
                        row = prob_matrix[p_idx]
                        prob_dict = class_map.get_probabilities(row)

                        contra = prob_dict["contradiction"]
                        entail = prob_dict["entailment"]
                        neutral = prob_dict["neutral"]

                        predictions.append(
                            NLIPairPrediction(
                                pair=pair_obj,
                                contradiction_prob=contra,
                                entailment_prob=entail,
                                neutral_prob=neutral,
                            )
                        )

            return predictions

        except NLIException:
            raise
        except Exception as exc:
            logger.error("NLI batch inference failed: %s", exc, exc_info=True)
            raise NLIInferenceError(f"NLI batch inference execution failed: {exc}") from exc
        finally:
            self._concurrency_semaphore.release()

    # -----------------------------------------------------------------------
    # Evidence Normalization & Aggregation (Phase 6.1 Task 3)
    # -----------------------------------------------------------------------

    def _normalize_evidence_to_pairs(
        self,
        claim_text: str,
        evidence: Any,
        claim_id: Optional[str] = None,
    ) -> List[NLIPair]:
        """
        Normalizes various evidence representations into a flat list of NLIPair objects.

        Supported inputs:
        - None / empty string / empty collection -> []
        - str -> token-segmented NLIPairs via build_pairs_for_claim
        - NLIPair -> preserved directly
        - EvidenceSegment -> converted to NLIPair
        - dict -> extracts text/snippet, chunk_id, document_id, filename, pages, metadata_json
        - object (ValidatedCitation, ContextSource) -> extracts attributes and segments
        - list/tuple of any of the above
        """
        if evidence is None:
            return []

        pairs: List[NLIPair] = []
        items = evidence if isinstance(evidence, (list, tuple)) else [evidence]

        for item in items:
            if item is None:
                continue
            if isinstance(item, NLIPair):
                pairs.append(item)
            elif isinstance(item, EvidenceSegment):
                pairs.append(
                    NLIPair(
                        premise=item.text,
                        hypothesis=claim_text,
                        claim_id=claim_id,
                        chunk_id=item.chunk_id,
                        document_id=item.document_id,
                        filename=item.filename,
                        segment_index=item.segment_index,
                        total_segments=item.total_segments,
                        char_start=item.char_start,
                        char_end=item.char_end,
                        page_start=item.page_start,
                        page_end=item.page_end,
                        metadata_json=item.metadata_json,
                    )
                )
            elif isinstance(item, str):
                item_str = item.strip()
                if item_str:
                    sub_pairs = self.build_pairs_for_claim(
                        claim_text=claim_text,
                        evidence_text=item_str,
                        claim_id=claim_id,
                    )
                    pairs.extend(sub_pairs)
            elif isinstance(item, dict):
                text_val = item.get("text") or item.get("text_snippet") or item.get("content") or ""
                text_str = str(text_val).strip()
                if text_str:
                    sub_pairs = self.build_pairs_for_claim(
                        claim_text=claim_text,
                        evidence_text=text_str,
                        claim_id=claim_id,
                        chunk_id=item.get("chunk_id"),
                        document_id=item.get("document_id"),
                        filename=item.get("filename"),
                        page_start=item.get("page_start"),
                        page_end=item.get("page_end"),
                        metadata_json=item.get("metadata_json"),
                    )
                    pairs.extend(sub_pairs)
            else:
                # Arbitrary object (e.g. ValidatedCitation, ContextSource)
                text_val = (
                    getattr(item, "text_snippet", None)
                    or getattr(item, "text", None)
                    or getattr(item, "content", None)
                    or ""
                )
                text_str = str(text_val).strip()
                if text_str:
                    sub_pairs = self.build_pairs_for_claim(
                        claim_text=claim_text,
                        evidence_text=text_str,
                        claim_id=claim_id,
                        chunk_id=getattr(item, "chunk_id", None),
                        document_id=getattr(item, "document_id", None),
                        filename=getattr(item, "filename", None),
                        page_start=getattr(item, "page_start", None),
                        page_end=getattr(item, "page_end", None),
                        metadata_json=getattr(item, "metadata_json", None),
                    )
                    pairs.extend(sub_pairs)

        return pairs

    def aggregate_claim_predictions(
        self,
        claim_text: str,
        predictions: List[NLIPairPrediction],
        claim_id: Optional[str] = None,
    ) -> ClaimVerificationResult:
        """
        Aggregates pair-level NLI predictions into a claim-level verification result.

        Guarantees:
        - Evaluates 6 statuses: ENTAILED, CONTRADICTED, CONFLICTING_EVIDENCE, NEUTRAL, INSUFFICIENT_EVIDENCE, UNVERIFIED.
        - Identifies strongest support and contradiction using deterministic tie-breaking.
        - Never sums or averages probabilities across passages.
        - Preserves complete audit trail of all predictions.
        - Tracks unique chunk IDs and unique document IDs without counting overlapping segments as independent documents.
        - Detects context marker differences when conflicting evidence is present without claiming conflict resolution.
        - Validates probability numbers (fails fast on NaN, Inf, out-of-range).
        """
        clean_claim = claim_text.strip() if claim_text else ""
        if not clean_claim:
            raise ValueError("Claim hypothesis cannot be empty or whitespace-only.")

        if not predictions:
            return ClaimVerificationResult(
                claim_text=clean_claim,
                claim_id=claim_id,
                status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                explanation="Insufficient evidence: zero usable evidence passages or segments available to verify the claim.",
            )

        # Validate prediction numbers
        for idx, pred in enumerate(predictions):
            if not isinstance(pred, NLIPairPrediction):
                raise NLIInferenceError(f"Expected NLIPairPrediction at index {idx}, got {type(pred).__name__}")
            for lbl, p_val in (
                ("entailment", pred.entailment_prob),
                ("contradiction", pred.contradiction_prob),
                ("neutral", pred.neutral_prob),
            ):
                if np.isnan(p_val) or np.isinf(p_val) or p_val < -1e-4 or p_val > (1.0 + 1e-4):
                    raise NLIInferenceError(
                        f"Prediction at index {idx} contains invalid {lbl} probability: {p_val}"
                    )

        # Deterministic strongest selections
        strongest_support = select_strongest_support(predictions)
        strongest_contradiction = select_strongest_contradiction(predictions)

        max_support = strongest_support.entailment_prob if strongest_support else 0.0
        max_contradiction = strongest_contradiction.contradiction_prob if strongest_contradiction else 0.0

        # Unique chunk and document tracking
        unique_chunk_ids: List[uuid.UUID] = []
        seen_chunks = set()
        for p in predictions:
            cid = p.pair.chunk_id
            if cid and cid not in seen_chunks:
                seen_chunks.add(cid)
                unique_chunk_ids.append(cid)

        unique_document_ids: List[uuid.UUID] = []
        seen_docs = set()
        for p in predictions:
            did = p.pair.document_id
            if did and did not in seen_docs:
                seen_docs.add(did)
                unique_document_ids.append(did)

        # Status determination using configured thresholds
        support_crosses = max_support >= self.entailment_threshold
        contra_crosses = max_contradiction >= self.contradiction_threshold

        context_divergence: Optional[ContextDivergenceInfo] = None

        if support_crosses and contra_crosses:
            status = VerificationStatus.CONFLICTING_EVIDENCE
            if strongest_support and strongest_contradiction:
                context_divergence = detect_context_divergence(
                    support_pair=strongest_support.pair,
                    contradiction_pair=strongest_contradiction.pair,
                )
            div_note = (
                context_divergence.note
                if (context_divergence and context_divergence.note)
                else "No differing contextual markers (dates, versions, scopes, conditions) were detected in metadata or text."
            )
            explanation = (
                f"Conflicting evidence detected across {len(predictions)} evaluated segment(s) "
                f"from {len(unique_chunk_ids)} chunk(s) ({len(unique_document_ids)} document(s)): "
                f"strongest support score is {max_support:.4f} (>= threshold {self.entailment_threshold:.2f}), "
                f"and strongest contradiction score is {max_contradiction:.4f} (>= threshold {self.contradiction_threshold:.2f}). "
                f"{div_note} User inspection of cited passages is required."
            )
        elif support_crosses:
            status = VerificationStatus.ENTAILED
            explanation = (
                f"Claim is entailed by evidence: strongest support score is {max_support:.4f} "
                f"(>= threshold {self.entailment_threshold:.2f}), and contradiction score is {max_contradiction:.4f} "
                f"(< threshold {self.contradiction_threshold:.2f}). Evaluated across {len(predictions)} segment(s) "
                f"from {len(unique_chunk_ids)} chunk(s) ({len(unique_document_ids)} document(s))."
            )
        elif contra_crosses:
            status = VerificationStatus.CONTRADICTED
            explanation = (
                f"Claim is contradicted by evidence: strongest contradiction score is {max_contradiction:.4f} "
                f"(>= threshold {self.contradiction_threshold:.2f}), and support score is {max_support:.4f} "
                f"(< threshold {self.entailment_threshold:.2f}). Evaluated across {len(predictions)} segment(s) "
                f"from {len(unique_chunk_ids)} chunk(s) ({len(unique_document_ids)} document(s))."
            )
        else:
            status = VerificationStatus.NEUTRAL
            explanation = (
                f"Evidence is inconclusive/neutral: strongest support score is {max_support:.4f} "
                f"(< threshold {self.entailment_threshold:.2f}), and strongest contradiction score is {max_contradiction:.4f} "
                f"(< threshold {self.contradiction_threshold:.2f}). Evaluated across {len(predictions)} segment(s) "
                f"from {len(unique_chunk_ids)} chunk(s) ({len(unique_document_ids)} document(s))."
            )

        return ClaimVerificationResult(
            claim_id=claim_id,
            claim_text=clean_claim,
            status=status,
            strongest_support=strongest_support,
            strongest_contradiction=strongest_contradiction,
            max_support_score=max_support,
            max_contradiction_score=max_contradiction,
            all_predictions=list(predictions),
            unique_chunk_ids=unique_chunk_ids,
            unique_document_ids=unique_document_ids,
            context_divergence=context_divergence,
            explanation=explanation,
        )

    def verify_claim(
        self,
        claim_text: str,
        evidence: Union[str, List[Any], Any],
        claim_id: Optional[str] = None,
        raise_on_failure: bool = True,
    ) -> ClaimVerificationResult:
        """
        Segments evidence, runs NLI batch inference, and aggregates predictions into a claim-level result.

        Args:
            claim_text: Claim hypothesis string to verify.
            evidence: Evidence text, list of texts, EvidenceSegments, NLIPairs, or citation dicts/objects.
            claim_id: Optional tracking identifier for the claim.
            raise_on_failure: If True, raises exceptions on disabled/failed service or inference error.
                              If False, returns ClaimVerificationResult with status=UNVERIFIED.
        """
        clean_claim = claim_text.strip() if claim_text else ""
        if not clean_claim:
            raise ValueError("Claim hypothesis cannot be empty or whitespace-only.")

        # Check disabled service
        if not self.is_enabled:
            if raise_on_failure:
                raise NLIServiceDisabledError(
                    "Claim verification is currently disabled (ENABLE_CLAIM_VERIFICATION=False)."
                )
            return ClaimVerificationResult(
                claim_text=clean_claim,
                claim_id=claim_id,
                status=VerificationStatus.UNVERIFIED,
                explanation="Claim verification is disabled in configuration.",
                error_message="Claim verification is currently disabled (ENABLE_CLAIM_VERIFICATION=False).",
            )

        # Check failed service state
        if self._status == NLIServiceStatus.FAILED:
            if raise_on_failure:
                raise NLIModelLoadError(
                    f"Claim verifier model initialization previously failed: {self._load_error}"
                )
            return ClaimVerificationResult(
                claim_text=clean_claim,
                claim_id=claim_id,
                status=VerificationStatus.UNVERIFIED,
                explanation=f"Claim verification unavailable: service initialization failed ({self._load_error}).",
                error_message=self._load_error,
            )

        # Extract/segment pairs from evidence
        try:
            pairs = self._normalize_evidence_to_pairs(
                claim_text=clean_claim,
                evidence=evidence,
                claim_id=claim_id,
            )
        except Exception as seg_exc:
            if raise_on_failure:
                raise
            return ClaimVerificationResult(
                claim_text=clean_claim,
                claim_id=claim_id,
                status=VerificationStatus.UNVERIFIED,
                explanation=f"Claim verification failed during evidence segmentation: {seg_exc}",
                error_message=str(seg_exc),
            )

        if not pairs:
            return ClaimVerificationResult(
                claim_text=clean_claim,
                claim_id=claim_id,
                status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                explanation="Insufficient evidence: zero usable evidence passages or segments available to verify the claim.",
            )

        # Batch inference
        try:
            predictions = self.predict_pairs(pairs)
        except Exception as inf_exc:
            if raise_on_failure:
                raise
            return ClaimVerificationResult(
                claim_text=clean_claim,
                claim_id=claim_id,
                status=VerificationStatus.UNVERIFIED,
                explanation=f"Claim verification failed during NLI inference: {inf_exc}",
                error_message=str(inf_exc),
            )

        # Aggregate predictions
        return self.aggregate_claim_predictions(
            claim_text=clean_claim,
            predictions=predictions,
            claim_id=claim_id,
        )

    def verify_claims(
        self,
        claims_data: List[Dict[str, Any]],
        raise_on_failure: bool = True,
    ) -> List[ClaimVerificationResult]:
        """
        Batched verification across multiple claims and their respective evidence items.
        """
        if not claims_data:
            return []

        # Check disabled service
        if not self.is_enabled:
            if raise_on_failure:
                raise NLIServiceDisabledError(
                    "Claim verification is currently disabled (ENABLE_CLAIM_VERIFICATION=False)."
                )
            return [
                ClaimVerificationResult(
                    claim_text=str(cd.get("claim_text", "")).strip(),
                    claim_id=cd.get("claim_id"),
                    status=VerificationStatus.UNVERIFIED,
                    explanation="Claim verification is disabled in configuration.",
                    error_message="Claim verification is currently disabled (ENABLE_CLAIM_VERIFICATION=False).",
                )
                for cd in claims_data
            ]

        # Check failed service state
        if self._status == NLIServiceStatus.FAILED:
            if raise_on_failure:
                raise NLIModelLoadError(
                    f"Claim verifier model initialization previously failed: {self._load_error}"
                )
            return [
                ClaimVerificationResult(
                    claim_text=str(cd.get("claim_text", "")).strip(),
                    claim_id=cd.get("claim_id"),
                    status=VerificationStatus.UNVERIFIED,
                    explanation=f"Claim verification unavailable: service initialization failed ({self._load_error}).",
                    error_message=self._load_error,
                )
                for cd in claims_data
            ]

        # Build pairs for all claims and map pairs back to claim indices
        all_pairs: List[NLIPair] = []
        claim_pair_indices: List[List[int]] = []
        empty_claims: Set[int] = set()
        failed_claims: Dict[int, str] = {}

        for c_idx, c_dict in enumerate(claims_data):
            c_text = str(c_dict.get("claim_text") or c_dict.get("claim") or "").strip()
            c_id = c_dict.get("claim_id") or c_dict.get("id")
            evidence = c_dict.get("evidence") or c_dict.get("citations") or []

            if not c_text:
                if raise_on_failure:
                    raise ValueError(f"Claim at index {c_idx} has empty claim_text.")
                failed_claims[c_idx] = (
                    f"Claim at index {c_idx} has empty or whitespace-only claim_text."
                )
                claim_pair_indices.append([])
                continue

            try:
                pairs = self._normalize_evidence_to_pairs(claim_text=c_text, evidence=evidence, claim_id=c_id)
            except Exception as seg_err:
                if raise_on_failure:
                    raise
                failed_claims[c_idx] = str(seg_err)
                claim_pair_indices.append([])
                continue

            if not pairs:
                empty_claims.add(c_idx)
                claim_pair_indices.append([])
            else:
                start_p_idx = len(all_pairs)
                all_pairs.extend(pairs)
                end_p_idx = len(all_pairs)
                claim_pair_indices.append(list(range(start_p_idx, end_p_idx)))

        # Run batched inference across all pairs at once
        all_predictions: List[NLIPairPrediction] = []
        if all_pairs:
            try:
                all_predictions = self.predict_pairs(all_pairs)
            except Exception as inf_exc:
                if raise_on_failure:
                    raise
                return [
                    ClaimVerificationResult(
                        claim_text=str(cd.get("claim_text") or cd.get("claim") or "").strip(),
                        claim_id=cd.get("claim_id") or cd.get("id"),
                        status=VerificationStatus.UNVERIFIED,
                        explanation=f"Claim verification failed during NLI inference: {inf_exc}",
                        error_message=str(inf_exc),
                    )
                    for cd in claims_data
                ]

        # Aggregate per claim
        results: List[ClaimVerificationResult] = []
        for c_idx, c_dict in enumerate(claims_data):
            c_text = str(c_dict.get("claim_text") or c_dict.get("claim") or "").strip()
            c_id = c_dict.get("claim_id") or c_dict.get("id")

            if c_idx in failed_claims:
                err_msg = failed_claims[c_idx]
                results.append(
                    ClaimVerificationResult(
                        claim_text=c_text,
                        claim_id=c_id,
                        status=VerificationStatus.UNVERIFIED,
                        explanation=f"Claim verification failed before inference: {err_msg}",
                        error_message=err_msg,
                    )
                )
            elif c_idx in empty_claims or not claim_pair_indices[c_idx]:
                results.append(
                    ClaimVerificationResult(
                        claim_text=c_text,
                        claim_id=c_id,
                        status=VerificationStatus.INSUFFICIENT_EVIDENCE,
                        explanation="Insufficient evidence: zero usable evidence passages or segments available to verify the claim.",
                    )
                )
            else:
                p_indices = claim_pair_indices[c_idx]
                c_preds = [all_predictions[i] for i in p_indices]
                res = self.aggregate_claim_predictions(
                    claim_text=c_text,
                    predictions=c_preds,
                    claim_id=c_id,
                )
                results.append(res)

        return results


# Singleton instance
claim_verifier_service = ClaimVerifierService()


def get_claim_verifier_service() -> ClaimVerifierService:
    """Return the global ClaimVerifierService instance."""
    return claim_verifier_service
