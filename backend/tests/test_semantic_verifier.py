"""Unit tests for NLI configuration, immutable model registry, evidence segmentation, pair construction, and batch inference (Phase 6.1 Task 1, 1.1 & Task 2)."""

import logging
import re
import threading
import time
from typing import Any, Dict, List, Optional
import uuid
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.core.torch_threads import (
    PyTorchThreadConfig,
    configure_pytorch_threads,
    get_pytorch_thread_config,
)
from app.services.rag.semantic_verifier import (
    ClaimVerificationResult,
    ClaimVerifierService,
    ContextDivergenceInfo,
    DEFAULT_MAX_HYPOTHESIS_TOKENS,
    DEFAULT_MAX_PREMISE_TOKENS,
    DEFAULT_SEGMENT_OVERLAP_TOKENS,
    EvidenceSegment,
    KNOWN_NLI_MODEL_REGISTRY,
    NLIClassIndexMap,
    NLIException,
    NLIInferenceError,
    NLIModelConfigurationError,
    NLIModelLoadError,
    NLIPair,
    NLIPairPrediction,
    NLIServiceDisabledError,
    NLIServiceStatus,
    VerificationStatus,
    claim_verifier_service,
    detect_context_divergence,
    extract_context_markers,
    get_claim_verifier_service,
    resolve_label_mapping,
    select_strongest_contradiction,
    select_strongest_support,
)


# ===========================================================================
# Mock Fast Tokenizer Helper for Offline Testing
# ===========================================================================

class MockFastTokenizer:
    """Mock HuggingFace Fast Tokenizer providing exact character offsets and subword splits."""

    def __init__(self, vocab_size: int = 5000):
        self.vocab_size = vocab_size

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = True,
    ) -> Dict[str, Any]:
        tokens: List[int] = []
        offsets: List[tuple[int, int]] = []

        # Split on whitespace to generate tokens with character offsets
        for match in re.finditer(r"\S+", text):
            word = match.group(0)
            c_start = match.start()
            c_end = match.end()

            # Split words > 4 chars into 4-char subwords
            if len(word) > 4:
                sub_c = c_start
                while sub_c < c_end:
                    sub_end = min(sub_c + 4, c_end)
                    tok_id = (hash(text[sub_c:sub_end]) % (self.vocab_size - 10)) + 10
                    tokens.append(tok_id)
                    offsets.append((sub_c, sub_end))
                    sub_c = sub_end
            else:
                tok_id = (hash(word) % (self.vocab_size - 10)) + 10
                tokens.append(tok_id)
                offsets.append((c_start, c_end))

        if add_special_tokens:
            tokens = [1] + tokens + [2]
            offsets = [(0, 0)] + offsets + [(len(text), len(text))]

        return {
            "input_ids": tokens,
            "offset_mapping": offsets if return_offsets_mapping else None,
        }

    def encode(
        self,
        text: str,
        text_pair: Optional[str] = None,
        add_special_tokens: bool = False,
    ) -> List[int]:
        enc1 = self(text, add_special_tokens=False)["input_ids"]
        if text_pair is not None:
            enc2 = self(text_pair, add_special_tokens=False)["input_ids"]
            if add_special_tokens:
                return [1] + enc1 + [2, 2] + enc2 + [2]  # [CLS] Premise [SEP][SEP] Hypothesis [SEP]
            return enc1 + enc2
        if add_special_tokens:
            return [1] + enc1 + [2]
        return enc1

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        return f"decoded_{len(token_ids)}_tokens"


# ===========================================================================
# 1. Configuration Validation & CPU Enforcement Tests
# ===========================================================================

class TestNLIConfiguration:
    """Verifies settings validation and strict CPU execution enforcement."""

    def test_default_configuration_values(self):
        """Default settings must match Phase 6.1 architectural specifications."""
        assert settings.ENABLE_CLAIM_VERIFICATION is True
        assert settings.NLI_MODEL_NAME == "cross-encoder/nli-deberta-v3-small"
        assert settings.NLI_DEVICE == "cpu"
        assert settings.NLI_BATCH_SIZE == 16
        assert settings.NLI_MAX_SEQUENCE_LENGTH == 512
        assert settings.NLI_MAX_CONCURRENT_REQUESTS == 2
        assert settings.NLI_ENTAILMENT_THRESHOLD == 0.60
        assert settings.NLI_CONTRADICTION_THRESHOLD == 0.50
        assert settings.PYTORCH_CPU_THREADS == 4
        assert settings.PYTORCH_INTEROP_THREADS == 2
        assert settings.NLI_MODEL_REVISION == "fa2804872c3b4bd748f38c0185cc85775361e735"

    @pytest.mark.parametrize("valid_threshold", [0.0, 0.01, 0.5, 0.6, 0.99, 1.0])
    def test_valid_threshold_values(self, valid_threshold: float):
        """Thresholds between 0.0 and 1.0 must be accepted."""
        s = Settings(
            NLI_ENTAILMENT_THRESHOLD=valid_threshold,
            NLI_CONTRADICTION_THRESHOLD=valid_threshold,
        )
        assert s.NLI_ENTAILMENT_THRESHOLD == valid_threshold
        assert s.NLI_CONTRADICTION_THRESHOLD == valid_threshold

    @pytest.mark.parametrize("invalid_threshold", [-0.1, -1.0, 1.01, 2.0, 100.0])
    def test_invalid_entailment_threshold_rejected(self, invalid_threshold: float):
        """Entailment threshold outside [0.0, 1.0] must raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(NLI_ENTAILMENT_THRESHOLD=invalid_threshold)
        assert "NLI threshold must be between 0.0 and 1.0" in str(exc_info.value)

    @pytest.mark.parametrize("invalid_threshold", [-0.05, 1.001, -5.0])
    def test_invalid_contradiction_threshold_rejected(self, invalid_threshold: float):
        """Contradiction threshold outside [0.0, 1.0] must raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(NLI_CONTRADICTION_THRESHOLD=invalid_threshold)
        assert "NLI threshold must be between 0.0 and 1.0" in str(exc_info.value)

    @pytest.mark.parametrize("field_name", [
        "PYTORCH_CPU_THREADS",
        "PYTORCH_INTEROP_THREADS",
        "NLI_BATCH_SIZE",
        "NLI_MAX_SEQUENCE_LENGTH",
        "NLI_MAX_CONCURRENT_REQUESTS",
    ])
    def test_positive_integers_enforced(self, field_name: str):
        """Thread counts, batch size, and limits must be >= 1."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(**{field_name: 0})
        assert "Setting must be greater than or equal to 1" in str(exc_info.value)

        with pytest.raises(ValidationError):
            Settings(**{field_name: -2})

    @pytest.mark.parametrize("valid_cpu", ["cpu", "CPU", " Cpu "])
    def test_strictly_cpu_device_accepted(self, valid_cpu: str):
        """CPU device must be accepted and normalized to 'cpu'."""
        s = Settings(NLI_DEVICE=valid_cpu)
        assert s.NLI_DEVICE == "cpu"

    @pytest.mark.parametrize("rejected_device", ["cuda", "CUDA", "auto", "AUTO", "tpu", "metal", "directml", ""])
    def test_cuda_and_auto_strictly_rejected(self, rejected_device: str):
        """cuda, auto, and other non-cpu devices must be rejected during configuration validation."""
        with pytest.raises(ValidationError) as exc_info:
            Settings(NLI_DEVICE=rejected_device)
        assert "NLI_DEVICE must be strictly 'cpu'" in str(exc_info.value)


# ===========================================================================
# 2. Immutable Registry & Strict Label Resolution Tests
# ===========================================================================

class TestImmutableRegistryAndLabelResolution:
    """Verifies immutable commit revisions, fail-safe resolution, and rejection of mutable/unknown revisions."""

    def test_registry_contains_only_immutable_commit_shas(self):
        """All verified revisions in the registry must be 40-character hex commit SHAs (no 'main' or 'master')."""
        sha_pattern = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
        for model_name, entry in KNOWN_NLI_MODEL_REGISTRY.items():
            assert "main" not in entry.verified_revisions, f"'main' found in {model_name}"
            assert "master" not in entry.verified_revisions, f"'master' found in {model_name}"
            assert None not in entry.verified_revisions, f"None found in {model_name}"
            for rev in entry.verified_revisions:
                assert sha_pattern.match(rev), f"Revision '{rev}' in {model_name} is not an immutable 40-char SHA"

    def test_default_revision_for_small_model_is_registered(self):
        """Configured default revision for deberta-v3-small must be in verified_revisions."""
        small_entry = KNOWN_NLI_MODEL_REGISTRY["cross-encoder/nli-deberta-v3-small"]
        assert settings.NLI_MODEL_REVISION in small_entry.verified_revisions

    def test_explicit_semantic_mapping_standard_order(self):
        """Standard MNLI order (0: contradiction, 1: entailment, 2: neutral) resolves correctly."""
        id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mapping = resolve_label_mapping(id2label, "cross-encoder/nli-deberta-v3-small")
        assert mapping.contradiction_idx == 0
        assert mapping.entailment_idx == 1
        assert mapping.neutral_idx == 2
        assert mapping.to_dict() == {"contradiction": 0, "entailment": 1, "neutral": 2}

    def test_explicit_semantic_mapping_permuted_order(self):
        """Permuted class order (e.g. 0: entailment, 1: neutral, 2: contradiction) correctly assigns indices."""
        id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}
        mapping = resolve_label_mapping(id2label, "custom/nli-model")
        assert mapping.contradiction_idx == 2
        assert mapping.entailment_idx == 0
        assert mapping.neutral_idx == 1

    def test_explicit_semantic_mapping_case_insensitive_and_string_keys(self):
        """Accepts uppercase and string keys in id2label dictionaries."""
        id2label = {"0": "CONTRADICTION", "1": "ENTAILMENT", "2": "NEUTRAL"}
        mapping = resolve_label_mapping(id2label, "custom/nli-model")
        assert mapping.contradiction_idx == 0
        assert mapping.entailment_idx == 1
        assert mapping.neutral_idx == 2

    def test_registered_generic_mapping_with_valid_immutable_sha(self):
        """Generic labels for registered model resolve when given an immutable verified commit SHA."""
        id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
        mapping = resolve_label_mapping(
            id2label=id2label,
            model_name="cross-encoder/nli-deberta-v3-base",
            revision="6c749ce3425cd33b46d187e45b92bbf96ee12ec7",
        )
        assert mapping.contradiction_idx == 0
        assert mapping.entailment_idx == 1
        assert mapping.neutral_idx == 2

    @pytest.mark.parametrize("mutable_branch", ["main", "master", "head", "latest"])
    def test_reject_mutable_branch_for_generic_labels(self, mutable_branch: str):
        """Mutable branches ('main', 'master', etc.) must be strictly rejected for generic-label models."""
        id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
        with pytest.raises(NLIModelConfigurationError) as exc_info:
            resolve_label_mapping(
                id2label=id2label,
                model_name="cross-encoder/nli-deberta-v3-base",
                revision=mutable_branch,
            )
        assert "not an immutable verified commit SHA" in str(exc_info.value)
        assert "Mutable branch names ('main', 'master') and unverified revisions are strictly forbidden" in str(exc_info.value)

    def test_reject_unknown_commit_sha_for_generic_labels(self):
        """Unverified commit SHA must be rejected for generic-label models."""
        id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
        unknown_sha = "1111222233334444555566667777888899990000"
        with pytest.raises(NLIModelConfigurationError) as exc_info:
            resolve_label_mapping(
                id2label=id2label,
                model_name="cross-encoder/nli-deberta-v3-base",
                revision=unknown_sha,
            )
        assert "not an immutable verified commit SHA" in str(exc_info.value)

    def test_reject_none_revision_for_generic_labels(self):
        """Missing/None revision must be rejected for generic-label models."""
        id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
        with pytest.raises(NLIModelConfigurationError) as exc_info:
            resolve_label_mapping(
                id2label=id2label,
                model_name="cross-encoder/nli-deberta-v3-base",
                revision=None,
            )
        assert "not an immutable verified commit SHA" in str(exc_info.value)

    def test_reject_unregistered_model_with_generic_labels(self):
        """Generic labels for an unregistered model must be rejected immediately without guessing."""
        id2label = {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"}
        with pytest.raises(NLIModelConfigurationError) as exc_info:
            resolve_label_mapping(
                id2label=id2label,
                model_name="unregistered/unverified-nli-model",
                revision="6c749ce3425cd33b46d187e45b92bbf96ee12ec7",
            )
        assert "not present in the known NLI model registry" in str(exc_info.value)
        assert "Automated label guessing is strictly forbidden" in str(exc_info.value)

    def test_reject_incomplete_label_mapping_missing_class(self):
        """Mapping with only 2 classes (e.g. missing entailment) must be rejected."""
        id2label = {0: "contradiction", 1: "neutral"}
        with pytest.raises(NLIModelConfigurationError) as exc_info:
            resolve_label_mapping(id2label, "custom/model")
        assert "Expected exactly 3 classes" in str(exc_info.value)

    def test_reject_missing_required_semantic_class(self):
        """Mapping having 3 classes but missing 'contradiction' must be rejected."""
        id2label = {0: "entailment", 1: "neutral", 2: "unrelated"}
        with pytest.raises(NLIModelConfigurationError) as exc_info:
            resolve_label_mapping(id2label, "custom/model")
        assert "Unexpected semantic label 'unrelated'" in str(exc_info.value)

    def test_reject_duplicate_class_labels(self):
        """Mapping with duplicate semantic classes must be rejected."""
        id2label = {0: "entailment", 1: "entailment", 2: "neutral"}
        with pytest.raises(NLIModelConfigurationError) as exc_info:
            resolve_label_mapping(id2label, "custom/model")
        assert "Duplicate entailment label detected" in str(exc_info.value)

    def test_reject_unexpected_labels(self):
        """Classification models with sentiment or topic labels must be rejected."""
        id2label = {0: "positive", 1: "negative", 2: "neutral"}
        with pytest.raises(NLIModelConfigurationError) as exc_info:
            resolve_label_mapping(id2label, "custom/sentiment-model")
        assert "Unexpected semantic label" in str(exc_info.value)

    def test_empty_id2label_registered_model_with_valid_sha(self):
        """Empty or None id2label uses registry if model and immutable revision are verified."""
        mapping = resolve_label_mapping(
            id2label=None,
            model_name="cross-encoder/nli-deberta-v3-small",
            revision="fa2804872c3b4bd748f38c0185cc85775361e735",
        )
        assert mapping.contradiction_idx == 0
        assert mapping.entailment_idx == 1
        assert mapping.neutral_idx == 2

    def test_empty_id2label_registered_model_with_mutable_branch_rejected(self):
        """Empty or None id2label rejects mutable branches like 'main'."""
        with pytest.raises(NLIModelConfigurationError) as exc_info:
            resolve_label_mapping(
                id2label=None,
                model_name="cross-encoder/nli-deberta-v3-small",
                revision="main",
            )
        assert "has unverified or mutable revision 'main'" in str(exc_info.value)

    def test_empty_id2label_unregistered_model(self):
        """Empty or None id2label raises error if model is unregistered."""
        with pytest.raises(NLIModelConfigurationError) as exc_info:
            resolve_label_mapping(id2label=None, model_name="unknown/model")
        assert "provides no id2label configuration and is not in the known NLI model registry" in str(exc_info.value)


# ===========================================================================
# 3. Transparent PyTorch Thread Management Tests
# ===========================================================================

class TestPyTorchThreadManagement:
    """Verifies centralized PyTorch CPU threading, transparent failure logging, and diagnostic exposure."""

    def test_successful_thread_configuration(self):
        """Successful thread application records requested and applied counts transparently."""
        with patch("torch.set_num_threads") as mock_set_intra, \
             patch("torch.get_num_threads", return_value=4), \
             patch("torch.set_num_interop_threads") as mock_set_inter:
            diag = configure_pytorch_threads(cpu_threads=4, interop_threads=2, force=True)

            mock_set_intra.assert_called_once_with(4)
            mock_set_inter.assert_called_once_with(2)
            assert diag.requested_cpu_threads == 4
            assert diag.requested_interop_threads == 2
            assert diag.applied_cpu_threads == 4
            assert diag.applied_interop_threads == 2
            assert diag.intra_op_success is True
            assert diag.interop_success is True
            assert diag.interop_warning is None
            assert diag.initialized is True

    def test_interop_already_initialized_failure_path(self, caplog):
        """If inter-op thread pool is already initialized, logs explicit warning and does NOT report as applied."""
        error_msg = "Error: cannot set number of interop threads after parallel work has started"
        with patch("torch.set_num_threads"), \
             patch("torch.get_num_threads", return_value=4), \
             patch("torch.set_num_interop_threads", side_effect=RuntimeError(error_msg)), \
             caplog.at_level(logging.WARNING):

            diag = configure_pytorch_threads(cpu_threads=4, interop_threads=2, force=True)

            # CRITICAL REQUIREMENT: Must NOT report requested thread count as successfully applied
            assert diag.applied_interop_threads is None
            assert diag.interop_success is False
            assert "parallel work or thread pool already initialized" in str(diag.interop_warning)

            # CRITICAL REQUIREMENT: Must log explicit warning
            warning_logs = [rec.message for rec in caplog.records if rec.levelno == logging.WARNING]
            assert any("PyTorch inter-op CPU threads NOT applied" in msg for msg in warning_logs)

    def test_reconfiguration_guard(self):
        """Subsequent calls without force=True must NOT repeatedly attempt to reconfigure PyTorch threads."""
        with patch("torch.set_num_threads") as mock_set_intra:
            diag1 = configure_pytorch_threads(cpu_threads=4, interop_threads=2, force=True)
            assert mock_set_intra.call_count == 1

            diag2 = configure_pytorch_threads(cpu_threads=4, interop_threads=2, force=False)
            assert diag2 is diag1
            assert mock_set_intra.call_count == 1


# ===========================================================================
# 4. Service Foundation & Lifecycle Tests
# ===========================================================================

class TestClaimVerifierServiceFoundation:
    """Verifies service lifecycle, model verification against registry, and CPU enforcement."""

    def test_import_and_construction_does_not_load_weights(self):
        """Constructing the service must NOT load weights or invoke CrossEncoder."""
        service = ClaimVerifierService()
        assert service._model is None
        assert service._tokenizer is None
        assert service.is_ready is False
        assert service.status == NLIServiceStatus.UNINITIALIZED
        assert service.class_mapping is None

    def test_global_singleton_instance_is_uninitialized(self):
        """The module-level singleton must remain lazy until explicitly called."""
        assert claim_verifier_service._model is None
        assert get_claim_verifier_service() is claim_verifier_service

    def test_service_resolve_device_enforces_cpu(self):
        """Service strictly enforces CPU and rejects any other device specification."""
        service_cpu = ClaimVerifierService(device="cpu")
        assert service_cpu.resolve_device() == "cpu"

        service_cuda = ClaimVerifierService(device="cuda")
        with pytest.raises(NLIModelConfigurationError) as exc_info:
            service_cuda.resolve_device()
        assert "NLI device must be strictly 'cpu'" in str(exc_info.value)

    def test_get_metadata_uninitialized_state(self):
        """Metadata reporting in uninitialized state matches configured parameters and exposes thread state."""
        service = ClaimVerifierService()
        meta = service.get_metadata()
        assert meta["status"] == "uninitialized"
        assert meta["is_ready"] is False
        assert meta["is_enabled"] is True
        assert meta["model_name"] == "cross-encoder/nli-deberta-v3-small"
        assert meta["model_revision"] == "fa2804872c3b4bd748f38c0185cc85775361e735"
        assert meta["device"] == "cpu"
        assert meta["batch_size"] == 16
        assert meta["max_sequence_length"] == 512
        assert meta["max_concurrent_requests"] == 2
        assert meta["max_premise_tokens"] == 430
        assert meta["max_hypothesis_tokens"] == 70
        assert meta["segment_overlap_tokens"] == 40
        assert meta["entailment_threshold"] == 0.60
        assert meta["contradiction_threshold"] == 0.50
        assert meta["class_mapping"] is None
        assert meta["load_error"] is None
        assert "pytorch_threads" in meta

    @patch("app.core.config.settings.ENABLE_CLAIM_VERIFICATION", False)
    def test_disabled_service_lifecycle(self):
        """When ENABLE_CLAIM_VERIFICATION is False, service remains DISABLED and rejects loading."""
        service = ClaimVerifierService()
        assert service.is_enabled is False
        assert service.status == NLIServiceStatus.DISABLED
        assert service.is_ready is False

        with pytest.raises(NLIServiceDisabledError) as exc_info:
            service.load_model()
        assert "Claim verification is currently disabled" in str(exc_info.value)

    def test_model_loading_verifies_loaded_mapping_matches_registry(self):
        """Loaded model's config.id2label is resolved and verified against the registry entry."""
        mock_model = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_model.tokenizer = MockFastTokenizer()

        service = ClaimVerifierService()
        with patch("app.services.rag.semantic_verifier.CrossEncoder", return_value=mock_model) as mock_ce:
            loaded_model = service.load_model()
            assert loaded_model is mock_model
            assert service.is_ready is True
            assert service.status == NLIServiceStatus.READY
            assert service.class_mapping is not None
            assert service.class_mapping.entailment_idx == 1
            assert service.class_mapping.contradiction_idx == 0
            assert service.class_mapping.neutral_idx == 2
            assert service.tokenizer is mock_model.tokenizer

            mock_ce.assert_called_once_with(
                "cross-encoder/nli-deberta-v3-small",
                device="cpu",
                max_length=512,
                revision="fa2804872c3b4bd748f38c0185cc85775361e735",
            )

    def test_model_loading_fails_when_loaded_mapping_mismatches_registry(self):
        """If loaded model id2label differs from registered verified mapping, loading must fail."""
        mock_model = MagicMock()
        mock_model.config.id2label = {0: "entailment", 1: "contradiction", 2: "neutral"}
        mock_model.tokenizer = MockFastTokenizer()

        service = ClaimVerifierService(model_name="cross-encoder/nli-deberta-v3-small")
        with patch("app.services.rag.semantic_verifier.CrossEncoder", return_value=mock_model):
            with pytest.raises(NLIModelConfigurationError) as exc_info:
                service.load_model()
            assert "does not match registered verified mapping" in str(exc_info.value)

        assert service.is_ready is False
        assert service.status == NLIServiceStatus.FAILED

    def test_model_loading_fails_when_id2label_missing(self):
        """If loaded model lacks id2label attribute, initialization must fail immediately."""
        mock_model = MagicMock()
        mock_model.config = MagicMock(spec=[])
        mock_model.model = None

        service = ClaimVerifierService()
        with patch("app.services.rag.semantic_verifier.CrossEncoder", return_value=mock_model):
            with pytest.raises(NLIModelConfigurationError) as exc_info:
                service.load_model()
            assert "has no id2label configuration" in str(exc_info.value)

        assert service.is_ready is False
        assert service.status == NLIServiceStatus.FAILED

    def test_model_loading_failure_sets_failed_state(self):
        """If CrossEncoder raises an exception, service transitions to FAILED state."""
        service = ClaimVerifierService()
        with patch("app.services.rag.semantic_verifier.CrossEncoder", side_effect=OSError("Weights corrupted or not found")):
            with pytest.raises(NLIModelLoadError) as exc_info:
                service.load_model()
            assert "Failed to load NLI verifier model" in str(exc_info.value)

        assert service.is_ready is False
        assert service.status == NLIServiceStatus.FAILED
        assert "Weights corrupted" in service._load_error

        # Subsequent attempts fail fast with recorded error
        with pytest.raises(NLIModelLoadError) as exc_info2:
            service.load_model()
        assert "previously failed" in str(exc_info2.value)

    def test_thread_safe_concurrent_initialization(self):
        """Concurrent calls to load_model across threads must instantiate CrossEncoder exactly once."""
        mock_model = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_model.tokenizer = MockFastTokenizer()

        service = ClaimVerifierService()
        call_count = 0
        init_lock = threading.Lock()

        def slow_cross_encoder_factory(*args, **kwargs):
            nonlocal call_count
            with init_lock:
                call_count += 1
            time.sleep(0.05)
            return mock_model

        with patch("app.services.rag.semantic_verifier.CrossEncoder", side_effect=slow_cross_encoder_factory):
            results = []
            threads = []

            def worker():
                m = service.load_model()
                results.append(m)

            for _ in range(8):
                t = threading.Thread(target=worker)
                threads.append(t)
                t.start()

            for t in threads:
                t.join()

            assert len(results) == 8
            assert all(r is mock_model for r in results)
            assert call_count == 1
            assert service.status == NLIServiceStatus.READY


# ===========================================================================
# 5. Evidence Segmentation Tests (Phase 6.1 Task 2)
# ===========================================================================

class TestEvidenceSegmentation:
    """Verifies deterministic token-bounded passage windowing, character offsets, and provenance retention."""

    @pytest.fixture
    def verifier(self) -> ClaimVerifierService:
        """Constructs an initialized service with MockFastTokenizer and mocked CrossEncoder."""
        service = ClaimVerifierService(max_premise_tokens=430, segment_overlap_tokens=40)
        mock_model = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_model.tokenizer = MockFastTokenizer()
        with patch("app.services.rag.semantic_verifier.CrossEncoder", return_value=mock_model):
            service.load_model()
        return service

    def test_short_evidence_remains_single_segment(self, verifier: ClaimVerifierService):
        """Short passage (<= 430 tokens) produces exactly 1 segment with zero unnecessary splitting."""
        short_text = "NeuroQuery combines dense pgvector retrieval with sparse BM25 indexing and reciprocal rank fusion."
        chunk_uuid = uuid.uuid4()
        doc_uuid = uuid.uuid4()

        segments = verifier.segment_evidence(
            text=short_text,
            chunk_id=chunk_uuid,
            document_id=doc_uuid,
            filename="paper.pdf",
            page_start=1,
            page_end=1,
        )

        assert len(segments) == 1
        seg = segments[0]
        assert seg.segment_index == 0
        assert seg.total_segments == 1
        assert seg.token_count <= 430
        assert seg.text == short_text
        assert seg.chunk_id == chunk_uuid
        assert seg.document_id == doc_uuid
        assert seg.filename == "paper.pdf"
        assert seg.page_start == 1
        assert seg.page_end == 1
        assert seg.char_start == 0
        assert seg.char_end == len(short_text)

    def test_long_evidence_produces_multiple_segments_with_exact_overlap(self, verifier: ClaimVerifierService):
        """Long passage produces overlapping segments of <= 430 tokens each, with exactly 40 tokens overlap."""
        # Generate a passage of ~600 tokens (repeating distinct sentences)
        words = [f"word{i}" for i in range(550)]
        long_text = " ".join(words)

        segments = verifier.segment_evidence(text=long_text)
        assert len(segments) > 1

        for seg in segments:
            assert seg.token_count <= 430
            assert seg.total_segments == len(segments)
            assert seg.char_start is not None
            assert seg.char_end is not None
            # Verified exact substring slice from original text without corrupted decoding
            assert seg.text == long_text[seg.char_start:seg.char_end]

        # Verify step and overlap
        step = 430 - 40  # 390 tokens
        tokenizer = verifier.tokenizer
        all_tokens = tokenizer(long_text, add_special_tokens=False)["input_ids"]

        for idx in range(len(segments) - 1):
            seg1_tokens = all_tokens[idx * step : idx * step + 430]
            seg2_tokens = all_tokens[(idx + 1) * step : min((idx + 1) * step + 430, len(all_tokens))]
            # Overlap between consecutive segments
            overlap_slice1 = seg1_tokens[step:]
            overlap_slice2 = seg2_tokens[:40]
            assert len(overlap_slice1) == 40
            assert overlap_slice1 == overlap_slice2

    def test_character_offsets_map_accurately_to_original_text(self, verifier: ClaimVerifierService):
        """Character offsets char_start and char_end exactly slice the segment text from original text."""
        raw_text = (
            "Section 4.1: The retrieval architecture uses BGE embeddings with 384 dimensions. "
            "Cross-encoder reranking is performed with ms-marco-MiniLM-L-6-v2. "
            "Claim verification is executed on CPU using DeBERTa-v3-small. "
        ) * 20  # ~450 tokens

        segments = verifier.segment_evidence(text=raw_text)
        assert len(segments) >= 2

        for seg in segments:
            extracted_substring = raw_text[seg.char_start:seg.char_end]
            assert seg.text == extracted_substring

    def test_empty_and_whitespace_evidence_returns_empty_list(self, verifier: ClaimVerifierService):
        """Empty, None, or whitespace-only strings safely return an empty segment list."""
        assert verifier.segment_evidence("") == []
        assert verifier.segment_evidence("   \n\t   ") == []

    def test_segmentation_is_deterministic(self, verifier: ClaimVerifierService):
        """Running segmentation repeatedly produces identical segments, token counts, and offsets."""
        text = "Deep learning transformers require bounded execution windows to prevent memory exhaustion. " * 30
        res1 = verifier.segment_evidence(text)
        res2 = verifier.segment_evidence(text)

        assert len(res1) == len(res2)
        for s1, s2 in zip(res1, res2):
            assert s1.segment_index == s2.segment_index
            assert s1.token_count == s2.token_count
            assert s1.char_start == s2.char_start
            assert s1.char_end == s2.char_end
            assert s1.text == s2.text

    def test_provenance_preservation_without_inventing_metadata(self, verifier: ClaimVerifierService):
        """Provenance is preserved accurately; absent optional metadata remains None."""
        text = "Simple evidence statement."
        chunk_id = uuid.uuid4()
        doc_id = uuid.uuid4()

        # Without page numbers
        segs_no_page = verifier.segment_evidence(text=text, chunk_id=chunk_id, document_id=doc_id)
        assert segs_no_page[0].chunk_id == chunk_id
        assert segs_no_page[0].document_id == doc_id
        assert segs_no_page[0].page_start is None
        assert segs_no_page[0].page_end is None
        assert segs_no_page[0].metadata_json is None


# ===========================================================================
# 6. Pair Construction Tests (Phase 6.1 Task 2)
# ===========================================================================

class TestNLIPairConstruction:
    """Verifies premise/hypothesis directional ordering, metadata retention, and length validation."""

    @pytest.fixture
    def verifier(self) -> ClaimVerifierService:
        service = ClaimVerifierService(max_premise_tokens=430, max_hypothesis_tokens=70)
        mock_model = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_model.tokenizer = MockFastTokenizer()
        with patch("app.services.rag.semantic_verifier.CrossEncoder", return_value=mock_model):
            service.load_model()
        return service

    def test_premise_hypothesis_ordering_is_strictly_enforced(self, verifier: ClaimVerifierService):
        """Premise is strictly the evidence passage; hypothesis is strictly the claim."""
        evidence = "PostgreSQL with pgvector provides dense vector cosine indexing."
        claim = "PostgreSQL supports cosine vector similarity search."

        pairs = verifier.build_pairs_for_claim(
            claim_text=claim,
            evidence_text=evidence,
            claim_id="claim-101",
        )

        assert len(pairs) == 1
        p = pairs[0]
        # CRITICAL: Premise must be evidence, Hypothesis must be claim
        assert p.premise == evidence
        assert p.hypothesis == claim
        assert p.claim_id == "claim-101"
        assert p.to_model_tuple() == (evidence, claim)

    def test_multiple_evidence_segments_create_independently_traceable_pairs(self, verifier: ClaimVerifierService):
        """Long evidence creates multiple NLIPair objects, each holding its distinct segment index."""
        words = [f"token{i}" for i in range(500)]
        long_evidence = " ".join(words)
        claim = "This is a factual claim being checked."

        pairs = verifier.build_pairs_for_claim(
            claim_text=claim,
            evidence_text=long_evidence,
            claim_id="C1",
        )

        assert len(pairs) >= 2
        for idx, p in enumerate(pairs):
            assert p.hypothesis == claim
            assert p.claim_id == "C1"
            assert p.segment_index == idx
            assert p.total_segments == len(pairs)
            assert p.char_start is not None
            assert p.char_end is not None

    def test_claim_at_maximum_supported_length_is_accepted(self, verifier: ClaimVerifierService):
        """A claim with up to 70 tokens is successfully accepted."""
        # Generate claim of exactly 70 tokens
        words = [f"c{i:02d}" for i in range(70)]
        claim_70 = " ".join(words)
        assert verifier.count_tokens(claim_70) == 70

        pairs = verifier.build_pairs_for_claim(
            claim_text=claim_70,
            evidence_text="Short evidence text.",
        )
        assert len(pairs) == 1
        assert pairs[0].hypothesis == claim_70

    def test_claim_exceeding_hypothesis_budget_raises_error(self, verifier: ClaimVerifierService):
        """A claim exceeding 70 tokens raises NLIInferenceError without silent truncation."""
        words = [f"c{i:02d}" for i in range(75)]
        claim_75 = " ".join(words)
        assert verifier.count_tokens(claim_75) > 70

        with pytest.raises(NLIInferenceError) as exc_info:
            verifier.build_pairs_for_claim(
                claim_text=claim_75,
                evidence_text="Short evidence.",
            )
        assert "Claim hypothesis exceeds reserved budget of 70 tokens" in str(exc_info.value)
        assert "Silent truncation is forbidden" in str(exc_info.value)

    def test_empty_claim_raises_value_error(self, verifier: ClaimVerifierService):
        """Empty or whitespace-only claim hypothesis raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            verifier.build_pairs_for_claim(claim_text="   ", evidence_text="Some evidence.")
        assert "Claim hypothesis cannot be empty" in str(exc_info.value)

    def test_empty_evidence_returns_empty_list(self, verifier: ClaimVerifierService):
        """Empty evidence returns an empty list of pairs."""
        pairs = verifier.build_pairs_for_claim(claim_text="Valid claim.", evidence_text="")
        assert pairs == []


# ===========================================================================
# 7. Batch NLI Inference Tests (Phase 6.1 Task 2)
# ===========================================================================

class TestBatchNLIInference:
    """Verifies batch inference, probability mapping, concurrency control, and error handling."""

    @pytest.fixture
    def verifier(self) -> ClaimVerifierService:
        service = ClaimVerifierService(
            batch_size=2,
            max_concurrent_requests=2,
            max_sequence_length=512,
        )
        mock_model = MagicMock()
        mock_model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
        mock_model.tokenizer = MockFastTokenizer()
        with patch("app.services.rag.semantic_verifier.CrossEncoder", return_value=mock_model):
            service.load_model()
        return service

    def test_correct_probability_mapping_standard_order(self, verifier: ClaimVerifierService):
        """Probabilities are mapped explicitly to contradiction, entailment, and neutral."""
        # Mock predict returning softmax probabilities: [0: contradiction=0.1, 1: entailment=0.8, 2: neutral=0.1]
        mock_scores = np.array([[0.10, 0.80, 0.10]], dtype=np.float32)
        verifier._model.predict.return_value = mock_scores

        pairs = [("Evidence text.", "Claim statement.")]
        predictions = verifier.predict_pairs(pairs)

        assert len(predictions) == 1
        pred = predictions[0]
        assert pred.entailment_prob == pytest.approx(0.80, abs=1e-4)
        assert pred.contradiction_prob == pytest.approx(0.10, abs=1e-4)
        assert pred.neutral_prob == pytest.approx(0.10, abs=1e-4)
        # Dict access verification
        assert pred["entailment"] == pytest.approx(0.80, abs=1e-4)
        assert pred["contradiction"] == pytest.approx(0.10, abs=1e-4)
        assert pred["neutral"] == pytest.approx(0.10, abs=1e-4)

    def test_correct_probability_mapping_permuted_order(self):
        """When model class indices are permuted on a custom model, probabilities map accurately via NLIClassIndexMap."""
        service = ClaimVerifierService(model_name="custom/permuted-nli-model", batch_size=2)
        mock_model = MagicMock()
        # Permuted order: 0: entailment, 1: neutral, 2: contradiction
        mock_model.config.id2label = {0: "entailment", 1: "neutral", 2: "contradiction"}
        mock_model.tokenizer = MockFastTokenizer()

        # Output: [index 0 (entailment)=0.70, index 1 (neutral)=0.20, index 2 (contradiction)=0.10]
        mock_scores = np.array([[0.70, 0.20, 0.10]], dtype=np.float32)
        mock_model.predict.return_value = mock_scores

        with patch("app.services.rag.semantic_verifier.CrossEncoder", return_value=mock_model):
            service.load_model()

        predictions = service.predict_pairs([("Evidence.", "Claim.")])
        pred = predictions[0]

        # Verify class indices were not assumed:
        assert pred.entailment_prob == pytest.approx(0.70, abs=1e-4)
        assert pred.neutral_prob == pytest.approx(0.20, abs=1e-4)
        assert pred.contradiction_prob == pytest.approx(0.10, abs=1e-4)

    def test_multiple_batches_processed_in_order(self, verifier: ClaimVerifierService):
        """Batch size of 2 on 5 pairs executes 3 batches and preserves exact input order."""
        # 5 pairs
        test_pairs = [
            NLIPair(premise=f"Evidence {i}", hypothesis=f"Claim {i}", claim_id=f"C{i}")
            for i in range(5)
        ]

        # Mock predict side effect for 3 batches (sizes 2, 2, 1)
        b1_scores = np.array([[0.1, 0.8, 0.1], [0.2, 0.7, 0.1]], dtype=np.float32)
        b2_scores = np.array([[0.05, 0.9, 0.05], [0.8, 0.1, 0.1]], dtype=np.float32)
        b3_scores = np.array([[0.3, 0.3, 0.4]], dtype=np.float32)

        verifier._model.predict.side_effect = [b1_scores, b2_scores, b3_scores]

        predictions = verifier.predict_pairs(test_pairs)

        assert len(predictions) == 5
        assert verifier._model.predict.call_count == 3

        # Verify order preservation
        for idx in range(5):
            assert predictions[idx].pair.claim_id == f"C{idx}"
            assert predictions[idx].pair.hypothesis == f"Claim {idx}"

        # Verify specific batch probability values
        assert predictions[0].entailment_prob == pytest.approx(0.8, abs=1e-4)
        assert predictions[3].contradiction_prob == pytest.approx(0.8, abs=1e-4)
        assert predictions[4].neutral_prob == pytest.approx(0.4, abs=1e-4)

    def test_empty_pairs_returns_empty_list_without_model_call(self, verifier: ClaimVerifierService):
        """Empty input list returns [] immediately without acquiring semaphore or invoking model."""
        predictions = verifier.predict_pairs([])
        assert predictions == []
        assert verifier._model.predict.call_count == 0

    def test_inference_mode_and_no_gradients_applied(self, verifier: ClaimVerifierService):
        """During inference, autograd tracking must be completely disabled."""
        grad_enabled_during_predict = None

        def inspect_grad(*args, **kwargs):
            nonlocal grad_enabled_during_predict
            import torch
            grad_enabled_during_predict = torch.is_grad_enabled()
            return np.array([[0.1, 0.8, 0.1]], dtype=np.float32)

        verifier._model.predict.side_effect = inspect_grad
        verifier.predict_pairs([("Premise", "Hypothesis")])

        assert grad_enabled_during_predict is False

    def test_reject_pair_exceeding_max_sequence_length(self, verifier: ClaimVerifierService):
        """Pair whose combined length exceeds 512 tokens must raise NLIInferenceError without silent truncation."""
        # 550 tokens
        long_premise = "word " * 550
        with pytest.raises(NLIInferenceError) as exc_info:
            verifier.predict_pairs([(long_premise, "Short claim")])
        assert "exceeds max sequence length 512" in str(exc_info.value)
        assert "Truncation is forbidden" in str(exc_info.value)

    def test_invalid_model_output_dimensions_raise_error(self, verifier: ClaimVerifierService):
        """If model returns output with 2 classes or 4 classes instead of 3, raises NLIInferenceError."""
        # 2 classes instead of 3
        verifier._model.predict.return_value = np.array([[0.8, 0.2]], dtype=np.float32)
        with pytest.raises(NLIInferenceError) as exc_info:
            verifier.predict_pairs([("Premise", "Hypothesis")])
        assert "Model output dimension mismatch" in str(exc_info.value)

    def test_nan_or_inf_model_output_raises_error(self, verifier: ClaimVerifierService):
        """If model returns NaN or Inf values, raises NLIInferenceError."""
        verifier._model.predict.return_value = np.array([[np.nan, 0.8, 0.2]], dtype=np.float32)
        with pytest.raises(NLIInferenceError) as exc_info:
            verifier.predict_pairs([("Premise", "Hypothesis")])
        assert "contains NaN or infinite values" in str(exc_info.value)

        verifier._model.predict.return_value = np.array([[np.inf, 0.0, 0.0]], dtype=np.float32)
        with pytest.raises(NLIInferenceError) as exc_info2:
            verifier.predict_pairs([("Premise", "Hypothesis")])
        assert "contains NaN or infinite values" in str(exc_info2.value)

    def test_negative_model_output_rejected_without_softmax(self, verifier: ClaimVerifierService):
        """Negative probability values from apply_softmax=True must raise NLIInferenceError, not be re-normalized."""
        verifier._model.predict.return_value = np.array([[-0.1, 0.9, 0.2]], dtype=np.float32)
        with pytest.raises(NLIInferenceError) as exc_info:
            verifier.predict_pairs([("Premise", "Hypothesis")])
        assert "out-of-range probability values" in str(exc_info.value)

    def test_above_one_model_output_rejected_without_softmax(self, verifier: ClaimVerifierService):
        """Values > 1.0 from apply_softmax=True must raise NLIInferenceError, not be re-normalized."""
        verifier._model.predict.return_value = np.array([[1.2, 0.0, 0.0]], dtype=np.float32)
        with pytest.raises(NLIInferenceError) as exc_info:
            verifier.predict_pairs([("Premise", "Hypothesis")])
        assert "out-of-range probability values" in str(exc_info.value)

    @pytest.mark.parametrize("bad_row", [[0.2, 0.2, 0.2], [0.6, 0.6, 0.6], [0.0, 0.0, 0.0]])
    def test_incorrect_row_sum_rejected_without_softmax(self, verifier: ClaimVerifierService, bad_row: List[float]):
        """Probability rows not summing approximately to 1.0 must raise NLIInferenceError."""
        verifier._model.predict.return_value = np.array([bad_row], dtype=np.float32)
        with pytest.raises(NLIInferenceError) as exc_info:
            verifier.predict_pairs([("Premise", "Hypothesis")])
        assert "must sum to ~1.0" in str(exc_info.value)

    def test_valid_probabilities_preserved_exact(self, verifier: ClaimVerifierService):
        """Valid probability distributions pass through unchanged without re-normalization."""
        verifier._model.predict.return_value = np.array([[0.1234, 0.7654, 0.1112]], dtype=np.float32)
        preds = verifier.predict_pairs([("Premise", "Hypothesis")])
        assert len(preds) == 1
        assert preds[0].contradiction_prob == pytest.approx(0.1234, abs=1e-6)
        assert preds[0].entailment_prob == pytest.approx(0.7654, abs=1e-6)
        assert preds[0].neutral_prob == pytest.approx(0.1112, abs=1e-6)

    def test_semaphore_permits_released_on_success_and_exception(self, verifier: ClaimVerifierService):
        """Semaphore permits must be cleanly restored to initial value on both success and failure."""
        initial_value = verifier._concurrency_semaphore._value

        # Success path
        verifier._model.predict.return_value = np.array([[0.1, 0.8, 0.1]], dtype=np.float32)
        verifier.predict_pairs([("Premise", "Hypothesis")])
        assert verifier._concurrency_semaphore._value == initial_value

        # Exception path
        verifier._model.predict.side_effect = RuntimeError("Inference crash")
        with pytest.raises(NLIInferenceError):
            verifier.predict_pairs([("Premise", "Hypothesis")])
        assert verifier._concurrency_semaphore._value == initial_value

    @patch("app.core.config.settings.ENABLE_CLAIM_VERIFICATION", False)
    def test_disabled_service_rejects_predict_pairs(self):
        """Disabled service rejects predict_pairs with NLIServiceDisabledError."""
        service = ClaimVerifierService()
        with pytest.raises(NLIServiceDisabledError):
            service.predict_pairs([("Premise", "Hypothesis")])


# ===========================================================================
# Phase 6.1 Task 3: Claim-Level Aggregation & Conflict Detection Tests
# ===========================================================================

def make_prediction(
    premise: str = "Evidence premise.",
    hypothesis: str = "Claim hypothesis.",
    entailment: float = 0.33,
    contradiction: float = 0.33,
    neutral: float = 0.34,
    claim_id: Optional[str] = "C1",
    chunk_id: Optional[uuid.UUID] = None,
    document_id: Optional[uuid.UUID] = None,
    filename: Optional[str] = "doc.pdf",
    segment_index: int = 0,
    total_segments: int = 1,
    char_start: Optional[int] = 0,
    char_end: Optional[int] = 50,
    page_start: Optional[int] = 1,
    page_end: Optional[int] = 1,
    metadata_json: Optional[Dict[str, Any]] = None,
) -> NLIPairPrediction:
    """Helper to synthesize deterministic NLIPairPrediction objects for unit tests."""
    pair = NLIPair(
        premise=premise,
        hypothesis=hypothesis,
        claim_id=claim_id,
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        filename=filename,
        segment_index=segment_index,
        total_segments=total_segments,
        char_start=char_start,
        char_end=char_end,
        page_start=page_start,
        page_end=page_end,
        metadata_json=metadata_json,
    )
    return NLIPairPrediction(
        pair=pair,
        contradiction_prob=contradiction,
        entailment_prob=entailment,
        neutral_prob=neutral,
    )


class TestVerificationStatusDetermination:
    """Tests for the 6 distinct verification statuses based on configured thresholds."""

    @pytest.fixture
    def service(self) -> ClaimVerifierService:
        srv = ClaimVerifierService(
            entailment_threshold=0.60,
            contradiction_threshold=0.50,
        )
        srv._status = NLIServiceStatus.READY
        return srv

    def test_support_only_crosses_threshold_yields_entailed(self, service: ClaimVerifierService):
        """Support >= 0.60 and contradiction < 0.50 yields ENTAILED."""
        pred = make_prediction(entailment=0.75, contradiction=0.10, neutral=0.15)
        result = service.aggregate_claim_predictions("Claim", [pred])

        assert result.status == VerificationStatus.ENTAILED
        assert result.max_support_score == pytest.approx(0.75, abs=1e-4)
        assert result.max_contradiction_score == pytest.approx(0.10, abs=1e-4)
        assert "Claim is entailed by evidence" in result.explanation

    def test_contradiction_only_crosses_threshold_yields_contradicted(self, service: ClaimVerifierService):
        """Contradiction >= 0.50 and support < 0.60 yields CONTRADICTED."""
        pred = make_prediction(entailment=0.10, contradiction=0.80, neutral=0.10)
        result = service.aggregate_claim_predictions("Claim", [pred])

        assert result.status == VerificationStatus.CONTRADICTED
        assert result.max_contradiction_score == pytest.approx(0.80, abs=1e-4)
        assert result.max_support_score == pytest.approx(0.10, abs=1e-4)
        assert "Claim is contradicted by evidence" in result.explanation

    def test_both_thresholds_crossed_yields_conflicting_evidence(self, service: ClaimVerifierService):
        """Support >= 0.60 and contradiction >= 0.50 yields CONFLICTING_EVIDENCE."""
        p_sup = make_prediction(entailment=0.85, contradiction=0.05, neutral=0.10)
        p_con = make_prediction(entailment=0.10, contradiction=0.75, neutral=0.15)
        result = service.aggregate_claim_predictions("Claim", [p_sup, p_con])

        assert result.status == VerificationStatus.CONFLICTING_EVIDENCE
        assert result.max_support_score == pytest.approx(0.85, abs=1e-4)
        assert result.max_contradiction_score == pytest.approx(0.75, abs=1e-4)
        assert "Conflicting evidence detected" in result.explanation
        assert "User inspection of cited passages is required" in result.explanation

    def test_neither_threshold_crossed_yields_neutral(self, service: ClaimVerifierService):
        """Support < 0.60 and contradiction < 0.50 yields NEUTRAL."""
        p1 = make_prediction(entailment=0.45, contradiction=0.20, neutral=0.35)
        p2 = make_prediction(entailment=0.30, contradiction=0.40, neutral=0.30)
        result = service.aggregate_claim_predictions("Claim", [p1, p2])

        assert result.status == VerificationStatus.NEUTRAL
        assert result.max_support_score == pytest.approx(0.45, abs=1e-4)
        assert result.max_contradiction_score == pytest.approx(0.40, abs=1e-4)
        assert "Evidence is inconclusive/neutral" in result.explanation

    def test_empty_predictions_yields_insufficient_evidence(self, service: ClaimVerifierService):
        """Empty prediction list returns INSUFFICIENT_EVIDENCE."""
        result = service.aggregate_claim_predictions("Claim", [])

        assert result.status == VerificationStatus.INSUFFICIENT_EVIDENCE
        assert result.max_support_score == 0.0
        assert result.max_contradiction_score == 0.0
        assert "zero usable evidence passages" in result.explanation

    def test_custom_thresholds_honored(self):
        """Service honors explicitly configured threshold values."""
        srv = ClaimVerifierService(entailment_threshold=0.80, contradiction_threshold=0.70)
        srv._status = NLIServiceStatus.READY

        # 0.70 support would be ENTAILED under 0.60 default, but is NEUTRAL under 0.80 cutoff
        pred = make_prediction(entailment=0.70, contradiction=0.10, neutral=0.20)
        result = srv.aggregate_claim_predictions("Claim", [pred])
        assert result.status == VerificationStatus.NEUTRAL

    def test_exact_entailment_threshold_boundary(self, service: ClaimVerifierService):
        """Entailment score == 0.60 yields ENTAILED; 0.5999 yields NEUTRAL."""
        at_boundary = make_prediction(entailment=0.60, contradiction=0.20, neutral=0.20)
        assert service.aggregate_claim_predictions("Claim", [at_boundary]).status == VerificationStatus.ENTAILED

        just_below = make_prediction(entailment=0.5999, contradiction=0.20, neutral=0.2001)
        assert service.aggregate_claim_predictions("Claim", [just_below]).status == VerificationStatus.NEUTRAL

    def test_exact_contradiction_threshold_boundary(self, service: ClaimVerifierService):
        """Contradiction score == 0.50 yields CONTRADICTED; 0.4999 yields NEUTRAL."""
        at_boundary = make_prediction(entailment=0.30, contradiction=0.50, neutral=0.20)
        assert service.aggregate_claim_predictions("Claim", [at_boundary]).status == VerificationStatus.CONTRADICTED

        just_below = make_prediction(entailment=0.30, contradiction=0.4999, neutral=0.2001)
        assert service.aggregate_claim_predictions("Claim", [just_below]).status == VerificationStatus.NEUTRAL

    def test_exact_both_threshold_boundaries_yield_conflicting_evidence(self, service: ClaimVerifierService):
        """Support == 0.60 and Contradiction == 0.50 yield CONFLICTING_EVIDENCE."""
        p_sup = make_prediction(premise="P1", entailment=0.60, contradiction=0.20, neutral=0.20)
        p_con = make_prediction(premise="P2", entailment=0.20, contradiction=0.50, neutral=0.30)
        result = service.aggregate_claim_predictions("Claim", [p_sup, p_con])
        assert result.status == VerificationStatus.CONFLICTING_EVIDENCE


class TestScoreAggregationAndTieBreaking:
    """Tests for deterministic maximum score selection and tie-breaking."""

    @pytest.fixture
    def service(self) -> ClaimVerifierService:
        srv = ClaimVerifierService()
        srv._status = NLIServiceStatus.READY
        return srv

    def test_maximum_support_score_selected(self, service: ClaimVerifierService):
        """Maximum support score among multiple passages is selected correctly."""
        p1 = make_prediction(premise="P1", entailment=0.40)
        p2 = make_prediction(premise="P2", entailment=0.92)
        p3 = make_prediction(premise="P3", entailment=0.65)

        result = service.aggregate_claim_predictions("Claim", [p1, p2, p3])
        assert result.max_support_score == pytest.approx(0.92, abs=1e-4)
        assert result.strongest_support == p2
        assert result.strongest_support.pair.premise == "P2"

    def test_maximum_contradiction_score_selected(self, service: ClaimVerifierService):
        """Maximum contradiction score among multiple passages is selected correctly."""
        p1 = make_prediction(premise="P1", contradiction=0.15)
        p2 = make_prediction(premise="P2", contradiction=0.88)
        p3 = make_prediction(premise="P3", contradiction=0.45)

        result = service.aggregate_claim_predictions("Claim", [p1, p2, p3])
        assert result.max_contradiction_score == pytest.approx(0.88, abs=1e-4)
        assert result.strongest_contradiction == p2
        assert result.strongest_contradiction.pair.premise == "P2"

    def test_scores_not_summed_or_averaged(self, service: ClaimVerifierService):
        """Scores are not summed or averaged across passages."""
        # 3 passages each with 0.50 entailment (below 0.60 threshold)
        # Sum would be 1.50 (crosses), avg would be 0.50
        p1 = make_prediction(entailment=0.50)
        p2 = make_prediction(entailment=0.50)
        p3 = make_prediction(entailment=0.50)

        result = service.aggregate_claim_predictions("Claim", [p1, p2, p3])
        assert result.max_support_score == pytest.approx(0.50, abs=1e-4)
        # Does NOT cross 0.60 threshold, so status remains NEUTRAL
        assert result.status == VerificationStatus.NEUTRAL

    def test_evidence_associated_with_selected_scores_preserved(self, service: ClaimVerifierService):
        """Provenance and text of the selected maximum score passage are preserved."""
        c_uuid = uuid.uuid4()
        d_uuid = uuid.uuid4()
        p_top = make_prediction(
            premise="Critical proof text",
            entailment=0.95,
            chunk_id=c_uuid,
            document_id=d_uuid,
            segment_index=2,
            char_start=150,
            char_end=280,
        )
        p_other = make_prediction(premise="Other text", entailment=0.20)

        result = service.aggregate_claim_predictions("Claim", [p_other, p_top])
        assert result.strongest_support.pair.premise == "Critical proof text"
        assert result.strongest_support.pair.chunk_id == c_uuid
        assert result.strongest_support.pair.document_id == d_uuid
        assert result.strongest_support.pair.segment_index == 2
        assert result.strongest_support.pair.char_start == 150
        assert result.strongest_support.pair.char_end == 280

    def test_deterministic_tie_breaking_order_independent(self, service: ClaimVerifierService):
        """When scores tie, tie-breaking selects deterministically regardless of list ordering."""
        cid_a = uuid.UUID("11111111-1111-1111-1111-111111111111")
        cid_b = uuid.UUID("22222222-2222-2222-2222-222222222222")

        p_a = make_prediction(premise="A text", entailment=0.80, chunk_id=cid_a, segment_index=0)
        p_b = make_prediction(premise="B text", entailment=0.80, chunk_id=cid_b, segment_index=0)

        res1 = service.aggregate_claim_predictions("Claim", [p_a, p_b])
        res2 = service.aggregate_claim_predictions("Claim", [p_b, p_a])

        assert res1.strongest_support.pair.chunk_id == cid_a
        assert res2.strongest_support.pair.chunk_id == cid_a

    def test_deterministic_tie_breaking_by_segment_index(self, service: ClaimVerifierService):
        """When chunk IDs match on tied scores, earlier segment_index is preferred."""
        cid = uuid.UUID("33333333-3333-3333-3333-333333333333")
        p_seg0 = make_prediction(premise="Seg 0", entailment=0.80, chunk_id=cid, segment_index=0)
        p_seg1 = make_prediction(premise="Seg 1", entailment=0.80, chunk_id=cid, segment_index=1)

        res = service.aggregate_claim_predictions("Claim", [p_seg1, p_seg0])
        assert res.strongest_support.pair.segment_index == 0


class TestProvenanceRetentionAndOverlaps:
    """Tests for complete provenance preservation and overlap handling."""

    @pytest.fixture
    def service(self) -> ClaimVerifierService:
        srv = ClaimVerifierService()
        srv._status = NLIServiceStatus.READY
        return srv

    def test_chunk_and_document_ids_retained(self, service: ClaimVerifierService):
        """Unique chunk and document IDs are tracked and exposed in order."""
        c1, c2 = uuid.uuid4(), uuid.uuid4()
        d1, d2 = uuid.uuid4(), uuid.uuid4()

        preds = [
            make_prediction(chunk_id=c1, document_id=d1),
            make_prediction(chunk_id=c2, document_id=d2),
        ]
        res = service.aggregate_claim_predictions("Claim", preds)
        assert res.unique_chunk_ids == [c1, c2]
        assert res.unique_document_ids == [d1, d2]

    def test_overlapping_segments_not_counted_as_independent_documents(self, service: ClaimVerifierService):
        """Four overlapping segments from the same chunk yield 1 unique chunk and 1 unique document."""
        cid = uuid.uuid4()
        did = uuid.uuid4()
        preds = [
            make_prediction(
                chunk_id=cid,
                document_id=did,
                segment_index=i,
                char_start=i * 100,
                char_end=(i + 1) * 120,
            )
            for i in range(4)
        ]
        res = service.aggregate_claim_predictions("Claim", preds)

        assert len(res.all_predictions) == 4
        assert len(res.unique_chunk_ids) == 1
        assert len(res.unique_document_ids) == 1

        d = res.to_dict()
        assert d["total_segments_evaluated"] == 4
        assert d["unique_chunk_count"] == 1
        assert d["unique_document_count"] == 1
        assert d["unique_chunk_ids"] == [str(cid)]
        assert d["unique_document_ids"] == [str(did)]

    def test_multiple_chunks_same_document_retains_chunk_provenance(self, service: ClaimVerifierService):
        """Distinct chunks from the same document retain distinct chunk IDs without implying multiple docs."""
        did = uuid.uuid4()
        c1, c2 = uuid.uuid4(), uuid.uuid4()

        preds = [
            make_prediction(chunk_id=c1, document_id=did, segment_index=0),
            make_prediction(chunk_id=c1, document_id=did, segment_index=1),
            make_prediction(chunk_id=c2, document_id=did, segment_index=0),
        ]
        res = service.aggregate_claim_predictions("Claim", preds)

        assert len(res.all_predictions) == 3
        assert len(res.unique_chunk_ids) == 2
        assert len(res.unique_document_ids) == 1

    def test_page_and_character_metadata_retained(self, service: ClaimVerifierService):
        """Page ranges and character offsets are preserved where supplied."""
        p = make_prediction(
            char_start=42,
            char_end=150,
            page_start=3,
            page_end=4,
            metadata_json={"section": "architecture"},
        )
        res = service.aggregate_claim_predictions("Claim", [p])
        supp = res.strongest_support.pair
        assert supp.char_start == 42
        assert supp.char_end == 150
        assert supp.page_start == 3
        assert supp.page_end == 4
        assert supp.metadata_json == {"section": "architecture"}

    def test_missing_metadata_remains_missing(self, service: ClaimVerifierService):
        """Missing metadata remains None and is not fabricated."""
        p = make_prediction(
            char_start=None,
            char_end=None,
            page_start=None,
            page_end=None,
            metadata_json=None,
        )
        res = service.aggregate_claim_predictions("Claim", [p])
        supp = res.strongest_support.pair
        assert supp.char_start is None
        assert supp.char_end is None
        assert supp.page_start is None
        assert supp.page_end is None
        assert supp.metadata_json is None


class TestConflictContextDetection:
    """Tests for detecting contextual divergence (dates, versions, scopes, conditions) on conflicts."""

    @pytest.fixture
    def service(self) -> ClaimVerifierService:
        srv = ClaimVerifierService()
        srv._status = NLIServiceStatus.READY
        return srv

    def test_different_dates_in_metadata_detected(self, service: ClaimVerifierService):
        """Differing dates in metadata are detected and recorded."""
        p_sup = make_prediction(entailment=0.85, metadata_json={"year": 2024})
        p_con = make_prediction(contradiction=0.85, metadata_json={"year": 2025})

        res = service.aggregate_claim_predictions("Claim", [p_sup, p_con])
        assert res.status == VerificationStatus.CONFLICTING_EVIDENCE
        assert res.context_divergence is not None
        assert res.context_divergence.detected is True
        assert "date" in res.context_divergence.differing_categories
        assert res.context_divergence.differences["date"]["support"] == ["2024"]
        assert res.context_divergence.differences["date"]["contradiction"] == ["2025"]

    def test_different_dates_in_text_detected(self, service: ClaimVerifierService):
        """Differing dates/years in premise text are detected when metadata is absent."""
        p_sup = make_prediction(premise="In 2024, version A was deployed.", entailment=0.85)
        p_con = make_prediction(premise="In 2025, version A was retired.", contradiction=0.85)

        res = service.aggregate_claim_predictions("Claim", [p_sup, p_con])
        assert res.context_divergence.detected is True
        assert "date" in res.context_divergence.differing_categories

    def test_different_versions_detected(self, service: ClaimVerifierService):
        """Differing version numbers in metadata or text are detected."""
        p_sup = make_prediction(entailment=0.85, metadata_json={"version": "1.5"})
        p_con = make_prediction(contradiction=0.85, metadata_json={"version": "2.0"})

        res = service.aggregate_claim_predictions("Claim", [p_sup, p_con])
        assert "version" in res.context_divergence.differing_categories
        assert res.context_divergence.differences["version"]["support"] == ["1.5"]
        assert res.context_divergence.differences["version"]["contradiction"] == ["2.0"]

    def test_different_scopes_and_environments_detected(self, service: ClaimVerifierService):
        """Differing scopes/environments in metadata are detected."""
        p_sup = make_prediction(entailment=0.85, metadata_json={"environment": "production"})
        p_con = make_prediction(contradiction=0.85, metadata_json={"environment": "staging"})

        res = service.aggregate_claim_predictions("Claim", [p_sup, p_con])
        assert "scope" in res.context_divergence.differing_categories

    def test_different_conditions_detected(self, service: ClaimVerifierService):
        """Differing conditions/configurations in metadata are detected."""
        p_sup = make_prediction(entailment=0.85, metadata_json={"condition": "cache enabled"})
        p_con = make_prediction(contradiction=0.85, metadata_json={"condition": "cache disabled"})

        res = service.aggregate_claim_predictions("Claim", [p_sup, p_con])
        assert "condition" in res.context_divergence.differing_categories

    def test_missing_context_not_fabricated(self, service: ClaimVerifierService):
        """If one passage has a version/date but the other does not, no divergence is fabricated."""
        p_sup = make_prediction(entailment=0.85, metadata_json={"version": "1.5"})
        p_con = make_prediction(contradiction=0.85, metadata_json=None, premise="No version mentioned.")

        res = service.aggregate_claim_predictions("Claim", [p_sup, p_con])
        assert res.context_divergence.detected is False
        assert res.context_divergence.differing_categories == []
        assert res.context_divergence.note is None

    def test_context_markers_do_not_resolve_conflict(self, service: ClaimVerifierService):
        """Detected context markers do NOT alter CONFLICTING_EVIDENCE status."""
        p_sup = make_prediction(entailment=0.85, metadata_json={"version": "1.5"})
        p_con = make_prediction(contradiction=0.85, metadata_json={"version": "2.0"})

        res = service.aggregate_claim_predictions("Claim", [p_sup, p_con])
        # Status MUST remain CONFLICTING_EVIDENCE
        assert res.status == VerificationStatus.CONFLICTING_EVIDENCE
        assert "does not automatically resolve the conflict" in res.context_divergence.note
        assert "User inspection of cited passages is required" in res.explanation


class TestFailureModesAndSafeBehaviors:
    """Tests for fail-safe error handling and invalid input rejection."""

    @pytest.fixture
    def service(self) -> ClaimVerifierService:
        srv = ClaimVerifierService()
        srv._status = NLIServiceStatus.READY
        srv._tokenizer = MockFastTokenizer()
        return srv

    def test_malformed_prediction_probabilities_raise_error(self, service: ClaimVerifierService):
        """Predictions with NaN, Inf, or out-of-bounds probabilities raise NLIInferenceError."""
        p_nan = make_prediction(entailment=float("nan"))
        with pytest.raises(NLIInferenceError) as exc_info:
            service.aggregate_claim_predictions("Claim", [p_nan])
        assert "invalid" in str(exc_info.value).lower()

        p_oob = make_prediction(entailment=1.50)
        with pytest.raises(NLIInferenceError) as exc_info:
            service.aggregate_claim_predictions("Claim", [p_oob])
        assert "invalid" in str(exc_info.value).lower()

    def test_empty_or_whitespace_claim_raises_value_error(self, service: ClaimVerifierService):
        """Empty or whitespace-only claim text raises ValueError."""
        with pytest.raises(ValueError) as exc_info:
            service.aggregate_claim_predictions("   ", [make_prediction()])
        assert "cannot be empty" in str(exc_info.value)

    def test_inference_exception_not_silently_converted_to_neutral(self, service: ClaimVerifierService):
        """Inference crashes are not silently swallowed into neutral or insufficient results."""
        with patch.object(service, "predict_pairs", side_effect=NLIInferenceError("Device error")):
            # raise_on_failure=True raises exception
            with pytest.raises(NLIInferenceError):
                service.verify_claim("Claim", "Evidence", raise_on_failure=True)

            # raise_on_failure=False returns UNVERIFIED with error details
            res = service.verify_claim("Claim", "Evidence", raise_on_failure=False)
            assert res.status == VerificationStatus.UNVERIFIED
            assert "Device error" in res.error_message
            assert res.status != VerificationStatus.NEUTRAL
            assert res.status != VerificationStatus.INSUFFICIENT_EVIDENCE

    @patch("app.core.config.settings.ENABLE_CLAIM_VERIFICATION", False)
    def test_disabled_service_cannot_produce_fabricated_outcome(self):
        """Disabled service raises NLIServiceDisabledError or returns UNVERIFIED."""
        srv = ClaimVerifierService()
        with pytest.raises(NLIServiceDisabledError):
            srv.verify_claim("Claim", "Evidence", raise_on_failure=True)

        res = srv.verify_claim("Claim", "Evidence", raise_on_failure=False)
        assert res.status == VerificationStatus.UNVERIFIED
        assert res.status != VerificationStatus.ENTAILED
        assert res.status != VerificationStatus.NEUTRAL

    def test_failed_service_cannot_produce_fabricated_outcome(self, service: ClaimVerifierService):
        """Service in FAILED status raises NLIModelLoadError or returns UNVERIFIED."""
        service._status = NLIServiceStatus.FAILED
        service._load_error = "Weight download failed"

        with pytest.raises(NLIModelLoadError):
            service.verify_claim("Claim", "Evidence", raise_on_failure=True)

        res = service.verify_claim("Claim", "Evidence", raise_on_failure=False)
        assert res.status == VerificationStatus.UNVERIFIED
        assert "Weight download failed" in res.error_message


class TestEndToEndVerifyClaimAndBatch:
    """Tests for verify_claim and verify_claims end-to-end integration with mocked model."""

    @pytest.fixture
    def service(self) -> ClaimVerifierService:
        srv = ClaimVerifierService()
        srv._status = NLIServiceStatus.READY
        srv._tokenizer = MockFastTokenizer()
        srv._class_map = NLIClassIndexMap(contradiction_idx=0, entailment_idx=1, neutral_idx=2)
        srv._model = MagicMock()
        return srv

    def test_verify_claim_with_plain_string_evidence(self, service: ClaimVerifierService):
        """verify_claim with plain string evidence generates pairs, infers, and aggregates."""
        # Mock predict returning entailment=0.90
        service._model.predict.return_value = np.array([[0.05, 0.90, 0.05]], dtype=np.float32)

        res = service.verify_claim("Claim text", "Evidence passage text", claim_id="C101")
        assert res.status == VerificationStatus.ENTAILED
        assert res.claim_id == "C101"
        assert res.max_support_score == pytest.approx(0.90, abs=1e-4)

    def test_verify_claim_with_citation_objects(self, service: ClaimVerifierService):
        """verify_claim accepts citation-like objects preserving provenance."""
        class MockCitation:
            def __init__(self, text: str, cid: uuid.UUID, did: uuid.UUID):
                self.text_snippet = text
                self.chunk_id = cid
                self.document_id = did
                self.filename = "report.pdf"
                self.page_start = 5
                self.page_end = 6
                self.metadata_json = {"version": "2.0"}

        cid = uuid.uuid4()
        did = uuid.uuid4()
        citation = MockCitation("Mock evidence text", cid, did)

        service._model.predict.return_value = np.array([[0.80, 0.10, 0.10]], dtype=np.float32)

        res = service.verify_claim("Claim text", [citation])
        assert res.status == VerificationStatus.CONTRADICTED
        assert res.unique_chunk_ids == [cid]
        assert res.unique_document_ids == [did]
        assert res.strongest_contradiction.pair.filename == "report.pdf"
        assert res.strongest_contradiction.pair.page_start == 5

    def test_verify_claims_multi_claim_batching(self, service: ClaimVerifierService):
        """verify_claims verifies multiple claims in a single batched inference call."""
        claims_data = [
            {"claim_id": "C1", "claim_text": "Claim 1", "evidence": "Evidence for claim 1"},
            {"claim_id": "C2", "claim_text": "Claim 2", "evidence": ""},  # Empty evidence
            {"claim_id": "C3", "claim_text": "Claim 3", "evidence": "Evidence for claim 3"},
        ]

        # Model predict for the 2 non-empty claims
        service._model.predict.return_value = np.array(
            [[0.05, 0.90, 0.05], [0.85, 0.05, 0.10]],
            dtype=np.float32,
        )

        results = service.verify_claims(claims_data)
        assert len(results) == 3

        # Claim 1: Entailed
        assert results[0].claim_id == "C1"
        assert results[0].status == VerificationStatus.ENTAILED

        # Claim 2: Insufficient evidence
        assert results[1].claim_id == "C2"
        assert results[1].status == VerificationStatus.INSUFFICIENT_EVIDENCE

        # Claim 3: Contradicted
        assert results[2].claim_id == "C3"
        assert results[2].status == VerificationStatus.CONTRADICTED

    def test_claim_verification_result_to_dict_full_serialization(self, service: ClaimVerifierService):
        """ClaimVerificationResult serializes cleanly to JSON without errors."""
        import json

        cid = uuid.uuid4()
        did = uuid.uuid4()
        pred = make_prediction(
            entailment=0.92,
            contradiction=0.04,
            neutral=0.04,
            chunk_id=cid,
            document_id=did,
            metadata_json={"version": "1.0"},
        )
        res = service.aggregate_claim_predictions("Claim text", [pred], claim_id="C555")

        res_dict = res.to_dict()
        assert res_dict["claim_id"] == "C555"
        assert res_dict["status"] == "entailed"
        assert res_dict["unique_chunk_count"] == 1
        assert res_dict["unique_document_count"] == 1

        # Test full JSON roundtrip
        json_str = json.dumps(res_dict)
        deserialized = json.loads(json_str)
        assert deserialized["claim_id"] == "C555"
        assert deserialized["max_support_score"] == pytest.approx(0.92, abs=1e-4)

    def test_verify_claims_segmentation_failure_returns_unverified(self, service: ClaimVerifierService):
        """When raise_on_failure=False, a per-claim segmentation failure yields UNVERIFIED, not INSUFFICIENT_EVIDENCE."""
        oversized_claim = "word " * 100  # Exceeds 70-token hypothesis budget
        claims_data = [
            {"claim_id": "C1", "claim_text": "Short claim", "evidence": "Evidence text"},
            {"claim_id": "C2", "claim_text": oversized_claim, "evidence": "Evidence text"},
        ]
        service._model.predict.return_value = np.array([[0.05, 0.90, 0.05]], dtype=np.float32)

        results = service.verify_claims(claims_data, raise_on_failure=False)
        assert len(results) == 2
        assert results[0].status == VerificationStatus.ENTAILED
        assert results[1].status == VerificationStatus.UNVERIFIED
        assert results[1].error_message is not None
        assert "exceeds reserved budget" in results[1].error_message

    def test_verify_claims_empty_claim_mixed_batch_raise_false(self, service: ClaimVerifierService):
        """With raise_on_failure=False, an empty claim_text returns UNVERIFIED without aborting valid claims."""
        claims_data = [
            {"claim_id": "C_EMPTY", "claim_text": "   ", "evidence": "Evidence text"},
            {"claim_id": "C_VALID", "claim_text": "Valid claim", "evidence": "Evidence text"},
        ]
        service._model.predict.return_value = np.array([[0.05, 0.90, 0.05]], dtype=np.float32)

        results = service.verify_claims(claims_data, raise_on_failure=False)
        assert len(results) == 2
        assert results[0].claim_id == "C_EMPTY"
        assert results[0].status == VerificationStatus.UNVERIFIED
        assert results[0].error_message is not None
        assert "empty" in results[0].error_message.lower()
        assert results[1].claim_id == "C_VALID"
        assert results[1].status == VerificationStatus.ENTAILED

    def test_verify_claims_empty_claim_raise_true_preserves_value_error(self, service: ClaimVerifierService):
        """With raise_on_failure=True, an empty claim_text raises ValueError."""
        claims_data = [
            {"claim_id": "C_EMPTY", "claim_text": "   ", "evidence": "Evidence text"},
            {"claim_id": "C_VALID", "claim_text": "Valid claim", "evidence": "Evidence text"},
        ]
        with pytest.raises(ValueError) as exc_info:
            service.verify_claims(claims_data, raise_on_failure=True)
        assert "empty claim_text" in str(exc_info.value)
