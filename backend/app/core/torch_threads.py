"""Centralized PyTorch CPU threading configuration and diagnostic tracking."""

from dataclasses import dataclass
import threading
from typing import Any, Dict, Optional
import torch

from app.core.config import settings
from app.core.logging import logger


@dataclass
class PyTorchThreadConfig:
    """Diagnostic record of requested and applied PyTorch CPU threading limits."""

    requested_cpu_threads: int
    requested_interop_threads: int
    applied_cpu_threads: Optional[int] = None
    applied_interop_threads: Optional[int] = None
    intra_op_success: bool = False
    interop_success: bool = False
    interop_warning: Optional[str] = None
    initialized: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Serialize thread configuration diagnostics to dictionary format."""
        return {
            "requested_cpu_threads": self.requested_cpu_threads,
            "requested_interop_threads": self.requested_interop_threads,
            "applied_cpu_threads": self.applied_cpu_threads,
            "applied_interop_threads": self.applied_interop_threads,
            "intra_op_success": self.intra_op_success,
            "interop_success": self.interop_success,
            "interop_warning": self.interop_warning,
            "initialized": self.initialized,
        }


_torch_thread_state: Optional[PyTorchThreadConfig] = None
_thread_init_lock = threading.Lock()


def configure_pytorch_threads(
    cpu_threads: Optional[int] = None,
    interop_threads: Optional[int] = None,
    force: bool = False,
) -> PyTorchThreadConfig:
    """
    Centrally configures PyTorch CPU intra-op and inter-op execution threads.

    Guarantees:
    - Runs once during startup and guards against repeated per-request reconfiguration.
    - If torch.set_num_interop_threads raises because the inter-op pool is already initialized,
      logs an explicit warning and does NOT report the requested count as successfully applied.
    - Captures requested vs. applied values for transparent startup and diagnostic inspection.
    """
    global _torch_thread_state

    with _thread_init_lock:
        if _torch_thread_state is not None and _torch_thread_state.initialized and not force:
            return _torch_thread_state

        req_cpu = cpu_threads or settings.PYTORCH_CPU_THREADS
        req_interop = interop_threads or settings.PYTORCH_INTEROP_THREADS

        state = PyTorchThreadConfig(
            requested_cpu_threads=req_cpu,
            requested_interop_threads=req_interop,
        )

        # 1. Intra-op threads
        try:
            torch.set_num_threads(req_cpu)
            state.applied_cpu_threads = torch.get_num_threads()
            state.intra_op_success = True
            logger.info(
                "PyTorch intra-op CPU threads successfully applied: requested=%d, applied=%d",
                req_cpu,
                state.applied_cpu_threads,
            )
        except Exception as exc:
            state.intra_op_success = False
            state.applied_cpu_threads = None
            logger.warning(
                "Failed to apply PyTorch intra-op CPU threads (requested %d): %s",
                req_cpu,
                exc,
            )

        # 2. Inter-op threads
        try:
            torch.set_num_interop_threads(req_interop)
            state.applied_interop_threads = req_interop
            state.interop_success = True
            logger.info(
                "PyTorch inter-op CPU threads successfully applied: requested=%d, applied=%d",
                req_interop,
                req_interop,
            )
        except RuntimeError as exc:
            # Explicit warning when inter-op thread pool is already initialized
            state.interop_success = False
            state.applied_interop_threads = None
            state.interop_warning = (
                f"Cannot set PyTorch inter-op threads to {req_interop}: parallel work or thread pool already initialized ({exc})"
            )
            logger.warning(
                "PyTorch inter-op CPU threads NOT applied (requested %d). Reason: %s",
                req_interop,
                state.interop_warning,
            )
        except Exception as exc:
            state.interop_success = False
            state.applied_interop_threads = None
            state.interop_warning = str(exc)
            logger.warning(
                "Failed to set PyTorch inter-op CPU threads to %d: %s",
                req_interop,
                exc,
            )

        state.initialized = True
        _torch_thread_state = state
        return state


def get_pytorch_thread_config() -> Optional[PyTorchThreadConfig]:
    """Return the current PyTorch threading diagnostic state, if configured."""
    return _torch_thread_state

