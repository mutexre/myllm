"""PyTorch compute backend selection (CPU / MPS / CUDA)."""

from __future__ import annotations

from enum import Enum
from typing import Literal

import torch
import torch.nn as nn
from torch.amp import GradScaler

COMPILE_MODES = ("default", "reduce-overhead", "max-autotune")
AmpMode = Literal["off", "bf16", "fp16"]
AMP_CHOICES = ("off", "bf16", "fp16")

_backends_configured = False


def configure_torch_backends() -> None:
    """One-time PyTorch backend tuning (matmul precision on Apple/CUDA GPUs)."""
    global _backends_configured
    if _backends_configured:
        return
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
    _backends_configured = True


class ComputeBackend(str, Enum):
    """User-selectable execution backend."""

    AUTO = "auto"
    CPU = "cpu"
    MPS = "mps"
    CUDA = "cuda"


def available_backends() -> list[ComputeBackend]:
    backends = [ComputeBackend.CPU]
    if torch.backends.mps.is_available():
        backends.append(ComputeBackend.MPS)
    if torch.cuda.is_available():
        backends.append(ComputeBackend.CUDA)
    return backends


def resolve_device(backend: ComputeBackend | str = ComputeBackend.AUTO) -> torch.device:
    configure_torch_backends()
    if isinstance(backend, str):
        backend = ComputeBackend(backend)

    if backend is ComputeBackend.AUTO:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if backend is ComputeBackend.CUDA:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "backend=cuda requested but CUDA is not available. "
                f"Available: {[b.value for b in available_backends()]}"
            )
        return torch.device("cuda")

    if backend is ComputeBackend.MPS:
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "backend=mps requested but MPS is not available "
                "(need Apple Silicon and a PyTorch build with MPS support). "
                f"Available: {[b.value for b in available_backends()]}"
            )
        return torch.device("mps")

    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    """Wait for queued GPU work to finish (required for accurate timing)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def default_compile_mode(device: torch.device) -> str:
    """Conservative compile mode; max-autotune is often poor on MPS."""
    _ = device
    return "default"


def maybe_compile_model(
    model: nn.Module,
    *,
    enabled: bool,
    mode: str | None,
    device: torch.device,
    dynamic: bool = True,
) -> nn.Module:
    if not enabled:
        return model
    compile_mode = mode or default_compile_mode(device)
    return torch.compile(model, mode=compile_mode, dynamic=dynamic)


def eager_module(model: nn.Module) -> nn.Module:
    """Return the uncompiled module (shared weights) for eval/inference."""
    return getattr(model, "_orig_mod", model)


def resolve_amp_dtype(device: torch.device, amp: AmpMode | str) -> torch.dtype | None:
    """Return autocast dtype for mixed-precision training, or None for fp32."""
    if amp == "off":
        return None
    if amp == "bf16":
        if device.type != "cuda":
            raise RuntimeError(
                f"--amp bf16 requires CUDA (device={device}); "
                "use --amp fp16 on MPS or --amp off"
            )
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 is not supported on this CUDA device")
        return torch.bfloat16
    if amp == "fp16":
        if device.type not in ("cuda", "mps"):
            raise RuntimeError(
                f"--amp fp16 requires CUDA or MPS (device={device})"
            )
        return torch.float16
    raise ValueError(f"unknown amp mode: {amp!r}")


def make_grad_scaler(
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> GradScaler | None:
    """fp16 on CUDA uses GradScaler; bf16 and MPS fp16 do not."""
    if amp_dtype == torch.float16 and device.type == "cuda":
        return GradScaler(device.type)
    return None
