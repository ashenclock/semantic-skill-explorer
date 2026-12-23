"""Unified hardware detection and telemetry for NVIDIA CUDA (RTX 4060), Apple Silicon (MLX/MPS), and CPU."""

from __future__ import annotations

import gc
import os
import platform
import resource
import subprocess
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Iterator

import torch

from semantic_skill_explorer.schemas import HardwareSnapshot


def _detect_mlx() -> tuple[bool, str | None]:
    try:
        import mlx.core as mx  # type: ignore

        ver = getattr(mx, "__version__", None)
        if ver is None:
            import importlib.metadata as meta

            ver = meta.version("mlx")
        return True, str(ver)
    except Exception:
        return False, None


def _system_ram_gb() -> float | None:
    try:
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            return round(int(out) / (1024**3), 2)
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round((pages * page_size) / (1024**3), 2)
    except Exception:
        return None
    return None


def detect_hardware(preferred_device: str = "auto") -> HardwareSnapshot:
    """Detect CUDA (e.g. RTX 4060 8 GB), Apple MPS, Apple MLX, and CPU fallback."""
    cuda_ok = bool(torch.cuda.is_available())
    mps_ok = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    mlx_ok, mlx_ver = _detect_mlx()

    cuda_name: str | None = None
    cuda_vram_mb: float | None = None
    if cuda_ok:
        try:
            cuda_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            cuda_vram_mb = round(props.total_memory / (1024**2), 1)
        except Exception:
            pass

    pref = (preferred_device or "auto").lower()
    if pref == "cuda" and cuda_ok:
        selected = "cuda"
    elif pref == "mps" and mps_ok:
        selected = "mps"
    elif pref == "cpu":
        selected = "cpu"
    else:
        if cuda_ok:
            selected = "cuda"
        elif mps_ok:
            selected = "mps"
        else:
            selected = "cpu"

    return HardwareSnapshot(
        platform=platform.platform(),
        architecture=platform.machine(),
        pytorch_version=torch.__version__,
        selected_torch_device=selected,
        cuda_available=cuda_ok,
        cuda_device_name=cuda_name,
        cuda_total_vram_mb=cuda_vram_mb,
        mps_available=mps_ok,
        mlx_available=mlx_ok,
        mlx_version=mlx_ver,
        system_ram_gb=_system_ram_gb(),
    )


def resolve_mixed_precision(device: str, requested: str = "auto") -> str:
    """Resolve safe mixed precision mode ('bf16', 'fp16', or 'fp32') for target device."""
    req = (requested or "auto").lower()
    if device == "cuda":
        if req == "bf16" or (req == "auto" and torch.cuda.is_bf16_supported()):
            return "bf16"
        if req in ("fp16", "auto"):
            return "fp16"
        return "fp32"
    if device == "mps":
        # PyTorch MPS autocast supports fp16 safely for inference; fp32 is safest for small fine-tuning stability
        return "fp16" if req == "fp16" else "fp32"
    return "fp32"


def current_process_rss_mb() -> float:
    """Return current process peak RSS in MiB (macOS ru_maxrss is bytes, Linux is KiB)."""
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(usage / (1024**2), 2)
    return round(usage / 1024, 2)


@dataclass
class ProfileStats:
    elapsed_seconds: float = 0.0
    peak_vram_mb: float | None = None
    peak_rss_mb: float = 0.0


@contextmanager
def measure_compute(device: str) -> Iterator[ProfileStats]:
    """Measure wall-clock time, peak CUDA/MPS VRAM (when available), and RSS."""
    stats = ProfileStats()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.synchronize()
        except Exception:
            pass

    start = perf_counter()
    try:
        yield stats
    finally:
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            stats.peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        elif device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
            try:
                torch.mps.synchronize()
                stats.peak_vram_mb = round(torch.mps.current_allocated_memory() / (1024**2), 2)
            except Exception:
                stats.peak_vram_mb = None
        stats.elapsed_seconds = round(perf_counter() - start, 4)
        stats.peak_rss_mb = current_process_rss_mb()


def release_accelerator_cache() -> None:
    """Release unused GPU/MPS/MLX/Python memory between heavy neural model evaluations."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                torch.mps.empty_cache()
        except Exception:
            pass
    try:
        import mlx.core as mx  # type: ignore

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
    except Exception:
        pass
