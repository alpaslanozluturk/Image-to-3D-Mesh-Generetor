"""Reusable GPU/environment detection utilities for AI Archive notebooks.

Intended for Google Colab. Import this after the base toolchain has been
installed (notebooks/01_setup_environment.ipynb) and call assert_vram(...)
before loading any model.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass

# Smallest known VRAM (GB) per Colab GPU tier, used only to suggest a
# fallback in error messages. Actual hardware is always re-detected via
# nvidia-smi rather than trusted from a tier name (the name-to-hardware
# mapping has changed before, e.g. G4 turning out to be an RTX PRO 6000).
_GPU_TIERS_GB = [
    ("T4", 15),
    ("L4", 22.5),
    ("A100 (40GB)", 40),
    ("A100 (80GB)", 80),
    ("G4", 96),
]


@dataclass
class GpuInfo:
    name: str
    total_vram_gb: float
    free_vram_gb: float
    compute_capability: tuple[int, int] | None


def _run_nvidia_smi(query: str) -> str:
    result = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip().splitlines()[0]


def get_gpu_info() -> GpuInfo:
    """Detect the attached GPU via nvidia-smi (+ torch.cuda for compute
    capability, if torch is installed). Raises RuntimeError if no GPU is
    visible."""
    try:
        name, total_mib, free_mib = _run_nvidia_smi(
            "name,memory.total,memory.free"
        ).split(", ")
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        raise RuntimeError(
            "No NVIDIA GPU detected via nvidia-smi. In Colab, set "
            "Runtime > Change runtime type > Hardware accelerator > GPU."
        ) from exc

    compute_capability = None
    try:
        import torch

        if torch.cuda.is_available():
            compute_capability = torch.cuda.get_device_capability(0)
    except ImportError:
        pass

    return GpuInfo(
        name=name,
        total_vram_gb=round(float(total_mib) / 1024, 2),
        free_vram_gb=round(float(free_mib) / 1024, 2),
        compute_capability=compute_capability,
    )


def _suggest_tier(required_gb: float) -> str:
    sufficient = [tier for tier, gb in _GPU_TIERS_GB if gb >= required_gb]
    if not sufficient:
        return "no known Colab tier (reduce model size or batch instead)"
    return sufficient[0]


def assert_vram(required_gb: float, model_name: str) -> None:
    """Raise RuntimeError with an actionable message if the attached GPU's
    free VRAM is below required_gb."""
    gpu = get_gpu_info()
    if gpu.free_vram_gb < required_gb:
        suggestion = _suggest_tier(required_gb)
        raise RuntimeError(
            f"{model_name} needs at least {required_gb}GB free VRAM, but "
            f"the attached GPU ({gpu.name}) only has {gpu.free_vram_gb}GB "
            f"free (of {gpu.total_vram_gb}GB total). Switch to a GPU tier "
            f"with at least {required_gb}GB, e.g. {suggestion} "
            "(Runtime > Change runtime type > GPU)."
        )


def supports_flash_attention() -> bool:
    """Turing GPUs (e.g. T4, compute capability 7.x) don't support
    FlashAttention v2 well; Ampere+ (compute capability 8.0+) does."""
    gpu = get_gpu_info()
    if gpu.compute_capability is None:
        return False
    major, _ = gpu.compute_capability
    return major >= 8


def print_environment_report() -> None:
    """Print Python/OS/GPU/CUDA/disk/RAM summary. Used standalone in
    notebooks/01_setup_environment.ipynb and importable by later notebooks."""
    print(f"Python: {sys.version.split()[0]}")
    print(f"OS: {platform.platform()}")

    try:
        gpu = get_gpu_info()
        cc = (
            f"{gpu.compute_capability[0]}.{gpu.compute_capability[1]}"
            if gpu.compute_capability
            else "unknown (torch not available)"
        )
        print(f"GPU: {gpu.name} ({gpu.total_vram_gb}GB total, {gpu.free_vram_gb}GB free)")
        print(f"Compute capability: {cc}")
    except RuntimeError as exc:
        print(f"GPU: not detected ({exc})")

    try:
        import torch

        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA (torch): {torch.version.cuda}")
    except ImportError:
        print("PyTorch: not installed yet")

    total, _used, free = shutil.disk_usage("/")
    print(f"Disk: {free / 1e9:.1f}GB free of {total / 1e9:.1f}GB")

    try:
        import psutil

        mem = psutil.virtual_memory()
        print(f"RAM: {mem.available / 1e9:.1f}GB available of {mem.total / 1e9:.1f}GB")
    except ImportError:
        print("RAM: psutil not installed")
