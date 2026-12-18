"""Hardware detection: precision support, attention kernels, peak FLOPs for MFU.

Never assume BF16 or FlashAttention: Kaggle/Colab T4 (sm75) and P100 (sm60) have neither.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

# Approximate dense tensor-core peak TFLOP/s (fp16/bf16, no sparsity) from vendor datasheets.
# Used only for the MFU *estimate*; treat MFU as indicative.
_PEAK_TFLOPS = {
    "H100": 989.0,
    "A100": 312.0,
    "L40S": 362.0,
    "L4": 121.0,
    "A10": 125.0,
    "V100": 125.0,
    "T4": 65.0,
    "P100": 18.7,
}


@dataclass
class HardwareInfo:
    device: str
    name: str
    n_devices: int
    compute_capability: tuple[int, int] | None
    total_memory_gb: float | None
    bf16: bool
    fp16: bool
    tf32: bool
    sdpa_backends: dict[str, bool] = field(default_factory=dict)
    torch_version: str = torch.__version__

    @property
    def flash_attention(self) -> bool:
        return self.sdpa_backends.get("flash", False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["flash_attention"] = self.flash_attention
        return d


def _probe_sdpa(device: torch.device, dtype: torch.dtype) -> dict[str, bool]:
    """Try each SDPA backend on a tiny causal problem; report which ones actually run."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    backends = {
        "flash": SDPBackend.FLASH_ATTENTION,
        "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
        "math": SDPBackend.MATH,
    }
    if hasattr(SDPBackend, "CUDNN_ATTENTION"):
        backends["cudnn"] = SDPBackend.CUDNN_ATTENTION
    q = torch.randn(1, 2, 16, 64, device=device, dtype=dtype)
    result: dict[str, bool] = {}
    for name, backend in backends.items():
        try:
            with sdpa_kernel([backend]):
                F.scaled_dot_product_attention(q, q, q, is_causal=True)
            result[name] = True
        except RuntimeError:
            result[name] = False
    return result


def detect_hardware(device: str = "auto") -> HardwareInfo:
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    if dev.type == "cuda":
        idx = dev.index or 0
        props = torch.cuda.get_device_properties(idx)
        cc = (props.major, props.minor)
        # Native BF16 tensor cores need Ampere (sm80)+. torch.cuda.is_bf16_supported() may
        # return True on older GPUs through slow emulation, so we check the capability.
        bf16 = cc >= (8, 0)
        dtype = torch.float16
        return HardwareInfo(
            device="cuda",
            name=props.name,
            n_devices=torch.cuda.device_count(),
            compute_capability=cc,
            total_memory_gb=props.total_memory / 2**30,
            bf16=bf16,
            fp16=cc >= (6, 0),
            tf32=cc >= (8, 0),
            sdpa_backends=_probe_sdpa(dev, dtype),
        )
    if dev.type == "mps":
        return HardwareInfo("mps", "Apple MPS", 1, None, None, bf16=False, fp16=True, tf32=False)
    return HardwareInfo(
        device="cpu",
        name="cpu",
        n_devices=1,
        compute_capability=None,
        total_memory_gb=None,
        bf16=True,  # CPU autocast supports bf16 (speed depends on AVX512-BF16/AMX)
        fp16=False,
        tf32=False,
        sdpa_backends=_probe_sdpa(dev, torch.float32),
    )


def select_precision(info: HardwareInfo, requested: str = "auto") -> str:
    """Return ``"bf16"``, ``"fp16"`` or ``"fp32"``.

    ``auto``: bf16 on sm80+, fp16 (+ GradScaler) on older CUDA GPUs, fp32 on CPU/MPS.
    An explicit request that the hardware cannot honour raises instead of silently degrading.
    """
    if requested == "auto":
        if info.device == "cuda":
            return "bf16" if info.bf16 else "fp16"
        return "fp32"
    if requested == "bf16" and not info.bf16:
        raise ValueError(f"bf16 requested but not natively supported on {info.name}")
    if requested == "fp16" and not info.fp16:
        raise ValueError(f"fp16 requested but not supported on {info.name}")
    if requested not in ("bf16", "fp16", "fp32"):
        raise ValueError(f"unknown precision {requested}")
    return requested


def autocast_dtype(precision: str) -> torch.dtype | None:
    return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision)


def peak_tflops(info: HardwareInfo) -> float | None:
    if info.device != "cuda":
        return None
    for key, value in _PEAK_TFLOPS.items():
        if key in info.name:
            return value
    return None


def configure_backends(info: HardwareInfo) -> None:
    """Enable TF32 matmuls on Ampere+ (free speed-up for fp32 parts, e.g. the loss)."""
    if info.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
