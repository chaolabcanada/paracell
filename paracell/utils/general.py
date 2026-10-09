import re
from typing import Tuple


def safe_divide(a, b, default=0.0):
    """Divide a by b, returning default if b is zero."""
    if b == 0.0:
        return default
    return a / b


def format_gpu_short_name(raw_name: str) -> str:
    """Normalize a CUDA device name into a concise display label.

    Examples:
        "NVIDIA GeForce RTX 3080 Ti" -> "RTX 3080 Ti"
        "NVIDIA L40S"                -> "L40S"
        "NVIDIA A100-SXM4-80GB"      -> "A100-SXM4-80GB"
    """
    if not raw_name or not raw_name.strip():
        return "CPU"
    name = " ".join(raw_name.strip().split())
    name = re.sub(r"^(?:NVIDIA|AMD)\s+", "", name, flags=re.IGNORECASE)
    name = re.sub(r"^(?:GeForce|Tesla|Quadro|Instinct)\s+", "", name, flags=re.IGNORECASE)
    return name.strip() or raw_name.strip()


def detect_gpu_label(device_idx: int = 0) -> Tuple[str, str]:
    """Detect the active CUDA GPU name dynamically.

    Returns:
        Tuple[str, str]: ``(full_name, short_label)``, e.g.
        ``("NVIDIA GeForce RTX 3080 Ti", "RTX 3080 Ti")`` or ``("CPU", "CPU")``.
    """
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > device_idx:
            full_name = str(torch.cuda.get_device_name(device_idx)).strip()
            return full_name, format_gpu_short_name(full_name)
    except Exception:
        pass
    return "CPU", "CPU"
