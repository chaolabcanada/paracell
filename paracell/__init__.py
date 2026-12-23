"""Paracell: GPU-accelerated morphological profiling for high-content microscopy."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("paracell")
except PackageNotFoundError:
    __version__ = "0.3.0"

__all__ = ["__version__"]
