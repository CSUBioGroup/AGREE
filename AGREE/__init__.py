"""AGREE: ensemble consensus clustering for spatial transcriptomics."""

from .config import AGREEConfig
from .AGREE import run_agree

__all__ = ["AGREEConfig", "run_agree"]
