"""AGREE: ensemble consensus clustering for spatial transcriptomics."""

from .config import AGREEConfig
from .model import run_agree

__all__ = ["AGREEConfig", "run_agree"]
