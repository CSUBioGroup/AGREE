"""Public configuration for AGREE."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AGREEConfig:
    """Representation and domain-context parameters for AGREE."""

    embedding_dim: int = 16
    walk_length: int = 10
    window_size: int = 2
