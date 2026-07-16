"""Minimal synthetic example for the AGREE public API."""

import numpy as np

from AGREE import AGREEConfig, run_agree

rng = np.random.default_rng(42)
n_samples = 120
spatial = rng.normal(size=(n_samples, 2))
base_labels = [
    np.repeat(np.arange(3), n_samples // 3),
    np.repeat(np.arange(3), n_samples // 3),
    np.repeat(np.arange(3), n_samples // 3),
]

labels = run_agree(
    base_labels,
    n_clusters=3,
    spatial_coords=spatial,
    config=AGREEConfig(),
    method_names=["method_1", "method_2", "method_3"],
)
print(labels)
