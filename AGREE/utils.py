"""General utilities for the AGREE workflow."""

import os
import random

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors


def fix_seed(seed=42):
    """Set all random seeds used by AGREE."""

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def encode_base_partitions(base_partitions):
    """Recode each base partition independently as integer labels."""

    if len(base_partitions) == 0:
        raise ValueError("base_partitions must contain at least one partition.")

    lengths = {len(labels) for labels in base_partitions}
    if len(lengths) != 1:
        raise ValueError("All base partitions must have the same length.")

    return [
        pd.Categorical(np.asarray(labels)).codes
        for labels in base_partitions
    ]


def form_consensus_domains(spot_representations, n_clusters):
    """Form initial consensus domains with agglomerative clustering."""

    try:
        clusterer = AgglomerativeClustering(
            n_clusters=n_clusters,
            metric="cosine",
            linkage="complete",
        )
    except TypeError:
        clusterer = AgglomerativeClustering(
            n_clusters=n_clusters,
            affinity="cosine",
            linkage="complete",
        )

    return clusterer.fit_predict(spot_representations)


def apply_resolution_aware_spatial_refinement(
    initial_domains,
    spatial_coords,
    alpha=2.0,
    consensus_threshold=0.6,
):
    """Apply dataset-scaled, support-constrained spatial relabeling."""

    nearest_neighbors = NearestNeighbors(
        n_neighbors=2
    ).fit(spatial_coords)
    distances, _ = nearest_neighbors.kneighbors(spatial_coords)
    median_distance = np.median(distances[:, 1])
    refinement_radius = alpha * median_distance

    radius_neighbors = NearestNeighbors(
        radius=refinement_radius
    ).fit(spatial_coords)
    _, neighbor_indices = radius_neighbors.radius_neighbors(
        spatial_coords
    )

    reconciled_domains = np.copy(initial_domains)
    for spot_index, neighbors in enumerate(neighbor_indices):
        neighbors = neighbors[neighbors != spot_index]
        if len(neighbors) == 0:
            continue

        neighbor_domains = initial_domains[neighbors]
        unique_domains, counts = np.unique(
            neighbor_domains,
            return_counts=True,
        )
        dominant_index = np.argmax(counts)
        local_support = counts[dominant_index] / len(neighbors)

        if local_support >= consensus_threshold:
            reconciled_domains[spot_index] = unique_domains[
                dominant_index
            ]

    return reconciled_domains
