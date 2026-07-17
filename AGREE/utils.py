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


def prepare_labels(labels_list):
    """Encode each base partition independently as integer labels."""

    if len(labels_list) == 0:
        raise ValueError("labels_list must contain at least one partition.")

    lengths = {len(labels) for labels in labels_list}
    if len(lengths) != 1:
        raise ValueError("All base partitions must have the same length.")

    return [
        pd.Categorical(np.asarray(labels)).codes
        for labels in labels_list
    ]


def cluster_sample_embeddings(sample_embeddings, n_clusters):
    """Obtain consensus labels with cosine complete-linkage clustering."""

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

    return clusterer.fit_predict(sample_embeddings)


def refine_labels(
    labels,
    spatial_coords,
    alpha=2.0,
    consensus_threshold=0.6,
):
    """Refine labels using adaptive-radius spatial majority voting."""

    nearest_neighbors = NearestNeighbors(
        n_neighbors=2
    ).fit(spatial_coords)
    distances, _ = nearest_neighbors.kneighbors(spatial_coords)
    median_distance = np.median(distances[:, 1])
    dynamic_radius = alpha * median_distance

    radius_neighbors = NearestNeighbors(
        radius=dynamic_radius
    ).fit(spatial_coords)
    _, neighbor_indices = radius_neighbors.radius_neighbors(
        spatial_coords
    )

    refined_labels = np.copy(labels)
    for spot_index, neighbors in enumerate(neighbor_indices):
        neighbors = neighbors[neighbors != spot_index]
        if len(neighbors) == 0:
            continue

        neighbor_labels = labels[neighbors]
        unique_labels, counts = np.unique(
            neighbor_labels,
            return_counts=True,
        )
        majority_index = np.argmax(counts)
        majority_ratio = counts[majority_index] / len(neighbors)

        if majority_ratio >= consensus_threshold:
            refined_labels[spot_index] = unique_labels[
                majority_index
            ]

    return refined_labels
