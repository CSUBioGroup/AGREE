"""Core components of the AGREE adaptive graph reconciliation framework."""

import random

import networkx as nx
import numpy as np
from gensim.models import Word2Vec
from scipy import sparse
from sklearn.metrics import normalized_mutual_info_score
from sklearn.neighbors import kneighbors_graph


def calibrate_partition_reliability(base_partitions):
    """Calibrate source reliability from ensemble-wide NMI concordance."""

    n_partitions = len(base_partitions)
    if n_partitions <= 1:
        return np.ones(n_partitions)

    nmi_matrix = np.zeros((n_partitions, n_partitions))
    for i in range(n_partitions):
        for j in range(i, n_partitions):
            score = normalized_mutual_info_score(
                base_partitions[i], base_partitions[j]
            )
            nmi_matrix[i, j] = score
            nmi_matrix[j, i] = score

    reliability_weights = nmi_matrix.mean(axis=1)
    return reliability_weights / (
        reliability_weights.mean() + 1e-10
    )


def construct_reconciliation_graph(
    base_partitions,
    reliability_weights,
    spatial_coords=None,
    spatial_k=6,
    beta=0.3,
    edge_threshold=0.001,
):
    """Construct the candidate-domain graph through dual-view fusion."""

    n_spots = len(base_partitions[0])
    rows = []
    columns = []
    values = []
    offset = 0

    for partition_index, labels in enumerate(base_partitions):
        _, inverse = np.unique(labels, return_inverse=True)
        n_domains = len(np.unique(labels))
        rows.extend(range(n_spots))
        columns.extend(inverse + offset)
        values.extend(
            [reliability_weights[partition_index]] * n_spots
        )
        offset += n_domains

    n_candidate_domains = offset
    candidate_domain_association = sparse.csc_matrix(
        (values, (rows, columns)),
        shape=(n_spots, n_candidate_domains),
    )

    weighted_intersection = (
        candidate_domain_association.T
        @ candidate_domain_association
    ).toarray()
    candidate_domain_sizes = np.diag(weighted_intersection)
    weighted_union = (
        candidate_domain_sizes[:, None]
        + candidate_domain_sizes[None, :]
        - weighted_intersection
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        membership_view = weighted_intersection / weighted_union
    membership_view = np.nan_to_num(membership_view)

    fused_reconciliation_scores = membership_view.copy()
    if spatial_coords is not None and beta > 0:
        spatial_adjacency = kneighbors_graph(
            spatial_coords,
            n_neighbors=spatial_k,
            mode="connectivity",
            include_self=False,
        )
        candidate_domain_connectivity = (
            candidate_domain_association.T
            @ spatial_adjacency
            @ candidate_domain_association
        ).toarray()
        diagonal = np.diag(candidate_domain_connectivity)
        denominator = np.sqrt(np.outer(diagonal, diagonal))
        denominator[denominator == 0] = 1.0
        tissue_space_view = candidate_domain_connectivity / denominator
        np.fill_diagonal(tissue_space_view, 1.0)
        fused_reconciliation_scores = (
            (1.0 - beta) * membership_view
            + beta * tissue_space_view
        )

    reconciliation_graph = nx.Graph()
    reconciliation_graph.add_nodes_from(range(n_candidate_domains))
    row_indices, column_indices = np.triu_indices(
        n_candidate_domains, k=1
    )
    edge_weights = fused_reconciliation_scores[
        row_indices, column_indices
    ]
    keep = edge_weights > edge_threshold
    if np.any(keep):
        reconciliation_graph.add_weighted_edges_from(
            zip(
                row_indices[keep],
                column_indices[keep],
                edge_weights[keep],
            )
        )

    return (
        reconciliation_graph,
        candidate_domain_association,
        n_candidate_domains,
    )


def generate_weighted_domain_walks(
    reconciliation_graph,
    n_candidate_domains,
    num_walks=100,
    walk_length=10,
    seed=42,
):
    """Sample higher-order contexts on the reconciliation graph."""

    random.seed(seed)
    walks = []
    nodes = list(range(n_candidate_domains))

    for _ in range(num_walks):
        random.shuffle(nodes)
        for start_node in nodes:
            walk = [start_node]
            while len(walk) < walk_length:
                current = walk[-1]
                neighbors = list(
                    reconciliation_graph.neighbors(current)
                )
                if not neighbors:
                    break

                weights = [
                    reconciliation_graph[current][neighbor]["weight"]
                    for neighbor in neighbors
                ]
                if sum(weights) == 0:
                    break

                probabilities = [
                    weight / sum(weights)
                    for weight in weights
                ]
                next_node = random.choices(
                    neighbors,
                    weights=probabilities,
                    k=1,
                )[0]
                walk.append(next_node)

            walks.append([str(node) for node in walk])

    return walks


def learn_candidate_domain_representations(
    walks,
    n_candidate_domains,
    embedding_dim=16,
    window_size=2,
    seed=42,
    epochs=30,
):
    """Learn reconciled candidate-domain representations with Skip-gram."""

    model = Word2Vec(
        sentences=walks,
        vector_size=embedding_dim,
        window=window_size,
        min_count=0,
        sg=1,
        workers=1,
        epochs=epochs,
        seed=seed,
    )
    candidate_domain_representations = np.zeros(
        (n_candidate_domains, embedding_dim)
    )
    for node in range(n_candidate_domains):
        if str(node) in model.wv:
            candidate_domain_representations[node] = model.wv[str(node)]

    return candidate_domain_representations


def project_reconciled_spot_representations(
    candidate_domain_association,
    candidate_domain_representations,
):
    """Project reconciled candidate-domain information to spots."""

    return candidate_domain_association @ candidate_domain_representations
