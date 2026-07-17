"""Core methodological components of the AGREE model."""

import random

import networkx as nx
import numpy as np
from gensim.models import Word2Vec
from scipy import sparse
from sklearn.metrics import normalized_mutual_info_score
from sklearn.neighbors import kneighbors_graph


def compute_partition_weights(labels_list):
    """Weight each partition by its mean NMI with all partitions."""

    n_partitions = len(labels_list)
    if n_partitions <= 1:
        return np.ones(n_partitions)

    nmi_matrix = np.zeros((n_partitions, n_partitions))
    for i in range(n_partitions):
        for j in range(i, n_partitions):
            score = normalized_mutual_info_score(
                labels_list[i], labels_list[j]
            )
            nmi_matrix[i, j] = score
            nmi_matrix[j, i] = score

    weights = nmi_matrix.mean(axis=1)
    return weights / (weights.mean() + 1e-10)


def build_cluster_graph(
    labels_list,
    partition_weights,
    spatial_coords=None,
    spatial_k=6,
    beta=0.3,
    edge_threshold=0.001,
):
    """Build the quality-aware cluster graph with optional spatial fusion."""

    n_samples = len(labels_list[0])
    rows = []
    columns = []
    values = []
    offset = 0

    for partition_index, labels in enumerate(labels_list):
        _, inverse = np.unique(labels, return_inverse=True)
        n_clusters = len(np.unique(labels))
        rows.extend(range(n_samples))
        columns.extend(inverse + offset)
        values.extend(
            [partition_weights[partition_index]] * n_samples
        )
        offset += n_clusters

    n_cluster_nodes = offset
    membership = sparse.csc_matrix(
        (values, (rows, columns)),
        shape=(n_samples, n_cluster_nodes),
    )

    intersection = (membership.T @ membership).toarray()
    cluster_sizes = np.diag(intersection)
    union = (
        cluster_sizes[:, None]
        + cluster_sizes[None, :]
        - intersection
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        jaccard_similarity = intersection / union
    jaccard_similarity = np.nan_to_num(jaccard_similarity)

    final_similarity = jaccard_similarity.copy()
    if spatial_coords is not None and beta > 0:
        spatial_adjacency = kneighbors_graph(
            spatial_coords,
            n_neighbors=spatial_k,
            mode="connectivity",
            include_self=False,
        )
        spatial_connectivity = (
            membership.T @ spatial_adjacency @ membership
        ).toarray()
        diagonal = np.diag(spatial_connectivity)
        denominator = np.sqrt(np.outer(diagonal, diagonal))
        denominator[denominator == 0] = 1.0
        spatial_similarity = spatial_connectivity / denominator
        np.fill_diagonal(spatial_similarity, 1.0)
        final_similarity = (
            (1.0 - beta) * jaccard_similarity
            + beta * spatial_similarity
        )

    graph = nx.Graph()
    graph.add_nodes_from(range(n_cluster_nodes))
    row_indices, column_indices = np.triu_indices(
        n_cluster_nodes, k=1
    )
    edge_weights = final_similarity[row_indices, column_indices]
    keep = edge_weights > edge_threshold
    if np.any(keep):
        graph.add_weighted_edges_from(
            zip(
                row_indices[keep],
                column_indices[keep],
                edge_weights[keep],
            )
        )

    return graph, membership, n_cluster_nodes


def generate_weighted_walks(
    graph,
    n_cluster_nodes,
    num_walks=100,
    walk_length=10,
    seed=42,
):
    """Generate weighted DeepWalk sequences on the cluster graph."""

    random.seed(seed)
    walks = []
    nodes = list(range(n_cluster_nodes))

    for _ in range(num_walks):
        random.shuffle(nodes)
        for start_node in nodes:
            walk = [start_node]
            while len(walk) < walk_length:
                current = walk[-1]
                neighbors = list(graph.neighbors(current))
                if not neighbors:
                    break

                weights = [
                    graph[current][neighbor]["weight"]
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


def learn_cluster_embeddings(
    walks,
    n_cluster_nodes,
    embedding_dim=16,
    window_size=2,
    seed=42,
    epochs=30,
):
    """Learn skip-gram embeddings from the weighted walks."""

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
    embeddings = np.zeros((n_cluster_nodes, embedding_dim))
    for node in range(n_cluster_nodes):
        if str(node) in model.wv:
            embeddings[node] = model.wv[str(node)]

    return embeddings


def compute_sample_embeddings(membership, cluster_embeddings):
    """Project global cluster embeddings back to spots."""

    return membership @ cluster_embeddings
