"""Main AGREE consensus-clustering workflow."""

import time

from .config import AGREEConfig
from .utils import (
    _prepare_labels,
    build_cluster_graph,
    cluster_sample_embeddings,
    compute_partition_weights,
    compute_sample_embeddings,
    fix_seed,
    generate_weighted_walks,
    learn_cluster_embeddings,
    refine_labels,
)


def run_agree(
    labels_list,
    n_clusters,
    spatial_coords=None,
    config=None,
    method_names=None,
    return_details=False,
    verbose=True,
):
    # Run the complete AGREE consensus clustering workflow.

    start_time = time.perf_counter()
    config = config or AGREEConfig()
    labels_list = list(labels_list)
    fix_seed()

    if method_names is None:
        method_names = [
            "Partition {}".format(index)
            for index in range(len(labels_list))
        ]
    elif len(method_names) != len(labels_list):
        raise ValueError(
            "method_names must match the number of partitions."
        )

    if verbose:
        print("AGREE consensus clustering")
        print("Samples: {}".format(len(labels_list[0])))
        print("Base partitions: {}".format(len(labels_list)))
        print()
        print("[1/6] Encoding base partitions")

    encoded_labels = _prepare_labels(labels_list)

    if verbose:
        print("[2/6] Computing partition weights")

    partition_weights = compute_partition_weights(
        encoded_labels
    )

    if verbose:
        label_width = max(
            len(str(name)) for name in method_names
        ) + 1
        for name, weight in zip(
            method_names,
            partition_weights,
        ):
            print(
                "  {name:<{width}} {weight:.4f}".format(
                    name=str(name) + ":",
                    width=label_width,
                    weight=weight,
                )
            )
        print()
        print("[3/6] Building cluster association graph")

    graph, membership, n_cluster_nodes = build_cluster_graph(
        encoded_labels,
        partition_weights,
        spatial_coords=spatial_coords,
    )

    if verbose:
        print("  Cluster nodes: {}".format(n_cluster_nodes))
        print()
        print("[4/6] Generating weighted random walks")

    walks = generate_weighted_walks(
        graph,
        n_cluster_nodes,
        walk_length=config.walk_length,
    )

    if verbose:
        print("  Walks: {}".format(len(walks)))
        print("  Walk length: {}".format(config.walk_length))
        print()
        print("[5/6] Learning DeepWalk embeddings")

    cluster_embeddings = learn_cluster_embeddings(
        walks,
        n_cluster_nodes,
        embedding_dim=config.embedding_dim,
        window_size=config.window_size,
    )
    sample_embeddings = compute_sample_embeddings(
        membership,
        cluster_embeddings,
    )

    if verbose:
        print(
            "  Cluster embedding shape: {}".format(
                cluster_embeddings.shape
            )
        )
        print(
            "  Spot embedding shape: {}".format(
                sample_embeddings.shape
            )
        )
        print()
        print(
            "[6/6] Consensus clustering and spatial refinement"
        )

    consensus_labels = cluster_sample_embeddings(
        sample_embeddings,
        n_clusters,
    )

    if spatial_coords is not None:
        consensus_labels = refine_labels(
            consensus_labels,
            spatial_coords,
        )

    if verbose:
        elapsed_time = time.perf_counter() - start_time
        print()
        print(
            "AGREE completed in {:.2f} seconds".format(
                elapsed_time
            )
        )

    if not return_details:
        return consensus_labels

    details = {
        "partition_weights": partition_weights,
        "n_cluster_nodes": n_cluster_nodes,
        "n_graph_edges": graph.number_of_edges(),
        "n_walks": len(walks),
        "config": config,
    }
    return consensus_labels, details
