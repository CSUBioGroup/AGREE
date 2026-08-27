"""End-to-end AGREE adaptive graph reconciliation workflow."""

import time

from .config import AGREEConfig
from .model import (
    calibrate_partition_reliability,
    construct_reconciliation_graph,
    generate_weighted_domain_walks,
    learn_candidate_domain_representations,
    project_reconciled_spot_representations,
)
from .utils import (
    apply_resolution_aware_spatial_refinement,
    encode_base_partitions,
    fix_seed,
    form_consensus_domains,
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
    """Reconcile base partitions into unified spatial domains with AGREE."""

    start_time = time.perf_counter()
    config = config or AGREEConfig()
    base_partitions = list(labels_list)
    fix_seed()

    if method_names is None:
        method_names = [
            "Partition {}".format(index)
            for index in range(len(base_partitions))
        ]
    elif len(method_names) != len(base_partitions):
        raise ValueError(
            "method_names must match the number of partitions."
        )

    if verbose:
        print("AGREE adaptive graph reconciliation")
        print("Spots: {}".format(len(base_partitions[0])))
        print("Base partitions: {}".format(len(base_partitions)))
        print()
        print(
            "[1/5] Unsupervised reliability calibration and "
            "candidate-domain association encoding"
        )

    encoded_partitions = encode_base_partitions(base_partitions)
    reliability_weights = calibrate_partition_reliability(
        encoded_partitions
    )

    if verbose:
        label_width = max(
            len(str(name)) for name in method_names
        ) + 1
        for name, weight in zip(method_names, reliability_weights):
            print(
                "  {name:<{width}} {weight:.4f}".format(
                    name=str(name) + ":",
                    width=label_width,
                    weight=weight,
                )
            )
        print()
        print(
            "[2/5] Dual-view relational fusion and reconciliation "
            "graph construction"
        )

    (
        reconciliation_graph,
        candidate_domain_association,
        n_candidate_domains,
    ) = construct_reconciliation_graph(
        encoded_partitions,
        reliability_weights,
        spatial_coords=spatial_coords,
    )

    if verbose:
        print(
            "  Candidate-domain nodes: {}".format(
                n_candidate_domains
            )
        )
        print()
        print("[3/5] Higher-order domain-context modeling")

    walks = generate_weighted_domain_walks(
        reconciliation_graph,
        n_candidate_domains,
        walk_length=config.walk_length,
    )
    candidate_domain_representations = (
        learn_candidate_domain_representations(
            walks,
            n_candidate_domains,
            embedding_dim=config.embedding_dim,
            window_size=config.window_size,
        )
    )

    if verbose:
        print("  Weighted walks: {}".format(len(walks)))
        print("  Walk length: {}".format(config.walk_length))
        print(
            "  Candidate-domain representation shape: {}".format(
                candidate_domain_representations.shape
            )
        )
        print()
        print(
            "[4/5] Membership-mediated spot projection and "
            "consensus formation"
        )

    spot_representations = project_reconciled_spot_representations(
        candidate_domain_association,
        candidate_domain_representations,
    )
    initial_consensus_domains = form_consensus_domains(
        spot_representations,
        n_clusters,
    )

    if verbose:
        print(
            "  Reconciled spot representation shape: {}".format(
                spot_representations.shape
            )
        )
        print()
        print("[5/5] Resolution-aware spatial refinement")

    reconciled_domains = initial_consensus_domains
    if spatial_coords is not None:
        reconciled_domains = apply_resolution_aware_spatial_refinement(
            initial_consensus_domains,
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
        return reconciled_domains

    details = {
        "reliability_weights": reliability_weights,
        "n_candidate_domains": n_candidate_domains,
        "n_reconciliation_edges": (
            reconciliation_graph.number_of_edges()
        ),
        "n_walks": len(walks),
        "config": config,
    }
    return reconciled_domains, details
