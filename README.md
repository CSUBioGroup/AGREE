# AGREE

AGREE (Aggregated Graph-based Refinement for Enhanced Ensemble Clustering in
Spatial Transcriptomics) integrates multiple spatial-domain partitions using
quality-aware graph construction, weighted DeepWalk embeddings, consensus
clustering, and spatial label refinement.

## Installation

    git clone https://github.com/CSUBioGroup/AGREE.git
    cd AGREE
    pip install -r requirements.txt

For editable installation:

    pip install -e .

## Package structure

    AGREE/
    |-- config.py     Public model configuration
    |-- utils.py      Graph, embedding, clustering, and refinement utilities
    |-- model.py      Main AGREE workflow and progress logging
    |-- __init__.py   Public package interface

The public configuration intentionally exposes only three parameters:

    from AGREE import AGREEConfig

    config = AGREEConfig(
        embedding_dim=16,
        walk_length=10,
        window_size=2,
    )

## Quick start

    from AGREE import AGREEConfig, run_agree

    agree_labels = run_agree(
        base_labels_list,
        n_clusters,
        spatial_coords=spatial,
        config=AGREEConfig(),
        method_names=method_names,
    )

## Reproduction notebooks

- notebooks/01_AGREE_model.ipynb presents the complete modular implementation.
- notebooks/02_DLPFC_151671_tutorial.ipynb reproduces AGREE on DLPFC slice
  151671, reports ARI, NMI, COM, and HOM, and visualizes Ground Truth and
  AGREE using plt.show().

The tutorial reads the BASS, SpatialPCA, GraphST, STAGATE, conST, DeepST,
spaceflow, CCST, and SpaGCN partitions from the prepared AnnData object.

## Reference result

Using the documented myenv environment and DLPFC slice 151671:

    ARI: 0.8550
    NMI: 0.7838
    COM: 0.7858
    HOM: 0.7819

## Citation

Citation information will be updated after manuscript publication.

## License

This project is released under the MIT License.
