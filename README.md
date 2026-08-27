# AGREE

AGREE is an adaptive graph reconciliation framework for ensemble spatial domain
identification in spatial transcriptomics. It treats clusters from heterogeneous
base partitions as candidate spatial-domain hypotheses and reconciles them
through unsupervised reliability calibration, dual-view relational fusion,
higher-order domain-context modeling, membership-mediated spot projection, and
resolution-aware spatial refinement.

## Installation

```bash
git clone https://github.com/CSUBioGroup/AGREE.git
cd AGREE
pip install -r requirements.txt
```

For editable installation:

```bash
pip install -e .
```

## Requirements

Core package versions used in the project environment are listed below.

```text
python==3.8.20
anndata==0.9.2
scanpy==1.9.6
numpy==1.24.3
pandas==2.0.3
scipy==1.10.1
scikit-learn==1.3.2
networkx==3.1
gensim==4.3.3
matplotlib==3.7.5
jupyterlab==4.3.5
```

Install the Python dependencies with:

```bash
pip install -r requirements.txt
```

## Package Structure

```text
AGREE/
|-- config.py     Representation and domain-context parameters
|-- model.py      Reliability calibration, relational fusion, and context modeling
|-- utils.py      Partition encoding, consensus formation, and spatial refinement
|-- AGREE.py      Adaptive graph reconciliation workflow and progress logging
|-- __init__.py   Public package interface
```

## Quick Start

```python
from AGREE import AGREEConfig, run_agree

agree_labels = run_agree(
    base_labels_list,
    n_clusters,
    spatial_coords=spatial,
    config=AGREEConfig(),
    method_names=method_names,
)
```

## Download Data

The datasets used by AGREE are available from
[Zenodo](https://zenodo.org/records/21522593).

## Tutorial

For step-by-step instructions on installing, running, and reproducing AGREE,
see the [official documentation](https://agree.readthedocs.io/en/latest/index.html).

## Online Platform

The [AGREE Online Platform](https://agree.csuligroup.com) provides direct
access to AGREE and allows users to experience its adaptive graph reconciliation
and spatial-domain analysis capabilities without a local installation.

## Compared Methods

The following spatial-domain identification and ensemble methods were used for
performance benchmarking.

### Base Spatial Clustering Methods

- [BASS](https://github.com/zhengli09/BASS)
- [SpatialPCA](https://github.com/shangll123/SpatialPCA)
- [GraphST](https://github.com/JinmiaoChenLab/GraphST)
- [STAGATE](https://github.com/zhanglabtools/STAGATE)
- [conST](https://github.com/ys-zong/conST)
- [DeepST](https://github.com/JiangBioLab/DeepST)
- [SpaceFlow](https://github.com/hongleir/SpaceFlow)
- [CCST](https://github.com/xiaoyeye/CCST)
- [SpaGCN](https://github.com/jianhuupenn/SpaGCN)

### Competing Ensemble Methods

- [EnSDD](https://doi.org/10.1038/s42003-024-07001-y)
- [SpatialESD](https://doi.org/10.1002/advs.202520912)
- [STCC](https://doi.org/10.1101/gr.280031.124)

## Citation

Citation information will be updated after manuscript publication.

## License

This project is released under the MIT License.
