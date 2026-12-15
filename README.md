# RPC: Relational Retrieval for Generalized Category Discovery

RPC combines known/novel confidence estimates from One-vs-All (OVA) classifiers with (1) confidence-weighted labeled–unlabeled embedding alignment for known-class preservation and (2) relational consistency against known-class classifier prototypes for novel-category discovery.

![Figure 1. Overview of RPC](assets/rpc_figure1.png)

## Requirements and setup

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

Set dataset and experiment output paths in `config.py`. Prepare the datasets and class splits expected by the corresponding loaders under `data/` before training.

## Training

The repository includes an RPC-specific CUB example:

```bash
bash scripts/run_rpc_cub.sh
```

For other datasets, use their launch scripts as starting points and confirm that dataset paths, class splits, RPC weights, and all other hyperparameters. 

## Acknowledge

The training framework is based on the SimGCD codebase for generalized category discovery. 