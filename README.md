# TGR-Net: Text-Guided Rectification for Realistic Universal Cross-Domain Retrieval

[![Conference](https://img.shields.io/badge/CIKM-2026-1f6feb.svg)](https://doi.org/10.1145/3799682.3840693)
[![Paper](https://img.shields.io/badge/Paper-DOI-8a2be2.svg)](https://doi.org/10.1145/3799682.3840693)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code for the CIKM 2026 paper [**Prompt Contamination in Realistic Universal Cross-Domain Retrieval: Diagnosis and Text-Guided Rectification**](https://doi.org/10.1145/3799682.3840693).

> **Release status.** This repository contains the official TGR-Net implementation and paper configurations. Final trained checkpoints are not released. DomainCOCO is a controlled benchmark and its complete generated data are not redistributed; its full construction pipeline will be added in a follow-up release.

![TGR-Net framework](assets/tgrnet-architecture.png)

## Overview

Universal Cross-Domain Retrieval (UCDR) must generalize to both unseen domains and unseen categories. In cluttered multi-object scenes, visually salient but irrelevant objects can contaminate the candidate tokens used to construct instance-adaptive prompts. We call this failure mode **prompt contamination**.

TGR-Net reduces this effect before prompt generation. During training, a text-guided teacher learns target-consistent token rectification and transfers it to a class-agnostic student through a learnable null token. At inference time, the student performs label-free rectification; multi-scale feature fusion and gallery-side refinement are optional accuracy-oriented components.

## Highlights

- **DomainCOCO**, a controlled benchmark for target-centric UCDR under multi-object clutter and stylized domain shifts.
- **Text-Guided Rectification (TGR)** to regulate candidate visual evidence before prompt synthesis.
- **Candidate Prompt Purification (CPP)** to construct instance-adaptive prompts from rectified features.
- **Label-free inference** through a distilled null-token student, with optional multi-scale and gallery-side refinement.

## Results reported in the paper

All figures below are reported in the camera-ready paper; this repository does not claim that they were reproduced in the current environment.

On the primary **DomainCOCO Unseen Gallery** protocol, TGR-Net improves over the DePro baseline by an average of **+3.2 nDCG@200**, **+2.5 mAP@200**, and **+2.5 Prec@200**. DomainNet is included as a conventional object-centric reference setting.

| Protocol | Baseline | TGR-Net | Reported observation |
| --- | --- | --- | --- |
| DomainCOCO, Unseen Gallery | DePro | TGR-Net | Consistent average gains in nDCG@200, mAP@200, and Prec@200 |
| DomainCOCO, Clipart query ablation | 46.49 / 39.68 / 31.20 | **49.32 / 41.67 / 33.48** | nDCG@200 / mAP@200 / Prec@200 |
| DomainNet | DePro | TGR-Net | Modest, consistent gains under the standard UCDR protocol |

## Installation

The paper configuration uses Python 3.10, PyTorch, and a CUDA-capable NVIDIA GPU. Create an isolated environment, install a PyTorch build appropriate for your CUDA driver, then install the remaining packages:

```bash
git clone https://github.com/YUEcjy13/TGR-Net.git
cd TGR-Net

conda env create -f environment.yml
conda activate tgr-net
pip install -r requirements.txt
```

The commands are documented paper configurations and are not executed as part of this release preparation.

## Data preparation

See [DATASET.md](DATASET.md) for expected directory layouts and the public DomainNet source.

- **DomainNet:** download from its [official project page](http://ai.bu.edu/M3SDA/), then arrange the six domains under the configured data root.
- **DomainCOCO:** the complete generated dataset is not redistributed. The expected image tree, class splits, and manifest interface are documented so that the forthcoming construction pipeline produces a stable input format.

## Paper configurations

Set the data root once, then run the provided launchers from the repository root:

```bash
export DATA_ROOT=/absolute/path/to/data

# Paper configuration: DomainCOCO baseline and TGR-Net
bash scripts/run_domaincoco_baseline.sh
bash scripts/run_domaincoco_tgr.sh

# Paper configuration: DomainNet baseline and TGR-Net
bash scripts/run_domainnet_baseline.sh
bash scripts/run_domainnet_tgr.sh
```

Logs and checkpoints are written to `outputs/` by default. Use `--output_dir` to redirect them. The launchers intentionally do not download data or checkpoints.

## Repository layout

```text
assets/                 # Paper figure used in this README
clip/                   # CLIP implementation and tokenizer resources
scripts/                # Paper-configuration launchers and static checks
src/algos/tgr/          # TGR-Net, trainer, and legacy-compatible launchers
src/data/               # DomainNet and DomainCOCO dataset adapters
src/losses/             # Training objectives
src/utils/              # Retrieval metrics, logging, and utilities
```

## Citation

If you find this repository useful, please cite:

```bibtex
@inproceedings{chen2026tgrnet,
  title     = {Prompt Contamination in Realistic Universal Cross-Domain Retrieval: Diagnosis and Text-Guided Rectification},
  author    = {Jiangyue Chen and Li Yao and Yuanyang Zhang and Xinwei Li},
  booktitle = {Proceedings of the ACM International Conference on Information and Knowledge Management},
  year      = {2026},
  doi       = {10.1145/3799682.3840693}
}
```

## Acknowledgements and license

TGR-Net builds on prior work in CLIP-based prompt learning and UCDR, including CLIP, ProS, and DePro. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and licensing notes. New TGR-Net code is released under the [MIT License](LICENSE); third-party components remain subject to their original licenses.
