# Dataset preparation

This document defines the public data interfaces consumed by TGR-Net. No dataset is downloaded by the repository.

## Configure a data root

All launchers accept a single `DATA_ROOT` directory. The expected layout is:

```text
DATA_ROOT/
├── DomainNet/
│   ├── clipart/<class_name>/...
│   ├── infograph/<class_name>/...
│   ├── painting/<class_name>/...
│   ├── quickdraw/<class_name>/...
│   ├── real/<class_name>/...
│   └── sketch/<class_name>/...
└── DomainCOCO/
    ├── clipart/<class_name>/...
    ├── infograph/<class_name>/...
    ├── painting/<class_name>/...
    ├── quickdraw/<class_name>/...
    ├── real/<class_name>/...
    ├── sketch/<class_name>/...
    ├── train_classes.npy
    ├── val_classes.npy
    └── test_classes.npy
```

Each class-split file is a NumPy array of class-name strings. TGR-Net expects the paper's `100 / 25 / 25` seen, validation, and unseen split for DomainCOCO.

## DomainNet

Download the cleaned DomainNet release from the [official project page](http://ai.bu.edu/M3SDA/). Preserve the six domain names shown above and place class directories directly inside each domain. The repository does not redistribute DomainNet; please follow its original terms of use and cite its source paper.

## DomainCOCO

DomainCOCO is a controlled benchmark constructed from public source data and stylized multi-object scenes. The complete generated image collection is **not** redistributed in this repository.

The construction pipeline will be released in a later update. It will produce the layout above and a manifest describing source assets, target categories, distractors, stylization settings, and split membership. Until then, this document is the stable input contract for the TGR-Net loader; no private server path or temporary download link is required.

## Integrity checks

Before running an experiment, verify that every class in `train_classes.npy`, `val_classes.npy`, and `test_classes.npy` has images for each required domain. The train, validation, and test class sets must be pairwise disjoint.
