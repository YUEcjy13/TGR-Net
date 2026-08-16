#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the directory containing DomainCOCO/}"
OUTPUT_DIR="${OUTPUT_DIR:-"${REPO_ROOT}/outputs"}"

python -u "${REPO_ROOT}/src/algos/tgr/main.py" \
  --code_path "${REPO_ROOT}" --dataset DomainCOCO --dataset_path "${DATA_ROOT}" --output_dir "${OUTPUT_DIR}" \
  --clip_backbone "ViT-B/32" --image_size 224 --text DCoOp --textNumTokens 1 --vptNumTokens 4 --generator_layer 2 \
  --ln_trick --decouple --triplet --epochs 20 --early_stop 5 --batch_size 60 --lr 1e-4 --num_workers 8 \
  --seen_domain sketch --holdout_domain clipart --gallery_domain real --include_auxillary_domains 1 \
  --rectify_beta 0.3 --disable_beta_warmup --text_dropout_rate 0.5 --enable_consistency --consistency_weight 10.0 \
  --test_pseudo_label --test_multiscale --gallery_beta 0.3 --log_name domaincoco_tgr
