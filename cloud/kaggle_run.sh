#!/usr/bin/env bash
# HM-TDF bootstrap/runner for Kaggle.
#
# Single Kaggle cell:
#   !STAGE=all bash <(curl -sL https://raw.githubusercontent.com/Pr17hvi/hm-tdf-vit3/main/cloud/kaggle_run.sh)
#
# Stages:
#   smoke    quick end-to-end check (2 folds, 2 epochs, 100 images/class)
#   prepare  clone + install + extract + subset + rotated copies + rotation pretext
#   train    full training (assumes prepare already ran)
#   all      prepare + train (default)
#
# Knobs (env vars):
#   HM_PER_CLASS=300      images per class kept (0 = use all 5717 images)
#   HM_NUM_EPOCHS=50      epochs per fold
#   HM_FOLD_NUM=5         number of folds
#   HM_WORK_DIR=...       where checkpoints / loss CSVs are written
#   HM_FORCE_PRETRAIN=1   redo the rotation pretext stage

set -euo pipefail

REPO_URL="${HM_REPO_URL:-https://github.com/Pr17hvi/hm-tdf-vit3.git}"
BRANCH="${HM_BRANCH:-main}"
ROOT="${HM_WORK_ROOT:-/kaggle/working}"
REPO="$ROOT/hm-tdf-vit3"
STAGE="${STAGE:-all}"
PER_CLASS="${HM_PER_CLASS:-300}"
PRETRAIN_IMAGES="${HM_PRETRAIN_IMAGES:-900}"
NUM_EPOCHS="${HM_NUM_EPOCHS:-50}"
FOLD_NUM="${HM_FOLD_NUM:-5}"
WORK_DIR="${HM_WORK_DIR:-$ROOT/test_work_dir/}"
LOGDIR="${HM_LOGDIR:-$ROOT/logs}"

log() { printf '[kaggle-run %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

mkdir -p "$LOGDIR"

# --------------------------------------------------------------- code
log "stage=$STAGE repo=$REPO branch=$BRANCH"
if [ -d "$REPO/.git" ]; then
    git -C "$REPO" fetch origin "$BRANCH"
    git -C "$REPO" reset --hard "origin/$BRANCH"
else
    git clone --branch "$BRANCH" "$REPO_URL" "$REPO"
fi
cd "$REPO"
log "commit $(git rev-parse --short HEAD) $(git log -1 --pretty=%s)"

# The Kaggle image already ships torch / torchvision / timm / pandas /
# sklearn / scipy / pillow.  Installing requirements.txt would also pull in
# `d2l`, which pins an old numpy and triggers a multi-minute source build, so
# only install what is actually missing.
if python -c "import torch, torchvision, timm, pandas, numpy, sklearn, scipy, PIL" >/dev/null 2>&1; then
    log "packages ok: $(python -c 'import torch, timm; print("torch", torch.__version__, "| timm", timm.__version__, "| cuda", torch.cuda.is_available(), torch.cuda.device_count())')"
else
    log "installing missing packages"
    python -m pip install --no-input timm scikit-learn scipy pandas pillow \
        > "$LOGDIR/pip.log" 2>&1 || { tail -n 20 "$LOGDIR/pip.log"; exit 1; }
    python -c "import torch, torchvision, timm, pandas, numpy, sklearn, scipy, PIL" \
        || { log "packages still missing, see $LOGDIR/pip.log"; exit 1; }
fi

# --------------------------------------------------------------- data
cd "$REPO/Tongue-FLD"
if [ ! -d Tongue_Images ]; then
    if [ ! -f Tongue_Images.tar.gz ]; then
        log "joining tar parts"
        cat Tongue_Images.tar.gz.* > Tongue_Images.tar.gz
    fi
    log "extracting images"
    tar xzf Tongue_Images.tar.gz
    rm -f Tongue_Images.tar.gz
fi
log "images on disk: $(ls Tongue_Images | wc -l)"

if [ "$PER_CLASS" -gt 0 ] && [ ! -d Tongue_Images_FULL_BACKUP ]; then
    log "reducing dataset to $PER_CLASS images per class"
    python - "$PER_CLASS" <<'PY'
import os
import shutil
import sys

import pandas as pd

per_class = int(sys.argv[1])
shutil.copytree("Tongue_Images", "Tongue_Images_FULL_BACKUP")
shutil.copy("Indicator_and_Label.csv", "Indicator_and_Label_FULL_BACKUP.csv")

df = pd.read_csv("Indicator_and_Label_FULL_BACKUP.csv")
selected = df.groupby("FLD", group_keys=False).apply(
    lambda x: x.sample(n=min(per_class, len(x)), random_state=42))
selected.to_csv("Indicator_and_Label.csv", index=False)

shutil.rmtree("Tongue_Images", ignore_errors=True)
os.makedirs("Tongue_Images", exist_ok=True)
for name in selected["quesid"]:
    shutil.copy(os.path.join("Tongue_Images_FULL_BACKUP", name),
                os.path.join("Tongue_Images", name))
print("[kaggle-run] images:", len(os.listdir("Tongue_Images")),
      "| rows:", len(selected))
PY
fi

cd "$REPO"

# --------------------------------------------------------------- smoke
if [ "$STAGE" = "smoke" ]; then
    log "smoke test: 2 folds x 2 epochs x 100 images/class"
    HM_FOLD_NUM=2 HM_NUM_EPOCHS=2 HM_MAX_PER_CLASS=100 \
        HM_WORK_DIR="$ROOT/smoke/" PYTHONUNBUFFERED=1 \
        python -u main.py 2>&1 | tee "$LOGDIR/smoke.log"
    log "smoke test finished"
    exit 0
fi

# --------------------------------------------------------------- rotations + pretext
if [ ! -d "$REPO/Tongue-FLD/Tongue_Images_rotated/0" ]; then
    log "creating rotated copies (11 angles)"
    python random_rotate_images.py 2>&1 | tail -n 5
fi

if [ ! -f "$REPO/.pretrain_done" ] || [ "${HM_FORCE_PRETRAIN:-0}" = "1" ]; then
    log "rotation pretext training on $PRETRAIN_IMAGES images"
    python - "$PRETRAIN_IMAGES" <<'PY'
import re
import sys
from pathlib import Path

num = int(sys.argv[1])
path = Path("rotate_pre_train.py")
src = path.read_text()
new = re.sub(r"^num_images\s*=\s*\d+.*$", f"num_images = {num}", src,
             count=1, flags=re.M)
path.write_text(new)
print("[kaggle-run] rotate_pre_train num_images ->", num)
PY
    PYTHONUNBUFFERED=1 python -u rotate_pre_train.py 2>&1 | tee "$LOGDIR/pretrain.log"
    touch "$REPO/.pretrain_done"
fi

if [ "$STAGE" = "prepare" ]; then
    log "prepare stage finished"
    exit 0
fi

# --------------------------------------------------------------- full training
log "full training: $FOLD_NUM folds x $NUM_EPOCHS epochs -> $WORK_DIR"
HM_FOLD_NUM="$FOLD_NUM" HM_NUM_EPOCHS="$NUM_EPOCHS" HM_WORK_DIR="$WORK_DIR" \
    PYTHONUNBUFFERED=1 python -u main.py 2>&1 | tee "$LOGDIR/train.log"

log "done. loss curves and checkpoints in $WORK_DIR"
