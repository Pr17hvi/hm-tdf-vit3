#!/usr/bin/env bash
# HM-TDF bootstrap/runner for Kaggle.
#
# Single Kaggle cell:
#   !STAGE=all bash <(curl -sL https://raw.githubusercontent.com/Pr17hvi/hm-tdf-vit3/main/cloud/kaggle_run.sh)
#
# Stages:
#   smoke    quick end-to-end check (2 folds, 2 epochs, 100 images/class)
#   prepare  clone + extract + subset + rotated copies + rotation pretext
#   train    full training (assumes prepare already ran)
#   all      prepare + train (default)
#
# Knobs (env vars):
#   HM_PER_CLASS=300      images per class kept (0 = use all 5717 images)
#   HM_NUM_EPOCHS=50      epochs per fold for the main training
#   HM_FOLD_NUM=5         number of folds
#   HM_PRETRAIN_EPOCHS=5  epochs for the (single fold) rotation pretext
#   HM_SKIP_PRETRAIN=1    skip the rotation pretext (default; see note below)
#   HM_WORK_DIR=...       where checkpoints / loss CSVs are written
#   HM_FORCE_PRETRAIN=1   redo the rotation pretext stage
#
# Note on the pretext stage: rotate_pre_train.py builds models/Mffkan_RotatePre,
# whose image encoder is the legacy KAN-CNN.  main.py uses TinyViT, so the
# pretext checkpoint contributes zero tensors to the downstream model (the
# shipped checkpoint has always loaded 0 tensors too).  Training it costs
# hours on a T4 for no benefit, so it is skipped unless HM_SKIP_PRETRAIN=0.

set -euo pipefail

REPO_URL="${HM_REPO_URL:-https://github.com/Pr17hvi/hm-tdf-vit3.git}"
BRANCH="${HM_BRANCH:-main}"
ROOT="${HM_WORK_ROOT:-/kaggle/working}"
REPO="$ROOT/hm-tdf-vit3"
STAGE="${STAGE:-all}"
PER_CLASS="${HM_PER_CLASS:-300}"
PRETRAIN_IMAGES="${HM_PRETRAIN_IMAGES:-900}"
PRETRAIN_FOLDS="${HM_PRETRAIN_FOLDS:-1}"
PRETRAIN_EPOCHS="${HM_PRETRAIN_EPOCHS:-5}"
NUM_EPOCHS="${HM_NUM_EPOCHS:-50}"
FOLD_NUM="${HM_FOLD_NUM:-5}"
WORK_DIR="${HM_WORK_DIR:-$ROOT/test_work_dir/}"
LOGDIR="${HM_LOGDIR:-$ROOT/logs}"
PRETRAIN_DIR="${HM_PRETRAIN_DIR:-$ROOT/pretrained}"
PRETRAIN_FILE="$PRETRAIN_DIR/pre_rotate_params.params"

log() { printf '[kaggle-run %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }

mkdir -p "$LOGDIR" "$PRETRAIN_DIR"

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

# Indicator_and_Label.csv is tracked by git, so the `git reset --hard` above
# restores the full 5717-row file on every run.  Keep a pristine copy of both
# the CSV and the images and rebuild the working subset every time, otherwise
# the CSV and the image folder drift apart and the loaders die on missing files.
if [ ! -d Tongue_Images_FULL_BACKUP ]; then
    log "backing up the full image set"
    cp -r Tongue_Images Tongue_Images_FULL_BACKUP
fi
if [ ! -f Indicator_and_Label_FULL_BACKUP.csv ]; then
    cp Indicator_and_Label.csv Indicator_and_Label_FULL_BACKUP.csv
fi

if [ "$PER_CLASS" -gt 0 ]; then
    log "rebuilding subset: $PER_CLASS images per class"
    python - "$PER_CLASS" <<'PY'
import os
import shutil
import sys

import pandas as pd

per_class = int(sys.argv[1])
df = pd.read_csv("Indicator_and_Label_FULL_BACKUP.csv")
selected = df.groupby("FLD", group_keys=False).apply(
    lambda x: x.sample(n=min(per_class, len(x)), random_state=42))

shutil.rmtree("Tongue_Images", ignore_errors=True)
os.makedirs("Tongue_Images", exist_ok=True)
for name in selected["quesid"]:
    shutil.copy(os.path.join("Tongue_Images_FULL_BACKUP", name),
                os.path.join("Tongue_Images", name))
selected.to_csv("Indicator_and_Label.csv", index=False)
print("[kaggle-run] subset images:", len(os.listdir("Tongue_Images")),
      "| subset csv rows:", len(selected))
PY
fi

cd "$REPO"

# --------------------------------------------------------------- smoke
if [ "$STAGE" = "smoke" ]; then
    log "smoke test: 2 folds x 2 epochs x 100 images/class"
    HM_FOLD_NUM=2 HM_NUM_EPOCHS=2 HM_MAX_PER_CLASS=100 \
        HM_WORK_DIR="$ROOT/smoke/" PYTHONUNBUFFERED=1 \
        python -u main.py 2>&1 | stdbuf -oL tee "$LOGDIR/smoke.log"
    log "smoke test finished"
    exit 0
fi

# --------------------------------------------------------------- rotations + pretext
IMG_COUNT=$(ls "$REPO/Tongue-FLD/Tongue_Images" | wc -l)
ROT_DIR="$REPO/Tongue-FLD/Tongue_Images_rotated"
if [ "${HM_SKIP_PRETRAIN:-1}" = "1" ]; then
    log "rotation pretext skipped (HM_SKIP_PRETRAIN=1)"
elif [ ! -d "$ROT_DIR/0" ] || [ "$(ls "$ROT_DIR/0" | wc -l)" != "$IMG_COUNT" ]; then
    log "creating rotated copies (11 angles) for $IMG_COUNT images"
    rm -rf "$ROT_DIR"
    python random_rotate_images.py 2>&1 | tail -n 3
fi

if [ "${HM_SKIP_PRETRAIN:-1}" != "1" ] && { [ ! -f "$PRETRAIN_FILE" ] || [ "${HM_FORCE_PRETRAIN:-0}" = "1" ]; }; then
    log "rotation pretext: $PRETRAIN_FOLDS fold(s) x $PRETRAIN_EPOCHS epochs on $PRETRAIN_IMAGES images"
    rm -f "$PRETRAIN_FILE"
    python - "$PRETRAIN_IMAGES" "$PRETRAIN_FILE" "$PRETRAIN_FOLDS" "$PRETRAIN_EPOCHS" <<'PY'
import re
import sys
from pathlib import Path

num, out, folds, epochs = (int(sys.argv[1]), sys.argv[2],
                           int(sys.argv[3]), int(sys.argv[4]))
path = Path("rotate_pre_train.py")
src = path.read_text()
src = re.sub(r"^num_images\s*=\s*\d+.*$", f"num_images = {num}", src,
             count=1, flags=re.M)
src = re.sub(r"^fold_num\s*=\s*\d+.*$", f"fold_num = {folds}", src,
             count=1, flags=re.M)
src = re.sub(r"^num_epochs\s*=\s*\d+.*$", f"num_epochs = {epochs}", src,
             count=1, flags=re.M)
src = re.sub(r"^pre_rorate_file_name\s*=\s*.*$", f"pre_rorate_file_name = {out!r}",
             src, count=1, flags=re.M)
path.write_text(src)
print("[kaggle-run] pretext:", num, "images,", folds, "folds,", epochs,
      "epochs ->", out)
PY
    PYTHONUNBUFFERED=1 python -u rotate_pre_train.py 2>&1 | stdbuf -oL tee "$LOGDIR/pretrain.log"
fi

if [ "$STAGE" = "prepare" ]; then
    log "prepare stage finished"
    exit 0
fi

# --------------------------------------------------------------- full training
log "full training: $FOLD_NUM folds x $NUM_EPOCHS epochs -> $WORK_DIR"
HM_FOLD_NUM="$FOLD_NUM" HM_NUM_EPOCHS="$NUM_EPOCHS" HM_WORK_DIR="$WORK_DIR" \
    HM_PRE_ROTATE_FILE="$PRETRAIN_FILE" PYTHONUNBUFFERED=1 \
    python -u main.py 2>&1 | stdbuf -oL tee "$LOGDIR/train.log"

log "done. loss curves and checkpoints in $WORK_DIR"
