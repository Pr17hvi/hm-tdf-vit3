$ErrorActionPreference = 'Stop'

# Generates cloud/HM_TDF_Kaggle.ipynb: a thin Kaggle notebook that drives
# cloud/kaggle_run.sh from the fork, mirroring the reference notebook
# (clone -> extract -> 300/class subset -> rotated copies -> pretext -> train).

$raw = 'https://raw.githubusercontent.com/Pr17hvi/hm-tdf-vit3/main/cloud/kaggle_run.sh'

function CodeCell([string]$text) {
    return @{
        cell_type = 'code'
        metadata = @{}
        execution_count = $null
        outputs = @()
        source = $text
    }
}

function MdCell([string]$text) {
    return @{
        cell_type = 'markdown'
        metadata = @{}
        source = $text
    }
}

$cells = @()

$cells += MdCell @'
# HM-TDF (updated) on Kaggle

TinyViT + KAN with the adapted KAN spline grids and the BMI / WHtR / WHR
indicator features.

**Before running:** `Settings -> Accelerator -> GPU T4 x2`, then *Run All*.

Pipeline (same as the reference notebook): clone the fork, extract the 19
image tar parts, keep 300 images per class, build the 11 rotated copies, run
the rotation pretext stage, then 5-fold training.
'@

$cells += MdCell @'
## 1. Smoke test

2 folds x 2 epochs x 100 images/class. Takes a few minutes and verifies the
12 indicator features, the KAN grid adaptation and a full train/validate pass.
'@

$cells += CodeCell "!STAGE=smoke bash <(curl -sL $raw)"

$cells += MdCell @'
## 2. Full run

5 folds x 50 epochs on 300 images/class. Set `HM_PER_CLASS=0` to train on all
5,717 images instead, or lower `HM_NUM_EPOCHS` for a shorter run.
'@

$cells += CodeCell "!STAGE=all HM_PER_CLASS=300 HM_NUM_EPOCHS=50 bash <(curl -sL $raw)"

$cells += MdCell @'
## 3. Results
'@

$cells += CodeCell @'
import glob
import pandas as pd

for path in sorted(glob.glob("/kaggle/working/test_work_dir/fold_*_train_and_valid_lose.csv")):
    df = pd.read_csv(path)
    print(f"{path}: {len(df)} epochs, best valid loss {df['valid_lose'].min():.4f}")
'@

$nb = @{
    cells = $cells
    metadata = @{
        kernelspec = @{
            display_name = 'Python 3'
            language = 'python'
            name = 'python3'
        }
        language_info = @{
            name = 'python'
        }
    }
    nbformat = 4
    nbformat_minor = 5
}

$json = $nb | ConvertTo-Json -Depth 20
$out = Join-Path $PSScriptRoot 'HM_TDF_Kaggle.ipynb'
Set-Content -Path $out -Value $json -Encoding UTF8
Write-Host "Wrote $out ($([math]::Round((Get-Item $out).Length/1KB,1)) KB, $($cells.Count) cells)"
