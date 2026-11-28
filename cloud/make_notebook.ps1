$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$main = (Get-Content -Raw (Join-Path $root 'main.py')) -replace "`r`n", "`n"
$mffkan = (Get-Content -Raw (Join-Path $root 'models\Mffkan.py')) -replace "`r`n", "`n"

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
# HM-TDF on Google Colab

This notebook runs the modified HM-TDF pipeline (TinyViT + KAN + BMI/WHtR/WHR) on a Colab GPU.

**Before running:** `Runtime -> Change runtime type -> T4 GPU`.

What it does:
1. Clones the public fork (which contains the Tongue-FLD dataset parts).
2. Overwrites `main.py` and `models/Mffkan.py` with the modified versions.
3. Extracts the 5,717 tongue images.
4. Runs a quick smoke test, then the full 5-fold training.
'@

$cells += CodeCell @'
# 1. Environment check
!nvidia-smi
import sys, torch, torchvision
print("Python:", sys.version.split()[0])
print("torch:", torch.__version__, "| torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
'@

$cells += CodeCell @'
# 2. Clone the public fork (code + dataset parts)
%cd /content
!rm -rf hm-tdf-vit3
!git clone --depth 1 https://github.com/roshanx7/hm-tdf-vit3.git
%cd /content/hm-tdf-vit3
!ls -lh
'@

$cells += CodeCell ("%%writefile main.py`n" + $main)

$cells += CodeCell ("%%writefile models/Mffkan.py`n" + $mffkan)

$cells += CodeCell @'
# 3. Extract the dataset (19 parts -> Tongue_Images/)
%cd /content/hm-tdf-vit3/Tongue-FLD
!cat Tongue_Images.tar.gz.* > Tongue_Images.tar.gz
!tar -xzf Tongue_Images.tar.gz
!rm -f Tongue_Images.tar.gz
%cd /content/hm-tdf-vit3
import os
print("Extracted images:", len(os.listdir("Tongue-FLD/Tongue_Images")))
'@

$cells += CodeCell @'
# 4. Dependencies (Colab already has torch/torchvision)
!pip install -q timm
'@

$cells += CodeCell @'
# 5. Smoke test: 2 folds, 1 epoch, 30 samples per class
#    Verifies the new features and KAN grid updates before the long run.
%cd /content/hm-tdf-vit3
!HM_FOLD_NUM=2 HM_NUM_EPOCHS=1 HM_MAX_PER_CLASS=30 HM_WORK_DIR=/content/smoke_work_dir/ python main.py
'@

$cells += CodeCell @'
# 6. Full run: 5 folds, 50 epochs (long; keep this tab open)
%cd /content/hm-tdf-vit3
!HM_FOLD_NUM=5 HM_NUM_EPOCHS=50 HM_WORK_DIR=/content/work_dir/ python main.py
'@

$cells += CodeCell @'
# 7. (Optional) Shorter full run if the Colab session is limited
%cd /content/hm-tdf-vit3
!HM_FOLD_NUM=5 HM_NUM_EPOCHS=20 HM_WORK_DIR=/content/work_dir_20ep/ python main.py
'@

$cells += MdCell @'
## Notes

- The scripts auto-detect CUDA (`HM_DEVICE` defaults to `cuda` when available).
- Useful overrides: `HM_NUM_EPOCHS`, `HM_FOLD_NUM`, `HM_MAX_PER_CLASS`,
  `HM_BATCH_SIZE`, `HM_IMAGES_PER_GPU`, `HM_LR`, `HM_SEED`, `HM_WORK_DIR`.
- The rotation pretext is intentionally skipped: the shipped
  `pre_rotate_params.params` was trained for the old CNNKAN encoder and does
  not transfer to TinyViT (it loads as a no-op with `strict=False`).
- The full run writes checkpoints and `train_and_valid_lose.csv` per fold
  under `HM_WORK_DIR`.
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
        colab = @{
            provenance = @()
        }
    }
    nbformat = 4
    nbformat_minor = 5
}

$json = $nb | ConvertTo-Json -Depth 20
$out = Join-Path $PSScriptRoot 'HM_TDF_Colab.ipynb'
Set-Content -Path $out -Value $json -Encoding UTF8
Write-Host "Wrote $out ($([math]::Round((Get-Item $out).Length/1KB,1)) KB)"
