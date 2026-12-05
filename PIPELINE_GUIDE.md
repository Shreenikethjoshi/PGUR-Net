# PGUR-Net: Complete Codebase & Pipeline Usage Guide

This document explains **every Python file** in this repository and walks through the **exact end-to-end workflow** — from base pre-training on synthetic RSUIGM data (`train.py`), to real-world fine-tuning (`train_mixed_real.py` / `train_uieb.py`), to restoring images with the fine-tuned mixed model (`test.py`), computing quantitative/non-reference metrics (`eval_metrics.py`), and generating comparison figures (`gen_grid.py`).

---

## Table of Contents
1. [End-to-End Workflow Overview](#1-end-to-end-workflow-overview)
2. [File-by-File Reference](#2-file-by-file-reference)
   - [`config.py`](#configpy)
   - [`model/modules.py`](#modelmodulespy)
   - [`model/phyrestore_net.py`](#modelphyrestore_netpy)
   - [`model/losses.py`](#modellossespy)
   - [`data/dataset.py`](#datadatasetpy)
   - [`train.py`](#trainpy)
   - [`train_mixed_real.py`](#train_mixed_realpy)
   - [`train_uieb.py`](#train_uiebpy)
   - [`test.py` & `test2.py`](#testpy--test2py)
   - [`eval_metrics.py`](#eval_metricspy)
   - [`gen_grid.py`](#gen_gridpy)
3. [Step-by-Step Usage Walkthrough](#3-step-by-step-usage-walkthrough)
4. [Important Notes & Output Naming Conventions](#4-important-notes--output-naming-conventions)

---

## 1. End-to-End Workflow Overview

```text
  [Pretrained Frozen Estimators]
   - beta_d_epoch_35.pth  (EfficientNet-B3 -> beta, d)
   - kd_binf_epoch_110.pth (EfficientNet-B3 -> Kd, B_inf)
   - Depth-Anything-V2     (local HuggingFace depth model -> z)
               |
               v
  [Step 1: Base Pre-Training on RSUIGM]  --->  python train.py
   - Phase 1 (Epochs 1-50): Encoder frozen, Decoder trained
   - Phase 2 (Epochs 51-150): Full network fine-tuned
   - Output: <SAVE_DIR>/checkpoints/best_model.pth
               |
       +-------+---------------------------------------+
       |                                               |
       v                                               v
  [Step 2A: Supervised Mixed Fine-Tuning]         [Step 2B: Unsupervised Domain Adaptation]
   python train_mixed_real.py                      python train_uieb.py
   - 50% UIEB + 50% LSUI paired data               - Raw UIEB only (no GT needed for training)
   - Low LR (5e-6) + grad clip (0.5)               - Physics re-composition + TV loss
   - Output: <SAVE_DIR>/mixed_real/                - Output: <SAVE_DIR>/uda_uieb/
             mixed_best_model1.pth                           uda_best_model.pth
               |
               v
  [Step 3: Restoration & Paired Evaluation]  --->  python test.py --checkpoint .../mixed_best_model1.pth
   - Modes: single | folder | evaluate (RSUIGM) | evaluate_paired (EUVP/UIEB/LSUI)
   - Saves restored_<name>.png + vis_<name>.png + metrics.csv
               |
               v
  [Step 4: Multi-Method Benchmarking]        --->  python eval_metrics.py
   - Evaluates uwcnn, deep_wavenet, ours folders
   - Outputs metrics_results.csv (UCIQE, UIQM, CCF) & reference_metrics_results.csv (PSNR, SSIM)
               |
               v
  [Step 5: Visual Comparison Grids]          --->  python gen_grid.py
   - Creates 5x3 PDF + PNG grids for Input, Deep-WaveNet, UWCNN, Ours, Ground Truth
```

---

## 2. File-by-File Reference

### `config.py`
Central configuration file imported by training, model, and testing scripts.

| Setting | Default Value / Purpose |
| :--- | :--- |
| `DEVICE` | Uses `"cuda"` automatically if a GPU is available, otherwise `"cpu"`. |
| `RSUIGM_DIR`, `GT_DIR` | Paths to RSUIGM degraded images and clean SUID ground-truth images. |
| `TRAIN_CSV_PATH`, `TEST_CSV_PATH` | Optional CSV lists specifying train/test filenames for RSUIGM. |
| `BETA_D_WEIGHTS`, `KD_BINF_WEIGHTS` | Paths to the frozen parameter estimator checkpoints (`beta_d_epoch_35.pth`, `kd_binf_epoch_110.pth`). |
| `DEPTH_MODEL_PATH` | Local directory for the pretrained **Depth-Anything-V2** model (loaded offline with `local_files_only=True`). |
| `SAVE_DIR` | Root output directory; creates `checkpoints/`, `logs/`, `results/` (plus `mixed_real/` and `uda_uieb/` during fine-tuning). |
| `IMG_SIZE` | `256` — spatial resolution used for training and default inference. |
| `MODEL_INPUT_SIZE` | `300` — input resolution expected by the frozen `EfficientNet-B3` parameter estimators. |
| `LOSS_WEIGHTS` | `l1: 1.0`, `ssim: 1.0`, `perceptual: 1.0`, `physics: 0.5`, `edge: 0.5`. |
| `FREEZE_ENCODER_EPOCHS` | `50` — number of initial epochs during which the spatial encoder stays frozen in `train.py`. |
| `LEARNING_RATE`, `UNFREEZE_ENCODER_LR` | `1e-4` for decoder/main training; `1e-6` for the spatial encoder once unfrozen in Phase 2. |

> **First-Time Setup:** Always edit the paths in `config.py` (`RSUIGM_DIR`, `GT_DIR`, `BETA_D_WEIGHTS`, `KD_BINF_WEIGHTS`, `DEPTH_MODEL_PATH`, `SAVE_DIR`) before running any script.

---

### `model/modules.py`
Contains the core physics and neural building blocks used inside `PhyRestoreNet`:

1. **`FiLMLayer(num_params, num_features, hidden_dim=256)`**
   - Takes the 10-dimensional global optical vector $[\beta(3), d(1), K_d(3), B^\infty(3)]$ through a 2-layer MLP and projects per-channel scale ($\gamma$) and shift ($\beta$) factors (initialized to identity $\gamma=1, \beta=0$).
   - Modulates bottleneck spatial features: $\mathbf{F}' = \gamma \cdot \mathbf{F} + \beta$.
2. **`ConvBlock(in_channels, out_channels)`**
   - Standard two-layer `Conv2d(3x3) -> BatchNorm2d -> ReLU` block.
3. **`MapInjectionDecoderBlock(in_channels_up, skip_channels, map_channels, out_channels)`**
   - At each decoder scale, bilinearly downsamples the 7-channel physics tensor $[t(3), BS(3), z(1)]$ to match the current feature resolution, aligns the encoder skip connection if needed, concatenates `[x_up, skip, maps_resized]`, and processes via `ConvBlock`.
4. **`AnalyticalMapComputation`**
   - Pure physics layer (no learnable weights).
   - Normalizes raw estimator outputs (`beta / 5.0`, `kd / 50.0`, `b_inf / 255.0`) and computes:
     - Transmission map: $t(x) = \text{clamp}(e^{-\beta z(x)}, 10^{-6}, 1.0)$
     - Backscatter map: $BS(x) = \text{clamp}(B^\infty (1 - e^{-(\beta z(x) + K_d d)}), 0.0, 1.0)$

---

### `model/phyrestore_net.py`
Defines the complete **PGUR-Net / `PhyRestoreNet`** architecture:

- **`EfficientNetB3Model_betad`** & **`EfficientNetB3Model_binfkd`**: Frozen `timm` `efficientnet_b3` backbones with 1x1 conv reduction + dense MLP heads predicting `4` values ($\beta_R, \beta_G, \beta_B, d$) and `6` values ($K_{d,R}, K_{d,G}, K_{d,B}, B^\infty_R, B^\infty_G, B^\infty_B$).
- **`EfficientNetEncoder`**: ImageNet-pretrained `timm` `efficientnet_b3` (`features_only=True`, `out_indices=(0,1,2,3,4)`) returning 5 multi-scale feature maps (`[24, 32, 48, 136, 384]` channels) from the 3-channel RGB image.
- **`PhysicsGuidedDecoder`**: Bottleneck (`512` channels + `FiLMLayer`) followed by 4 upsampling `MapInjectionDecoderBlock` stages (`256 -> 128 -> 64 -> 32`) and a `Sigmoid` output head predicting restored RGB in `[0, 1]`.
- **`PhyRestoreNet`**:
  - Resizes input to `300x300` for the frozen parameter estimators (`_extract_parameters`).
  - Runs `Depth-Anything-V2` at `256x256` (`_get_depth_map`), normalizes per image to `[0, 1]`, and inverts (`1.0 - depth`) so far regions = `1.0` and near objects = `0.0`.
  - Computes `t_map` and `bs_map`, builds the 7-channel `physics_maps`, and passes `(encoder_features, physics_maps, scalar_params)` into the decoder.
  - Returns a dictionary: `{'restored', 't_map', 'bs_map', 'depth', 'params'}`.
  - Overrides `.train()` so frozen estimators and `depth_model` always stay in `.eval()` mode.

---

### `model/losses.py`
Implements the multi-term training objective used by `train.py` and `train_mixed_real.py`:

- **`L1Loss`**: Pixel-wise MAE between restored output and ground truth.
- **`SSIMLoss`**: `1 - SSIM` using an 11x11 Gaussian window.
- **`PerceptualLoss`**: Weighted MSE across frozen ImageNet **VGG-16** feature slices (`relu1_2`, `relu2_2`, `relu3_3`, `relu4_3` with weights `[1.0, 0.75, 0.5, 0.25]`).
- **`PhysicsConsistencyLoss`**: Enforces the underwater formation law $I_{\text{recon}} = J_{\text{pred}} \cdot t_{\text{map}} + BS_{\text{map}}$ and computes $L_1(I_{\text{recon}}, I_{\text{input}})$.
- **`EdgeLoss`**: $L_1$ difference between Sobel gradient magnitudes of prediction and ground truth.
- **`CombinedLoss`**: Weighted sum controlled by `config.LOSS_WEIGHTS`.

---

### `data/dataset.py`
Provides dataset classes and dataloader builders for all three training regimes:

1. **`RSUIGMDataset` / `create_dataloaders(...)`**
   - Parses `GTI_<img_num>_<jerlov>_<depth>.png` filenames and pairs each with `GTI_<img_num>.jpg` (or `.png/.jpeg/.bmp`).
   - Splits train and validation by **scene (`img_num`)** rather than random image shuffling so no synthetic variants of a validation scene leak into training.
2. **`UIEBUnsupervisedDataset` / `create_uieb_dataloaders(...)`**
   - Used by `train_uieb.py`. Training loads only raw degraded images (`ref_dir` ignored during training); validation optionally loads clean references to track PSNR.
3. **`MixedRealDataset` / `create_mixed_dataloaders(...)`**
   - Used by `train_mixed_real.py`. Deterministically shuffles UIEB and LSUI (`seed=42`) and samples **50% from UIEB + 50% from LSUI**, pairing raw and GT images (with extension fallback), then splits into train/val (`val_split=0.1`).

---

### `train.py`
**Purpose:** Stage 1 Base Training on the synthetic **RSUIGM** dataset.

- **Two-Phase Schedule:**
  - **Phase 1 (Epochs `1..50`):** Calls `model.freeze_encoder()` so only the decoder and FiLM bottleneck learn to interpret the physics maps (`lr = config.LEARNING_RATE = 1e-4`).
  - **Phase 2 (Epochs `51..150`):** Unfreezes the spatial encoder with differential learning rates (`decoder_lr = 1e-4`, `encoder_lr = 1e-6`), resets the scheduler, and fine-tunes end-to-end.
- **Auto-Resume:** Automatically checks `<CHECKPOINT_DIR>/epoch_50.pth`; if present, resumes from `epoch + 1` (and unfreezes the encoder if `epoch >= FREEZE_ENCODER_EPOCHS`).
- **Outputs:**
  - `<SAVE_DIR>/checkpoints/best_model.pth` (lowest validation total loss)
  - `<SAVE_DIR>/checkpoints/epoch_<N>.pth` (every `SAVE_INTERVAL=10` epochs)
  - `<SAVE_DIR>/logs/training_log.csv`

---

### `train_mixed_real.py`
**Purpose:** Stage 2A **Supervised Real-World Fine-Tuning** on a 50/50 split of **UIEB** and **LSUI** paired datasets starting from the RSUIGM base checkpoint.

- **What it does internally:**
  1. Builds `create_mixed_dataloaders(...)` from `--uieb_raw`, `--uieb_ref`, `--lsui_raw`, `--lsui_ref`.
  2. Instantiates `PhyRestoreNet` and loads weights from `--pretrained` (e.g., `best_model.pth` from `train.py`).
  3. Unfreezes the spatial encoder (`model.unfreeze_encoder()`) for full real-world domain adaptation while keeping optical estimators and Depth-Anything-V2 frozen.
  4. Trains with `CombinedLoss(config.LOSS_WEIGHTS)`, an ultra-low learning rate (`lr = 5e-6`, `CosineAnnealingLR` down to `1e-6`), and tight gradient clipping (`grad_clip = 0.5`) to avoid gradient explosion.
- **CLI Arguments:**
  - `--pretrained` *(required)*: Path to base RSUIGM checkpoint (`best_model.pth`).
  - `--uieb_raw`: Path to UIEB degraded images (default: `/home/user1/minorur/UIEB/Raw/raw-890`).
  - `--uieb_ref`: Path to UIEB reference images (default: `/home/user1/minorur/UIEB/Reference/reference-890`).
  - `--lsui_raw`: Path to LSUI degraded images (default: `/home/user1/minorur/LSUI/input`).
  - `--lsui_ref`: Path to LSUI ground truth images (default: `/home/user1/minorur/LSUI/GT`).
  - `--epochs`: Number of fine-tuning epochs (default: `50`).
- **Outputs:**
  - `<SAVE_DIR>/mixed_real/mixed_best_model1.pth` (checkpoint dict with `epoch`, `model_state_dict`, `val_loss`)
  - `<SAVE_DIR>/mixed_real/mixed_log.csv`

---

### `train_uieb.py`
**Purpose:** Stage 2B **Unsupervised Domain Adaptation (UDA)** on raw UIEB images without requiring ground-truth images for training.

- **What it does internally:**
  - Loads `--pretrained` weights, unfreezes the encoder, and trains with `lr = 1e-5` using **only**:
    $$\mathcal{L}_{\text{UDA}} = \| (J_{\text{pred}} \cdot t_{\text{map}} + BS_{\text{map}}) - I_{\text{degraded}} \|_1 + 0.05 \cdot \mathcal{L}_{\text{TV}}(J_{\text{pred}})$$
  - Optionally tracks validation PSNR against `--ref_dir` to save the best checkpoint.
- **CLI Arguments:**
  - `--pretrained` *(required)*: Path to base RSUIGM checkpoint.
  - `--raw_dir`: Path to raw UIEB images (default: `/home/user1/minorur/UIEB/Raw/raw-890`).
  - `--ref_dir`: Path to reference UIEB images for validation PSNR tracking.
  - `--epochs`: Default `30`.
- **Outputs:**
  - `<SAVE_DIR>/uda_uieb/uda_best_model.pth`
  - `<SAVE_DIR>/uda_uieb/uda_log.csv`

---

### `test.py` & `test2.py`
**Purpose:** Primary **inference, restoration, and paired PSNR/SSIM evaluation** script for both the base model (`best_model.pth`) and the fine-tuned mixed model (`mixed_best_model1.pth`). *(Note: `test2.py` contains the same active inference implementation as `test.py` and serves as a backup script.)*

- **CLI Arguments:**
  - `--checkpoint` *(required)*: Path to model checkpoint (e.g., `mixed_best_model1.pth` or `best_model.pth`).
  - `--mode`: One of `single`, `folder`, `evaluate`, `evaluate_paired` (default: `single`).
  - `--input` *(required)*: Path to input image (for `single`) or folder of degraded images (for `folder`, `evaluate`, `evaluate_paired`).
  - `--gt_dir`: Path to ground-truth directory (used in `evaluate` and required in `evaluate_paired`).
  - `--output`: Output directory (default: `./test_outputs`).
  - `--img_size`: Processing resolution before resizing back to original size in `single`/`folder` modes (default: `256`).
  - `--csv`: Optional test image CSV for `evaluate` mode (defaults to `config.TEST_CSV_PATH`).
  - `--no_depth_anything`: Disables Depth-Anything-V2 and uses dummy depth instead.
  - `--max_images`: Optional cap on number of evaluated images in `evaluate_paired` mode.
- **Behavior by Mode:**
  - `single`: Restores one image, resizes back to original `(W, H)`, saves `restored_<basename>.png` and a 2x4 pipeline visualization `vis_<basename>.png` (showing Input, Restored, Depth, $t(x)$, $B^\infty$, $BS(x)$).
  - `folder`: Loops over every image in `--input` and runs `single` mode on each (use this when restoring real images with no ground truth).
  - `evaluate`: Evaluates RSUIGM test images (`GTI_<img>_<jerlov>_<depth>.png` matched to `GTI_<img>.jpg`), computes Y-channel (luminance) PSNR & SSIM, saves `metrics.csv` and `visualizations/vis_<basename>.png`.
  - `evaluate_paired`: Evaluates any paired dataset (e.g., EUVP, UIEB, LSUI) where degraded and GT images share the same filename, computes Y-channel PSNR & SSIM, and saves `metrics.csv` and `visualizations/`.

---

### `eval_metrics.py`
**Purpose:** Evaluates and compares **multiple restoration methods** (`uwcnn`, `deep_wavenet`, `ours`) across UIEB and LSUI benchmark folders, computing both **non-reference underwater metrics** (`UCIQE`, `UIQM`, `CCF`) and **full-reference RGB metrics** (`PSNR`, `SSIM`), then saving separate CSVs and printing dataset averages.

- **Expected Folder Structure for `--uieb_dir` and `--lsui_dir`:**
  ```text
  <uieb_dir>/
  ├── input/           # Original degraded images (defines which image names are evaluated)
  ├── gt/              # Ground truth reference images (for PSNR/SSIM)
  ├── uwcnn/           # Restored outputs from UWCNN (same filename/stem as input/)
  ├── deep_wavenet/    # Restored outputs from Deep-WaveNet (same filename/stem as input/)
  └── ours/            # Restored outputs from PGUR-Net (same filename/stem as input/)
  ```
- **CLI Arguments:**
  - `--uieb_dir`: Path to UIEB comparison directory (default: `/home/user1/minorur/competitors/uieb_grid`).
  - `--lsui_dir`: Path to LSUI comparison directory (default: `/home/user1/minorur/competitors/lsui_grid`).
  - `--output_csv`: Output CSV path for non-reference metrics `UCIQE ↑`, `UIQM ↑`, `CCF ↑` (default: `metrics_results.csv`).
  - `--output_ref_csv`: Output CSV path for reference metrics `PSNR ↑`, `SSIM ↑` (default: `reference_metrics_results.csv`).
- **Implementation Notes:**
  - `UCIQE` and `UIQM` follow the `xueleichen` Python formulation (`lab / 255.0` scaling for UCIQE; `UICM`, Sobel `UISM`, and PLIP `logamee` `UIConM` for UIQM).
  - `PSNR` and `SSIM` are computed directly in RGB (`data_range=255`, `channel_axis=2`) against `gt/`.

---

### `gen_grid.py`
**Purpose:** Generates publication-ready **5x3 qualitative comparison grids** (saved as both high-DPI `.pdf` and `.png`) with zero margin between tiles.

- **Grid Layout:**
  - **Rows (top to bottom):** `Input` -> `Deep-WaveNet` -> `UWCNN` -> `PhyRestore-Net (Ours)` -> `Ground Truth`
  - **Columns:** First 3 sorted image files found in `<base_dir>/input/`, each resized to `800x600` (4:3 aspect ratio).
- **CLI Arguments:**
  - `--base_dir` *(required)*: Folder containing `input/`, `deep_wavenet/`, `uwcnn/`, `ours/`, `gt/`.
  - `--dataset`: Dataset label (default: `"Dataset"`).
  - `--output` *(required)*: Output `.pdf` path (a `.png` with the same stem is automatically saved alongside it).

---

## 3. Step-by-Step Usage Walkthrough

### Step 1: Train the Base Model on RSUIGM
1. Edit `config.py` with your local/server paths (`RSUIGM_DIR`, `GT_DIR`, `BETA_D_WEIGHTS`, `KD_BINF_WEIGHTS`, `DEPTH_MODEL_PATH`, `SAVE_DIR`).
2. Run:
   ```bash
   python train.py
   ```
3. Wait for training to finish (or resume automatically from `epoch_50.pth` if interrupted). Your base checkpoint will be saved at:
   `<SAVE_DIR>/checkpoints/best_model.pth`

### Step 2: Fine-Tune on Real-World Data (Mixed Model)
Fine-tune the base RSUIGM checkpoint on a 50/50 split of UIEB and LSUI:
```bash
python train_mixed_real.py \
  --pretrained /path/to/phyrestore_outputs/checkpoints/best_model.pth \
  --uieb_raw /path/to/UIEB/Raw/raw-890 \
  --uieb_ref /path/to/UIEB/Reference/reference-890 \
  --lsui_raw /path/to/LSUI/input \
  --lsui_ref /path/to/LSUI/GT \
  --epochs 50
```
This saves your fine-tuned **mixed model** at:
`<SAVE_DIR>/mixed_real/mixed_best_model1.pth`

*(Optional Alternative)* — For unsupervised adaptation without ground truth on UIEB:
```bash
python train_uieb.py \
  --pretrained /path/to/phyrestore_outputs/checkpoints/best_model.pth \
  --raw_dir /path/to/UIEB/Raw/raw-890 \
  --ref_dir /path/to/UIEB/Reference/reference-890 \
  --epochs 30
```

### Step 3: Restore Images & Evaluate with the Mixed Model (`test.py`)
Use **`test.py`** with `--checkpoint .../mixed_best_model1.pth`:

- **Restore a single underwater image (and save physics map visualization):**
  ```bash
  python test.py \
    --checkpoint /path/to/phyrestore_outputs/mixed_real/mixed_best_model1.pth \
    --mode single \
    --input /path/to/image.png \
    --output ./mixed_test_results
  ```
- **Restore a folder of real underwater images:**
  ```bash
  python test.py \
    --checkpoint /path/to/phyrestore_outputs/mixed_real/mixed_best_model1.pth \
    --mode folder \
    --input /path/to/uieb_grid/input \
    --output ./restored_uieb
  ```
- **Evaluate paired PSNR/SSIM on a paired dataset (e.g., UIEB, LSUI, EUVP):**
  ```bash
  python test.py \
    --checkpoint /path/to/phyrestore_outputs/mixed_real/mixed_best_model1.pth \
    --mode evaluate_paired \
    --input /path/to/dataset/input \
    --gt_dir /path/to/dataset/GT \
    --output ./paired_eval_results
  ```
- **Evaluate on RSUIGM test split (using `best_model.pth` or `mixed_best_model1.pth`):**
  ```bash
  python test.py \
    --checkpoint /path/to/phyrestore_outputs/checkpoints/best_model.pth \
    --mode evaluate \
    --input /path/to/RSUIGM \
    --gt_dir "/path/to/SUID/Ground-truth Images" \
    --csv /path/to/test.csv \
    --output ./rsuigm_eval_results
  ```

### Step 4: Compare Against Baselines (`eval_metrics.py`) & Build Grids (`gen_grid.py`)
1. Place the restored images for each dataset into:
   - `<uieb_dir>/input/`, `<uieb_dir>/gt/`, `<uieb_dir>/uwcnn/`, `<uieb_dir>/deep_wavenet/`, `<uieb_dir>/ours/`
   - `<lsui_dir>/input/`, `<lsui_dir>/gt/`, `<lsui_dir>/uwcnn/`, `<lsui_dir>/deep_wavenet/`, `<lsui_dir>/ours/`
   *(See note below about filenames when copying from `test.py`.)*
2. Run `eval_metrics.py` to compute UCIQE, UIQM, CCF, PSNR, and SSIM across all methods:
   ```bash
   python eval_metrics.py \
     --uieb_dir /path/to/uieb_grid \
     --lsui_dir /path/to/lsui_grid \
     --output_csv /path/to/metrics_results.csv \
     --output_ref_csv /path/to/reference_metrics_results.csv
   ```
3. Run `gen_grid.py` to generate the 5x3 comparison figures:
   ```bash
   python gen_grid.py --base_dir /path/to/uieb_grid --dataset UIEB --output uieb_grid_comparison.pdf
   python gen_grid.py --base_dir /path/to/lsui_grid --dataset LSUI --output lsui_grid_comparison.pdf
   ```

---

## 4. Important Notes & Output Naming Conventions

1. **Filename Matching Between `test.py` and `eval_metrics.py` / `gen_grid.py`:**
   - `test.py` (`--mode single` or `--mode folder`) saves outputs as **`restored_<basename>.png`** (and `vis_<basename>.png`).
   - `eval_metrics.py` and `gen_grid.py` look inside `ours/` for **`<basename>.png`** (or `.jpg`/`.jpeg`/`.bmp` matching the exact stem in `input/`).
   - If you run `test.py --mode folder` to generate outputs for `eval_metrics.py` or `gen_grid.py`, remove the `restored_` prefix (and exclude `vis_*.png`) when copying into `ours/` so filenames match `input/`.
2. **PSNR / SSIM Differences (`test.py` vs. `eval_metrics.py`):**
   - `test.py` (`evaluate` / `evaluate_paired`) computes PSNR & SSIM on the **luminance (Y) channel** at `img_size x img_size` (`256x256`).
   - `eval_metrics.py` computes PSNR & SSIM on the **full 3-channel RGB image** at the restored image's saved resolution.
3. **Offline Depth-Anything-V2 Loading:**
   - `model/phyrestore_net.py` loads `Depth-Anything-V2` using `local_files_only=True`. Make sure `config.DEPTH_MODEL_PATH` points to a valid downloaded HuggingFace model directory, or pass `--no_depth_anything` in `test.py` for quick debugging without depth estimation.
