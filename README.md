# PGUR-Net: Parameter-Guided Underwater Image Restoration using Physics-Informed Priors

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official PyTorch implementation of **PGUR-Net (PhyRestore-Net)** — a physics-informed deep learning framework for underwater image restoration that combines optical parameter estimation, monocular depth cues, analytical underwater light propagation modeling, and a multi-scale map-injected U-Net decoder.

---

## Architecture

<!-- Upload your architecture diagram to assets/architecture.png (or update the path below) -->
<p align="center">
  <img src="assets/architecture.png" alt="PGUR-Net Architecture" width="95%">
</p>

> *Note: Architecture diagram placeholder (`assets/architecture.png`). Upload the architecture figure to `assets/architecture.png` or update the image link above.*

### Overview of the Three-Stage Pipeline

Classical underwater restoration approaches attempt direct algebraic inversion, $J(x) = \frac{I(x) - BS(x)}{t(x)}$, which becomes numerically unstable when transmission $t(x) \to 0$ and amplifies noise in distant regions. Conversely, purely data-driven deep networks ignore underwater optics and struggle to generalize across water types.

**PGUR-Net** bridges both worlds through three tightly coupled stages:

1. **Stage 1 — Frozen Optical Parameter & Depth Estimation:**
   - Two frozen `EfficientNet-B3` estimators predict 10 scene-level optical parameters from the degraded image resized to $300\times 300$:
     - Beam attenuation coefficients $\beta = [\beta_R, \beta_G, \beta_B]$ and vertical depth $d$
     - Diffuse attenuation coefficients $K_d = [K_{d,R}, K_{d,G}, K_{d,B}]$ and asymptotic background veiling light $B^\infty = [B^\infty_R, B^\infty_G, B^\infty_B]$
   - A frozen **Depth-Anything-V2** monocular depth estimator produces a normalized relative line-of-sight depth map $z(x) \in [0, 1]$ (oriented so $0$ is near and $1$ is far).
2. **Stage 2 — Deterministic Analytical Physics Map Computation:**
   - Using the Revised Underwater Image Formation Model (RSUIGM) without learnable parameters, Stage 2 analytically solves:
     $$t(x) = e^{-\beta z(x)}, \qquad BS(x) = B^\infty \left(1 - e^{-(\beta z(x) + K_d d)}\right)$$
   - These maps are concatenated into a 7-channel physics guidance tensor $\mathbf{P}(x) = [t(x), BS(x), z(x)]$.
3. **Stage 3 — FiLM-Conditioned & Map-Injected U-Net Restoration:**
   - An ImageNet-pretrained `EfficientNet-B3` encoder extracts 5-scale spatial features from the 3-channel RGB input.
   - At the bottleneck, a **Feature-wise Linear Modulation (FiLM)** MLP conditions features globally using the 10 scalar optical parameters $\Theta = [\beta, d, K_d, B^\infty]$.
   - At every decoder scale, downsampled physics maps $\mathbf{P}(x)$ are explicitly concatenated with upsampled decoder features and encoder skip connections to directly predict the clean scene radiance $J(x)$ without division instability.
   - A **Physics Consistency Loss** re-degrades the restored prediction via $I_{\text{recon}} = J(x)\cdot t(x) + BS(x)$ and penalizes divergence from the observed input $I(x)$ alongside $L_1$, SSIM, VGG-16 Perceptual, and Sobel Edge losses.

---

## Highlights & Key Contributions

- **No Direct Inversion Instability:** Replaces fragile division by $t(x)$ with multi-scale physics-map injection inside a learned decoder.
- **Global + Local Physics Conditioning:** Combines global FiLM feature modulation (10 optical parameters) with dense spatial guidance ($t$, $BS$, $z$).
- **Physics Consistency Regularization:** Self-consistent re-degradation constraint keeps restorations physically faithful and prevents chromatic hallucination.
- **Two-Stage Real-World Domain Adaptation:** Pre-trains on synthetic physics-labeled RSUIGM data (`train.py`) and adapts to real-world underwater scenes via supervised mixed fine-tuning on UIEB + LSUI (`train_mixed_real.py`) or unsupervised physics-only adaptation (`train_uieb.py`).

---

## Benchmark Summary

- **Synthetic RSUIGM Benchmark:** Achieves **25.08 dB PSNR** and **0.8700 SSIM**.
- **Real-World Paired Evaluation (UIEB + LSUI):** Achieves **24.6786 dB** mean PSNR (vs. **22.1169 dB** for Deep-WaveNet and **14.8916 dB** for UWCNN) and **0.7785** mean SSIM, while outperforming UWCNN on UIQM (**0.4226** vs. **0.3855**) and CCF (**25.5389** vs. **24.5531**).

---

## Repository Structure

```text
PGUR-Net/
├── config.py                 # Central paths, hyperparameters, loss weights, and training settings
├── train.py                  # Phase 1 & 2 base training on synthetic RSUIGM dataset
├── train_mixed_real.py       # Supervised domain adaptation on 50/50 mixed UIEB + LSUI datasets
├── train_uieb.py             # Unsupervised Domain Adaptation (UDA) on UIEB via physics re-composition
├── test.py                   # Inference & paired evaluation (single, folder, RSUIGM, paired datasets)
├── test2.py                  # Mirror/backup inference script matching test.py CLI
├── eval_metrics.py           # Full-reference (PSNR, SSIM) & no-reference (UCIQE, UIQM, CCF) benchmarking
├── gen_grid.py               # 5x3 visual comparison grid generator (PDF + PNG) for paper figures
├── data/
│   ├── __init__.py
│   └── dataset.py            # RSUIGM, UIEB Unsupervised, and MixedReal (UIEB+LSUI) PyTorch datasets
├── model/
│   ├── __init__.py
│   ├── phyrestore_net.py     # Core PGUR-Net / PhyRestoreNet architecture & frozen estimators
│   ├── modules.py            # FiLMLayer, ConvBlock, MapInjectionDecoderBlock, AnalyticalMapComputation
│   └── losses.py             # L1, SSIM, VGG-16 Perceptual, Physics Consistency, and Sobel Edge losses
├── README.md                 # Project overview and quick start
└── PIPELINE_GUIDE.md         # Complete file-by-file documentation and step-by-step usage guide
```

---

## Installation

```bash
git clone https://github.com/Shreenikethjoshi/PGUR-Net.git
cd PGUR-Net

conda create -n pgurnet python=3.10 -y
conda activate pgurnet

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install timm transformers pandas numpy pillow scikit-image opencv-python matplotlib
```

### Required Pretrained Weights & Datasets
Before training or running inference, update the paths in [`config.py`](config.py):
- `BETA_D_WEIGHTS`: Pretrained EfficientNet-B3 checkpoint predicting $[\beta_R, \beta_G, \beta_B, d]$
- `KD_BINF_WEIGHTS`: Pretrained EfficientNet-B3 checkpoint predicting $[K_{d,R}, K_{d,G}, K_{d,B}, B^\infty_R, B^\infty_G, B^\infty_B]$
- `DEPTH_MODEL_PATH`: Local HuggingFace directory for **Depth-Anything-V2** (`AutoModelForDepthEstimation`)
- `RSUIGM_DIR`, `GT_DIR`, `TRAIN_CSV_PATH`, `TEST_CSV_PATH`, and `SAVE_DIR`

---

## Quick Start

> For a detailed walkthrough of **every `.py` file**, all CLI flags, and the exact sequence from base training to mixed fine-tuning and evaluation, see **[PIPELINE_GUIDE.md](PIPELINE_GUIDE.md)**.

### 1. Base Training on RSUIGM
```bash
python train.py
```
Saves the best checkpoint to `<SAVE_DIR>/checkpoints/best_model.pth`.

### 2. Mixed Real-World Fine-Tuning (UIEB + LSUI)
```bash
python train_mixed_real.py \
  --pretrained /path/to/checkpoints/best_model.pth \
  --uieb_raw /path/to/UIEB/Raw/raw-890 \
  --uieb_ref /path/to/UIEB/Reference/reference-890 \
  --lsui_raw /path/to/LSUI/input \
  --lsui_ref /path/to/LSUI/GT \
  --epochs 50
```
Saves the fine-tuned checkpoint to `<SAVE_DIR>/mixed_real/mixed_best_model1.pth`.

### 3. Restore Images Using the Fine-Tuned Mixed Model
```bash
# Single image restoration + intermediate physics maps visualization
python test.py \
  --checkpoint /path/to/mixed_real/mixed_best_model1.pth \
  --mode single \
  --input /path/to/underwater_image.png \
  --output ./mixed_test_results

# Batch restore an entire folder of real underwater images
python test.py \
  --checkpoint /path/to/mixed_real/mixed_best_model1.pth \
  --mode folder \
  --input /path/to/input_folder \
  --output ./restored_outputs
```

### 4. Benchmark Metrics & Generate Visual Comparison Grids
```bash
# Compute UCIQE, UIQM, CCF, PSNR, and SSIM across methods
python eval_metrics.py \
  --uieb_dir /path/to/uieb_grid \
  --lsui_dir /path/to/lsui_grid \
  --output_csv metrics_results.csv \
  --output_ref_csv reference_metrics_results.csv

# Generate 5x3 qualitative comparison grid (PDF + PNG)
python gen_grid.py \
  --base_dir /path/to/uieb_grid \
  --dataset UIEB \
  --output uieb_grid_comparison.pdf
```

---

## Detailed Documentation

Please read **[PIPELINE_GUIDE.md](PIPELINE_GUIDE.md)** for:
- Complete explanation of every module, class, loss function, and dataset loader
- Why and how `train.py` -> `train_mixed_real.py` (or `train_uieb.py`) -> `test.py` -> `eval_metrics.py` -> `gen_grid.py` fit together
- All CLI arguments, output naming conventions, and troubleshooting tips

---

## Acknowledgements

This work builds upon the Revised Underwater Image Formation Model (RSUIGM / RUIFM), Depth-Anything-V2, EfficientNet-B3 (`timm`), and standard underwater image quality evaluation implementations (UCIQE, UIQM, CCF).
