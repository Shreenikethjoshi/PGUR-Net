"""
PhyRestore-Net Configuration
All paths, hyperparameters, and training settings.
"""
import torch
from pathlib import Path

# ─── Device ──────────────────────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── Paths (Server) ─────────────────────────────────────────────────────────
# Put your EXACT absolute paths here for each file/folder

# Image directories
RSUIGM_DIR = "/home/user1/minorur/RSUIGM"              # Degraded images
GT_DIR = "/home/user1/minorur/SUID/Ground-truth Images"  # 30 GT images
TRAIN_CSV_PATH = "/home/user1/minorur/train.csv"       # CSV with train image names
TEST_CSV_PATH = "/home/user1/minorur/test.csv"         # CSV with test image names

# Frozen parameter estimation model weights
BETA_D_WEIGHTS = "/home/user1/minorur/model_weights/beta_d_epoch_35.pth"
KD_BINF_WEIGHTS = "/home/user1/minorur/model_weights/kd_binf_epoch_110.pth"
DEPTH_MODEL_PATH = "/home/user1/minorur/model_weights/depth_anything_local"  # Update this if folder is elsewhere

# Output directories
SAVE_DIR = "/home/user1/minorur/phyrestore_outputs"
CHECKPOINT_DIR = str(Path(SAVE_DIR) / "checkpoints")
LOG_DIR = str(Path(SAVE_DIR) / "logs")
RESULT_DIR = str(Path(SAVE_DIR) / "results")

# ─── Image Settings ─────────────────────────────────────────────────────────
IMG_SIZE = 256          # Training resolution (square crop)
MODEL_INPUT_SIZE = 300  # EfficientNet-B3 models were trained at 300x300

# ─── Model Architecture ─────────────────────────────────────────────────────
# Pretrained encoder for the U-Net
ENCODER_NAME = "efficientnet_b3"  # from segmentation_models_pytorch / timm
ENCODER_WEIGHTS = "imagenet"      # ImageNet pretrained

# Decoder channels (from deepest to shallowest)
DECODER_CHANNELS = [256, 128, 64, 32]

# FiLM conditioning
NUM_SCALAR_PARAMS = 10  # β(3) + d(1) + Kd(3) + B∞(3)
FILM_HIDDEN_DIM = 256

# Map injection channels: t(3) + BS(3) + z(1) = 7
MAP_CHANNELS = 7

# ─── Training Hyperparameters ───────────────────────────────────────────────
BATCH_SIZE = 8
NUM_WORKERS = 4
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 150
VAL_SPLIT = 0.2

# Learning rate scheduler
LR_SCHEDULER = "cosine"   # "cosine" or "step"
LR_MIN = 1e-6
LR_STEP_SIZE = 50
LR_GAMMA = 0.5

# Gradient clipping
GRAD_CLIP_MAX_NORM = 1.0

# ─── Loss Weights ───────────────────────────────────────────────────────────
# Phase 1: Full supervision on RSUIGM
LOSS_WEIGHTS = {
    "l1":          1.0,    # Pixel-wise L1
    "ssim":        1.0,    # Structural similarity
    "perceptual":  1.0,    # VGG perceptual (BOOSTED for high-frequency texture)
    "physics":     0.5,    # Physics consistency
    "edge":        0.5,    # Edge/gradient preservation (BOOSTED to prevent blur)
}

# ─── Data Augmentation ──────────────────────────────────────────────────────
USE_AUGMENTATION = True
AUGMENTATION = {
    "random_crop": True,       # Random 256x256 crop from 300x300
    "horizontal_flip": True,   # 50% probability
    "vertical_flip": True,     # 50% probability
    "color_jitter": False,     # Disabled — would interfere with physics
}

# ─── Encoder Freezing Strategy ──────────────────────────────────────────────
FREEZE_ENCODER_EPOCHS = 50     # Freeze pretrained encoder for first N epochs
UNFREEZE_ENCODER_LR = 1e-6    # Very low lr when unfreezing encoder

# ─── Logging ────────────────────────────────────────────────────────────────
LOG_INTERVAL = 10       # Log every N batches
SAVE_INTERVAL = 10      # Save checkpoint every N epochs
VIS_INTERVAL = 5        # Save visualization every N epochs

# ─── MiDaS ──────────────────────────────────────────────────────────────────
MIDAS_MODEL_TYPE = "MiDaS_small"  # "MiDaS_small" or "DPT_Large"
