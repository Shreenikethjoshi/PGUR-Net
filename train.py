"""
PhyRestore-Net Training Script

Two-phase training:
  Phase 1: Frozen encoder, train decoder only (first N epochs)
  Phase 2: Unfreeze encoder with low lr, fine-tune everything
"""
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
import pandas as pd
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from model.phyrestore_net import PhyRestoreNet
from model.losses import CombinedLoss
from data.dataset import create_dataloaders


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, grad_clip=1.0):
    """Train for one epoch."""
    model.train()
    scaler = torch.cuda.amp.GradScaler()
    total_loss = 0.0
    loss_accum = {k: 0.0 for k in ['l1', 'ssim', 'perceptual', 'physics', 'edge', 'total']}
    num_batches = 0
    
    for batch_idx, batch in enumerate(dataloader):
        degraded = batch['degraded'].to(device)       # [B, 3, H, W]
        ground_truth = batch['ground_truth'].to(device) # [B, 3, H, W]
        
        # Forward pass
        output = model(degraded)
        restored = output['restored']
        t_map = output['t_map']
        bs_map = output['bs_map']
        
        # Compute loss
        loss, loss_dict = criterion(
            pred=restored,
            target=ground_truth,
            t_map=t_map,
            bs_map=bs_map,
            input_img=degraded,
        )
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 
                grad_clip
            )
        
        optimizer.step()
        
        # Accumulate losses
        total_loss += loss.item()
        for k, v in loss_dict.items():
            if isinstance(v, torch.Tensor):
                loss_accum[k] += v.item()
            else:
                loss_accum[k] += v
        num_batches += 1
        
        # Log progress
        if (batch_idx + 1) % config.LOG_INTERVAL == 0:
            avg_loss = total_loss / num_batches
            print(f"  Epoch [{epoch}] Batch [{batch_idx+1}/{len(dataloader)}] "
                  f"Loss: {avg_loss:.4f}", flush=True)
    
    # Average losses
    avg_losses = {k: v / max(num_batches, 1) for k, v in loss_accum.items()}
    return avg_losses


@torch.no_grad()
def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    loss_accum = {k: 0.0 for k in ['l1', 'ssim', 'perceptual', 'physics', 'edge', 'total']}
    num_batches = 0
    
    for batch in dataloader:
        degraded = batch['degraded'].to(device)
        ground_truth = batch['ground_truth'].to(device)
        
        output = model(degraded)
        restored = output['restored']
        t_map = output['t_map']
        bs_map = output['bs_map']
        
        loss, loss_dict = criterion(
            pred=restored,
            target=ground_truth,
            t_map=t_map,
            bs_map=bs_map,
            input_img=degraded,
        )
        
        for k, v in loss_dict.items():
            if isinstance(v, torch.Tensor):
                loss_accum[k] += v.item()
            else:
                loss_accum[k] += v
        num_batches += 1
    
    avg_losses = {k: v / max(num_batches, 1) for k, v in loss_accum.items()}
    return avg_losses


def save_checkpoint(model, optimizer, scheduler, epoch, losses, path):
    """Save training checkpoint."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'losses': losses,
    }, path)
    print(f"  Checkpoint saved: {path}")


def main():
    print("=" * 60)
    print("PhyRestore-Net Training")
    print("=" * 60)
    
    device = config.DEVICE
    print(f"Device: {device}")
    
    # ── Create output directories ──
    Path(config.CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.LOG_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.RESULT_DIR).mkdir(parents=True, exist_ok=True)
    
    # ── Create dataloaders ──
    print("\n[1] Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        rsuigm_dir=config.RSUIGM_DIR,
        gt_dir=config.GT_DIR,
        train_csv=config.TRAIN_CSV_PATH,
        img_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        val_split=config.VAL_SPLIT,
        num_workers=config.NUM_WORKERS,
    )
    
    # ── Create model ──
    print("\n[2] Creating PhyRestore-Net...")
    model = PhyRestoreNet(
        beta_d_weights_path=config.BETA_D_WEIGHTS,
        kd_binf_weights_path=config.KD_BINF_WEIGHTS,
        encoder_pretrained=True,
        use_depth_anything=True,
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # ── Phase 1: Freeze encoder ──
    print(f"\n[3] Phase 1: Freezing encoder for first {config.FREEZE_ENCODER_EPOCHS} epochs")
    model.freeze_encoder()
    
    # ── Loss function ──
    criterion = CombinedLoss(weights=config.LOSS_WEIGHTS).to(device)
    
    # ── Optimizer (only trainable params) ──
    trainable_params_list = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(
        trainable_params_list,
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    
    # ── Scheduler ──
    if config.LR_SCHEDULER == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer, T_max=config.NUM_EPOCHS, eta_min=config.LR_MIN
        )
    else:
        scheduler = StepLR(
            optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA
        )
    
    # ── Training log ──
    log_path = str(Path(config.LOG_DIR) / "training_log.csv")
    
    # # ── Training loop ──
    # print(f"\n[4] Starting training for {config.NUM_EPOCHS} epochs...")
    # best_val_loss = float('inf')
    # ── Resume from checkpoint (ADD THIS BLOCK HERE) ──
    RESUME_PATH = str(Path(config.CHECKPOINT_DIR) / "epoch_50.pth")

    start_epoch = 1

    if Path(RESUME_PATH).exists():
        print(f"Loading checkpoint: {RESUME_PATH}")
        checkpoint = torch.load(RESUME_PATH, map_location=device)

        model.load_state_dict(checkpoint['model_state_dict'])

        # IMPORTANT: if resuming AFTER epoch 50, encoder should be unfrozen
        if checkpoint['epoch'] >= config.FREEZE_ENCODER_EPOCHS:
            model.unfreeze_encoder()
            param_groups = model.get_trainable_params(
                encoder_lr=config.UNFREEZE_ENCODER_LR
            )
            optimizer = optim.AdamW(
                param_groups,
                lr=config.LEARNING_RATE,
                weight_decay=config.WEIGHT_DECAY,
            )

        start_epoch = checkpoint['epoch'] + 1
        print(f"Resuming from epoch {start_epoch}")

    # ── Training loop ──
    print(f"\n[4] Starting training for {config.NUM_EPOCHS} epochs...")
    best_val_loss = float('inf')
    
    for epoch in range(start_epoch, config.NUM_EPOCHS + 1):
        start_time = time.time()
        
        # ── Phase transition: unfreeze encoder ──
        if epoch == config.FREEZE_ENCODER_EPOCHS + 1:
            print("\n" + "=" * 40)
            print("PHASE 2: Unfreezing encoder with low lr")
            print("=" * 40)
            model.unfreeze_encoder()
            
            # Recreate optimizer with separate lr for encoder
            param_groups = model.get_trainable_params(
                encoder_lr=config.UNFREEZE_ENCODER_LR
            )
            optimizer = optim.AdamW(
                param_groups,
                lr=config.LEARNING_RATE,
                weight_decay=config.WEIGHT_DECAY,
            )
            # Reset scheduler
            remaining_epochs = config.NUM_EPOCHS - epoch + 1
            if config.LR_SCHEDULER == "cosine":
                scheduler = CosineAnnealingLR(
                    optimizer, T_max=remaining_epochs, eta_min=config.LR_MIN
                )
            else:
                scheduler = StepLR(
                    optimizer, step_size=config.LR_STEP_SIZE, gamma=config.LR_GAMMA
                )
        
        # ── Train ──
        train_losses = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            grad_clip=config.GRAD_CLIP_MAX_NORM,
        )
        
        # ── Validate ──
        val_losses = validate(model, val_loader, criterion, device)
        
        # ── Update scheduler ──
        scheduler.step()
        
        # ── Timing ──
        elapsed = time.time() - start_time
        current_lr = optimizer.param_groups[0]['lr']
        
        # ── Print summary ──
        print(f"Epoch [{epoch}/{config.NUM_EPOCHS}] "
              f"Train: {train_losses['total']:.4f} | "
              f"Val: {val_losses['total']:.4f} | "
              f"LR: {current_lr:.2e} | "
              f"Time: {elapsed:.1f}s")
        print(f"  L1: {val_losses['l1']:.4f} | "
              f"SSIM: {val_losses['ssim']:.4f} | "
              f"Percep: {val_losses.get('perceptual', 0):.4f} | "
              f"Physics: {val_losses.get('physics', 0):.4f} | "
              f"Edge: {val_losses.get('edge', 0):.4f}")
        
        # ── Log to CSV ──
        log_entry = {
            'epoch': epoch,
            'train_total': train_losses['total'],
            'val_total': val_losses['total'],
            'val_l1': val_losses['l1'],
            'val_ssim': val_losses['ssim'],
            'val_perceptual': val_losses.get('perceptual', 0),
            'val_physics': val_losses.get('physics', 0),
            'val_edge': val_losses.get('edge', 0),
            'lr': current_lr,
            'time': elapsed,
        }
        df = pd.DataFrame([log_entry])
        if epoch == 1:
            df.to_csv(log_path, index=False, mode='w')
        else:
            df.to_csv(log_path, index=False, mode='a', header=False)
        
        # ── Save best model ──
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_losses,
                str(Path(config.CHECKPOINT_DIR) / "best_model.pth")
            )
        
        # ── Save periodic checkpoint ──
        if epoch % config.SAVE_INTERVAL == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_losses,
                str(Path(config.CHECKPOINT_DIR) / f"epoch_{epoch}.pth")
            )
    
    print("\n" + "=" * 60)
    print(f"Training complete! Best val loss: {best_val_loss:.4f}")
    print(f"Checkpoints: {config.CHECKPOINT_DIR}")
    print(f"Logs: {log_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
