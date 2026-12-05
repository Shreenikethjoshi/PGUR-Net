"""
PhyRestore-Net Unsupervised Domain Adaptation (UDA) on UIEB
Uses Physics Re-composition Loss (no ground truth required for training).
"""
import sys
import time
import argparse
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pandas as pd

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from model.phyrestore_net import PhyRestoreNet
from data.dataset import create_uieb_dataloaders


def compute_metrics(pred, target):
    """Basic PSNR computation for validation."""
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return 100.0
    return 10 * torch.log10(1.0 / mse).item()


def tv_loss(x):
    """Total Variation Loss to keep the restored image smooth."""
    batch_size = x.size()[0]
    h_x = x.size()[2]
    w_x = x.size()[3]
    count_h = (x.size()[2]-1) * x.size()[3]
    count_w = x.size()[2] * (x.size()[3] - 1)
    h_tv = torch.pow((x[:,:,1:,:] - x[:,:,:h_x-1,:]), 2).sum()
    w_tv = torch.pow((x[:,:,:,1:] - x[:,:,:,:w_x-1]), 2).sum()
    return 2*(h_tv/count_h + w_tv/count_w)/batch_size


def train_one_epoch_uda(model, dataloader, optimizer, device, epoch, grad_clip=1.0, tv_weight=0.05):
    """Train for one epoch using ONLY physics re-composition."""
    model.train()
    total_loss = 0.0
    loss_accum = {'physics_recon': 0.0, 'tv_loss': 0.0, 'total': 0.0}
    num_batches = 0
    
    for batch_idx, batch in enumerate(dataloader):
        degraded = batch['degraded'].to(device)  # [B, 3, H, W]
        
        # Forward pass
        output = model(degraded)
        restored = output['restored']
        t_map = output['t_map']
        bs_map = output['bs_map']
        
        # ── UDA LOSS ──
        # Re-compose the degraded image using the physics maps
        recon_img = restored * t_map + bs_map
        
        # Loss 1: Physics Re-composition (L1 distance to actual input)
        l1_physics = F.l1_loss(recon_img, degraded)
        
        # Loss 2: Total Variation (Optional, helps prevent noisy artifacts)
        l_tv = tv_loss(restored) * tv_weight
        
        loss = l1_physics + l_tv
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 
                grad_clip
            )
        
        optimizer.step()
        
        # Accumulate
        total_loss += loss.item()
        loss_accum['physics_recon'] += l1_physics.item()
        loss_accum['tv_loss'] += l_tv.item()
        loss_accum['total'] += loss.item()
        num_batches += 1
        
        if (batch_idx + 1) % config.LOG_INTERVAL == 0:
            print(f"  [UDA] Epoch [{epoch}] Batch [{batch_idx+1}/{len(dataloader)}] "
                  f"Total Loss: {loss.item():.4f} (Physics: {l1_physics.item():.4f})", flush=True)
            
    return {k: v / max(num_batches, 1) for k, v in loss_accum.items()}


@torch.no_grad()
def validate_uda(model, dataloader, device):
    """Validate using Reference images to track metrics (not used for training)."""
    model.eval()
    psnr_sum = 0.0
    num_batches = 0
    
    for batch in dataloader:
        degraded = batch['degraded'].to(device)
        ground_truth = batch['ground_truth'].to(device)
        
        output = model(degraded)
        restored = output['restored']
        
        # Only compute PSNR if GT is not empty
        if torch.max(ground_truth) > 0:
            psnr_sum += compute_metrics(restored, ground_truth)
            num_batches += 1
            
    return {'val_psnr': psnr_sum / max(num_batches, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pretrained', type=str, required=True, help="Path to RSUIGM best checkpoint")
    parser.add_argument('--raw_dir', type=str, default="/home/user1/minorur/UIEB/Raw/raw-890")
    parser.add_argument('--ref_dir', type=str, default="/home/user1/minorur/UIEB/Reference/reference-890")
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()

    print("=" * 60)
    print("PhyRestore-Net UDA Fine-Tuning (UIEB)")
    print("=" * 60)
    
    device = config.DEVICE
    uda_save_dir = Path(config.SAVE_DIR) / "uda_uieb"
    uda_save_dir.mkdir(parents=True, exist_ok=True)
    
    # ── Create dataloaders ──
    print("\n[1] Creating UIEB dataloaders...")
    train_loader, val_loader = create_uieb_dataloaders(
        raw_dir=args.raw_dir,
        ref_dir=args.ref_dir,
        img_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
    )
    
    # ── Create model ──
    print(f"\n[2] Loading Pretrained PhyRestore-Net from {args.pretrained}...")
    model = PhyRestoreNet(
        beta_d_weights_path=config.BETA_D_WEIGHTS,
        kd_binf_weights_path=config.KD_BINF_WEIGHTS,
        encoder_pretrained=False,
        use_depth_anything=True,
    ).to(device)
    
    # Load weights
    checkpoint = torch.load(args.pretrained, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("Successfully loaded pre-trained RSUIGM weights!")
    
    # Unfreeze encoder for full domain adaptation
    model.unfreeze_encoder()
    
    # ── Optimizer (VERY LOW LR to prevent catastrophic forgetting) ──
    lr = 1e-5
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=config.WEIGHT_DECAY,
    )
    
    # ── Training loop ──
    print(f"\n[3] Starting UDA training for {args.epochs} epochs...")
    best_psnr = 0.0
    log_path = uda_save_dir / "uda_log.csv"
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        
        # Train
        train_losses = train_one_epoch_uda(model, train_loader, optimizer, device, epoch)
        
        # Validate
        val_metrics = validate_uda(model, val_loader, device)
        
        elapsed = time.time() - start_time
        
        print(f"Epoch [{epoch}/{args.epochs}] "
              f"UDA Loss: {train_losses['total']:.4f} (Recon: {train_losses['physics_recon']:.4f}) | "
              f"Val PSNR: {val_metrics['val_psnr']:.2f} dB | "
              f"Time: {elapsed:.1f}s")
        
        # Log
        log_entry = {
            'epoch': epoch,
            'train_total': train_losses['total'],
            'train_recon': train_losses['physics_recon'],
            'val_psnr': val_metrics['val_psnr'],
            'time': elapsed,
        }
        df = pd.DataFrame([log_entry])
        if epoch == 1:
            df.to_csv(log_path, index=False, mode='w')
        else:
            df.to_csv(log_path, index=False, mode='a', header=False)
        
        # Save best model
        if val_metrics['val_psnr'] > best_psnr:
            best_psnr = val_metrics['val_psnr']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_psnr': best_psnr,
            }, str(uda_save_dir / "uda_best_model.pth"))
            print(f"  -> Saved new best model (PSNR: {best_psnr:.2f})")

    print("\n" + "=" * 60)
    print(f"UDA Training complete! Best Val PSNR: {best_psnr:.2f}")
    print(f"Checkpoints saved to: {uda_save_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
