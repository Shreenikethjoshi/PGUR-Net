"""
PhyRestore-Net Mixed Real-World Supervised Fine-Tuning
Trains on a 50/50 split of UIEB and LSUI datasets using supervised losses.
"""
import sys
import time
import argparse
import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from model.phyrestore_net import PhyRestoreNet
from model.losses import CombinedLoss
from data.dataset import create_mixed_dataloaders


def train_one_epoch_mixed(model, dataloader, criterion, optimizer, device, epoch, grad_clip=1.0):
    model.train()
    total_loss = 0.0
    loss_accum = {k: 0.0 for k in ['l1', 'ssim', 'perceptual', 'physics', 'edge', 'total']}
    num_batches = 0
    
    for batch_idx, batch in enumerate(dataloader):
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
        
        optimizer.zero_grad()
        loss.backward()
        
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 
                grad_clip
            )
        
        optimizer.step()
        
        total_loss += loss.item()
        for k, v in loss_dict.items():
            if isinstance(v, torch.Tensor):
                loss_accum[k] += v.item()
            else:
                loss_accum[k] += v
        num_batches += 1
        
        if (batch_idx + 1) % config.LOG_INTERVAL == 0:
            avg_loss = total_loss / num_batches
            print(f"  [Mixed] Epoch [{epoch}] Batch [{batch_idx+1}/{len(dataloader)}] "
                  f"Loss: {avg_loss:.4f}", flush=True)
            
    return {k: v / max(num_batches, 1) for k, v in loss_accum.items()}


@torch.no_grad()
def validate_mixed(model, dataloader, criterion, device):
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
        
    return {k: v / max(num_batches, 1) for k, v in loss_accum.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pretrained', type=str, required=True, help="Path to RSUIGM best checkpoint")
    parser.add_argument('--uieb_raw', type=str, default="/home/user1/minorur/UIEB/Raw/raw-890")
    parser.add_argument('--uieb_ref', type=str, default="/home/user1/minorur/UIEB/Reference/reference-890")
    parser.add_argument('--lsui_raw', type=str, default="/home/user1/minorur/LSUI/input")
    parser.add_argument('--lsui_ref', type=str, default="/home/user1/minorur/LSUI/GT")
    parser.add_argument('--epochs', type=int, default=50)
    args = parser.parse_args()

    print("=" * 60)
    print("PhyRestore-Net Supervised Mixed Fine-Tuning (UIEB + LSUI)")
    print("=" * 60)
    
    device = config.DEVICE
    save_dir = Path(config.SAVE_DIR) / "mixed_real"
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # ── Create dataloaders ──
    print("\n[1] Creating Mixed dataloaders...")
    train_loader, val_loader = create_mixed_dataloaders(
        uieb_raw=args.uieb_raw,
        uieb_ref=args.uieb_ref,
        lsui_raw=args.lsui_raw,
        lsui_ref=args.lsui_ref,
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
    
    checkpoint = torch.load(args.pretrained, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print("Successfully loaded pre-trained RSUIGM weights!")
    
    # Unfreeze encoder for full domain adaptation
    model.unfreeze_encoder()
    
    # ── Loss ──
    # We use the standard combined loss, but for real images physics loss is a bit loose
    criterion = CombinedLoss(weights=config.LOSS_WEIGHTS).to(device)
    
    # ── Optimizer ──
    # Extremely low learning rate to prevent gradient explosion
    lr = 5e-6
    optimizer = optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    
    # ── Training loop ──
    print(f"\n[3] Starting Mixed Supervised training for {args.epochs} epochs...")
    best_val_loss = float('inf')
    log_path = save_dir / "mixed_log.csv"
    
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        
        train_losses = train_one_epoch_mixed(model, train_loader, criterion, optimizer, device, epoch, grad_clip=0.5)
        val_losses = validate_mixed(model, val_loader, criterion, device)
        scheduler.step()
        
        elapsed = time.time() - start_time
        
        print(f"Epoch [{epoch}/{args.epochs}] "
              f"Train Loss: {train_losses['total']:.4f} | "
              f"Val Loss: {val_losses['total']:.4f} | "
              f"SSIM: {val_losses['ssim']:.4f} | "
              f"Time: {elapsed:.1f}s")
        
        # Log
        log_entry = {
            'epoch': epoch,
            'train_total': train_losses['total'],
            'val_total': val_losses['total'],
            'val_ssim': val_losses['ssim'],
            'val_l1': val_losses['l1'],
            'time': elapsed,
        }
        df = pd.DataFrame([log_entry])
        if epoch == 1:
            df.to_csv(log_path, index=False, mode='w')
        else:
            df.to_csv(log_path, index=False, mode='a', header=False)
        
        # Save best model
        if val_losses['total'] < best_val_loss:
            best_val_loss = val_losses['total']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_loss': best_val_loss,
            }, str(save_dir / "mixed_best_model1.pth"))
            print(f"  -> Saved new best model (Loss: {best_val_loss:.4f})")

    print("\n" + "=" * 60)
    print(f"Mixed Training complete! Best Val Loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {save_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
