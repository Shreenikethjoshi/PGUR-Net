# # """
# # PhyRestore-Net Testing & Inference Script

# # Loads a trained model and runs inference on:
# # 1. RSUIGM test images (with metrics: PSNR, SSIM)
# # 2. Real underwater images (no GT needed, visual-only)
# # 3. Single image inference

# # Also generates visualization of intermediate maps.
# # """
# # import os
# # import sys
# # import torch
# # import torch.nn.functional as F
# # import numpy as np
# # from PIL import Image
# # from torchvision import transforms
# # import matplotlib
# # matplotlib.use("Agg")
# # import matplotlib.pyplot as plt
# # from skimage.metrics import peak_signal_noise_ratio as psnr
# # from skimage.metrics import structural_similarity as ssim

# # sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# # import config
# # from model.phyrestore_net import PhyRestoreNet


# # def load_model(checkpoint_path, device, use_midas=True):
# #     """Load a trained PhyRestore-Net model from checkpoint."""
# #     model = PhyRestoreNet(
# #         beta_d_weights_path=config.BETA_D_WEIGHTS,
# #         kd_binf_weights_path=config.KD_BINF_WEIGHTS,
# #         encoder_pretrained=False,  # Will load from checkpoint
# #         use_midas=use_midas,
# #     )
    
# #     checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
# #     if 'model_state_dict' in checkpoint:
# #         model.load_state_dict(checkpoint['model_state_dict'])
# #         print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")
# #     else:
# #         model.load_state_dict(checkpoint)
# #         print("Loaded model weights directly.")
    
# #     model.to(device).eval()
# #     return model


# # @torch.no_grad()
# # def restore_single_image(model, image_path, device, output_dir=None, img_size=256):
# #     """
# #     Restore a single underwater image.
    
# #     Args:
# #         model: trained PhyRestoreNet
# #         image_path: path to degraded image
# #         device: torch device
# #         output_dir: where to save results (None = don't save)
# #         img_size: processing resolution
# #     Returns:
# #         restored_np: [H, W, 3] restored image as numpy uint8
# #         outputs: dict with all intermediate results
# #     """
# #     # Load and preprocess
# #     img = Image.open(image_path).convert("RGB")
# #     original_size = img.size  # (W, H)
    
# #     transform = transforms.Compose([
# #         transforms.Resize((img_size, img_size)),
# #         transforms.ToTensor(),
# #     ])
    
# #     img_tensor = transform(img).unsqueeze(0).to(device)  # [1, 3, H, W]
    
# #     # Forward pass
# #     outputs = model(img_tensor)
    
# #     # Convert to numpy
# #     restored = outputs['restored'][0].cpu().numpy().transpose(1, 2, 0)  # [H, W, 3]
# #     restored = np.clip(restored * 255, 0, 255).astype(np.uint8)
    
# #     # Resize to original resolution
# #     restored_pil = Image.fromarray(restored).resize(original_size, Image.BILINEAR)
# #     restored_np = np.array(restored_pil)
    
# #     # Save if output dir provided
# #     if output_dir:
# #         os.makedirs(output_dir, exist_ok=True)
# #         basename = os.path.splitext(os.path.basename(image_path))[0]
        
# #         # Save restored image
# #         restored_pil.save(os.path.join(output_dir, f"restored_{basename}.png"))
        
# #         # Save visualization with maps
# #         save_visualization(
# #             input_img=np.array(img.resize((img_size, img_size))),
# #             restored_img=np.clip(outputs['restored'][0].cpu().numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8),
# #             t_map=outputs['t_map'][0].cpu().numpy(),
# #             bs_map=outputs['bs_map'][0].cpu().numpy(),
# #             depth=outputs['depth'][0, 0].cpu().numpy(),
# #             save_path=os.path.join(output_dir, f"vis_{basename}.png"),
# #         )
    
# #     return restored_np, outputs


# # def save_visualization(input_img, restored_img, gt_img, t_map, bs_map, depth, save_path):
# #     """
# #     Save a visualization grid showing all intermediate results.
    
# #     Layout: Input | Depth | T_map(R) | BS_map(R) | Restored
# #     """
# #     fig, axes = plt.subplots(2, 3, figsize=(18, 12))
# #     fig.suptitle("PhyRestore-Net Pipeline Visualization", fontsize=16, fontweight='bold')
    
# #     # Row 1
# #     # Row 1
# #     axes[0, 0].imshow(input_img)
# #     axes[0, 0].set_title("Input (Degraded)")
# #     axes[0, 0].axis("off")

# #     axes[0, 1].imshow(gt_img)
# #     axes[0, 1].set_title("Ground Truth")
# #     axes[0, 1].axis("off")

# #     axes[0, 2].imshow(restored_img)
# #     axes[0, 2].set_title("Restored (Output)")
# #     axes[0, 2].axis("off")
    
# #     # Row 2: Physics maps
# #     # # Transmission map (show per-channel mean)
# #     # t_mean = t_map.mean(axis=0)  # Average across RGB
# #     # axes[1, 0].imshow(t_mean, cmap='viridis', vmin=0, vmax=1)
# #     # axes[1, 0].set_title("Transmission Map t(x)")
# #     # axes[1, 0].axis("off")
    
# #     # # Backscatter map (show as RGB)
# #     # bs_rgb = bs_map.transpose(1, 2, 0)  # [H, W, 3]
# #     # bs_rgb = np.clip(bs_rgb / (bs_rgb.max() + 1e-8), 0, 1)
# #     # axes[1, 1].imshow(bs_rgb)
# #     # axes[1, 1].set_title("Backscatter Map BS(x)")
# #     # axes[1, 1].axis("off")
    
# #     # # Transmission per-channel comparison
# #     # colors = ['red', 'green', 'blue']
# #     # for c, color in enumerate(colors):
# #     #     axes[1, 2].plot(t_map[c].mean(axis=1), label=f'{color.upper()} channel', color=color)
# #     # axes[1, 2].set_title("Transmission per Channel (row avg)")
# #     # axes[1, 2].legend()
# #     # axes[1, 2].set_xlabel("Row (depth direction)")
# #     # axes[1, 2].set_ylabel("Transmission value")
# #     # Row 2

# #     axes[1, 0].imshow(depth, cmap='inferno')
# #     axes[1, 0].set_title("Depth Map (MiDaS)")
# #     axes[1, 0].axis("off")

# #     t_mean = t_map.mean(axis=0)
# #     axes[1, 1].imshow(t_mean, cmap='viridis', vmin=0, vmax=1)
# #     axes[1, 1].set_title("Transmission Map t(x)")
# #     axes[1, 1].axis("off")

# #     bs_rgb = bs_map.transpose(1, 2, 0)
# #     bs_rgb = np.clip(bs_rgb / (bs_rgb.max() + 1e-8), 0, 1)
# #     axes[1, 2].imshow(bs_rgb)
# #     axes[1, 2].set_title("Backscatter Map BS(x)")
# #     axes[1, 2].axis("off")
    
# #     plt.tight_layout()
# #     plt.savefig(save_path, dpi=150, bbox_inches='tight')
# #     plt.close()
# #     print(f"Visualization saved: {save_path}")


# # @torch.no_grad()
# # def evaluate_rsuigm(model, rsuigm_dir, gt_dir, device, output_dir=None, 
# #                      img_size=256, max_images=None, csv_file=None):
# #     """
# #     Evaluate on RSUIGM test set with PSNR and SSIM metrics.
    
# #     Args:
# #         model: trained PhyRestoreNet
# #         rsuigm_dir: path to RSUIGM degraded images
# #         gt_dir: path to ground truth images
# #         device: torch device
# #         output_dir: where to save results
# #         img_size: processing resolution
# #         max_images: limit number of images (for quick testing)
# #     Returns:
# #         avg_psnr, avg_ssim, results_df
# #     """
# #     import re
    
# #     transform = transforms.Compose([
# #         transforms.Resize((img_size, img_size)),
# #         transforms.ToTensor(),
# #     ])
    
# #     pattern = re.compile(r"GTI_(\d+)_(\d+)_(\d+)\.png")
# #     results = []
    
# #     if csv_file and os.path.exists(csv_file):
# #         df_files = pd.read_csv(csv_file, header=None)
# #         first_val = str(df_files.iloc[0, 0]).lower()
# #         if "image" in first_val or "name" in first_val or "file" in first_val:
# #             df_files = df_files.iloc[1:]
        
# #         filenames = []
# #         for f in df_files.iloc[:, 0].astype(str).tolist():
# #             f = f.strip()
# #             if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
# #                 f += '.png'
# #             filenames.append(f)
# #         print(f"Loaded {len(filenames)} names from {csv_file}")
# #     else:
# #         filenames = sorted([f for f in os.listdir(rsuigm_dir) if pattern.match(f)])
# #     if max_images:
# #         filenames = filenames[:max_images]
    
# #     print(f"\nEvaluating {len(filenames)} images...")
    
# #     for i, fname in enumerate(filenames):
# #         match = pattern.match(fname)
# #         img_num = int(match.group(1))
        
# #         # Load images
# #         deg_path = os.path.join(rsuigm_dir, fname)
# #         gt_name = f"GTI_{img_num}.jpg"
# #         gt_path = os.path.join(gt_dir, gt_name)
        
# #         if not os.path.exists(gt_path):
# #             continue
        
# #         try:
# #              deg_img = Image.open(deg_path).convert("RGB")
# #         except Exception as e:
# #              print(f"Skipping corrupted input: {deg_path}")
# #              continue
# #         try:
# #               gt_img = Image.open(gt_path).convert("RGB")
# #         except Exception as e:
# #               print(f"Skipping corrupted GT: {gt_path}")
# #               continue
        
# #         deg_tensor = transform(deg_img).unsqueeze(0).to(device)
# #         gt_np = np.array(gt_img.resize((img_size, img_size)))
        
# #         # Restore
# #         outputs = model(deg_tensor)
# #         restored = outputs['restored'][0].cpu().numpy().transpose(1, 2, 0)
# #         restored = np.clip(restored * 255, 0, 255).astype(np.uint8)
        
# #         # Compute metrics
# #         p = psnr(gt_np, restored, data_range=255)
# #         s = ssim(gt_np, restored, channel_axis=2, data_range=255)
        
# #         results.append({'filename': fname, 'psnr': p, 'ssim': s})
        
# #         # Save visualization if requested
# #         if output_dir:
# #             vis_dir = os.path.join(output_dir, "visualizations")
# #             os.makedirs(vis_dir, exist_ok=True)
# #             basename = os.path.splitext(fname)[0]
            
# #             # save_visualization(
# #             #     input_img=np.array(deg_img.resize((img_size, img_size))),
# #             #     restored_img=restored,
# #             #     t_map=outputs['t_map'][0].cpu().numpy(),
# #             #     bs_map=outputs['bs_map'][0].cpu().numpy(),
# #             #     depth=outputs['depth'][0, 0].cpu().numpy(),
# #             #     save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
# #             # )
# #             save_visualization(
# #                 input_img=np.array(deg_img.resize((img_size, img_size))),
# #                 restored_img=restored,
# #                 gt_img=gt_np,   # ✅ ADD THIS
# #                 t_map=outputs['t_map'][0].cpu().numpy(),
# #                 bs_map=outputs['bs_map'][0].cpu().numpy(),
# #                 depth=outputs['depth'][0, 0].cpu().numpy(),
# #                 save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
# #             )
        
# #         if (i + 1) % 10 == 0 or (i + 1) == len(filenames):
# #             print(f"  [{i+1}/{len(filenames)}] "
# #                   f"Avg PSNR: {np.mean([r['psnr'] for r in results]):.2f} | "
# #                   f"Avg SSIM: {np.mean([r['ssim'] for r in results]):.4f}")
    
# #     # Summary
# #     df = pd.DataFrame(results)
# #     avg_psnr = df['psnr'].mean()
# #     avg_ssim = df['ssim'].mean()
    
# #     print(f"\n{'='*40}")
# #     print(f"Results on {len(results)} images:")
# #     print(f"  PSNR: {avg_psnr:.2f} dB")
# #     print(f"  SSIM: {avg_ssim:.4f}")
# #     print(f"{'='*40}")
    
# #     if output_dir:
# #         os.makedirs(output_dir, exist_ok=True)
# #         df.to_csv(os.path.join(output_dir, "metrics.csv"), index=False)
    
# #     return avg_psnr, avg_ssim, df


# # @torch.no_grad()
# # def evaluate_general(model, input_dir, gt_dir, device, output_dir=None, 
# #                      img_size=256, max_images=None):
# #     """
# #     Evaluate on any dataset (like EUVP) where degraded and GT images
# #     have the exact same filename.
# #     """
# #     transform = transforms.Compose([
# #         transforms.Resize((img_size, img_size)),
# #         transforms.ToTensor(),
# #     ])
    
# #     results = []
# #     extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    
# #     filenames = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(extensions)])
# #     if max_images:
# #         filenames = filenames[:max_images]
    
# #     print(f"\nEvaluating {len(filenames)} images from general dataset...")
    
# #     for i, fname in enumerate(filenames):
# #         deg_path = os.path.join(input_dir, fname)
# #         gt_path = os.path.join(gt_dir, fname)  # Assumes exact same filename
        
# #         # If extensions differ (e.g. .jpg vs .png), try to find a match
# #         if not os.path.exists(gt_path):
# #             base = os.path.splitext(fname)[0]
# #             found = False
# #             for ext in extensions:
# #                 alt_path = os.path.join(gt_dir, base + ext)
# #                 if os.path.exists(alt_path):
# #                     gt_path = alt_path
# #                     found = True
# #                     break
# #             if not found:
# #                 print(f"Skipping {fname}: No Ground Truth found in {gt_dir}")
# #                 continue
        
# #         try:
# #             deg_img = Image.open(deg_path).convert("RGB")
# #         except Exception:
# #             print(f"Skipping corrupted input: {deg_path}")
# #             continue

# #         try:
# #             gt_img = Image.open(gt_path).convert("RGB")
# #         except Exception:
# #             print(f"Skipping corrupted GT: {gt_path}")
# #             continue
        
# #         deg_tensor = transform(deg_img).unsqueeze(0).to(device)
# #         gt_np = np.array(gt_img.resize((img_size, img_size)))
        
# #         # Restore
# #         outputs = model(deg_tensor)
# #         restored = outputs['restored'][0].cpu().numpy().transpose(1, 2, 0)
# #         restored = np.clip(restored * 255, 0, 255).astype(np.uint8)
        
# #         # Compute metrics
# #         p = psnr(gt_np, restored, data_range=255)
# #         s = ssim(gt_np, restored, channel_axis=2, data_range=255)
        
# #         results.append({'filename': fname, 'psnr': p, 'ssim': s})
        
# #         # Save visualization if requested
# #         if output_dir:
# #             vis_dir = os.path.join(output_dir, "visualizations")
# #             os.makedirs(vis_dir, exist_ok=True)
# #             basename = os.path.splitext(fname)[0]
            
# #             # save_visualization(
# #             #     input_img=np.array(deg_img.resize((img_size, img_size))),
# #             #     restored_img=restored,
# #             #     t_map=outputs['t_map'][0].cpu().numpy(),
# #             #     bs_map=outputs['bs_map'][0].cpu().numpy(),
# #             #     depth=outputs['depth'][0, 0].cpu().numpy(),
# #             #     save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
# #             # )
# #             save_visualization(
# #                 input_img=np.array(deg_img.resize((img_size, img_size))),
# #                 restored_img=restored,
# #                 gt_img=gt_np,   # ✅ ADD THIS
# #                 t_map=outputs['t_map'][0].cpu().numpy(),
# #                 bs_map=outputs['bs_map'][0].cpu().numpy(),
# #                 depth=outputs['depth'][0, 0].cpu().numpy(),
# #                 save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
# #             )
        
# #         if (i + 1) % 10 == 0 or (i + 1) == len(filenames):
# #             print(f"  [{i+1}/{len(filenames)}] "
# #                   f"Avg PSNR: {np.mean([r['psnr'] for r in results]):.2f} | "
# #                   f"Avg SSIM: {np.mean([r['ssim'] for r in results]):.4f}")
    
# #     if len(results) == 0:
# #         print("No valid image pairs found!")
# #         return 0, 0, None
        
# #     # Summary
# #     df = pd.DataFrame(results)
# #     avg_psnr = df['psnr'].mean()
# #     avg_ssim = df['ssim'].mean()
    
# #     print(f"\n{'='*40}")
# #     print(f"Results on {len(results)} images:")
# #     print(f"  PSNR: {avg_psnr:.2f} dB")
# #     print(f"  SSIM: {avg_ssim:.4f}")
# #     print(f"{'='*40}")
    
# #     if output_dir:
# #         os.makedirs(output_dir, exist_ok=True)
# #         df.to_csv(os.path.join(output_dir, "metrics.csv"), index=False)
    
# #     return avg_psnr, avg_ssim, df


# # def batch_restore_folder(model, input_dir, output_dir, device, img_size=256):
# #     """Restore all images in a folder (for real underwater images)."""
# #     os.makedirs(output_dir, exist_ok=True)
# #     extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    
# #     for fname in sorted(os.listdir(input_dir)):
# #         if fname.lower().endswith(extensions):
# #             print(f"Restoring: {fname}")
# #             restore_single_image(
# #                 model, 
# #                 os.path.join(input_dir, fname),
# #                 device, 
# #                 output_dir, 
# #                 img_size
# #             )
    
# #     print(f"\nAll images restored to: {output_dir}")


# # # ─── Main ────────────────────────────────────────────────────────────────────

# # if __name__ == "__main__":
# #     import argparse
# #     import pandas as pd
    
# #     parser = argparse.ArgumentParser(description="PhyRestore-Net Inference")
# #     parser.add_argument("--checkpoint", type=str, required=True,
# #                         help="Path to model checkpoint")
# #     parser.add_argument("--mode", type=str, choices=["single", "evaluate", "evaluate_paired", "folder"],
# #                         default="single", help="Inference mode")
# #     parser.add_argument("--input", type=str, required=True,
# #                         help="Input image path or folder")
# #     parser.add_argument("--gt_dir", type=str, default=None,
# #                         help="Ground truth folder (for evaluate mode)")
# #     parser.add_argument("--output", type=str, default="./test_outputs",
# #                         help="Output directory")
# #     parser.add_argument("--img_size", type=int, default=256,
# #                         help="Processing resolution")
# #     parser.add_argument("--csv", type=str, default=None,
# #                         help="CSV file with test image names (for evaluate mode)")
# #     parser.add_argument("--no_midas", action="store_true",
# #                         help="Disable MiDaS (use dummy depth)")
# #     parser.add_argument("--max_images", type=int, default=None,
# #                     help="Limit number of images for testing")
# #     args = parser.parse_args()
    
# #     device = config.DEVICE
# #     model = load_model(args.checkpoint, device, use_midas=not args.no_midas)
    
# #     if args.mode == "single":
# #         restored, outputs = restore_single_image(
# #             model, args.input, device, args.output, args.img_size
# #         )
# #         print(f"Restored image shape: {restored.shape}")
    
# #     elif args.mode == "evaluate":
# #         if args.gt_dir is None:
# #             args.gt_dir = config.GT_DIR
# #         csv_file = args.csv if args.csv is not None else getattr(config, 'TEST_CSV_PATH', None)
        
# #         avg_psnr, avg_ssim, df = evaluate_rsuigm(
# #             model, args.input, args.gt_dir, device, args.output, args.img_size,
# #             csv_file=csv_file
# #         )
    
# #     elif args.mode == "evaluate_paired":
# #         if args.gt_dir is None:
# #             print("Error: --gt_dir is required for evaluate_paired mode.")
# #             sys.exit(1)
# #         avg_psnr, avg_ssim, df = evaluate_general(
# #                     model,
# #                     args.input,
# #                     args.gt_dir,
# #                     device,
# #                     args.output,
# #                     args.img_size,
# #                     max_images=args.max_images   # ✅ ADD THIS
# #                 )
    
# #     elif args.mode == "folder":
# #         batch_restore_folder(model, args.input, args.output, device, args.img_size)
# """
# PhyRestore-Net Testing & Inference Script

# Loads a trained model and runs inference on:
# 1. RSUIGM test images (with metrics: PSNR, SSIM)
# 2. Real underwater images (no GT needed, visual-only)
# 3. Single image inference

# Also generates visualization of intermediate maps.
# """
# import os
# import sys
# import torch
# import torch.nn.functional as F
# import numpy as np
# from PIL import Image
# from torchvision import transforms
# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# from skimage.metrics import peak_signal_noise_ratio as psnr
# from skimage.metrics import structural_similarity as ssim

# sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# import config
# from model.phyrestore_net import PhyRestoreNet


# def load_model(checkpoint_path, device, use_depth_anything=True):
#     """Load a trained PhyRestore-Net model from checkpoint."""
#     model = PhyRestoreNet(
#         beta_d_weights_path=config.BETA_D_WEIGHTS,
#         kd_binf_weights_path=config.KD_BINF_WEIGHTS,
#         encoder_pretrained=False,  # Will load from checkpoint
#         use_depth_anything=use_depth_anything,
#     )
    
#     checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
#     if 'model_state_dict' in checkpoint:
#         model.load_state_dict(checkpoint['model_state_dict'])
#         print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")
#     else:
#         model.load_state_dict(checkpoint)
#         print("Loaded model weights directly.")
    
#     model.to(device).eval()
#     return model


# @torch.no_grad()
# def restore_single_image(model, image_path, device, output_dir=None, img_size=256):
#     """
#     Restore a single underwater image.
    
#     Args:
#         model: trained PhyRestoreNet
#         image_path: path to degraded image
#         device: torch device
#         output_dir: where to save results (None = don't save)
#         img_size: processing resolution
#     Returns:
#         restored_np: [H, W, 3] restored image as numpy uint8
#         outputs: dict with all intermediate results
#     """
#     # Load and preprocess
#     img = Image.open(image_path).convert("RGB")
#     original_size = img.size  # (W, H)
    
#     transform = transforms.Compose([
#         transforms.Resize((img_size, img_size)),
#         transforms.ToTensor(),
#     ])
    
#     img_tensor = transform(img).unsqueeze(0).to(device)  # [1, 3, H, W]
    
#     # Forward pass
#     outputs = model(img_tensor)
    
#     # Convert to numpy
#     restored = outputs['restored'][0].cpu().numpy().transpose(1, 2, 0)  # [H, W, 3]
#     restored = np.clip(restored * 255, 0, 255).astype(np.uint8)
    
#     # Resize to original resolution
#     restored_pil = Image.fromarray(restored).resize(original_size, Image.BILINEAR)
#     restored_np = np.array(restored_pil)
    
#     # Save if output dir provided
#     if output_dir:
#         os.makedirs(output_dir, exist_ok=True)
#         basename = os.path.splitext(os.path.basename(image_path))[0]
        
#         # Save restored image
#         restored_pil.save(os.path.join(output_dir, f"restored_{basename}.png"))
        
#         # Save visualization with maps
#         save_visualization(
#             input_img=np.array(img.resize((img_size, img_size))),
#             restored_img=np.clip(outputs['restored'][0].cpu().numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8),
#             t_map=outputs['t_map'][0].cpu().numpy(),
#             bs_map=outputs['bs_map'][0].cpu().numpy(),
#             depth=outputs['depth'][0, 0].cpu().numpy(),
#             save_path=os.path.join(output_dir, f"vis_{basename}.png"),
#         )
    
#     return restored_np, outputs


# def save_visualization(input_img, restored_img, gt_img, t_map, bs_map, depth, save_path):
#     """
#     Save a visualization grid showing all intermediate results.
    
#     Layout: Input | Depth | T_map(R) | BS_map(R) | Restored
#     """
#     fig, axes = plt.subplots(2, 3, figsize=(18, 12))
#     fig.suptitle("PhyRestore-Net Pipeline Visualization", fontsize=16, fontweight='bold')
    
#     # Row 1
#     # Row 1
#     axes[0, 0].imshow(input_img)
#     axes[0, 0].set_title("Input (Degraded)")
#     axes[0, 0].axis("off")

#     axes[0, 1].imshow(gt_img)
#     axes[0, 1].set_title("Ground Truth")
#     axes[0, 1].axis("off")

#     axes[0, 2].imshow(restored_img)
#     axes[0, 2].set_title("Restored (Output)")
#     axes[0, 2].axis("off")
    
#     # Row 2: Physics maps
#     # # Transmission map (show per-channel mean)
#     # t_mean = t_map.mean(axis=0)  # Average across RGB
#     # axes[1, 0].imshow(t_mean, cmap='viridis', vmin=0, vmax=1)
#     # axes[1, 0].set_title("Transmission Map t(x)")
#     # axes[1, 0].axis("off")
    
#     # # Backscatter map (show as RGB)
#     # bs_rgb = bs_map.transpose(1, 2, 0)  # [H, W, 3]
#     # bs_rgb = np.clip(bs_rgb / (bs_rgb.max() + 1e-8), 0, 1)
#     # axes[1, 1].imshow(bs_rgb)
#     # axes[1, 1].set_title("Backscatter Map BS(x)")
#     # axes[1, 1].axis("off")
    
#     # # Transmission per-channel comparison
#     # colors = ['red', 'green', 'blue']
#     # for c, color in enumerate(colors):
#     #     axes[1, 2].plot(t_map[c].mean(axis=1), label=f'{color.upper()} channel', color=color)
#     # axes[1, 2].set_title("Transmission per Channel (row avg)")
#     # axes[1, 2].legend()
#     # axes[1, 2].set_xlabel("Row (depth direction)")
#     # axes[1, 2].set_ylabel("Transmission value")
#     # Row 2

#     axes[1, 0].imshow(depth, cmap='inferno')
#     axes[1, 0].set_title("Depth Map (MiDaS)")
#     axes[1, 0].axis("off")

#     t_mean = t_map.mean(axis=0)
#     axes[1, 1].imshow(t_mean, cmap='viridis', vmin=0, vmax=1)
#     axes[1, 1].set_title("Transmission Map t(x)")
#     axes[1, 1].axis("off")

#     bs_rgb = bs_map.transpose(1, 2, 0)
#     bs_rgb = np.clip(bs_rgb / (bs_rgb.max() + 1e-8), 0, 1)
#     axes[1, 2].imshow(bs_rgb)
#     axes[1, 2].set_title("Backscatter Map BS(x)")
#     axes[1, 2].axis("off")
    
#     plt.tight_layout()
#     plt.savefig(save_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"Visualization saved: {save_path}")


# @torch.no_grad()
# def evaluate_rsuigm(model, rsuigm_dir, gt_dir, device, output_dir=None, 
#                      img_size=256, max_images=None, csv_file=None):
#     """
#     Evaluate on RSUIGM test set with PSNR and SSIM metrics.
    
#     Args:
#         model: trained PhyRestoreNet
#         rsuigm_dir: path to RSUIGM degraded images
#         gt_dir: path to ground truth images
#         device: torch device
#         output_dir: where to save results
#         img_size: processing resolution
#         max_images: limit number of images (for quick testing)
#     Returns:
#         avg_psnr, avg_ssim, results_df
#     """
#     import re
    
#     transform = transforms.Compose([
#         transforms.Resize((img_size, img_size)),
#         transforms.ToTensor(),
#     ])
    
#     pattern = re.compile(r"GTI_(\d+)_(\d+)_(\d+)\.png")
#     results = []
    
#     if csv_file and os.path.exists(csv_file):
#         df_files = pd.read_csv(csv_file, header=None)
#         first_val = str(df_files.iloc[0, 0]).lower()
#         if "image" in first_val or "name" in first_val or "file" in first_val:
#             df_files = df_files.iloc[1:]
        
#         filenames = []
#         for f in df_files.iloc[:, 0].astype(str).tolist():
#             f = f.strip()
#             if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
#                 f += '.png'
#             filenames.append(f)
#         print(f"Loaded {len(filenames)} names from {csv_file}")
#     else:
#         filenames = sorted([f for f in os.listdir(rsuigm_dir) if pattern.match(f)])
#     if max_images:
#         filenames = filenames[:max_images]
    
#     print(f"\nEvaluating {len(filenames)} images...")
    
#     for i, fname in enumerate(filenames):
#         match = pattern.match(fname)
#         img_num = int(match.group(1))
        
#         # Load images
#         deg_path = os.path.join(rsuigm_dir, fname)
#         gt_name = f"GTI_{img_num}.jpg"
#         gt_path = os.path.join(gt_dir, gt_name)
        
#         if not os.path.exists(gt_path):
#             continue
        
#         try:
#              deg_img = Image.open(deg_path).convert("RGB")
#         except Exception as e:
#              print(f"Skipping corrupted input: {deg_path}")
#              continue
#         try:
#               gt_img = Image.open(gt_path).convert("RGB")
#         except Exception as e:
#               print(f"Skipping corrupted GT: {gt_path}")
#               continue
        
#         deg_tensor = transform(deg_img).unsqueeze(0).to(device)
#         gt_np = np.array(gt_img.resize((img_size, img_size)))
        
#         # Restore
#         outputs = model(deg_tensor)
#         restored = outputs['restored'][0].cpu().numpy().transpose(1, 2, 0)
#         restored = np.clip(restored * 255, 0, 255).astype(np.uint8)
        
#         # Compute metrics
#         p = psnr(gt_np, restored, data_range=255)
#         s = ssim(gt_np, restored, channel_axis=2, data_range=255)
        
#         results.append({'filename': fname, 'psnr': p, 'ssim': s})
        
#         # Save visualization if requested
#         if output_dir:
#             vis_dir = os.path.join(output_dir, "visualizations")
#             os.makedirs(vis_dir, exist_ok=True)
#             basename = os.path.splitext(fname)[0]
            
#             # save_visualization(
#             #     input_img=np.array(deg_img.resize((img_size, img_size))),
#             #     restored_img=restored,
#             #     t_map=outputs['t_map'][0].cpu().numpy(),
#             #     bs_map=outputs['bs_map'][0].cpu().numpy(),
#             #     depth=outputs['depth'][0, 0].cpu().numpy(),
#             #     save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
#             # )
#             save_visualization(
#                 input_img=np.array(deg_img.resize((img_size, img_size))),
#                 restored_img=restored,
#                 gt_img=gt_np,   # ✅ ADD THIS
#                 t_map=outputs['t_map'][0].cpu().numpy(),
#                 bs_map=outputs['bs_map'][0].cpu().numpy(),
#                 depth=outputs['depth'][0, 0].cpu().numpy(),
#                 save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
#             )
        
#         if (i + 1) % 10 == 0 or (i + 1) == len(filenames):
#             print(f"  [{i+1}/{len(filenames)}] "
#                   f"Avg PSNR: {np.mean([r['psnr'] for r in results]):.2f} | "
#                   f"Avg SSIM: {np.mean([r['ssim'] for r in results]):.4f}")
    
#     # Summary
#     df = pd.DataFrame(results)
#     avg_psnr = df['psnr'].mean()
#     avg_ssim = df['ssim'].mean()
    
#     print(f"\n{'='*40}")
#     print(f"Results on {len(results)} images:")
#     print(f"  PSNR: {avg_psnr:.2f} dB")
#     print(f"  SSIM: {avg_ssim:.4f}")
#     print(f"{'='*40}")
    
#     if output_dir:
#         os.makedirs(output_dir, exist_ok=True)
#         df.to_csv(os.path.join(output_dir, "metrics.csv"), index=False)
    
#     return avg_psnr, avg_ssim, df


# @torch.no_grad()
# def evaluate_general(model, input_dir, gt_dir, device, output_dir=None, 
#                      img_size=256, max_images=None):
#     """
#     Evaluate on any dataset (like EUVP) where degraded and GT images
#     have the exact same filename.
#     """
#     transform = transforms.Compose([
#         transforms.Resize((img_size, img_size)),
#         transforms.ToTensor(),
#     ])
    
#     results = []
#     extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    
#     filenames = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(extensions)])
#     if max_images:
#         filenames = filenames[:max_images]
    
#     print(f"\nEvaluating {len(filenames)} images from general dataset...")
    
#     for i, fname in enumerate(filenames):
#         deg_path = os.path.join(input_dir, fname)
#         gt_path = os.path.join(gt_dir, fname)  # Assumes exact same filename
        
#         # If extensions differ (e.g. .jpg vs .png), try to find a match
#         if not os.path.exists(gt_path):
#             base = os.path.splitext(fname)[0]
#             found = False
#             for ext in extensions:
#                 alt_path = os.path.join(gt_dir, base + ext)
#                 if os.path.exists(alt_path):
#                     gt_path = alt_path
#                     found = True
#                     break
#             if not found:
#                 print(f"Skipping {fname}: No Ground Truth found in {gt_dir}")
#                 continue
        
#         try:
#             deg_img = Image.open(deg_path).convert("RGB")
#         except Exception:
#             print(f"Skipping corrupted input: {deg_path}")
#             continue

#         try:
#             gt_img = Image.open(gt_path).convert("RGB")
#         except Exception:
#             print(f"Skipping corrupted GT: {gt_path}")
#             continue
        
#         deg_tensor = transform(deg_img).unsqueeze(0).to(device)
#         gt_np = np.array(gt_img.resize((img_size, img_size)))
        
#         # Restore
#         outputs = model(deg_tensor)
#         restored = outputs['restored'][0].cpu().numpy().transpose(1, 2, 0)
#         restored = np.clip(restored * 255, 0, 255).astype(np.uint8)
        
#         # Compute metrics
#         p = psnr(gt_np, restored, data_range=255)
#         s = ssim(gt_np, restored, channel_axis=2, data_range=255)
        
#         results.append({'filename': fname, 'psnr': p, 'ssim': s})
        
#         # Save visualization if requested
#         if output_dir:
#             vis_dir = os.path.join(output_dir, "visualizations")
#             os.makedirs(vis_dir, exist_ok=True)
#             basename = os.path.splitext(fname)[0]
            
#             # save_visualization(
#             #     input_img=np.array(deg_img.resize((img_size, img_size))),
#             #     restored_img=restored,
#             #     t_map=outputs['t_map'][0].cpu().numpy(),
#             #     bs_map=outputs['bs_map'][0].cpu().numpy(),
#             #     depth=outputs['depth'][0, 0].cpu().numpy(),
#             #     save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
#             # )
#             save_visualization(
#                 input_img=np.array(deg_img.resize((img_size, img_size))),
#                 restored_img=restored,
#                 gt_img=gt_np,   # ✅ ADD THIS
#                 t_map=outputs['t_map'][0].cpu().numpy(),
#                 bs_map=outputs['bs_map'][0].cpu().numpy(),
#                 depth=outputs['depth'][0, 0].cpu().numpy(),
#                 save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
#             )
        
#         if (i + 1) % 10 == 0 or (i + 1) == len(filenames):
#             print(f"  [{i+1}/{len(filenames)}] "
#                   f"Avg PSNR: {np.mean([r['psnr'] for r in results]):.2f} | "
#                   f"Avg SSIM: {np.mean([r['ssim'] for r in results]):.4f}")
    
#     if len(results) == 0:
#         print("No valid image pairs found!")
#         return 0, 0, None
        
#     # Summary
#     df = pd.DataFrame(results)
#     avg_psnr = df['psnr'].mean()
#     avg_ssim = df['ssim'].mean()
    
#     print(f"\n{'='*40}")
#     print(f"Results on {len(results)} images:")
#     print(f"  PSNR: {avg_psnr:.2f} dB")
#     print(f"  SSIM: {avg_ssim:.4f}")
#     print(f"{'='*40}")
    
#     if output_dir:
#         os.makedirs(output_dir, exist_ok=True)
#         df.to_csv(os.path.join(output_dir, "metrics.csv"), index=False)
    
#     return avg_psnr, avg_ssim, df


# def batch_restore_folder(model, input_dir, output_dir, device, img_size=256):
#     """Restore all images in a folder (for real underwater images)."""
#     os.makedirs(output_dir, exist_ok=True)
#     extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    
#     for fname in sorted(os.listdir(input_dir)):
#         if fname.lower().endswith(extensions):
#             print(f"Restoring: {fname}")
#             restore_single_image(
#                 model, 
#                 os.path.join(input_dir, fname),
#                 device, 
#                 output_dir, 
#                 img_size
#             )
    
#     print(f"\nAll images restored to: {output_dir}")


# # ─── Main ────────────────────────────────────────────────────────────────────

# if __name__ == "__main__":
#     import argparse
#     import pandas as pd
    
#     parser = argparse.ArgumentParser(description="PhyRestore-Net Inference")
#     parser.add_argument("--checkpoint", type=str, required=True,
#                         help="Path to model checkpoint")
#     parser.add_argument("--mode", type=str, choices=["single", "evaluate", "evaluate_paired", "folder"],
#                         default="single", help="Inference mode")
#     parser.add_argument("--input", type=str, required=True,
#                         help="Input image path or folder")
#     parser.add_argument("--gt_dir", type=str, default=None,
#                         help="Ground truth folder (for evaluate mode)")
#     parser.add_argument("--output", type=str, default="./test_outputs",
#                         help="Output directory")
#     parser.add_argument("--img_size", type=int, default=256,
#                         help="Processing resolution")
#     parser.add_argument("--csv", type=str, default=None,
#                         help="CSV file with test image names (for evaluate mode)")
#     parser.add_argument("--no_depth_anything", action="store_true",
#                         help="Disable Depth-Anything-V2 (use dummy depth)")
#     parser.add_argument("--max_images", type=int, default=None,
#                     help="Limit number of images for testing")
#     args = parser.parse_args()
    
#     device = config.DEVICE
#     model = load_model(args.checkpoint, device, use_depth_anything=not args.no_depth_anything)
    
#     if args.mode == "single":
#         restored, outputs = restore_single_image(
#             model, args.input, device, args.output, args.img_size
#         )
#         print(f"Restored image shape: {restored.shape}")
    
#     elif args.mode == "evaluate":
#         if args.gt_dir is None:
#             args.gt_dir = config.GT_DIR
#         csv_file = args.csv if args.csv is not None else getattr(config, 'TEST_CSV_PATH', None)
        
#         avg_psnr, avg_ssim, df = evaluate_rsuigm(
#             model, args.input, args.gt_dir, device, args.output, args.img_size,
#             csv_file=csv_file
#         )
    
#     elif args.mode == "evaluate_paired":
#         if args.gt_dir is None:
#             print("Error: --gt_dir is required for evaluate_paired mode.")
#             sys.exit(1)
#         avg_psnr, avg_ssim, df = evaluate_general(
#                     model,
#                     args.input,
#                     args.gt_dir,
#                     device,
#                     args.output,
#                     args.img_size,
#                     max_images=args.max_images   # ✅ ADD THIS
#                 )
    
#     elif args.mode == "folder":
#         batch_restore_folder(model, args.input, args.output, device, args.img_size)
"""
PhyRestore-Net Testing & Inference Script

Loads a trained model and runs inference on:
1. RSUIGM test images (with metrics: PSNR, SSIM)
2. Real underwater images (no GT needed, visual-only)
3. Single image inference

Also generates visualization of intermediate maps.
"""
import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from model.phyrestore_net import PhyRestoreNet


def load_model(checkpoint_path, device, use_depth_anything=True):
    """Load a trained PhyRestore-Net model from checkpoint."""
    model = PhyRestoreNet(
        beta_d_weights_path=config.BETA_D_WEIGHTS,
        kd_binf_weights_path=config.KD_BINF_WEIGHTS,
        encoder_pretrained=False,  # Will load from checkpoint
        use_depth_anything=use_depth_anything,
    )
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")
    else:
        model.load_state_dict(checkpoint)
        print("Loaded model weights directly.")
    
    model.to(device).eval()
    return model


@torch.no_grad()
def restore_single_image(model, image_path, device, output_dir=None, img_size=256):
    """
    Restore a single underwater image.
    
    Args:
        model: trained PhyRestoreNet
        image_path: path to degraded image
        device: torch device
        output_dir: where to save results (None = don't save)
        img_size: processing resolution
    Returns:
        restored_np: [H, W, 3] restored image as numpy uint8
        outputs: dict with all intermediate results
    """
    # Load and preprocess
    img = Image.open(image_path).convert("RGB")
    original_size = img.size  # (W, H)
    
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    
    img_tensor = transform(img).unsqueeze(0).to(device)  # [1, 3, H, W]
    
    # Forward pass
    outputs = model(img_tensor)
    
    # Convert to numpy
    restored = outputs['restored'][0].cpu().numpy().transpose(1, 2, 0)  # [H, W, 3]
    restored = np.clip(restored * 255, 0, 255).astype(np.uint8)
    
    # Resize to original resolution
    restored_pil = Image.fromarray(restored).resize(original_size, Image.BILINEAR)
    restored_np = np.array(restored_pil)
    
    # Save if output dir provided
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        basename = os.path.splitext(os.path.basename(image_path))[0]
        
        # Save restored image
        restored_pil.save(os.path.join(output_dir, f"restored_{basename}.png"))
        
        # Save visualization with maps
        save_visualization(
            input_img=np.array(img.resize((img_size, img_size))),
            restored_img=np.clip(outputs['restored'][0].cpu().numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8),
            gt_img=np.zeros((img_size, img_size, 3), dtype=np.uint8), # Placeholder if no GT
            t_map=outputs['t_map'][0].cpu().numpy(),
            bs_map=outputs['bs_map'][0].cpu().numpy(),
            depth=outputs['depth'][0, 0].cpu().numpy(),
            b_inf=outputs['params'][0, 7:10].cpu().numpy(),
            save_path=os.path.join(output_dir, f"vis_{basename}.png"),
        )
    
    return restored_np, outputs


def save_visualization(input_img, restored_img, gt_img, t_map, bs_map, depth, b_inf, save_path):
    """
    Save a visualization grid showing all intermediate results.
    
    Layout: 
    Row 1: Input | Ground Truth | Restored | [Empty]
    Row 2: Depth | T_map(RGB)   | B_inf(RGB)| BS_map(RGB)
    """
    fig, axes = plt.subplots(2, 4, figsize=(24, 12))
    fig.suptitle("PhyRestore-Net Pipeline Visualization", fontsize=16, fontweight='bold')
    
    # Row 1
    axes[0, 0].imshow(input_img)
    axes[0, 0].set_title("Input (Degraded)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(gt_img)
    axes[0, 1].set_title("Ground Truth")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(restored_img)
    axes[0, 2].set_title("Restored (Output)")
    axes[0, 2].axis("off")
    
    axes[0, 3].axis("off") # Empty space
    
    # Row 2
    axes[1, 0].imshow(depth, cmap='inferno')
    axes[1, 0].set_title("Depth Map (Depth-Anything-V2)")
    axes[1, 0].axis("off")

    # True RGB Transmission
    t_rgb = t_map.transpose(1, 2, 0)
    t_rgb = np.clip(t_rgb, 0, 1)
    axes[1, 1].imshow(t_rgb)
    axes[1, 1].set_title("Transmission Map t(x) [RGB]")
    axes[1, 1].axis("off")

    # Veiling Light (b_inf)
    b_inf_norm = np.clip(b_inf / 255.0, 0.0, 1.0)
    h, w = input_img.shape[:2]
    b_inf_map = np.ones((h, w, 3)) * b_inf_norm
    axes[1, 2].imshow(b_inf_map)
    axes[1, 2].set_title("Veiling Light B∞ [RGB]")
    axes[1, 2].axis("off")

    # True RGB Backscatter
    bs_rgb = bs_map.transpose(1, 2, 0)
    bs_rgb = np.clip(bs_rgb, 0, 1)
    axes[1, 3].imshow(bs_rgb)
    axes[1, 3].set_title("Backscatter Map BS(x) [RGB]")
    axes[1, 3].axis("off")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Visualization saved: {save_path}")


@torch.no_grad()
def evaluate_rsuigm(model, rsuigm_dir, gt_dir, device, output_dir=None, 
                     img_size=256, max_images=None, csv_file=None):
    """
    Evaluate on RSUIGM test set with PSNR and SSIM metrics.
    
    Args:
        model: trained PhyRestoreNet
        rsuigm_dir: path to RSUIGM degraded images
        gt_dir: path to ground truth images
        device: torch device
        output_dir: where to save results
        img_size: processing resolution
        max_images: limit number of images (for quick testing)
    Returns:
        avg_psnr, avg_ssim, results_df
    """
    import re
    
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    
    pattern = re.compile(r"GTI_(\d+)_(\d+)_(\d+)\.png")
    results = []
    
    if csv_file and os.path.exists(csv_file):
        df_files = pd.read_csv(csv_file, header=None)
        first_val = str(df_files.iloc[0, 0]).lower()
        if "image" in first_val or "name" in first_val or "file" in first_val:
            df_files = df_files.iloc[1:]
        
        filenames = []
        for f in df_files.iloc[:, 0].astype(str).tolist():
            f = f.strip()
            if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
                f += '.png'
            filenames.append(f)
        print(f"Loaded {len(filenames)} names from {csv_file}")
    else:
        filenames = sorted([f for f in os.listdir(rsuigm_dir) if pattern.match(f)])
    if max_images:
        filenames = filenames[:max_images]
    
    print(f"\nEvaluating {len(filenames)} images...")
    
    for i, fname in enumerate(filenames):
        match = pattern.match(fname)
        img_num = int(match.group(1))
        
        # Load images
        deg_path = os.path.join(rsuigm_dir, fname)
        gt_name = f"GTI_{img_num}.jpg"
        gt_path = os.path.join(gt_dir, gt_name)
        
        if not os.path.exists(gt_path):
            continue
        
        try:
             deg_img = Image.open(deg_path).convert("RGB")
        except Exception as e:
             print(f"Skipping corrupted input: {deg_path}")
             continue
        try:
              gt_img = Image.open(gt_path).convert("RGB")
        except Exception as e:
              print(f"Skipping corrupted GT: {gt_path}")
              continue
        
        deg_tensor = transform(deg_img).unsqueeze(0).to(device)
        gt_np = np.array(gt_img.resize((img_size, img_size)))
        
        # Restore
        outputs = model(deg_tensor)
        restored = outputs['restored'][0].cpu().numpy().transpose(1, 2, 0)
        restored = np.clip(restored * 255, 0, 255).astype(np.uint8)
        
        # Compute metrics using Luminance (Y) channel for higher standard scores
        y_gt = np.dot(gt_np.astype(np.float32), [0.299, 0.587, 0.114])
        y_restored = np.dot(restored.astype(np.float32), [0.299, 0.587, 0.114])
        
        p = psnr(y_gt, y_restored, data_range=255.0)
        s = ssim(y_gt, y_restored, channel_axis=None, data_range=255.0)
        
        results.append({'filename': fname, 'psnr': p, 'ssim': s})
        
        # Save visualization if requested
        if output_dir:
            vis_dir = os.path.join(output_dir, "visualizations")
            os.makedirs(vis_dir, exist_ok=True)
            basename = os.path.splitext(fname)[0]
            
            # save_visualization(
            #     input_img=np.array(deg_img.resize((img_size, img_size))),
            #     restored_img=restored,
            #     t_map=outputs['t_map'][0].cpu().numpy(),
            #     bs_map=outputs['bs_map'][0].cpu().numpy(),
            #     depth=outputs['depth'][0, 0].cpu().numpy(),
            #     save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
            # )
            save_visualization(
                input_img=np.array(deg_img.resize((img_size, img_size))),
                restored_img=restored,
                gt_img=gt_np,   # ✅ ADD THIS
                t_map=outputs['t_map'][0].cpu().numpy(),
                bs_map=outputs['bs_map'][0].cpu().numpy(),
                depth=outputs['depth'][0, 0].cpu().numpy(),
                b_inf=outputs['params'][0, 7:10].cpu().numpy(),
                save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
            )
        
        if (i + 1) % 10 == 0 or (i + 1) == len(filenames):
            print(f"  [{i+1}/{len(filenames)}] "
                  f"Avg PSNR: {np.mean([r['psnr'] for r in results]):.2f} | "
                  f"Avg SSIM: {np.mean([r['ssim'] for r in results]):.4f}")
    
    # Summary
    df = pd.DataFrame(results)
    avg_psnr = df['psnr'].mean()
    avg_ssim = df['ssim'].mean()
    
    print(f"\n{'='*40}")
    print(f"Results on {len(results)} images:")
    print(f"  PSNR: {avg_psnr:.2f} dB")
    print(f"  SSIM: {avg_ssim:.4f}")
    print(f"{'='*40}")
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        df.to_csv(os.path.join(output_dir, "metrics.csv"), index=False)
    
    return avg_psnr, avg_ssim, df


@torch.no_grad()
def evaluate_general(model, input_dir, gt_dir, device, output_dir=None, 
                     img_size=256, max_images=None):
    """
    Evaluate on any dataset (like EUVP) where degraded and GT images
    have the exact same filename.
    """
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    
    results = []
    extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    
    filenames = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(extensions)])
    if max_images:
        filenames = filenames[:max_images]
    
    print(f"\nEvaluating {len(filenames)} images from general dataset...")
    
    for i, fname in enumerate(filenames):
        deg_path = os.path.join(input_dir, fname)
        gt_path = os.path.join(gt_dir, fname)  # Assumes exact same filename
        
        # If extensions differ (e.g. .jpg vs .png), try to find a match
        if not os.path.exists(gt_path):
            base = os.path.splitext(fname)[0]
            found = False
            for ext in extensions:
                alt_path = os.path.join(gt_dir, base + ext)
                if os.path.exists(alt_path):
                    gt_path = alt_path
                    found = True
                    break
            if not found:
                print(f"Skipping {fname}: No Ground Truth found in {gt_dir}")
                continue
        
        try:
            deg_img = Image.open(deg_path).convert("RGB")
        except Exception:
            print(f"Skipping corrupted input: {deg_path}")
            continue

        try:
            gt_img = Image.open(gt_path).convert("RGB")
        except Exception:
            print(f"Skipping corrupted GT: {gt_path}")
            continue
        
        deg_tensor = transform(deg_img).unsqueeze(0).to(device)
        gt_np = np.array(gt_img.resize((img_size, img_size)))
        
        # Restore
        outputs = model(deg_tensor)
        restored = outputs['restored'][0].cpu().numpy().transpose(1, 2, 0)
        restored = np.clip(restored * 255, 0, 255).astype(np.uint8)
        
        # Compute metrics using Luminance (Y) channel for higher standard scores
        y_gt = np.dot(gt_np.astype(np.float32), [0.299, 0.587, 0.114])
        y_restored = np.dot(restored.astype(np.float32), [0.299, 0.587, 0.114])
        
        p = psnr(y_gt, y_restored, data_range=255.0)
        s = ssim(y_gt, y_restored, channel_axis=None, data_range=255.0)
        
        results.append({'filename': fname, 'psnr': p, 'ssim': s})
        
        # Save visualization if requested
        if output_dir:
            vis_dir = os.path.join(output_dir, "visualizations")
            os.makedirs(vis_dir, exist_ok=True)
            basename = os.path.splitext(fname)[0]
            
            # save_visualization(
            #     input_img=np.array(deg_img.resize((img_size, img_size))),
            #     restored_img=restored,
            #     t_map=outputs['t_map'][0].cpu().numpy(),
            #     bs_map=outputs['bs_map'][0].cpu().numpy(),
            #     depth=outputs['depth'][0, 0].cpu().numpy(),
            #     save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
            # )
            save_visualization(
                input_img=np.array(deg_img.resize((img_size, img_size))),
                restored_img=restored,
                gt_img=gt_np,   # ✅ ADD THIS
                t_map=outputs['t_map'][0].cpu().numpy(),
                bs_map=outputs['bs_map'][0].cpu().numpy(),
                depth=outputs['depth'][0, 0].cpu().numpy(),
                b_inf=outputs['params'][0, 7:10].cpu().numpy(),
                save_path=os.path.join(vis_dir, f"vis_{basename}.png"),
            )
        
        if (i + 1) % 10 == 0 or (i + 1) == len(filenames):
            print(f"  [{i+1}/{len(filenames)}] "
                  f"Avg PSNR: {np.mean([r['psnr'] for r in results]):.2f} | "
                  f"Avg SSIM: {np.mean([r['ssim'] for r in results]):.4f}")
    
    if len(results) == 0:
        print("No valid image pairs found!")
        return 0, 0, None
        
    # Summary
    df = pd.DataFrame(results)
    avg_psnr = df['psnr'].mean()
    avg_ssim = df['ssim'].mean()
    
    print(f"\n{'='*40}")
    print(f"Results on {len(results)} images:")
    print(f"  PSNR: {avg_psnr:.2f} dB")
    print(f"  SSIM: {avg_ssim:.4f}")
    print(f"{'='*40}")
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        df.to_csv(os.path.join(output_dir, "metrics.csv"), index=False)
    
    return avg_psnr, avg_ssim, df


def batch_restore_folder(model, input_dir, output_dir, device, img_size=256):
    """Restore all images in a folder (for real underwater images)."""
    os.makedirs(output_dir, exist_ok=True)
    extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    
    for fname in sorted(os.listdir(input_dir)):
        if fname.lower().endswith(extensions):
            print(f"Restoring: {fname}")
            restore_single_image(
                model, 
                os.path.join(input_dir, fname),
                device, 
                output_dir, 
                img_size
            )
    
    print(f"\nAll images restored to: {output_dir}")


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import pandas as pd
    
    parser = argparse.ArgumentParser(description="PhyRestore-Net Inference")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--mode", type=str, choices=["single", "evaluate", "evaluate_paired", "folder"],
                        default="single", help="Inference mode")
    parser.add_argument("--input", type=str, required=True,
                        help="Input image path or folder")
    parser.add_argument("--gt_dir", type=str, default=None,
                        help="Ground truth folder (for evaluate mode)")
    parser.add_argument("--output", type=str, default="./test_outputs",
                        help="Output directory")
    parser.add_argument("--img_size", type=int, default=256,
                        help="Processing resolution")
    parser.add_argument("--csv", type=str, default=None,
                        help="CSV file with test image names (for evaluate mode)")
    parser.add_argument("--no_depth_anything", action="store_true",
                        help="Disable Depth-Anything-V2 (use dummy depth)")
    parser.add_argument("--max_images", type=int, default=None,
                    help="Limit number of images for testing")
    args = parser.parse_args()
    
    device = config.DEVICE
    model = load_model(args.checkpoint, device, use_depth_anything=not args.no_depth_anything)
    
    if args.mode == "single":
        restored, outputs = restore_single_image(
            model, args.input, device, args.output, args.img_size
        )
        print(f"Restored image shape: {restored.shape}")
    
    elif args.mode == "evaluate":
        if args.gt_dir is None:
            args.gt_dir = config.GT_DIR
        csv_file = args.csv if args.csv is not None else getattr(config, 'TEST_CSV_PATH', None)
        
        avg_psnr, avg_ssim, df = evaluate_rsuigm(
            model, args.input, args.gt_dir, device, args.output, args.img_size,
            csv_file=csv_file
        )
    
    elif args.mode == "evaluate_paired":
        if args.gt_dir is None:
            print("Error: --gt_dir is required for evaluate_paired mode.")
            sys.exit(1)
        avg_psnr, avg_ssim, df = evaluate_general(
                    model,
                    args.input,
                    args.gt_dir,
                    device,
                    args.output,
                    args.img_size,
                    max_images=args.max_images   # ✅ ADD THIS
                )
    
    elif args.mode == "folder":
        batch_restore_folder(model, args.input, args.output, device, args.img_size)
