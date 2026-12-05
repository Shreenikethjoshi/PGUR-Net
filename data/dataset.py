"""
RSUIGM Dataset for PhyRestore-Net

Handles the GTI_<img>_<jerlov>_<depth>.png naming convention.
Pairs each degraded image with its ground truth GTI_<img>.jpg.
Computes GT transmission and backscatter maps on the fly.
"""
import os
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image


class RSUIGMDataset(Dataset):
    """
    Dataset for RSUIGM degraded underwater images.
    
    Each degraded image GTI_<img_num>_<jerlov>_<depth>.png is paired with:
    - Ground truth: GTI_<img_num>.jpg
    - Known parameters: β, Kd (from jerlov type), B∞ (from CSV), d (from filename)
    
    Returns:
        degraded image, ground truth image, and physics parameters
    """
    def __init__(self, rsuigm_dir, gt_dir, train_csv=None, img_size=256, is_train=True):
        """
        Args:
            rsuigm_dir: path to RSUIGM folder with degraded images
            gt_dir:     path to Ground-truth Images folder
            train_csv:  path to train.csv with image names (optional)
            img_size:   training resolution (for random crop)
            is_train:   whether to apply data augmentation
        """
        super().__init__()
        self.rsuigm_dir = rsuigm_dir
        self.gt_dir = gt_dir
        self.img_size = img_size
        self.is_train = is_train
        
        # Find all valid degraded images
        self.image_list = []
        pattern = re.compile(r"GTI_(\d+)_(\d+)_(\d+)\.png")
        
        # Use train.csv if provided, otherwise scan directory
        if train_csv is not None and os.path.exists(train_csv):
            df_files = pd.read_csv(train_csv, header=None)
            # Skip header if present
            first_val = str(df_files.iloc[0, 0]).lower()
            if "image" in first_val or "name" in first_val or "file" in first_val:
                df_files = df_files.iloc[1:]
            
            file_list = []
            for f in df_files.iloc[:, 0].astype(str).tolist():
                f = f.strip()
                if not f.lower().endswith(('.png', '.jpg', '.jpeg')):
                    f += '.png'  # Default to png if missing
                file_list.append(f)
            print(f"[RSUIGMDataset] Loaded {len(file_list)} names from {train_csv}")
        else:
            file_list = sorted(os.listdir(rsuigm_dir))
            
        for fname in file_list:
            match = pattern.match(fname)
            if match:
                img_num, jerlov, depth = map(int, match.groups())
                jerlov_idx = jerlov - 1  # 1-indexed → 0-indexed
                
                # Validate
                if jerlov_idx < 0:
                    continue
                
                # Check GT exists
                gt_name = f"GTI_{img_num}.jpg"
                gt_path = os.path.join(gt_dir, gt_name)
                if not os.path.exists(gt_path):
                    # Try other extensions
                    for ext in ['.png', '.jpeg', '.bmp']:
                        alt_gt = os.path.join(gt_dir, f"GTI_{img_num}{ext}")
                        if os.path.exists(alt_gt):
                            gt_path = alt_gt
                            break
                
                self.image_list.append({
                    'filename': fname,
                    'img_num': img_num,
                    'jerlov': jerlov,
                    'jerlov_idx': jerlov_idx,
                    'depth': depth,
                    'gt_path': gt_path,
                })
        
        print(f"[RSUIGMDataset] Found {len(self.image_list)} valid image pairs "
              f"({'train' if is_train else 'val'})")
        
        # Transforms
        self.to_tensor = transforms.ToTensor()
        self.resize = transforms.Resize((img_size, img_size), 
                                         interpolation=transforms.InterpolationMode.BILINEAR,
                                         antialias=True)
    
    def __len__(self):
        return len(self.image_list)
    
    def __getitem__(self, idx):
        info = self.image_list[idx]
        
        # ── Load degraded image ──
        deg_path = os.path.join(self.rsuigm_dir, info['filename'])
        deg_img = Image.open(deg_path).convert("RGB")
        
        # ── Load ground truth image ──
        gt_img = Image.open(info['gt_path']).convert("RGB")
        
        # ── Resize both to img_size ──
        deg_img = self.resize(deg_img)
        gt_img = self.resize(gt_img)
        
        # ── Data augmentation (same transform for both!) ──
        if self.is_train:
            # Random horizontal flip
            if torch.rand(1).item() > 0.5:
                deg_img = transforms.functional.hflip(deg_img)
                gt_img = transforms.functional.hflip(gt_img)
            
            # Random vertical flip
            if torch.rand(1).item() > 0.5:
                deg_img = transforms.functional.vflip(deg_img)
                gt_img = transforms.functional.vflip(gt_img)
        
        # ── Convert to tensor [0, 1] ──
        deg_tensor = self.to_tensor(deg_img)   # [3, H, W]
        gt_tensor = self.to_tensor(gt_img)     # [3, H, W]
        
        return {
            'degraded': deg_tensor,     # [3, H, W]
            'ground_truth': gt_tensor,  # [3, H, W]
            'filename': info['filename'],
        }


def create_dataloaders(rsuigm_dir, gt_dir, train_csv=None, img_size=256, 
                       batch_size=8, val_split=0.2, num_workers=4, seed=42):
    """
    Create train and validation dataloaders.
    
    Splits by IMAGE NUMBER (not randomly) to prevent data leakage:
    e.g., if GTI_5 is in train, ALL GTI_5_*_*.png are in train.
    """
    from torch.utils.data import Subset
    
    # Create full dataset
    full_dataset = RSUIGMDataset(
        rsuigm_dir, gt_dir, train_csv=train_csv,
        img_size=img_size, is_train=True
    )
    
    # Split by image number to prevent leakage
    all_img_nums = sorted(set(item['img_num'] for item in full_dataset.image_list))
    n_val = max(1, int(len(all_img_nums) * val_split))
    
    rng = np.random.RandomState(seed)
    rng.shuffle(all_img_nums)
    
    val_img_nums = set(all_img_nums[:n_val])
    train_img_nums = set(all_img_nums[n_val:])
    
    train_indices = [i for i, item in enumerate(full_dataset.image_list) 
                     if item['img_num'] in train_img_nums]
    val_indices = [i for i, item in enumerate(full_dataset.image_list) 
                   if item['img_num'] in val_img_nums]
    
    print(f"[DataLoader] Train images: {len(train_img_nums)} scenes, "
          f"{len(train_indices)} samples")
    print(f"[DataLoader] Val images: {len(val_img_nums)} scenes, "
          f"{len(val_indices)} samples")
    
    # Create subsets
    train_dataset = Subset(full_dataset, train_indices)
    
    # Val dataset without augmentation
    val_full = RSUIGMDataset(
        rsuigm_dir, gt_dir, train_csv=train_csv,
        img_size=img_size, is_train=False
    )
    val_dataset = Subset(val_full, val_indices)
    
    # Create loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return train_loader, val_loader

class UIEBUnsupervisedDataset(Dataset):
    """
    Unsupervised dataset for UIEB fine-tuning.
    Loads raw degraded images for training. Loads pairs for validation only.
    """
    def __init__(self, raw_dir, ref_dir=None, img_size=256, is_train=True):
        super().__init__()
        self.raw_dir = raw_dir
        self.ref_dir = ref_dir
        self.img_size = img_size
        self.is_train = is_train
        
        self.image_list = sorted([f for f in os.listdir(raw_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        print(f"[UIEBDataset] Found {len(self.image_list)} images in {raw_dir}")
        
        self.to_tensor = transforms.ToTensor()
        self.resize = transforms.Resize((img_size, img_size), 
                                         interpolation=transforms.InterpolationMode.BILINEAR,
                                         antialias=True)
    
    def __len__(self):
        return len(self.image_list)
    
    def __getitem__(self, idx):
        filename = self.image_list[idx]
        
        # Load degraded image
        deg_path = os.path.join(self.raw_dir, filename)
        deg_img = Image.open(deg_path).convert("RGB")
        deg_img = self.resize(deg_img)
        
        # Data augmentation
        if self.is_train:
            if torch.rand(1).item() > 0.5:
                deg_img = transforms.functional.hflip(deg_img)
            if torch.rand(1).item() > 0.5:
                deg_img = transforms.functional.vflip(deg_img)
                
        deg_tensor = self.to_tensor(deg_img)
        
        # Load reference ONLY if we are doing validation and a ref_dir is provided
        gt_tensor = torch.zeros_like(deg_tensor)
        if not self.is_train and self.ref_dir is not None:
            gt_path = os.path.join(self.ref_dir, filename)
            if os.path.exists(gt_path):
                gt_img = Image.open(gt_path).convert("RGB")
                gt_img = self.resize(gt_img)
                gt_tensor = self.to_tensor(gt_img)
                
        return {
            'degraded': deg_tensor,
            'ground_truth': gt_tensor, # Empty if training
            'filename': filename,
        }

def create_uieb_dataloaders(raw_dir, ref_dir, img_size=256, batch_size=8, val_split=0.1, num_workers=4, seed=42):
    """Create dataloaders for UIEB."""
    from torch.utils.data import Subset
    
    full_dataset = UIEBUnsupervisedDataset(raw_dir, ref_dir, img_size=img_size, is_train=True)
    
    # Random split
    indices = list(range(len(full_dataset)))
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)
    
    n_val = max(1, int(len(full_dataset) * val_split))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    
    train_dataset = Subset(full_dataset, train_indices)
    
    val_full = UIEBUnsupervisedDataset(raw_dir, ref_dir, img_size=img_size, is_train=False)
    val_dataset = Subset(val_full, val_indices)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader

class MixedRealDataset(Dataset):
    """
    Mixed dataset for robust real-world fine-tuning.
    Samples exactly 50% from UIEB and 50% from LSUI.
    """
    def __init__(self, uieb_raw, uieb_ref, lsui_raw, lsui_ref, img_size=256, is_train=True, seed=42):
        super().__init__()
        self.img_size = img_size
        self.is_train = is_train
        
        # 1. Get all files
        uieb_files = sorted([f for f in os.listdir(uieb_raw) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        lsui_files = sorted([f for f in os.listdir(lsui_raw) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        # 2. Shuffle with seed for reproducibility across epochs
        rng = np.random.RandomState(seed)
        rng.shuffle(uieb_files)
        rng.shuffle(lsui_files)
        
        # 3. Take exactly 50% from each dataset
        n_uieb = len(uieb_files) // 2
        n_lsui = len(lsui_files) // 2
        
        selected_uieb = uieb_files[:n_uieb]
        selected_lsui = lsui_files[:n_lsui]
        
        self.image_list = []
        for f in selected_uieb:
            self.image_list.append({'filename': f, 'raw_dir': uieb_raw, 'ref_dir': uieb_ref, 'dataset': 'uieb'})
        for f in selected_lsui:
            self.image_list.append({'filename': f, 'raw_dir': lsui_raw, 'ref_dir': lsui_ref, 'dataset': 'lsui'})
            
        print(f"[MixedDataset] ({'Train' if is_train else 'Val'}) Loaded {len(selected_uieb)} UIEB and {len(selected_lsui)} LSUI images.")
        
        self.to_tensor = transforms.ToTensor()
        self.resize = transforms.Resize((img_size, img_size), 
                                         interpolation=transforms.InterpolationMode.BILINEAR,
                                         antialias=True)
                                         
    def __len__(self):
        return len(self.image_list)
        
    def __getitem__(self, idx):
        info = self.image_list[idx]
        
        # Load degraded
        deg_path = os.path.join(info['raw_dir'], info['filename'])
        deg_img = Image.open(deg_path).convert("RGB")
        deg_img = self.resize(deg_img)
        
        # Load GT
        gt_path = os.path.join(info['ref_dir'], info['filename'])
        if not os.path.exists(gt_path):
            # Fallback for extension mismatch
            base = os.path.splitext(info['filename'])[0]
            for ext in ['.png', '.jpg', '.jpeg']:
                alt = os.path.join(info['ref_dir'], base + ext)
                if os.path.exists(alt):
                    gt_path = alt
                    break
                    
        gt_img = Image.open(gt_path).convert("RGB")
        gt_img = self.resize(gt_img)
        
        # Paired Augmentation
        if self.is_train:
            if torch.rand(1).item() > 0.5:
                deg_img = transforms.functional.hflip(deg_img)
                gt_img = transforms.functional.hflip(gt_img)
            if torch.rand(1).item() > 0.5:
                deg_img = transforms.functional.vflip(deg_img)
                gt_img = transforms.functional.vflip(gt_img)
                
        return {
            'degraded': self.to_tensor(deg_img),
            'ground_truth': self.to_tensor(gt_img),
            'filename': info['filename'],
            'dataset': info['dataset']
        }
        
def create_mixed_dataloaders(uieb_raw, uieb_ref, lsui_raw, lsui_ref, img_size=256, batch_size=8, val_split=0.1, num_workers=4, seed=42):
    """Create dataloaders for Mixed 50/50 Real-World Dataset."""
    from torch.utils.data import Subset
    
    full_dataset = MixedRealDataset(uieb_raw, uieb_ref, lsui_raw, lsui_ref, img_size=img_size, is_train=True, seed=seed)
    
    indices = list(range(len(full_dataset)))
    rng = np.random.RandomState(seed + 1) # Different seed for val split
    rng.shuffle(indices)
    
    n_val = max(1, int(len(full_dataset) * val_split))
    val_indices = indices[:n_val]
    train_indices = indices[n_val:]
    
    train_dataset = Subset(full_dataset, train_indices)
    
    val_full = MixedRealDataset(uieb_raw, uieb_ref, lsui_raw, lsui_ref, img_size=img_size, is_train=False, seed=seed)
    val_dataset = Subset(val_full, val_indices)
    
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader
