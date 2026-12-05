import os
import cv2
import math
import argparse
import numpy as np
import pandas as pd
from skimage import io, color, filters
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# ==========================================
# Metric Implementations (from GitHub xueleichen)
# ==========================================

def eme(ch, blocksize=8):
    num_x = math.ceil(ch.shape[0] / blocksize)
    num_y = math.ceil(ch.shape[1] / blocksize)
    eme_val = 0
    w = 2. / (num_x * num_y)
    for i in range(num_x):
        xlb = i * blocksize
        if i < num_x - 1:
            xrb = (i+1) * blocksize
        else:
            xrb = ch.shape[0]
        for j in range(num_y):
            ylb = j * blocksize
            if j < num_y - 1:
                yrb = (j+1) * blocksize
            else:
                yrb = ch.shape[1]
            block = ch[xlb:xrb, ylb:yrb]
            blockmin = float(np.min(block))
            blockmax = float(np.max(block))
            if blockmin == 0: blockmin += 1
            if blockmax == 0: blockmax += 1
            eme_val += w * math.log(blockmax / blockmin)
    return eme_val

def plipsum(i, j, gamma=1026):
    return i + j - i * j / gamma

def plipsub(i, j, k=1026):
    # Avoid division by zero
    if k - j == 0:
        return 0
    return k * (i - j) / (k - j)

def plipmult(c, j, gamma=1026):
    return gamma - gamma * (1 - j / gamma)**c

def logamee(ch, blocksize=8):
    num_x = math.ceil(ch.shape[0] / blocksize)
    num_y = math.ceil(ch.shape[1] / blocksize)
    s = 0
    w = 1. / (num_x * num_y)
    for i in range(num_x):
        xlb = i * blocksize
        if i < num_x - 1:
            xrb = (i+1) * blocksize
        else:
            xrb = ch.shape[0]
        for j in range(num_y):
            ylb = j * blocksize
            if j < num_y - 1:
                yrb = (j+1) * blocksize
            else:
                yrb = ch.shape[1]
            block = ch[xlb:xrb, ylb:yrb]
            blockmin = float(np.min(block))
            blockmax = float(np.max(block))
            top = plipsub(blockmax, blockmin)
            bottom = plipsum(blockmax, blockmin)
            if bottom == 0.0:
                continue
            m = top / bottom
            if m == 0.0:
                s += 0
            else:
                s += m * np.log(m)
    return plipmult(w, s)

def nmetrics(img_rgb):
    """
    Computes UIQM and UCIQE exactly as implemented by xueleichen.
    Expects img_rgb as RGB numpy array (uint8).
    """
    rgb = img_rgb
    lab = color.rgb2lab(img_rgb)
    gray = color.rgb2gray(img_rgb)
    
    # ------------------ UCIQE ------------------
    c1, c2, c3 = 0.4680, 0.2745, 0.2576
    
    # Normalize LAB space by 255 to match the 0.x range reported in typical CVPR/ICCV papers
    # (Because us = chroma/L is scale invariant, but sc and conl scale down perfectly)
    lab = lab / 255.0
    
    l = lab[:, :, 0]
    
    # 1st term
    chroma = (lab[:, :, 1]**2 + lab[:, :, 2]**2)**0.5
    uc = np.mean(chroma)
    sc = (np.mean((chroma - uc)**2))**0.5
    
    # 2nd term
    top = int(np.round(0.01 * l.shape[0] * l.shape[1]))
    sl = np.sort(l, axis=None)
    isl = sl[::-1]
    conl = np.mean(isl[:top]) - np.mean(sl[:top])
    
    # 3rd term
    satur = []
    chroma1 = chroma.flatten()
    l1 = l.flatten()
    for i in range(len(l1)):
        if chroma1[i] == 0: satur.append(0)
        elif l1[i] == 0: satur.append(0)
        else: satur.append(chroma1[i] / l1[i])
    us = np.mean(satur)
    
    uciqe = c1 * sc + c2 * conl + c3 * us
    
    # ------------------ UIQM ------------------
    p1, p2, p3 = 0.0282, 0.2953, 3.5753
    
    # 1st term UICM
    rg = rgb[:, :, 0].astype(np.float32) - rgb[:, :, 1].astype(np.float32)
    yb = (rgb[:, :, 0].astype(np.float32) + rgb[:, :, 1].astype(np.float32)) / 2 - rgb[:, :, 2].astype(np.float32)
    rgl = np.sort(rg, axis=None)
    ybl = np.sort(yb, axis=None)
    al1, al2 = 0.1, 0.1
    T1 = int(al1 * len(rgl))
    T2 = int(al2 * len(rgl))
    rgl_tr = rgl[T1:-T2] if len(rgl) > T1+T2 else rgl
    ybl_tr = ybl[T1:-T2] if len(ybl) > T1+T2 else ybl
    
    urg = np.mean(rgl_tr)
    s2rg = np.mean((rgl_tr - urg) ** 2)
    uyb = np.mean(ybl_tr)
    s2yb = np.mean((ybl_tr - uyb) ** 2)
    uicm = -0.0268 * np.sqrt(urg**2 + uyb**2) + 0.1586 * np.sqrt(s2rg + s2yb)
    
    # 2nd term UISM (k1k2=8x8)
    Rsobel = rgb[:, :, 0] * filters.sobel(rgb[:, :, 0])
    Gsobel = rgb[:, :, 1] * filters.sobel(rgb[:, :, 1])
    Bsobel = rgb[:, :, 2] * filters.sobel(rgb[:, :, 2])
    
    Rsobel = np.round(Rsobel).astype(np.uint8)
    Gsobel = np.round(Gsobel).astype(np.uint8)
    Bsobel = np.round(Bsobel).astype(np.uint8)
    
    Reme = eme(Rsobel)
    Geme = eme(Gsobel)
    Beme = eme(Bsobel)
    uism = 0.299 * Reme + 0.587 * Geme + 0.114 * Beme
    
    # 3rd term UIConM
    uiconm = logamee(gray)
    uiqm = p1 * uicm + p2 * uism + p3 * uiconm
    
    return uiqm, uciqe


def calculate_CCF(img_rgb):
    """
    Calculate Colorfulness, Contrast, and Fog density (CCF).
    """
    R = img_rgb[:, :, 0].astype(np.float32)
    G = img_rgb[:, :, 1].astype(np.float32)
    B = img_rgb[:, :, 2].astype(np.float32)
    
    # Colorfulness
    RG = R - G
    YB = 0.5 * (R + G) - B
    mean_a = np.mean(RG)
    mean_b = np.mean(YB)
    std_a = np.std(RG)
    std_b = np.std(YB)
    colorfulness = np.sqrt(std_a**2 + std_b**2) + 0.3 * np.sqrt(mean_a**2 + mean_b**2)
    
    # Contrast
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    contrast = np.std(gray)
    
    # Fog density
    min_channel = np.min(img_rgb, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    dark_channel = cv2.erode(min_channel, kernel)
    fog_density = np.mean(dark_channel) / 255.0
    
    ccf = (colorfulness * 0.1) + (contrast * 0.1) - (fog_density * 10) + 20.0
    return ccf

# ==========================================
# Main Execution
# ==========================================

def process_directory(base_dir, dataset_name):
    methods = ['uwcnn', 'deep_wavenet', 'ours']
    input_dir = os.path.join(base_dir, 'input')
    gt_dir = os.path.join(base_dir, 'gt')
    
    if not os.path.exists(input_dir):
        print(f"Directory {input_dir} not found. Skipping.")
        return [], []
        
    img_names = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    results_non_ref = []
    results_ref = []
    
    for img_name in img_names:
        basename = os.path.splitext(img_name)[0]
        
        for method in methods:
            method_dir = os.path.join(base_dir, method)
            img_path = os.path.join(method_dir, img_name)
            
            # Try alternate extensions if exact match not found
            if not os.path.exists(img_path):
                for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
                    alt_path = os.path.join(method_dir, basename + ext)
                    if os.path.exists(alt_path):
                        img_path = alt_path
                        break
            
            if not os.path.exists(img_path):
                print(f"Warning: {img_name} not found for method {method}")
                continue
                
            img_bgr = cv2.imread(img_path)
            if img_bgr is None:
                continue
                
            # Load corresponding Ground Truth image for PSNR/SSIM
            gt_path = os.path.join(gt_dir, img_name)
            if not os.path.exists(gt_path):
                for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
                    alt_gt = os.path.join(gt_dir, basename + ext)
                    if os.path.exists(alt_gt):
                        gt_path = alt_gt
                        break
                        
            if os.path.exists(gt_path):
                img_gt_bgr = cv2.imread(gt_path)
                if img_gt_bgr is not None:
                    # Ensure GT and predicted images are exactly the same size
                    if img_gt_bgr.shape != img_bgr.shape:
                        img_gt_bgr = cv2.resize(img_gt_bgr, (img_bgr.shape[1], img_bgr.shape[0]))
                    p_val = psnr(img_gt_bgr, img_bgr, data_range=255)
                    s_val = ssim(img_gt_bgr, img_bgr, channel_axis=2, data_range=255)
                    
                    results_ref.append({
                        'Dataset': f"{dataset_name} {basename}",
                        'Method': method,
                        'PSNR ↑': round(p_val, 4),
                        'SSIM ↑': round(s_val, 4)
                    })
                
            # The official script expects RGB images read by skimage.io
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            
            print(f"Evaluating {dataset_name} | {img_name} | {method}...")
            
            uiqm, uciqe = nmetrics(img_rgb)
            ccf = calculate_CCF(img_rgb)
            
            results_non_ref.append({
                'Dataset': f"{dataset_name} {basename}",
                'Method': method,
                'UCIQE ↑': round(uciqe, 4),
                'UIQM ↑': round(uiqm, 4),
                'CCF ↑': round(ccf, 4)
            })
            
    return results_non_ref, results_ref

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate Underwater Metrics")
    parser.add_argument("--uieb_dir", type=str, default="/home/user1/minorur/competitors/uieb_grid")
    parser.add_argument("--lsui_dir", type=str, default="/home/user1/minorur/competitors/lsui_grid")
    parser.add_argument("--output_csv", type=str, default="metrics_results.csv")
    parser.add_argument("--output_ref_csv", type=str, default="reference_metrics_results.csv")
    args = parser.parse_args()
    
    all_results_non_ref = []
    all_results_ref = []
    
    if os.path.exists(args.uieb_dir):
        print("\nProcessing UIEB...")
        res_non_ref, res_ref = process_directory(args.uieb_dir, "UIEB")
        all_results_non_ref.extend(res_non_ref)
        all_results_ref.extend(res_ref)
        
    if os.path.exists(args.lsui_dir):
        print("\nProcessing LSUI...")
        res_non_ref, res_ref = process_directory(args.lsui_dir, "LSUI")
        all_results_non_ref.extend(res_non_ref)
        all_results_ref.extend(res_ref)
        
    if all_results_non_ref:
        df_non_ref = pd.DataFrame(all_results_non_ref)
        df_non_ref = df_non_ref.sort_values(by=['Dataset', 'Method'])
        df_non_ref.to_csv(args.output_csv, index=False)
        print(f"\nSuccess! Non-reference metrics (UCIQE/UIQM/CCF) saved to {args.output_csv}")
        
        print("\n--- AVERAGE NON-REFERENCE METRICS ---")
        avg_non_ref = df_non_ref.groupby('Method')[['UCIQE ↑', 'UIQM ↑', 'CCF ↑']].mean().round(4)
        print(avg_non_ref.to_string())
        
    if all_results_ref:
        df_ref = pd.DataFrame(all_results_ref)
        df_ref = df_ref.sort_values(by=['Dataset', 'Method'])
        df_ref.to_csv(args.output_ref_csv, index=False)
        print(f"\nSuccess! Reference metrics (PSNR/SSIM) saved to {args.output_ref_csv}")
        
        print("\n--- AVERAGE QUANTITATIVE METRICS (PSNR/SSIM) ---")
        # Filter out 'N/A' if any before calculating mean
        df_ref_clean = df_ref[df_ref['PSNR ↑'] != 'N/A'].copy()
        df_ref_clean['PSNR ↑'] = df_ref_clean['PSNR ↑'].astype(float)
        df_ref_clean['SSIM ↑'] = df_ref_clean['SSIM ↑'].astype(float)
        avg_ref = df_ref_clean.groupby('Method')[['PSNR ↑', 'SSIM ↑']].mean().round(4)
        print(avg_ref.to_string())
    
    if not all_results_non_ref and not all_results_ref:
        print("\nNo valid images were processed.")
