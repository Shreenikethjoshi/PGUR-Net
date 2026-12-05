"""
Generate 5x3 Visual Comparison Grid for CVPR
Rows: Input, Deep-WaveNet, UWCNN, PhyRestore-Net (Ours), Ground Truth
Columns: 3 Images
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import argparse

def create_grid(base_dir, dataset_name, output_file):
    # The order of rows
    methods = [
        ('input', 'Input'),
        ('deep_wavenet', 'Deep-WaveNet'),
        ('uwcnn', 'UWCNN'),
        ('ours', 'PhyRestore-Net (Ours)'),
        ('gt', 'Ground Truth')
    ]
    
    # Get the 6 image filenames from the 'input' folder
    input_dir = os.path.join(base_dir, 'input')
    if not os.path.exists(input_dir):
        print(f"Error: Could not find input directory at {input_dir}")
        return
        
    img_names = sorted([f for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])[:3]
    
    if len(img_names) < 3:
        print(f"Warning: Found {len(img_names)} images in {input_dir}. Proceeding anyway.")
        
    # Use a fixed, professional 4:3 aspect ratio (800x600) for all images in the paper
    target_size = (800, 600)
    
    num_cols = len(img_names)
    num_rows = len(methods)
    
    # Create matplotlib figure (adjust size based on target aspect ratio)
    aspect_ratio = target_size[0] / target_size[1]
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(3 * num_cols * aspect_ratio, 3 * num_rows))
    
    # Remove spacing between subplots for that tight CVPR look
    plt.subplots_adjust(wspace=0.02, hspace=0.02, left=0, right=1, bottom=0, top=1)
    
    for row, (folder_name, method_title) in enumerate(methods):
        method_dir = os.path.join(base_dir, folder_name)
        
        for col, img_name in enumerate(img_names):
            ax = axes[row, col]
            ax.axis('off') # Hide axes
            
            # Find the image (handle different extensions if competitors output .jpg instead of .png)
            img_path = os.path.join(method_dir, img_name)
            if not os.path.exists(img_path):
                # Try finding a file with same base name but different extension
                base = os.path.splitext(img_name)[0]
                found = False
                if os.path.exists(method_dir):
                    for ext in ['.png', '.jpg', '.jpeg', '.bmp']:
                        alt_path = os.path.join(method_dir, base + ext)
                        if os.path.exists(alt_path):
                            img_path = alt_path
                            found = True
                            break
                if not found:
                    print(f"Warning: Missing {method_title} output for {img_name}. Showing blank.")
                    continue
            
            # Load, strictly resize, and display image
            img = Image.open(img_path).convert('RGB')
            img = img.resize(target_size, Image.LANCZOS)
            ax.imshow(img, aspect='auto')
    
    # Save as high-res PDF for LaTeX (pad_inches=0 completely removes external white borders)
    plt.savefig(output_file, dpi=300, bbox_inches='tight', pad_inches=0, format='pdf')
    # Save as PNG for quick viewing
    png_file = os.path.splitext(output_file)[0] + ".png"
    plt.savefig(png_file, dpi=300, bbox_inches='tight', pad_inches=0)
    
    print(f"Success! Grid saved to {output_file} and {png_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate CVPR Comparison Grid")
    parser.add_argument("--base_dir", type=str, required=True, help="Path to folder containing 'input', 'cwr', etc.")
    parser.add_argument("--dataset", type=str, default="Dataset", help="Name of dataset (UIEB or LSUI)")
    parser.add_argument("--output", type=str, required=True, help="Output PDF file path")
    args = parser.parse_args()
    
    create_grid(args.base_dir, args.dataset, args.output)
