import sys

import os
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)



from pathlib import Path
from matplotlib.image import imread
from PIL import Image
import numpy as np


# Resolve absolute paths based on the script's location
script_dir = Path(__file__).resolve().parent
images_dir = script_dir.parent / "imgs/512" 
masks_dir = script_dir.parent / "masks"
masked_images_dir = script_dir.parent / "imgs/masked_512"

image_files = {}
# Debugging: Print all files found in the images directory
for ext in ("*.jpg", "*.jpeg", "*.png"):
    for img_path in images_dir.glob(ext):
        base = img_path.stem  # e.g. "XYZ_512"
        image_files[base] = img_path

mask_pairs = []  
for mask_path in masks_dir.glob("*_mask.png"):
    base = mask_path.stem.replace("_mask", "")
    result = base + "_masked"
    if base in image_files:
        mask_pairs.append((image_files[base], mask_path, result))

for img_path, mask_path, rslt in mask_pairs:
    img = Image.open(img_path).convert("RGB")
    img_np = np.array(img)

    mask = Image.open(mask_path).convert("RGB")
    mask_np = np.array(mask)

    masked_image = np.bitwise_and(img_np, mask_np)

    result_path = masked_images_dir / f"{rslt}.png"
    Image.fromarray(masked_image).save(result_path)
