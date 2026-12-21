import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)



from pathlib import Path
import vanilla 
import improved
from matplotlib.image import imread
from PIL import Image
import torch


# Resolve absolute paths based on the script's location
script_dir = Path(__file__).resolve().parent
images_dir = script_dir.parent / "imgs/512" 
masks_dir = script_dir.parent / "masks"
result_dir = script_dir.parent / "results_with_improved"
text_dir = script_dir.parent /"text_prompts"

# ensure output directory exists
result_dir.mkdir(parents=True, exist_ok=True)


image_files = {}
# Debugging: Print all files found in the images directory
for ext in ("*.jpg", "*.jpeg", "*.png"):
    for img_path in images_dir.glob(ext):
        base = img_path.stem  # e.g. "XYZ_512"
        image_files[base] = img_path

# Debugging: Print the collected image files

inputs = []
prompts = {}
for mask_path in masks_dir.glob("*_mask.png"):
    base = mask_path.stem.replace("_mask", "")
    result = base + "_result"
    if base in image_files:
        with open(text_dir / f"{base}.txt", "r") as f:
            prompt = f.read()
        inputs.append((image_files[base], mask_path, result, prompt))

num_seeds = 3
# Now iterate
for img_path, mask_path, rslt, txt in inputs:
    img = imread(img_path)
    mask = imread(mask_path)

    for seed in range(num_seeds):

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)

        print("Starting vanilla")
        new_img = vanilla.vanilla_pipeline(img, mask, txt)
        result_path = result_dir / f"{rslt}_seed{seed}.png"
        Image.fromarray(new_img[0]).save(result_path)

        print("Starting improved")
        improved_img = improved.improved_pipeline(img, mask, txt)
        result_path = result_dir / f"{rslt}_seed{seed}_improved.png"
        Image.fromarray(improved_img[0]).save(result_path)  # <-- fixed bug

    print(f"{img_path} processed!")