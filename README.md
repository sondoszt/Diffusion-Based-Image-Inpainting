# Diffusion-Based Image Inpainting

## Project Overview

A Deep Learning academic team project developed at the Technion – Israel Institute of Technology.

This project explores text-guided image inpainting using Stable Diffusion 2-base, comparing a baseline diffusion pipeline with a custom context-aware initialization strategy designed to improve structural and texture consistency in masked image regions.

## Key Features

- Baseline diffusion-based image inpainting pipeline.
- Context-aware initialization using neighboring pixel information.
- Text-guided image generation and object replacement.
- Interactive mask creation and image preprocessing.
- Automated batch processing of image-mask-prompt combinations.
- Qualitative evaluation across more than 70 image–mask pairs.

## Technologies

Python, PyTorch, Stable Diffusion, Hugging Face Diffusers, Transformers, NumPy, SciPy, Matplotlib and Pillow.

## Results

Experimental observations indicate that structured initialization can improve contextual consistency in some images. Results vary depending on mask geometry, prompts and generation parameters, with trade-offs between visual realism and structural coherence.

## Authors

- Sondos Zbedat
- Dvash Abarbanel

Developed collaboratively as part of the Deep Learning course at the Technion.

## Requirements

- Python 3
- NVIDIA GPU with CUDA support
- PyTorch with CUDA
- Hugging Face Diffusers and Transformers
- NumPy, SciPy, Torchvision, Matplotlib and Pillow

## Utils
Our model works with ``512x512`` images and matching masks. To create the required inputs we provided two utility programs:
- img_resizer.py
- interactive_mask_maker.py

### Image Resizer
Input: Image path (should be in `imgs/src`)
Output: a ``512x512`` image with the suffix `_512`.

Use:
```bash
python utils/img_resizer.py imgs/src/<img_name>
```

Note: the resized file is saved with the `_512` suffix based on the provided input path.

### Interactive Mask Maker
Input: Image path
Output: a mask of the same shape as the input image, saved both as a NumPy array and as a PNG file in the `masks` directory.

Use:
```bash
python utils/interactive_mask_maker.py <img path>
```

Note: `interactive_mask_maker.py` saves only the mask.  
To generate masked images for visualization, run:
```bash
python utils/masked_image.py
```

The program will launch a matplotlib figure, where the user can use mouse and keyboard to draw on the mask (shown as red):

- Left click: Draw mask
- Right click: Erase mask
- `[` key: Decrease brush size
- `]` key: Increase brush size
- `r` key: Reset mask
- `q` key: Save and quit

Exiting the canvas auto-saves the mask.

![mask maker example](readme_media/mask_maker_example.png)


## Running the pipelines

After generating resized images and their corresponding masks, the inpainting pipelines can be executed.

We provide two execution options:
- `run_single.py` – runs the pipelines on one selected image–mask pair
- `utils/process_pairs.py` – runs the pipelines on all matching image–mask–prompt pairs in the project folders

Both options use:
- `vanilla.py` – baseline inpainting implementation
- `improved.py` – improved initialization variant


### Option 1: Running on a single image

Edit `run_single.py` and set the image path, mask path, and prompt:

```python
img = imread("imgs/512/<image_name>_512.png")
mask = imread("masks/<image_name>_512_mask.png")

prompt = "text description of the desired content inside the masked region"
```

Then run:

```bash
python run_single.py
```

This will generate:
- `vanilla_result.png`
- `improved_result.png`

This option is recommended when testing prompts, comparing a few examples manually, or debugging results.


### Option 2: Running on multiple image–mask pairs

`process_pairs.py` automatically scans:
- `imgs/512` for input images
- `masks` for mask files
- `text_prompts` for prompt files

For each image named `<name>_512.*`, the script expects:
- a mask named `masks/<name>_512_mask.png`
- a prompt file named `text_prompts/<name>_512.txt`

Then run:

```bash
python utils/process_pairs.py
```

The script will save the outputs in:
- `results_with_improved/`

For each pair and each seed, it generates:
- a vanilla result
- an improved result


### Full workflow example

1. Resize original image:
```bash
python utils/img_resizer.py imgs/src/example.jpg
```

2. Create mask:
```bash
python utils/interactive_mask_maker.py imgs/512/example_512.png
```

3. Create a prompt file:
```text
text_prompts/example_512.txt
```

4. Run either:
```bash
python run_single.py
```

or:
```bash
python utils/process_pairs.py
```


### Output
The scripts generate qualitative outputs of the baseline and improved pipelines. These can be compared to evaluate the effect of the modified initialization strategy.


### Notes
- Input images must be resized to `512×512` resolution before processing.
- Masks must have the same spatial dimensions as the corresponding image.
- The mask defines the inpainting region, where masked pixels are replaced by generated content.
- File names must match exactly, including upper/lower case.
- Parameters such as noise strength, guidance scale, number of timesteps, and mask smoothing can be adjusted to control the trade-off between realism and diversity.
