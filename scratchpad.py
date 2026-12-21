from matplotlib.image import imread
import vanilla
import improved
from PIL import Image
import torch 
import numpy as np
import matplotlib.pyplot as plt

img = imread("imgs/masked_512/oiia_512_masked.png")
msk = imread("masks/oiia_512_mask.png")
text = "cat standing up."


# new_img = vanilla.vanilla_pipeline(img, msk)

# Image.fromarray(new_img[0]).save("vanilla_oiia.png")

# msk, src, inpaint = improved.mask_and_image_preprocess(msk, img)

# src = (src + 1) / 2
# inpaint = (inpaint + 1) /2

# #shape (512, 512,3)
# src = src.squeeze(0).permute(1, 2, 0).cpu().numpy()
# inpaint = inpaint.squeeze(0).permute(1, 2, 0).cpu().numpy()
# #shape (512,512,1)
# msk = msk.squeeze(0).permute(1, 2, 0).cpu().numpy()
# combined = np.where(msk == 0, inpaint, src)
num = 5
timesteps = (50,100,150,)
noise_levels = np.linspace(start=0.1, stop=0.7, num=num)
for i in range(num):
    for t in timesteps:
        print(f"noise = {noise_levels[i]:.2f} timesteps = {t}")
        improved_img = improved.improved_pipeline(img, msk, text, noise_strength=noise_levels[i], timesteps=t)

        Image.fromarray(improved_img[0]).save(f"new_improved_oiiiiiia_{i}_{t}.png")

repaint_iterations = (2,4,6)
for i in range(num):
    for t in timesteps:
        for repaint_i in repaint_iterations:
            print(f"noise = {noise_levels[i]:.2f} timesteps = {t} repaint steps = {repaint_i}")
            improved_img = improved.pipeline_with_repaint(img, msk, text, noise_strength=noise_levels[i], timesteps=t, repaint_steps=repaint_i)

            Image.fromarray(improved_img[0]).save(f"new_repaint_oiiiiiia_{i}_{t}_{repaint_i}.png")


# plt.figure(figsize=(12, 4))
# plt.subplot(1, 3, 1)
# plt.title("Source")
# plt.imshow(src)
# plt.axis('off')

# plt.subplot(1, 3, 2)
# plt.title("Mask")
# plt.imshow(msk)
# plt.axis('off')

# plt.subplot(1, 3, 3)
# plt.title("Inpaint")
# plt.imshow(combined)
# plt.axis('off')

# plt.tight_layout()
# plt.show()
