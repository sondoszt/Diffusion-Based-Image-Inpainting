from matplotlib.image import imread
from PIL import Image
import vanilla
import improved

img = imread("imgs/512/vases_512.jpeg")
mask = imread("masks/vases_512_mask.png")

prompt = "a clearly visible small antique brass vase placed on the right side of the table, matching the surrounding traditional metal vessels, warm lighting, realistic photo, detailed"

print("Running vanilla...")
vanilla_img = vanilla.vanilla_pipeline(img, mask, prompt)

Image.fromarray(vanilla_img[0]).save("vanilla_result.png")
print("Running improved...")
improved_img = improved.improved_pipeline(
    img,
    mask,
    prompt,
    noise_strength=0.25,
    timesteps=50,
    guidance_strength=9
)
Image.fromarray(improved_img[0]).save("improved_result.png")