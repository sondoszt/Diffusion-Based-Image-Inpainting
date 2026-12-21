from model import unet, vae, scheduler, tokenizer, text_encoder, pipe
import numpy as np 
import torch


# takes a (h,w,c) numpy array of image (imread result)
# returns a (b, c, h, w) float (-1.0,1.0) torch array
def _image_preprocess(source_image):
    # we read images using imread, which returns images in (w,h,c) format
    # we do not need to expose this function out, so it is private
    source_image = torch.from_numpy(source_image.copy())
    source_image = source_image.permute(2, 0, 1)
    source_image = source_image.unsqueeze(0)
    # support for non png types
    if (source_image.dtype == torch.uint8):
        source_image = source_image.float() / 255.0
    source_image = source_image * 2 - 1
    return source_image

# takes a (h, w) numpy float array of mask (imread png result)
# returns a (b, c, h, w) float array of mask
def _mask_preprocess(mask):
    mask = torch.from_numpy(mask.copy())
    mask = mask.unsqueeze(0).unsqueeze(0)
    return mask


def vanilla_pipeline(source_image, mask, text_prompt = ""):
    # validate input
    if (source_image.shape[0:2] != mask.shape[0:2]):
        raise Exception(f"image dimensions do not match mask dimensions.\nimage size: {source_image.shape[0:2]}\nmask size: {mask.shape[0:2]}")

    source_image = _image_preprocess(source_image)
    mask = _mask_preprocess(mask)

    device = pipe.unet.device
    dtype = pipe.unet.dtype

    # to GPU
    source_image = source_image.to(device=device, dtype=dtype)
    mask = mask.to(device=device, dtype=dtype)

    # (resizing it so it's nice and handsome and thin https://www.youtube.com/watch?v=xzcaHa80i2Q)
    with torch.no_grad():
        latent_src_img = vae.encode(source_image).latent_dist.sample()
        latent_src_img = latent_src_img * vae.config.scaling_factor
    latent_mask = torch.nn.functional.interpolate(mask, size=latent_src_img.shape[-2:], mode="nearest")

    # encoding text
    with torch.no_grad():
        text_input = tokenizer(text_prompt, padding="max_length", max_length = tokenizer.model_max_length, truncation = True, return_tensors = "pt")

    input_ids = text_input.input_ids.to(device)
    hiddenstates = text_encoder(input_ids)[0]

    #timesteps is 50 for now, in the second arxiv paper they userd T = 250 for the final approach, and T= 100 at first
    scheduler.set_timesteps(150)
    # generate "pure" noise (initalize)
    x = torch.randn_like(latent_src_img)

    for t in scheduler.timesteps:
        epsilon = torch.randn_like(latent_src_img)

        # prep
        alpha_bar_t = scheduler.alphas_cumprod[t].to(device = device, dtype=dtype)
        
        # clamp known region at current noise level
        x_known = torch.sqrt(alpha_bar_t) * latent_src_img + torch.sqrt(1 - alpha_bar_t) * epsilon
        x = x_known * latent_mask + (1 - latent_mask) * x
        # predict noise
        with torch.no_grad():
            epsilon_hat  = unet(sample = x, timestep = t, encoder_hidden_states = hiddenstates).sample

        # reverse sample - denoise 
        x = scheduler.step(epsilon_hat, t, x).prev_sample
    x = latent_mask * latent_src_img + (1 - latent_mask) * x 
    
    #decode
    with torch.no_grad():
        x = x / vae.config.scaling_factor
        image = vae.decode(x).sample
    image = (image.clamp(-1,1) + 1) / 2
    image = image.cpu().permute(0,2,3,1).numpy()
    image = (image * 255).round().astype(np.uint8)
    return image

