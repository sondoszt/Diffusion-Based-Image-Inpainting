from model import unet, vae, scheduler, tokenizer, text_encoder, pipe
import matplotlib.pyplot as plt

import numpy as np 
import torch
from torchvision import transforms
from scipy import ndimage

 
def _find_contigous_masks_bounding_rects(mask):
    labeled_mask, num_features = ndimage.label(1 - mask)
    rects = []
    for label_id in range(1, num_features + 1):
        rows, cols = np.where(labeled_mask == label_id)
        top = int(rows.min())
        left = int(cols.min())
        height = int(rows.max()) - top + 1
        width = int(cols.max()) - left + 1
        rects.append((top, left, height, width))
    return rects

def _get_rect(img, top, left, h, w):
    b, c, img_h, img_w = img.shape
    rect = np.zeros([b, c, h, w], dtype=img.dtype)

    top_img = max(top, 0)
    bottom_img = min(top + h, img_h)
    left_img = max(left, 0)
    right_img = min(left + w, img_w)

    if (bottom_img <= top_img) or (right_img <= left_img):
        return rect, False  
    
    top_rect = top_img - top 
    bottom_rect = top_rect + (bottom_img - top_img)
    left_rect = left_img - left
    right_rect = left_rect + (right_img - left_img)

    rect[:,:, top_rect:bottom_rect, left_rect:right_rect] = img[:,:, top_img:bottom_img, left_img:right_img]
    return rect, True



def _mix_rects(above, above_valid, left, left_valid, below, below_valid, right, right_valid, noise, noise_strength):
    b, c, h, w = noise.shape

    top_down_gradient   = np.linspace(1, 0, h, dtype=noise.dtype).reshape(1, 1, h, 1) * np.ones((b, c, h, w), dtype=noise.dtype)
    bottom_up_gradient  = np.linspace(0, 1, h, dtype=noise.dtype).reshape(1, 1, h, 1) * np.ones((b, c, h, w), dtype=noise.dtype)
    left_right_gradient = np.linspace(1, 0, w, dtype=noise.dtype).reshape(1, 1, 1, w) * np.ones((b, c, h, w), dtype=noise.dtype)
    right_left_gradient = np.linspace(0, 1, w, dtype=noise.dtype).reshape(1, 1, 1, w) * np.ones((b, c, h, w), dtype=noise.dtype)

    blended    = np.zeros((b, c, h, w), dtype=noise.dtype)
    weight_sum = np.zeros((b, c, h, w), dtype=noise.dtype)

    if above_valid:
        blended    += above[:, :, ::-1, :]  * top_down_gradient
        weight_sum += top_down_gradient
    if below_valid:
        blended    += below[:, :, ::-1, :]  * bottom_up_gradient
        weight_sum += bottom_up_gradient
    if left_valid:
        blended    += left[:, :, :, ::-1]   * left_right_gradient
        weight_sum += left_right_gradient
    if right_valid:
        blended    += right[:, :, :, ::-1]  * right_left_gradient
        weight_sum += right_left_gradient

    has_signal = weight_sum > 0
    blended = np.where(has_signal, blended / np.clip(weight_sum, a_min=1e-6, a_max=None), noise)

    noise_gradient_h  = np.minimum(top_down_gradient, bottom_up_gradient) * 2
    noise_gradient_w  = np.minimum(left_right_gradient, right_left_gradient) * 2
    noise_gradient_xy = noise_gradient_h * noise_gradient_w
    if noise_gradient_xy.max() > 0:
        noise_gradient_xy = (noise_gradient_xy / noise_gradient_xy.max()) * noise_strength

    return blended * (1 - noise_gradient_xy) + noise * noise_gradient_xy



def mask_and_image_preprocess(mask, source_image, noise_strength):
    mask = mask.copy()
    source_image = source_image.copy()

    # make sure image is RGB float in [0,1]
    if source_image.dtype == np.uint8:
        source_image = source_image.astype(np.float32) / 255.0
    else:
        source_image = source_image.astype(np.float32)

    # make sure mask is single-channel float in {0,1}
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = (mask > 0.5).astype(np.float32)

    # to (B, C, H, W)
    source_image = np.transpose(source_image, (2, 0, 1))[np.newaxis]
    mask = mask[np.newaxis, np.newaxis]

    source_image = source_image * 2 - 1

    inpaint_init = source_image.copy()

    rects = _find_contigous_masks_bounding_rects(mask.squeeze())

    for (top, left, height, width) in rects:
        above, above_valid = _get_rect(source_image, top - height, left, height, width)
        left_r, left_valid = _get_rect(source_image, top, left - width, height, width)
        below, below_valid = _get_rect(source_image, top + height, left, height, width)
        right, right_valid = _get_rect(source_image, top, left + width, height, width)
        noise = np.random.randn(1, 3, height, width).astype(source_image.dtype)

        mixed = _mix_rects(
            above, above_valid,
            left_r, left_valid,
            below, below_valid,
            right, right_valid,
            noise,
            noise_strength
        )
        inpaint_init[:, :, top:top+height, left:left+width] = mixed
    # blur inpaint init
    inpaint_init = ndimage.gaussian_filter(inpaint_init, sigma=(0, 0, 0.2, 0.2))

    inpaint_init = np.where(mask == 0, inpaint_init, source_image)
    return mask, source_image, inpaint_init

def improved_pipeline(source_image, mask, text_prompt = "", noise_strength = 0.4, timesteps = 100, guidance_strength = 5):
    # validate input
    if (source_image.shape[0:2] != mask.shape[0:2]):
        raise Exception(f"image dimensions do not match mask dimensions.\nimage size: {source_image.shape[0:2]}\nmask size: {mask.shape[0:2]}")


    # noise_strength = 0.3  # how much noise to add to your seed, 0=clean, 1=pure noise
    mask, source_image, inpaint_init = mask_and_image_preprocess(mask, source_image, noise_strength)

    device = pipe.unet.device
    dtype = pipe.unet.dtype
    
    # to GPU
    source_image = torch.from_numpy(np.ascontiguousarray(source_image)).to(device=device, dtype=dtype)
    mask = torch.from_numpy(np.ascontiguousarray(mask)).to(device=device, dtype=dtype)
    inpaint_init = torch.from_numpy(np.ascontiguousarray(inpaint_init)).to(device=device, dtype=dtype)

    # (resizing it so it's nice and handsome and thin https://www.youtube.com/watch?v=xzcaHa80i2Q)
    with torch.no_grad():
        latent_src_img = vae.encode(source_image).latent_dist.sample()
        latent_src_img = latent_src_img * vae.config.scaling_factor
        # this is the new bit
        latent_inpaint = vae.encode(inpaint_init).latent_dist.sample()
        latent_inpaint =latent_inpaint *vae.config.scaling_factor

    latent_mask = torch.nn.functional.interpolate(mask, size=latent_src_img.shape[-2:], mode="nearest")

    # encoding text
    with torch.no_grad():
        text_input = tokenizer(text_prompt, padding="max_length", max_length = tokenizer.model_max_length, truncation = True, return_tensors = "pt")
        input_ids = text_input.input_ids.to(device)
        hiddenstates = text_encoder(input_ids)[0]
        uncond_input = tokenizer([""] * input_ids.shape[0], padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt")
        uncond_ids = uncond_input.input_ids.to(device)
        uncond_emb = text_encoder(uncond_ids)[0]

    scheduler.set_timesteps(timesteps)
    # pick the entry timestep based on your desired noise strength
    start_index = int(noise_strength * len(scheduler.timesteps))
    t_start = scheduler.timesteps[start_index]

    alpha_bar_start = scheduler.alphas_cumprod[t_start].to(device=device, dtype=dtype)
    epsilon = torch.randn_like(latent_inpaint)
    x = torch.sqrt(alpha_bar_start) * latent_inpaint + torch.sqrt(1 - alpha_bar_start) * epsilon

    timesteps_sub = scheduler.timesteps[start_index:]

    for i, t in enumerate(timesteps_sub):
        t_int = t.item() if torch.is_tensor(t) else int(t)
        t_tensor = torch.tensor([t_int], device=device, dtype=torch.long)

        alpha_bar_t = scheduler.alphas_cumprod[t_int].to(device=device, dtype=dtype)

        # cfg
        x_in = torch.cat([x, x], dim=0)
        t_in = torch.cat([t_tensor, t_tensor], dim=0)
        emb_in = torch.cat([uncond_emb, hiddenstates], dim=0)

        with torch.no_grad():
            eps = unet(sample=x_in, timestep=t_in, encoder_hidden_states=emb_in).sample

        epsilon_uncond, epsilon_text = eps.chunk(2, dim=0)
        epsilon_hat = epsilon_uncond + guidance_strength * (epsilon_text - epsilon_uncond)

        x0_pred = (x - torch.sqrt(1 - alpha_bar_t) * epsilon_hat) / torch.sqrt(alpha_bar_t)

        x0_pred = latent_mask * latent_src_img + (1 - latent_mask) * x0_pred

        next_t = timesteps_sub[min(i + 1, len(timesteps_sub) - 1)].item()
        alpha_bar_prev = scheduler.alphas_cumprod[next_t].to(device=device, dtype=dtype)
        x = torch.sqrt(alpha_bar_prev) * x0_pred + torch.sqrt(1 - alpha_bar_prev) * epsilon_hat



    x = latent_mask * latent_src_img + (1 - latent_mask) * x 
    #decode
    with torch.no_grad():
        x = x / vae.config.scaling_factor
        image = vae.decode(x).sample
    image = (image.clamp(-1,1) + 1) / 2
    image = image.cpu().permute(0,2,3,1).numpy()
    image = (image * 255).round().astype(np.uint8)
    return image


def pipeline_with_repaint(source_image, mask, text_prompt = "", noise_strength = 0.35, timesteps = 150, repaint_steps = 3, guidance_strength = 5):
    # validate input
    if (source_image.shape[0:2] != mask.shape[0:2]):
        raise Exception(f"image dimensions do not match mask dimensions.\nimage size: {source_image.shape[0:2]}\nmask size: {mask.shape[0:2]}")


    # noise_strength = 0.3  # how much noise to add to your seed, 0=clean, 1=pure noise
    mask, source_image, inpaint_init = mask_and_image_preprocess(mask, source_image, noise_strength)

    device = pipe.unet.device
    dtype = pipe.unet.dtype
    
    # to GPU
    source_image = torch.from_numpy(np.ascontiguousarray(source_image)).to(device=device, dtype=dtype)
    mask = torch.from_numpy(np.ascontiguousarray(mask)).to(device=device, dtype=dtype)
    inpaint_init = torch.from_numpy(np.ascontiguousarray(inpaint_init)).to(device=device, dtype=dtype)

    # (resizing it so it's nice and handsome and thin https://www.youtube.com/watch?v=xzcaHa80i2Q)
    with torch.no_grad():
        latent_src_img = vae.encode(source_image).latent_dist.sample()
        latent_src_img = latent_src_img * vae.config.scaling_factor
        # this is the new bit
        latent_inpaint = vae.encode(inpaint_init).latent_dist.sample()
        latent_inpaint =latent_inpaint *vae.config.scaling_factor

    latent_mask = torch.nn.functional.interpolate(mask, size=latent_src_img.shape[-2:], mode="bilinear")
    latent_mask = torch.clamp(latent_mask, 0, 1)

    # encoding text
    with torch.no_grad():
        text_input = tokenizer(text_prompt, padding="max_length", max_length = tokenizer.model_max_length, truncation = True, return_tensors = "pt")
        input_ids = text_input.input_ids.to(device)
        hiddenstates = text_encoder(input_ids)[0]
        uncond_input = tokenizer([""] * input_ids.shape[0], padding="max_length", max_length=tokenizer.model_max_length, return_tensors="pt")
        uncond_ids = uncond_input.input_ids.to(device)
        uncond_emb = text_encoder(uncond_ids)[0]

    scheduler.set_timesteps(timesteps)
    start_index = int(noise_strength * len(scheduler.timesteps))
    t_start_val = scheduler.timesteps[start_index].item()
    alpha_bar_start = scheduler.alphas_cumprod[t_start_val]
    timesteps_sub = list(scheduler.timesteps[start_index:])

    epsilon = torch.randn_like(latent_inpaint)
    x = torch.sqrt(alpha_bar_start) * latent_inpaint + torch.sqrt(1 - alpha_bar_start) * epsilon

    for repaint_step in range(repaint_steps):
        for i, t in enumerate(timesteps_sub):
            t_int = t.item() if torch.is_tensor(t) else int(t)
            t_tensor = torch.tensor([t_int], device=device, dtype=torch.long)

            alpha_bar_t = scheduler.alphas_cumprod[t_int].to(device=device, dtype=dtype)

            x_in = torch.cat([x, x], dim=0)
            t_in = torch.cat([t_tensor, t_tensor], dim=0)
            emb_in = torch.cat([uncond_emb, hiddenstates], dim=0)

            with torch.no_grad():
                eps = unet(sample=x_in, timestep=t_in, encoder_hidden_states=emb_in).sample

            epsilon_uncond, epsilon_text = eps.chunk(2, dim=0)
            epsilon_hat = epsilon_uncond + guidance_strength * (epsilon_text - epsilon_uncond)

            x0_pred = (x - torch.sqrt(1 - alpha_bar_t) * epsilon_hat) / torch.sqrt(alpha_bar_t)
            x0_pred = latent_mask * latent_src_img + (1 - latent_mask) * x0_pred

            next_t = timesteps_sub[min(i + 1, len(timesteps_sub) - 1)]
            next_t_int = next_t.item() if torch.is_tensor(next_t) else int(next_t)
            alpha_bar_prev = scheduler.alphas_cumprod[next_t_int].to(device=device, dtype=dtype)

            x = torch.sqrt(alpha_bar_prev) * x0_pred + torch.sqrt(1 - alpha_bar_prev) * epsilon_hat

        # after full denoising pass, jump back for next repaint step
        if repaint_step < repaint_steps - 1:
            jump_index = int(len(timesteps_sub) * 0.3)
            jump_t = timesteps_sub[jump_index]
            jump_t_int = jump_t.item() if torch.is_tensor(jump_t) else int(jump_t)
            alpha_bar_jump = scheduler.alphas_cumprod[jump_t_int].to(device=device, dtype=dtype)
            fresh_noise = torch.randn_like(x)
            x = torch.sqrt(alpha_bar_jump) * x0_pred + torch.sqrt(1 - alpha_bar_jump) * fresh_noise
    x = latent_mask * latent_src_img + (1 - latent_mask) * x 
    #decode
    with torch.no_grad():
        x = x / vae.config.scaling_factor
        image = vae.decode(x).sample
    image = (image.clamp(-1,1) + 1) / 2
    image = image.cpu().permute(0,2,3,1).numpy()
    image = (image * 255).round().astype(np.uint8)
    return image

