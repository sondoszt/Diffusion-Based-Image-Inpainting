from diffusers import DiffusionPipeline, DDPMScheduler
from transformers import CLIPTokenizer, CLIPTextModel 
import torch
model = "sd2-community/stable-diffusion-2-base"
pipe = DiffusionPipeline.from_pretrained(
    model,
    torch_dtype=torch.float16
).to("cuda")

scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

tokenizer = CLIPTokenizer.from_pretrained(model, subfolder = "tokenizer")
text_encoder = CLIPTextModel.from_pretrained(model, subfolder="text_encoder")

text_encoder = text_encoder.to(device="cuda", dtype = pipe.unet.dtype )

# pretrained sd2 modules
unet = pipe.unet
vae = pipe.vae