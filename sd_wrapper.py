from typing import List

import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline


def load_sd15(device: torch.device):
    pipe = StableDiffusionPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        safety_checker=None,
        dtype=torch.float16 if device.type == "cuda" else torch.float32,
    ).to(device)

    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder.to(device)

    text_encoder.eval()
    for p in text_encoder.parameters():
        p.requires_grad = False


    d_clip = text_encoder.config.hidden_size
    seq_len = text_encoder.config.max_position_embeddings
    
    return pipe, tokenizer, text_encoder, seq_len, d_clip


def encode_text_to_clip(
    text_batch: List[str],
    tokenizer,
    text_encoder,
) -> torch.Tensor:
    """
    Encode a batch of text strings into CLIP text embeddings using the
    SD 1.5 text encoder (CLIP ViT-L/14).

    Returns the full sequence of token embeddings: (B, seq_len, d_clip).
    NOTE: Do NOT L2-normalize; Stable Diffusion expects the raw hidden states.
    """
    tokens = tokenizer(
        text_batch,
        padding=True,
        truncation=True,
        return_tensors="pt",
    ).to(text_encoder.device)

    with torch.no_grad():
        out = text_encoder(**tokens)
        last_hidden = out.last_hidden_state  # (B, seq_len, d_clip)

    return last_hidden # Return raw embeddings without normalization

def render_from_clip_tokens(
    pipe: StableDiffusionPipeline,
    z_tokens: torch.Tensor,   # (B, 77, 768)
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    height: int = 512,
    width: int = 512,
    generator=None,
):
    dtype = pipe.text_encoder.dtype if pipe.text_encoder is not None else pipe.unet.dtype
    device = pipe.device
    z_tokens = z_tokens.to(device=device, dtype=dtype)

    expected_len = pipe.tokenizer.model_max_length  # typically 77
    if z_tokens.shape[1] != expected_len:
        if z_tokens.shape[1] < expected_len:
            pad = expected_len - z_tokens.shape[1]
            z_tokens = F.pad(z_tokens, (0, 0, 0, pad))
        else:
            z_tokens = z_tokens[:, :expected_len, :]

    with torch.no_grad():
        out = pipe(
            prompt_embeds=z_tokens,
            negative_prompt="",
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height,
            width=width,
            generator=generator,
            output_type="pil",
        )
    
    return out.images
