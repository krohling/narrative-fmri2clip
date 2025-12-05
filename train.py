import os
import glob
import math
import random
import argparse
from dataclasses import dataclass
from typing import List, Dict, Any

import h5py
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from dataset import BoldTextRandomSegmentDataset
from collator import make_random_length_collate
from model import BrainToClipModel
from sd_wrapper import load_sd15, encode_text_to_clip, render_from_clip_tokens
from llm_wrapper import load_llm, rewrite_to_prompt
from util import to_pil

import matplotlib.pyplot as plt
from PIL import Image
import wandb
import textwrap

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # Init wandb
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            config=vars(args),
        )

    # Init Datasets & DataLoaders
    train_dataset = BoldTextRandomSegmentDataset(
        bold_pca_dir=args.train_dir,
        textgrid_dir=args.textgrid_dir,
        segment_len_tr=args.segment_len_tr_max,
        samples_per_epoch=args.train_samples_per_epoch,
        tr=args.tr,
        bold_key=args.bold_key,
        bold_pattern=args.bold_pattern,
        time_offset=args.tr_time_offset,
    )

    val_dataset = BoldTextRandomSegmentDataset(
        bold_pca_dir=args.val_dir,
        textgrid_dir=args.textgrid_dir,
        segment_len_tr=args.segment_len_tr_max,
        samples_per_epoch=args.val_samples_per_epoch,
        tr=args.tr,
        bold_key=args.bold_key,
        bold_pattern=args.bold_pattern,
    )

    test_dataset = BoldTextRandomSegmentDataset(
        bold_pca_dir=args.test_dir,
        textgrid_dir=args.textgrid_dir,
        segment_len_tr=args.segment_len_tr_max,
        samples_per_epoch=args.test_samples_per_epoch,
        tr=args.tr,
        bold_key=args.bold_key,
        bold_pattern=args.bold_pattern,
    )

    collate_fn = make_random_length_collate(
        L_min=args.segment_len_tr_min,
        L_max=args.segment_len_tr_max,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(1, args.num_workers // 2),
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda"),
    )

    # Infer dimensionality of BOLD data
    # PCA = 2048, raw BOLD = ~80k-110k
    sample = train_dataset[0]
    pca_dim = sample["bold"].shape[-1]
    print(f"Detected dim K={pca_dim}")
    if args.use_wandb:
        wandb.config.update({"pca_dim": pca_dim}, allow_val_change=True)

    # Load SD 1.5 text encoder
    print("Loading Stable Diffusion 1.5 text encoder...")
    sd_device = torch.device(args.sd_device)
    sd_pipe, tokenizer, text_encoder, seq_len_clip, d_clip = load_sd15(sd_device)
    print(f"CLIP text dim={d_clip} seq_len={seq_len_clip} SD device={sd_device}")
    if args.use_wandb:
        wandb.config.update({"d_clip": d_clip, "seq_len_clip": seq_len_clip}, allow_val_change=True)
    
    # Load LLM for transcript rewriting if requested
    if args.use_llm_rewriter:
        print("Loading LLM for transcript rewriting...")
        llm_device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
        llm_tokenizer, llm_model = load_llm(device=llm_device)
        print(f"LLM loaded on device: {llm_device}")

    # Model
    model = BrainToClipModel(
        pca_dim=pca_dim,
        d_model=args.d_model,
        encoder_seq_len=args.encoder_seq_len,
        pred_seq_len=args.pred_seq_len,
        d_clip=d_clip,
        d_hidden_enc=args.d_hidden_enc,
        n_heads=args.n_heads,
        num_layers=args.num_layers,
        dim_feedforward=args.dim_feedforward,
        dropout=args.dropout,
        max_len=args.segment_len_tr_max*args.encoder_seq_len,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Configure learning rate scheduler
    steps_per_epoch = math.ceil(args.train_samples_per_epoch / max(1, args.batch_size))
    total_steps = args.num_epochs * steps_per_epoch
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=0.0)

    def downsample_clip_tokens(tokens):
        """
        tokens: (B, clip_seq_len, d_clip)
        returns: (B, pred_seq_len, d_clip)
        """
        B, L, D = tokens.shape
        if L == args.pred_seq_len:
            return tokens

        # pick pred_seq_len positions uniformly from [0, L-1]
        idx = torch.linspace(
            0, L - 1, steps=args.pred_seq_len, device=tokens.device
        ).round().long()                  # (pred_seq_len,)

        tokens_small = tokens[:, idx, :]  # (B, pred_seq_len, d_clip)
        return tokens_small
    
    def upsample_tokens(tokens_small):
        """
        tokens_small: (B, pred_seq_len, d_clip)
        returns: (B, seq_len_clip, d_clip)
        """
        B, L_small, D = tokens_small.shape
        if L_small >= seq_len_clip:
            return tokens_small

        # for each of the positions, pick nearest index in [0, L_small-1]
        idx = torch.linspace(
            0, L_small - 1, steps=seq_len_clip, device=tokens_small.device
        ).round().long()                  # (seq_len_clip,)
        tokens_full = tokens_small[:, idx, :]  # (B, seq_len_clip, d_clip)
        return tokens_full       # (B, clip_seq_len, d_clip)

    global_step = 0

    for epoch in range(1, args.num_epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_cosine_loss = 0.0
        epoch_norm_diff = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
        for batch in pbar:
            bold = batch["bold"].to(device)  # (B, L, K)
            texts = batch["text"]

            # If using LLM rewriter, rewrite each transcript
            if args.use_llm_rewriter:
                texts = rewrite_to_prompt(
                    llm_tokenizer,
                    llm_model,
                    texts,
                )

                # for i in range(min(5, len(batch["text"]))):
                #     print(f"Original: {batch['text'][i]}\nRewritten: {texts[i]}\n---")

            # Target CLIP embeddings
            z_target = encode_text_to_clip(texts, tokenizer, text_encoder).to(device)  # (B, seq_len_clip, d_clip)
            z_target = downsample_clip_tokens(z_target)  # (B, pred_seq_len, d_clip)


            # Predicted embeddings
            z_pred = model(bold)  # (B, pred_seq_len, d_clip)

            # MSE loss
            loss = F.mse_loss(z_pred, z_target)

            optimizer.zero_grad()
            loss.backward()
            if args.max_grad_norm is not None and args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()

            # Step the LR scheduler per optimization step
            # scheduler.step()

            # Log current learning rate
            current_lr = optimizer.param_groups[0]['lr']

            global_step += 1
            epoch_loss += loss.item()
            n_batches += 1

            # compute the cosine loss just for logging, not used for optimization
            cosine_loss = 1.0 - F.cosine_similarity(z_pred, z_target, dim=-1).mean()
            epoch_cosine_loss += cosine_loss.item()
            # compute difference in vector norms
            norm_diff = (z_pred.norm(dim=-1) - z_target.norm(dim=-1)).abs().mean()
            epoch_norm_diff += norm_diff.item()

            if global_step % args.log_every == 0:
                pbar.set_postfix({"loss": f"{loss.item():.6f}", "lr": f"{current_lr:.6e}", "cosine_loss": f"{cosine_loss.item():.6f}", "norm_diff": f"{norm_diff.item():.6f}"})
                if args.use_wandb:
                    wandb.log({"train/step_loss": loss.item(), "train/lr": current_lr, "train/cosine_loss": cosine_loss.item(), "train/norm_diff": norm_diff.item(), "epoch": epoch}, step=global_step)

        avg_loss = epoch_loss / max(1, n_batches)
        avg_cosine_loss = epoch_cosine_loss / max(1, n_batches)
        avg_norm_diff = epoch_norm_diff / max(1, n_batches)
        print(f"Epoch {epoch}: avg train loss = {avg_loss:.6f}, avg cosine loss = {avg_cosine_loss:.6f}, avg norm diff = {avg_norm_diff:.6f}")
        if args.use_wandb:
            wandb.log({"train/epoch_loss": avg_loss, "train/epoch_cosine_loss": avg_cosine_loss, "train/epoch_norm_diff": avg_norm_diff, "epoch": epoch}, step=global_step)

        if epoch % args.val_freq != 0:
            continue
        
        # Validation pass
        model.eval()
        val_loss = 0.0
        val_cosine_loss = 0.0
        val_norm_diff = 0.0
        val_batches = 0
        viz_saved = False
        with torch.no_grad():
            vbar = tqdm(val_loader, desc=f"Val {epoch}", leave=False)
            for batch in vbar:
                bold = batch["bold"].to(device)
                texts = batch["text"]

                if args.use_llm_rewriter:
                    texts = rewrite_to_prompt(
                        llm_tokenizer,
                        llm_model,
                        texts,
                    )

                    # for i in range(min(5, len(batch["text"]))):
                    #     print(f"Original: {batch['text'][i]}\nRewritten: {texts[i]}\n---")

                z_target = encode_text_to_clip(texts, tokenizer, text_encoder).to(device)  # (B, seq_len_clip, d_clip)
                z_target = downsample_clip_tokens(z_target)  # (B, pred_seq_len, d_clip)
                z_pred = model(bold)

                loss = F.mse_loss(z_pred, z_target)
                val_loss += loss.item()
                val_cosine_loss += 1.0 - F.cosine_similarity(z_pred, z_target, dim=-1).mean().item()
                val_norm_diff += (z_pred.norm(dim=-1) - z_target.norm(dim=-1)).abs().mean().item()
                val_batches += 1

                if (not viz_saved) and (args.viz_n_samples > 0):
                    try:
                        n_show = min(args.viz_n_samples, z_pred.shape[0])
                        images = []
                        captions = []
                        # For each sample, render predicted and target embeddings
                        for i in range(n_show):
                            z_p = upsample_tokens(z_pred[i : i + 1])    # (1, seq_len, d_clip)
                            z_t = upsample_tokens(z_target[i : i + 1])  # (1, seq_len, d_clip)
                            rendered_pred = render_from_clip_tokens(sd_pipe, z_p.to(sd_device))
                            rendered_gt = render_from_clip_tokens(sd_pipe, z_t.to(sd_device))

                            if isinstance(rendered_pred, (list, tuple)):
                                rendered_pred = rendered_pred[0] if len(rendered_pred) > 0 else None
                            if isinstance(rendered_gt, (list, tuple)):
                                rendered_gt = rendered_gt[0] if len(rendered_gt) > 0 else None

                            # Convert to PIL and fall back to a placeholder if conversion fails
                            pil_pred = to_pil(rendered_pred)
                            pil_gt = to_pil(rendered_gt)

                            images.append(pil_pred)
                            captions.append(f"Pred: {texts[i]}")
                            images.append(pil_gt)
                            captions.append(f"GT: {texts[i]}")

                        # Plot all images in a single row with captions beneath each image
                        total = len(images)
                        fig, axes = plt.subplots(1, total, figsize=(3 * total, 3))
                        if total == 1:
                            axes = [axes]
                        for ax, img, cap in zip(axes, images, captions):
                            ax.imshow(img)
                            ax.set_xticks([])
                            ax.set_yticks([])
                            ax.axis("off")
                            wrapped = textwrap.fill(cap, width=30)
                            ax.text(
                                0.5,
                                -0.12,
                                wrapped,
                                transform=ax.transAxes,
                                ha="center",
                                va="top",
                                fontsize=8,
                                wrap=True,
                            )
                        plt.tight_layout()
                        plt.subplots_adjust(bottom=0.18)
                        out_path = os.path.join(args.output_dir, f"val_epoch{epoch}_samples.png")
                        plt.savefig(out_path, dpi=150)
                        plt.close(fig)
                        print(f"Saved validation render to {out_path}")
                        if args.use_wandb:
                            wandb_images = [wandb.Image(img, caption=cap) for img, cap in zip(images, captions)]
                            wandb.log({"validation/samples": wandb_images, "epoch": epoch}, step=global_step)
                    except Exception as e:
                        print(f"Warning: failed to render validation samples: {e}")
                    viz_saved = True

        avg_val_loss = val_loss / max(1, val_batches)
        avg_val_cosine_loss = val_cosine_loss / max(1, val_batches)
        avg_val_norm_diff = val_norm_diff / max(1, val_batches)
        print(f"Epoch {epoch}: avg val loss = {avg_val_loss:.6f}, avg val cosine loss = {avg_val_cosine_loss:.6f}, avg val norm diff = {avg_val_norm_diff:.6f}")
        if args.use_wandb:
            wandb.log({"val/epoch_loss": avg_val_loss, "val/epoch_cosine_loss": avg_val_cosine_loss, "val/epoch_norm_diff": avg_val_norm_diff, "epoch": epoch}, step=global_step)

        # Save checkpoint each epoch
        ckpt_path = os.path.join(args.output_dir, f"brain_to_clip_epoch{epoch}.pt")
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            "config": vars(args),
            "pca_dim": pca_dim,
            "d_clip": d_clip,
            "train_loss": avg_loss,
            "val_loss": avg_val_loss,
            },
            ckpt_path,
        )
        print(f"Saved checkpoint to {ckpt_path}")
        if args.use_wandb:
            wandb.save(ckpt_path)

    if args.use_wandb:
        wandb.finish()


def build_argparser():
    p = argparse.ArgumentParser(
        description="Train brain->CLIP model on ds003020 using SD 1.5 CLIP text space."
    )

    # Data
    p.add_argument("--train_dir", type=str, required=True,
                   help="Train dataset directory with PCA-transformed BOLD .h5 files (per subject).")
    p.add_argument("--val_dir", type=str, required=True,
                   help="Validation dataset directory with PCA-transformed BOLD .h5 files (per subject).")
    p.add_argument("--test_dir", type=str, required=True,
                   help="Test dataset directory with PCA-transformed BOLD .h5 files (per subject).")
    p.add_argument("--textgrid_dir", type=str, required=True,
                   help="Directory with TextGrid files for the same stories.")
    p.add_argument("--bold_key", type=str, default="data",
                   help="Dataset key in PCA .h5 files (default: data).")
    p.add_argument("--bold_pattern", type=str, default="*.hf5",
                   help="Glob pattern for PCA .h5 files (default: *.hf5).")
    p.add_argument("--tr", type=float, default=2.0,
                   help="TR in seconds (default: 2.0).")
    p.add_argument("--tr_time_offset", type=float, default=0.0,
                   help="Time offset for TR in seconds (default: 0.0).")

    # Segments
    p.add_argument("--segment_len_tr_max", type=int, default=32,
                   help="Maximum segment length in TRs (L_max).")
    p.add_argument("--segment_len_tr_min", type=int, default=8,
                   help="Minimum segment length in TRs (L_min).")
    p.add_argument("--train_samples_per_epoch", type=int, default=10000,
                   help="Virtual train dataset size (random samples per epoch).")
    p.add_argument("--val_samples_per_epoch", type=int, default=2000,
                   help="Virtual validation dataset size (random samples per epoch).")
    p.add_argument("--test_samples_per_epoch", type=int, default=2000,
                   help="Virtual test dataset size (random samples per epoch).")

    # Model
    p.add_argument("--encoder_seq_len", type=int, default=2,
                   help="The output sequence length of the per-TR MLP encoder.")
    p.add_argument("--pred_seq_len", type=int, default=77,
                   help="The output sequence length of the brain->CLIP model (will be interpolated to match CLIP seq len).")
    p.add_argument("--d_model", type=int, default=512,
                   help="Transformer model dimension.")
    p.add_argument("--d_hidden_enc", type=int, default=1024,
                   help="Hidden dim in per-TR MLP encoder.")
    p.add_argument("--n_heads", type=int, default=8,
                   help="Number of attention heads.")
    p.add_argument("--num_layers", type=int, default=4,
                   help="Number of Transformer layers.")
    p.add_argument("--dim_feedforward", type=int, default=2048,
                   help="Feedforward dimension in Transformer layers.")
    p.add_argument("--dropout", type=float, default=0.1,
                   help="Dropout probability.")
    
    # SD/LLM
    p.add_argument("--sd_device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                     help="Device to load Stable Diffusion components onto.")
    p.add_argument("--use_llm_rewriter", action="store_true", default=False,
                   help="Use LLM to rewrite transcripts into concise image prompts.")

    # Optimization
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--val_freq", type=int, default=1,
                   help="Run validation & save checkpoint every N epochs (default: 1).")

    # System
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--cpu", action="store_true",
                   help="Force CPU even if CUDA is available.")
    p.add_argument("--output_dir", type=str, required=True,
                   help="Directory to save checkpoints/logs.")
    # Visualization
    p.add_argument("--viz_n_samples", type=int, default=10,
                    help="Number of validation samples to render/save per epoch (first val batch).")
    # Weights & Biases
    p.add_argument("--wandb_project", type=str, default="brain-clip",
                   help="WandB project name.")
    p.add_argument("--wandb_entity", type=str, default="kevin_ai",
                   help="WandB entity (team/user).")
    p.add_argument("--wandb_run_name", type=str, default=None,
                   help="WandB run name (default: None).")
    p.add_argument("--use_wandb", action="store_true", default=False,
                   help="Enable Weights & Biases logging. Disabled by default.")

    return p


if __name__ == "__main__":
    parser = build_argparser()
    args = parser.parse_args()
    train(args)