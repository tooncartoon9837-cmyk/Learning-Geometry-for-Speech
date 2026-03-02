"""
GeoMix Training Script.

Supports multi-stage training with LoRA fine-tuning, gradient accumulation,
mixed precision (FP16), and distributed training via Accelerate.

Usage:
    python train.py --config src/config/base.yaml
    python train.py --config src/config/large.yaml --resume checkpoints/latest.pt
"""

import os
import sys
import argparse
import yaml
import time
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from src.models.geomix import GeoMix
from data.lrs3_dataset import create_dataloader
from data.noise_augmentation import create_noise_augmentation
from src.utils.metrics import compute_wer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_model(config: dict) -> GeoMix:
    """Initialize the GeoMix model from configuration."""
    model_config = config["model"]
    model_config["lambda_geo"] = config["training"].get("lambda_geo", 0.01)
    model_config["lambda_diff"] = config["training"].get("lambda_diff", 0.1)
    model_config["lambda_cons"] = config["training"].get("lambda_cons", 0.001)
    return GeoMix(model_config)


def setup_optimizer(model: nn.Module, config: dict):
    """Set up optimizer with separate learning rates for different components."""
    training_config = config["training"]

    # Separate parameters: geometric components vs LLM LoRA
    geometric_params = []
    llm_params = []
    other_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "llm_decoder" in name:
            llm_params.append(param)
        elif any(k in name for k in ["manifold", "curvature", "geodesic", "diffusion"]):
            geometric_params.append(param)
        else:
            other_params.append(param)

    optimizer = AdamW(
        [
            {"params": geometric_params, "lr": training_config["learning_rate"]},
            {"params": llm_params, "lr": training_config["learning_rate"] * 0.1},
            {"params": other_params, "lr": training_config["learning_rate"]},
        ],
        weight_decay=training_config["weight_decay"],
    )

    return optimizer


def setup_scheduler(optimizer, config: dict):
    """Set up learning rate scheduler with warmup."""
    training_config = config["training"]
    warmup_steps = training_config["warmup_steps"]
    max_steps = training_config["max_steps"]

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=0.01,
        end_factor=1.0,
        total_iters=warmup_steps,
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max_steps - warmup_steps,
        eta_min=1e-6,
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps],
    )

    return scheduler


def train_step(
    model: GeoMix,
    batch: dict,
    noise_aug,
    device: torch.device,
) -> dict:
    """Execute a single training step."""
    audio = batch["audio"].to(device)
    video = batch["video"].to(device)
    input_ids = batch["input_ids"].to(device)

    # Apply noise augmentation during training
    if noise_aug is not None:
        audio = noise_aug(audio)

    # Forward pass
    outputs = model(
        audio_input=audio,
        video_input=video,
        text_input_ids=input_ids,
        target_ids=input_ids,
    )

    return outputs


def save_checkpoint(
    model: nn.Module,
    optimizer,
    scheduler,
    step: int,
    config: dict,
    path: str,
):
    """Save training checkpoint."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": config,
        },
        path,
    )
    logger.info(f"Checkpoint saved: {path}")


def main(config_path: str, resume_path: str = None):
    """Main training loop."""
    config = load_config(config_path)
    training_config = config["training"]
    logging_config = config["logging"]

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Set seed
    torch.manual_seed(training_config["seed"])

    # Initialize model
    logger.info("Initializing GeoMix model...")
    model = setup_model(config)
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")

    # Optimizer and scheduler
    optimizer = setup_optimizer(model, config)
    scheduler = setup_scheduler(optimizer, config)

    # Data loaders
    logger.info("Setting up data loaders...")
    train_loader = create_dataloader(config["data"], split="train")
    val_loader = create_dataloader(config["data"], split="val")

    # Noise augmentation
    noise_aug = create_noise_augmentation(config["data"])

    # Mixed precision
    scaler = torch.amp.GradScaler("cuda") if training_config.get("fp16", False) else None

    # Resume from checkpoint
    start_step = 0
    if resume_path and os.path.exists(resume_path):
        checkpoint = torch.load(resume_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_step = checkpoint["step"]
        logger.info(f"Resumed from step {start_step}")

    # Training loop
    logger.info("Starting training...")
    model.train()
    grad_accum_steps = training_config["gradient_accumulation_steps"]
    max_steps = training_config["max_steps"]

    step = start_step
    epoch = 0
    running_loss = 0.0

    while step < max_steps:
        epoch += 1
        for batch_idx, batch in enumerate(train_loader):
            # Forward pass
            if scaler is not None:
                with torch.amp.autocast("cuda"):
                    outputs = train_step(model, batch, noise_aug, device)
                    loss = outputs["loss"] / grad_accum_steps
                scaler.scale(loss).backward()
            else:
                outputs = train_step(model, batch, noise_aug, device)
                loss = outputs["loss"] / grad_accum_steps
                loss.backward()

            running_loss += loss.item()

            # Gradient accumulation step
            if (batch_idx + 1) % grad_accum_steps == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), training_config["max_grad_norm"]
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), training_config["max_grad_norm"]
                    )
                    optimizer.step()

                optimizer.zero_grad()
                scheduler.step()
                step += 1

                # Logging
                if step % logging_config["log_every_n_steps"] == 0:
                    avg_loss = running_loss / logging_config["log_every_n_steps"]
                    lr = optimizer.param_groups[0]["lr"]
                    alpha = outputs.get("alpha", torch.tensor([0])).mean().item()
                    beta = outputs.get("beta", torch.tensor([0])).mean().item()
                    gamma = outputs.get("gamma", torch.tensor([0])).mean().item()

                    logger.info(
                        f"Step {step}/{max_steps} | Loss: {avg_loss:.4f} | "
                        f"LR: {lr:.2e} | α: {alpha:.3f} β: {beta:.3f} γ: {gamma:.3f}"
                    )
                    running_loss = 0.0

                # Save checkpoint
                if step % logging_config["save_every_n_steps"] == 0:
                    ckpt_path = os.path.join(
                        logging_config["checkpoint_dir"], f"step_{step}.pt"
                    )
                    save_checkpoint(model, optimizer, scheduler, step, config, ckpt_path)

                if step >= max_steps:
                    break

    # Save final checkpoint
    final_path = os.path.join(logging_config["checkpoint_dir"], "final.pt")
    save_checkpoint(model, optimizer, scheduler, step, config, final_path)
    logger.info("Training complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GeoMix")
    parser.add_argument("--config", type=str, default="src/config/base.yaml")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    main(args.config, args.resume)
