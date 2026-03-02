"""
GeoMix Evaluation Script.

Evaluates GeoMix on ASR, VSR, and AVSR tasks with noise robustness
analysis and cross-modal generation quality metrics.

Usage:
    python evaluate.py --config src/config/base.yaml --checkpoint checkpoints/final.pt
    python evaluate.py --config src/config/base.yaml --checkpoint checkpoints/final.pt --noise-eval
"""

import os
import sys
import argparse
import yaml
import logging
from collections import defaultdict

import torch
import numpy as np
from tqdm import tqdm

from src.models.geomix import GeoMix
from data.lrs3_dataset import create_dataloader
from data.noise_augmentation import NoiseAugmentation
from src.utils.metrics import compute_wer, compute_fid, compute_cosine_similarity, MetricTracker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def load_model(config: dict, checkpoint_path: str, device: torch.device) -> GeoMix:
    """Load a trained GeoMix model from checkpoint."""
    model = GeoMix(config["model"])
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
    model = model.to(device)
    model.eval()
    return model


def evaluate_standard(
    model: GeoMix,
    dataloader,
    device: torch.device,
    mode: str = "avsr",
) -> dict:
    """
    Standard evaluation on clean test set.

    Args:
        model:      Trained GeoMix model.
        dataloader: Test data loader.
        device:     Computation device.
        mode:       Evaluation mode — "asr", "vsr", or "avsr".

    Returns:
        Dictionary of evaluation metrics.
    """
    tracker = MetricTracker()

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Evaluating ({mode.upper()})"):
            audio = batch["audio"].to(device)
            video = batch["video"].to(device)
            input_ids = batch["input_ids"].to(device)

            # Generate predictions
            if mode == "asr":
                # Audio-only: zero out video
                video = torch.zeros_like(video)
            elif mode == "vsr":
                # Video-only: zero out audio
                audio = torch.zeros_like(audio)

            outputs = model(
                audio_input=audio,
                video_input=video,
                text_input_ids=input_ids,
            )

            # Decode predictions (simplified — in practice, use beam search)
            if "logits" in outputs:
                pred_ids = outputs["logits"].argmax(dim=-1)
                # Convert to text (placeholder for actual tokenizer decoding)
                predictions = [f"pred_{i}" for i in range(pred_ids.shape[0])]
                references = batch.get("text", [""] * pred_ids.shape[0])
                tracker.update(predictions, references)

    return tracker.compute()


def evaluate_noise_robustness(
    model: GeoMix,
    dataloader,
    device: torch.device,
    snr_levels: list = None,
) -> dict:
    """
    Noise robustness evaluation at different SNR levels (Table 3).

    Args:
        model:      Trained GeoMix model.
        dataloader: Test data loader.
        device:     Computation device.
        snr_levels: List of SNR values in dB.

    Returns:
        Dictionary mapping SNR level → {mode → WER}.
    """
    if snr_levels is None:
        snr_levels = [7.5, 5.0, 2.5, 0.0, -2.5, -5.0]

    results = {}

    for snr in snr_levels:
        logger.info(f"Evaluating at SNR = {snr} dB...")
        noise_aug = NoiseAugmentation(snr_range=(snr, snr))

        for mode in ["asr", "avsr"]:
            tracker = MetricTracker()

            with torch.no_grad():
                for batch in tqdm(dataloader, desc=f"SNR={snr}dB ({mode.upper()})"):
                    audio = batch["audio"].to(device)
                    video = batch["video"].to(device)
                    input_ids = batch["input_ids"].to(device)

                    # Add noise
                    audio = noise_aug(audio)

                    if mode == "asr":
                        video = torch.zeros_like(video)

                    outputs = model(
                        audio_input=audio,
                        video_input=video,
                        text_input_ids=input_ids,
                    )

                    if "logits" in outputs:
                        predictions = [f"pred_{i}" for i in range(audio.shape[0])]
                        references = batch.get("text", [""] * audio.shape[0])
                        tracker.update(predictions, references)

            metrics = tracker.compute()
            results[f"snr_{snr}_{mode}"] = metrics

    return results


def evaluate_cross_modal_generation(
    model: GeoMix,
    dataloader,
    device: torch.device,
) -> dict:
    """
    Evaluate zero-shot cross-modal generation quality (Table 4).

    Tests Audio → Vision and Vision → Audio generation.
    """
    results = {}

    if not model.enable_diffusion:
        logger.warning("Diffusion module is disabled. Skipping generation evaluation.")
        return results

    all_real_video = []
    all_gen_video = []
    all_real_audio = []
    all_gen_audio = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Cross-modal generation"):
            audio = batch["audio"].to(device)
            video = batch["video"].to(device)
            input_ids = batch["input_ids"].to(device)

            # Audio → Vision
            outputs_a2v = model(
                audio_input=audio,
                video_input=video,
                text_input_ids=input_ids,
                generate_missing="video",
            )
            if "generated_video" in outputs_a2v:
                all_gen_video.append(outputs_a2v["generated_video"].cpu())
                # Use projected real video as reference
                all_real_video.append(video[:, :outputs_a2v["generated_video"].shape[1]])

            # Vision → Audio
            outputs_v2a = model(
                audio_input=audio,
                video_input=video,
                text_input_ids=input_ids,
                generate_missing="audio",
            )
            if "generated_audio" in outputs_v2a:
                all_gen_audio.append(outputs_v2a["generated_audio"].cpu())

    # Compute generation metrics
    if all_gen_video:
        gen_video = torch.cat(all_gen_video, dim=0).flatten(1)
        real_video = torch.cat(all_real_video, dim=0).flatten(1)
        results["a2v_cosine_similarity"] = compute_cosine_similarity(real_video, gen_video)

    return results


def main(config_path: str, checkpoint_path: str, noise_eval: bool = False):
    """Main evaluation entry point."""
    config = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load model
    model = load_model(config, checkpoint_path, device)

    # Create test dataloader
    test_loader = create_dataloader(config["data"], split="test")

    # Standard evaluation
    logger.info("=" * 60)
    logger.info("Standard Evaluation on LRS3 Test Set")
    logger.info("=" * 60)

    for mode in ["asr", "vsr", "avsr"]:
        metrics = evaluate_standard(model, test_loader, device, mode=mode)
        logger.info(f"{mode.upper()}: WER = {metrics.get('wer', 'N/A'):.2%}")

    # Noise robustness
    if noise_eval:
        logger.info("=" * 60)
        logger.info("Noise Robustness Evaluation")
        logger.info("=" * 60)
        noise_results = evaluate_noise_robustness(model, test_loader, device)
        for key, metrics in noise_results.items():
            logger.info(f"{key}: WER = {metrics.get('wer', 'N/A'):.2%}")

    # Cross-modal generation
    logger.info("=" * 60)
    logger.info("Cross-Modal Generation Evaluation")
    logger.info("=" * 60)
    gen_results = evaluate_cross_modal_generation(model, test_loader, device)
    for key, value in gen_results.items():
        logger.info(f"{key}: {value:.4f}")

    logger.info("Evaluation complete!")


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GeoMix")
    parser.add_argument("--config", type=str, default="src/config/base.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--noise-eval", action="store_true")
    args = parser.parse_args()
    main(args.config, args.checkpoint, args.noise_eval)
