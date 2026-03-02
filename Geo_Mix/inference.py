"""
GeoMix Inference Script.

Performs audio-visual speech recognition on individual samples or
batches, with support for missing-modality scenarios via manifold
diffusion generation.

Usage:
    python inference.py --config src/config/base.yaml --checkpoint checkpoints/final.pt \
                        --audio sample.wav --video sample.mp4
    python inference.py --config src/config/base.yaml --checkpoint checkpoints/final.pt \
                        --audio sample.wav --generate-video
"""

import os
import sys
import argparse
import yaml
import logging

import torch
import numpy as np

from src.models.geomix import GeoMix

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


def load_model(config: dict, checkpoint_path: str, device: torch.device) -> GeoMix:
    """Load a trained GeoMix model."""
    model = GeoMix(config["model"])
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
    model = model.to(device)
    model.eval()
    return model


def preprocess_audio(audio_path: str, max_length: int = 160000) -> torch.Tensor:
    """
    Load and preprocess an audio file for inference.

    Args:
        audio_path: Path to audio file (.wav, .mp3, .flac).
        max_length: Maximum audio length in samples.

    Returns:
        audio: (1, n_mels, T) preprocessed audio tensor.
    """
    try:
        import torchaudio
        waveform, sr = torchaudio.load(audio_path)

        # Resample to 16kHz if needed
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform = resampler(waveform)

        # Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        waveform = waveform.squeeze(0)

        # Pad or truncate
        if waveform.shape[0] > max_length:
            waveform = waveform[:max_length]
        elif waveform.shape[0] < max_length:
            waveform = torch.nn.functional.pad(
                waveform, (0, max_length - waveform.shape[0])
            )

        return waveform.unsqueeze(0)  # (1, T)

    except ImportError:
        logger.error("torchaudio is required for audio loading.")
        return torch.zeros(1, max_length)


def preprocess_video(
    video_path: str,
    max_frames: int = 75,
    frame_size: int = 96,
) -> torch.Tensor:
    """
    Load and preprocess a video file for inference.

    Args:
        video_path:  Path to video file (.mp4, .avi).
        max_frames:  Maximum number of frames to extract.
        frame_size:  Target frame size (square crop).

    Returns:
        video: (1, T, 1, H, W) preprocessed video tensor.
    """
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        frames = []

        while len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frame = cv2.resize(frame, (frame_size, frame_size))
            frames.append(frame)
        cap.release()

        if len(frames) == 0:
            return torch.zeros(1, max_frames, 1, frame_size, frame_size)

        video = np.stack(frames, axis=0).astype(np.float32) / 255.0
        video = torch.from_numpy(video).unsqueeze(1)  # (T, 1, H, W)

        # Pad
        T = video.shape[0]
        if T < max_frames:
            padding = torch.zeros(max_frames - T, 1, frame_size, frame_size)
            video = torch.cat([video, padding], dim=0)
        else:
            video = video[:max_frames]

        return video.unsqueeze(0)  # (1, T, 1, H, W)

    except ImportError:
        logger.error("opencv-python is required for video loading.")
        return torch.zeros(1, max_frames, 1, frame_size, frame_size)


def run_inference(
    model: GeoMix,
    audio: torch.Tensor,
    video: torch.Tensor,
    prompt_ids: torch.Tensor,
    device: torch.device,
    generate_missing: str = None,
    max_decode_length: int = 256,
) -> dict:
    """
    Run GeoMix inference.

    Args:
        model:             Trained GeoMix model.
        audio:             (1, T_a) audio input.
        video:             (1, T_v, C, H, W) video input.
        prompt_ids:        (1, T_t) prompt token IDs.
        device:            Computation device.
        generate_missing:  "audio" or "video" to generate missing modality.
        max_decode_length: Maximum decoding length.

    Returns:
        Dictionary with predictions and metadata.
    """
    audio = audio.to(device)
    video = video.to(device)
    prompt_ids = prompt_ids.to(device)

    with torch.no_grad():
        outputs = model(
            audio_input=audio,
            video_input=video,
            text_input_ids=prompt_ids,
            generate_missing=generate_missing,
        )

    result = {
        "alpha": outputs["alpha"].cpu().item(),
        "beta": outputs["beta"].cpu().item(),
        "gamma": outputs["gamma"].cpu().item(),
    }

    if "logits" in outputs:
        pred_ids = outputs["logits"].argmax(dim=-1)
        result["predicted_ids"] = pred_ids.cpu()

    if "generated_video" in outputs:
        result["generated_video_features"] = outputs["generated_video"].cpu()
        logger.info("Generated video features from audio (zero-shot).")

    if "generated_audio" in outputs:
        result["generated_audio_features"] = outputs["generated_audio"].cpu()
        logger.info("Generated audio features from video (zero-shot).")

    return result


def main(config_path: str, checkpoint_path: str):
    """Main inference entry point."""
    parser = argparse.ArgumentParser(description="GeoMix Inference")
    parser.add_argument("--config", type=str, default=config_path)
    parser.add_argument("--checkpoint", type=str, default=checkpoint_path)
    parser.add_argument("--audio", type=str, required=True, help="Path to audio file")
    parser.add_argument("--video", type=str, default=None, help="Path to video file")
    parser.add_argument(
        "--generate-video",
        action="store_true",
        help="Generate video features from audio (zero-shot)",
    )
    parser.add_argument(
        "--generate-audio",
        action="store_true",
        help="Generate audio features from video (zero-shot)",
    )

    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Load model
    model = load_model(config, args.checkpoint, device)

    # Preprocess inputs
    data_config = config["data"]
    audio = preprocess_audio(args.audio, data_config.get("max_audio_length", 160000))

    if args.video:
        video = preprocess_video(args.video, data_config.get("max_video_length", 75))
    else:
        video = torch.zeros(1, data_config.get("max_video_length", 75), 1, 96, 96)

    # Prompt tokens (default: transcription prompt)
    prompt_ids = torch.zeros(1, 5, dtype=torch.long)  # Placeholder

    # Determine missing modality generation
    generate_missing = None
    if args.generate_video:
        generate_missing = "video"
    elif args.generate_audio:
        generate_missing = "audio"

    # Run inference
    logger.info("Running inference...")
    result = run_inference(
        model, audio, video, prompt_ids, device,
        generate_missing=generate_missing,
    )

    # Display results
    logger.info("=" * 50)
    logger.info("Inference Results")
    logger.info("=" * 50)
    logger.info(f"Curvature weights: α={result['alpha']:.3f}, β={result['beta']:.3f}, γ={result['gamma']:.3f}")

    if "predicted_ids" in result:
        logger.info(f"Predicted token shape: {result['predicted_ids'].shape}")

    logger.info("Inference complete!")


if __name__ == "__main__":
    main("src/config/base.yaml", "checkpoints/final.pt")
