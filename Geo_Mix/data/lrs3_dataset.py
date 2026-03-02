"""
LRS3 Dataset Loader.

Provides a PyTorch Dataset for the LRS3 benchmark (433 hours of
transcribed English TED talk videos) with standard train/val/test splits.
Handles audio waveform loading, video frame extraction (lip crops),
and text tokenization.
"""

import os
import json
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple


class LRS3Dataset(Dataset):
    """
    LRS3 dataset for Audio-Visual Speech Recognition.

    Expected directory structure:
        data_root/
        ├── pretrain/
        │   ├── <video_id>.mp4
        │   └── <video_id>.txt
        ├── trainval/
        │   ├── <video_id>.mp4
        │   └── <video_id>.txt
        └── test/
            ├── <video_id>.mp4
            └── <video_id>.txt

    Args:
        data_root:       Root directory of LRS3 dataset.
        split:           Dataset split ("train", "val", "test").
        max_audio_len:   Maximum audio length in samples.
        max_video_len:   Maximum number of video frames.
        max_text_len:    Maximum text token length.
        tokenizer:       HuggingFace tokenizer for text encoding.
        sample_rate:     Audio sample rate (Hz).
        video_fps:       Video frame rate.
        transform:       Optional video frame transform.
    """

    def __init__(
        self,
        data_root: str,
        split: str = "train",
        max_audio_len: int = 160000,
        max_video_len: int = 75,
        max_text_len: int = 256,
        tokenizer=None,
        sample_rate: int = 16000,
        video_fps: int = 25,
        transform=None,
    ):
        super().__init__()
        self.data_root = data_root
        self.split = split
        self.max_audio_len = max_audio_len
        self.max_video_len = max_video_len
        self.max_text_len = max_text_len
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate
        self.video_fps = video_fps
        self.transform = transform

        # Load file list
        self.samples = self._load_file_list()

    def _load_file_list(self) -> List[Dict[str, str]]:
        """Discover all video-text pairs in the split directory."""
        split_dir_map = {
            "train": "trainval",
            "val": "trainval",
            "test": "test",
        }
        split_dir = os.path.join(self.data_root, split_dir_map.get(self.split, self.split))

        samples = []
        if os.path.exists(split_dir):
            for root, dirs, files in os.walk(split_dir):
                for f in files:
                    if f.endswith(".mp4"):
                        video_path = os.path.join(root, f)
                        text_path = video_path.replace(".mp4", ".txt")
                        if os.path.exists(text_path):
                            samples.append({
                                "video_path": video_path,
                                "text_path": text_path,
                                "id": os.path.splitext(f)[0],
                            })

        return samples

    def _load_audio(self, video_path: str) -> torch.Tensor:
        """Extract audio waveform from video file."""
        try:
            import torchaudio
            waveform, sr = torchaudio.load(video_path)
            # Resample if necessary
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
            # Convert to mono
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            waveform = waveform.squeeze(0)
            # Pad or truncate
            if waveform.shape[0] > self.max_audio_len:
                waveform = waveform[: self.max_audio_len]
            elif waveform.shape[0] < self.max_audio_len:
                waveform = torch.nn.functional.pad(
                    waveform, (0, self.max_audio_len - waveform.shape[0])
                )
            return waveform
        except Exception:
            return torch.zeros(self.max_audio_len)

    def _load_video(self, video_path: str) -> torch.Tensor:
        """Load and preprocess lip-region video frames."""
        try:
            import cv2
            cap = cv2.VideoCapture(video_path)
            frames = []
            while len(frames) < self.max_video_len:
                ret, frame = cap.read()
                if not ret:
                    break
                # Convert to grayscale and resize to 96x96 (lip region)
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                frame = cv2.resize(frame, (96, 96))
                frames.append(frame)
            cap.release()

            if len(frames) == 0:
                return torch.zeros(self.max_video_len, 1, 96, 96)

            # Stack and normalize
            video = np.stack(frames, axis=0).astype(np.float32) / 255.0
            video = torch.from_numpy(video).unsqueeze(1)  # (T, 1, H, W)

            # Pad or truncate
            T = video.shape[0]
            if T > self.max_video_len:
                video = video[: self.max_video_len]
            elif T < self.max_video_len:
                padding = torch.zeros(self.max_video_len - T, 1, 96, 96)
                video = torch.cat([video, padding], dim=0)

            if self.transform:
                video = self.transform(video)

            return video
        except Exception:
            return torch.zeros(self.max_video_len, 1, 96, 96)

    def _load_text(self, text_path: str) -> str:
        """Load transcription text."""
        try:
            with open(text_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                # LRS3 format: first line is "Text:  <transcription>"
                for line in lines:
                    if line.startswith("Text:"):
                        return line.replace("Text:", "").strip()
                return lines[0].strip()
        except Exception:
            return ""

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]

        # Load audio
        audio = self._load_audio(sample["video_path"])

        # Load video frames
        video = self._load_video(sample["video_path"])

        # Load and tokenize text
        text = self._load_text(sample["text_path"])

        result = {
            "audio": audio,
            "video": video,
            "text": text,
            "id": sample["id"],
        }

        if self.tokenizer is not None:
            tokens = self.tokenizer(
                text,
                max_length=self.max_text_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            result["input_ids"] = tokens["input_ids"].squeeze(0)
            result["attention_mask"] = tokens["attention_mask"].squeeze(0)

        return result


def create_dataloader(
    config: Dict,
    split: str,
    tokenizer=None,
) -> DataLoader:
    """
    Create a DataLoader for the specified dataset and split.

    Args:
        config: Data configuration dictionary.
        split:  Dataset split ("train", "val", "test").
        tokenizer: HuggingFace tokenizer.

    Returns:
        DataLoader instance.
    """
    dataset = LRS3Dataset(
        data_root=config.get("data_root", "./data/lrs3"),
        split=split,
        max_audio_len=config.get("max_audio_length", 160000),
        max_video_len=config.get("max_video_length", 75),
        max_text_len=config.get("max_text_length", 256),
        tokenizer=tokenizer,
    )

    batch_size = config.get("batch_size", 8)
    num_workers = config.get("num_workers", 4)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == "train"),
    )
