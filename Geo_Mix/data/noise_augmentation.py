"""
Noise Augmentation for Robust AVSR Training.

Implements babble noise injection from the NOISEX dataset at
configurable SNR levels (−5 dB to 7.5 dB) as described in Section 4.1.
"""

import torch
import numpy as np
from typing import Optional, Tuple


class NoiseAugmentation:
    """
    Adds noise to audio waveforms at specified SNR levels.

    Supports babble noise from the NOISEX dataset or synthetic noise.
    During training, a random SNR is sampled from the specified range.

    Args:
        noise_path:  Path to noise audio file (e.g., NOISEX babble).
        snr_range:   (min_snr, max_snr) in dB.
        sample_rate: Audio sample rate (Hz).
    """

    def __init__(
        self,
        noise_path: Optional[str] = None,
        snr_range: Tuple[float, float] = (-5.0, 7.5),
        sample_rate: int = 16000,
    ):
        self.snr_range = snr_range
        self.sample_rate = sample_rate
        self.noise_signal = None

        if noise_path is not None:
            self._load_noise(noise_path)

    def _load_noise(self, noise_path: str):
        """Load noise signal from file."""
        try:
            import torchaudio
            waveform, sr = torchaudio.load(noise_path)
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
            self.noise_signal = waveform.squeeze(0).numpy()
        except Exception as e:
            print(f"Warning: Could not load noise file {noise_path}: {e}")
            self.noise_signal = None

    def _get_noise_segment(self, length: int) -> np.ndarray:
        """Get a noise segment of the specified length."""
        if self.noise_signal is not None:
            # Sample a random segment from the noise file
            noise_len = len(self.noise_signal)
            if noise_len >= length:
                start = np.random.randint(0, noise_len - length + 1)
                return self.noise_signal[start : start + length]
            else:
                # Tile noise to match length
                repeats = length // noise_len + 1
                return np.tile(self.noise_signal, repeats)[:length]
        else:
            # Generate synthetic babble noise (sum of random signals)
            return np.random.randn(length).astype(np.float32)

    @staticmethod
    def _compute_snr_scale(
        clean: np.ndarray, noise: np.ndarray, target_snr_db: float
    ) -> float:
        """Compute the noise scaling factor for a target SNR."""
        clean_power = np.mean(clean ** 2) + 1e-10
        noise_power = np.mean(noise ** 2) + 1e-10
        snr_linear = 10 ** (target_snr_db / 10)
        scale = np.sqrt(clean_power / (snr_linear * noise_power))
        return scale

    def __call__(
        self,
        audio: torch.Tensor,
        snr_db: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Add noise to audio at the specified SNR.

        Args:
            audio:  (T,) or (B, T) clean audio waveform.
            snr_db: Target SNR in dB. If None, randomly sampled from snr_range.

        Returns:
            noisy_audio: Audio with added noise at the target SNR.
        """
        if snr_db is None:
            snr_db = np.random.uniform(self.snr_range[0], self.snr_range[1])

        is_batched = audio.dim() == 2
        if not is_batched:
            audio = audio.unsqueeze(0)

        noisy_batch = []
        for i in range(audio.shape[0]):
            clean = audio[i].numpy()
            noise = self._get_noise_segment(len(clean))
            scale = self._compute_snr_scale(clean, noise, snr_db)
            noisy = clean + scale * noise
            noisy_batch.append(torch.from_numpy(noisy))

        result = torch.stack(noisy_batch)
        if not is_batched:
            result = result.squeeze(0)

        return result


def create_noise_augmentation(config: dict) -> Optional[NoiseAugmentation]:
    """
    Factory function to create a NoiseAugmentation instance from config.

    Args:
        config: Data configuration dictionary.

    Returns:
        NoiseAugmentation instance or None if disabled.
    """
    if not config.get("noise_augmentation", False):
        return None

    return NoiseAugmentation(
        noise_path=config.get("noise_path", None),
        snr_range=tuple(config.get("snr_range", [-5.0, 7.5])),
        sample_rate=config.get("sample_rate", 16000),
    )
