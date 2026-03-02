"""
Evaluation Metrics for GeoMix.

Implements Word Error Rate (WER), Fréchet Inception Distance (FID),
PESQ, feature cosine similarity, and Mel-spectrogram distance.
"""

import torch
import numpy as np
from typing import List, Optional, Dict


def compute_wer(predictions: List[str], references: List[str]) -> float:
    """
    Compute Word Error Rate (WER) between predictions and references.

    WER = (S + D + I) / N
    where S = substitutions, D = deletions, I = insertions, N = reference length.

    Args:
        predictions: List of predicted transcriptions.
        references:  List of reference transcriptions.

    Returns:
        WER as a float (0.0 – 1.0+).
    """
    try:
        import jiwer
        return jiwer.wer(references, predictions)
    except ImportError:
        # Fallback: manual Levenshtein-based WER
        total_errors = 0
        total_words = 0
        for pred, ref in zip(predictions, references):
            pred_words = pred.strip().split()
            ref_words = ref.strip().split()
            total_words += len(ref_words)
            total_errors += _levenshtein_distance(pred_words, ref_words)
        return total_errors / max(total_words, 1)


def _levenshtein_distance(s1: List[str], s2: List[str]) -> int:
    """Compute word-level Levenshtein distance."""
    if len(s1) < len(s2):
        return _levenshtein_distance(s2, s1)

    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]


def compute_fid(
    real_features: torch.Tensor,
    generated_features: torch.Tensor,
) -> float:
    """
    Compute Fréchet Inception Distance (FID) between real and generated
    feature distributions.

    FID = ||μ_r - μ_g||² + Tr(Σ_r + Σ_g - 2(Σ_r Σ_g)^{1/2})

    Args:
        real_features:      (N, D) features from real samples.
        generated_features: (M, D) features from generated samples.

    Returns:
        FID score (lower is better).
    """
    real_np = real_features.cpu().numpy()
    gen_np = generated_features.cpu().numpy()

    mu_r = np.mean(real_np, axis=0)
    mu_g = np.mean(gen_np, axis=0)
    sigma_r = np.cov(real_np, rowvar=False)
    sigma_g = np.cov(gen_np, rowvar=False)

    diff = mu_r - mu_g
    mean_diff = np.dot(diff, diff)

    # Matrix square root via eigendecomposition
    from scipy.linalg import sqrtm
    covmean = sqrtm(sigma_r @ sigma_g)

    # Handle numerical issues
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fid = mean_diff + np.trace(sigma_r + sigma_g - 2 * covmean)
    return float(fid)


def compute_cosine_similarity(
    features_a: torch.Tensor,
    features_b: torch.Tensor,
) -> float:
    """
    Compute mean cosine similarity between two sets of features.

    Args:
        features_a: (N, D) first feature set.
        features_b: (N, D) second feature set.

    Returns:
        Mean cosine similarity (higher is better, range [-1, 1]).
    """
    features_a = torch.nn.functional.normalize(features_a, dim=-1)
    features_b = torch.nn.functional.normalize(features_b, dim=-1)
    similarity = (features_a * features_b).sum(dim=-1).mean()
    return float(similarity)


def compute_pesq(
    reference_audio: np.ndarray,
    degraded_audio: np.ndarray,
    sample_rate: int = 16000,
) -> float:
    """
    Compute Perceptual Evaluation of Speech Quality (PESQ).

    Args:
        reference_audio: Reference audio signal.
        degraded_audio:  Degraded/generated audio signal.
        sample_rate:     Audio sample rate (Hz).

    Returns:
        PESQ score (higher is better, range [1.0, 4.5]).
    """
    try:
        from pesq import pesq
        return pesq(sample_rate, reference_audio, degraded_audio, "wb")
    except ImportError:
        print("Warning: pesq package not installed. Returning -1.")
        return -1.0


def compute_mel_distance(
    reference_mel: torch.Tensor,
    generated_mel: torch.Tensor,
) -> float:
    """
    Compute Mel-spectrogram distance between reference and generated audio.

    Args:
        reference_mel: (T, n_mels) reference Mel spectrogram.
        generated_mel: (T, n_mels) generated Mel spectrogram.

    Returns:
        Mean L1 distance (lower is better).
    """
    # Align lengths
    min_len = min(reference_mel.shape[0], generated_mel.shape[0])
    ref = reference_mel[:min_len]
    gen = generated_mel[:min_len]
    return float(torch.mean(torch.abs(ref - gen)))


class MetricTracker:
    """Tracks and accumulates evaluation metrics across batches."""

    def __init__(self):
        self.predictions: List[str] = []
        self.references: List[str] = []
        self.metrics_log: Dict[str, List[float]] = {}

    def update(self, predictions: List[str], references: List[str]):
        """Add a batch of predictions and references."""
        self.predictions.extend(predictions)
        self.references.extend(references)

    def log_metric(self, name: str, value: float):
        """Log an individual metric value."""
        if name not in self.metrics_log:
            self.metrics_log[name] = []
        self.metrics_log[name].append(value)

    def compute(self) -> Dict[str, float]:
        """Compute all accumulated metrics."""
        results = {}

        if self.predictions and self.references:
            results["wer"] = compute_wer(self.predictions, self.references)

        for name, values in self.metrics_log.items():
            results[name] = np.mean(values)

        return results

    def reset(self):
        """Reset all accumulators."""
        self.predictions.clear()
        self.references.clear()
        self.metrics_log.clear()
