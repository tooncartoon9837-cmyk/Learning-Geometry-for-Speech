"""
Input-Conditioned Curvature Prediction Network.

Predicts dynamic manifold curvature weights (α, β, γ) conditioned on
the input modality features. This enables adaptive geometry that
responds to noise, occlusion, and domain shift (Eqs. 13–14).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CurvaturePredictionNetwork(nn.Module):
    """
    Curvature prediction network (Section 3.3.3).

    Given projected modality features, computes:
        h = Concat(MeanPool(X_A), MeanPool(X_V), MeanPool(X_T))   (Eq. 13)
        [α, β, γ] = Softmax(W2 · σ(W1 · h))                       (Eq. 14)

    The weights satisfy α, β, γ ≥ 0 and α + β + γ = 1.

    Args:
        input_dim: Dimension of each projected modality feature (d).
        hidden_dim: Dimension of the hidden layer in the MLP.
        num_manifolds: Number of component manifolds (default: 3).
    """

    def __init__(
        self,
        input_dim: int = 1024,
        hidden_dim: int = 512,
        num_manifolds: int = 3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_manifolds = num_manifolds

        # Two-layer MLP: 3d → hidden → 3
        self.fc1 = nn.Linear(input_dim * num_manifolds, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_manifolds)
        self.activation = nn.ReLU()

        self._init_weights()

    def _init_weights(self):
        """Initialize weights for stable early training."""
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.xavier_uniform_(self.fc2.weight)
        # Bias towards uniform curvature at initialization
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        audio_features: torch.Tensor,
        video_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> tuple:
        """
        Predict curvature weights from modality features.

        Args:
            audio_features: (B, T_A, d) projected audio embeddings.
            video_features: (B, T_V, d) projected video embeddings.
            text_features:  (B, T_T, d) projected text embeddings.

        Returns:
            alpha: (B, 1) temporal curvature weight.
            beta:  (B, 1) spatial curvature weight.
            gamma: (B, 1) semantic curvature weight.
        """
        # Mean pooling over time dimension (Eq. 13)
        a_pool = audio_features.mean(dim=1)   # (B, d)
        v_pool = video_features.mean(dim=1)   # (B, d)
        t_pool = text_features.mean(dim=1)    # (B, d)

        # Concatenate pooled features
        h = torch.cat([a_pool, v_pool, t_pool], dim=-1)  # (B, 3d)

        # Two-layer MLP with softmax (Eq. 14)
        h = self.activation(self.fc1(h))   # (B, hidden)
        weights = F.softmax(self.fc2(h), dim=-1)  # (B, 3)

        alpha = weights[:, 0:1]  # (B, 1) — temporal weight
        beta = weights[:, 1:2]   # (B, 1) — spatial weight
        gamma = weights[:, 2:3]  # (B, 1) — semantic weight

        return alpha, beta, gamma
