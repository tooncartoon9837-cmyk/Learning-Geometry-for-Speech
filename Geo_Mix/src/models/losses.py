"""
Training Objectives for GeoMix.

Combined loss function (Eq. 25):
    L = L_LLM + λ_geo L_curv + λ_diff L_diff + λ_cons L_cons
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


class LLMLoss(nn.Module):
    """
    Cross-entropy loss for autoregressive LLM decoding.

    Computes the standard language modeling loss:
        L_LLM = -∑_l log p(y_l | y_{<l}, Z)         (Eq. 24)
    """

    def __init__(self, ignore_index: int = -100):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            logits:  (B, L, vocab_size) predicted token logits.
            targets: (B, L) target token IDs.

        Returns:
            loss: Scalar cross-entropy loss.
        """
        B, L, V = logits.shape
        return self.criterion(logits.view(B * L, V), targets.view(B * L))


class CurvatureRegularization(nn.Module):
    """
    Curvature regularization loss (part of Eq. 25):
        L_curv = ||α||² + ||β||² + ||γ||²

    Prevents curvature weights from collapsing to extreme values,
    encouraging balanced manifold utilization.
    """

    def forward(
        self,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            alpha: (B, 1) temporal curvature weight.
            beta:  (B, 1) spatial curvature weight.
            gamma: (B, 1) semantic curvature weight.

        Returns:
            loss: Scalar regularization loss.
        """
        return (alpha ** 2 + beta ** 2 + gamma ** 2).mean()


class ConsistencyLoss(nn.Module):
    """
    Triangle-inequality consistency regularizer (λ_cons in Eq. 25).

    Enforces that the geodesic distances on the product manifold
    satisfy the triangle inequality, ensuring geometric consistency:
        d(z_i, z_k) ≤ d(z_i, z_j) + d(z_j, z_k)

    This is implemented as a soft margin loss on randomly sampled
    triplets from the fused manifold representations.
    """

    def __init__(self, margin: float = 0.0, num_triplets: int = 64):
        super().__init__()
        self.margin = margin
        self.num_triplets = num_triplets

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        """
        Args:
            distances: (B, T, T) pairwise geodesic distance matrix.

        Returns:
            loss: Scalar triangle-inequality violation penalty.
        """
        B, T, _ = distances.shape
        if T < 3:
            return torch.tensor(0.0, device=distances.device)

        # Sample random triplets
        idx = torch.randint(0, T, (self.num_triplets, 3), device=distances.device)
        i, j, k = idx[:, 0], idx[:, 1], idx[:, 2]

        # Triangle inequality: d(i,k) ≤ d(i,j) + d(j,k)
        d_ik = distances[:, i, k]   # (B, num_triplets)
        d_ij = distances[:, i, j]
        d_jk = distances[:, j, k]

        violations = F.relu(d_ik - d_ij - d_jk - self.margin)
        return violations.mean()


class GeoMixLoss(nn.Module):
    """
    Combined GeoMix training loss (Eq. 25):
        L = L_LLM + λ_geo L_curv + λ_diff L_diff + λ_cons L_cons

    Args:
        lambda_geo:  Weight for curvature regularization.
        lambda_diff: Weight for diffusion score matching loss.
        lambda_cons: Weight for consistency regularization.
    """

    def __init__(
        self,
        lambda_geo: float = 0.01,
        lambda_diff: float = 0.1,
        lambda_cons: float = 0.001,
        ignore_index: int = -100,
    ):
        super().__init__()
        self.lambda_geo = lambda_geo
        self.lambda_diff = lambda_diff
        self.lambda_cons = lambda_cons

        self.llm_loss = LLMLoss(ignore_index=ignore_index)
        self.curv_reg = CurvatureRegularization()
        self.cons_loss = ConsistencyLoss()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
        diffusion_loss: Optional[torch.Tensor] = None,
        distance_matrix: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the combined GeoMix loss.

        Args:
            logits:          (B, L, vocab_size) LLM output logits.
            targets:         (B, L) target token IDs.
            alpha, beta, gamma: Curvature weights from prediction network.
            diffusion_loss:  Optional pre-computed diffusion loss.
            distance_matrix: Optional (B, T, T) geodesic distance matrix.

        Returns:
            Dictionary with total loss and individual components.
        """
        losses = {}

        # LLM cross-entropy loss
        l_llm = self.llm_loss(logits, targets)
        losses["llm"] = l_llm

        # Curvature regularization
        l_curv = self.curv_reg(alpha, beta, gamma)
        losses["curvature"] = l_curv

        # Total loss
        total = l_llm + self.lambda_geo * l_curv

        # Diffusion loss (if training with diffusion module)
        if diffusion_loss is not None:
            losses["diffusion"] = diffusion_loss
            total = total + self.lambda_diff * diffusion_loss

        # Consistency loss (if distance matrix is available)
        if distance_matrix is not None:
            l_cons = self.cons_loss(distance_matrix)
            losses["consistency"] = l_cons
            total = total + self.lambda_cons * l_cons

        losses["total"] = total
        return losses
