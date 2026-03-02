"""
Geodesic Cross-Attention Mechanism.

Replaces standard dot-product attention with Riemannian distance-based
attention computed on the product manifold. Attention weights are
derived from negative geodesic distances (Eqs. 17–19).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from src.models.manifolds import ProductManifold, MIN_NORM


class GeodesicCrossAttention(nn.Module):
    """
    Geodesic cross-attention (Section 3.5).

    For points z_i, z_j on the product manifold M:
        d²_M(z_i, z_j) = α d²_temp + β d²_spat + γ d²_sem   (Eq. 17)

    Attention weights (Eq. 19):
        Attn_geo(i, j) = softmax(-d_M(z_i, z_j) / √d)

    For efficiency, we use the tangent-space approximation (Eq. 18):
        d_M(z_i, z_j) ≈ || log_p(z_i) - log_p(z_j) ||_{g_M}

    Args:
        dim: Feature dimension d.
        num_heads: Number of attention heads.
        manifold_dim: Dimension of each component manifold.
        dropout: Attention dropout probability.
    """

    def __init__(
        self,
        dim: int = 1024,
        num_heads: int = 8,
        manifold_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.manifold_dim = manifold_dim
        self.scale = dim ** 0.5

        # Product manifold for distance computation
        self.manifold = ProductManifold(dim=manifold_dim)

        # Projections for query and key into manifold space
        self.query_proj = nn.Linear(dim, manifold_dim * 3)  # temp, spat, sem
        self.key_proj = nn.Linear(dim, manifold_dim * 3)
        self.value_proj = nn.Linear(dim, dim)
        self.output_proj = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim)

    def _split_manifold_components(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split projected features into three manifold components."""
        B, T, _ = x.shape
        d = self.manifold_dim
        temp = x[..., :d]
        spat = x[..., d : 2 * d]
        sem = x[..., 2 * d : 3 * d]
        return temp, spat, sem

    def _compute_geodesic_distances(
        self,
        query_components: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        key_components: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        weights: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute pairwise geodesic distances using tangent-space
        approximation (Eq. 18) for efficiency.

        Args:
            query_components: (temp, spat, sem) each (B, T_q, d_m)
            key_components:   (temp, spat, sem) each (B, T_k, d_m)
            weights:          (alpha, beta, gamma) each (B, 1)

        Returns:
            distances: (B, T_q, T_k) pairwise geodesic distances.
        """
        alpha, beta, gamma = weights
        B = alpha.shape[0]

        # Project queries and keys onto their respective manifolds
        q_temp, q_spat, q_sem = query_components
        k_temp, k_spat, k_sem = key_components

        # Project onto manifold surfaces
        q_temp_proj = self.manifold.temporal.project(
            F.pad(q_temp, (1, 0), value=0.0)  # Add time dimension for Lorentzian
        )
        k_temp_proj = self.manifold.temporal.project(
            F.pad(k_temp, (1, 0), value=0.0)
        )
        q_spat_proj = self.manifold.spatial.project(q_spat)
        k_spat_proj = self.manifold.spatial.project(k_spat)
        q_sem_proj = self.manifold.semantic.project(q_sem)
        k_sem_proj = self.manifold.semantic.project(k_sem)

        # Tangent-space approximation: use log map to origin then compute
        # Euclidean distances in tangent space (Eq. 18)
        origin_temp = self.manifold.temporal.origin(B, device=q_temp.device)
        origin_spat = self.manifold.spatial.origin(B, device=q_spat.device)
        origin_sem = self.manifold.semantic.origin(B, device=q_sem.device)

        # Log map to tangent space at origin
        q_temp_tan = self.manifold.temporal.log_map(
            origin_temp.unsqueeze(1).expand_as(q_temp_proj), q_temp_proj
        )
        k_temp_tan = self.manifold.temporal.log_map(
            origin_temp.unsqueeze(1).expand_as(k_temp_proj), k_temp_proj
        )
        q_spat_tan = self.manifold.spatial.log_map(
            origin_spat.unsqueeze(1).expand_as(q_spat_proj), q_spat_proj
        )
        k_spat_tan = self.manifold.spatial.log_map(
            origin_spat.unsqueeze(1).expand_as(k_spat_proj), k_spat_proj
        )
        q_sem_tan = self.manifold.semantic.log_map(
            origin_sem.unsqueeze(1).expand_as(q_sem_proj), q_sem_proj
        )
        k_sem_tan = self.manifold.semantic.log_map(
            origin_sem.unsqueeze(1).expand_as(k_sem_proj), k_sem_proj
        )

        # Pairwise L2 distances in tangent space
        # (B, T_q, 1, D) - (B, 1, T_k, D) → (B, T_q, T_k)
        d_temp = torch.cdist(q_temp_tan, k_temp_tan, p=2)
        d_spat = torch.cdist(q_spat_tan, k_spat_tan, p=2)
        d_sem = torch.cdist(q_sem_tan, k_sem_tan, p=2)

        # Weighted product distance (Eq. 17)
        alpha = alpha.unsqueeze(-1)  # (B, 1, 1)
        beta = beta.unsqueeze(-1)
        gamma = gamma.unsqueeze(-1)

        distances = torch.sqrt(
            alpha * d_temp ** 2 + beta * d_spat ** 2 + gamma * d_sem ** 2 + MIN_NORM
        )
        return distances

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        curvature_weights: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Geodesic cross-attention forward pass.

        Args:
            query:  (B, T_q, d) query features.
            key:    (B, T_k, d) key features.
            value:  (B, T_k, d) value features.
            curvature_weights: (alpha, beta, gamma) from CurvaturePredictionNetwork.
            mask:   Optional attention mask (B, T_q, T_k).

        Returns:
            output: (B, T_q, d) attended features.
        """
        residual = query

        # Project to manifold components
        q_manifold = self.query_proj(query)   # (B, T_q, 3 * d_m)
        k_manifold = self.key_proj(key)       # (B, T_k, 3 * d_m)
        v = self.value_proj(value)            # (B, T_k, d)

        # Split into component manifold representations
        q_components = self._split_manifold_components(q_manifold)
        k_components = self._split_manifold_components(k_manifold)

        # Compute geodesic distances (Eq. 17–18)
        distances = self._compute_geodesic_distances(
            q_components, k_components, curvature_weights
        )

        # Attention weights from negative distances (Eq. 19)
        attn_logits = -distances / self.scale

        if mask is not None:
            attn_logits = attn_logits.masked_fill(~mask, float("-inf"))

        attn_weights = F.softmax(attn_logits, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Weighted aggregation
        output = torch.bmm(attn_weights, v)  # (B, T_q, d)
        output = self.output_proj(output)

        # Residual connection + layer norm
        output = self.layer_norm(output + residual)

        return output
