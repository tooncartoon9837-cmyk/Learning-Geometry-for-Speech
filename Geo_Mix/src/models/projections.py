"""
Modality Projections and Manifold Mappings.

Handles dimensional alignment of modality features (Eq. 6),
projection onto the Riemannian product manifold via exponential
maps (Eq. 15), and inverse mapping via logarithmic maps (Eq. 23).
"""

import torch
import torch.nn as nn
from typing import Tuple

from src.models.manifolds import ProductManifold


class ModalityProjection(nn.Module):
    """
    Dimensional alignment projections (Eq. 6):
        X̃_m = W_m X_m,  m ∈ {A, V, T}

    Projects each modality from its native dimension (d_A, d_V, d_T)
    to the common dimension d = 1024.

    Args:
        audio_dim: Dimension of audio encoder output (d_A).
        video_dim: Dimension of video encoder output (d_V).
        text_dim:  Dimension of text encoder output (d_T).
        common_dim: Common projection dimension d (default: 1024).
    """

    def __init__(
        self,
        audio_dim: int = 512,
        video_dim: int = 768,
        text_dim: int = 2048,
        common_dim: int = 1024,
    ):
        super().__init__()
        self.common_dim = common_dim

        # Trainable linear projections W_m (Eq. 6)
        self.audio_proj = nn.Sequential(
            nn.Linear(audio_dim, common_dim),
            nn.LayerNorm(common_dim),
        )
        self.video_proj = nn.Sequential(
            nn.Linear(video_dim, common_dim),
            nn.LayerNorm(common_dim),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, common_dim),
            nn.LayerNorm(common_dim),
        )

    def forward(
        self,
        audio_features: torch.Tensor,
        video_features: torch.Tensor,
        text_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Project modality features to common dimension.

        Args:
            audio_features: (B, T_A, d_A) raw audio embeddings.
            video_features: (B, T_V, d_V) raw video embeddings.
            text_features:  (B, T_T, d_T) raw text embeddings.

        Returns:
            Tuple of (X̃_A, X̃_V, X̃_T), each (B, T_m, d).
        """
        return (
            self.audio_proj(audio_features),
            self.video_proj(video_features),
            self.text_proj(text_features),
        )


class ManifoldProjection(nn.Module):
    """
    Manifold projection and inverse mapping.

    Forward: Projects Euclidean features onto the Riemannian product
    manifold using trainable transformations and exponential maps (Eq. 15):
        Z_m[i] = exp_{p_m}(U_m X̃_m[i])

    Inverse: Maps manifold points back to tangent space for the LLM
    decoder using logarithmic maps (Eq. 23):
        H[i] = log_{p_base}(Z[i])

    Args:
        dim: Common feature dimension d.
        manifold_dim: Dimension of each component manifold.
    """

    def __init__(self, dim: int = 1024, manifold_dim: int = 128):
        super().__init__()
        self.dim = dim
        self.manifold_dim = manifold_dim

        # Product manifold
        self.manifold = ProductManifold(dim=manifold_dim)

        # Trainable projections U_m for each modality → each manifold component
        # Audio → (temporal, spatial, semantic)
        self.audio_to_temp = nn.Linear(dim, manifold_dim)
        self.audio_to_spat = nn.Linear(dim, manifold_dim)
        self.audio_to_sem = nn.Linear(dim, manifold_dim)

        # Video → (temporal, spatial, semantic)
        self.video_to_temp = nn.Linear(dim, manifold_dim)
        self.video_to_spat = nn.Linear(dim, manifold_dim)
        self.video_to_sem = nn.Linear(dim, manifold_dim)

        # Text → (temporal, spatial, semantic)
        self.text_to_temp = nn.Linear(dim, manifold_dim)
        self.text_to_spat = nn.Linear(dim, manifold_dim)
        self.text_to_sem = nn.Linear(dim, manifold_dim)

        # Inverse: tangent space → Euclidean output for LLM
        self.tangent_to_euclidean = nn.Linear(manifold_dim * 3, dim)

    def project_to_manifold(
        self, features: torch.Tensor, modality: str
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Project Euclidean features onto the product manifold (Eq. 15).

        Args:
            features: (B, T, d) projected modality features.
            modality: One of "audio", "video", "text".

        Returns:
            Tuple of (z_temp, z_spat, z_sem), each on its manifold.
        """
        B, T, _ = features.shape

        if modality == "audio":
            v_temp = self.audio_to_temp(features)
            v_spat = self.audio_to_spat(features)
            v_sem = self.audio_to_sem(features)
        elif modality == "video":
            v_temp = self.video_to_temp(features)
            v_spat = self.video_to_spat(features)
            v_sem = self.video_to_sem(features)
        else:  # text
            v_temp = self.text_to_temp(features)
            v_spat = self.text_to_spat(features)
            v_sem = self.text_to_sem(features)

        # Get base points (origins)
        origin = self.manifold.origin(B, device=features.device)
        o_temp, o_spat, o_sem = origin

        # Expand origins to match sequence length
        o_temp = o_temp.unsqueeze(1).expand(B, T, -1)
        o_spat = o_spat.unsqueeze(1).expand(B, T, -1)
        o_sem = o_sem.unsqueeze(1).expand(B, T, -1)

        # For Lorentzian, tangent vectors need a time component padded
        v_temp_padded = torch.nn.functional.pad(v_temp, (1, 0), value=0.0)

        # Exponential map (Eq. 15)
        z_temp = self.manifold.temporal.exp_map(o_temp, v_temp_padded)
        z_spat = self.manifold.spatial.exp_map(o_spat, v_spat)
        z_sem = self.manifold.semantic.exp_map(o_sem, v_sem)

        return z_temp, z_spat, z_sem

    def project_to_tangent(
        self,
        z_temp: torch.Tensor,
        z_spat: torch.Tensor,
        z_sem: torch.Tensor,
    ) -> torch.Tensor:
        """
        Map manifold points back to Euclidean space for LLM (Eq. 23):
            H[i] = log_{p_base}(Z[i]) ∈ R^d

        Then project to LLM dimension: H_LLM = W_LLM H.

        Args:
            z_temp: (B, T, d_m+1) temporal manifold points.
            z_spat: (B, T, d_m) spatial manifold points.
            z_sem:  (B, T, d_m) semantic manifold points.

        Returns:
            H: (B, T, d) Euclidean features for LLM input.
        """
        B, T, _ = z_spat.shape

        # Log map to tangent space at origin
        origin = self.manifold.origin(B, device=z_spat.device)
        o_temp, o_spat, o_sem = origin

        o_temp = o_temp.unsqueeze(1).expand(B, T, -1)
        o_spat = o_spat.unsqueeze(1).expand(B, T, -1)
        o_sem = o_sem.unsqueeze(1).expand(B, T, -1)

        # Logarithmic map (Eq. 23)
        h_temp = self.manifold.temporal.log_map(o_temp, z_temp)
        h_spat = self.manifold.spatial.log_map(o_spat, z_spat)
        h_sem = self.manifold.semantic.log_map(o_sem, z_sem)

        # Remove time coordinate from Lorentzian tangent vector
        h_temp = h_temp[..., 1:]  # (B, T, d_m)

        # Concatenate and project to LLM dimension
        h = torch.cat([h_temp, h_spat, h_sem], dim=-1)  # (B, T, 3*d_m)
        return self.tangent_to_euclidean(h)  # (B, T, d)
