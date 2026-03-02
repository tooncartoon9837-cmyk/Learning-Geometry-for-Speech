"""
Manifold Diffusion for Zero-Shot Cross-Modal Generation.

Implements forward and reverse diffusion processes on the Poincaré
ball manifold for synthesizing missing modalities (e.g., generating
visual features from audio, or audio from video) — Eqs. 20–22.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

from src.models.manifolds import PoincareBall, MIN_NORM


class ScoreNetwork(nn.Module):
    """
    Score network s_θ for the reverse diffusion process (Eq. 21).

    Estimates the score ∇_z log p(z_t | z_0) given the noisy state z_t,
    conditioning signal Z_A, and diffusion timestep t.

    Architecture: 6-layer MLP with residual connections and timestep
    conditioning via sinusoidal embeddings.

    Args:
        dim: Feature dimension.
        hidden_dim: Hidden layer dimension.
        num_layers: Number of MLP layers (default: 6, per ablation Table 11).
        condition_dim: Dimension of the conditioning signal.
    """

    def __init__(
        self,
        dim: int = 1024,
        hidden_dim: int = 2048,
        num_layers: int = 6,
        condition_dim: int = 1024,
    ):
        super().__init__()
        self.dim = dim
        self.num_layers = num_layers

        # Sinusoidal timestep embedding
        self.time_embed = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Conditioning projection
        self.cond_proj = nn.Linear(condition_dim, hidden_dim)

        # Input projection
        self.input_proj = nn.Linear(dim, hidden_dim)

        # Core MLP layers with residual connections
        self.layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            )
            self.layer_norms.append(nn.LayerNorm(hidden_dim))

        # Output projection back to manifold dimension
        self.output_proj = nn.Linear(hidden_dim, dim)

    def _sinusoidal_embedding(self, t: torch.Tensor, dim: int) -> torch.Tensor:
        """Generate sinusoidal positional embeddings for timestep t."""
        half_dim = dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float) * -emb)
        emb = t.float().unsqueeze(-1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

    def forward(
        self,
        z_t: torch.Tensor,
        condition: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict the score function.

        Args:
            z_t:       (B, T, d) noisy manifold point at timestep t.
            condition: (B, T_c, d) conditioning signal (e.g., audio features).
            t:         (B,) integer timesteps.

        Returns:
            score: (B, T, d) estimated score vector.
        """
        # Timestep embedding
        t_emb = self._sinusoidal_embedding(t, self.dim)  # (B, d)
        t_emb = self.time_embed(t_emb)  # (B, hidden)

        # Condition: mean-pool over time
        cond = self.cond_proj(condition.mean(dim=1))  # (B, hidden)

        # Input projection
        h = self.input_proj(z_t)  # (B, T, hidden)

        # Add time and condition embeddings
        h = h + t_emb.unsqueeze(1) + cond.unsqueeze(1)

        # Process through residual MLP layers
        for layer, norm in zip(self.layers, self.layer_norms):
            h = norm(h + layer(h))

        return self.output_proj(h)


class ManifoldDiffusion(nn.Module):
    """
    Manifold diffusion module for zero-shot cross-modal generation
    (Section 3.6).

    Forward diffusion (Eq. 20):
        z_t = exp_{z_0}(√(1-β_t) log_{z_0}(z_{t-1}) + √β_t ε_t)

    Reverse diffusion (Eq. 21):
        z_{t-1} = exp_{z_t}(-√β_t s_θ(z_t, Z_A, t) + √β_t ω_t)

    Score matching loss (Eq. 22):
        L_diff = E[||s_θ(z_t, Z_A, t) - ∇_z log p(z_t|z_0)||²]

    Args:
        dim: Feature dimension.
        num_steps: Number of diffusion steps (default: 1000 for training).
        num_ddim_steps: Number of DDIM steps for fast inference (default: 50).
        beta_start: Starting variance schedule value.
        beta_end: Ending variance schedule value.
    """

    def __init__(
        self,
        dim: int = 1024,
        num_steps: int = 1000,
        num_ddim_steps: int = 50,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        hidden_dim: int = 2048,
    ):
        super().__init__()
        self.dim = dim
        self.num_steps = num_steps
        self.num_ddim_steps = num_ddim_steps

        # Poincaré ball for diffusion
        self.manifold = PoincareBall(dim=dim)

        # Score network
        self.score_net = ScoreNetwork(
            dim=dim,
            hidden_dim=hidden_dim,
            num_layers=6,
            condition_dim=dim,
        )

        # Variance schedule (linear)
        betas = torch.linspace(beta_start, beta_end, num_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer(
            "sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod)
        )
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod)
        )

    def forward_diffusion(
        self, z_0: torch.Tensor, t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward diffusion process on the Poincaré ball (Eq. 20).

        Adds noise in the tangent space and maps back via exp map.

        Args:
            z_0: (B, T, d) clean manifold points.
            t:   (B,) integer timesteps.

        Returns:
            z_t:   (B, T, d) noisy manifold points.
            noise: (B, T, d) noise added in tangent space.
        """
        z_0 = self.manifold.project(z_0)

        # Sample noise in tangent space at origin
        noise = torch.randn_like(z_0)

        # Get schedule parameters
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)

        # Log map to tangent space, add scaled noise, exp map back
        origin = self.manifold.origin(z_0.shape[0], device=z_0.device)
        tangent = self.manifold.log_map(
            origin.unsqueeze(1).expand_as(z_0), z_0
        )

        # Noisy tangent vector
        noisy_tangent = sqrt_alpha * tangent + sqrt_one_minus_alpha * noise

        # Map back to manifold
        z_t = self.manifold.exp_map(
            origin.unsqueeze(1).expand_as(z_0), noisy_tangent
        )
        z_t = self.manifold.project(z_t)

        return z_t, noise

    def compute_loss(
        self,
        z_0: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute score matching loss (Eq. 22):
            L_diff = E[||s_θ(z_t, Z_A, t) - ∇_z log p(z_t|z_0)||²]

        Args:
            z_0:       (B, T, d) clean target modality features on manifold.
            condition: (B, T_c, d) conditioning modality features.

        Returns:
            loss: Scalar diffusion loss.
        """
        B = z_0.shape[0]
        device = z_0.device

        # Sample random timesteps
        t = torch.randint(0, self.num_steps, (B,), device=device)

        # Forward diffusion
        z_t, noise = self.forward_diffusion(z_0, t)

        # Predict score
        score_pred = self.score_net(z_t, condition, t)

        # Score matching loss
        loss = F.mse_loss(score_pred, noise)

        return loss

    @torch.no_grad()
    def reverse_diffusion(
        self,
        condition: torch.Tensor,
        num_tokens: int,
        num_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Reverse diffusion for generation (Eq. 21) using DDIM sampling.

        Args:
            condition:  (B, T_c, d) conditioning signal.
            num_tokens: Number of tokens T to generate.
            num_steps:  Number of DDIM steps (default: self.num_ddim_steps).

        Returns:
            z_0: (B, num_tokens, d) generated manifold features.
        """
        if num_steps is None:
            num_steps = self.num_ddim_steps

        B = condition.shape[0]
        device = condition.device

        # DDIM step indices
        step_size = self.num_steps // num_steps
        timesteps = list(range(0, self.num_steps, step_size))[::-1]

        # Start from noise on the manifold
        z_t = self.manifold.project(
            torch.randn(B, num_tokens, self.dim, device=device) * 0.1
        )

        for i, t_val in enumerate(timesteps):
            t = torch.full((B,), t_val, device=device, dtype=torch.long)

            # Predict score
            score = self.score_net(z_t, condition, t)

            # DDIM update step
            alpha_t = self.alphas_cumprod[t_val]
            if i + 1 < len(timesteps):
                alpha_prev = self.alphas_cumprod[timesteps[i + 1]]
            else:
                alpha_prev = torch.tensor(1.0, device=device)

            # Predicted clean signal
            sqrt_alpha_t = torch.sqrt(alpha_t)
            sqrt_one_minus = torch.sqrt(1.0 - alpha_t)

            # Map to tangent space
            origin = self.manifold.origin(B, device=device)
            z_t_tan = self.manifold.log_map(
                origin.unsqueeze(1).expand_as(z_t), z_t
            )

            # DDIM deterministic update in tangent space
            pred_z0_tan = (z_t_tan - sqrt_one_minus * score) / sqrt_alpha_t.clamp(min=MIN_NORM)
            direction = torch.sqrt(1.0 - alpha_prev) * score
            z_prev_tan = torch.sqrt(alpha_prev) * pred_z0_tan + direction

            # Map back to manifold
            z_t = self.manifold.exp_map(
                origin.unsqueeze(1).expand_as(z_t), z_prev_tan
            )
            z_t = self.manifold.project(z_t)

        return z_t
