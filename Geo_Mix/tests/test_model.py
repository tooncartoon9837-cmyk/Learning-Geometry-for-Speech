"""
Unit Tests for GeoMix Model Components.

Verifies end-to-end forward pass, curvature prediction,
geodesic attention, and manifold diffusion modules.
"""

import pytest
import torch
from src.models.curvature import CurvaturePredictionNetwork
from src.models.geodesic_attention import GeodesicCrossAttention
from src.models.manifold_diffusion import ManifoldDiffusion, ScoreNetwork
from src.models.projections import ModalityProjection, ManifoldProjection
from src.models.losses import GeoMixLoss, CurvatureRegularization, ConsistencyLoss


class TestCurvaturePrediction:
    """Tests for the curvature prediction network."""

    @pytest.fixture
    def net(self):
        return CurvaturePredictionNetwork(input_dim=64, hidden_dim=32)

    def test_output_shape(self, net):
        """Output should be three (B, 1) tensors."""
        B, T, d = 4, 10, 64
        a = torch.randn(B, T, d)
        v = torch.randn(B, T, d)
        t = torch.randn(B, T, d)
        alpha, beta, gamma = net(a, v, t)
        assert alpha.shape == (B, 1)
        assert beta.shape == (B, 1)
        assert gamma.shape == (B, 1)

    def test_weights_sum_to_one(self, net):
        """α + β + γ = 1 (softmax output)."""
        a = torch.randn(8, 5, 64)
        v = torch.randn(8, 5, 64)
        t = torch.randn(8, 5, 64)
        alpha, beta, gamma = net(a, v, t)
        total = alpha + beta + gamma
        assert torch.allclose(total, torch.ones(8, 1), atol=1e-5)

    def test_weights_non_negative(self, net):
        """All weights should be ≥ 0."""
        a = torch.randn(4, 10, 64)
        v = torch.randn(4, 10, 64)
        t = torch.randn(4, 10, 64)
        alpha, beta, gamma = net(a, v, t)
        assert (alpha >= 0).all()
        assert (beta >= 0).all()
        assert (gamma >= 0).all()


class TestGeodesicAttention:
    """Tests for geodesic cross-attention."""

    @pytest.fixture
    def attn(self):
        return GeodesicCrossAttention(dim=64, num_heads=4, manifold_dim=16)

    def test_output_shape(self, attn):
        """Output shape should match query shape."""
        B, T_q, T_k, d = 2, 8, 12, 64
        q = torch.randn(B, T_q, d)
        k = torch.randn(B, T_k, d)
        v = torch.randn(B, T_k, d)
        weights = (
            torch.tensor([[0.33]]).expand(B, -1),
            torch.tensor([[0.33]]).expand(B, -1),
            torch.tensor([[0.34]]).expand(B, -1),
        )
        out = attn(q, k, v, weights)
        assert out.shape == (B, T_q, d)

    def test_self_attention(self, attn):
        """Self-attention (query = key = value) should work."""
        B, T, d = 2, 6, 64
        x = torch.randn(B, T, d)
        weights = (
            torch.tensor([[0.33]]).expand(B, -1),
            torch.tensor([[0.33]]).expand(B, -1),
            torch.tensor([[0.34]]).expand(B, -1),
        )
        out = attn(x, x, x, weights)
        assert out.shape == x.shape


class TestManifoldDiffusion:
    """Tests for manifold diffusion."""

    @pytest.fixture
    def diffusion(self):
        return ManifoldDiffusion(dim=64, num_steps=100, num_ddim_steps=10, hidden_dim=128)

    def test_forward_diffusion_shape(self, diffusion):
        """Forward diffusion should preserve shape."""
        B, T, d = 4, 8, 64
        z_0 = torch.randn(B, T, d) * 0.1
        t = torch.randint(0, 100, (B,))
        z_t, noise = diffusion.forward_diffusion(z_0, t)
        assert z_t.shape == (B, T, d)
        assert noise.shape == (B, T, d)

    def test_compute_loss_scalar(self, diffusion):
        """Diffusion loss should be a scalar."""
        B, T, d = 2, 6, 64
        z_0 = torch.randn(B, T, d) * 0.1
        cond = torch.randn(B, T, d)
        loss = diffusion.compute_loss(z_0, cond)
        assert loss.dim() == 0  # Scalar
        assert loss.item() >= 0

    def test_reverse_diffusion_shape(self, diffusion):
        """Reverse diffusion should produce correct shape."""
        B, T_cond, T_gen, d = 2, 8, 6, 64
        cond = torch.randn(B, T_cond, d)
        generated = diffusion.reverse_diffusion(cond, num_tokens=T_gen, num_steps=5)
        assert generated.shape == (B, T_gen, d)


class TestProjections:
    """Tests for modality and manifold projections."""

    def test_modality_projection_shape(self):
        """Modality projection should align all dims to common_dim."""
        proj = ModalityProjection(audio_dim=32, video_dim=48, text_dim=64, common_dim=128)
        a = torch.randn(2, 10, 32)
        v = torch.randn(2, 8, 48)
        t = torch.randn(2, 5, 64)
        a_p, v_p, t_p = proj(a, v, t)
        assert a_p.shape == (2, 10, 128)
        assert v_p.shape == (2, 8, 128)
        assert t_p.shape == (2, 5, 128)


class TestLosses:
    """Tests for loss functions."""

    def test_curvature_regularization(self):
        """Curvature reg should return a scalar."""
        reg = CurvatureRegularization()
        alpha = torch.tensor([[0.33]] * 4)
        beta = torch.tensor([[0.33]] * 4)
        gamma = torch.tensor([[0.34]] * 4)
        loss = reg(alpha, beta, gamma)
        assert loss.dim() == 0
        assert loss.item() >= 0

    def test_geomix_loss_components(self):
        """GeoMixLoss should return all expected components."""
        criterion = GeoMixLoss()
        logits = torch.randn(2, 10, 100)
        targets = torch.randint(0, 100, (2, 10))
        alpha = torch.tensor([[0.33]] * 2)
        beta = torch.tensor([[0.33]] * 2)
        gamma = torch.tensor([[0.34]] * 2)
        losses = criterion(logits, targets, alpha, beta, gamma)
        assert "total" in losses
        assert "llm" in losses
        assert "curvature" in losses
        assert losses["total"].dim() == 0
