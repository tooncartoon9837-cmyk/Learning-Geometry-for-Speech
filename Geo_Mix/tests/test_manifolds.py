"""
Unit Tests for Riemannian Manifold Implementations.

Verifies correctness of:
  - Lorentzian manifold operations (exp/log maps, distances)
  - Poincaré ball operations (Möbius addition, exp/log maps)
  - Product manifold composition
  - Numerical stability and boundary conditions
"""

import pytest
import torch
from src.models.manifolds import LorentzianManifold, PoincareBall, ProductManifold


class TestLorentzianManifold:
    """Tests for the Lorentzian (hyperboloid) manifold."""

    @pytest.fixture
    def manifold(self):
        return LorentzianManifold(dim=64)

    def test_origin_on_manifold(self, manifold):
        """Origin should satisfy the hyperboloid constraint."""
        o = manifold.origin(2, device=torch.device("cpu"))
        assert o.shape == (2, 65)  # dim + 1
        assert torch.allclose(o[:, 0], torch.ones(2))
        assert torch.allclose(o[:, 1:], torch.zeros(2, 64))

    def test_minkowski_inner_product(self, manifold):
        """Minkowski inner product: <o, o>_L = -1 for origin."""
        o = manifold.origin(1)
        inner = manifold.minkowski_inner(o, o)
        assert torch.allclose(inner, torch.tensor([[-1.0]]), atol=1e-6)

    def test_exp_log_inverse(self, manifold):
        """exp_x(log_x(y)) ≈ y for nearby points."""
        o = manifold.origin(4)
        # Create tangent vector at origin
        v = torch.randn(4, 65) * 0.1
        v[:, 0] = 0.0  # Tangent vectors have zero time component at origin
        # Map to manifold and back
        y = manifold.exp_map(o, v)
        v_rec = manifold.log_map(o, y)
        assert torch.allclose(v, v_rec, atol=1e-4)

    def test_distance_symmetry(self, manifold):
        """d(x, y) = d(y, x)."""
        o = manifold.origin(4)
        v = torch.randn(4, 65) * 0.1
        v[:, 0] = 0.0
        y = manifold.exp_map(o, v)
        d_xy = manifold.distance(o, y)
        d_yx = manifold.distance(y, o)
        assert torch.allclose(d_xy, d_yx, atol=1e-5)

    def test_distance_non_negative(self, manifold):
        """Geodesic distances must be non-negative."""
        o = manifold.origin(8)
        v = torch.randn(8, 65) * 0.2
        v[:, 0] = 0.0
        y = manifold.exp_map(o, v)
        d = manifold.distance(o, y)
        assert (d >= 0).all()

    def test_project_onto_manifold(self, manifold):
        """Projected points should satisfy -x_0^2 + ||x_{1:}||^2 = -1."""
        x = torch.randn(4, 65)
        x_proj = manifold.project(x)
        spatial_norm_sq = (x_proj[:, 1:] ** 2).sum(dim=-1)
        constraint = -x_proj[:, 0] ** 2 + spatial_norm_sq
        assert torch.allclose(constraint, -torch.ones(4), atol=1e-5)


class TestPoincareBall:
    """Tests for the Poincaré ball manifold."""

    @pytest.fixture
    def manifold(self):
        return PoincareBall(dim=64)

    def test_origin_at_zero(self, manifold):
        """Origin of Poincaré ball is the zero vector."""
        o = manifold.origin(2, device=torch.device("cpu"))
        assert o.shape == (2, 64)
        assert torch.allclose(o, torch.zeros(2, 64))

    def test_points_inside_ball(self, manifold):
        """Projected points must have norm < 1."""
        x = torch.randn(16, 64)
        x_proj = manifold.project(x)
        norms = x_proj.norm(dim=-1)
        assert (norms < 1.0).all()

    def test_mobius_add_identity(self, manifold):
        """x ⊕ 0 = x."""
        x = torch.randn(4, 64) * 0.3
        x = manifold.project(x)
        zero = torch.zeros_like(x)
        result = manifold.mobius_add(x, zero)
        assert torch.allclose(result, x, atol=1e-5)

    def test_distance_self_zero(self, manifold):
        """d(x, x) ≈ 0."""
        x = torch.randn(4, 64) * 0.3
        x = manifold.project(x)
        d = manifold.distance(x, x)
        assert torch.allclose(d, torch.zeros(4), atol=1e-4)

    def test_exp_log_inverse(self, manifold):
        """exp_x(log_x(y)) ≈ y."""
        x = torch.randn(4, 64) * 0.1
        x = manifold.project(x)
        y = torch.randn(4, 64) * 0.1
        y = manifold.project(y)
        v = manifold.log_map(x, y)
        y_rec = manifold.exp_map(x, v)
        assert torch.allclose(y, y_rec, atol=1e-3)

    def test_conformal_factor(self, manifold):
        """λ(0) = 2 at the origin."""
        o = manifold.origin(1)
        lam = manifold._lambda(o)
        assert torch.allclose(lam, torch.tensor([[2.0]]))


class TestProductManifold:
    """Tests for the product manifold."""

    @pytest.fixture
    def manifold(self):
        return ProductManifold(dim=32)

    def test_origin_shape(self, manifold):
        """Origin tuple should have correct shapes."""
        o_temp, o_spat, o_sem = manifold.origin(2, device=torch.device("cpu"))
        assert o_temp.shape == (2, 33)  # Lorentzian: dim + 1
        assert o_spat.shape == (2, 32)  # Poincaré ball: dim
        assert o_sem.shape == (2, 32)   # Poincaré ball: dim

    def test_distance_non_negative(self, manifold):
        """Product distance should be non-negative."""
        o = manifold.origin(4, device=torch.device("cpu"))
        weights = (
            torch.tensor([[0.33]]).expand(4, -1),
            torch.tensor([[0.33]]).expand(4, -1),
            torch.tensor([[0.34]]).expand(4, -1),
        )
        d = manifold.distance(o, o, weights)
        assert (d >= 0).all()

    def test_project_preserves_structure(self, manifold):
        """Projecting random points should produce valid manifold points."""
        temp = torch.randn(4, 33)
        spat = torch.randn(4, 32) * 0.5
        sem = torch.randn(4, 32) * 0.5
        p_temp, p_spat, p_sem = manifold.project((temp, spat, sem))
        # Lorentzian: check hyperboloid constraint
        spatial_norm_sq = (p_temp[:, 1:] ** 2).sum(dim=-1)
        constraint = -p_temp[:, 0] ** 2 + spatial_norm_sq
        assert torch.allclose(constraint, -torch.ones(4), atol=1e-5)
        # Poincaré: check inside ball
        assert (p_spat.norm(dim=-1) < 1.0).all()
        assert (p_sem.norm(dim=-1) < 1.0).all()
