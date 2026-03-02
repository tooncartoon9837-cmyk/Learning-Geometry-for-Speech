"""
Riemannian Manifold Implementations for GeoMix.

This module implements the three component manifolds that form the
Riemannian product manifold used in GeoMix:
  1. LorentzianManifold — for temporal causality in audio
  2. PoincareBall — for hierarchical spatial/semantic structure
  3. ProductManifold — the weighted product of all three
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MIN_NORM = 1e-15
BALL_EPS = 1e-5


# ===================================================================
# Lorentzian (Hyperboloid) Manifold
# ===================================================================

class LorentzianManifold(nn.Module):
    """
    Lorentzian manifold L^d embedded in R^{d+1} with the Minkowski
    inner product (Eq. 7):

        g_temp(u, w) = -u_0 w_0 + sum_{i=1}^{d-1} u_i w_i

    Points satisfy  -x_0^2 + ||x_{1:}||^2 = -1  (upper sheet).
    """

    def __init__(self, dim: int, curvature: float = 1.0):
        super().__init__()
        self.dim = dim
        self.register_buffer("c", torch.tensor(curvature))

    # ---- core operations --------------------------------------------------

    @staticmethod
    def minkowski_inner(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Minkowski inner product  <u, v>_L = -u_0 v_0 + u_{1:} . v_{1:}."""
        return -u[..., 0:1] * v[..., 0:1] + (u[..., 1:] * v[..., 1:]).sum(dim=-1, keepdim=True)

    @staticmethod
    def minkowski_norm(u: torch.Tensor) -> torch.Tensor:
        """Minkowski norm: sqrt(|<u, u>_L|)."""
        inner = LorentzianManifold.minkowski_inner(u, u)
        return torch.sqrt(torch.clamp(inner.abs(), min=MIN_NORM))

    # ---- geodesic distance ------------------------------------------------

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Geodesic distance on the hyperboloid:
            d(x, y) = (1/sqrt(c)) * arccosh(-<x, y>_L)
        """
        inner = -self.minkowski_inner(x, y).squeeze(-1)
        inner = torch.clamp(inner, min=1.0 + MIN_NORM)
        return torch.acosh(inner) / torch.sqrt(self.c)

    # ---- exponential map --------------------------------------------------

    def exp_map(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Exponential map at x in direction v (tangent vector):
            exp_x(v) = cosh(||v||_L) x + sinh(||v||_L) v / ||v||_L
        """
        v_norm = self.minkowski_norm(v).clamp(min=MIN_NORM)
        return torch.cosh(v_norm) * x + torch.sinh(v_norm) * v / v_norm

    # ---- logarithmic map --------------------------------------------------

    def log_map(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Logarithmic map: log_x(y) — inverse of exp_map.
        Returns a tangent vector at x pointing towards y.
        """
        inner = self.minkowski_inner(x, y).clamp(max=-1.0 - MIN_NORM)
        theta = torch.acosh(-inner).clamp(min=MIN_NORM)
        direction = y + inner * x
        dir_norm = self.minkowski_norm(direction).clamp(min=MIN_NORM)
        return theta * direction / dir_norm

    # ---- projection onto manifold -----------------------------------------

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Project a point onto the hyperboloid: x_0 = sqrt(1 + ||x_{1:}||^2)."""
        spatial = x[..., 1:]
        time = torch.sqrt(1.0 + (spatial ** 2).sum(dim=-1, keepdim=True).clamp(min=MIN_NORM))
        return torch.cat([time, spatial], dim=-1)

    # ---- origin -----------------------------------------------------------

    def origin(self, *shape: int, device: torch.device = None) -> torch.Tensor:
        """Return the origin on the hyperboloid: (1, 0, 0, ..., 0)."""
        o = torch.zeros(*shape, self.dim + 1, device=device)
        o[..., 0] = 1.0
        return o


# ===================================================================
# Poincaré Ball Manifold
# ===================================================================

class PoincareBall(nn.Module):
    """
    Poincaré ball model B^d = {x in R^d : ||x|| < 1} with the
    conformal metric (Eqs. 8–9):

        g_spat(x) = lambda(x)^2 I,   lambda(x) = 2 / (1 - ||x||^2)
    """

    def __init__(self, dim: int, curvature: float = 1.0):
        super().__init__()
        self.dim = dim
        self.register_buffer("c", torch.tensor(curvature))

    # ---- helpers ----------------------------------------------------------

    @staticmethod
    def _lambda(x: torch.Tensor) -> torch.Tensor:
        """Conformal factor lambda(x) = 2 / (1 - ||x||^2)."""
        norm_sq = (x ** 2).sum(dim=-1, keepdim=True).clamp(max=1.0 - BALL_EPS)
        return 2.0 / (1.0 - norm_sq)

    @staticmethod
    def _project_to_ball(x: torch.Tensor, eps: float = BALL_EPS) -> torch.Tensor:
        """Project x so that ||x|| < 1 - eps."""
        norm = x.norm(dim=-1, keepdim=True).clamp(min=MIN_NORM)
        max_norm = 1.0 - eps
        cond = norm > max_norm
        return torch.where(cond, x / norm * max_norm, x)

    # ---- Möbius addition --------------------------------------------------

    def mobius_add(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Möbius addition in the Poincaré ball:
            x ⊕ y = ((1 + 2c<x,y> + c||y||²) x + (1 - c||x||²) y)
                     / (1 + 2c<x,y> + c²||x||²||y||²)
        """
        c = self.c
        x_sq = (x ** 2).sum(dim=-1, keepdim=True)
        y_sq = (y ** 2).sum(dim=-1, keepdim=True)
        xy = (x * y).sum(dim=-1, keepdim=True)

        num = (1 + 2 * c * xy + c * y_sq) * x + (1 - c * x_sq) * y
        den = 1 + 2 * c * xy + c ** 2 * x_sq * y_sq
        return self._project_to_ball(num / den.clamp(min=MIN_NORM))

    # ---- geodesic distance ------------------------------------------------

    def distance(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Geodesic distance on the Poincaré ball:
            d(x, y) = (2/sqrt(c)) * arctanh(sqrt(c) * ||(-x) ⊕ y||)
        """
        diff = self.mobius_add(-x, y)
        diff_norm = diff.norm(dim=-1).clamp(min=MIN_NORM, max=1.0 - BALL_EPS)
        sqrt_c = torch.sqrt(self.c)
        return (2.0 / sqrt_c) * torch.atanh(sqrt_c * diff_norm)

    # ---- exponential map --------------------------------------------------

    def exp_map(self, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """
        Exponential map at x in direction v:
            exp_x(v) = x ⊕ tanh(sqrt(c) λ_x ||v|| / 2) * v / (sqrt(c) ||v||)
        """
        sqrt_c = torch.sqrt(self.c)
        v_norm = v.norm(dim=-1, keepdim=True).clamp(min=MIN_NORM)
        lam = self._lambda(x)
        second = torch.tanh(sqrt_c * lam * v_norm / 2.0) * v / (sqrt_c * v_norm)
        return self._project_to_ball(self.mobius_add(x, second))

    # ---- logarithmic map --------------------------------------------------

    def log_map(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Logarithmic map: log_x(y) — inverse of exp_map.
        """
        sqrt_c = torch.sqrt(self.c)
        diff = self.mobius_add(-x, y)
        diff_norm = diff.norm(dim=-1, keepdim=True).clamp(min=MIN_NORM, max=1.0 - BALL_EPS)
        lam = self._lambda(x)
        return (2.0 / (sqrt_c * lam)) * torch.atanh(sqrt_c * diff_norm) * diff / diff_norm

    # ---- projection -------------------------------------------------------

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Project point into the open ball."""
        return self._project_to_ball(x)

    # ---- origin -----------------------------------------------------------

    def origin(self, *shape: int, device: torch.device = None) -> torch.Tensor:
        """Origin of the Poincaré ball (zero vector)."""
        return torch.zeros(*shape, self.dim, device=device)


# ===================================================================
# Dynamic Riemannian Product Manifold
# ===================================================================

class ProductManifold(nn.Module):
    """
    Product manifold M = M_temp × M_spat × M_sem  (Eq. 10)
    with input-conditioned metric (Eq. 11):

        g_M = α(x) g_temp + β(x) g_spat + γ(x) g_sem

    where α + β + γ = 1  (Eq. 12).
    """

    def __init__(self, dim: int, curvature: float = 1.0):
        super().__init__()
        self.dim = dim

        # Component manifolds
        self.temporal = LorentzianManifold(dim=dim, curvature=curvature)
        self.spatial = PoincareBall(dim=dim, curvature=curvature)
        self.semantic = PoincareBall(dim=dim, curvature=curvature)

    def distance(
        self,
        z_i: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        z_j: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        weights: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """
        Weighted geodesic distance on the product manifold (Eq. 17):
            d²_M = α d²_temp + β d²_spat + γ d²_sem
        """
        alpha, beta, gamma = weights
        d_temp = self.temporal.distance(z_i[0], z_j[0])
        d_spat = self.spatial.distance(z_i[1], z_j[1])
        d_sem = self.semantic.distance(z_i[2], z_j[2])
        return torch.sqrt(
            alpha * d_temp ** 2 + beta * d_spat ** 2 + gamma * d_sem ** 2 + MIN_NORM
        )

    def exp_map(
        self,
        base: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        tangent: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply exponential map component-wise."""
        return (
            self.temporal.exp_map(base[0], tangent[0]),
            self.spatial.exp_map(base[1], tangent[1]),
            self.semantic.exp_map(base[2], tangent[2]),
        )

    def log_map(
        self,
        base: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        point: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply logarithmic map component-wise."""
        return (
            self.temporal.log_map(base[0], point[0]),
            self.spatial.log_map(base[1], point[1]),
            self.semantic.log_map(base[2], point[2]),
        )

    def project(
        self, point: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project each component onto its respective manifold."""
        return (
            self.temporal.project(point[0]),
            self.spatial.project(point[1]),
            self.semantic.project(point[2]),
        )

    def origin(
        self, *shape: int, device: torch.device = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the origin on each component manifold."""
        return (
            self.temporal.origin(*shape, device=device),
            self.spatial.origin(*shape, device=device),
            self.semantic.origin(*shape, device=device),
        )
