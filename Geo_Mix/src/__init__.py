"""
GeoMix: Geometry-Aware Audio-Visual Speech Recognition
via Dynamic Riemannian Manifolds

A framework that unifies audio, visual, and textual representations
within a learnable Riemannian product manifold for robust AVSR.
"""

from src.models.geomix import GeoMix
from src.models.manifolds import LorentzianManifold, PoincareBall, ProductManifold
from src.models.curvature import CurvaturePredictionNetwork
from src.models.geodesic_attention import GeodesicCrossAttention
from src.models.manifold_diffusion import ManifoldDiffusion
from src.models.losses import GeoMixLoss

__version__ = "1.0.0"

__all__ = [
    "GeoMix",
    "LorentzianManifold",
    "PoincareBall",
    "ProductManifold",
    "CurvaturePredictionNetwork",
    "GeodesicCrossAttention",
    "ManifoldDiffusion",
    "GeoMixLoss",
]
