# GeoMix Architecture

## System Overview

GeoMix is a three-zone architecture for geometry-aware Audio-Visual Speech Recognition (AVSR).

```
┌───────────────────────────────────────────────────────────────┐
│                    Zone 1: Euclidean Input                     │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐                 │
│  │  Whisper  │   │ AV-HuBERT│   │ LLM Embed│                 │
│  │ (frozen)  │   │ (frozen) │   │ (frozen) │                 │
│  └────┬─────┘   └────┬─────┘   └────┬─────┘                 │
│       │              │              │                         │
│  ┌────▼─────┐   ┌────▼─────┐   ┌────▼─────┐                 │
│  │  W_A     │   │  W_V     │   │  W_T     │  Linear Proj.   │
│  │ d_A → d  │   │ d_V → d  │   │ d_T → d  │                 │
│  └────┬─────┘   └────┬─────┘   └────┬─────┘                 │
└───────┼──────────────┼──────────────┼────────────────────────┘
        │              │              │
┌───────▼──────────────▼──────────────▼────────────────────────┐
│                Zone 2: Riemannian Manifold                    │
│                                                               │
│  ┌─────────────────────────────────────────┐                 │
│  │     Curvature Prediction Network        │                 │
│  │     h = Concat(Pool(X̃_A,V,T))          │                 │
│  │     [α, β, γ] = Softmax(MLP(h))        │                 │
│  └──────────────┬──────────────────────────┘                 │
│                 │                                             │
│  ┌──────────────▼──────────────────────────┐                 │
│  │     Product Manifold Projection          │                 │
│  │     M = M_temp × M_spat × M_sem         │                 │
│  │     Z[i] = exp_p(U · X̃[i])             │                 │
│  └──────────────┬──────────────────────────┘                 │
│                 │                                             │
│  ┌──────────────▼──────────────────────────┐                 │
│  │     Geodesic Cross-Attention             │                 │
│  │     Attn(i,j) = softmax(-d_M(z_i,z_j)) │                 │
│  └──────────────┬──────────────────────────┘                 │
│                 │                                             │
│  ┌──────────────▼──────────────────────────┐                 │
│  │     Manifold Diffusion (optional)        │                 │
│  │     Zero-shot cross-modal generation     │                 │
│  └──────────────┬──────────────────────────┘                 │
└─────────────────┼────────────────────────────────────────────┘
                  │
┌─────────────────▼────────────────────────────────────────────┐
│                Zone 3: Euclidean Decoding                      │
│  ┌──────────────────────────────────────────┐                │
│  │     H = log_p(Z) → W_LLM → LLM input    │                │
│  └──────────────┬───────────────────────────┘                │
│  ┌──────────────▼───────────────────────────┐                │
│  │     Llama 3.1 Decoder (LoRA fine-tuned)  │                │
│  │     p(Y|Z) = Π p(y_l | y_{<l}, Z)       │                │
│  └──────────────────────────────────────────┘                │
└──────────────────────────────────────────────────────────────┘
```

## Component Manifolds

| Manifold | Geometry | Modality | Purpose |
|----------|----------|----------|---------|
| M_temp | Lorentzian L^d | Audio | Temporal causality |
| M_spat | Poincaré Ball B^d | Video | Spatial hierarchy |
| M_sem | Poincaré Ball B^d | Text | Semantic compositionality |

## Training Objective

```
L = L_LLM + λ_geo · L_curv + λ_diff · L_diff + λ_cons · L_cons
```

| Term | Description | Default λ |
|------|-------------|-----------|
| L_LLM | Cross-entropy for autoregressive decoding | 1.0 |
| L_curv | Curvature regularization ‖α‖² + ‖β‖² + ‖γ‖² | 0.01 |
| L_diff | Score matching for manifold diffusion | 0.1 |
| L_cons | Triangle-inequality consistency | 0.001 |
