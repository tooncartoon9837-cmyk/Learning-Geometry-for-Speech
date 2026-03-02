<p align="center">
  <h1 align="center">GeoMix</h1>
  <p align="center">
    <strong>Learning Geometry for Speech: Dynamic Manifolds Enable Robust and Zero-Shot Audio-Visual Recognition</strong>
  </p>
  <p align="center">
    <em>Anonymous submission to Interspeech 2026</em>
  </p>
  <p align="center">
    <a href="#overview">Overview</a> •
    <a href="#key-results">Key Results</a> •
    <a href="#installation">Installation</a> •
    <a href="#usage">Usage</a> •
    <a href="#architecture">Architecture</a> •
    <a href="#citation">Citation</a>
  </p>
</p>

---

## Overview

Current Audio-Visual Speech Recognition (AVSR) systems project multimodal data into flat Euclidean spaces, ignoring the intrinsic temporal and spatial structures of speech. This leads to brittle fusion and poor performance under noise or missing modalities.

**GeoMix** is a geometry-aware framework that unifies audio, visual, and textual representations within a learnable **Riemannian product manifold**. Unlike standard models, GeoMix:

- **Adapts dynamically** via input-conditioned curvature to adjust to noise and occlusions
- **Refines interaction** by replacing dot-product attention with **geodesic attention**, performing distance-based weighting in curved space
- **Enables generation** by introducing **manifold diffusion** to synthesize missing modalities via geodesic paths

> Tested on LRS3, GeoMix achieves **1.08% WER** (Llama 3.1–8B) and reduces WER by **20% at −5 dB SNR** compared to baselines.

## Key Results

### Main Results on LRS3 (Table 2)

| Method | LLM Size | Audio Enc. | ASR ↓ | VSR ↓ | AVSR ↓ |
|:-------|:---------|:-----------|:-----:|:-----:|:------:|
| Llama-AVSR | 3.2-1B | Whisper-Base | 3.81 | 55.61 | 3.46 |
| Llama-SMoP DEDR | 3.2-1B | Whisper-Base | 3.31 | 47.69 | 3.14 |
| **GeoMix (Ours)** | **3.2-1B** | **Whisper-Base** | **3.42** | **45.12** | **3.21** |
| Llama-SMoP DEDR | 3.2-3B | Whisper-Base | 2.29 | 39.71 | 2.14 |
| **GeoMix (Ours)** | **3.2-3B** | **Whisper-Base** | **2.35** | **37.28** | **2.19** |
| Llama-SMoP DEDR | 3.1-8B | Whisper-Med | 0.96 | 41.52 | 1.14 |
| **GeoMix (Ours)** | **3.1-8B** | **Whisper-Med** | **1.02** | **36.84** | **1.08** |

> WER (%) — lower is better. GeoMix achieves **11.3% relative VSR improvement** and **5.3% relative AVSR improvement** over the best baseline.

### Noise Robustness (Table 3)

| Method | Modality | 7.5 dB | 5.0 dB | 2.5 dB | 0.0 dB | −2.5 dB | −5.0 dB |
|:-------|:---------|:------:|:------:|:------:|:------:|:-------:|:-------:|
| Llama-SMoP DEDR | A-V | 4.5 | 6.1 | 8.9 | 9.5 | 15.8 | 22.9 |
| **GeoMix (Ours)** | **A-V** | **4.2** | **5.7** | **8.3** | **8.9** | **14.2** | **18.4** |

> At −5 dB SNR, GeoMix achieves **19.7% relative improvement** over the strongest baseline.

### Cross-Dataset Generalization (Table 6)

| Dataset | Domain | Llama-AVSR | Llama-SMoP | **GeoMix** | Δ vs SMoP |
|:--------|:-------|:----------:|:----------:|:----------:|:---------:|
| LRS3 | TED talks | 2.66 | 2.14 | **2.19** | +0.05 |
| LRS2 | BBC broadcasts | 3.84 | 3.21 | **2.98** | −0.23 |
| VoxCeleb2 | YouTube clips | 5.67 | 4.92 | **4.58** | −0.34 |
| MISP-Meeting | Real meetings | 12.3 | 10.8 | **9.7** | −1.1 |

### Zero-Shot Cross-Modal Generation (Table 4)

| Task | Metric | GeoMix |
|:-----|:-------|:------:|
| Audio → Vision | FID ↓ | 15.2 |
| Audio → Vision | Cosine Similarity ↑ | 0.782 |
| Audio → Vision | MOS ↑ | 3.84 |
| Vision → Audio | Mel-Spec Distance ↓ | 0.124 |
| Vision → Audio | PESQ ↑ | 3.62 |

## Architecture

GeoMix operates in three zones:

```
 Zone 1: Euclidean Input        Zone 2: Riemannian Manifold       Zone 3: Decoding
┌─────────────────────┐   ┌───────────────────────────────┐   ┌──────────────────┐
│ Whisper (frozen)     │──▶│ Curvature Prediction [α,β,γ]  │   │                  │
│ AV-HuBERT (frozen)  │──▶│ Product Manifold Projection    │──▶│ Llama 3.1 (LoRA) │
│ LLM Embed (frozen)  │──▶│ Geodesic Cross-Attention       │   │                  │
│                     │   │ Manifold Diffusion (optional)  │   │                  │
└─────────────────────┘   └───────────────────────────────┘   └──────────────────┘
```

### Component Manifolds

| Component | Geometry | Purpose |
|:----------|:---------|:--------|
| **M<sub>temp</sub>** | Lorentzian L<sup>d</sup> | Temporal causality for audio |
| **M<sub>spat</sub>** | Poincaré Ball B<sup>d</sup> | Hierarchical spatial structure for video |
| **M<sub>sem</sub>** | Poincaré Ball B<sup>d</sup> | Compositional semantics for text |

The product manifold **M = M<sub>temp</sub> × M<sub>spat</sub> × M<sub>sem</sub>** has a dynamic metric weighted by input-conditioned parameters (α, β, γ), enabling adaptive geometry.

### Training Objective

```
L = L_LLM + λ_geo · L_curv + λ_diff · L_diff + λ_cons · L_cons
```

## Installation

### Prerequisites

- Python ≥ 3.9
- PyTorch ≥ 2.1.0
- CUDA 12.1+ (for GPU training)

### Setup

```bash
# Clone the repository
git clone https://github.com/anonymous/geomix.git
cd geomix

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Docker

```bash
docker build -t geomix:latest .
docker run --gpus all -v $(pwd)/data:/workspace/geomix/data geomix:latest
```

## Usage

### Data Preparation

1. Download the [LRS3 dataset](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/lrs3.html)
2. Place data following the expected structure:
```
data/lrs3/
├── pretrain/
│   ├── <id>.mp4
│   └── <id>.txt
├── trainval/
└── test/
```

### Training

```bash
# Base model (Whisper-Base + Llama 3.2-1B)
python train.py --config src/config/base.yaml

# Large model (Whisper-Medium + Llama 3.1-8B)
python train.py --config src/config/large.yaml

# Resume from checkpoint
python train.py --config src/config/base.yaml --resume checkpoints/step_50000.pt
```

### Evaluation

```bash
# Standard evaluation (ASR, VSR, AVSR)
python evaluate.py --config src/config/base.yaml --checkpoint checkpoints/final.pt

# With noise robustness analysis
python evaluate.py --config src/config/base.yaml --checkpoint checkpoints/final.pt --noise-eval
```

### Inference

```bash
# Audio-visual inference
python inference.py --config src/config/base.yaml --checkpoint checkpoints/final.pt \
    --audio sample.wav --video sample.mp4

# Audio-only with zero-shot video generation
python inference.py --config src/config/base.yaml --checkpoint checkpoints/final.pt \
    --audio sample.wav --generate-video
```

## Project Structure

```
GeoMix/
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
│
├── src/
│   ├── main.py                        # CLI entry point
│   ├── models/
│   │   ├── geomix.py                  # Full GeoMix model
│   │   ├── manifolds.py               # Lorentzian, Poincaré Ball, Product Manifold
│   │   ├── curvature.py               # Input-conditioned curvature prediction
│   │   ├── geodesic_attention.py      # Geodesic cross-attention mechanism
│   │   ├── manifold_diffusion.py      # Manifold diffusion for zero-shot generation
│   │   ├── encoders.py                # Whisper, AV-HuBERT, LLM embedding wrappers
│   │   ├── projections.py             # Modality & manifold projections
│   │   └── losses.py                  # Combined training objectives
│   ├── utils/
│   │   └── metrics.py                 # WER, FID, PESQ, cosine similarity
│   └── config/
│       ├── base.yaml                  # Whisper-Base + Llama 3.2-1B
│       └── large.yaml                 # Whisper-Medium + Llama 3.1-8B
│
├── data/
│   ├── lrs3_dataset.py                # LRS3 data loader
│   └── noise_augmentation.py          # Babble noise injection (NOISEX)
│
├── tests/
│   ├── test_manifolds.py              # Manifold geometry tests
│   └── test_model.py                  # Model component tests
│
├── docs/
│   └── architecture.md                # Detailed architecture documentation
│
├── notebooks/                          # Exploratory analysis notebooks
├── results/                            # Experimental outputs
│
├── train.py                           # Training script
├── evaluate.py                        # Evaluation script
├── inference.py                       # Inference script
│
├── Dockerfile
├── Makefile
└── .github/workflows/ci.yml          # CI pipeline
```

## Computational Efficiency

| Method | Params (M) | FLOPs (G) | Latency (ms) | Memory (GB) |
|:-------|:----------:|:---------:|:------------:|:-----------:|
| Llama-AVSR | 3,214 | 142.3 | 87.2 | 12.4 |
| Llama-SMoP DEDR | 3,228 | 143.8 | 89.1 | 12.6 |
| **GeoMix** | **3,241** | **148.5** | **92.7** | **12.9** |
| GeoMix (w/o diffusion) | 3,226 | 145.2 | 88.4 | 12.5 |

> GeoMix adds only **6.3% latency** and **4.2% FLOPs** over Llama-AVSR — a negligible cost for the added robustness and generative capabilities.

## Ablation Studies

### Dynamic vs. Fixed Curvature (Table 8)

| Configuration | LRS3 (Clean) | LRS3 (0dB) | MISP | Average |
|:--------------|:------------:|:----------:|:----:|:-------:|
| Fixed α=0.33, β=0.33, γ=0.34 | 2.47 | 10.2 | 11.4 | 8.02 |
| Fixed α=0.6, β=0.25, γ=0.15 | 2.31 | 9.4 | 10.2 | 7.31 |
| **Dynamic (Ours)** | **2.19** | **8.9** | **9.7** | **6.93** |

### Geodesic vs. Standard Attention (Table 9)

| Attention Type | ASR | VSR | AVSR |
|:---------------|:---:|:---:|:----:|
| Standard (QK<sup>T</sup>) | 2.56 | 39.84 | 2.40 |
| Euclidean L2 distance | 2.48 | 38.92 | 2.34 |
| Geodesic (tangent approx.) | 2.41 | 38.14 | 2.26 |
| **Geodesic (full, ours)** | **2.35** | **37.28** | **2.19** |

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Citation

```bibtex
@inproceedings{geomix2026,
  title={Learning Geometry for Speech: Dynamic Manifolds Enable Robust and Zero-Shot Audio-Visual Recognition},
  author={Anonymous},
  booktitle={Interspeech},
  year={2026}
}
```

## Acknowledgements

This work builds upon several foundational contributions to multimodal learning and geometric deep learning. We acknowledge the developers of [Whisper](https://github.com/openai/whisper), [AV-HuBERT](https://github.com/facebookresearch/av_hubert), [Llama](https://github.com/meta-llama/llama), and [Geoopt](https://github.com/geoopt/geoopt).
