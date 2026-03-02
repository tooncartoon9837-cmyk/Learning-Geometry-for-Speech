"""
GeoMix: Full Model Architecture.

Integrates all components into the three-zone GeoMix pipeline:
  Zone 1 (Euclidean Input):  Frozen encoders → modality projections
  Zone 2 (Riemannian):       Manifold projection → geodesic attention → diffusion
  Zone 3 (Euclidean Decode): Tangent-space mapping → LLM decoder
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

from src.models.encoders import AudioEncoder, VideoEncoder, TextEncoder
from src.models.projections import ModalityProjection, ManifoldProjection
from src.models.curvature import CurvaturePredictionNetwork
from src.models.geodesic_attention import GeodesicCrossAttention
from src.models.manifold_diffusion import ManifoldDiffusion
from src.models.losses import GeoMixLoss


class GeoMix(nn.Module):
    """
    GeoMix: Geometry-Aware AVSR Framework (Section 3).

    A three-zone architecture that:
      1. Extracts features with frozen encoders (Whisper, AV-HuBERT, LLM embed)
      2. Fuses them on a dynamic Riemannian product manifold via geodesic attention
      3. Decodes via a fine-tuned LLM with LoRA

    Args:
        config: Dictionary containing model configuration. Expected keys:
            - audio_encoder: str (Whisper model name)
            - video_encoder_path: Optional[str] (path to AV-HuBERT checkpoint)
            - llm_name: str (LLM model name)
            - common_dim: int (d = 1024)
            - manifold_dim: int (dimension per component manifold)
            - num_heads: int (number of geodesic attention heads)
            - num_attention_layers: int (number of geodesic attention layers)
            - enable_diffusion: bool (whether to enable manifold diffusion)
            - diffusion_steps: int (number of diffusion steps)
            - ddim_steps: int (DDIM sampling steps)
            - lora_rank: int (LoRA rank for LLM fine-tuning)
    """

    def __init__(self, config: Dict):
        super().__init__()
        self.config = config

        common_dim = config.get("common_dim", 1024)
        manifold_dim = config.get("manifold_dim", 128)
        num_heads = config.get("num_heads", 8)
        num_attn_layers = config.get("num_attention_layers", 4)
        enable_diffusion = config.get("enable_diffusion", True)

        # ====== Zone 1: Euclidean Input (Frozen Encoders) ======
        self.audio_encoder = AudioEncoder(
            model_name=config.get("audio_encoder", "openai/whisper-base"),
            freeze=True,
        )
        self.video_encoder = VideoEncoder(
            model_path=config.get("video_encoder_path", None),
            output_dim=768,
            freeze=True,
        )
        self.text_encoder = TextEncoder(
            model_name=config.get("llm_name", "meta-llama/Llama-3.2-1B"),
            freeze=True,
        )

        # Dimensional alignment (Eq. 6)
        self.modality_projection = ModalityProjection(
            audio_dim=self.audio_encoder.output_dim,
            video_dim=self.video_encoder.output_dim,
            text_dim=self.text_encoder.output_dim,
            common_dim=common_dim,
        )

        # ====== Zone 2: Riemannian Manifold ======

        # Curvature prediction network (Section 3.3.3)
        self.curvature_net = CurvaturePredictionNetwork(
            input_dim=common_dim,
            hidden_dim=config.get("curvature_hidden_dim", 512),
        )

        # Manifold projection (Section 3.4)
        self.manifold_projection = ManifoldProjection(
            dim=common_dim,
            manifold_dim=manifold_dim,
        )

        # Geodesic cross-attention layers (Section 3.5)
        self.geodesic_attention_layers = nn.ModuleList([
            GeodesicCrossAttention(
                dim=common_dim,
                num_heads=num_heads,
                manifold_dim=manifold_dim,
                dropout=config.get("attention_dropout", 0.1),
            )
            for _ in range(num_attn_layers)
        ])

        # Manifold diffusion (Section 3.6) — optional
        self.enable_diffusion = enable_diffusion
        if enable_diffusion:
            self.diffusion = ManifoldDiffusion(
                dim=common_dim,
                num_steps=config.get("diffusion_steps", 1000),
                num_ddim_steps=config.get("ddim_steps", 50),
            )

        # ====== Zone 3: Euclidean Decoding ======

        # LLM decoder with LoRA
        self.llm_decoder = self._build_llm_decoder(config)
        self.llm_proj = nn.Linear(common_dim, self._get_llm_hidden_dim(config))

        # Loss function
        self.criterion = GeoMixLoss(
            lambda_geo=config.get("lambda_geo", 0.01),
            lambda_diff=config.get("lambda_diff", 0.1),
            lambda_cons=config.get("lambda_cons", 0.001),
        )

    def _get_llm_hidden_dim(self, config: Dict) -> int:
        """Get the hidden dimension of the LLM."""
        llm_name = config.get("llm_name", "meta-llama/Llama-3.2-1B")
        if "8B" in llm_name or "8b" in llm_name:
            return 4096
        elif "3B" in llm_name or "3b" in llm_name:
            return 3072
        return 2048  # 1B default

    def _build_llm_decoder(self, config: Dict) -> nn.Module:
        """Build the LLM decoder with optional LoRA fine-tuning."""
        llm_name = config.get("llm_name", "meta-llama/Llama-3.2-1B")
        lora_rank = config.get("lora_rank", 16)

        try:
            from transformers import AutoModelForCausalLM
            from peft import LoraConfig, get_peft_model

            model = AutoModelForCausalLM.from_pretrained(
                llm_name,
                torch_dtype=torch.float16,
                use_cache=False,
            )

            # Apply LoRA
            lora_config = LoraConfig(
                r=lora_rank,
                lora_alpha=lora_rank * 2,
                target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, lora_config)
            return model

        except (ImportError, OSError):
            # Fallback: lightweight transformer decoder
            hidden_dim = self._get_llm_hidden_dim(config)
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=8,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1,
                batch_first=True,
            )
            return nn.TransformerDecoder(decoder_layer, num_layers=6)

    def _fuse_modalities(
        self,
        audio_proj: torch.Tensor,
        video_proj: torch.Tensor,
        text_proj: torch.Tensor,
        curvature_weights: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """
        Fuse modalities via manifold projection and geodesic attention.

        Args:
            audio_proj: (B, T_A, d) projected audio features.
            video_proj: (B, T_V, d) projected video features.
            text_proj:  (B, T_T, d) projected text features.
            curvature_weights: (alpha, beta, gamma) curvature weights.

        Returns:
            fused: (B, T_total, d) fused features in Euclidean space.
        """
        # Concatenate all modality features as query
        all_features = torch.cat([audio_proj, video_proj, text_proj], dim=1)

        # Apply geodesic cross-attention layers
        fused = all_features
        for attn_layer in self.geodesic_attention_layers:
            fused = attn_layer(
                query=fused,
                key=all_features,
                value=all_features,
                curvature_weights=curvature_weights,
            )

        return fused

    def forward(
        self,
        audio_input: torch.Tensor,
        video_input: torch.Tensor,
        text_input_ids: torch.Tensor,
        target_ids: Optional[torch.Tensor] = None,
        generate_missing: Optional[str] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Full GeoMix forward pass.

        Args:
            audio_input:    (B, n_mels, T) audio spectrogram.
            video_input:    (B, T, C, H, W) video frames.
            text_input_ids: (B, T_T) prompt token IDs.
            target_ids:     (B, L) target token IDs (for training).
            generate_missing: Optional "audio" or "video" — generate
                             missing modality via manifold diffusion.

        Returns:
            Dictionary with "logits", "loss" (if targets given),
            curvature weights, and optionally generated features.
        """
        outputs = {}

        # ---- Zone 1: Feature Extraction ----
        audio_features = self.audio_encoder(audio_input)
        video_features = self.video_encoder(video_input)
        text_features = self.text_encoder(text_input_ids)

        # Dimensional alignment (Eq. 6)
        audio_proj, video_proj, text_proj = self.modality_projection(
            audio_features, video_features, text_features
        )

        # ---- Zone 2: Riemannian Manifold ----

        # Predict curvature weights (Eq. 14)
        alpha, beta, gamma = self.curvature_net(audio_proj, video_proj, text_proj)
        outputs["alpha"] = alpha
        outputs["beta"] = beta
        outputs["gamma"] = gamma

        # Zero-shot generation of missing modality (Section 3.6)
        diffusion_loss = None
        if self.enable_diffusion:
            if generate_missing == "video":
                generated_video = self.diffusion.reverse_diffusion(
                    condition=audio_proj,
                    num_tokens=video_proj.shape[1],
                )
                video_proj = generated_video
                outputs["generated_video"] = generated_video
            elif generate_missing == "audio":
                generated_audio = self.diffusion.reverse_diffusion(
                    condition=video_proj,
                    num_tokens=audio_proj.shape[1],
                )
                audio_proj = generated_audio
                outputs["generated_audio"] = generated_audio

            # Diffusion training loss
            if target_ids is not None and generate_missing is None:
                diffusion_loss = self.diffusion.compute_loss(
                    z_0=video_proj, condition=audio_proj
                )

        # Geodesic cross-attention fusion (Section 3.5)
        fused = self._fuse_modalities(
            audio_proj, video_proj, text_proj,
            curvature_weights=(alpha, beta, gamma),
        )

        # ---- Zone 3: Euclidean Decoding ----

        # Project to LLM dimension
        llm_input = self.llm_proj(fused)

        # LLM decoding
        try:
            if hasattr(self.llm_decoder, "generate"):
                # Using HuggingFace model
                llm_output = self.llm_decoder(
                    inputs_embeds=llm_input,
                    labels=target_ids,
                )
                outputs["logits"] = llm_output.logits
                if target_ids is not None:
                    outputs["llm_loss"] = llm_output.loss
            else:
                # Fallback transformer decoder
                logits = self.llm_decoder(llm_input, llm_input)
                outputs["logits"] = logits
        except Exception:
            outputs["logits"] = llm_input

        # Compute combined loss (Eq. 25)
        if target_ids is not None and "logits" in outputs:
            loss_dict = self.criterion(
                logits=outputs["logits"],
                targets=target_ids,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                diffusion_loss=diffusion_loss,
            )
            outputs["loss"] = loss_dict["total"]
            outputs["loss_components"] = loss_dict

        return outputs

    @torch.no_grad()
    def generate(
        self,
        audio_input: torch.Tensor,
        video_input: torch.Tensor,
        text_input_ids: torch.Tensor,
        max_length: int = 256,
        generate_missing: Optional[str] = None,
        **generate_kwargs,
    ) -> torch.Tensor:
        """
        Generate transcription tokens autoregressively.

        Args:
            audio_input:    (B, n_mels, T) audio spectrogram.
            video_input:    (B, T, C, H, W) video frames.
            text_input_ids: (B, T_T) prompt token IDs.
            max_length:     Maximum number of tokens to generate.
            generate_missing: Optional modality to generate.

        Returns:
            generated_ids: (B, L) generated token IDs.
        """
        self.eval()

        # Extract and project features
        audio_features = self.audio_encoder(audio_input)
        video_features = self.video_encoder(video_input)
        text_features = self.text_encoder(text_input_ids)

        audio_proj, video_proj, text_proj = self.modality_projection(
            audio_features, video_features, text_features
        )

        # Predict curvature
        alpha, beta, gamma = self.curvature_net(audio_proj, video_proj, text_proj)

        # Handle missing modality
        if self.enable_diffusion and generate_missing == "video":
            video_proj = self.diffusion.reverse_diffusion(
                condition=audio_proj, num_tokens=video_proj.shape[1]
            )
        elif self.enable_diffusion and generate_missing == "audio":
            audio_proj = self.diffusion.reverse_diffusion(
                condition=video_proj, num_tokens=audio_proj.shape[1]
            )

        # Geodesic fusion
        fused = self._fuse_modalities(
            audio_proj, video_proj, text_proj, (alpha, beta, gamma)
        )

        # Project to LLM space
        llm_input = self.llm_proj(fused)

        # Generate with LLM
        if hasattr(self.llm_decoder, "generate"):
            generated_ids = self.llm_decoder.generate(
                inputs_embeds=llm_input,
                max_length=max_length,
                **generate_kwargs,
            )
            return generated_ids
        else:
            # Fallback: return fused features
            return llm_input
