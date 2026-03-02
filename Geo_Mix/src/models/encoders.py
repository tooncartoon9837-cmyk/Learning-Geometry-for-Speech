"""
Modality Encoders for GeoMix.

Wraps frozen pre-trained encoders for audio (Whisper), video (AV-HuBERT),
and text (LLM embedding layer) feature extraction (Eqs. 3–5).
"""

import torch
import torch.nn as nn
from typing import Optional


class AudioEncoder(nn.Module):
    """
    Audio encoder using a frozen OpenAI Whisper model (Eq. 3):
        X_A = f_A(a) ∈ R^{T_A × d_A}

    Supports Whisper-Base (d_A=512) and Whisper-Medium (d_A=1024).

    Args:
        model_name: Whisper model identifier (e.g., "openai/whisper-base").
        freeze: Whether to freeze encoder weights (default: True).
    """

    def __init__(
        self,
        model_name: str = "openai/whisper-base",
        freeze: bool = True,
    ):
        super().__init__()
        self.model_name = model_name

        try:
            from transformers import WhisperModel
            whisper = WhisperModel.from_pretrained(model_name)
            self.encoder = whisper.encoder
            self.output_dim = whisper.config.d_model
        except ImportError:
            # Fallback: create a placeholder for environments without transformers
            self.encoder = nn.Identity()
            self.output_dim = 512 if "base" in model_name else 1024

        if freeze:
            self._freeze()

    def _freeze(self):
        """Freeze all encoder parameters."""
        for param in self.encoder.parameters():
            param.requires_grad = False

    def forward(self, audio_input: torch.Tensor) -> torch.Tensor:
        """
        Extract audio features.

        Args:
            audio_input: (B, n_mels, T) log-Mel spectrogram or
                         preprocessed Whisper input features.

        Returns:
            features: (B, T_A, d_A) audio token embeddings.
        """
        with torch.no_grad():
            if hasattr(self.encoder, "forward"):
                outputs = self.encoder(audio_input)
                if hasattr(outputs, "last_hidden_state"):
                    return outputs.last_hidden_state
                return outputs
            return audio_input


class VideoEncoder(nn.Module):
    """
    Video encoder using a frozen AV-HuBERT model (Eq. 4):
        X_V = f_V(v) ∈ R^{T_V × d_V}

    Extracts features from lip-region video frames.

    Args:
        model_path: Path to pre-trained AV-HuBERT checkpoint.
        output_dim: Output feature dimension (default: 768).
        freeze: Whether to freeze encoder weights (default: True).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        output_dim: int = 768,
        freeze: bool = True,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.model_path = model_path

        # AV-HuBERT-style video feature extractor
        # In practice, load from fairseq checkpoint; here we define the
        # architecture for reference
        self.frontend = nn.Sequential(
            # 3D convolution for spatiotemporal feature extraction
            nn.Conv3d(1, 64, kernel_size=(5, 7, 7), stride=(1, 2, 2), padding=(2, 3, 3)),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )

        # ResNet-18 backbone for spatial features
        self.backbone = nn.Sequential(
            self._make_res_block(64, 64, stride=1),
            self._make_res_block(64, 128, stride=2),
            self._make_res_block(128, 256, stride=2),
            self._make_res_block(256, 512, stride=2),
        )

        # Temporal transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512,
            nhead=8,
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)

        # Final projection
        self.projection = nn.Linear(512, output_dim)

        if model_path is not None:
            self._load_pretrained(model_path)

        if freeze:
            self._freeze()

    def _make_res_block(self, in_ch: int, out_ch: int, stride: int) -> nn.Module:
        """Create a residual block."""
        downsample = None
        if stride != 1 or in_ch != out_ch:
            downsample = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        return ResidualBlock(in_ch, out_ch, stride, downsample)

    def _load_pretrained(self, path: str):
        """Load pre-trained AV-HuBERT weights."""
        try:
            state_dict = torch.load(path, map_location="cpu")
            self.load_state_dict(state_dict, strict=False)
        except Exception as e:
            print(f"Warning: Could not load pre-trained weights from {path}: {e}")

    def _freeze(self):
        """Freeze all encoder parameters."""
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, video_input: torch.Tensor) -> torch.Tensor:
        """
        Extract video features from lip-region frames.

        Args:
            video_input: (B, T, C, H, W) video frames (grayscale lip crops).

        Returns:
            features: (B, T_V, d_V) video token embeddings.
        """
        B, T, C, H, W = video_input.shape

        # 3D frontend expects (B, C, T, H, W)
        x = video_input.permute(0, 2, 1, 3, 4)
        if C == 3:
            # Convert to grayscale
            x = x.mean(dim=1, keepdim=True)

        x = self.frontend(x)  # (B, 64, T, H', W')

        # Process each frame through 2D backbone
        _, C_out, T_out, H_out, W_out = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(B * T_out, C_out, H_out, W_out)
        x = self.backbone(x)  # (B*T, 512, 1, 1)
        x = x.view(B, T_out, -1)  # (B, T, 512)

        # Temporal modeling
        x = self.temporal_encoder(x)  # (B, T, 512)
        x = self.projection(x)  # (B, T, d_V)

        return x


class ResidualBlock(nn.Module):
    """Standard residual block for the video encoder backbone."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class TextEncoder(nn.Module):
    """
    Text encoder using the LLM embedding layer (Eq. 5):
        X_T = f_T(p) ∈ R^{T_T × d_T}

    Args:
        model_name: LLM model identifier (e.g., "meta-llama/Llama-3.2-1B").
        freeze: Whether to freeze embedding weights (default: True).
    """

    def __init__(
        self,
        model_name: str = "meta-llama/Llama-3.2-1B",
        freeze: bool = True,
    ):
        super().__init__()
        self.model_name = model_name

        try:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(model_name)
            self.embedding = model.get_input_embeddings()
            self.output_dim = model.config.hidden_size
        except (ImportError, OSError):
            # Fallback for environments without model access
            self.output_dim = 2048 if "1B" in model_name else 4096
            self.embedding = nn.Embedding(32000, self.output_dim)

        if freeze:
            self._freeze()

    def _freeze(self):
        """Freeze embedding parameters."""
        for param in self.embedding.parameters():
            param.requires_grad = False

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Get text embeddings from token IDs.

        Args:
            input_ids: (B, T_T) integer token IDs.

        Returns:
            embeddings: (B, T_T, d_T) text token embeddings.
        """
        with torch.no_grad():
            return self.embedding(input_ids)
