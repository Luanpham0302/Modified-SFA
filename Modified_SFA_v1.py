from typing import Optional

from torch import Tensor, nn


class ModifiedSFA(nn.Module):
    """Channel and spatial semantic feature adjustment."""

    def __init__(
        self,
        feat_channels: int,
        height: int,
        width: int,
        text_dim: int = 512,
        hidden: Optional[int] = None,
        residual: bool = True,
        fusion: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()

        self.feat_channels = feat_channels
        self.height = height
        self.width = width
        self.text_dim = text_dim
        self.residual = residual
        self.fusion = fusion

        hidden_dim = hidden if hidden is not None else max(256, feat_channels)

        # Channel branch
        self.proj_channel = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2 * feat_channels),
        )

        # Spatial branch
        self.proj_spatial = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 2 * height * width),
        )

    def forward(self, fmap: Tensor, e: Tensor) -> Tensor:
        expected = (self.feat_channels, self.height, self.width)

        if fmap.shape[1:] != expected:
            raise ValueError(
                f"Expected (C, H, W) = {expected}, got {tuple(fmap.shape)}"
            )

        batch, channels, height, width = fmap.shape

        if e.shape != (batch, self.text_dim):
            raise ValueError(
                f"Expected e shape [{batch}, {self.text_dim}], got {tuple(e.shape)}"
            )

        # Channel-wise modulation
        channel_params = self.proj_channel(e).reshape(
            batch, 2, channels, 1, 1
        )
        gamma_c, beta_c = channel_params.unbind(dim=1)
        channel_out = gamma_c * fmap + beta_c

        # Spatial-wise modulation
        spatial_params = self.proj_spatial(e).reshape(
            batch, 2, 1, height, width
        )
        gamma_s, beta_s = spatial_params.unbind(dim=1)
        spatial_out = gamma_s * fmap + beta_s

        # Feature fusion
        if self.fusion is None:
            fused = channel_out + spatial_out
        else:
            fused = self.fusion(channel_out, spatial_out)

        # Residual connection
        return fused + fmap if self.residual else fused