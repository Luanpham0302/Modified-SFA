"""Feature fusion for the channel and spatial branches of ModifiedSFA."""

import torch
from torch import Tensor, nn


class AdaptiveFusion(nn.Module):
    """Blend two [B, C, H, W] feature maps with a learned per-element gate."""

    def __init__(self, channels: int) -> None:
        super().__init__()

        if channels < 1:
            raise ValueError("channels must be positive.")

        self.channels = channels

        self.gate = nn.Sequential(
            nn.Conv2d(2 * channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, channel_out: Tensor, spatial_out: Tensor) -> Tensor:
        if channel_out.shape != spatial_out.shape:
            raise ValueError("Both feature maps must have the same shape.")

        if channel_out.ndim != 4 or channel_out.size(1) != self.channels:
            raise ValueError(
                f"Expected [B, {self.channels}, H, W], got {tuple(channel_out.shape)}."
            )

        combined = torch.cat((channel_out, spatial_out), dim=1)
        alpha = self.gate(combined)

        return alpha * channel_out + (1 - alpha) * spatial_out