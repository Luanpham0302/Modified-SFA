import os
from io import BytesIO

import torch
from google import genai
from google.genai import types
from PIL import Image
from torch import Tensor, nn


class ImageCaptioner(nn.Module):
    """Generate image descriptions using Gemini."""

    PROMPT = (
        "Describe the visible objects or regions of interest in the input "
        "image for segmentation, including their identity, number, relative "
        "location, relative size, shape, and boundary characteristics. "
        "Use only directly observable features, omit uncertain attributes, "
        "and avoid speculation or diagnosis. "
        "Return exactly one concise English sentence without additional "
        "explanations."
    )

    def __init__(
        self,
        model_name: str,
        temperature: float = 0.0,
    ) -> None:
        super().__init__()

        self.model_name = model_name

        self.client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"]
        )

        self.config = types.GenerateContentConfig(
            temperature=temperature
        )

    @staticmethod
    def _pixels(images: Tensor) -> Tensor:
        """Convert a batch of images to uint8 pixels."""

        if images.ndim != 4 or images.size(1) not in (1, 3) or not images.numel():
            raise ValueError(
                "Expected non-empty images [B, 1 or 3, H, W]."
            )

        x = images.detach().cpu()

        if x.dtype == torch.uint8:
            return x

        if not x.is_floating_point() or not ((x >= 0) & (x <= 1)).all():
            raise ValueError(
                "Expected float [0, 1] or uint8 [0, 255]."
            )

        return x.float().mul(255).round().byte()

    def _caption(self, image: Tensor) -> str:
        """Generate a caption for a single image."""

        pixels = image[0] if image.size(0) == 1 else image.permute(1, 2, 0)

        with BytesIO() as buffer:
            Image.fromarray(pixels.numpy()).save(buffer, format="PNG")

            part = types.Part.from_bytes(
                data=buffer.getvalue(),
                mime_type="image/png",
            )

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=[self.PROMPT, part],
            config=self.config,
        )

        return (response.text or "").strip()

    def forward(self, images: Tensor) -> list[str]:
        """Generate one caption per image."""

        captions = []

        for i, image in enumerate(self._pixels(images)):
            caption = self._caption(image)

            if not caption:
                raise RuntimeError(
                    f"Empty Gemini caption at batch index {i}."
                )

            captions.append(caption)

        return captions