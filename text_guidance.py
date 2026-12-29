from torch import Tensor, nn

from clip_text_encoder import CLIPTextEncoder
from image_captioner import ImageCaptioner


class TextGuidance(nn.Module):
    """Extract semantic text embeddings from input images."""

    def __init__(
        self,
        gemini_model: str,
        clip_model: str = CLIPTextEncoder.DEFAULT_MODEL,
        temperature: float = 0.0,
    ) -> None:
        super().__init__()

        self.captioner = ImageCaptioner(
            gemini_model,
            temperature,
        )

        self.text_encoder = CLIPTextEncoder(
            clip_model
        )

        self.text_dim = self.text_encoder.text_dim

    def forward(self, images: Tensor) -> Tensor:

        captions = self.captioner(images)

        return self.text_encoder(captions)