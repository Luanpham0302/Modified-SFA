import torch

from torch import Tensor, nn
from transformers import AutoTokenizer, CLIPTextModelWithProjection


class CLIPTextEncoder(nn.Module):
    """Frozen CLIP text encoder."""

    DEFAULT_MODEL = "openai/clip-vit-base-patch16"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
    ) -> None:
        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.clip = CLIPTextModelWithProjection.from_pretrained(
            model_name
        )

        self.clip.requires_grad_(False).eval()

        self.text_dim = self.clip.config.projection_dim

    def train(self, mode: bool = True):
        """Keep CLIP frozen in evaluation mode."""

        return super().train(False)

    @torch.no_grad()
    def forward(self, captions: list[str]) -> Tensor:
        """Extract projected text embeddings."""

        tokens = self.tokenizer(
            captions,
            padding=True,
            truncation=True,
            max_length=self.clip.config.max_position_embeddings,
            return_tensors="pt",
        ).to(self.clip.device)

        return self.clip(**tokens).text_embeds