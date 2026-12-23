"""Small OpenCLIP wrapper shared by the experiment pipelines."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from PIL import Image


class CLIPModel:
    """Load a pretrained OpenCLIP model and expose normalized embeddings."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str | None = None,
    ) -> None:
        try:
            import open_clip
        except ImportError as exc:
            raise ImportError(
                "OpenCLIP is required. Install project dependencies with "
                "`pip install -r requirements.txt`."
            ) from exc

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    @torch.inference_mode()
    def encode_text(self, prompts: Sequence[str]) -> torch.Tensor:
        tokens = self.tokenizer(list(prompts)).to(self.device)
        return F.normalize(self.model.encode_text(tokens).float(), dim=-1)

    @torch.inference_mode()
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(
            self.model.encode_image(images.to(self.device)).float(), dim=-1
        )

    @torch.inference_mode()
    def encode_pil_images(self, images: Sequence[Image.Image]) -> torch.Tensor:
        batch = torch.stack([self.preprocess(image) for image in images])
        return self.encode_images(batch)
