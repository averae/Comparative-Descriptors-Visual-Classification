"""Classification using CLIP similarities to comparative descriptors."""

from __future__ import annotations

import torch


def descriptor_prompt(class_name: str, descriptor: str) -> str:
    """Turn a visual characteristic into a CLIP-compatible photo prompt."""
    return f"A photo of a {class_name} with {descriptor}."


def encode_class_descriptors(
    class_names: list[str],
    descriptors: dict[str, dict[str, list[str]]],
    clip_model: object,
) -> dict[str, torch.Tensor]:
    """Encode and group descriptors by target class, skipping empty groups."""
    encoded: dict[str, torch.Tensor] = {}
    for class_name in class_names:
        texts = [
            descriptor_prompt(class_name, item)
            for class_descriptors in descriptors.get(class_name, {}).values()
            for item in class_descriptors
        ]
        if texts:
            encoded[class_name] = clip_model.encode_text(texts)
    return encoded


def classify_with_descriptors(
    image_embeddings: torch.Tensor,
    class_names: list[str],
    descriptor_embeddings: dict[str, torch.Tensor],
    class_prompt_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Score each class by average descriptor similarity; fall back to CLIP."""
    if class_prompt_embeddings.shape[0] != len(class_names):
        raise ValueError("There must be one class prompt embedding per class.")
    scores = image_embeddings @ class_prompt_embeddings.T
    for index, name in enumerate(class_names):
        embeddings = descriptor_embeddings.get(name)
        if embeddings is not None and embeddings.numel():
            scores[:, index] = (image_embeddings @ embeddings.T).mean(dim=1)
    return scores
