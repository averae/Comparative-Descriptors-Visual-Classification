"""Find semantically similar class names using CLIP text embeddings."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def find_similar_classes(
    class_names: list[str], text_embeddings: torch.Tensor, top_n: int = 5
) -> dict[str, list[str]]:
    """Return each class's top-n nearest other classes by cosine similarity."""
    if text_embeddings.ndim != 2 or len(class_names) != text_embeddings.shape[0]:
        raise ValueError("There must be exactly one text embedding per class.")
    if len(set(class_names)) != len(class_names):
        raise ValueError("Class names must be unique.")
    if top_n < 0:
        raise ValueError("top_n must be non-negative.")
    if not torch.is_floating_point(text_embeddings):
        raise ValueError("Text embeddings must be floating-point values.")

    embeddings = F.normalize(text_embeddings.float(), dim=-1)
    similarities = embeddings @ embeddings.T
    similarities.fill_diagonal_(-torch.inf)
    count = min(top_n, max(0, len(class_names) - 1))
    indices = (
        similarities.topk(count, dim=-1).indices.tolist()
        if count
        else [[] for _ in class_names]
    )
    return {
        name: [class_names[index] for index in row]
        for name, row in zip(class_names, indices)
    }
