"""Few-shot filtering of comparative descriptors (paper Section 3.3)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def filter_descriptors(
    class_names: list[str],
    support_embeddings: dict[str, torch.Tensor],
    descriptor_embeddings: dict[str, torch.Tensor],
    class_prompt_embeddings: torch.Tensor,
    top_k: int = 5,
    threshold_cap: float = 0.3,
) -> dict[str, torch.Tensor]:
    """Filter descriptors against each class's support-image centroid.

    Descriptors below min(baseline prompt similarity, threshold_cap) are removed.
    If none meet the threshold, the class prompt embedding is retained as fallback.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if len(class_names) != class_prompt_embeddings.shape[0]:
        raise ValueError("There must be one class prompt embedding per class.")
    filtered: dict[str, torch.Tensor] = {}
    for index, class_name in enumerate(class_names):
        support = support_embeddings.get(class_name)
        descriptors = descriptor_embeddings.get(class_name)
        if support is None or support.numel() == 0:
            raise ValueError(f"No support-image embeddings for {class_name!r}.")
        if descriptors is None or descriptors.numel() == 0:
            filtered[class_name] = class_prompt_embeddings[index : index + 1]
            continue

        centroid = F.normalize(support.float().mean(dim=0), dim=0)
        descriptor_vectors = F.normalize(descriptors.float(), dim=-1)
        similarities = descriptor_vectors @ centroid
        baseline_similarity = (
            F.normalize(class_prompt_embeddings[index].float(), dim=0) @ centroid
        )
        threshold = torch.minimum(
            baseline_similarity,
            baseline_similarity.new_tensor(threshold_cap),
        )
        eligible = torch.nonzero(similarities >= threshold, as_tuple=True)[0]
        if eligible.numel() == 0:
            filtered[class_name] = class_prompt_embeddings[index : index + 1]
            continue
        order = similarities[eligible].topk(min(top_k, eligible.numel())).indices
        filtered[class_name] = descriptors[eligible[order]]
    return filtered


def encode_support_images(
    support_images: dict[str, torch.Tensor], clip_model: object
) -> dict[str, torch.Tensor]:
    """Encode batches of support images and return their normalized embeddings."""
    result: dict[str, torch.Tensor] = {}
    for class_name, images in support_images.items():
        if images.shape[0] == 0:
            raise ValueError(f"No support images for {class_name!r}.")
        result[class_name] = clip_model.encode_images(images)
    return result
