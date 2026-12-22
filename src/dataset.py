"""CIFAR-100 loading with disjoint train-support and test-evaluation samples."""

from __future__ import annotations

import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset


def load_cifar100(
    data_dir: str | Path,
    preprocess: object,
    support_images_per_class: int = 1,
    evaluation_images: int | None = 1000,
    batch_size: int = 64,
    seed: int = 42,
    download: bool = True,
) -> tuple[list[str], dict[str, torch.Tensor], DataLoader]:
    """Load official CIFAR-100 labels and create non-overlapping data splits."""
    if support_images_per_class < 1:
        raise ValueError("support_images_per_class must be at least 1.")
    if evaluation_images is not None and evaluation_images < 1:
        raise ValueError("evaluation_images must be positive or None.")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    try:
        from torchvision.datasets import CIFAR100
    except Exception as exc:
        raise ImportError(
            "torchvision is required for CIFAR-100. Install project dependencies "
            "with `pip install -r requirements.txt`."
        ) from exc

    root = Path(data_dir)
    train = CIFAR100(root=str(root), train=True, download=download, transform=preprocess)
    test = CIFAR100(root=str(root), train=False, download=download, transform=preprocess)
    class_names = list(train.classes)
    rng = random.Random(seed)
    supports: dict[str, torch.Tensor] = {}
    targets = train.targets
    for class_index, class_name in enumerate(class_names):
        indices = [index for index, target in enumerate(targets) if target == class_index]
        if support_images_per_class > len(indices):
            raise ValueError(
                f"Requested {support_images_per_class} support images for "
                f"{class_name}, but only {len(indices)} are available."
            )
        support_indices = rng.sample(indices, support_images_per_class)
        supports[class_name] = torch.stack([train[index][0] for index in support_indices])

    evaluation_indices = list(range(len(test)))
    rng.shuffle(evaluation_indices)
    if evaluation_images is not None:
        evaluation_indices = evaluation_indices[: min(evaluation_images, len(test))]
    loader = DataLoader(
        Subset(test, evaluation_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    return class_names, supports, loader
