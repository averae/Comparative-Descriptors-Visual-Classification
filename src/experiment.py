"""Shared command-line experiment orchestration."""

from __future__ import annotations

import argparse
import json
import random
import warnings
from pathlib import Path

import numpy as np
import torch
import yaml

from src.clip_model import CLIPModel
from src.dataset import load_cifar100
from src.descriptor_classifier import (
    classify_with_descriptors,
    encode_class_descriptors,
)
from src.descriptor_filter import encode_support_images, filter_descriptors
from src.descriptor_generator import (
    OpenAICompatibleDescriptorAPI,
    generate_descriptors,
    load_descriptors,
)
from src.evaluation import classification_metrics, save_results
from src.similar_classes import find_similar_classes


def _read_config(path: str | Path) -> dict:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a YAML object: {path}")
    return config


def run_experiment(
    method: str,
    config_path: str = "config.yaml",
    evaluation_images: int | None = None,
    device: str | None = None,
) -> dict[str, object]:
    """Run one of baseline, comparative-descriptor, or filtered classification."""
    if method not in {"baseline", "comparative", "filtering"}:
        raise ValueError(f"Unsupported method: {method}")
    config = _read_config(config_path)
    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model_config = config.get("model", {})
    clip = CLIPModel(
        model_name=model_config.get("name", "ViT-B-32"),
        pretrained=model_config.get("pretrained", "openai"),
        device=device or config.get("device"),
    )
    dataset_config = config.get("dataset", {})
    configured_eval_count = dataset_config.get("evaluation_images", 1000)
    eval_count = (
        evaluation_images
        if evaluation_images is not None
        else configured_eval_count
    )
    class_names, support_images, evaluation_loader = load_cifar100(
        data_dir=dataset_config.get("data_dir", "data/cifar100"),
        preprocess=clip.preprocess,
        support_images_per_class=int(dataset_config.get("support_images_per_class", 1)),
        evaluation_images=eval_count,
        batch_size=int(dataset_config.get("batch_size", 64)),
        seed=seed,
    )

    prompts = [f"A photo of a {name}." for name in class_names]
    class_prompt_embeddings = clip.encode_text(prompts)
    descriptor_embeddings: dict[str, torch.Tensor] = {}
    if method != "baseline":
        descriptor_config = config.get("descriptors", {})
        try:
            if descriptor_config.get("source", "file") == "api":
                category_embeddings = clip.encode_text(class_names)
                similar = find_similar_classes(
                    class_names,
                    category_embeddings,
                    top_n=int(descriptor_config.get("top_n", 5)),
                )
                api = OpenAICompatibleDescriptorAPI(
                    base_url=descriptor_config.get("base_url", ""),
                    model=descriptor_config.get("model", ""),
                    api_key_env=descriptor_config.get("api_key_env", "LLM_API_KEY"),
                )
                descriptors = {
                    name: generate_descriptors(name, similar[name], api)
                    for name in class_names
                }
            else:
                descriptors = load_descriptors(
                    descriptor_config.get("path", "data/example_descriptors.json")
                )
        except FileNotFoundError as exc:
            warnings.warn(f"{exc} Using baseline prompts for missing descriptors.")
            descriptors = {}
        descriptor_embeddings = encode_class_descriptors(
            class_names, descriptors, clip
        )

    if method == "filtering":
        support_embeddings = encode_support_images(support_images, clip)
        descriptor_embeddings = filter_descriptors(
            class_names=class_names,
            support_embeddings=support_embeddings,
            descriptor_embeddings=descriptor_embeddings,
            class_prompt_embeddings=class_prompt_embeddings,
            top_k=int(config.get("filtering", {}).get("top_k", 5)),
        )

    score_batches: list[torch.Tensor] = []
    labels: list[int] = []
    with torch.inference_mode():
        for images, targets in evaluation_loader:
            image_embeddings = clip.encode_images(images)
            if method == "baseline":
                scores = image_embeddings @ class_prompt_embeddings.T
            else:
                scores = classify_with_descriptors(
                    image_embeddings,
                    class_names,
                    descriptor_embeddings,
                    class_prompt_embeddings,
                )
            score_batches.append(scores.cpu())
            labels.extend(targets.tolist())
    metrics = classification_metrics(torch.cat(score_batches), labels, class_names)
    result = {"method": method, **metrics}
    save_results(result, method, config.get("results_dir", "results"))
    print(
        json.dumps(
            {key: value for key, value in result.items() if key != "confusion_matrix"},
            indent=2,
        )
    )
    return result


def run_from_cli(method: str) -> None:
    parser = argparse.ArgumentParser(description=f"Run {method} CIFAR-100 classification.")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration.")
    parser.add_argument(
        "--evaluation-images",
        type=int,
        help="Override the configured test-set subset size.",
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], help="Override device.")
    arguments = parser.parse_args()
    run_experiment(
        method,
        config_path=arguments.config,
        evaluation_images=arguments.evaluation_images,
        device=arguments.device,
    )
