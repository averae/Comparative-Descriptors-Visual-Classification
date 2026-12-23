"""Metrics and result artifacts for visual-classification experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix


def classification_metrics(
    scores: torch.Tensor, labels: list[int], class_names: list[str]
) -> dict[str, object]:
    """Calculate top-1/top-5 accuracy and a labeled confusion matrix."""
    if scores.ndim != 2 or scores.shape[0] != len(labels):
        raise ValueError("Scores must be a 2D batch-by-class matrix matching labels.")
    if scores.shape[1] != len(class_names):
        raise ValueError("There must be one score column per class name.")
    if not labels:
        raise ValueError("Cannot evaluate an empty dataset.")
    predictions = scores.argmax(dim=1).cpu().numpy()
    top_k = scores.topk(min(5, scores.shape[1]), dim=1).indices.cpu().numpy()
    targets = np.asarray(labels)
    matrix = confusion_matrix(targets, predictions, labels=list(range(len(class_names))))
    return {
        "top1_accuracy": float(accuracy_score(targets, predictions)),
        "top5_accuracy": float(np.mean([target in row for target, row in zip(targets, top_k)])),
        "num_images": len(labels),
        "class_names": class_names,
        "confusion_matrix": matrix.tolist(),
    }


def save_results(
    result: Mapping[str, object], method: str, output_dir: str | Path
) -> None:
    """Write JSON and CSV metrics, a confusion matrix, and comparison chart."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result_path = output / f"{method}.json"
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output / f"{method}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["method", "top1_accuracy", "top5_accuracy", "num_images"])
        writer.writeheader()
        writer.writerow(
            {
                "method": method,
                "top1_accuracy": result["top1_accuracy"],
                "top5_accuracy": result["top5_accuracy"],
                "num_images": result["num_images"],
            }
        )
    names = result["class_names"]
    with (output / f"{method}_confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["true/predicted", *names])
        for name, row in zip(names, result["confusion_matrix"]):
            writer.writerow([name, *row])
    plot_comparison(output)


def plot_comparison(output_dir: str | Path) -> None:
    """Plot results that have actually been saved in the selected output folder."""
    output = Path(output_dir)
    results = []
    for path in output.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if "top1_accuracy" in data and "top5_accuracy" in data:
                results.append((path.stem, data))
        except (OSError, json.JSONDecodeError):
            continue
    if not results:
        return
    labels = [name.replace("_", "\n") for name, _ in results]
    x = np.arange(len(results))
    width = 0.36
    figure, axis = plt.subplots(figsize=(max(6, len(results) * 2.5), 4))
    axis.bar(x - width / 2, [item["top1_accuracy"] for _, item in results], width, label="Top-1")
    axis.bar(x + width / 2, [item["top5_accuracy"] for _, item in results], width, label="Top-5")
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Accuracy")
    axis.set_title("Classification accuracy comparison")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "comparison.png", dpi=150)
    plt.close(figure)
