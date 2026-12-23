# Enhancing Visual Classification using Comparative Descriptors

An understandable, modular Python implementation of comparative-descriptor visual classification, inspired by the WACV 2025 paper below. It uses OpenCLIP and CIFAR-100 to compare zero-shot classification, comparative descriptors, and few-shot descriptor filtering.

> **Scope:** This repository is an independent educational reproduction inspired by the paper. It is not the authors' implementation, and no experimental results are claimed to reproduce the paper.

## Research paper

**Enhancing Visual Classification using Comparative Descriptors**

Hankyeol Lee, Gawon Seo, Wonseok Choi, Geunyoung Jung, Kyungwoo Song, and Jiyoung Jung.
IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2025.

- [Original paper](https://openaccess.thecvf.com/content/WACV2025/html/Lee_Enhancing_Visual_Classification_using_Comparative_Descriptors_WACV_2025_paper.html)
- [Official authors' implementation](https://github.com/hk1ee/Comparative-CLIP)

## Research problem and methodology

CLIP's zero-shot predictions can confuse visually similar categories. The paper addresses this by comparing a category with semantically similar categories and using distinguishing visual descriptors.

This project provides three independently runnable pipelines:

1. **Baseline CLIP:** encode prompts of the form `A photo of a {class_name}.` and compare normalized image/text embeddings with cosine similarity.
2. **Comparative descriptors:** encode visible characteristics for each class, then average the image-to-descriptor similarities for that class. Similar categories are ranked by cosine similarity between CLIP text embeddings of their names.
3. **Few-shot filtering:** encode a configurable set of training support images per category, compare each descriptor to that category's mean image embedding, and retain the top-k descriptors above `min(baseline prompt similarity, 0.3)`. If no descriptor passes, the standard class prompt is used.

Descriptor files use this structure:

```json
{
  "target class": {
    "similar class": [
      "visible distinguishing characteristic"
    ]
  }
}
```

`data/example_descriptors.json` is a small illustrative example only. **These are not the paper authors' GPT-4o outputs** and are not benchmark annotations. Descriptor generation from an OpenAI-compatible API is optional; the default experiment reads the local example file and does not require paid API access.

## Project structure

```text
config.yaml
data/
  example_descriptors.json
scripts/
  run_baseline.py
  run_comparative.py
  run_filtering.py
src/
  clip_model.py
  similar_classes.py
  descriptor_generator.py
  descriptor_classifier.py
  descriptor_filter.py
  dataset.py
  evaluation.py
tests/
  test_similarity.py
  test_filtering.py
results/
```

## Installation

Python 3.10 or later is recommended. Install PyTorch and torchvision for your system and accelerator using the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then install the remaining project dependencies:

```bash
pip install -r requirements.txt
```

OpenCLIP downloads the configured pretrained ViT-B/32 model weights when first used. A network connection is required for the initial model download.

## Google Colab

Select a GPU runtime in **Runtime → Change runtime type**, then run:

```python
!git clone https://github.com/averae/Comparative-Descriptors-Visual-Classification.git
%cd Comparative-Descriptors-Visual-Classification
!pip install -r requirements.txt
!python scripts/run_baseline.py --evaluation-images 200
```

Colab downloads CIFAR-100 and model weights on first use. Choose `--device cpu` for small CPU-only smoke runs, or omit it to automatically use CUDA when available.

## Dataset and configuration

The initial dataset is CIFAR-100, downloaded by `torchvision` to `data/cifar100/` when an experiment is run. The official dataset class names are used. Support samples come from CIFAR-100's training partition; evaluation samples come from its test partition, so the two splits do not overlap.

Adjust `config.yaml` or use the following command-line overrides:

- `dataset.evaluation_images`: number of test examples (`null` uses the full test set); the command-line `--evaluation-images N` overrides it for quick evaluation.
- `dataset.support_images_per_class`: number of support images selected per class.
- `dataset.batch_size`
- `seed`
- `device`: `cpu`, `cuda`, or `null` for automatic selection; `--device` overrides it.
- `filtering.top_k`: maximum descriptors retained per category.
- `descriptors.top_n`: number of semantically similar categories used for optional API generation.

The default 1,000-image evaluation subset is selected deterministically using the configured random seed. CIFAR-100 examples are never downloaded during repository setup.

## Running experiments

Run commands from the repository root:

```bash
python scripts/run_baseline.py
python scripts/run_comparative.py
python scripts/run_filtering.py
```

The comparative and filtering commands load `data/example_descriptors.json` by default. To generate descriptors instead, set `descriptors.source: api` and configure `descriptors.base_url`, `descriptors.model`, and `descriptors.api_key_env` in `config.yaml`. Set the corresponding environment variable (default `LLM_API_KEY`) before running. Keys are never stored in the repository. API use may incur charges depending on the provider; it is not needed for the default workflow.

Each run saves method-specific JSON and CSV metrics plus a labeled confusion-matrix CSV in `results/`. `results/comparison.png` plots the saved methods' top-1 and top-5 accuracies. Only results produced by actual experiment runs are plotted.

## Evaluation metrics

- **Top-1 accuracy:** fraction of images for which the highest-scoring category is correct.
- **Top-5 accuracy:** fraction for which the correct category is among the five highest-scoring categories (or all categories when fewer than five exist).
- **Confusion matrix:** counts of true categories against predicted categories.
- **Accuracy comparison:** a chart of measured top-1 and top-5 results from saved runs.

Results depend on the pretrained checkpoint, dataset subset, descriptors, and runtime. This repository does not include or assert experimental measurements.

## Tests

Run the focused CPU unit tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests cover similar-class ranking, descriptor thresholding, top-k selection, and fallback behavior without downloading CIFAR-100 or CLIP weights.

## Limitations

- The example descriptors are manually written illustrations, not outputs from the paper's GPT-4o workflow.
- Prompt templates, model checkpoints, dataset subset size, and implementation details may differ from the original study; results should not be treated as a direct reproduction.
- Descriptor-based scores depend on descriptor quality and class coverage; missing class descriptors fall back to the standard CLIP prompt.
- API-generated descriptors are optional and provider-dependent.

## Citation and acknowledgments

Please cite the paper when building on this educational implementation:

```bibtex
@InProceedings{Lee_2025_WACV,
  author    = {Lee, Hankyeol and Seo, Gawon and Choi, Wonseok and
               Jung, Geunyoung and Song, Kyungwoo and Jung, Jiyoung},
  title     = {Enhancing Visual Classification using Comparative Descriptors},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision},
  year      = {2025}
}
```

Thanks to the paper's authors for their research and for making their [official implementation](https://github.com/hk1ee/Comparative-CLIP) available. This independent project is not affiliated with them.


## Experimental Results

The implementation was evaluated on the complete CIFAR-100
test set containing 10,000 images across 100 classes.

**Model:** OpenCLIP ViT-B/32 with QuickGELU

| Method | Top-1 Accuracy | Top-5 Accuracy |
|---|---:|---:|
| Baseline CLIP | 62.32% | 87.00% |
| Comparative Descriptors | 64.51% | 88.69% |
| Comparative Descriptors + Filtering | 62.04% | 87.58% |

The comparative descriptor approach improved Top-1 accuracy
by 2.19 percentage points compared with baseline CLIP.

The filtering approach did not improve Top-1 accuracy under
the current experimental settings.

### Experimental Configuration

- Dataset: CIFAR-100
- Evaluation images: 10,000
- Number of classes: 100
- CLIP model: ViT-B/32 with QuickGELU
- Support images per class: 1
- Maximum filtered descriptors per class: 5
- Random seed: 42

### Source of Comparative Descriptors

The comparative descriptors were obtained from the original
authors' repository:

https://github.com/hankyeol/Comparative-CLIP

The descriptors were converted into the JSON format required
by this implementation without modifying their textual content.

This repository is an educational implementation and partial
reproduction of the research paper:

"Enhancing Visual Classification using Comparative Descriptors"
(WACV 2025).

The original authors' descriptors and research contributions
are acknowledged. The reported results are from this
implementation and are not the authors' published results.
