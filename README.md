# 🧬 Biomedical Question Answering with Gemma-2-2B + QLoRA

**Parameter-Efficient Fine-Tuning of Google's Gemma-2-2B-it on PubMedQA for Clinical Evidence Assessment**

[![Model on HuggingFace](https://img.shields.io/badge/🤗_Model-Gemma--2--2B--PubMedQA--LoRA-blue)](https://huggingface.co/VayamG/gemma-2-2b-pubmedqa-lora)
[![Dataset](https://img.shields.io/badge/Dataset-PubMedQA_(n%3D1000)-green)](https://github.com/pubmedqa/pubmedqa)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

## Overview

Large Language Models (LLMs) struggle with biomedical reasoning out of the box — often exhibiting **hedging bias** (defaulting to "maybe") or **over-confidence** (refusing to express uncertainty). This project systematically investigates whether **Parameter-Efficient Fine-Tuning (PEFT)** via **QLoRA** can teach a small 2.6B-parameter model to reliably assess clinical research evidence.

We fine-tune [Google's Gemma-2-2B-it](https://huggingface.co/google/gemma-2-2b-it) on the expert-labeled [PubMedQA](https://pubmedqa.github.io/) benchmark (1,000 biomedical questions with yes/no/maybe answers) using **4-bit NF4 quantization** on a single free-tier **T4 GPU (15 GB VRAM)**.

### Key Findings

| Method | Accuracy | Macro-F1 | `yes` F1 | `no` F1 | `maybe` F1 |
|--------|----------|----------|----------|---------|------------|
| Zero-Shot Base Gemma-2-2B | 35.50% | 28.74% | — | — | — |
| 3-Shot Prompting | 38.50% | 30.68% | 0.68 | 0.00 | 0.24 |
| **v1 LoRA** (r=8, full-sequence SFT) | **69.00%** | 47.42% | 0.79 | 0.63 | 0.00 |
| **v2 LoRA** (r=16, completion-only + balanced) | 67.50% | **57.42%** | 0.78 | 0.70 | 0.24 |

> **Result:** Naive LoRA (v1) achieves the highest raw accuracy but suffers from complete **minority-class collapse** (never predicts "maybe"; F1 = 0.00). Our improved v2 — using **completion-only loss masking** and **class-balanced oversampling** — recovers the "maybe" class (+0.24 F1) and boosts Macro-F1 by **+10.00%** (47.42% → 57.42%), demonstrating that _how_ you fine-tune matters more than _how much_ you fine-tune.

## Benchmark Comparison

![Benchmark Comparison](assets/benchmark_comparison.png)

## Training Loss Convergence

![Training Loss Curves](assets/training_loss_curves.png)

**Key observation:** v1's loss plateaus at ~1.72 because the model wastes gradient signal predicting 200+ medical abstract tokens. v2's completion-only masking focuses 100% of the loss on the 1–2 answer tokens, converging 20× lower (0.078) despite training on more data.

## Confusion Matrices

| v1 LoRA (Naive SFT) | v2 LoRA (Balanced + Masked) |
|:---:|:---:|
| ![v1 CM](assets/confusion_matrix_v1.png) | ![v2 CM](assets/confusion_matrix_v2.png) |

**v1 failure mode:** Complete `maybe` collapse — the rightmost column is entirely zero. The model learned to never express uncertainty.

**v2 fix:** Class-balanced oversampling (3× `maybe`, 1.5× `no`) combined with completion-only loss successfully teaches the model when evidence is inconclusive (7/25 `maybe` cases recovered).

## Architecture & Methodology

```
┌─────────────────────────────────────────────────┐
│          Google Gemma-2-2B-it (2.6B params)     │
│          Frozen in 4-bit NF4 Quantization       │
│                                                 │
│  ┌───────────┐  ┌───────────┐  ┌───────────┐   │
│  │  q_proj    │  │  k_proj   │  │  v_proj   │   │
│  │  +LoRA r=16│  │  +LoRA    │  │  +LoRA    │   │
│  └───────────┘  └───────────┘  └───────────┘   │
│  ┌───────────┐  ┌───────────┐  ┌───────────┐   │
│  │  o_proj    │  │ gate_proj │  │  up_proj  │   │
│  │  +LoRA     │  │  +LoRA    │  │  +LoRA    │   │
│  └───────────┘  └───────────┘  └───────────┘   │
│  ┌───────────┐                                  │
│  │ down_proj  │  Trainable: 20.8M / 2.6B        │
│  │  +LoRA     │  (0.79% of total parameters)    │
│  └───────────┘                                  │
└─────────────────────────────────────────────────┘
```

### Ablation Variables

| Design Choice | v1 (Naive) | v2 (Improved) | Rationale |
|---|---|---|---|
| LoRA rank | r=8 | r=16 | Higher capacity for 3-class discrimination |
| Target modules | q\_proj, v\_proj | All 7 linear layers | Adapts full attention + MLP pathway |
| Loss masking | Full-sequence | Completion-only (-100 prompt) | Focuses 100% of gradient signal on answer tokens |
| Class balance | None | 3× maybe, 1.5× no | Prevents majority-class collapse |
| Learning rate | 2e-4 | 1e-4 + cosine decay | Prevents FP16 gradient instability on T4 |
| Trainable params | 1.6M (0.06%) | 20.8M (0.79%) | 13× more adapter capacity |

## Error Analysis

Examining the exact confusion matrix counts for v2 (`65 / 200` errors):

1. **Over-prediction of `maybe` due to 3× oversampling (26 / 65 errors, 40.0%):** Fixing `maybe` collapse caused `16` true `yes` and `10` true `no` abstracts to shift to `maybe`, explaining the slight `1.5%` dip in overall accuracy (`69.00% → 67.50%`) alongside the `+10.00%` Macro-F1 gain.
2. **Missed `maybe` cases (18 / 65 errors, 27.7%):** `8` true `maybe` samples were predicted as `yes` and `10` as `no`, highlighting how subtle borderline/inconclusive phrasing remains the hardest decision boundary.
3. **`no` vs. `yes` confusion (21 / 65 errors, 32.3%):** `14` true `no` abstracts were misclassified as `yes` and `7` true `yes` as `no` (compared to `31` `no → yes` errors in v1, showing v2 reduced false-positive `yes` predictions by more than half).

Example failure cases logged during diagnostic evaluation (v1):
- *"Is eligibility for a chemotherapy protocol a good prognostic factor for invasive bladder cancer after radical cystectomy?"* — Predicted `NO` | Ground Truth `YES`
- *"Is it possible to stop treatment with nucleos(t)ide analogs in patients with e-antigen negative chronic hepatitis B?"* — Predicted `NO` | Ground Truth `MAYBE`

## Project Structure

```
biomedical-qa-gemma2-lora/
├── app.py                    # Gradio web interface for live predictions
├── requirements.txt          # Python dependencies
├── .gitignore
├── configs/
│   ├── lora_v1.yaml          # v1 experiment hyperparameters
│   └── lora_v2.yaml          # v2 experiment hyperparameters
├── src/
│   ├── __init__.py
│   ├── dataset.py            # Data loading, prompt formatting, class balancing
│   ├── model.py              # Gemma-2-2B + QLoRA model setup
│   ├── train.py              # End-to-end training pipeline
│   └── evaluate.py           # Metrics, confusion matrix, error analysis
├── notebooks/
│   └── experiments.ipynb     # Full experimental notebook with outputs
└── assets/
    ├── benchmark_comparison.png
    ├── training_loss_curves.png
    ├── confusion_matrix_v1.png
    └── confusion_matrix_v2.png
```

## Quick Start

### Requirements
- Python 3.10+
- NVIDIA GPU with ≥15 GB VRAM (e.g., T4, free via Google Colab or Kaggle)

### Installation
```bash
git clone https://github.com/Vayam789/biomedical-qa-gemma2-lora.git
cd biomedical-qa-gemma2-lora
pip install -r requirements.txt
```

### Run Evaluation (uses saved adapter from Hugging Face)
```python
from src.model import load_trained_adapter
from src.dataset import load_pubmedqa_splits
from src.evaluate import evaluate_greedy, print_benchmark

model, tokenizer = load_trained_adapter("VayamG/gemma-2-2b-pubmedqa-lora")
_, test_data = load_pubmedqa_splits()
preds, truths, raws = evaluate_greedy(model, tokenizer, test_data)
print_benchmark(preds, truths, label="LoRA v1")
```

### Train Your Own Adapter
```python
from src.train import train

model, tokenizer = train(
    experiment_name="my_experiment",
    r=16,
    maybe_multiplier=3,
    completion_only=True,
    push_to_hub="YourUsername/your-repo-name",
)
```

### Launch Interactive Web Demo
```bash
python app.py
```

## Tools & Technologies

- **Model:** [Google Gemma-2-2B-it](https://huggingface.co/google/gemma-2-2b-it) (2.6B parameters)
- **Fine-Tuning:** [QLoRA](https://arxiv.org/abs/2305.14314) via Hugging Face [PEFT](https://github.com/huggingface/peft) + [TRL](https://github.com/huggingface/trl)
- **Quantization:** 4-bit NF4 via [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes)
- **Dataset:** [PubMedQA](https://pubmedqa.github.io/) (1,000 expert-labeled biomedical QA pairs)
- **Evaluation:** scikit-learn (Accuracy, Macro-F1, Confusion Matrix)
- **Demo:** [Gradio](https://gradio.app/)
- **Hardware:** Single NVIDIA T4 GPU (15 GB VRAM, free via Google Colab)

## Acknowledgements

- [PubMedQA](https://pubmedqa.github.io/) by Jin et al. (2019) for the expert-labeled biomedical QA benchmark.
- [Google DeepMind](https://deepmind.google/) for open-sourcing the Gemma model family.
- [Hugging Face](https://huggingface.co/) for the Transformers, PEFT, and TRL ecosystems.

## License

This project is licensed under the MIT License.
