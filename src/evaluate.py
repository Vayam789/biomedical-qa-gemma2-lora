"""Evaluation pipeline: accuracy, macro-F1, per-class report, confusion matrix, and error analysis."""

import re
import json
from typing import List, Tuple

import torch
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, classification_report

from src.dataset import format_prompt, LABELS


def extract_answer_strict(generated_text: str) -> str:
    """Extract the first whole-word match of yes|no|maybe from model output."""
    text = generated_text.strip().lower()
    match = re.search(r"\b(yes|no|maybe)\b", text)
    return match.group(1) if match else "unparsed"


def evaluate_greedy(
    peft_model,
    tokenizer,
    test_data,
    max_length: int = 1024,
    desc: str = "Evaluating",
) -> Tuple[List[str], List[str], List[str]]:
    """Run greedy decoding on the test set and return (predictions, truths, raw_outputs)."""
    peft_model.config.use_cache = True
    peft_model.eval()

    preds, truths, raws = [], [], []
    with torch.no_grad():
        for item in tqdm(test_data, desc=desc):
            prompt = format_prompt(item["question"], item["context"])
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to("cuda")
            outputs = peft_model.generate(
                **inputs,
                max_new_tokens=10,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=False,
            )
            generated = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            raws.append(generated.strip())
            preds.append(extract_answer_strict(generated))
            truths.append(item["decision"])

    return preds, truths, raws


def print_benchmark(preds: List[str], truths: List[str], label: str = "Model"):
    """Print accuracy, macro-F1, and per-class breakdown."""
    acc = accuracy_score(truths, preds) * 100
    mf1 = f1_score(truths, preds, labels=list(LABELS), average="macro", zero_division=0) * 100
    unparsed = preds.count("unparsed")

    print(f"\n{'=' * 60}")
    print(f"  {label} (n={len(truths)})")
    print(f"{'=' * 60}")
    print(f"  Accuracy    : {acc:.2f}%")
    print(f"  Macro-F1    : {mf1:.2f}%")
    print(f"  Unparsed    : {unparsed} / {len(preds)}")
    print(f"\n{classification_report(truths, preds, labels=list(LABELS), zero_division=0)}")
    return acc, mf1


def extract_probabilities(
    peft_model,
    tokenizer,
    test_data,
    max_length: int = 1024,
) -> np.ndarray:
    """Extract softmax probabilities over [P(yes), P(no), P(maybe)] for each test sample."""
    id_yes = tokenizer.encode("yes", add_special_tokens=False)[0]
    id_no = tokenizer.encode("no", add_special_tokens=False)[0]
    id_maybe = tokenizer.encode("maybe", add_special_tokens=False)[0]

    peft_model.eval()
    probs_list = []
    with torch.no_grad():
        for item in tqdm(test_data, desc="Extracting probabilities"):
            prompt = format_prompt(item["question"], item["context"])
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to("cuda")
            logits = peft_model(**inputs).logits[0, -1, [id_yes, id_no, id_maybe]].float()
            probs_list.append(torch.softmax(logits, dim=-1).cpu().numpy())

    return np.array(probs_list)


def save_detailed_results(
    test_data,
    preds: List[str],
    truths: List[str],
    raws: List[str],
    probs: np.ndarray = None,
    output_path: str = "eval_results.json",
):
    """Save per-example predictions, confidence, and error metadata to JSON."""
    results = []
    for i, item in enumerate(test_data):
        entry = {
            "id": i,
            "question": item["question"],
            "context_snippet": item["context"][:250],
            "truth": truths[i],
            "pred": preds[i],
            "raw_output": raws[i],
            "correct": preds[i] == truths[i],
        }
        if probs is not None:
            entry["confidence"] = float(probs[i].max())
            entry["probs"] = {
                "yes": float(probs[i][0]),
                "no": float(probs[i][1]),
                "maybe": float(probs[i][2]),
            }
        results.append(entry)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} results to {output_path}")

    # Print top-5 highest-confidence errors
    if probs is not None:
        errors = sorted([r for r in results if not r["correct"]], key=lambda x: x["confidence"], reverse=True)
        print(f"\nTotal Errors: {len(errors)} / {len(results)}")
        print("Top 5 Highest-Confidence Mistakes:")
        for e in errors[:5]:
            print(f"\n  [{e['id']}] Pred: {e['pred'].upper()} ({e['confidence']*100:.1f}%) | Truth: {e['truth'].upper()}")
            print(f"       Q: {e['question']}")
