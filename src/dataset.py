"""Dataset loading, prompt formatting, class balancing, and tokenization utilities."""

import json
import urllib.request
from typing import Dict, List, Tuple

from datasets import Dataset

PUBMEDQA_URL = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"
LABELS = ("yes", "no", "maybe")


def load_pubmedqa_splits(test_size: float = 0.2, seed: int = 42) -> Tuple[Dataset, Dataset]:
    """Download the labeled PubMedQA dataset and return deterministic train/test splits."""
    req = urllib.request.Request(PUBMEDQA_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as response:
        raw_data = json.loads(response.read().decode("utf-8"))

    dataset = Dataset.from_dict({
        "question": [item["QUESTION"] for item in raw_data.values()],
        "context": [" ".join(item["CONTEXTS"]) for item in raw_data.values()],
        "decision": [item["final_decision"] for item in raw_data.values()],
    })
    split = dataset.train_test_split(test_size=test_size, seed=seed)
    return split["train"], split["test"]


def format_prompt(question: str, context: str) -> str:
    """Format a biomedical question and abstract using Gemma-2 chat turn markers."""
    return (
        "<start_of_turn>user\n"
        "You are a biomedical expert. Based on the following medical research context, "
        "answer the question with strictly one word: 'yes', 'no', or 'maybe'.\n\n"
        f"Context: {context}\n\n"
        f"Question: {question}\n\n"
        "Answer (yes/no/maybe):<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def get_few_shot_demos(train_data: Dataset) -> List[Dict]:
    """Select the shortest training example per class to stay well below context limits."""
    demos = []
    for label in LABELS:
        candidates = [row for row in train_data if row["decision"] == label]
        demos.append(min(candidates, key=lambda row: len(row["context"])))
    return demos


def format_few_shot_prompt(question: str, context: str, demos: List[Dict]) -> str:
    """Build a 3-shot prompt by prepending labeled demonstration examples."""
    examples_block = "".join(
        f"Example {idx}:\n"
        f"Context: {demo['context']}\n"
        f"Question: {demo['question']}\n"
        f"Answer: {demo['decision']}\n\n"
        for idx, demo in enumerate(demos, start=1)
    )
    return (
        "<start_of_turn>user\n"
        "You are a biomedical expert. Based on the medical research context, "
        "answer the question with strictly one word: 'yes', 'no', or 'maybe'.\n\n"
        f"{examples_block}"
        "Now answer this case:\n"
        f"Context: {context}\n"
        f"Question: {question}\n"
        "Answer (yes/no/maybe):<end_of_turn>\n"
        "<start_of_turn>model\n"
    )


def balance_training_split(
    train_data: Dataset,
    no_multiplier: float = 1.5,
    maybe_multiplier: int = 3,
    seed: int = 42,
) -> Dataset:
    """Oversample minority classes ('no' and 'maybe') to prevent majority-class collapse."""
    yes_rows = [row for row in train_data if row["decision"] == "yes"]
    no_rows = [row for row in train_data if row["decision"] == "no"]
    maybe_rows = [row for row in train_data if row["decision"] == "maybe"]

    extra_no = int(len(no_rows) * max(0.0, no_multiplier - 1.0))
    balanced_rows = yes_rows + no_rows + no_rows[:extra_no] + (maybe_rows * maybe_multiplier)
    return Dataset.from_list(balanced_rows).shuffle(seed=seed)


def tokenize_example(
    example: Dict,
    tokenizer,
    max_length: int = 950,
    completion_only: bool = True,
) -> Dict:
    """Tokenize prompt + answer, masking prompt tokens with -100 when completion_only is True."""
    prompt = format_prompt(example["question"], example["context"])
    answer = f"{example['decision']}<end_of_turn>"

    prompt_ids = tokenizer(prompt, add_special_tokens=True, truncation=True, max_length=max_length)["input_ids"]
    answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]

    input_ids = prompt_ids + answer_ids
    prompt_labels = [-100] * len(prompt_ids) if completion_only else list(prompt_ids)
    return {
        "input_ids": input_ids,
        "labels": prompt_labels + answer_ids,
        "attention_mask": [1] * len(input_ids),
    }
