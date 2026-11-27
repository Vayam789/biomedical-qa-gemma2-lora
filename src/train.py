"""Training pipeline: tokenize, balance, and fine-tune Gemma-2-2B with QLoRA."""

import gc
import torch
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq

from src.dataset import (
    load_pubmedqa_splits,
    balance_training_split,
    tokenize_example,
)
from src.model import load_base_model, attach_lora


def train(
    experiment_name: str = "v2_masked_balanced",
    r: int = 16,
    lora_alpha: int = 32,
    target_modules: list = None,
    no_multiplier: float = 1.5,
    maybe_multiplier: int = 3,
    completion_only: bool = True,
    max_length: int = 950,
    num_train_epochs: int = 2,
    learning_rate: float = 1e-4,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 16,
    push_to_hub: str = None,
):
    """End-to-end training pipeline.

    Args:
        experiment_name: Name for the output directory.
        r: LoRA rank.
        lora_alpha: LoRA alpha scaling factor.
        target_modules: Which linear layers to adapt.
        no_multiplier: Oversampling factor for 'no' class.
        maybe_multiplier: Oversampling factor for 'maybe' class.
        completion_only: If True, mask prompt tokens with -100 in the loss.
        max_length: Maximum prompt token length before truncation.
        num_train_epochs: Number of training epochs.
        learning_rate: Peak learning rate.
        batch_size: Per-device batch size.
        gradient_accumulation_steps: Gradient accumulation steps.
        push_to_hub: Hugging Face repo id to push weights after training.

    Returns:
        Trained PEFT model and tokenizer.
    """
    output_dir = f"./outputs/{experiment_name}"

    # 1. Load data
    train_data, _ = load_pubmedqa_splits()

    # 2. Balance classes
    balanced_data = balance_training_split(
        train_data,
        no_multiplier=no_multiplier,
        maybe_multiplier=maybe_multiplier,
    )
    print(f"Balanced training set: {len(balanced_data)} examples")

    # 3. Load model
    model, tokenizer = load_base_model(for_training=True)
    peft_model = attach_lora(model, r=r, lora_alpha=lora_alpha, target_modules=target_modules)
    peft_model.print_trainable_parameters()

    # 4. Tokenize
    tokenized = balanced_data.map(
        lambda ex: tokenize_example(ex, tokenizer, max_length=max_length, completion_only=completion_only),
        remove_columns=balanced_data.column_names,
    )

    # 5. Train
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        warmup_steps=10,
        lr_scheduler_type="cosine",
        max_grad_norm=0.3,
        logging_steps=10,
        num_train_epochs=num_train_epochs,
        optim="paged_adamw_8bit",
        fp16=True,
        bf16=False,
        save_strategy="no",
        report_to="none",
    )

    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, pad_to_multiple_of=8),
    )

    print(f"Starting training ({experiment_name})...")
    trainer.train()

    # 6. Save locally
    peft_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved adapter to {output_dir}")

    # 7. Optionally push to Hugging Face Hub
    if push_to_hub:
        peft_model.push_to_hub(push_to_hub)
        tokenizer.push_to_hub(push_to_hub)
        print(f"Pushed to https://huggingface.co/{push_to_hub}")

    # 8. Free optimizer states
    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    return peft_model, tokenizer


if __name__ == "__main__":
    train()
