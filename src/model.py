"""Model loading utilities: base Gemma-2-2B with 4-bit QLoRA quantization."""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel

DEFAULT_MODEL_ID = "google/gemma-2-2b-it"


def get_bnb_config() -> BitsAndBytesConfig:
    """Return a 4-bit NF4 quantization config optimized for the free-tier T4 GPU."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_base_model(model_id: str = DEFAULT_MODEL_ID, for_training: bool = False):
    """Load quantized Gemma-2-2B and its tokenizer.

    Args:
        model_id: Hugging Face model identifier.
        for_training: If True, prepares the model for k-bit training with
            gradient checkpointing and disables KV cache.

    Returns:
        (model, tokenizer) tuple.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=get_bnb_config(),
        dtype=torch.float16,
        attn_implementation="eager",  # Safe for T4 (no Flash Attention 2)
        device_map="auto",
    )

    if for_training:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.config.use_cache = False

    return model, tokenizer


def attach_lora(
    model,
    r: int = 16,
    lora_alpha: int = 32,
    target_modules: list = None,
    lora_dropout: float = 0.05,
):
    """Wrap a base model with LoRA adapters and return the PEFT model."""
    if target_modules is None:
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj"]

    lora_config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_config)
    return peft_model


def load_trained_adapter(
    adapter_path: str,
    model_id: str = DEFAULT_MODEL_ID,
):
    """Load a saved LoRA adapter on top of the quantized base model for inference."""
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=get_bnb_config(),
        dtype=torch.float16,
        attn_implementation="eager",
        device_map="auto",
    )
    peft_model = PeftModel.from_pretrained(base_model, adapter_path)
    peft_model.config.use_cache = True
    peft_model.eval()
    return peft_model, tokenizer
