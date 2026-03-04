"""
utils/model_loader.py
─────────────────────
Shared QLoRA model loading helper used across all training phases.
Handles 4-bit quantization, LoRA configuration, and tokenizer setup.
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    PeftModel,
)
from rich.console import Console

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# DEFAULT CONFIGS
# ─────────────────────────────────────────────────────────────────────────────

# Default model — 3B fits in Colab free T4 (16GB) in 4-bit
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

# Use 7B if you have an A100 (40GB+)
MODEL_7B = "Qwen/Qwen2.5-7B-Instruct"

# LoRA rank — higher = more capacity, more VRAM
# r=8 for T4 (16GB), r=16 for A100 (40GB)
DEFAULT_LORA_RANK = 8


# ─────────────────────────────────────────────────────────────────────────────
# BitsAndBytes Config (4-bit QLoRA)
# ─────────────────────────────────────────────────────────────────────────────

def get_bnb_config(load_in_4bit: bool = True) -> BitsAndBytesConfig:
    """
    Returns a BitsAndBytesConfig for 4-bit quantization (NF4).
    This is the standard QLoRA config — allows loading large models
    in very little VRAM by quantizing weights at load time.
    """
    if load_in_4bit:
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",           # NormalFloat4 — best for weights
            bnb_4bit_compute_dtype=torch.bfloat16, # compute in BF16 for stability
            bnb_4bit_use_double_quant=True,       # nested quantization — saves ~0.4GB
        )
    else:
        # 8-bit fallback — less memory savings but no quantization artifacts
        return BitsAndBytesConfig(load_in_8bit=True)


# ─────────────────────────────────────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_base_model(
    model_id: str = DEFAULT_MODEL_ID,
    use_4bit: bool = True,
    device_map: str = "auto",
) -> AutoModelForCausalLM:
    """
    Load a base HuggingFace model with optional 4-bit quantization.

    Args:
        model_id:   HuggingFace model ID (e.g. "Qwen/Qwen2.5-3B-Instruct")
        use_4bit:   Whether to use 4-bit quantization (QLoRA). Set False for
                    full-precision training on A100 80GB+.
        device_map: Device mapping strategy. "auto" distributes across GPUs.

    Returns:
        The loaded model.
    """
    console.print(f"[bold blue]Loading model:[/bold blue] {model_id}")
    console.print(f"[dim]4-bit quantization: {use_4bit}[/dim]")

    quantization_config = get_bnb_config(use_4bit) if use_4bit else None

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quantization_config,
        torch_dtype=torch.bfloat16 if not use_4bit else None,
        device_map=device_map,
        trust_remote_code=True,  # required for Qwen models
    )

    # Disable cache during training (incompatible with gradient checkpointing)
    model.config.use_cache = False

    console.print(f"[green]✓ Model loaded:[/green] {model_id}")
    console.print(f"[dim]Parameters: {model.num_parameters():,}[/dim]")

    return model


def load_tokenizer(model_id: str = DEFAULT_MODEL_ID) -> AutoTokenizer:
    """
    Load and configure the tokenizer for a given model.

    Sets padding_side to 'right' (required by TRL trainers) and
    ensures a pad token is set (some models don't have one by default).
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
    )

    # TRL requires right-side padding
    tokenizer.padding_side = "right"

    # Set pad token if not present (e.g., some older models use EOS as pad)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    console.print(f"[green]✓ Tokenizer loaded.[/green] Vocab size: {tokenizer.vocab_size:,}")
    return tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# LoRA Configuration
# ─────────────────────────────────────────────────────────────────────────────

def get_lora_config(
    rank: int = DEFAULT_LORA_RANK,
    lora_alpha: int = None,
    dropout: float = 0.05,
    target_modules: list = None,
) -> LoraConfig:
    """
    Returns a LoRA configuration for parameter-efficient fine-tuning.

    The target_modules are the attention projection layers where LoRA
    adapters are inserted. These are the most important layers for
    behavioral fine-tuning.

    Args:
        rank:           LoRA rank r. Higher = more expressive, more VRAM.
                        r=8 for T4 (16GB), r=16 for A100 (40GB).
        lora_alpha:     Scaling factor. Convention: 2x rank. Default: 2*rank.
        dropout:        LoRA dropout for regularization.
        target_modules: Attention layers to apply LoRA to. If None, uses
                        standard Qwen/LLaMA attention layers.

    Returns:
        LoraConfig object.
    """
    if lora_alpha is None:
        lora_alpha = rank * 2

    if target_modules is None:
        # Standard attention projection layers for Qwen2, LLaMA3, Mistral
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=rank,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=dropout,
        bias="none",
        # DPO note: 'modules_to_save' can be set to ["embed_tokens", "lm_head"]
        # if you want to also train the embedding layer during DPO
    )

    console.print(
        f"[green]✓ LoRA config:[/green] r={rank}, alpha={lora_alpha}, "
        f"modules={target_modules}"
    )
    return config


def apply_lora(model, lora_config: LoraConfig):
    """
    Wrap a model with LoRA adapters and print trainable parameter stats.
    """
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Load a previously saved LoRA adapter
# ─────────────────────────────────────────────────────────────────────────────

def load_peft_model(base_model_id: str, adapter_path: str) -> PeftModel:
    """
    Load a LoRA adapter on top of a base model.
    Used for continuing training from a checkpoint or for inference.

    Args:
        base_model_id:  HuggingFace model ID of the base model.
        adapter_path:   Local path or HF Hub ID of the LoRA adapter.

    Returns:
        A PeftModel ready for inference or continued training.
    """
    console.print(f"[bold blue]Loading adapter:[/bold blue] {adapter_path}")
    base_model = load_base_model(base_model_id)
    model = PeftModel.from_pretrained(base_model, adapter_path)
    console.print("[green]✓ Adapter loaded.[/green]")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Quick generation helper (used in eval and SL-CAI)
# ─────────────────────────────────────────────────────────────────────────────

def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    do_sample: bool = True,
) -> str:
    """
    Generate a single response from the model given a plain-text prompt.
    Handles tokenization, generation, and decoding automatically.

    Args:
        model:          The model to generate from.
        tokenizer:      The model's tokenizer.
        prompt:         Plain text prompt string.
        max_new_tokens: Maximum tokens to generate.
        temperature:    Sampling temperature. Lower = more deterministic.
        do_sample:      Whether to sample (True) or use greedy decoding (False).

    Returns:
        Generated text string (excluding the input prompt).
    """
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # Decode only the new tokens (not the input prompt)
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
