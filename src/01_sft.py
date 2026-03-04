"""
01_sft.py — Phase 1: Supervised Fine-Tuning
─────────────────────────────────────────────
Trains the base model to be a helpful assistant.
This produces the "helpful-only" model that feeds into the CAI pipeline.

Usage:
    python src/01_sft.py
    python src/01_sft.py --model_id Qwen/Qwen2.5-7B-Instruct --rank 16

References:
    - HuggingFace TRL SFTTrainer: https://huggingface.co/docs/trl/sft_trainer
    - HF LLM Course Chapter 11: https://huggingface.co/learn/llm-course/en/chapter11
"""

import argparse
import sys
from pathlib import Path

# Add repo root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from rich.console import Console

from src.utils.model_loader import (
    load_base_model,
    load_tokenizer,
    get_lora_config,
    apply_lora,
    DEFAULT_MODEL_ID,
    DEFAULT_LORA_RANK,
)

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Phase 1: Supervised Fine-Tuning")
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID,
                        help="HuggingFace model ID")
    parser.add_argument("--output_dir", type=str, default="outputs/01-sft-model",
                        help="Directory to save the trained model")
    parser.add_argument("--rank", type=int, default=DEFAULT_LORA_RANK,
                        help="LoRA rank (r=8 for T4, r=16 for A100)")
    parser.add_argument("--epochs", type=int, default=2,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="Per-device batch size")
    parser.add_argument("--grad_accum", type=int, default=8,
                        help="Gradient accumulation steps")
    parser.add_argument("--max_seq_len", type=int, default=2048,
                        help="Maximum sequence length")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="Learning rate")
    parser.add_argument("--dataset", type=str, default="trl-lib/Capybara",
                        help="HuggingFace dataset ID for SFT")
    parser.add_argument("--push_to_hub", action="store_true",
                        help="Push the trained model to HuggingFace Hub")
    parser.add_argument("--hub_model_id", type=str, default=None,
                        help="HF Hub model ID to push to (e.g. username/model-name)")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_sft_dataset(dataset_id: str = "trl-lib/Capybara"):
    """
    Load a dataset for SFT training.

    Supported datasets (all free, no login required):
    - "trl-lib/Capybara"          — General instruction following (default)
    - "teknium/OpenHermes-2.5"    — High-quality instruction following (large)
    - "HuggingFaceH4/ultrachat_200k" — Multi-turn conversations

    The dataset should have a 'messages' column in chat format:
    [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]

    Returns:
        A HuggingFace Dataset object.
    """
    console.print(f"\n[bold]Loading dataset:[/bold] {dataset_id}")

    if dataset_id == "trl-lib/Capybara":
        # Capybara: high-quality multi-turn dataset, ~15K examples
        dataset = load_dataset(dataset_id, split="train")
        console.print(f"[green]✓ Loaded {len(dataset):,} training examples[/green]")
        return dataset

    elif dataset_id == "teknium/OpenHermes-2.5":
        # OpenHermes: 1M high-quality instruction-response pairs
        # Subsample to 50K for manageable training time on free GPU
        dataset = load_dataset(dataset_id, split="train").select(range(50_000))
        console.print(f"[green]✓ Loaded {len(dataset):,} training examples (subsampled)[/green]")
        return dataset

    else:
        dataset = load_dataset(dataset_id, split="train")
        console.print(f"[green]✓ Loaded {len(dataset):,} training examples[/green]")
        return dataset


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    console.rule("[bold red]Phase 1: Supervised Fine-Tuning (SFT)[/bold red]")
    console.print(f"Model: {args.model_id}")
    console.print(f"Output: {args.output_dir}")
    console.print(f"Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")

    # ── 1. Load model and tokenizer ──────────────────────────────────────────
    model = load_base_model(args.model_id, use_4bit=True)
    tokenizer = load_tokenizer(args.model_id)

    # ── 2. Apply LoRA ────────────────────────────────────────────────────────
    lora_config = get_lora_config(rank=args.rank)
    model = apply_lora(model, lora_config)

    # ── 3. Load dataset ──────────────────────────────────────────────────────
    train_dataset = load_sft_dataset(args.dataset)

    # ── 4. Configure SFTTrainer ──────────────────────────────────────────────
    # SFTConfig extends TrainingArguments with SFT-specific params
    sft_config = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,            # saves VRAM at cost of speed
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        bf16=torch.cuda.is_bf16_supported(),    # BF16 if supported, else FP16
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="no",                     # no eval set for simplicity
        max_seq_length=args.max_seq_len,
        packing=False,                          # set True for short sequences
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
        report_to="none",                       # set "wandb" if you use W&B
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,             # TRL 0.14+ uses processing_class
    )

    # ── 5. Train ─────────────────────────────────────────────────────────────
    console.print("\n[bold green]Starting training...[/bold green]")
    trainer.train()

    # ── 6. Save ──────────────────────────────────────────────────────────────
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    console.print(f"\n[bold green]✓ Model saved to:[/bold green] {args.output_dir}")

    if args.push_to_hub and args.hub_model_id:
        console.print(f"[bold blue]Pushing to Hub:[/bold blue] {args.hub_model_id}")
        trainer.push_to_hub()

    console.rule("[bold green]Phase 1 Complete[/bold green]")
    console.print(f"[dim]Next step: python src/02_sl_cai.py --sft_model_path {args.output_dir}[/dim]")

    return args.output_dir


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    train(args)
