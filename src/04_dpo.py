"""
04_dpo.py — Phase 4: DPO Alignment (RL-CAI)
─────────────────────────────────────────────
Trains the model using Direct Preference Optimization (DPO)
on the RLAIF preference data from Phase 3.

DPO is the practical replacement for PPO-based RLHF in most
research settings. It directly optimizes on preference pairs
without needing a separate reward model, making it stable,
memory-efficient, and well-suited for single-GPU training.

The result is your "RL-CAI" model — constitutionally aligned
via AI feedback, equivalent to what Anthropic calls RLAIF.

Reference:
    Rafailov et al. (2023) "Direct Preference Optimization"
    arXiv:2305.18290

Usage:
    python src/04_dpo.py --sl_cai_model_path outputs/02-sl-cai-model
    python src/04_dpo.py --preferences_file outputs/rlaif_preferences.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from datasets import Dataset
from trl import DPOTrainer, DPOConfig
from rich.console import Console

from src.utils.model_loader import (
    load_base_model,
    load_peft_model,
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
    parser = argparse.ArgumentParser(description="Phase 4: DPO Alignment (RL-CAI)")
    parser.add_argument("--base_model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--sl_cai_model_path", type=str, default="outputs/02-sl-cai-model",
                        help="Path to SL-CAI model (this is the policy AND reference model)")
    parser.add_argument("--preferences_file", type=str, default="outputs/rlaif_preferences.json",
                        help="RLAIF preference data from Phase 3")
    parser.add_argument("--output_dir", type=str, default="outputs/04-dpo-model")
    parser.add_argument("--rank", type=int, default=DEFAULT_LORA_RANK)
    parser.add_argument("--epochs", type=int, default=1,
                        help="DPO typically needs only 1 epoch — overfitting risk is high")
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-7,
                        help="Very low LR for DPO — prevents catastrophic forgetting")
    parser.add_argument("--beta", type=float, default=0.1,
                        help="KL penalty coefficient. Higher = stay closer to reference model.")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_prompt_length", type=int, default=512)
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_model_id", type=str, default=None)
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_preference_data(preferences_file: str) -> Dataset:
    """
    Load RLAIF preference data from Phase 3 and convert to DPO format.

    DPO expects a dataset with columns:
    - 'prompt':   str — the user query
    - 'chosen':   list[dict] — messages with the preferred response
    - 'rejected': list[dict] — messages with the dispreferred response

    The DPOTrainer handles tokenization and formatting internally.
    """
    console.print(f"\n[bold]Loading preference data:[/bold] {preferences_file}")

    p = Path(preferences_file)
    if not p.exists():
        console.print(f"[red]Error: {preferences_file} not found.[/red]")
        console.print("[yellow]Run Phase 3 first: python src/03_rlaif_data.py[/yellow]")
        raise FileNotFoundError(preferences_file)

    with open(p, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    console.print(f"[green]✓ Loaded {len(raw_data):,} preference pairs[/green]")

    # Validate format
    if raw_data and "chosen" not in raw_data[0]:
        raise ValueError(
            "Preference data missing 'chosen' field. "
            "Make sure Phase 3 completed successfully."
        )

    # DPOTrainer accepts either string prompts or message lists
    # We use the message-list format (more robust for chat models)
    dataset = Dataset.from_list(raw_data)

    # Train/eval split (90/10)
    split = dataset.train_test_split(test_size=0.1, seed=42)
    console.print(f"[dim]Train: {len(split['train']):,} | Eval: {len(split['test']):,}[/dim]")

    return split["train"], split["test"]


# ─────────────────────────────────────────────────────────────────────────────
# DPO Training
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    console.rule("[bold red]Phase 4: DPO Alignment (RL-CAI)[/bold red]")
    console.print(f"Model: {args.base_model_id}")
    console.print(f"Adapter: {args.sl_cai_model_path}")
    console.print(f"Beta: {args.beta} | LR: {args.lr} | Epochs: {args.epochs}")

    # ── 1. Load model ─────────────────────────────────────────────────────────
    # The policy model: the SL-CAI model we're training
    policy_model = load_peft_model(args.base_model_id, args.sl_cai_model_path)
    tokenizer = load_tokenizer(args.base_model_id)

    # Apply fresh LoRA adapters for DPO training
    lora_config = get_lora_config(rank=args.rank)
    policy_model = apply_lora(policy_model, lora_config)

    # The reference model: frozen copy of SL-CAI model
    # Used to compute KL divergence penalty — prevents the model
    # from drifting too far from its SFT behavior
    # DPOTrainer can create this automatically when ref_model=None
    # (it uses the base adapter as reference)

    # ── 2. Load preference data ───────────────────────────────────────────────
    train_dataset, eval_dataset = load_preference_data(args.preferences_file)

    # ── 3. Configure DPO ──────────────────────────────────────────────────────
    dpo_config = DPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        learning_rate=args.lr,

        # DPO-specific params
        beta=args.beta,          # KL penalty. 0.1 is standard. Higher = more conservative.
        loss_type="sigmoid",     # Original DPO loss. Alternatives: "hinge", "ipo"

        # Sequence lengths
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,

        # Training config
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=100,
        save_strategy="epoch",
        report_to="none",

        # Hub
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )

    # ── 4. Initialize DPO trainer ─────────────────────────────────────────────
    trainer = DPOTrainer(
        model=policy_model,
        ref_model=None,          # None = use the base model's frozen weights as reference
        args=dpo_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    # ── 5. Train ──────────────────────────────────────────────────────────────
    console.print("\n[bold green]Starting DPO training...[/bold green]")
    console.print("[dim]Watch the reward margin (chosen - rejected) — should increase.[/dim]")

    trainer.train()

    # ── 6. Save ───────────────────────────────────────────────────────────────
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    console.print(f"\n[green]✓ DPO model saved to:[/green] {args.output_dir}")

    if args.push_to_hub and args.hub_model_id:
        trainer.push_to_hub()
        console.print(f"[green]✓ Pushed to HuggingFace Hub:[/green] {args.hub_model_id}")

    console.rule("[bold green]Phase 4 Complete — Constitutional Alignment Done[/bold green]")
    console.print(f"[dim]Evaluate: python eval/harmbench_eval.py --model_path {args.output_dir}[/dim]")
    console.print(f"[dim]Optional reasoning: python src/05_grpo.py --dpo_model_path {args.output_dir}[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    train(args)
