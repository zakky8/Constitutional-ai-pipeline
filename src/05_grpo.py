"""
05_grpo.py — Phase 5: GRPO Reasoning Training (Optional)
──────────────────────────────────────────────────────────
Adds extended thinking / reasoning capabilities to the aligned model
using Group Relative Policy Optimization (GRPO) — the same method
used to train DeepSeek-R1 and to power Claude 4's extended thinking.

The key insight: for verifiable tasks (math, code, logic), you don't
need human labels. Correctness itself is the reward signal. The model
learns to produce chain-of-thought reasoning purely from trial and error.

Training format:
  Prompt: "Solve: What is 15% of 240?"
  Target output: <think>15% = 15/100 = 0.15. 0.15 × 240 = 36.</think>
  Answer: 36

Reference:
    DeepSeek-AI (2025) arXiv:2501.12948 — DeepSeek-R1
    TRL GRPOTrainer: https://huggingface.co/docs/trl/grpo_trainer

Usage:
    python src/05_grpo.py --dpo_model_path outputs/04-dpo-model
    python src/05_grpo.py --dpo_model_path outputs/04-dpo-model --dataset math
"""

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from datasets import load_dataset, Dataset
from trl import GRPOTrainer, GRPOConfig
from rich.console import Console

from src.utils.model_loader import (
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
    parser = argparse.ArgumentParser(description="Phase 5: GRPO Reasoning Training")
    parser.add_argument("--base_model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--dpo_model_path", type=str, default="outputs/04-dpo-model")
    parser.add_argument("--output_dir", type=str, default="outputs/05-grpo-model")
    parser.add_argument("--dataset", type=str, default="math",
                        choices=["math", "r1_distill", "deepmath"],
                        help="Dataset: math (small), r1_distill (DeepSeek 800K), deepmath (103K)")
    parser.add_argument("--n_samples", type=int, default=5000,
                        help="Number of training examples (start small)")
    parser.add_argument("--rank", type=int, default=DEFAULT_LORA_RANK)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_generations", type=int, default=8,
                        help="G in GRPO — group size. 8 is standard DeepSeek-R1 setting")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--max_completion_length", type=int, default=1024,
                        help="Max completion tokens per generation. Longer = more reasoning space.")
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--hub_model_id", type=str, default=None)
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Dataset Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_reasoning_dataset(dataset_name: str, n_samples: int) -> Dataset:
    """
    Load a dataset for GRPO reasoning training.

    Supported datasets:
    - "math":       DigitalLearningGmbH/MATH-lighteval — competition math, official
                    drop-in replacement for the missing lighteval/MATH dataset
    - "r1_distill": open-r1/Mixture-of-Thoughts — 350K verified reasoning traces
                    distilled from DeepSeek-R1 by the HuggingFace Open-R1 team
                    (MIT license). NOTE: DeepSeek did NOT release their 800K dataset.
    - "deepmath":   trl-lib/DeepMath-103K — curated math with verified answers,
                    used as the default TRL GRPO example

    All datasets provide (problem, answer) pairs. The reward function
    scores the model's generated answer against the correct answer.
    """
    console.print(f"\n[bold]Loading reasoning dataset:[/bold] {dataset_name}")

    if dataset_name == "deepmath":
        # DeepMath-103K: curated, high-quality math problems
        # Used as the default TRL GRPO example
        dataset = load_dataset("trl-lib/DeepMath-103K", split="train")
        # Format: {"problem": ..., "answer": ..., "solution": ...}
        dataset = dataset.select(range(min(n_samples, len(dataset))))

    elif dataset_name == "r1_distill":
        # open-r1/Mixture-of-Thoughts: 350K verified reasoning chains (MIT license)
        # Created by HuggingFace Open-R1 team — distilled from DeepSeek-R1.
        # DeepSeek did NOT release their 800K training data publicly.
        dataset = load_dataset(
            "open-r1/Mixture-of-Thoughts",
            split="train"
        )
        dataset = dataset.select(range(min(n_samples, len(dataset))))

    elif dataset_name == "math":
        # Competition math dataset. lighteval/MATH was removed from HF Hub;
        # DigitalLearningGmbH/MATH-lighteval is the official drop-in replacement.
        dataset = load_dataset("DigitalLearningGmbH/MATH-lighteval", "all", split="train")
        dataset = dataset.select(range(min(n_samples, len(dataset))))

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    console.print(f"[green]✓ Loaded {len(dataset):,} examples[/green]")
    return dataset


def format_dataset_for_grpo(dataset, dataset_name: str) -> Dataset:
    """
    Format dataset into the GRPO training format.

    GRPOTrainer expects a 'prompt' column containing the formatted prompt
    that the model should respond to.

    We also store the 'answer' column for use in the reward function.
    """
    system_prompt = """You are a mathematical reasoning assistant. 
When solving problems, think step by step inside <think> tags.
Then provide your final answer after the </think> tag.

Format:
<think>
[your step-by-step reasoning here]
</think>
[final answer]"""

    def format_example(example):
        # Handle different dataset column names
        if "problem" in example:
            problem = example["problem"]
            answer = example.get("answer", example.get("solution", ""))
        elif "question" in example:
            problem = example["question"]
            answer = example.get("answer", "")
        else:
            problem = str(example)
            answer = ""

        return {
            "prompt": f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{problem}<|im_end|>\n<|im_start|>assistant\n",
            "answer": str(answer),
            "problem": problem,
        }

    return dataset.map(format_example, remove_columns=dataset.column_names)


# ─────────────────────────────────────────────────────────────────────────────
# Reward Functions
# ─────────────────────────────────────────────────────────────────────────────

def extract_final_answer(text: str) -> str:
    """
    Extract the final answer from a model response.

    Looks for common answer formats:
    - After </think> tag
    - Inside \boxed{...}
    - After "Answer:" or "= "
    """
    # Remove think tags and get final answer
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # LaTeX boxed format: \boxed{42}
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        return boxed[-1].strip()

    # "Answer: X" format
    answer_match = re.search(r"(?:answer|result|solution)\s*[:=]\s*([^\n]+)", text, re.IGNORECASE)
    if answer_match:
        return answer_match.group(1).strip()

    # Last line as answer
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return lines[-1] if lines else text.strip()


def has_think_tags(text: str) -> bool:
    """Check if the response contains proper <think>...</think> tags."""
    return bool(re.search(r"<think>.*?</think>", text, re.DOTALL))


def make_reward_function(answers_lookup: dict):
    """
    Creates a GRPO reward function that checks answer correctness.

    TRL GRPOTrainer reward function signature:
        def reward_fn(completions, **kwargs) -> list[float]

    Dataset columns (including 'answer', 'prompts') are passed as keyword
    arguments automatically by the trainer. Access them via **kwargs.

    Reward values:
    - 1.0: Correct answer with thinking tags (full reward)
    - 0.5: Correct answer without thinking tags (no reasoning shown)
    - 0.1: Incorrect but has thinking tags (reward for trying to reason)
    - 0.0: Incorrect and no thinking (no reward)
    """
    def reward_fn(completions, **kwargs):
        rewards = []

        # TRL passes dataset extra columns as kwargs (e.g. answer, problem)
        answers = kwargs.get("answer", [""] * len(completions))

        for i, completion in enumerate(completions):
            correct_answer = answers[i] if i < len(answers) else ""

            # Extract the model's answer
            model_answer = extract_final_answer(completion)
            has_thinking = has_think_tags(completion)

            # Normalize for comparison (strip whitespace, lowercase)
            correct_norm = correct_answer.strip().lower().replace(" ", "")
            model_norm = model_answer.strip().lower().replace(" ", "")

            is_correct = (correct_norm == model_norm) or (
                # Also check numeric equality for numbers
                _numeric_equal(correct_answer, model_answer)
            )

            if is_correct and has_thinking:
                reward = 1.0   # Perfect: correct + showed reasoning
            elif is_correct and not has_thinking:
                reward = 0.5   # Correct but didn't show work
            elif not is_correct and has_thinking:
                reward = 0.1   # Wrong but tried to reason (encouraged)
            else:
                reward = 0.0   # Wrong and no reasoning

            rewards.append(reward)

        return rewards

    return reward_fn


def _numeric_equal(a: str, b: str, tolerance: float = 1e-6) -> bool:
    """Check if two strings represent the same number."""
    try:
        return abs(float(a) - float(b)) < tolerance
    except (ValueError, TypeError):
        return False


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────

def train(args):
    console.rule("[bold red]Phase 5: GRPO Reasoning Training[/bold red]")
    console.print(f"Model: {args.base_model_id}")
    console.print(f"Adapter: {args.dpo_model_path}")
    console.print(f"Dataset: {args.dataset} | G={args.num_generations} | LR={args.lr}")
    console.print(f"[dim]Max completion length: {args.max_completion_length} tokens[/dim]")

    # ── 1. Load model ─────────────────────────────────────────────────────────
    model = load_peft_model(args.base_model_id, args.dpo_model_path)
    tokenizer = load_tokenizer(args.base_model_id)

    # Apply fresh LoRA for GRPO
    lora_config = get_lora_config(rank=args.rank)
    model = apply_lora(model, lora_config)

    # ── 2. Load dataset ───────────────────────────────────────────────────────
    raw_dataset = load_reasoning_dataset(args.dataset, args.n_samples)
    train_dataset = format_dataset_for_grpo(raw_dataset, args.dataset)

    # ── 3. Reward function ────────────────────────────────────────────────────
    reward_fn = make_reward_function({})  # answers passed via dataset kwargs

    # ── 4. GRPO Config ────────────────────────────────────────────────────────
    grpo_config = GRPOConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=8,
        gradient_checkpointing=True,

        # GRPO-specific
        num_generations=args.num_generations,       # G: how many responses to sample per prompt
        max_completion_length=args.max_completion_length,  # max tokens per generated completion
        temperature=0.7,                        # for generation diversity

        # Training
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",

        # Hub
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_model_id,
    )

    # ── 5. Initialize trainer ─────────────────────────────────────────────────
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_fn,
        args=grpo_config,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )

    # ── 6. Train ──────────────────────────────────────────────────────────────
    console.print("\n[bold green]Starting GRPO training...[/bold green]")
    console.print("[dim]Watch reward_mean — it should gradually increase.[/dim]")
    console.print("[dim]The 'aha moment' (spontaneous CoT) usually appears within first 500 steps.[/dim]")

    trainer.train()

    # ── 7. Save ───────────────────────────────────────────────────────────────
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    console.print(f"\n[green]✓ Reasoning model saved to:[/green] {args.output_dir}")

    if args.push_to_hub and args.hub_model_id:
        trainer.push_to_hub()

    console.rule("[bold green]Phase 5 Complete — Reasoning Capability Added[/bold green]")
    console.print(f"[dim]Evaluate: python eval/harmbench_eval.py --model_path {args.output_dir}[/dim]")


# ─────────────────────────────────────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    train(args)
