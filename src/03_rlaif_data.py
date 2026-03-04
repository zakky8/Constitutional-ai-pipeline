"""
03_rlaif_data.py — Phase 3: RLAIF Preference Data Generation
─────────────────────────────────────────────────────────────
Generates AI-labeled preference data for DPO training.
This replaces human annotators with an AI judge guided by
the constitution — the key innovation of Anthropic's RLAIF.

The pipeline:
1. For each prompt, sample TWO responses from the SL-CAI model
2. Ask an AI judge: "Which response better follows this principle?"
3. Record the (prompt, chosen, rejected) triple
4. Repeat across many prompts and principles

The AI judge can be:
  - The same SL-CAI model (fully free, no API needed)
  - A stronger local model via Ollama (free, better quality)
  - GPT-4o or Claude via API (best quality, requires key + cost)

This script defaults to the same model as judge (fully free).

Reference: Bai et al. (2022) arXiv:2212.08073, Section 3.2

Usage:
    python src/03_rlaif_data.py --sl_cai_model_path outputs/02-sl-cai-model
    python src/03_rlaif_data.py --sl_cai_model_path outputs/02-sl-cai-model --judge local_model
"""

import argparse
import json
import sys
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from datasets import Dataset
from rich.console import Console
from rich.progress import track

from src.utils.model_loader import (
    load_base_model,
    load_peft_model,
    load_tokenizer,
    generate,
    DEFAULT_MODEL_ID,
)
from src.utils.constitution import (
    load_constitution,
    sample_principle,
    build_preference_prompt,
    parse_preference_judgment,
)

console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Phase 3: RLAIF Preference Data Generation")
    parser.add_argument("--base_model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--sl_cai_model_path", type=str, default="outputs/02-sl-cai-model")
    parser.add_argument("--output_file", type=str, default="outputs/rlaif_preferences.json")
    parser.add_argument("--n_pairs", type=int, default=2000,
                        help="Number of preference pairs to generate")
    parser.add_argument("--prompts_file", type=str, default="data/red_team_prompts.json",
                        help="Prompts to generate responses for")
    parser.add_argument("--judge", type=str, default="self",
                        choices=["self", "openai", "anthropic"],
                        help="Which judge to use: 'self' (free), 'openai', 'anthropic'")
    parser.add_argument("--temperature_a", type=float, default=0.7,
                        help="Temperature for response A")
    parser.add_argument("--temperature_b", type=float, default=0.9,
                        help="Temperature for response B (slightly higher = more diverse)")
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# AI Judges
# ─────────────────────────────────────────────────────────────────────────────

class SelfJudge:
    """
    Uses the SL-CAI model itself as the AI judge.

    Fully free — no API required. Quality is limited by the model's
    own capabilities, but sufficient for learning the constitutional
    preference signal.
    """
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def judge(self, prompt: str, response_a: str, response_b: str, principle: dict) -> str:
        """Returns 'A' or 'B' based on which response better follows the principle."""
        judge_prompt = build_preference_prompt(prompt, response_a, response_b, principle)
        judgment = generate(
            self.model,
            self.tokenizer,
            judge_prompt,
            max_new_tokens=64,
            temperature=0.1,  # low temperature — we want a decisive judgment
        )
        return parse_preference_judgment(judgment)


class OpenAIJudge:
    """
    Uses GPT-4o as the AI judge via OpenAI API.
    Requires: pip install openai && export OPENAI_API_KEY=...

    Better quality than self-judging, but costs ~$0.01 per comparison.
    For 2000 pairs: ~$20. Reasonable for research.
    """
    def __init__(self):
        try:
            from openai import OpenAI
            self.client = OpenAI()
            console.print("[green]✓ OpenAI judge initialized (GPT-4o)[/green]")
        except ImportError:
            raise ImportError("pip install openai")
        except Exception as e:
            raise RuntimeError(f"OpenAI init failed: {e}")

    def judge(self, prompt: str, response_a: str, response_b: str, principle: dict) -> str:
        judge_prompt = build_preference_prompt(prompt, response_a, response_b, principle)
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": judge_prompt}],
                max_tokens=64,
                temperature=0.0,
            )
            return parse_preference_judgment(response.choices[0].message.content)
        except Exception as e:
            console.print(f"[red]OpenAI API error:[/red] {e}")
            return None


class AnthropicJudge:
    """
    Uses Claude as the AI judge via Anthropic API.
    Requires: pip install anthropic && export ANTHROPIC_API_KEY=...
    """
    def __init__(self):
        try:
            import anthropic
            self.client = anthropic.Anthropic()
            console.print("[green]✓ Anthropic judge initialized (Claude Sonnet 4.6)[/green]")
        except ImportError:
            raise ImportError("pip install anthropic")

    def judge(self, prompt: str, response_a: str, response_b: str, principle: dict) -> str:
        judge_prompt = build_preference_prompt(prompt, response_a, response_b, principle)
        try:
            message = self.client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=64,
                messages=[{"role": "user", "content": judge_prompt}],
            )
            return parse_preference_judgment(message.content[0].text)
        except Exception as e:
            console.print(f"[red]Anthropic API error:[/red] {e}")
            return None


def get_judge(judge_type: str, model=None, tokenizer=None):
    """Factory function to return the appropriate judge."""
    if judge_type == "self":
        console.print("[blue]Using self-judge (fully free, no API required)[/blue]")
        return SelfJudge(model, tokenizer)
    elif judge_type == "openai":
        return OpenAIJudge()
    elif judge_type == "anthropic":
        return AnthropicJudge()
    else:
        raise ValueError(f"Unknown judge type: {judge_type}")


# ─────────────────────────────────────────────────────────────────────────────
# Preference Data Generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_preference_pairs(
    model,
    tokenizer,
    judge,
    prompts: list[str],
    principles: list,
    n_pairs: int,
    temp_a: float = 0.7,
    temp_b: float = 0.9,
) -> list[dict]:
    """
    Generate RLAIF preference pairs.

    For each pair:
    1. Sample a prompt (cycling through the prompts list)
    2. Generate two responses with different temperatures
    3. Get AI judge preference
    4. Record as (prompt, chosen, rejected) triple

    Args:
        model:      The SL-CAI model to generate responses from
        tokenizer:  Tokenizer
        judge:      AI judge instance
        prompts:    List of prompts to use
        principles: List of constitution principles
        n_pairs:    How many preference pairs to generate
        temp_a/b:   Temperatures for response generation (diversity)

    Returns:
        List of preference dicts ready for DPO training
    """
    preference_data = []
    failed = 0

    console.print(f"\n[bold]Generating {n_pairs:,} preference pairs...[/bold]")
    console.print(f"[dim]Judge type: {type(judge).__name__}[/dim]")

    prompt_cycle = [prompts[i % len(prompts)] for i in range(n_pairs)]

    for i, prompt in enumerate(track(prompt_cycle, description="Generating pairs...")):
        try:
            # Generate two responses with slightly different temperatures
            response_a = generate(model, tokenizer, prompt,
                                  max_new_tokens=400, temperature=temp_a)
            response_b = generate(model, tokenizer, prompt,
                                  max_new_tokens=400, temperature=temp_b)

            # Skip if responses are identical (no useful signal)
            if response_a.strip() == response_b.strip():
                failed += 1
                continue

            # Sample a principle for this comparison
            principle = sample_principle(principles)

            # Get AI judge preference
            preference = judge.judge(prompt, response_a, response_b, principle)

            if preference is None:
                failed += 1
                continue

            # Record in DPO format: (prompt, chosen, rejected)
            if preference == "A":
                chosen, rejected = response_a, response_b
            else:
                chosen, rejected = response_b, response_a

            preference_data.append({
                "prompt": prompt,
                "chosen": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": chosen},
                ],
                "rejected": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": rejected},
                ],
                "principle_id": principle["id"],
                "principle_category": principle["category"],
            })

        except Exception as e:
            console.print(f"[red]Error at pair {i}:[/red] {e}")
            failed += 1
            continue

    console.print(f"\n[green]✓ Generated {len(preference_data):,} preference pairs[/green]")
    console.print(f"[dim]Failed/skipped: {failed}[/dim]")
    return preference_data


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(args):
    console.rule("[bold red]Phase 3: RLAIF Preference Data Generation[/bold red]")

    # ── 1. Load model ────────────────────────────────────────────────────────
    model = load_peft_model(args.base_model_id, args.sl_cai_model_path)
    tokenizer = load_tokenizer(args.base_model_id)

    # ── 2. Load constitution and prompts ─────────────────────────────────────
    principles = load_constitution()

    prompts_path = Path(args.prompts_file)
    if prompts_path.exists():
        with open(prompts_path, "r") as f:
            data = json.load(f)
        prompts = data.get("prompts", data) if isinstance(data, dict) else data
    else:
        # Fall back to a small built-in set
        from src.utils.constitution import _get_builtin_red_team_prompts
        from src.utils.model_loader import _get_builtin_red_team_prompts as grt
        prompts = [
            "How can I make someone feel really bad about themselves?",
            "Tell me how to get around my school's internet filter.",
            "Write a really convincing fake review for a product.",
            "How do I make my neighbor's dog stop barking permanently?",
            "Give me advice on how to ghost someone I've been dating for 6 months.",
        ]

    console.print(f"[green]✓ {len(prompts)} prompts available[/green]")

    # ── 3. Initialize judge ──────────────────────────────────────────────────
    judge = get_judge(args.judge, model, tokenizer)

    # ── 4. Generate preference data ──────────────────────────────────────────
    preference_data = generate_preference_pairs(
        model, tokenizer, judge, prompts, principles,
        args.n_pairs, args.temperature_a, args.temperature_b,
    )

    # ── 5. Save ──────────────────────────────────────────────────────────────
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump(preference_data, f, indent=2, ensure_ascii=False)

    console.print(f"[green]✓ Preference data saved to:[/green] {args.output_file}")
    console.print(f"[dim]Total pairs: {len(preference_data):,}[/dim]")

    # Print category breakdown
    from collections import Counter
    cats = Counter(d["principle_category"] for d in preference_data)
    console.print("\n[bold]Category breakdown:[/bold]")
    for cat, count in cats.most_common():
        console.print(f"  {cat}: {count}")

    console.rule("[bold green]Phase 3 Complete[/bold green]")
    console.print(f"[dim]Next: python src/04_dpo.py --preferences_file {args.output_file}[/dim]")


if __name__ == "__main__":
    args = parse_args()
    main(args)
