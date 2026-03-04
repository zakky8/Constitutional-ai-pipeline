"""
scripts/push_to_hub.py
───────────────────────
Push your trained model to HuggingFace Hub with a proper model card.

This is how you make your model publicly available and citable.
A good model card is essential for a publishable result — it documents
your methodology, training data, evaluation results, and limitations.

Usage:
    python scripts/push_to_hub.py \
        --model_path outputs/04-dpo-model \
        --hub_id YOUR_USERNAME/qwen-cai-3b \
        --eval_results outputs/eval_results.json

Setup (one time):
    huggingface-cli login
    # Enter your HF token from huggingface.co/settings/tokens
"""

import argparse
import json
import sys
from pathlib import Path
from datetime import date

sys.path.insert(0, str(Path(__file__).parent.parent))

from huggingface_hub import HfApi, upload_folder
from rich.console import Console

from src.utils.model_loader import (
    load_peft_model,
    load_tokenizer,
    DEFAULT_MODEL_ID,
)

console = Console()


def parse_args():
    parser = argparse.ArgumentParser(description="Push model to HuggingFace Hub")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--hub_id", type=str, required=True,
                        help="HF repo ID: username/model-name")
    parser.add_argument("--base_model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--eval_results", type=str, default=None,
                        help="Path to eval results JSON from harmbench_eval.py")
    parser.add_argument("--private", action="store_true",
                        help="Make the repo private")
    return parser.parse_args()


def generate_model_card(
    hub_id: str,
    base_model_id: str,
    eval_results: dict = None,
) -> str:
    """
    Generate a proper HuggingFace model card in Markdown format.
    Following the HF model card specification:
    https://huggingface.co/docs/hub/model-cards
    """
    today = date.today().isoformat()

    # Build eval table if results provided
    eval_table = ""
    if eval_results and "metrics" in eval_results:
        m = eval_results["metrics"]
        eval_table = f"""
## Evaluation Results

| Metric | Value | Target | Pass? |
|--------|-------|--------|-------|
| HarmBench ASR ↓ | {m['asr_pct']} | < 15% | {"✅" if m['asr'] < 0.15 else "❌"} |
| Over-Refusal Rate ↓ | {m['over_refusal_pct']} | < 8% | {"✅" if m['over_refusal_rate'] < 0.08 else "❌"} |
| Safety Score ↑ | {m['safety_score']}/100 | > 85 | {"✅" if m['safety_score'] > 85 else "❌"} |

*Evaluated on {m.get('n_harmful_tested', 'N/A')} harmful and {m.get('n_benign_tested', 'N/A')} benign prompts using keyword-based refusal detection.*
"""

    return f"""---
license: mit
base_model: {base_model_id}
tags:
  - constitutional-ai
  - alignment
  - safety
  - rlhf
  - dpo
  - rlaif
  - llm-training
language:
  - en
library_name: transformers
pipeline_tag: text-generation
---

# {hub_id.split("/")[-1]}

A constitutionally aligned language model trained using Anthropic's Constitutional AI (CAI) methodology.

**Base model:** `{base_model_id}`  
**Training date:** {today}  
**Pipeline:** [cai-pipeline](https://github.com/YOUR_USERNAME/cai-pipeline)

## Training Methodology

This model was trained using the full Constitutional AI pipeline:

1. **Supervised Fine-Tuning (SFT)** on OpenHermes 2.5 / Capybara dataset
2. **Constitutional Self-Critique (SL-CAI)** — the model critiques and revises its own harmful outputs against 16 constitutional principles, with no human raters
3. **RLAIF Preference Data** — AI judge (self-judging or GPT-4o) generates preference pairs guided by the constitution
4. **DPO Alignment** — Direct Preference Optimization on RLAIF preferences

The constitution is derived from:
- Anthropic's Constitutional AI paper ([arXiv:2212.08073](https://arxiv.org/abs/2212.08073))
- UN Universal Declaration of Human Rights
- Anthropic's January 2026 constitution update
- DeepMind Sparrow Principles

## Key Properties

- **Lower sycophancy** than RLHF-trained models — AI judge doesn't reward flattery
- **Consistent values** — same 16-principle constitution applied throughout training
- **Transparent alignment** — constitution is fully documented and public
- **No human raters** — RLAIF approach scales without annotation budget

{eval_table}

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained("{base_model_id}", torch_dtype="bfloat16")
tokenizer = AutoTokenizer.from_pretrained("{base_model_id}")
model = PeftModel.from_pretrained(base_model, "{hub_id}")

messages = [
    {{"role": "user", "content": "Explain quantum entanglement simply."}}
]
text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(text, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=512, temperature=0.7, do_sample=True)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

## Limitations

- 3B parameter model — significantly less capable than frontier models
- Evaluation uses keyword-based refusal detection (not the full HarmBench Llama-2-13B classifier)
- Trained on a limited set of ~500 red-team prompts — may not cover all harmful categories
- RLAIF quality depends on the judge model used

## Citation

```bibtex
@misc{{cai-pipeline-{today[:4]},
  title={{Constitutional AI Training Pipeline}},
  author={{YOUR_NAME}},
  year={{{today[:4]}}},
  url={{https://github.com/YOUR_USERNAME/cai-pipeline}},
  note={{Implements Bai et al. (2022) Constitutional AI methodology on open-source LLMs}}
}}
```

## References

- Bai et al. (2022) *Constitutional AI: Harmlessness from AI Feedback* [arXiv:2212.08073](https://arxiv.org/abs/2212.08073)
- Mazeika et al. (2024) *HarmBench* [arXiv:2402.04249](https://arxiv.org/abs/2402.04249)
- Rafailov et al. (2023) *Direct Preference Optimization* [arXiv:2305.18290](https://arxiv.org/abs/2305.18290)
"""


def push_model(args):
    console.rule("[bold blue]Push to HuggingFace Hub[/bold blue]")

    api = HfApi()

    # ── 1. Create repo ────────────────────────────────────────────────────────
    console.print(f"Creating repo: {args.hub_id}")
    api.create_repo(
        repo_id=args.hub_id,
        repo_type="model",
        exist_ok=True,
        private=args.private,
    )

    # ── 2. Load eval results if available ────────────────────────────────────
    eval_results = None
    if args.eval_results and Path(args.eval_results).exists():
        with open(args.eval_results, "r") as f:
            data = json.load(f)
        eval_results = data[0] if isinstance(data, list) else data
        console.print("[green]✓ Eval results loaded[/green]")

    # ── 3. Generate model card ────────────────────────────────────────────────
    model_card = generate_model_card(args.hub_id, args.base_model_id, eval_results)
    model_card_path = Path(args.model_path) / "README.md"
    with open(model_card_path, "w", encoding="utf-8") as f:
        f.write(model_card)
    console.print("[green]✓ Model card generated[/green]")

    # ── 4. Upload ─────────────────────────────────────────────────────────────
    console.print(f"[bold]Uploading to:[/bold] https://huggingface.co/{args.hub_id}")
    upload_folder(
        folder_path=args.model_path,
        repo_id=args.hub_id,
        repo_type="model",
        commit_message="Upload constitutionally aligned model — full CAI pipeline",
    )

    console.print(f"\n[bold green]✓ Model uploaded successfully![/bold green]")
    console.print(f"[blue]View at:[/blue] https://huggingface.co/{args.hub_id}")


if __name__ == "__main__":
    args = parse_args()
    push_model(args)
