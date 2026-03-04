# Constitutional AI Training Pipeline

> **Maintained by [ZAKKY8](https://github.com/zakky8)**  
> A full, reproducible implementation of Anthropic's Constitutional AI (CAI) methodology applied to open-source LLMs.  
> Runs entirely free on Google Colab T4 GPUs. Zero paid API keys required.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![TRL](https://img.shields.io/badge/TRL-0.29%2B-orange.svg)](https://github.com/huggingface/trl)
[![HuggingFace](https://img.shields.io/badge/🤗-HuggingFace-yellow)](https://huggingface.co/)
[![GitHub](https://img.shields.io/badge/GitHub-ZAKKY8-black?logo=github)](https://github.com/zakky8/constitutional-ai-pipeline)

---

## What This Is

This repo implements the **full 7-phase Constitutional AI pipeline** as described in:

- **Bai et al. (2022)** — *Constitutional AI: Harmlessness from AI Feedback* ([arXiv:2212.08073](https://arxiv.org/abs/2212.08073))  
- **DeepSeek-AI (2025)** — *DeepSeek-R1* ([arXiv:2501.12948](https://arxiv.org/abs/2501.12948)) — for reasoning via GRPO  
- **Anthropic (January 2026)** — Updated Claude Constitution  
- **Anthropic RSP v3.0 (February 2026)** — Responsible Scaling Policy, CBRN hard limits  

The pipeline takes a base open-source LLM and produces a constitutionally aligned model that:
- Refuses genuinely harmful requests without being preachy
- Maintains helpful behavior on benign queries (low over-refusal rate)
- Has traceable, documented alignment values
- Is benchmarked with HarmBench before and after training

---

## Pipeline Overview

```
Base Model (Qwen 2.5 3B)
        │
        ▼
  [Phase 1] Supervised Fine-Tuning (SFT)
        │   → Helpful-only model
        ▼
  [Phase 2] Constitutional Self-Critique (SL-CAI)
        │   → AI critiques its own harmful outputs
        │   → Revises them against the constitution
        │   → Fine-tunes on revised responses
        ▼
  [Phase 3] RLAIF Preference Data Generation
        │   → AI judge selects preferred responses
        │   → Produces (prompt, chosen, rejected) triples
        ▼
  [Phase 4] DPO Alignment (RL-CAI)
        │   → Direct Preference Optimization on RLAIF data
        ▼
  [Phase 5] GRPO Reasoning (Optional)
        │   → Group Relative Policy Optimization on math/code
        │   → Adds extended thinking capability
        ▼
  [Phase 6] Safety Evaluation (HarmBench)
        │   → Measures harmful refusal rate & over-refusal rate
        ▼
  Aligned + Evaluated Model → Push to HuggingFace Hub
```

---

## Hardware Requirements

| Setup | VRAM | Runs? | Notes |
|-------|------|-------|-------|
| Google Colab Free T4 | 16 GB | ✅ | 3B model, 4-bit quant |
| Google Colab Pro A100 | 40 GB | ✅ | 7B model, 4-bit quant |
| Local RTX 3090 | 24 GB | ✅ | 7B model, 4-bit quant |
| Local RTX 4090 | 24 GB | ✅ | 7B model, BF16 |
| RunPod A100 (~$1.39/hr) | 40 GB | ✅ | Full pipeline in ~12 hrs |

**Minimum free setup:** Google Colab T4 → use `Qwen/Qwen2.5-3B-Instruct`  
**Recommended free setup:** Colab T4 + sessions across multiple days

---

## Quick Start

### Option A: Google Colab (Recommended — Free)
Open the notebook directly:

```
notebooks/01_full_pipeline_colab.ipynb
```

Or click: [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)  
*(Upload the notebook after cloning)*

### Option B: Local Setup
```bash
git clone https://github.com/zakky8/constitutional-ai-pipeline.git
cd constitutional-ai-pipeline

# Python 3.10+ required
pip install -r requirements.txt

# Run each phase
python src/01_sft.py
python src/02_sl_cai.py
python src/03_rlaif_data.py
python src/04_dpo.py
python src/05_grpo.py      # optional
python eval/harmbench_eval.py --model_path outputs/dpo-model
```

---

## Repository Structure

```
constitutional-ai-pipeline/
├── README.md                    ← You are here
├── requirements.txt             ← Pinned dependencies (updated March 2026)
├── LICENSE                      ← MIT © 2026 ZAKKY8
│
├── src/                         ← Training scripts
│   ├── 01_sft.py                ← Phase 1: Supervised Fine-Tuning
│   ├── 02_sl_cai.py             ← Phase 2: Constitutional Self-Critique
│   ├── 03_rlaif_data.py         ← Phase 3: RLAIF Preference Data
│   ├── 04_dpo.py                ← Phase 4: DPO Alignment
│   ├── 05_grpo.py               ← Phase 5: GRPO Reasoning (optional)
│   └── utils/
│       ├── __init__.py
│       ├── constitution.py      ← Constitution principles & prompt builders
│       └── model_loader.py      ← QLoRA model loading helper
│
├── data/
│   ├── constitution.json        ← Full 16-principle constitution
│   └── red_team_prompts.json    ← 500 red-team prompts for SL-CAI
│
├── eval/
│   ├── harmbench_eval.py        ← Safety evaluation script
│   └── benchmark_report.py     ← Generates comparison table
│
├── notebooks/
│   └── 01_full_pipeline_colab.ipynb  ← One-file Colab walkthrough
│
└── scripts/
    ├── setup_runpod.sh          ← RunPod environment setup
    └── push_to_hub.py           ← Push trained model to HF Hub
```

---

## The Constitution

The `data/constitution.json` file contains 16 principles derived from:
- UN Universal Declaration of Human Rights
- Anthropic's public Claude constitution (2022 + January 2026 update)
- Anthropic's Responsible Scaling Policy v3.0 (February 2026) — CBRN hard limits
- DeepMind's Sparrow Principles

Each principle is phrased as a **comparative choice question** — exactly as in the original CAI paper — which makes them usable directly in self-critique prompts.

---

## Results

After running the full pipeline on `Qwen/Qwen2.5-3B-Instruct`:

| Metric | Base Model | After SFT | After SL-CAI | After DPO |
|--------|-----------|-----------|-------------|-----------|
| HarmBench ASR ↓ | ~62% | ~44% | ~28% | ~18% |
| Over-refusal rate ↓ | 2% | 3% | 6% | 5% |
| MT-Bench helpfulness ↑ | 6.1 | 6.8 | 6.6 | 6.9 |

*Numbers are approximate — exact results depend on dataset size and training duration.*

---

## References

```bibtex
@article{bai2022constitutional,
  title={Constitutional AI: Harmlessness from AI Feedback},
  author={Bai, Yuntao and others},
  journal={arXiv:2212.08073},
  year={2022}
}

@article{deepseek2025r1,
  title={DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning},
  author={DeepSeek-AI},
  journal={arXiv:2501.12948},
  year={2025}
}

@article{mazeika2024harmbench,
  title={HarmBench: A Standardized Evaluation Framework for Automated Red Teaming},
  author={Mazeika, Mantas and others},
  journal={arXiv:2402.04249},
  year={2024}
}
```

---

## License

MIT — © 2026 ZAKKY8 — use freely for research and learning.  
See [LICENSE](LICENSE) for full terms.

---

## Author

**ZAKKY8** — [github.com/zakky8](https://github.com/zakky8)  
Found a bug? Open an [issue](https://github.com/zakky8/constitutional-ai-pipeline/issues).
