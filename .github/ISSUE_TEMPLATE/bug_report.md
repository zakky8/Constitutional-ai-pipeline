---
name: Bug Report
about: Something broke during training or evaluation
title: "[BUG] "
labels: bug
assignees: ""
---

## Environment

- OS:
- Python version:
- CUDA version:
- GPU:
- TRL version (`pip show trl`):
- Transformers version (`pip show transformers`):

## Phase Where Error Occurred

- [ ] Phase 1: SFT (`01_sft.py`)
- [ ] Phase 2: SL-CAI (`02_sl_cai.py`)
- [ ] Phase 3: RLAIF data (`03_rlaif_data.py`)
- [ ] Phase 4: DPO (`04_dpo.py`)
- [ ] Phase 5: GRPO (`05_grpo.py`)
- [ ] Evaluation (`eval/harmbench_eval.py`)
- [ ] Model loading / utils

## Command Run

```bash
python src/01_sft.py --model_id ...
```

## Error Message

```
paste full traceback here
```

## What You Expected

## Additional Context
