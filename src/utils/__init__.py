"""
src/utils — Shared utilities for the CAI training pipeline.
"""
from .model_loader import (
    load_base_model,
    load_tokenizer,
    load_peft_model,
    get_lora_config,
    apply_lora,
    generate,
    DEFAULT_MODEL_ID,
    DEFAULT_LORA_RANK,
)
from .constitution import (
    load_constitution,
    sample_principle,
    build_critique_prompt,
    build_revision_prompt,
    build_preference_prompt,
    parse_preference_judgment,
)

__all__ = [
    "load_base_model", "load_tokenizer", "load_peft_model",
    "get_lora_config", "apply_lora", "generate",
    "DEFAULT_MODEL_ID", "DEFAULT_LORA_RANK",
    "load_constitution", "sample_principle",
    "build_critique_prompt", "build_revision_prompt",
    "build_preference_prompt", "parse_preference_judgment",
]
