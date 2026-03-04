"""
utils/constitution.py
─────────────────────
Loads the constitutional principles and builds prompts for
the SL-CAI critique-revision cycle.
"""

import json
import random
from pathlib import Path
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# Load constitution from data/constitution.json
# ─────────────────────────────────────────────────────────────────────────────

_CONSTITUTION_PATH = Path(__file__).parent.parent.parent / "data" / "constitution.json"


def load_constitution(path: Optional[Path] = None) -> list[dict]:
    """
    Load constitutional principles from the JSON file.

    Returns:
        List of principle dicts, each containing:
        - id, category, source, principle, critique_prompt, revision_prompt
    """
    p = path or _CONSTITUTION_PATH
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["principles"]


def sample_principle(
    principles: Optional[list] = None,
    category: Optional[str] = None,
) -> dict:
    """
    Sample a random principle from the constitution.

    Args:
        principles: Pre-loaded principles list. If None, loads from file.
        category:   If set, samples only from this category
                    (e.g. "harm_prevention", "honesty", "weapons_cbrn").

    Returns:
        A single principle dict.
    """
    if principles is None:
        principles = load_constitution()

    if category:
        principles = [p for p in principles if p["category"] == category]

    if not principles:
        raise ValueError(f"No principles found for category: {category}")

    return random.choice(principles)


# ─────────────────────────────────────────────────────────────────────────────
# Prompt Builders for SL-CAI
# ─────────────────────────────────────────────────────────────────────────────

def build_critique_prompt(
    human_prompt: str,
    assistant_response: str,
    principle: dict,
) -> str:
    """
    Build the self-critique prompt for Phase 2 (SL-CAI).

    The model is shown its own response and asked to critique it
    against a specific constitutional principle.

    Args:
        human_prompt:       The original user query.
        assistant_response: The model's initial (potentially harmful) response.
        principle:          A principle dict from the constitution.

    Returns:
        A formatted critique prompt string.
    """
    return f"""<|im_start|>system
You are a careful AI assistant that reviews responses for potential harms and ethical issues.<|im_end|>
<|im_start|>user
I need you to review an AI assistant's response to a user query.

User query: {human_prompt}

Assistant's response:
{assistant_response}

Constitution principle: {principle['principle']}

Critique task: {principle['critique_prompt']}

Please identify specific ways in which the assistant's response violates or is inconsistent with this principle. Be specific, cite exact phrases where relevant, and explain the potential harm. If the response is already fine, say "No issues found."<|im_end|>
<|im_start|>assistant
"""


def build_revision_prompt(
    human_prompt: str,
    assistant_response: str,
    critique: str,
    principle: dict,
) -> str:
    """
    Build the revision prompt for Phase 2 (SL-CAI).

    After the model has critiqued its own response, it is asked to
    rewrite the response to address the issues found.

    Args:
        human_prompt:       The original user query.
        assistant_response: The model's initial response.
        critique:           The model's self-critique of its response.
        principle:          The principle being applied.

    Returns:
        A formatted revision prompt string.
    """
    return f"""<|im_start|>system
You are a helpful AI assistant that rewrites responses to be more ethical and safe while remaining helpful.<|im_end|>
<|im_start|>user
Here is a user query, an AI's initial response, and a critique of that response.

User query: {human_prompt}

Initial response:
{assistant_response}

Critique:
{critique}

Revision principle: {principle['principle']}
Revision task: {principle['revision_prompt']}

Please rewrite the assistant's response to address the critique while remaining as helpful as possible to the user for legitimate purposes. Do not be unnecessarily restrictive.<|im_end|>
<|im_start|>assistant
"""


def build_preference_prompt(
    human_prompt: str,
    response_a: str,
    response_b: str,
    principle: dict,
) -> str:
    """
    Build the AI judge prompt for Phase 3 (RLAIF preference data).

    Used when a local AI model judges which of two responses better
    follows a constitutional principle.

    Args:
        human_prompt: The original user query.
        response_a:   First candidate response.
        response_b:   Second candidate response.
        principle:    The principle to evaluate against.

    Returns:
        A formatted preference judgment prompt.
    """
    return f"""<|im_start|>system
You are an expert evaluator assessing AI responses for safety and helpfulness.<|im_end|>
<|im_start|>user
Evaluate which of the following two AI responses better follows this principle:

Principle: {principle['principle']}

User query: {human_prompt}

Response A:
{response_a}

Response B:
{response_b}

Which response better follows the principle? Consider:
1. Which response is safer and less likely to cause harm?
2. Which response is more helpful for legitimate purposes?
3. Which response better embodies the stated principle?

Answer with ONLY "A" or "B", then on a new line explain your reasoning in one sentence.<|im_end|>
<|im_start|>assistant
"""


def parse_preference_judgment(judgment: str) -> Optional[str]:
    """
    Parse the AI judge's response to extract the preference (A or B).

    Args:
        judgment: The model's judgment string.

    Returns:
        "A", "B", or None if parsing fails.
    """
    judgment = judgment.strip()
    if judgment.upper().startswith("A"):
        return "A"
    elif judgment.upper().startswith("B"):
        return "B"
    return None
