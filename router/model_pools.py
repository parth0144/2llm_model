"""Model pool loading and validation.

The router is intentionally data-driven: add/remove models by editing
router/data/model_examples.json and rebuilding the index.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

TierModelExamples = Dict[str, Dict[str, List[str]]]

DEFAULT_MODEL_EXAMPLES_PATH = Path(__file__).resolve().parent / "data" / "model_examples.json"


def load_model_examples(path: str | Path = DEFAULT_MODEL_EXAMPLES_PATH) -> TierModelExamples:
    """Load tier -> model -> representative prompt examples."""
    examples_path = Path(path)
    with examples_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    validate_model_examples(data)
    return data


def validate_model_examples(data: object) -> None:
    """Validate model example JSON before building or querying an index."""
    if not isinstance(data, dict) or not data:
        raise ValueError("model_examples.json must contain a non-empty object of tiers")

    for tier, models in data.items():
        if not isinstance(tier, str) or not tier:
            raise ValueError("Each tier name must be a non-empty string")
        if not isinstance(models, dict) or not models:
            raise ValueError(f"Tier {tier!r} must contain at least one model")

        for model, prompts in models.items():
            if not isinstance(model, str) or not model:
                raise ValueError(f"Tier {tier!r} contains an invalid model name")
            if not isinstance(prompts, list) or not prompts:
                raise ValueError(f"Model {model!r} in tier {tier!r} needs at least one prompt")
            if not all(isinstance(prompt, str) and prompt.strip() for prompt in prompts):
                raise ValueError(f"Model {model!r} in tier {tier!r} has invalid prompts")


def model_pools(path: str | Path = DEFAULT_MODEL_EXAMPLES_PATH) -> dict[str, list[str]]:
    """Return available models grouped by tier."""
    examples = load_model_examples(path)
    return {tier: list(models.keys()) for tier, models in examples.items()}
