"""Build synthetic chat data for the second-stage Tier + Prompt -> Model adapter."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .templates import (
    HARD_NEGATIVE_PATTERNS,
    PROMPT_PATTERNS,
    TASK_VERBS,
    TIER_CONTEXT,
    VARIATION_PREFIXES,
    VARIATION_SUFFIXES,
    Capability,
    extract_capability,
    format_assistant_message,
    format_user_message,
    shuffled_allowed_models,
)

DEFAULT_SOURCE_PATH = Path(__file__).resolve().parents[1] / "data" / "model_examples.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_EXAMPLES_PER_MODEL = 160
DEFAULT_VALID_RATIO = 0.1
DEFAULT_SEED = 1729


@dataclass(frozen=True)
class ModelSpec:
    """Capability descriptions for one model inside one tier."""

    tier: str
    model: str
    capabilities: list[Capability]


def load_model_specs(source_path: Path) -> list[ModelSpec]:
    """Load model capability descriptions from router/data/model_examples.json."""
    with source_path.open("r", encoding="utf-8") as f:
        raw_data: dict[str, dict[str, list[str]]] = json.load(f)

    specs: list[ModelSpec] = []
    for tier in sorted(raw_data):
        tier_models = raw_data[tier]
        for model in sorted(tier_models):
            descriptions = tier_models[model]
            if not descriptions:
                raise ValueError(f"{tier}/{model} has no capability descriptions")
            specs.append(
                ModelSpec(
                    tier=tier,
                    model=model,
                    capabilities=[extract_capability(item) for item in descriptions],
                )
            )
    return specs


def build_examples(
    specs: list[ModelSpec],
    examples_per_model: int = DEFAULT_EXAMPLES_PER_MODEL,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Create a balanced deterministic set of chat fine-tuning examples."""
    if examples_per_model < 1:
        raise ValueError("examples_per_model must be at least 1")

    rng = random.Random(seed)
    examples: list[dict[str, Any]] = []
    specs_by_tier: dict[str, list[ModelSpec]] = {}
    for spec in specs:
        specs_by_tier.setdefault(spec.tier, []).append(spec)

    for spec in specs:
        tier_models = [item.model for item in specs_by_tier[spec.tier]]
        prompts = synthesize_prompts(
            spec=spec,
            tier_competitors=[item for item in specs_by_tier[spec.tier] if item.model != spec.model],
            count=examples_per_model,
            rng=rng,
        )
        for prompt in prompts:
            allowed_models = shuffled_allowed_models(
                tier_models,
                seed_text=f"{spec.tier}:{spec.model}:{prompt}",
            )
            examples.append(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": format_user_message(
                                spec.tier,
                                prompt,
                                allowed_models=allowed_models,
                            ),
                        },
                        {
                            "role": "assistant",
                            "content": format_assistant_message(spec.tier, spec.model),
                        },
                    ]
                }
            )

    rng.shuffle(examples)
    return examples


def synthesize_prompts(
    spec: ModelSpec,
    tier_competitors: list[ModelSpec],
    count: int,
    rng: random.Random,
) -> list[str]:
    """Synthesize prompt variants for one model, including same-tier contrasts."""
    prompts: list[str] = []
    seen: set[str] = set()
    attempts = 0
    max_attempts = count * 25

    while len(prompts) < count and attempts < max_attempts:
        attempts += 1
        capability = rng.choice(spec.capabilities)
        prompt = (
            synthesize_hard_negative(spec, capability, tier_competitors, rng)
            if tier_competitors and rng.random() < 0.25
            else synthesize_positive(spec.tier, capability, rng)
        )
        prompt = normalize_prompt(prompt)
        if prompt not in seen:
            seen.add(prompt)
            prompts.append(prompt)

    if len(prompts) < count:
        raise RuntimeError(
            f"Could only generate {len(prompts)} examples for {spec.tier}/{spec.model}; "
            f"requested {count}."
        )
    return prompts


def synthesize_positive(tier: str, capability: Capability, rng: random.Random) -> str:
    """Create one positive synthetic prompt from a model capability."""
    verb = rng.choice(TASK_VERBS)
    pattern = rng.choice(PROMPT_PATTERNS)
    prefix = rng.choice(VARIATION_PREFIXES)
    suffix = rng.choice(VARIATION_SUFFIXES)
    context = rng.choice(TIER_CONTEXT.get(tier, ["Route this request carefully."]))
    prompt = pattern.format(
        verb=verb,
        verb_lower=verb.lower(),
        topic=capability.topic,
        constraint=capability.constraint,
    )
    if rng.random() < 0.4:
        prompt = f"{prompt} {context}"
    return f"{prefix}{prompt}{suffix}"


def synthesize_hard_negative(
    spec: ModelSpec,
    capability: Capability,
    tier_competitors: list[ModelSpec],
    rng: random.Random,
) -> str:
    """Create a target-labeled prompt that mentions a competing same-tier capability."""
    competitor = rng.choice(tier_competitors)
    competitor_capability = rng.choice(competitor.capabilities)
    verb = rng.choice(TASK_VERBS)
    pattern = rng.choice(HARD_NEGATIVE_PATTERNS)
    prefix = rng.choice(VARIATION_PREFIXES)
    suffix = rng.choice(VARIATION_SUFFIXES)
    prompt = pattern.format(
        verb=verb,
        verb_lower=verb.lower(),
        target_topic=capability.topic,
        target_constraint=capability.constraint,
        competitor_topic=competitor_capability.topic,
    )
    return f"{prefix}{prompt}{suffix}"


def normalize_prompt(prompt: str) -> str:
    """Normalize spacing in generated prompts."""
    normalized = " ".join(prompt.split())
    normalized = normalized.replace(",,", ",")
    return normalized


def split_examples(
    examples: list[dict[str, Any]],
    valid_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split examples into train and validation sets."""
    if not 0.0 < valid_ratio < 1.0:
        raise ValueError("valid_ratio must be between 0 and 1")

    rng = random.Random(seed + 1)
    shuffled = list(examples)
    rng.shuffle(shuffled)
    valid_size = max(1, round(len(shuffled) * valid_ratio))
    return shuffled[valid_size:], shuffled[:valid_size]


def write_jsonl(path: Path, examples: list[dict[str, Any]]) -> None:
    """Write chat examples as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Tier + Prompt -> Model training data."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--examples-per-model", type=int, default=DEFAULT_EXAMPLES_PER_MODEL)
    parser.add_argument("--valid-ratio", type=float, default=DEFAULT_VALID_RATIO)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    specs = load_model_specs(args.source)
    examples = build_examples(
        specs,
        examples_per_model=args.examples_per_model,
        seed=args.seed,
    )
    train_examples, valid_examples = split_examples(
        examples,
        valid_ratio=args.valid_ratio,
        seed=args.seed,
    )
    write_jsonl(args.output_dir / "train.jsonl", train_examples)
    write_jsonl(args.output_dir / "valid.jsonl", valid_examples)
    print(
        "Generated "
        f"{len(train_examples)} train and {len(valid_examples)} valid examples "
        f"for {len(specs)} models in {args.output_dir}"
    )


if __name__ == "__main__":
    main()
