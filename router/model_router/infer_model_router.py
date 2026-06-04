"""Inference for the independent Tier + Prompt -> Model MiniCPM adapter."""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from .build_dataset import DEFAULT_SOURCE_PATH
from .templates import STOPWORDS, format_user_message, shuffled_allowed_models

DEFAULT_MODEL_PATH = "MiniCPM5-1B-4bit"
DEFAULT_ADAPTER_PATH = "model_router_adapter"
FALLBACK_EXTRA_STOPWORDS = {
    "answer",
    "model",
    "models",
    "prompt",
    "token",
    "tokens",
}
TECHNICAL_PROMPT_TERMS = {
    "api",
    "auth",
    "authentication",
    "authorization",
    "backend",
    "cache",
    "concurrency",
    "database",
    "debug",
    "distributed",
    "failover",
    "implement",
    "infrastructure",
    "jwt",
    "latency",
    "migration",
    "redis",
    "refactor",
    "reliability",
    "security",
    "sql",
    "system",
    "systems",
}
LANGUAGE_PROMPT_TERMS = {
    "communication",
    "draft",
    "executive",
    "governance",
    "policy",
    "stakeholder",
    "strategy",
    "tone",
    "writing",
}
DEEP_ENGINEERING_TERMS = {
    "auth",
    "authentication",
    "authorization",
    "cache",
    "concurrency",
    "database",
    "distributed",
    "failover",
    "jwt",
    "latency",
    "migration",
    "redis",
    "security",
}


@dataclass
class ModelRoute:
    """Validated second-stage model router output."""

    tier: str
    model: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class MiniCPMModelRouter:
    """MiniCPM MLX LoRA model selector for Tier + Prompt inputs."""

    model_path: str | Path = DEFAULT_MODEL_PATH
    adapter_path: str | Path = DEFAULT_ADAPTER_PATH
    examples_path: str | Path = DEFAULT_SOURCE_PATH
    max_tokens: int = 48
    temperature: float = 0.0
    fallback_on_invalid: bool = True

    def __post_init__(self) -> None:
        try:
            from mlx_lm import generate, load
            from mlx_lm.sample_utils import make_sampler
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "mlx-lm is required for MiniCPM model routing. "
                "Install it with `pip install mlx-lm`."
            ) from exc

        self.model_catalog = load_model_catalog(Path(self.examples_path))
        self.valid_models_by_tier = {
            tier: set(models)
            for tier, models in self.model_catalog.items()
        }
        self.last_raw_output: str | None = None
        self.last_used_fallback = False
        self._generate = generate
        self._make_sampler = make_sampler
        self._model, self._tokenizer = load(
            str(self.model_path),
            adapter_path=str(self.adapter_path),
        )

    def predict_route(self, tier: str, prompt: str) -> ModelRoute:
        """Return the predicted tier and selected model for the original prompt."""
        normalized_tier = tier.strip().lower()
        if not prompt.strip():
            raise ValueError("prompt must be non-empty")
        if normalized_tier not in self.valid_models_by_tier:
            available = ", ".join(sorted(self.valid_models_by_tier))
            raise ValueError(f"Unknown tier {tier!r}. Available tiers: {available}")

        user_message = format_user_message(
            normalized_tier,
            prompt,
            allowed_models=shuffled_allowed_models(
                list(self.model_catalog[normalized_tier].keys()),
                seed_text=f"{normalized_tier}:{prompt}",
            ),
        )
        model_prompt = self._format_prompt(user_message)
        sampler = self._make_sampler(self.temperature)
        output = self._generate(
            self._model,
            self._tokenizer,
            prompt=model_prompt,
            max_tokens=self.max_tokens,
            sampler=sampler,
            verbose=False,
        )
        self.last_raw_output = output
        self.last_used_fallback = False
        try:
            return parse_model_route(
                output,
                expected_tier=normalized_tier,
                valid_models=self.valid_models_by_tier[normalized_tier],
            )
        except ValueError:
            if not self.fallback_on_invalid:
                raise
            self.last_used_fallback = True
            fallback_model = select_fallback_model(
                tier=normalized_tier,
                prompt=prompt,
                model_catalog=self.model_catalog,
            )
            return ModelRoute(tier=normalized_tier, model=fallback_model)

    def predict_model(self, tier: str, prompt: str) -> str:
        """Return only the selected model name for compatibility."""
        return self.predict_route(tier=tier, prompt=prompt).model

    def _format_prompt(self, user_message: str) -> str:
        messages = [{"role": "user", "content": user_message}]
        if hasattr(self._tokenizer, "apply_chat_template"):
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return user_message


def load_model_catalog(path: Path) -> dict[str, dict[str, list[str]]]:
    """Load model capability descriptions by tier from model_examples.json."""
    with path.open("r", encoding="utf-8") as f:
        raw_data: dict[str, dict[str, list[str]]] = json.load(f)
    return raw_data


def parse_model_route(
    text: str,
    expected_tier: str,
    valid_models: set[str],
) -> ModelRoute:
    """Extract and validate a tier/model JSON route from generated text."""
    normalized = text.strip()
    parsed_json = parse_route_json(normalized)
    if parsed_json is not None:
        output_tier = str(parsed_json.get("tier", "")).strip().lower()
        output_model = str(parsed_json.get("model", "")).strip()
        if output_tier != expected_tier:
            raise ValueError(
                f"Adapter emitted tier {output_tier!r}; expected {expected_tier!r}."
            )
        return ModelRoute(
            tier=expected_tier,
            model=parse_model_name(output_model, valid_models),
        )

    # Backward compatibility for older adapters that emitted only the model name.
    return ModelRoute(
        tier=expected_tier,
        model=parse_model_name(normalized, valid_models),
    )


def parse_route_json(text: str) -> dict | None:
    """Parse a JSON object from raw model output if one is present."""
    if not text:
        return None
    candidates = [text]
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.insert(0, text[start : end + 1])

    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


def parse_model_name(text: str, valid_models: set[str]) -> str:
    """Extract an allowed model name from generated text."""
    normalized = text.strip()
    first_line = normalized.splitlines()[0].strip() if normalized else ""
    cleaned = first_line.strip("`'\" .,;:")
    if cleaned in valid_models:
        return cleaned

    lowered_valid = {model.lower(): model for model in valid_models}
    if cleaned.lower() in lowered_valid:
        return lowered_valid[cleaned.lower()]

    lowered_output = normalized.lower()
    for model in sorted(valid_models, key=len, reverse=True):
        if model.lower() in lowered_output:
            return model

    available = ", ".join(sorted(valid_models))
    raise ValueError(
        f"Could not parse a valid model from MiniCPM output: {text!r}. "
        f"Expected one of: {available}"
    )


def select_fallback_model(
    tier: str,
    prompt: str,
    model_catalog: dict[str, dict[str, list[str]]],
) -> str:
    """Select a same-tier model deterministically when generation is invalid."""
    tier_models = model_catalog[tier]
    prompt_terms = tokenize_for_fallback(prompt)
    if not prompt_terms:
        return sorted(tier_models)[0]

    scored: list[tuple[float, str]] = []
    for model, descriptions in tier_models.items():
        capability_text = " ".join(descriptions)
        lowered_capabilities = capability_text.lower()
        capability_terms = tokenize_for_fallback(capability_text)
        overlap = prompt_terms & capability_terms
        score = float(len(overlap))

        # Give a small boost to exact phrase matches from capability descriptions.
        lowered_prompt = prompt.lower()
        for term in capability_terms:
            if len(term) > 5 and term in lowered_prompt:
                score += 0.25

        score += domain_fallback_boost(
            model=model,
            prompt_terms=prompt_terms,
            lowered_capabilities=lowered_capabilities,
        )
        scored.append((score, model))

    return max(scored, key=lambda item: (item[0], item[1]))[1]


def domain_fallback_boost(
    model: str,
    prompt_terms: set[str],
    lowered_capabilities: str,
) -> float:
    """Add conservative domain hints when lexical overlap is too sparse."""
    score = 0.0
    technical_hits = prompt_terms & TECHNICAL_PROMPT_TERMS
    language_hits = prompt_terms & LANGUAGE_PROMPT_TERMS
    deep_engineering_hits = prompt_terms & DEEP_ENGINEERING_TERMS

    if technical_hits:
        if model.startswith("gpt-"):
            score += 1.5
        if any(
            marker in lowered_capabilities
            for marker in (
                "technical",
                "engineering",
                "systems",
                "distributed",
                "authorization",
                "security",
                "coding",
                "backend",
                "concurrency",
                "migration",
                "reliability",
                "infrastructure",
            )
        ):
            score += 1.0

    if deep_engineering_hits and any(
        marker in lowered_capabilities
        for marker in (
            "hardest",
            "rigorous",
            "difficult",
            "authorization",
            "distributed",
            "concurrency",
            "critical migrations",
            "technical reasoning",
        )
    ):
        score += 1.5

    if language_hits:
        if model.startswith("claude-"):
            score += 1.25
        if any(
            marker in lowered_capabilities
            for marker in (
                "writing",
                "policy",
                "governance",
                "stakeholder",
                "human",
                "ethical",
                "communication",
                "nuanced",
            )
        ):
            score += 1.0

    return score


def tokenize_for_fallback(text: str) -> set[str]:
    """Tokenize text for simple same-tier capability matching."""
    return {
        token.lower().strip("._-")
        for token in re.findall(r"[A-Za-z][A-Za-z0-9@._-]*", text)
        if len(token) > 2
        and token.lower().strip("._-") not in STOPWORDS
        and token.lower().strip("._-") not in FALLBACK_EXTRA_STOPWORDS
    }


def predict_route(tier: str, prompt: str) -> ModelRoute:
    """Convenience API for one-off tier + model predictions."""
    return MiniCPMModelRouter().predict_route(tier=tier, prompt=prompt)


def predict_model(tier: str, prompt: str) -> str:
    """Convenience API for one-off model-router predictions."""
    return predict_route(tier=tier, prompt=prompt).model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict a model from tier + prompt.")
    parser.add_argument("--tier", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--adapter-path", default=DEFAULT_ADAPTER_PATH)
    parser.add_argument("--examples-path", type=Path, default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Raise an error instead of falling back when the adapter emits an invalid model.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print JSON with raw adapter output and fallback status.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    router = MiniCPMModelRouter(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        examples_path=args.examples_path,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        fallback_on_invalid=not args.strict,
    )
    route = router.predict_route(tier=args.tier, prompt=args.prompt)
    if args.debug:
        print(
            json.dumps(
                {
                    "tier": route.tier,
                    "prompt": args.prompt,
                    "model": route.model,
                    "raw_output": router.last_raw_output,
                    "used_fallback": router.last_used_fallback,
                },
                indent=2,
            )
        )
        return

    if router.last_used_fallback:
        print(
            f"Warning: adapter emitted invalid model {router.last_raw_output!r}; "
            f"used same-tier fallback.",
            file=sys.stderr,
        )
    print(json.dumps(route.to_dict(), separators=(",", ":")))


if __name__ == "__main__":
    main()
