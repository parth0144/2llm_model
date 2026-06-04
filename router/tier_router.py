"""First-stage prompt -> tier router backed by the trained MiniCPM LoRA."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

VALID_TIERS = ("cheap", "mid", "strong", "premium", "elite")


class TierProvider(ABC):
    """Interface for first-stage tier prediction."""

    @abstractmethod
    def predict_tier(self, prompt: str) -> str:
        """Return one of cheap, mid, strong, premium, elite."""


@dataclass
class MiniCPMTierProvider(TierProvider):
    """MiniCPM MLX LoRA tier classifier."""

    model_path: str | Path = "MiniCPM5-1B-4bit"
    adapter_path: str | Path = "adapters"
    max_tokens: int = 8
    temperature: float = 0.0

    def __post_init__(self) -> None:
        try:
            from mlx_lm import generate, load
            from mlx_lm.sample_utils import make_sampler
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "mlx-lm is required for MiniCPM tier prediction. "
                "Install it with `pip install mlx-lm`."
            ) from exc

        self._generate = generate
        self._make_sampler = make_sampler
        self.last_raw_output: str | None = None
        self._model, self._tokenizer = load(
            str(self.model_path),
            adapter_path=str(self.adapter_path),
        )

    def predict_tier(self, prompt: str) -> str:
        if not prompt.strip():
            raise ValueError("prompt must be non-empty")

        model_prompt = self._format_prompt(prompt)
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
        return parse_tier(output)

    def _format_prompt(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]

        if hasattr(self._tokenizer, "apply_chat_template"):
            return self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        return prompt


def parse_tier(text: str) -> str:
    """Extract a valid tier label from model output."""
    normalized = text.strip().lower()
    for tier in VALID_TIERS:
        if normalized == tier or normalized.startswith(tier):
            return tier

    tokens = normalized.replace(":", " ").replace(",", " ").replace(".", " ").split()
    for token in tokens:
        if token in VALID_TIERS:
            return token

    raise ValueError(
        f"Could not parse a valid tier from MiniCPM output: {text!r}. "
        f"Expected one of: {', '.join(VALID_TIERS)}"
    )
