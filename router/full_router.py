"""End-to-end prompt -> tier -> model routing with two independent adapters."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .model_router.infer_model_router import (
    DEFAULT_ADAPTER_PATH as DEFAULT_MODEL_ROUTER_ADAPTER_PATH,
    DEFAULT_SOURCE_PATH,
    MiniCPMModelRouter,
)
from .tier_router import MiniCPMTierProvider, TierProvider


TIER_FALLBACK_KEYWORDS: dict[str, set[str]] = {
    "cheap": {
        "email",
        "rewrite",
        "summarize",
        "summary",
        "classify",
        "extract",
        "translate",
        "polite",
        "short",
        "simple",
        "draft",
        "format",
        "label",
    },
    "mid": {
        "plan",
        "compare",
        "explain",
        "document",
        "test",
        "sql",
        "small",
        "moderate",
        "workflow",
        "business",
    },
    "strong": {
        "implement",
        "debug",
        "refactor",
        "backend",
        "database",
        "api",
        "security",
        "reliability",
        "production",
        "architecture",
        "migration",
    },
    "premium": {
        "compliance",
        "enterprise",
        "regulated",
        "strategy",
        "executive",
        "risk",
        "critical",
        "concurrency",
        "distributed",
        "zero downtime",
    },
    "elite": {
        "mission-critical",
        "global",
        "multi-region",
        "formal",
        "outage",
        "breach",
        "frontier",
        "governance",
        "multi-agent",
    },
}


@dataclass(frozen=True)
class FullRouteResult:
    prompt: str
    tier: str
    model: str

    def to_dict(self) -> dict:
        return asdict(self)


class PromptToModelRouter:
    """Complete two-stage router using separate MiniCPM LoRA adapters."""

    def __init__(
        self,
        tier_provider: TierProvider,
        model_router: MiniCPMModelRouter,
        fallback_on_invalid_tier: bool = True,
    ) -> None:
        self.tier_provider = tier_provider
        self.model_router = model_router
        self.fallback_on_invalid_tier = fallback_on_invalid_tier
        self.last_tier_used_fallback = False
        self.last_tier_error: str | None = None

    def route(self, prompt: str) -> FullRouteResult:
        self.last_tier_used_fallback = False
        self.last_tier_error = None
        try:
            tier = self.tier_provider.predict_tier(prompt)
        except ValueError as exc:
            if not self.fallback_on_invalid_tier:
                raise
            self.last_tier_used_fallback = True
            self.last_tier_error = str(exc)
            tier = select_fallback_tier(prompt)
        model_result = self.model_router.predict_route(tier=tier, prompt=prompt)
        return FullRouteResult(
            prompt=prompt,
            tier=model_result.tier,
            model=model_result.model,
        )


def select_fallback_tier(prompt: str) -> str:
    """Conservative deterministic tier fallback for invalid tier-adapter output."""
    lowered = prompt.lower()
    scores: dict[str, float] = {}
    for tier, keywords in TIER_FALLBACK_KEYWORDS.items():
        scores[tier] = sum(1.0 for keyword in keywords if keyword in lowered)

    if any(scores.values()):
        return max(scores.items(), key=lambda item: (item[1], tier_rank(item[0])))[0]

    # Default simple natural-language requests to cheap, while avoiding a crash.
    return "cheap"


def tier_rank(tier: str) -> int:
    """Return numeric rank for deterministic tie-breaking toward more capable tiers."""
    return {
        "cheap": 0,
        "mid": 1,
        "strong": 2,
        "premium": 3,
        "elite": 4,
    }[tier]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Route a prompt through MiniCPM tier and model-router adapters"
    )
    parser.add_argument("--prompt", required=True, help="User prompt to route")
    parser.add_argument("--model-path", default="MiniCPM5-1B-4bit")
    parser.add_argument(
        "--tier-adapter-path",
        default="adapters",
        help="Existing prompt -> tier adapter path",
    )
    parser.add_argument(
        "--model-router-adapter-path",
        default=DEFAULT_MODEL_ROUTER_ADAPTER_PATH,
        help="Independent Tier + Prompt -> Model adapter path",
    )
    parser.add_argument("--examples-path", type=Path, default=DEFAULT_SOURCE_PATH)
    parser.add_argument("--tier-max-tokens", type=int, default=8)
    parser.add_argument("--model-router-max-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--strict-model-router",
        action="store_true",
        help="Raise if the model-router adapter emits invalid JSON/model output.",
    )
    parser.add_argument(
        "--strict-tier-router",
        action="store_true",
        help="Raise if the tier adapter emits an invalid or empty tier.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Include adapter paths and raw second-stage output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tier_provider = MiniCPMTierProvider(
        model_path=Path(args.model_path),
        adapter_path=Path(args.tier_adapter_path),
        max_tokens=args.tier_max_tokens,
        temperature=args.temperature,
    )
    model_router = MiniCPMModelRouter(
        model_path=Path(args.model_path),
        adapter_path=Path(args.model_router_adapter_path),
        examples_path=args.examples_path,
        max_tokens=args.model_router_max_tokens,
        temperature=args.temperature,
        fallback_on_invalid=not args.strict_model_router,
    )
    router = PromptToModelRouter(
        tier_provider=tier_provider,
        model_router=model_router,
        fallback_on_invalid_tier=not args.strict_tier_router,
    )
    result = router.route(args.prompt)
    output = result.to_dict()
    if args.debug:
        output["tier_adapter_path"] = str(args.tier_adapter_path)
        output["model_router_adapter_path"] = str(args.model_router_adapter_path)
        output["tier_router_raw_output"] = getattr(
            tier_provider,
            "last_raw_output",
            None,
        )
        output["tier_router_used_fallback"] = router.last_tier_used_fallback
        output["tier_router_error"] = router.last_tier_error
        output["model_router_raw_output"] = model_router.last_raw_output
        output["model_router_used_fallback"] = model_router.last_used_fallback
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
