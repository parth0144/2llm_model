"""Semantic model router.

Usage:
    python router.py --tier elite --prompt "Implement JWT refresh token rotation using Redis"
"""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

from .build_index import DEFAULT_INDEX_PATH
from .embeddings import EmbeddingProvider, create_embedding_provider
from .similarity import (
    ExampleMatch,
    RoutingStrategy,
    rank_example_matches,
    select_model_from_centroids,
    select_model_from_examples,
)


@dataclass(frozen=True)
class RouteResult:
    prompt: str
    tier: str
    selected_model: str
    similarity: float
    strategy: str
    top_matches: list[dict]

    def to_dict(self) -> dict:
        return asdict(self)

    def to_cli_dict(self) -> dict:
        """Concise user-facing result for command-line routing."""
        return {
            "prompt": self.prompt,
            "model": self.selected_model,
        }


class SemanticModelRouter:
    """Prompt + predicted tier -> best model via embedding similarity."""

    def __init__(
        self,
        index_path: str | Path = DEFAULT_INDEX_PATH,
        embedding_provider: EmbeddingProvider | None = None,
        provider_name: str = "sentence-transformers",
        embedding_model: str | None = None,
        strategy: RoutingStrategy = "highest",
        top_k: int = 3,
    ) -> None:
        self.index_path = Path(index_path)
        self.index = self._load_index(self.index_path)
        self.provider = embedding_provider or create_embedding_provider(
            provider=provider_name,
            model_name=embedding_model,
        )
        self.strategy = strategy
        self.top_k = top_k

    def route(
        self,
        prompt: str,
        tier: str,
        strategy: RoutingStrategy | None = None,
        top_k: int | None = None,
        top_matches_limit: int = 5,
    ) -> RouteResult:
        """Route one prompt inside the predicted tier only."""
        selected_strategy = strategy or self.strategy
        selected_top_k = top_k or self.top_k

        if not prompt.strip():
            raise ValueError("prompt must be non-empty")
        if tier not in self.index["centroids"]:
            available = ", ".join(sorted(self.index["centroids"].keys()))
            raise ValueError(f"Unknown tier {tier!r}. Available tiers: {available}")

        query_embedding = self.provider.embed(prompt)
        tier_examples = [
            item for item in self.index["examples"] if item["tier"] == tier
        ]
        matches = rank_example_matches(query_embedding, tier_examples)

        if selected_strategy == "centroid":
            selected_model, similarity = select_model_from_centroids(
                query_embedding,
                self.index["centroids"][tier],
            )
        else:
            selected_model, similarity = select_model_from_examples(
                matches,
                strategy=selected_strategy,
                top_k=selected_top_k,
            )

        return RouteResult(
            prompt=prompt,
            tier=tier,
            selected_model=selected_model,
            similarity=round(float(similarity), 6),
            strategy=selected_strategy,
            top_matches=[
                self._match_to_dict(match)
                for match in matches[:top_matches_limit]
            ],
        )

    @staticmethod
    def _load_index(path: Path) -> dict:
        if not path.exists():
            raise FileNotFoundError(
                f"Embedding index not found at {path}. Run `python build_index.py` first."
            )
        with path.open("rb") as f:
            index = pickle.load(f)
        if "examples" not in index or "centroids" not in index:
            raise ValueError(f"Invalid embedding index: {path}")
        return index

    @staticmethod
    def _match_to_dict(match: ExampleMatch) -> dict:
        return {
            "tier": match.tier,
            "model": match.model,
            "prompt": match.prompt,
            "similarity": round(float(match.similarity), 6),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Route a prompt to the best model")
    parser.add_argument("--tier", required=True, help="Predicted tier from MiniCPM router")
    parser.add_argument("--prompt", required=True, help="User prompt to route")
    parser.add_argument("--index", default=str(DEFAULT_INDEX_PATH))
    parser.add_argument(
        "--provider",
        default="sentence-transformers",
        choices=["sentence-transformers", "openai"],
    )
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument(
        "--strategy",
        default="highest",
        choices=["highest", "average_top_k", "centroid"],
        help="Routing strategy",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print full routing details, including top nearest examples",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    router = SemanticModelRouter(
        index_path=args.index,
        provider_name=args.provider,
        embedding_model=args.embedding_model,
        strategy=args.strategy,
        top_k=args.top_k,
    )
    result = router.route(prompt=args.prompt, tier=args.tier)
    output = result.to_dict() if args.debug else result.to_cli_dict()
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
