"""Deterministic prompt synthesis templates for the model router dataset."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass


TIER_CONTEXT: dict[str, list[str]] = {
    "cheap": [
        "Keep the response brief and low cost.",
        "This is a lightweight utility request.",
        "Prefer a compact answer over deep analysis.",
    ],
    "mid": [
        "Give a practical answer with moderate reasoning.",
        "This needs useful structure without frontier-level depth.",
        "Balance quality, speed, and cost.",
    ],
    "strong": [
        "Prioritize correctness, edge cases, and maintainability.",
        "This is important technical work with real implementation risk.",
        "Use careful reasoning, but keep scope bounded.",
    ],
    "premium": [
        "Treat this as high-stakes work requiring polished judgment.",
        "Account for risk, scale, and tradeoffs.",
        "Give a robust plan suitable for consequential decisions.",
    ],
    "elite": [
        "Assume mission-critical constraints and severe downside risk.",
        "Use the strongest available reasoning for architecture and strategy.",
        "Resolve ambiguity across technical, product, and operational constraints.",
    ],
}


TASK_VERBS = [
    "Design",
    "Implement",
    "Review",
    "Plan",
    "Debug",
    "Compare",
    "Refactor",
    "Draft",
    "Analyze",
    "Create",
    "Optimize",
    "Migrate",
]


PROMPT_PATTERNS = [
    "{verb} {topic} for {constraint}.",
    "{verb} a solution for {topic} while handling {constraint}.",
    "I need help with {topic}; focus on {constraint}.",
    "{verb} {topic}. Include risks, tradeoffs, and a concrete recommendation.",
    "Given {constraint}, {verb_lower} {topic}.",
    "{verb} a production-ready approach to {topic}.",
    "Help me {verb_lower} {topic} with attention to {constraint}.",
    "{verb} {topic} and explain the decision process briefly.",
]


HARD_NEGATIVE_PATTERNS = [
    "{verb} {target_topic}; avoid over-focusing on {competitor_topic}.",
    "Choose the best approach for {target_topic}, not a generic answer about {competitor_topic}.",
    "{verb} {target_topic} where {target_constraint} matters more than {competitor_topic}.",
    "I need {target_topic}; mention {competitor_topic} only if it affects the decision.",
]


VARIATION_PREFIXES = [
    "",
    "As a senior engineer, ",
    "For a production launch, ",
    "Under tight budget constraints, ",
    "For an internal platform team, ",
    "For a customer-facing workflow, ",
]


VARIATION_SUFFIXES = [
    "",
    " Keep the answer actionable.",
    " Include failure modes.",
    " Make the recommendation explicit.",
    " Prefer concrete steps over background.",
    " Call out assumptions.",
]


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "before",
    "best",
    "but",
    "by",
    "can",
    "choice",
    "cost",
    "for",
    "from",
    "good",
    "in",
    "into",
    "is",
    "it",
    "model",
    "more",
    "of",
    "on",
    "or",
    "option",
    "prefer",
    "requires",
    "should",
    "so",
    "such",
    "than",
    "that",
    "the",
    "this",
    "to",
    "use",
    "using",
    "when",
    "where",
    "with",
    "work",
}


@dataclass(frozen=True)
class Capability:
    """Normalized pieces extracted from one capability description."""

    description: str
    topic: str
    constraint: str
    keywords: tuple[str, ...]


def extract_capability(description: str) -> Capability:
    """Convert a model capability description into reusable prompt fragments."""
    clean = normalize_sentence(description)
    keywords = extract_keywords(clean)
    topic = topic_from_description(clean, keywords)
    constraint = constraint_from_description(clean, keywords)
    return Capability(
        description=clean,
        topic=topic,
        constraint=constraint,
        keywords=tuple(keywords),
    )


def normalize_sentence(text: str) -> str:
    """Normalize whitespace and remove trailing punctuation."""
    normalized = re.sub(r"\s+", " ", text).strip().rstrip(".")
    return re.sub(r",\s*,+", ",", normalized)


def extract_keywords(text: str, limit: int = 8) -> list[str]:
    """Extract stable keyword phrases without external NLP dependencies."""
    tokens = [
        token.lower()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9@._-]*", text)
        if len(token) > 2 and token.lower() not in STOPWORDS
    ]
    unique: list[str] = []
    for token in tokens:
        if token not in unique:
            unique.append(token)
    return unique[:limit] or ["the task"]


def topic_from_description(description: str, keywords: list[str]) -> str:
    """Build a concise task topic from capability text."""
    lowered = description.lower()
    for marker in ("for ", "best for ", "handles ", "use for ", "use when "):
        if marker in lowered:
            fragment = lowered.split(marker, 1)[1]
            fragment = re.split(r"\bwhen\b|\bwhere\b|\bwhile\b|\bwith\b", fragment)[0]
            fragment = fragment.replace(" and ", ", ")
            fragment = normalize_sentence(fragment)
            if len(fragment) > 8:
                return fragment

    return ", ".join(keywords[:4])


def constraint_from_description(description: str, keywords: list[str]) -> str:
    """Build a short constraint phrase from capability text."""
    lowered = description.lower()
    for marker in ("under ", "where ", "when ", "while ", "with "):
        if marker in lowered:
            fragment = lowered.split(marker, 1)[1]
            fragment = normalize_sentence(fragment)
            if len(fragment) > 8:
                return fragment

    if len(keywords) >= 3:
        return ", ".join(keywords[-3:])
    return "quality, latency, and cost"


def format_allowed_models(models: list[str] | tuple[str, ...] | set[str]) -> str:
    """Format allowed model labels in the caller-provided order."""
    return ", ".join(models)


def shuffled_allowed_models(
    models: list[str] | tuple[str, ...],
    seed_text: str,
) -> list[str]:
    """Return a deterministic shuffle of allowed models for one prompt."""
    shuffled = list(models)
    seed = sum((index + 1) * ord(char) for index, char in enumerate(seed_text))
    random.Random(seed).shuffle(shuffled)
    return shuffled


def format_user_message(
    tier: str,
    prompt: str,
    allowed_models: list[str] | tuple[str, ...] | set[str] | None = None,
) -> str:
    """Format the model router user message."""
    lines = [f"Tier: {tier}"]
    if allowed_models:
        lines.append(f"Allowed models: {format_allowed_models(allowed_models)}")
    lines.append(f"Prompt: {prompt.strip()}")
    lines.append(
        'Return exactly JSON with this shape: {"tier":"<tier>","model":"<allowed model>"}.'
    )
    return "\n".join(lines)


def format_assistant_message(tier: str, model: str) -> str:
    """Format the supervised model-router answer."""
    return json.dumps({"tier": tier, "model": model}, separators=(",", ":"))
