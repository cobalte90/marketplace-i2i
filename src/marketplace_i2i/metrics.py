"""Binary ranking metrics for an individual request."""

from collections.abc import Sequence, Set
from math import log2


def _prefix(items: Sequence[int], k: int) -> Sequence[int]:
    if k <= 0:
        raise ValueError("k must be positive")
    prefix = items[:k]
    if len(set(prefix)) != len(prefix):
        raise ValueError("Ranked item IDs must be unique")
    return prefix


def ndcg_at_k(items: Sequence[int], relevant: Set[int], k: int = 10) -> float | None:
    """Return None for a request without positives; aggregation chooses how to count it."""
    prefix = _prefix(items, k)
    if not relevant:
        return None
    dcg = sum(1 / log2(position + 1) for position, item in enumerate(prefix, 1) if item in relevant)
    ideal_dcg = sum(1 / log2(position + 1) for position in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal_dcg


def recall_at_k(items: Sequence[int], relevant: Set[int], k: int = 100) -> float | None:
    """Measure retrieval recall against all eligible positives, including unretrieved ones."""
    prefix = _prefix(items, k)
    if not relevant:
        return None
    return sum(item in relevant for item in prefix) / len(relevant)
