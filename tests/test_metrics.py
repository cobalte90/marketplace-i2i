from math import log2

import pytest

from marketplace_i2i.metrics import ndcg_at_k, recall_at_k


def test_missing_relevant_item_stays_in_both_denominators() -> None:
    ranked = [99, -10]
    relevant = {-10, 20}
    assert ndcg_at_k(ranked, relevant) == pytest.approx((1 / log2(3)) / (1 + 1 / log2(3)))
    assert recall_at_k(ranked, relevant) == 0.5


def test_cutoffs_and_empty_relevance() -> None:
    assert ndcg_at_k(list(range(11)), {10}) == 0.0
    assert recall_at_k(list(range(101)), {100}) == 0.0
    assert ndcg_at_k([], set()) is None
    assert recall_at_k([], set()) is None


@pytest.mark.parametrize("metric", [ndcg_at_k, recall_at_k])
def test_repeated_id_is_rejected(metric) -> None:
    with pytest.raises(ValueError, match="must be unique"):
        metric([7, 7], {7})
