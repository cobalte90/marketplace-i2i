"""Regression checks for the time boundary and eligibility of the neighbor model."""

import numpy as np
import pytest

from marketplace_i2i.intent_release import blend
from marketplace_i2i.intent_signals import activity_signals, buyer_signals
from marketplace_i2i.neighborhood import neighbor_candidates
from marketplace_i2i.ranking_data import HISTORY


def test_expired_seed_can_match_other_shopper_without_future_data():
    history = np.array(
        [
            (5, 10, 1, -9, 4, 1),
            (5, 10, 3, -7, 4, 8),
            (5, 20, 1, -8, 4, 1),
            (5, 20, 2, -6, 4, 8),
            (5, 20, 3, -4, 4, 1),
            (5, 20, 4, 1, 4, 3),
        ],
        dtype=HISTORY,
    )
    active = np.array([2, 3, 4], np.int32)

    def candidates(events):
        result, _ = neighbor_candidates(events, np.array([10]), 0, active)
        return result[0]

    ids, x = candidates(history)
    assert ids.tolist() == [2]
    np.testing.assert_array_equal(x, candidates(history[:-1])[1])
    np.testing.assert_array_equal(
        activity_signals(history, active, 0)[0], activity_signals(history[:-1], active, 0)[0]
    )
    with pytest.raises(ValueError, match="cutoff"):
        buyer_signals(history[-1:], active, active, 5, 0)


def test_blend_excludes_anchor_and_keeps_unseen_prior_candidate():
    conf = dict(history_weight=0.15, temperature=1.15, return_weight=0.18)
    # A very high anchor score should not absorb any probability mass.
    ids = blend(
        3,
        np.array([2, 7]),
        np.array([0.5, 0.5]),
        np.array([1, 2, 3]),
        np.array([4.0, 1.0, 1000.0]),
        np.array([np.nan, 1.0, -2.0]),
        conf,
    )
    assert ids.tolist() == [1, 2, 7]
