"""Combine co-visitation, user history and two CatBoost classifiers."""

from dataclasses import dataclass

import numpy as np

from marketplace_i2i.retrieval import FEATURES
from marketplace_i2i.tuning import tuned_scores


@dataclass(frozen=True)
class Config:
    model: str
    trees: int
    learned_weight: float
    legacy_weight: float = 0.0
    bridge_boost: float = 0.0


LEGACY = Config("legacy", 0, 0.25)


def _raw_predictions(model, x, config):
    return model.predict(
        x[:, : len(FEATURES)],
        ntree_end=config.trees,
        thread_count=6,
        prediction_type="RawFormulaVal",
    )


class AnchorPredictor:
    def __init__(self, model, config, weights, legacy_model):
        self.model, self.config, self.weights = model, config, weights
        self.legacy_model = legacy_model

        self._bridge_segment = self._bridge = None

    def candidates(self, segment, user, anchor, time, personal, banned, indices, x):
        from marketplace_i2i.bridge import BridgeIndex, add_bridge_candidates

        if segment is not self._bridge_segment:
            self._bridge_segment, self._bridge = segment, BridgeIndex(segment)
        return add_bridge_candidates(
            self._bridge, segment, anchor, time, personal, banned, indices, x
        )

    def predict(self, x):
        prior = tuned_scores(x, self.weights)
        prior += self.config.bridge_boost * np.log1p(30 * x[:, len(FEATURES)])
        return (
            _raw_predictions(self.model, x, self.config),
            prior,
            _raw_predictions(self.legacy_model, x, LEGACY),
        )
