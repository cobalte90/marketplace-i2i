"""Heuristic score for anchor candidates."""

import numpy as np


def tuned_scores(features, weights):
    views, favorites = features[:, 10], features[:, 11]
    view_score = (views > 0) * np.exp(-features[:, 13] / weights["view_hours"]) * (1 + 0.55 * views)
    favorite_score = (
        (favorites > 0)
        * np.exp(-features[:, 14] / weights["favorite_hours"])
        * (1 + 0.45 * favorites)
    )
    score = weights["own_strength"] * (view_score + weights["favorite_boost"] * favorite_score)
    score += weights["repeat_strength"] * (1.2 * views + 1.4 * favorites)
    score += weights["graph_strength"] * np.log1p(features[:, 17]) + 0.55 * features[:, 19]
    score += weights["popularity_strength"] * (
        0.32 * features[:, 3] + 0.55 * features[:, 5] + 0.14 * features[:, 20]
    )
    score += weights["location_strength"] * features[:, 9]
    score += (
        weights["session_strength"]
        * (views + favorites > 0)
        * (0.6 * np.exp(-np.abs(features[:, 15]) / 2) + 0.4 * (features[:, 15] > 0))
    )
    return score
