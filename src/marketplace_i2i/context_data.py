"""Generate list-relative features for the anchor ranker."""

import numpy as np

from marketplace_i2i.retrieval import FEATURES

WIDTH = 48
FEATURE_NAMES = (
    *FEATURES,
    "bridge",
    "seen",
    "prior_rank",
    "daily_rank",
    "legacy_rank",
    "prior_score",
    "daily_score",
    "legacy_score",
    "fusion_score",
    "fusion_rank",
    "seen_count",
    "favorites_count",
    "views_after_anchor_count",
    "view_age_gap",
    "favorite_age_gap",
    "repeats_gap",
    "graph_strength_gap",
    "strongest_prior_seen",
    "strongest_prior_unseen",
    "strongest_fusion_seen",
    "strongest_fusion_unseen",
    "bridge_count",
    "view_growth",
    "contact_growth",
)


def _positive_log(values):
    return np.log1p(np.maximum(values, 0))


def make_features(items, raw, ranks, base, mask):
    own = ((items[:, :, 10] > 0) | (items[:, :, 11] > 0)) & mask
    new = mask & ~own
    favorite = (items[:, :, 11] > 0) & mask
    after = own & (items[:, :, 15] > 0)
    prior, daily, legacy = raw
    view_age = _positive_log(items[:, :, 13])
    favorite_age = _positive_log(items[:, :, 14])
    repeats = items[:, :, 10] + items[:, :, 11]
    graph = _positive_log(items[:, :, 17])

    def maximum(values, eligible):
        return np.where(eligible, values, -1e6).max(axis=1, keepdims=True)

    def spread(values, eligible):
        head = maximum(values, eligible)
        return np.where(eligible, values - head, 0)

    def broadcast(values):
        return np.broadcast_to(values, mask.shape)

    features = items.copy()
    features[:, :, 12:15] = _positive_log(features[:, :, 12:15])
    features[:, :, 15] = np.sign(features[:, :, 15]) * _positive_log(np.abs(features[:, :, 15]))
    features[:, :, 17] = graph
    extra = (
        own,
        *(_positive_log(rank) for rank in ranks),
        _positive_log(prior),
        daily,
        legacy,
        base * 12,
        broadcast(_positive_log(np.arange(mask.shape[1]))),
        broadcast(_positive_log(own.sum(axis=1, keepdims=True))),
        broadcast(_positive_log(favorite.sum(axis=1, keepdims=True))),
        broadcast(_positive_log(after.sum(axis=1, keepdims=True))),
        -spread(-view_age, own),
        -spread(-favorite_age, favorite),
        spread(repeats, own),
        spread(graph, mask),
        broadcast(_positive_log(maximum(prior, own))),
        broadcast(_positive_log(maximum(prior, new))),
        broadcast(np.maximum(maximum(base, own), 0) * 12),
        broadcast(np.maximum(maximum(base, new), 0) * 12),
        broadcast(
            _positive_log(((items[:, :, len(FEATURES)] > 0) & mask).sum(axis=1, keepdims=True))
        ),
        features[:, :, 3] - features[:, :, 0],
        features[:, :, 5] - features[:, :, 2],
    )
    matrix = np.concatenate((features, np.stack(extra, axis=-1)), axis=-1).astype(np.float32)
    matrix[~mask] = 0
    return matrix
