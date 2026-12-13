"""Rank and calibrate context scores."""

import numpy as np

TREES = {"tree_logloss": "Logloss", "tree_querysoftmax": "QuerySoftMax"}
FAMILIES = {"trees": tuple(TREES)}


def _ranks(scores, mask):
    order = np.argsort(-np.where(mask, scores, -np.inf), axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(order.shape[1]), order.shape), axis=1)
    return rank


def _calibrated_scores(raw, mask):
    reference = np.where(mask, raw, -100.0)
    probability = np.exp(np.clip(reference - reference.max(axis=1, keepdims=True), -30, 0)) * mask
    return -np.sort(-probability / np.maximum(probability.sum(axis=1, keepdims=True), 1e-8), axis=1)
