"""Apply a validated top-list reranker through the regular prediction entry point."""

import numpy as np

from marketplace_i2i.context_data import FEATURE_NAMES, WIDTH, make_features
from marketplace_i2i.context_ranking import FAMILIES, TREES, _calibrated_scores, _ranks


def candidate_slate(ids, x, scores, config):
    model, prior, legacy = scores
    raw = (prior, model, legacy)
    ranks = []
    for score in raw:
        rank = np.empty(len(ids), dtype=np.int64)
        rank[np.lexsort((ids, -score))] = np.arange(len(ids))
        ranks.append(rank)
    weights = (
        1 - config.learned_weight - config.legacy_weight,
        config.learned_weight,
        config.legacy_weight,
    )
    baseline = sum(weight / (12 + rank) for weight, rank in zip(weights, ranks, strict=True))
    order = np.lexsort((ids, -baseline))
    count = min(WIDTH, len(order))
    top = order[:count]

    def gather(values):
        result = np.zeros((1, WIDTH, *values.shape[1:]), dtype=values.dtype)
        result[0, :count] = values[top]
        return result

    mask = np.arange(WIDTH)[None, :] < count
    features = make_features(
        gather(x), tuple(map(gather, raw)), tuple(map(gather, ranks)), gather(baseline), mask
    )
    return features, mask, order


def tree_scores(features, mask, models, selected, post=None, neural=None):
    raw = {}
    for name, model in models.items():
        score = np.zeros(mask.shape, dtype=np.float32)
        options = {} if name == "tree_querysoftmax" else {"prediction_type": "RawFormulaVal"}
        score[mask] = model.predict(features[mask], thread_count=1, **options)
        raw[name] = score
    ranks = {name: _ranks(scores, mask) for name, scores in raw.items()}
    if selected["fusion"] == "calibrated":
        prior = _calibrated_scores(raw["tree_logloss"], mask)
        scores = {name: np.take_along_axis(prior, rank, axis=1) for name, rank in ranks.items()}
    else:
        prior = 1 / (12 + np.arange(features.shape[1]))
        scores = {name: 1 / (12 + rank) for name, rank in ranks.items()}
    sources = FAMILIES[selected["family"]]
    expert = sum(scores[name] for name in sources) / len(sources)
    weight = selected["weight"]
    combined = (1 - weight) * prior + weight * expert
    if post is not None:
        reference = _calibrated_scores(raw["tree_logloss"], mask)
        tree = np.take_along_axis(reference, ranks[post["tree_model"]], axis=1)
        neural_rank = _ranks(neural.predict(features, mask), mask)
        sequential = np.take_along_axis(reference, neural_rank, axis=1)
        a, b = post["tree_weight"], post["neural_weight"]
        combined = (1 - a - b) * combined + a * tree + b * sequential
    return np.where(mask, combined, 0)


class ContextPredictor:
    def __init__(self, base, model_dir, command, report):
        from catboost import CatBoostClassifier, CatBoostRanker

        self.base = base
        specification = report["context_rank"]
        self.selected = specification["chosen"]
        if specification["features"] != list(FEATURE_NAMES):
            raise ValueError("Unexpected context feature schema")
        if not set(FAMILIES[self.selected["family"]]).issubset(TREES):
            raise ValueError("This export requires the selected neural inference runtime")
        self.models = {}
        self.post = specification.get("post")
        self.neural = None
        if self.post is not None:
            from marketplace_i2i.portable_transformer import PortableTransformer

            path = model_dir / self.post["neural_file"]
            self.neural = PortableTransformer(path)
        # The broad model predates the validation window. The smaller trees were
        # refit for submission and must use their earlier snapshots in validation.
        for name in specification["trees"]:
            folder = model_dir if name == self.post["tree_model"] else model_dir / command
            path = folder / f"{name}.cbm"
            model_class = CatBoostRanker if name == "tree_querysoftmax" else CatBoostClassifier
            self.models[name] = model_class().load_model(str(path))

    def candidates(self, *args):
        return self.base.candidates(*args)
