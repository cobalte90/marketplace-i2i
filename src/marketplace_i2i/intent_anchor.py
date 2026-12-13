"""Compute the anchor-specific prior in bounded batches."""

import numpy as np

from marketplace_i2i.context_data import WIDTH
from marketplace_i2i.context_inference import candidate_slate, tree_scores
from marketplace_i2i.data import Progress
from marketplace_i2i.ranking import _queries_by_segment
from marketplace_i2i.source_index import _write_array


def anchor_scores(cache, requests, meta, past, predictor, path, *, cutoff=0, snapshot=None):
    n = len(requests)
    ids = np.zeros((n, WIDTH), dtype=np.int32)
    scores = np.zeros_like(ids, dtype=np.float32)
    mask = np.zeros_like(ids, dtype=bool)
    pending = []
    progress = Progress("Anchor models", n, "queries")

    def flush():
        if not pending:
            return
        raw = predictor.base.predict(np.concatenate([x for row, items, x in pending]))
        slates = []
        start = 0
        rows = []
        for row, items, x in pending:
            end = start + len(items)
            matrix, good, order = candidate_slate(
                items, x, tuple(v[start:end] for v in raw), predictor.base.config
            )
            top = items[order[:WIDTH]]
            ids[row, : len(top)] = top
            mask[row] = good[0]
            rows.append(row)
            slates.append(matrix)
            start = end
        scores[rows] = tree_scores(
            np.concatenate(slates),
            mask[rows],
            predictor.models,
            predictor.selected,
            predictor.post,
            predictor.neural,
        )
        progress.advance(len(pending))
        pending.clear()

    for row, anchor, segment, personal, banned in _queries_by_segment(
        cache, requests, meta, np.ones(n, bool), cutoff, past, snapshot=snapshot, expanded=True
    ):
        time = requests.times[row]
        items, x = segment.candidates(anchor, time, personal, banned)
        items, x = predictor.candidates(
            segment, requests.users[row], anchor, time, personal, banned, items, x
        )
        if len(items):
            pending.append((row, segment.ids[items], x))
        if len(pending) >= 256:
            flush()
    flush()
    _write_array(path, ids=ids, scores=scores, mask=mask)
    return ids, scores, mask
