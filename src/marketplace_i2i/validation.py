"""Replay the last complete 24-hour window with the pre-cutoff model versions."""

import json

import numpy as np

from marketplace_i2i.baseline_data import Requests, proxy_requests
from marketplace_i2i.intent_anchor import anchor_scores
from marketplace_i2i.intent_pool import pools, visible_timelines
from marketplace_i2i.intent_release import rank
from marketplace_i2i.metrics import ndcg_at_k, recall_at_k
from marketplace_i2i.population import HOLDOUT, collect_population_views, load_views
from marketplace_i2i.ranking import _fold_targets
from marketplace_i2i.ranking_data import historical_catalog


def latest_views(requests, segments, known):
    """Choose one last anchor per buyer and segment before checking any future label."""
    rows = np.flatnonzero(known)
    users = requests.users
    rows = rows[
        np.lexsort((requests.items[rows], -requests.times[rows], segments[rows], users[rows]))
    ]
    first = np.r_[
        True, (segments[rows][1:] != segments[rows][:-1]) | (users[rows][1:] != users[rows][:-1])
    ]
    result = np.zeros(len(requests), bool)
    result[rows[first]] = True
    return result


def examples(views, snapshot, contacts):
    req = proxy_requests(views)
    meta, known, past, labels, _, _ = _fold_targets(req, snapshot, contacts, HOLDOUT)
    last = latest_views(req, meta["segment"], known)
    rows, truth = [], []
    # Only macro-average over nonempty relevance sets. Keep positives even if retrieval misses.
    for i in np.flatnonzero(known):
        targets = labels.get((int(req.users[i]), int(meta["segment"][i])))
        if targets:
            eligible = targets - {int(req.items[i])}
            if eligible:
                rows.append(i)
                truth.append(eligible)
    if not rows:
        raise ValueError("No validation requests with eligible future contacts")
    subset = Requests([], req.users[rows], req.items[rows], req.times[rows])
    return subset, meta[rows], past, truth, last[rows]


def retrieval_top(items, features):
    """Diagnostic budget before learned ranking. Production keeps the full union.

    Personal signals occupy columns 0..122. The last raw neighbor signal is merit,
    column 15 within the next block. Lower age in seconds means a more recent action.
    """
    age = np.minimum(features[:, 0], features[:, 3])
    merit = features[:, 123 + 15]
    # Missing view/favorite ages are capped well beyond the visible history.
    known = age < 3_000_000
    return items[np.lexsort((items, -merit, np.where(known, age, np.inf)))]


def candidate_metrics(records, req, truth, retrieved):
    """Observe candidates without changing the ranker's inputs or reads from history."""
    for rows, items, x, match, repeat in records:
        raw = retrieval_top(items, x)
        for i in rows:
            filtered = raw[raw != req.items[i]]
            retrieved[i] = recall_at_k(filtered[:100].tolist(), truth[i])
        yield rows, items, x, match, repeat


def summarize(users, quality, selected):
    means = quality[selected].mean(axis=0)
    return {
        "queries": int(selected.sum()),
        "buyers": len(np.unique(users[selected])),
        "anchor_ndcg@10": float(means[0]),
        "ndcg@10": float(means[1]),
        "retrieval_recall@100": float(means[2]),
        "ranked_recall@100": float(means[3]),
    }


def validate(data, cache, output, contacts, predictor, model):
    views = cache / "validation-views"
    collect_population_views(data, cache, views, cutoffs=(HOLDOUT,))
    snapshot = historical_catalog(cache, 1, cutoff_us=HOLDOUT)
    req, meta, past, truth, last = examples(load_views(views, HOLDOUT), snapshot, contacts)
    print(f"Validation at {HOLDOUT} us, {len(req):,} requests", flush=True)
    prior = anchor_scores(
        cache, req, meta, past, predictor, output / "prior.npz", cutoff=HOLDOUT, snapshot=snapshot
    )
    timeline = visible_timelines(cache, req.users, HOLDOUT)
    records = pools(cache, req.users, meta["segment"], past, timeline, HOLDOUT, snapshot)
    quality = np.zeros((len(req), 4))
    records = candidate_metrics(records, req, truth, quality[:, 2])
    top, lengths = rank(records, req, prior, model, limit=100)
    ids, scores, valid = prior
    for i, targets in enumerate(truth):
        row = top[i, : lengths[i]].tolist()
        anchor_order = np.argsort(-scores[i, valid[i]], kind="stable")
        anchor = ids[i, valid[i]][anchor_order].tolist()
        if int(req.items[i]) in row or past.get(int(req.users[i]), set()).intersection(row):
            raise ValueError(f"Ineligible prediction at row {i}")
        quality[i, 0] = ndcg_at_k(anchor, targets)
        quality[i, 1] = ndcg_at_k(row, targets)
        quality[i, 3] = recall_at_k(row, targets)
    report = {
        "cutoff_us": HOLDOUT,
        "all": summarize(req.users, quality, np.ones(len(req), bool)),
        "last_view": summarize(req.users, quality, last) if last.any() else None,
    }
    text = json.dumps(report, indent=2, allow_nan=False)
    (output / "metrics.json").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
