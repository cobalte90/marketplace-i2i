"""Make final recommendations with the frozen listwise mixture and independent checks."""

import json
from time import perf_counter

import numpy as np

from marketplace_i2i.baseline import (
    SUBMISSION_LIMIT_BYTES,
    _write_and_validate_csv,
    previous_contacts,
)
from marketplace_i2i.baseline_data import load_requests
from marketplace_i2i.data import Progress
from marketplace_i2i.intent_anchor import anchor_scores
from marketplace_i2i.intent_pool import pools, visible_timelines
from marketplace_i2i.ranking_data import live_anchor_metadata


def _prob(scores):
    if not len(scores):
        return scores
    p = np.exp(scores - np.max(scores))
    return p / p.sum()


def blend(anchor, prior_ids, prior_scores, items, logits, repeat, config):
    # The anchor contributes to the buyer profile but never competes for output mass.
    keep = items != anchor
    items = items[keep]
    primary = _prob(logits[keep] / config["temperature"])
    seen = ~np.isnan(repeat[keep])
    ids, back = np.unique(np.r_[items, prior_ids], return_inverse=True)
    loc = back[: len(items)]
    a = config["history_weight"]
    score = np.zeros(len(ids), np.float32)
    score[loc] = (1 - a) * primary
    score[back[len(items) :]] += a * prior_scores
    if seen.any():
        w = config["return_weight"]
        # The return expert only redistributes the existing mass of previously seen items.
        selected = loc[seen]
        mass = score[selected].sum()
        score[selected] = (1 - w) * score[selected] + w * mass * _prob(repeat[keep][seen])
    return ids[np.lexsort((ids, -score))]


def score_batch(batch, req, prior, model, top, lengths):
    ids, scores, valid = prior
    logits = model.predict("pool", np.concatenate([record[2] for record in batch]))
    repeated = model.predict("repeat", np.concatenate([record[4] for record in batch]))
    lo = left = 0
    for rows, items, _, match, _ in batch:
        repeat = np.full(len(items), np.nan, dtype=np.float64)
        repeat[match] = repeated[left : left + len(match)]
        left += len(match)
        for row in rows:
            ranked = blend(
                req.items[row],
                ids[row, valid[row]],
                scores[row, valid[row]],
                items,
                logits[lo : lo + len(items)],
                repeat,
                model.config,
            )
            count = min(top.shape[1], len(ranked))
            top[row, :count] = ranked[:count]
            lengths[row] = count
        lo += len(items)


def rank(records, requests, prior, model, limit=10):
    ids, scores, mask = prior
    n = len(requests)
    # The anchor model supplies a fallback for missing segment histories.
    order = np.argsort(-np.where(mask, scores, -np.inf), axis=1, kind="stable")
    top = np.zeros((n, limit), dtype=ids.dtype)
    width = min(ids.shape[1], limit)
    top[:, :width] = np.take_along_axis(ids, order[:, :width], axis=1)
    lengths = np.minimum(mask.sum(axis=1), limit).astype(np.uint8)
    bar = Progress("Personalized neighbor scoring", n, "queries")
    batch = []
    for record in records:
        batch.append(record)
        if len(batch) == 256:
            score_batch(batch, requests, prior, model, top, lengths)
            bar.advance(sum(len(v[0]) for v in batch))
            batch.clear()
    if batch:
        score_batch(batch, requests, prior, model, top, lengths)
        bar.advance(sum(len(v[0]) for v in batch))
    return top, lengths


def save_answer(output, requests, cache, meta, known, past, top, lengths, seconds):
    active = top[np.arange(10) < lengths[:, None]]
    targets, ok = live_anchor_metadata(cache, active)
    if not ok.all() or not np.array_equal(targets["segment"], np.repeat(meta["segment"], lengths)):
        raise ValueError("Inactive item or segment mismatch")
    info = _write_and_validate_csv(
        output / "answer.csv",
        requests,
        np.arange(len(requests)),
        top,
        lengths,
        known,
        past,
        SUBMISSION_LIMIT_BYTES,
    )
    stats = {"answers": {"answer.csv": info}, "inference_seconds": round(seconds, 2)}
    (output / "prediction.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(info), flush=True)


def predict_intent(data, cache, output, contacts, predictor, model):
    start = perf_counter()
    requests = load_requests(data / "requests.parquet")
    meta, known = live_anchor_metadata(cache, requests.items)
    if not known.all() or (requests.times > 0).any():
        raise ValueError("Invalid anchor or future request")
    past = previous_contacts(contacts, requests.users, 0)
    prior = anchor_scores(cache, requests, meta, past, predictor, output / "prior.npz")
    timeline = visible_timelines(cache, requests.users, 0)
    records = pools(cache, requests.users, meta["segment"], past, timeline)
    top, lengths = rank(records, requests, prior, model)
    save_answer(output, requests, cache, meta, known, past, top, lengths, perf_counter() - start)
