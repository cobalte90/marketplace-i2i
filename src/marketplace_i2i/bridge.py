"""A bounded second hop through the item co-visitation graph."""

import numpy as np

from marketplace_i2i.baseline_data import DAY_US, lookup
from marketplace_i2i.retrieval import EMPTY_INT, HOUR_US, build_graph

FIRST_LIMIT = 8
SECOND_LIMIT = 12
EXTRA_LIMIT = 16


def _combine(items, scores):
    order = np.argsort(items, kind="stable")
    items = items[order]
    starts = np.r_[0, np.flatnonzero(items[1:] != items[:-1]) + 1]
    return items[starts], np.add.reduceat(scores[order], starts)


class BridgeIndex:
    def __init__(self, segment):
        self.direct = segment.graph
        self.edges = self.direct
        self.cache = {}
        self.popularity = segment.pop_scale
        if not len(self.direct.destinations):
            return
        offsets = self.direct.offsets
        position = np.arange(offsets[-1]) - np.repeat(offsets[:-1], np.diff(offsets))
        flags = np.zeros(segment.size, dtype=bool)
        flags[self.direct.destinations[position < FIRST_LIMIT]] = True
        recent = segment.time > segment.cutoff - 10 * DAY_US
        idx, user, times, kinds = (
            a[recent] for a in (segment.index, segment.user, segment.time, segment.kind)
        )
        if len(idx):
            keep = np.r_[
                (idx[1:] != idx[:-1])
                | (user[1:] != user[:-1])
                | (kinds[1:] != kinds[:-1])
                | (times[1:] - times[:-1] > HOUR_US // 2),
                True,
            ]
            self.edges = build_graph(
                idx[keep],
                user[keep],
                times[keep],
                kinds[keep],
                flags,
                np.expm1(segment.features[:, 0]),
            )

    def neighbors(self, seed):
        if seed not in self.cache:
            mids, raw, _, _ = self.direct.neighbors(seed)
            targets, scores = [], []
            raw = raw[:FIRST_LIMIT]
            weight = raw / max(float(raw.sum()), 1e-6)
            for mid, strength in zip(mids[:FIRST_LIMIT], weight, strict=True):
                ids, values, _, contacts = self.edges.neighbors(mid)
                if len(ids):
                    chance = values[:SECOND_LIMIT].astype(np.float32)
                    chance *= 1 + 0.18 * np.log1p(contacts[:SECOND_LIMIT])
                    targets.append(ids[:SECOND_LIMIT])
                    scores.append(strength * chance / max(float(chance.sum()), 1e-6))
            found = (EMPTY_INT, np.empty(0, dtype=np.float32))
            if targets:
                ids, score = _combine(np.concatenate(targets), np.concatenate(scores))
                score /= 1 + 0.2 * self.popularity[ids]
                score[ids == seed] = 0
                order = np.lexsort((ids, -score))[:48]
                valid = order[score[order] > 0]
                found = ids[valid], score[valid]
            self.cache[seed] = found
        return self.cache[seed]


def add_bridge_candidates(index, segment, anchor, time, personal, banned, base, features):
    recent = personal.order[personal.time[personal.order] >= segment.cutoff - 3 * DAY_US]
    personal_seeds = personal.items[recent]
    personal_seeds = personal_seeds[(personal_seeds != anchor) & ~banned[personal_seeds]][:2]
    recalled, confidence = [], []
    for seed, weight in zip(np.r_[anchor, personal_seeds], (1, 0.5, 0.35)):
        ids, scores = index.neighbors(seed)
        if len(ids):
            keep = (ids != anchor) & ~banned[ids]
            recalled.append(ids[keep])
            confidence.append(weight * scores[keep])
    found = np.concatenate(recalled) if recalled else EMPTY_INT
    if not len(found):
        return base, np.column_stack((features, np.zeros(len(base), dtype=np.float32)))
    ids, score = _combine(found, np.concatenate(confidence))
    own = personal.items
    eligible = ~np.isin(ids, base) & ~np.isin(ids, own)
    order = np.lexsort((ids, -score))
    novel = ids[order[eligible[order]]][:EXTRA_LIMIT]
    if len(novel):
        extra = segment._candidate_features(novel, anchor, time, personal, (EMPTY_INT, (), (), ()))
        extra[:, 24] = 1 / (1 + len(base) + np.arange(len(novel)))
        features = np.concatenate((features, extra))
    combined = np.r_[base, novel]
    pos, valid = lookup(ids, combined)
    degree = np.zeros(len(combined), dtype=np.float32)
    degree[valid] = score[pos[valid]]
    return combined, np.column_stack((features, degree))
