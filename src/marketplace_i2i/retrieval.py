"""Candidate sources and point-in-time ranking features within a catalog segment."""

from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from marketplace_i2i.baseline_data import DAY_US, lookup

HOUR_US = DAY_US // 24
FEATURES = (
    "views_7d",
    "favorites_7d",
    "contacts_7d",
    "views_24h",
    "favorites_24h",
    "contacts_24h",
    "views_6h",
    "item_last_hours",
    "item_contact_rate",
    "anchor_location_match",
    "own_view_count",
    "own_favorite_count",
    "own_last_hours",
    "own_view_hours",
    "own_favorite_hours",
    "own_time_since_anchor_hours",
    "own_priority",
    "graph_score",
    "graph_support",
    "graph_contacts",
    "raw_popularity",
    "anchor_gap_hours",
    "segment_size",
    "own_segment_items",
    "retrieval_priority",
)
POP_K = 100
CANDIDATE_K = 128
EMPTY_INT = np.empty(0, dtype=np.int32)
NEVER_HOURS = 30 * 24.0


@dataclass
class Graph:
    keys: np.ndarray
    offsets: np.ndarray
    destinations: np.ndarray
    scores: np.ndarray
    support: np.ndarray
    contacts: np.ndarray

    def neighbors(self, anchor: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        row = np.searchsorted(self.keys, anchor)
        if row == len(self.keys) or self.keys[row] != anchor:
            empty = np.empty(0, dtype=np.float32)
            return EMPTY_INT, empty, empty, empty
        sl = slice(self.offsets[row], self.offsets[row + 1])
        return self.destinations[sl], self.scores[sl], self.support[sl], self.contacts[sl]


def build_graph(indices, users, timestamp, event, seed_flags, views) -> Graph:
    """Count directional local transitions within shoppers and a two-hour window."""
    keys, conversions, weights = [], [], []
    for lag in (1, 2, 3, 4, 6, 8):
        if len(indices) <= lag:
            break
        left, right = indices[:-lag], indices[lag:]
        gap = timestamp[lag:] - timestamp[:-lag]
        close = (users[:-lag] == users[lag:]) & (left != right) & (gap <= 2 * HOUR_US)
        for origin, target, kind, is_forward in (
            (left, right, event[lag:], True),
            (right, left, event[:-lag], False),
        ):
            keep = close & seed_flags[origin]
            keys.append((origin[keep].astype(np.uint64) << 32) | target[keep].astype(np.uint32))
            contacts = (kind[keep] == 8) if is_forward else np.zeros(int(keep.sum()), dtype=bool)
            conversions.append(contacts)
            weights.append((1 + (kind[keep] == 3) + 2 * contacts).astype(np.float32) / np.sqrt(lag))
    if not keys or not any(len(key) for key in keys):
        empty = np.empty(0, dtype=np.float32)
        return Graph(EMPTY_INT, np.zeros(1, np.int32), EMPTY_INT, empty, empty, empty)

    packed, conversion, weight = (
        np.concatenate(keys),
        np.concatenate(conversions),
        np.concatenate(weights),
    )
    order = np.argsort(packed, kind="stable")
    packed = packed[order]
    unique = np.r_[0, np.flatnonzero(packed[1:] != packed[:-1]) + 1]
    count = np.diff(np.r_[unique, len(packed)]).astype(np.float32)
    contact = np.add.reduceat(conversion[order], unique, dtype=np.int32).astype(np.float32)
    weighted = np.add.reduceat(weight[order], unique)
    origin = (packed[unique] >> 32).astype(np.int32)
    dest = packed[unique].astype(np.uint32).astype(np.int32)
    # Normalize away the strongest popularity bias while shrinking one-off edges.
    score = weighted / np.power(5 + views[dest], 0.45) * count / (count + 1)
    return _graph_from_edges(origin, dest, score, count, contact, limit=56)


def _graph_from_edges(origin, dest, score, count, contact, limit):
    if not len(origin):
        empty = np.empty(0, dtype=np.float32)
        return Graph(EMPTY_INT, np.zeros(1, np.int32), EMPTY_INT, empty, empty, empty)
    order = np.lexsort((dest, -score, origin))
    origin, dest, score, count, contact = (
        values[order] for values in (origin, dest, score, count, contact)
    )
    starts = np.r_[0, np.flatnonzero(origin[1:] != origin[:-1]) + 1]
    keep = np.arange(len(origin)) - np.repeat(starts, np.diff(np.r_[starts, len(origin)])) < limit
    origin = origin[keep]
    starts = np.r_[0, np.flatnonzero(origin[1:] != origin[:-1]) + 1]
    return Graph(
        origin[starts],
        np.r_[starts, len(origin)],
        dest[keep],
        score[keep],
        count[keep],
        contact[keep],
    )


def _hours(cutoff, timestamp):
    return np.minimum(np.maximum((cutoff - timestamp) / HOUR_US, 0), NEVER_HOURS).astype(np.float32)


@dataclass
class Personal:
    items: np.ndarray
    features: np.ndarray
    time: np.ndarray
    order: np.ndarray


def personal_history(indices, timestamp, events, cutoff) -> Personal:
    order = np.argsort(indices, kind="stable")
    indices, timestamp, events = indices[order], timestamp[order], events[order]
    if not len(indices):
        return Personal(EMPTY_INT, np.empty((0, 6), np.float32), np.empty(0, np.int64), EMPTY_INT)
    change = np.r_[0, np.flatnonzero(indices[1:] != indices[:-1]) + 1]
    count_view = np.add.reduceat(events == 1, change, dtype=np.int32)
    count_fav = np.add.reduceat(events == 3, change, dtype=np.int32)
    unseen = cutoff - 31 * DAY_US
    view = np.maximum.reduceat(np.where(events == 1, timestamp, unseen), change)
    fav = np.maximum.reduceat(np.where(events == 3, timestamp, unseen), change)
    latest = np.maximum(view, fav)
    item = indices[change]
    view_age, fav_age, last_age = (_hours(cutoff, time) for time in (view, fav, latest))
    score = np.exp(-view_age / 18) * (1.0 + 0.55 * np.log1p(count_view)) + 2.2 * np.exp(
        -fav_age / 65
    ) * (1.0 + 0.45 * np.log1p(count_fav))
    features = np.column_stack(
        (np.log1p(count_view), np.log1p(count_fav), last_age, view_age, fav_age, score)
    )
    return Personal(item, features.astype(np.float32), latest, np.lexsort((item, -score)))


def _filter(items, banned):
    return items[~banned[items]]


def _catalog_lookup(items, event_items):
    if len(event_items) < 1024:
        return lookup(items, event_items)
    # Hash-join long event streams once to the segment catalog instead of doing a binary search per row.
    indices = pc.index_in(pa.array(event_items), value_set=pa.array(items))
    known = pc.is_valid(indices).to_numpy(zero_copy_only=False)
    return pc.fill_null(indices, 0).to_numpy(), known


class Segment:
    def __init__(self, catalog, history, cutoff, anchors, *, seed_users=None):
        self.cutoff = cutoff
        self.ids = catalog["item"].copy()
        self.location = catalog["location"].copy()
        self.size = len(catalog)
        known_history = history[
            (history["time"] <= cutoff) & (history["time"] > cutoff - 28 * DAY_US)
        ]
        indices, known = _catalog_lookup(self.ids, known_history["item"])
        history = known_history[known]
        self.index = indices[known].astype(np.int32)
        self.user = history["user"].copy()
        self.time = history["time"].copy()
        self.kind = history["event"].copy()
        self.features, pop, trend, self.pop_scale = self._item_features()
        self.popular = np.argsort(-pop, kind="stable").astype(np.int32)
        self.trending = np.argsort(-trend, kind="stable").astype(np.int32)
        self.location_lists = {}
        self.expanded_graph = seed_users is not None
        self.graph = build_graph(EMPTY_INT, (), (), (), (), ())
        if self.size:
            recent = self.time > cutoff - 10 * DAY_US
            idx, user, timestamp, kind = (
                values[recent] for values in (self.index, self.user, self.time, self.kind)
            )
            if len(idx):
                # Collapse consecutive identical actions, preserving favorite and contact actions.
                keep = np.r_[
                    (idx[1:] != idx[:-1])
                    | (user[1:] != user[:-1])
                    | (kind[1:] != kind[:-1])
                    | (timestamp[1:] - timestamp[:-1] > HOUR_US // 2),
                    True,
                ]
                seeds = np.zeros(self.size, dtype=bool)
                seeds[anchors] = True
                if self.expanded_graph:
                    # Index the recent listings likely to be used as secondary user seeds.
                    _, matching = lookup(np.unique(seed_users), user)
                    seeds[idx[matching & (timestamp >= cutoff - 3 * DAY_US)]] = True
                self.graph = build_graph(
                    idx[keep],
                    user[keep],
                    timestamp[keep],
                    kind[keep],
                    seeds,
                    np.expm1(self.features[:, 0]),
                )

    def _item_features(self):
        age = self.cutoff - self.time
        recent = age < 7 * DAY_US
        window_age, window_kind, window_index = age[recent], self.kind[recent], self.index[recent]
        masks = ((1, 168), (3, 168), (8, 168), (1, 24), (3, 24), (8, 24), (1, 6))
        counts = [
            np.bincount(
                window_index[(window_kind == code) & (window_age < hours * HOUR_US)],
                minlength=self.size,
            )
            for code, hours in masks
        ]
        views, fav, lead, recent, recent_fav, recent_lead, fresh = counts
        last = np.full(self.size, self.cutoff - 30 * DAY_US, dtype=np.int64)
        np.maximum.at(last, self.index, self.time)
        rate = (lead + 0.2) / (views + fav + 15)
        features = np.column_stack(
            (*map(np.log1p, counts), _hours(self.cutoff, last), rate)
        ).astype(np.float32)
        pop = views + 3 * fav + 8 * lead
        trend = (
            0.38 * np.log1p(np.minimum(views, 250))
            + 0.82 * np.log1p(recent)
            + 0.45 * np.log1p(fresh)
            + 0.4 * np.log1p(recent_fav)
            + 1.5 * np.log1p(recent_lead)
            + 0.5 * np.log1p(lead)
        )
        return features, pop, trend, np.log1p(pop).astype(np.float32)

    def shopper(self, user, contacted):
        bounds = np.searchsorted(self.user, [user, user])
        bounds[1] = np.searchsorted(self.user, user, side="right")
        sl = slice(*bounds)
        personal = personal_history(self.index[sl], self.time[sl], self.kind[sl], self.cutoff)
        excluded, matches = lookup(self.ids, np.fromiter(contacted, dtype=np.int32))
        banned = np.zeros(self.size, dtype=bool)
        banned[excluded[matches]] = True
        return personal, banned

    def _loc(self, loc):
        if loc not in self.location_lists:
            self.location_lists[loc] = self.trending[self.location[self.trending] == loc][:160]
        return self.location_lists[loc]

    def _shopper_neighbors(self, anchor, personal, banned, direct):
        order = personal.order[personal.time[personal.order] >= self.cutoff - 3 * DAY_US]
        seeds = personal.items[order]
        seeds = seeds[(seeds != anchor) & ~banned[seeds]][:3]
        items, scores, supports, contacts = [], [], [], []
        if len(seeds):
            # Direct neighbors passed the eligibility filter already. Mask them once for all seeds.
            banned[direct] = True
            try:
                for i, seed in enumerate(seeds):
                    target, score, support, contact = self.graph.neighbors(seed)
                    use = ~banned[target]
                    items.append(target[use][:24])
                    scores.append(score[use][:24] * (0.65 / (1 + 0.3 * i)))
                    supports.append(support[use][:24])
                    contacts.append(contact[use][:24])
            finally:
                banned[direct] = False
        if not items or not any(len(item) for item in items):
            empty = np.empty(0, np.float32)
            return EMPTY_INT, empty, empty, empty
        item, score, support, contact = map(np.concatenate, (items, scores, supports, contacts))
        order = np.lexsort((item, -score))
        _, first = np.unique(item[order], return_index=True)
        use = order[np.sort(first)[:24]]
        return item[use], score[use], support[use], contact[use]

    def candidates(self, anchor, anchor_time, personal, banned):
        previously_banned = bool(banned[anchor])
        banned[anchor] = True
        # A long prefix is only needed for a user with many already-contacted listings.
        pop = _filter(self.popular[: POP_K + 64], banned)[:POP_K]
        if len(pop) < POP_K and self.size > POP_K + 64:
            pop = _filter(self.popular, banned)[:POP_K]
        own = _filter(personal.items[personal.order], banned)[:54]
        neighbors, scores, supports, contacts = self.graph.neighbors(anchor)
        graph_keep = ~banned[neighbors]
        neighbors, scores, supports, contacts = (
            values[graph_keep] for values in (neighbors, scores, supports, contacts)
        )
        secondary = EMPTY_INT
        if self.expanded_graph:
            secondary, seed_score, seed_support, seed_contact = self._shopper_neighbors(
                anchor, personal, banned, neighbors
            )
        local = _filter(self._loc(self.location[anchor]), banned)[:23]
        trend = _filter(self.trending[:96], banned)[:25]
        if len(secondary):
            pool = np.concatenate(
                (
                    own[:38],
                    neighbors[:24],
                    secondary[:16],
                    local[:15],
                    trend[:13],
                    own[38:],
                    neighbors[24:],
                    secondary[16:],
                    pop,
                    trend[13:],
                )
            )
            neighbors = np.r_[neighbors, secondary]
            scores, supports, contacts = (
                np.r_[direct, indirect]
                for direct, indirect in (
                    (scores, seed_score),
                    (supports, seed_support),
                    (contacts, seed_contact),
                )
            )
        else:
            pool = np.concatenate(
                (
                    own[:38],
                    neighbors[:30],
                    local,
                    trend[:18],
                    own[38:],
                    neighbors[30:],
                    pop,
                    trend[18:],
                )
            )
        if len(pool):
            _, first = np.unique(pool, return_index=True)
            candidates = pool[np.sort(first)[:CANDIDATE_K]]
        else:
            candidates = EMPTY_INT
        banned[anchor] = previously_banned
        if not len(candidates):
            return candidates, np.empty((len(candidates), len(FEATURES)), np.float32)

        features = self._candidate_features(
            candidates, anchor, anchor_time, personal, (neighbors, scores, supports, contacts)
        )
        return candidates, features

    def _candidate_features(self, candidates, anchor, anchor_time, personal, graph):
        neighbors, scores, supports, contacts = graph
        features = np.zeros((len(candidates), len(FEATURES)), dtype=np.float32)
        features[:, :9] = self.features[candidates]
        features[:, 9] = self.location[candidates] == self.location[anchor]
        features[:, 12:15] = NEVER_HOURS
        features[:, 15] = -NEVER_HOURS
        positions, match = lookup(personal.items, candidates)
        if match.any():
            values = personal.features[positions[match]]
            features[match, 10:15] = values[:, :5]
            features[match, 16] = values[:, 5]
            features[match, 15] = np.clip(
                (personal.time[positions[match]] - anchor_time) / HOUR_US, -NEVER_HOURS, NEVER_HOURS
            )
        order = np.argsort(neighbors)
        positions, match = lookup(neighbors[order], candidates)
        if match.any():
            take = order[positions[match]]
            features[match, 17:20] = np.column_stack(
                (scores[take], np.log1p(supports[take]), np.log1p(contacts[take]))
            )
        features[:, 20] = self.pop_scale[candidates]
        features[:, 21] = _hours(self.cutoff, anchor_time)
        features[:, 22] = np.log1p(self.size)
        features[:, 23] = np.log1p(len(personal.items))
        features[:, 24] = 1 / (1 + np.arange(len(candidates)))
        return features
