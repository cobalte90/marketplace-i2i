"""One independent candidate list per buyer, region and microcategory at a fixed cutoff."""

import numpy as np

from marketplace_i2i.baseline_data import PARTITIONS, lookup, read_partition, segment_partitions
from marketplace_i2i.data import Progress
from marketplace_i2i.intent_signals import activity_signals, buyer_signals, repeat_features
from marketplace_i2i.neighborhood import neighbor_candidates
from marketplace_i2i.ranking_data import CATALOG, HISTORY
from marketplace_i2i.retrieval import HOUR_US

RELATIVE = (
    "dwell_sum_view",
    "dwell_max_view",
    "time_view",
    "time_fav",
    "time_first",
    "freq_all_view",
    "freq_all_fav",
    "geo_count_seg",
    "geo_count_msg",
    "dwell_valid_view",
)


def visible_timelines(cache, users, cutoff):
    buyers = np.unique(users)
    parts = []
    bar = Progress("Buyer histories", PARTITIONS, "partitions")
    for part in range(PARTITIONS):
        raw = read_partition(cache, "events", part, HISTORY)
        parts.append(raw[(raw["time"] <= cutoff) & np.isin(raw["user"], buyers)])
        bar.advance(1)
    stream = np.concatenate(parts)
    order = np.lexsort((stream["item"], stream["event"], stream["time"], stream["user"]))
    return stream[order]


def _segment_slice(table, segment):
    keys = table["segment"]
    return table[np.searchsorted(keys, segment) : np.searchsorted(keys, segment, "right")]


def _items(history, segment, catalog, banned, neighbors, popular):
    same = history[history["segment"] == segment]
    _, first = np.unique(same["item"][::-1], return_index=True)
    recent = same["item"][::-1][np.sort(first)[:100]]
    recent = recent[lookup(catalog["item"], recent)[1]]
    candidates, graph = neighbors
    if len(candidates) < 24:
        recent = np.r_[recent, popular]
    items, pick = np.unique(np.r_[candidates, recent], return_index=True)
    valid = ~np.isin(items, np.fromiter(banned, dtype=np.int32))
    items = items[valid]
    features = np.vstack((graph, np.zeros((len(recent), graph.shape[1]), "f")))[pick[valid]]
    ranks = np.argsort(np.argsort(-features, axis=0, kind="stable"), axis=0, kind="stable")
    return items, np.column_stack((features, np.where(features > 0, ranks, 999))).astype("f")


def _features(history, segment, catalog, items, cutoff):
    loc = catalog["location"][np.searchsorted(catalog["item"], items)]
    values, names = buyer_signals(history, items, loc, segment, cutoff)
    cols = [names.index(key) for key in RELATIVE]
    v = values[:, cols] * np.array([1, 1, -1, -1, 1, 1, 1, 1, 1, 1])
    relative = v / np.maximum(abs(v).mean(0), 0.01)
    return np.column_stack((values, v - v.max(0), relative)).astype("f")


def _popular(log, catalog, cutoff):
    visible = log[(log["time"] <= cutoff) & (log["time"] > cutoff - 168 * HOUR_US)]
    items, freq = np.unique(visible["item"], return_counts=True)
    ok = lookup(catalog["item"], items)[1]
    return items[ok][np.argsort(-freq[ok], kind="stable")[:100]]


def pools(cache, users, segments, past, timelines, cutoff=0, snapshot=None):
    """Use inactive listings for matching, but return only IDs in the active segment."""
    groups, inverse = np.unique(
        np.rec.fromarrays([segments, users], names="seg,user"), return_inverse=True
    )
    parts = segment_partitions(groups.seg)
    start = np.searchsorted(timelines["user"], groups.user)
    stop = np.searchsorted(timelines["user"], groups.user, "right")
    query_order = np.argsort(inverse, kind="stable")
    query_rows = np.split(query_order, np.cumsum(np.bincount(inverse))[:-1])
    if snapshot is not None:
        shards = segment_partitions(snapshot["segment"])
        sort = np.lexsort((snapshot["item"], snapshot["segment"], shards))
        bounds = np.searchsorted(shards[sort], np.arange(PARTITIONS + 1))
        table = snapshot[sort]
    for part in np.unique(parts):
        cat = (
            read_partition(cache, "catalog", part, CATALOG)
            if snapshot is None
            else table[bounds[part] : bounds[part + 1]]
        )
        data = read_partition(cache, "events", part, HISTORY)
        for seg in np.unique(groups.seg[parts == part]):
            positions = np.flatnonzero(groups.seg == seg)
            log = _segment_slice(data, seg)
            catalog = _segment_slice(cat, seg)
            known = np.isin(groups.user[positions], np.unique(log["user"][log["time"] <= cutoff]))
            positions = positions[known]
            if not len(positions) or not len(catalog):
                continue
            neighbors, _ = neighbor_candidates(log, groups.user[positions], cutoff, catalog["item"])
            popular = (
                _popular(log, catalog, cutoff) if any(len(x[0]) < 24 for x in neighbors) else None
            )
            records = []
            for row, neighbors_for_user in zip(positions, neighbors, strict=True):
                user = groups.user[row]
                history = timelines[start[row] : stop[row]]
                items, graph = _items(
                    history, seg, catalog, past.get(int(user), ()), neighbors_for_user, popular
                )
                if not len(items):
                    continue
                personal = _features(history, seg, catalog, items, cutoff)
                extra = repeat_features(history, seg, cutoff)
                repeat = np.empty((0, 190), "f")
                match = np.empty(0, np.intp)
                if extra is not None:
                    source, values, _ = extra
                    index, valid = lookup(items, source)
                    repeat, match = values[valid], index[valid]
                records.append((query_rows[row], items, personal, graph, match, repeat))
            if not records:
                continue
            unique, back = np.unique(np.concatenate([v[1] for v in records]), return_inverse=True)
            stats, _ = activity_signals(log, unique, cutoff)
            offset = 0
            for rows, items, personal, graph, match, repeat in records:
                activity = stats[back[offset : offset + len(items)]]
                yield rows, items, np.column_stack((personal, graph, activity)), match, repeat
                offset += len(items)
