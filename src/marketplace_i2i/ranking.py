"""Iterate segment-local requests and form held-out contact labels."""

from collections import defaultdict

import numpy as np

from marketplace_i2i.baseline import previous_contacts
from marketplace_i2i.baseline_data import (
    DAY_US,
    PARTITIONS,
    lookup,
    read_partition,
    segment_partitions,
)
from marketplace_i2i.ranking_data import (
    CATALOG,
    HISTORY,
)
from marketplace_i2i.retrieval import Segment

DISCOUNT = 1 / np.log2(np.arange(2, 12))
IDEAL = np.r_[0, np.cumsum(DISCOUNT)]


def _queries_by_segment(
    cache,
    requests,
    anchor_meta,
    known,
    cutoff,
    contacted,
    *,
    snapshot=None,
    expanded=False,
):
    request_segments = anchor_meta["segment"]
    shards = segment_partitions(request_segments)
    if snapshot is not None:
        catalogue_shards = segment_partitions(snapshot["segment"])
        order = np.lexsort((snapshot["item"], snapshot["segment"], catalogue_shards))
        sorted_snapshot = snapshot[order]
        bounds = np.searchsorted(catalogue_shards[order], np.arange(PARTITIONS + 1))

    for part in range(PARTITIONS):
        rows = np.flatnonzero(known & (shards == part))
        if not len(rows):
            continue
        rows = rows[np.lexsort((requests.users[rows], request_segments[rows]))]
        keys, divisions = np.unique(request_segments[rows], return_index=True)
        if snapshot is None:
            catalog = read_partition(cache, "catalog", part, CATALOG)
        else:
            catalog = sorted_snapshot[bounds[part] : bounds[part + 1]]
        history = read_partition(cache, "events", part, HISTORY)
        cat_edges = (
            np.searchsorted(catalog["segment"], keys),
            np.searchsorted(catalog["segment"], keys, side="right"),
        )
        log_edges = (
            np.searchsorted(history["segment"], keys),
            np.searchsorted(history["segment"], keys, side="right"),
        )
        groups = np.split(rows, divisions[1:])
        for group, ca, cb, ha, hb in zip(groups, *cat_edges, *log_edges, strict=True):
            items = catalog[ca:cb]
            anchors, present = lookup(items["item"], requests.items[group])
            if not present.all():
                raise ValueError("An anchor is missing from its expected segment")
            segment = Segment(
                items,
                history[ha:hb],
                cutoff,
                anchors,
                seed_users=requests.users[group] if expanded else None,
            )
            previous = None
            empty = set()
            for row, anchor in zip(group, anchors):
                user = int(requests.users[row])
                if user != previous:
                    personal, banned = segment.shopper(user, contacted.get(user, empty))
                    previous = user
                yield row, int(anchor), segment, personal, banned


def _fold_targets(requests, snapshot, contacts, cutoff):
    anchor_index, known = lookup(snapshot["item"], requests.items)
    anchors = snapshot[anchor_index]
    past = previous_contacts(contacts, requests.users, cutoff)
    future = contacts[(contacts["time"] > cutoff) & (contacts["time"] <= cutoff + DAY_US)]
    _, same_users = lookup(np.unique(requests.users), future["user"])
    future = future[same_users]
    index, valid = lookup(snapshot["item"], future["item"])
    relevant = defaultdict(set)
    empty = set()
    for row, segment in zip(future[valid], snapshot["segment"][index[valid]], strict=True):
        user, item = int(row["user"]), int(row["item"])
        if item not in past.get(user, empty):
            relevant[user, int(segment)].add(item)
    return anchors, known, past, relevant, int(len(future)), int(valid.sum())
