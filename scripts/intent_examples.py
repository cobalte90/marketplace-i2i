"""Create point-in-time lists for the two neural heads in the neighborhood ranker."""

import argparse
from pathlib import Path

import numpy as np

from marketplace_i2i.baseline_data import proxy_requests, segment_partitions
from marketplace_i2i.intent_pool import pools, visible_timelines
from marketplace_i2i.intent_signals import repeat_features
from marketplace_i2i.population import collect_population_views, load_views
from marketplace_i2i.ranking import IDEAL, _fold_targets
from marketplace_i2i.ranking_data import HISTORY, historical_catalog, prepare_ranking_cache
from marketplace_i2i.retrieval import HOUR_US
from marketplace_i2i.source_index import _write_array, prepare_shopper_shards

HOURS = (96, 90, 84, 78)
BUYER_SHARDS = (1, 10, 11, 12, 14, 15, 16, 2, 4, 6, 7, 8)


def return_examples(shard, buyers, root):
    p = root / f"buyers-{shard}.npz"
    if p.exists():
        raise FileExistsError(p)
    d = np.fromfile(buyers / f"buyer-{shard:02}.bin", dtype=HISTORY)
    # Find positive repeat examples at regular cutoffs, then build features from visible events only.
    xs = []
    ys = []
    ww = []
    ls = []
    starts = np.r_[0, np.flatnonzero(d["user"][1:] != d["user"][:-1]) + 1, len(d)]
    ci = np.flatnonzero(d["event"] == 8)
    contacts = np.unique(np.searchsorted(starts, ci, side="right") - 1)
    for z in contacts:
        a = d[starts[z] : starts[z + 1]]
        # Only generate groups that have a subsequent message to a previously visible item.
        msg = a[a["event"] == 8]
        if len(a) < 4:
            continue
        dup = np.isin(msg["item"], a["item"][a["event"] != 8])
        matched = msg[dup]
        if not len(matched):
            continue
        pairs = set()
        for e in matched:
            high = ((-int(e["time"])) // (6 * HOUR_US) + 1) * 6
            for h in range(max(78, high), min(238, high + 24), 6):
                pairs.add((h, int(e["segment"])))
        for h, seg in sorted(pairs):
            t = -h * HOUR_US
            hist = a[: np.searchsorted(a["time"], t, side="right")]
            recent = hist[hist["time"] > t - 6 * HOUR_US]
            anchors = recent["item"][(recent["segment"] == seg) & (recent["event"] == 1)]
            if not len(anchors):
                continue
            targets = msg["item"][
                (msg["time"] > t) & (msg["time"] <= t + 24 * HOUR_US) & (msg["segment"] == seg)
            ]
            if not np.isin(targets, hist["item"]).any():
                continue
            out = repeat_features(hist, seg, t)
            if out is None:
                continue
            ids, x, names = out
            labels = np.isin(ids, targets)
            if len(ids) < 2 or not labels.any():
                continue
            w = (len(np.unique(anchors)) - np.isin(ids, anchors).astype(float)) ** 0.45 / IDEAL[
                min(len(targets), 10)
            ]
            if not np.any(w[labels]):
                continue
            xs.append(x)
            ys.append(labels)
            ww.append(w)
            ls.append(len(ids))
    _write_array(
        p,
        x=np.concatenate(xs),
        y=np.concatenate(ys),
        weights=np.concatenate(ww),
        lengths=ls,
        names=names,
    )
    print(shard, len(xs), sum(ls), np.sum(np.concatenate(ys)))


def lists(h, cache, views, root):
    t = -h * HOUR_US
    snapshot = historical_catalog(cache, h // 24, cutoff_us=t)
    requests = proxy_requests(load_views(views, t))
    contacts = np.load(cache / "contacts.npy", mmap_mode="r")
    meta, known, past, labels, _, _ = _fold_targets(requests, snapshot, contacts, t)
    rows = []
    for row in np.flatnonzero(known):
        targets = labels.get((int(requests.users[row]), int(meta["segment"][row])))
        if targets and targets - {int(requests.items[row])}:
            rows.append(row)
    rows = np.asarray(rows)
    segments = meta["segment"][rows]
    rows = rows[np.lexsort((requests.users[rows], segments, segment_partitions(segments)))]
    users = requests.users[rows]
    seg = meta["segment"][rows]
    anchors = requests.items[rows]
    timeline = visible_timelines(cache, users, t)
    xs = []
    ys = []
    ws = []
    ls = []
    for group, ids, x, _, _ in pools(cache, users, seg, past, timeline, t, snapshot):
        r = group[0]
        targets = labels[int(users[r]), int(seg[r])]
        available = set().union(*(targets - {int(key)} for key in anchors[group]))
        xs.append(x)
        ys.append(np.isin(ids, list(available)))
        ws.append(
            (len(group) - np.isin(ids, anchors[group]).astype(float))
            / IDEAL[min(len(available), 10)]
        )
        ls.append(len(ids))
        if len(ls) % 500 == 0:
            print(h, len(ls), "lists", flush=True)
    matrix = np.concatenate(xs)
    _write_array(
        root / f"clean{h}.npz",
        personal=matrix[:, :123],
        graph=matrix[:, 123:155],
        stats=matrix[:, 155:],
        lengths=ls,
        y=np.concatenate(ys),
        weight=np.concatenate(ws),
    )
    print(h, len(ls), len(matrix), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/index"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=False)
    prepare_ranking_cache(args.data, args.cache)
    collect_population_views(
        args.data, args.cache, root / "views", cutoffs=tuple(-h * HOUR_US for h in HOURS)
    )
    for h in HOURS:
        lists(h, args.cache, root / "views", root)
    prepare_shopper_shards(args.cache, root / "buyers", (-84 * HOUR_US, -26 * HOUR_US))
    for shard in BUYER_SHARDS:
        return_examples(shard, root / "buyers", root)


if __name__ == "__main__":
    main()
