"""Atomic feature checkpoints and buyer history shards for training."""

import json
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from marketplace_i2i.baseline_data import DAY_US, PARTITIONS, read_partition
from marketplace_i2i.data import Progress
from marketplace_i2i.ranking_data import HISTORY

SHOPPER_SHARDS = 32
LOOKBACK = 10 * DAY_US


def _write_array(path, **arrays):
    draft = path.with_suffix(".partial")
    with draft.open("wb") as stream:
        np.savez(stream, **arrays)
    draft.replace(path)


def prepare_shopper_shards(cache, root, cutoffs):
    stamp = {
        "input": json.loads((cache / "manifest.json").read_text(encoding="utf-8")),
        "since": min(cutoffs) - LOOKBACK,
        "until": max(cutoffs),
        "shards": SHOPPER_SHARDS,
        "version": 1,
    }
    if root.is_dir():
        if json.loads((root / "manifest.json").read_text(encoding="utf-8")) != stamp:
            raise ValueError("Shopper history has different inputs or time bounds")
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix="source-history-") as temporary:
        draft = Path(temporary) / "sorted"
        draft.mkdir()
        with ExitStack() as stack:
            streams = [
                stack.enter_context((Path(temporary) / f"raw-{shard}.bin").open("wb"))
                for shard in range(SHOPPER_SHARDS)
            ]
            progress = Progress("Partition recent history by buyer", PARTITIONS, "partitions")
            for part in range(PARTITIONS):
                history = read_partition(cache, "events", part, HISTORY)
                visible = history[
                    (history["time"] > stamp["since"]) & (history["time"] <= stamp["until"])
                ]
                shard = visible["user"] % SHOPPER_SHARDS
                order = np.argsort(shard, kind="stable")
                sorted_rows = visible[order]
                bounds = np.searchsorted(shard[order], np.arange(SHOPPER_SHARDS + 1))
                for stream, lo, hi in zip(streams, bounds[:-1], bounds[1:], strict=True):
                    sorted_rows[lo:hi].tofile(stream)
                progress.advance(1)
        progress = Progress("Sort buyer timelines", SHOPPER_SHARDS, "shards")
        for shard in range(SHOPPER_SHARDS):
            history = np.fromfile(Path(temporary) / f"raw-{shard}.bin", dtype=HISTORY)
            order = np.lexsort(
                (history["item"], history["event"], history["time"], history["user"])
            )
            history[order].tofile(draft / f"buyer-{shard:02}.bin")
            progress.advance(1)
        (draft / "manifest.json").write_text(json.dumps(stamp, indent=2), encoding="utf-8")
        draft.rename(root)
