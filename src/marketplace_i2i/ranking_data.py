"""Prepare reusable, chronological partitions for ranking experiments."""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from marketplace_i2i.baseline_data import (
    DAY_US,
    EVENT_WEIGHTS,
    PARTITIONS,
    USER_ITEM,
    _column,
    _segments,
    _spill,
    _user_items,
    lookup,
    read_partition,
    segment_partitions,
)
from marketplace_i2i.data import EVENT_TYPE, HISTORY_TIME, Progress

CACHE_VERSION = 1
HISTORY = np.dtype(
    [
        ("segment", "<u8"),
        ("user", "<i4"),
        ("item", "<i4"),
        ("time", "<i8"),
        ("location", "<i4"),
        ("event", "u1"),
    ]
)
CATALOG = np.dtype([("segment", "<u8"), ("item", "<i4"), ("location", "<i4")])


def input_fingerprint(data: Path) -> dict:
    result = {}
    for path in [
        data / name for name in ("catalog.parquet", "history.parquet", "requests.parquet")
    ]:
        with path.open("rb") as source:
            result[path.name] = hashlib.file_digest(source, "sha256").hexdigest()
    return result


def _partition_catalog(path: Path, root: Path) -> None:
    columns = ["item_id", "microcat_id", "region_id", "location_id"]
    with pq.ParquetFile(path) as parquet:
        progress = Progress("Partition ranking catalog", parquet.metadata.num_rows, "rows")
        for batch in parquet.iter_batches(columns=columns, batch_size=524_288):
            segments, known = _segments(batch)
            output = np.empty(int(known.sum()), dtype=CATALOG)
            output["segment"] = segments[known]
            output["item"] = _column(batch, "item_id")[known]
            output["location"] = _column(batch, "location_id")[known]
            _spill(root, "catalog", output, segment_partitions(output["segment"]))
            progress.advance(batch.num_rows)


def _partition_history(path: Path, root: Path) -> int:
    contacts = []
    max_time = np.iinfo(np.int64).min
    columns = [
        "user_id",
        "item_id",
        HISTORY_TIME,
        EVENT_TYPE,
        "microcat_id",
        "region_id",
        "location_id",
    ]
    with pq.ParquetFile(path) as parquet:
        progress = Progress("Partition ranking history", parquet.metadata.num_rows, "rows")
        for batch in parquet.iter_batches(columns=columns, batch_size=524_288):
            users, items, times, locations = (
                _column(batch, name) for name in ("user_id", "item_id", HISTORY_TIME, "location_id")
            )
            max_time = max(max_time, int(times.max()))
            codes = np.zeros(len(times), dtype=np.uint8)
            for name, value in EVENT_WEIGHTS.items():
                mask = pc.equal(batch[EVENT_TYPE], name).to_numpy(zero_copy_only=False)
                codes[mask] = value
            if not codes.all():
                raise ValueError("History contains null or unsupported event types")

            contacts.append(_user_items(users, items, times, codes == 8))
            segments, known = _segments(batch)
            output = np.empty(int(known.sum()), dtype=HISTORY)
            for name, values in (
                ("segment", segments),
                ("user", users),
                ("item", items),
                ("time", times),
                ("location", locations),
                ("event", codes),
            ):
                output[name] = values[known]
            _spill(root, "events", output, segment_partitions(output["segment"]))
            progress.advance(batch.num_rows)

    np.save(root / "contacts.npy", np.concatenate(contacts) if contacts else np.empty(0, USER_ITEM))
    return max_time


def prepare_ranking_cache(data: Path, cache: Path) -> None:
    inputs = input_fingerprint(data)
    expected = {"version": CACHE_VERSION, "inputs": inputs}
    if cache.exists():
        saved = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        if any(saved[key] != value for key, value in expected.items()):
            raise ValueError(
                f"Input or code signature changed for {cache}. Choose a new cache path."
            )
        print(f"Using ranking cache at {cache}", flush=True)
        return

    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache.parent, prefix="ranking-prep-") as temporary:
        root = Path(temporary)
        raw, output = root / "raw", root / "sorted"
        raw.mkdir()
        output.mkdir()
        _partition_catalog(data / "catalog.parquet", raw)
        max_time = _partition_history(data / "history.parquet", raw)
        if max_time > 0:
            raise ValueError("History contains events after the official cutoff")
        progress = Progress("Sort ranking partitions", PARTITIONS, "partitions")
        for part in range(PARTITIONS):
            history = read_partition(raw, "events", part, HISTORY)
            order = np.lexsort(
                (history["item"], history["time"], history["user"], history["segment"])
            )
            history[order].tofile(output / f"events-{part:03d}.bin")
            catalog = read_partition(raw, "catalog", part, CATALOG)
            np.sort(catalog, order=("segment", "item")).tofile(output / f"catalog-{part:03d}.bin")
            progress.advance(1)
        for array in raw.glob("*.npy"):
            array.rename(output / array.name)
        (output / "manifest.json").write_text(
            json.dumps(expected, indent=2) + "\n", encoding="utf-8"
        )
        output.rename(cache)


def historical_catalog(cache: Path, day: int, *, cutoff_us: int | None = None) -> np.ndarray:
    """Construct the global point-in-time catalog proxy from seven visible days."""
    path = cache / (
        f"snapshot-{day}.npy" if cutoff_us is None else f"snapshot-cutoff-{cutoff_us}.npy"
    )
    if path.is_file():
        return np.load(path, mmap_mode="r")
    cutoff = -day * DAY_US if cutoff_us is None else cutoff_us
    blocks, times = [], []
    progress = Progress(f"Build day -{day} catalog proxy", PARTITIONS, "partitions")
    for part in range(PARTITIONS):
        log = read_partition(cache, "events", part, HISTORY)
        visible = log[(log["time"] > cutoff - 7 * DAY_US) & (log["time"] <= cutoff)]
        if len(visible):
            order = np.lexsort((visible["segment"], visible["time"], visible["item"]))
            items = visible["item"][order]
            last = visible[order[np.r_[items[1:] != items[:-1], True]]]
            meta = np.empty(len(last), CATALOG)
            for name in CATALOG.names:
                meta[name] = last[name]
            blocks.append(meta)
            times.append(last["time"].copy())
        progress.advance(1)
    records, time = np.concatenate(blocks), np.concatenate(times)
    del blocks, times
    order = np.lexsort((records["segment"], time, records["item"]))
    ordered = records[order]
    latest = ordered[np.r_[ordered["item"][1:] != ordered["item"][:-1], True]]
    draft = path.with_suffix(".partial")
    with draft.open("wb") as output:
        np.save(output, latest)
    draft.replace(path)
    return np.load(path, mmap_mode="r")


def live_anchor_metadata(cache: Path, items: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    unique, inverse = np.unique(items, return_inverse=True)
    meta = np.zeros(len(unique), CATALOG)
    known = np.zeros(len(unique), dtype=bool)
    for part in range(PARTITIONS):
        catalog = read_partition(cache, "catalog", part, CATALOG)
        positions, matches = lookup(unique, catalog["item"])
        matched = positions[matches]
        if known[matched].any() or len(np.unique(matched)) != len(matched):
            raise ValueError("An anchor occurs multiple times in the active catalog")
        known[matched], meta[matched] = True, catalog[matches]
    return meta[inverse], known[inverse]
