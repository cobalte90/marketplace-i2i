"""Read requests and partition events by region and microcategory."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from marketplace_i2i.data import ANCHOR_TIME

DAY_US = 86_400_000_000
ANCHOR_WINDOW_US = 6 * 3_600_000_000
PARTITIONS = 128
EVENT_WEIGHTS = {"view": 1, "favorite": 3, "first_text_message": 8}
USER_ITEM = np.dtype([("user", "<i4"), ("item", "<i4"), ("time", "<i8")])


@dataclass
class Requests:
    keys: list[str]
    users: np.ndarray
    items: np.ndarray
    times: np.ndarray

    def __len__(self) -> int:
        return len(self.items)


def load_requests(path: Path) -> Requests:
    columns = ["request_id", "user_id", "anchor_item_id", ANCHOR_TIME]
    table = pq.read_table(path, columns=columns)
    if any(table[name].null_count for name in columns):
        raise ValueError(f"Request columns must be nonnull: {path.name}")
    keys = table["request_id"].to_pylist()
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate request IDs: {path.name}")
    return Requests(keys, *(table[name].to_numpy() for name in columns[1:]))


def _column(batch, name: str) -> np.ndarray:
    return batch[name].to_numpy(zero_copy_only=False)


def _segments(batch) -> tuple[np.ndarray, np.ndarray]:
    category = _column(batch, "microcat_id").astype(np.uint32).astype(np.uint64)
    region = pc.fill_null(batch["region_id"], 0).to_numpy().astype(np.uint32)
    # Pack the two signed IDs without conflating negative values or missing regions.
    return (category << 32) | region, pc.is_valid(batch["region_id"]).to_numpy(zero_copy_only=False)


def segment_partitions(segments: np.ndarray) -> np.ndarray:
    return (((segments >> 32) ^ segments) & (PARTITIONS - 1)).astype(np.uint8)


def _spill(root: Path, prefix: str, records: np.ndarray, partitions: np.ndarray) -> None:
    if not len(records):
        return
    order = np.argsort(partitions, kind="stable")
    offsets = np.searchsorted(partitions[order], np.arange(PARTITIONS + 1, dtype=np.int16))
    ordered = records[order]
    for part in np.flatnonzero(np.diff(offsets)):
        with (root / f"{prefix}-{part:03d}.bin").open("ab") as target:
            ordered[offsets[part] : offsets[part + 1]].tofile(target)


def read_partition(root: Path, prefix: str, part: int, dtype: np.dtype) -> np.ndarray:
    path = root / f"{prefix}-{part:03d}.bin"
    return np.fromfile(path, dtype) if path.is_file() else np.empty(0, dtype)


def _user_items(users, items, times, mask) -> np.ndarray:
    result = np.empty(int(mask.sum()), dtype=USER_ITEM)
    result["user"], result["item"], result["time"] = users[mask], items[mask], times[mask]
    return result


def proxy_requests(views: np.ndarray) -> Requests:
    if not len(views):
        raise ValueError("No proxy views in the validation window")
    order = np.lexsort((views["time"], views["item"], views["user"]))
    views = views[order]
    # Keep the latest view per user and anchor, without consulting the label window.
    unique = np.r_[
        (views["user"][1:] != views["user"][:-1]) | (views["item"][1:] != views["item"][:-1]), True
    ]
    views = views[unique]
    return Requests([], views["user"], views["item"], views["time"])


def lookup(sorted_items: np.ndarray, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positions = np.searchsorted(sorted_items, queries)
    if not len(sorted_items):
        return positions, np.zeros(len(queries), dtype=bool)
    safe = np.minimum(positions, len(sorted_items) - 1)
    return safe, (positions < len(sorted_items)) & (sorted_items[safe] == queries)
