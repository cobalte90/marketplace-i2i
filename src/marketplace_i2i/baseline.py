"""Check output integrity and filter buyers’ previous contacts."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from marketplace_i2i.baseline_data import (
    Requests,
    lookup,
)

SUBMISSION_LIMIT_BYTES = 5_000_000


def previous_contacts(events: np.ndarray, users: np.ndarray, cutoff: int) -> dict[int, set[int]]:
    contacts = events[events["time"] <= cutoff]
    _, matches = lookup(np.unique(users), contacts["user"])
    by_user = defaultdict(set)
    for user, item in zip(contacts["user"][matches].tolist(), contacts["item"][matches].tolist()):
        by_user[user].add(item)
    return dict(by_user)


def _digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _write_and_validate_csv(
    path: Path,
    requests: Requests,
    rows: np.ndarray,
    chosen: np.ndarray,
    lengths: np.ndarray,
    known: np.ndarray,
    contacted: dict[int, set[int]],
    size_limit: int | None = None,
) -> dict:
    draft = path.with_suffix(".partial")
    with draft.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("request_id", "item_ids"))
        for key, row in zip(requests.keys, rows, strict=True):
            writer.writerow((key, " ".join(map(str, chosen[row, : lengths[row]].tolist()))))
    size = draft.stat().st_size
    if size_limit is not None and size > size_limit:
        raise ValueError(f"{path.name} exceeds {size_limit:,} bytes")
    with draft.open(encoding="utf-8", newline="") as output:
        reader = csv.reader(output)
        if next(reader) != ["request_id", "item_ids"]:
            raise ValueError("Invalid CSV header")
        no_contacts = set()
        for row_number, (line, key, row) in enumerate(
            zip(reader, requests.keys, rows, strict=True)
        ):
            file_key, file_items = line
            ids = [int(item) for item in file_items.split()]
            if file_key != key or ids != chosen[row, : lengths[row]].tolist():
                raise ValueError(f"CSV does not match ranked results for {key}")
            if len(ids) != len(set(ids)) or len(ids) > 10 or int(requests.items[row_number]) in ids:
                raise ValueError(f"Invalid recommendations for {key}")
            if contacted.get(int(requests.users[row_number]), no_contacts).intersection(ids):
                raise ValueError(f"Previously contacted item for {key}")
    draft.replace(path)
    return {
        "requests": len(requests),
        "bytes": size,
        "sha256": _digest(path),
        "empty": int((lengths[rows] == 0).sum()),
        "fewer_than_10": int((lengths[rows] < 10).sum()),
        "unknown_anchor_segment": int((~known[rows]).sum()),
    }
