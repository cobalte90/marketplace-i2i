"""Collect all anchor views in the requested windows."""

import json
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from marketplace_i2i.baseline_data import ANCHOR_WINDOW_US, DAY_US, USER_ITEM, _column, _user_items
from marketplace_i2i.data import EVENT_TYPE, HISTORY_TIME, Progress

HOLDOUT = -DAY_US - 1_000_000


def views_path(root: Path, cutoff: int) -> Path:
    return root / f"views-{cutoff}.bin"


def load_views(root: Path, cutoff: int) -> np.ndarray:
    return np.fromfile(views_path(root, cutoff), dtype=USER_ITEM)


def collect_population_views(data: Path, ranked_cache: Path, output: Path, *, cutoffs) -> None:
    metadata = {
        "input": json.loads((ranked_cache / "manifest.json").read_text(encoding="utf-8"))["inputs"],
        "cutoffs_us": list(cutoffs),
        "anchor_window_us": ANCHOR_WINDOW_US,
    }
    if output.is_dir():
        existing = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if existing != metadata:
            raise ValueError(
                f"Different inputs or windows at {output}. Choose a new cache directory."
            )
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["user_id", "item_id", HISTORY_TIME, EVENT_TYPE]
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="population-") as temporary:
        draft = Path(temporary) / "views"
        draft.mkdir()
        maximum = np.iinfo(np.int64).min
        with pq.ParquetFile(data / "history.parquet") as history, ExitStack() as stack:
            streams = {
                cutoff: stack.enter_context(views_path(draft, cutoff).open("wb"))
                for cutoff in cutoffs
            }
            progress = Progress(
                "Collect all shoppers across temporal windows", history.metadata.num_rows, "events"
            )
            for batch in history.iter_batches(columns=columns, batch_size=524_288):
                user, item, time = (_column(batch, name) for name in columns[:3])
                maximum = max(maximum, int(time.max()))
                view = pc.equal(batch[EVENT_TYPE], "view").to_numpy(zero_copy_only=False)
                for cutoff, stream in streams.items():
                    selected = view & (time > cutoff - ANCHOR_WINDOW_US) & (time <= cutoff)
                    if selected.any():
                        _user_items(user, item, time, selected).tofile(stream)
                progress.advance(batch.num_rows)
        if maximum < max(cutoffs) + DAY_US:
            raise ValueError("History does not cover the latest 24-hour label window")
        (draft / "manifest.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        draft.rename(output)
