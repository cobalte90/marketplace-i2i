"""Small end-to-end checks with the actual checkpoints and a synthetic local catalog."""

import csv
import json
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from marketplace_i2i.__main__ import CONFIG, main, verify_weights
from marketplace_i2i.baseline_data import DAY_US, USER_ITEM, Requests
from marketplace_i2i.population import HOLDOUT
from marketplace_i2i.ranking import _fold_targets
from marketplace_i2i.ranking_data import CATALOG
from marketplace_i2i.validation import latest_views


def test_cutoff_and_label_horizon():
    requests = Requests(["q"], np.array([3]), np.array([10]), np.array([HOLDOUT]))
    snapshot = np.array([(5, item, 2) for item in (10, 11, 12, 13, 14)], dtype=CATALOG)
    contacts = np.array(
        [
            (3, 11, HOLDOUT),
            (3, 11, HOLDOUT + 1),
            (3, 12, HOLDOUT + 1),
            (3, 13, HOLDOUT + DAY_US),
            (3, 14, HOLDOUT + DAY_US + 1),
            (3, 99, HOLDOUT + 1),
        ],
        dtype=USER_ITEM,
    )
    _, _, past, truth, _, _ = _fold_targets(requests, snapshot, contacts, HOLDOUT)
    assert past == {3: {11}}
    assert truth[3, 5] == {12, 13}


def test_last_anchor_breaks_ties_by_id_and_ignores_missing_segments():
    q = Requests([], np.array([9] * 5), np.array([1, 4, 3, 7, 8]), np.array([-2, -1, -1, -3, 0]))
    mask = latest_views(q, np.array([2, 2, 2, 3, 2]), np.array([True] * 4 + [False]))
    assert q.items[mask].tolist() == [3, 7]


def test_validate_has_independent_trees():
    release = json.loads((CONFIG / "release.json").read_text())
    for command in ["predict", "validate"]:
        verify_weights(command, release)
    manifest = release["files"]
    for path in [key for key in manifest if key.startswith("validate/")]:
        assert manifest[path] != manifest[path.replace("validate/", "predict/")]


@pytest.fixture
def sample(tmp_path):
    data = tmp_path / "data"
    data.mkdir()

    def save(name, rows):
        pq.write_table(pa.Table.from_pylist(rows), data / f"{name}.parquet")

    def listing(item):
        return dict(
            item_id=item,
            microcat_id=20 if item != 6 else 30,
            location_id=8,
            region_id=9 if item != 7 else 11,
        )

    save("catalog", [listing(i) for i in [-3, 1, 2, 4, 5, 6, 7]])

    def event(user, item, offset, kind="view"):
        return dict(
            **listing(item), user_id=user, event_time_offset_us=HOLDOUT + offset, event_type=kind
        )

    save(
        "history",
        [
            event(3, 1, -1),
            event(3, -3, -5),
            event(3, 2, -9, "first_text_message"),
            event(3, 8, -11),
            event(3, 5, -12, "favorite"),
            event(7, 4, -21),
            event(7, 1, -23),
            event(7, 5, -25),
            event(3, 4, 100, "first_text_message"),
            event(7, -3, DAY_US),
        ],
    )
    save(
        "requests",
        [dict(request_id="r", user_id=3, anchor_item_id=1, anchor_view_offset_us=HOLDOUT - 1)],
    )
    return data


def run_cli(cmd, data, tmp_path, monkeypatch):
    folder = tmp_path / cmd
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "marketplace-i2i",
            cmd,
            "--data",
            str(data),
            "--cache",
            str(tmp_path / "index"),
            "--out",
            str(folder),
        ],
    )
    main()
    return folder


def test_predict_keeps_revisits_and_filters_contacts_and_inactive_items(
    sample, tmp_path, monkeypatch
):
    out = run_cli("predict", sample, tmp_path, monkeypatch)
    with (out / "answer.csv").open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["request_id", "item_ids"]
    assert len(rows) == 2 and rows[1][0] == "r"
    assert sorted(map(int, rows[1][1].split())) == [-3, 5]


def test_historical_validation_keeps_the_future_contact_as_a_label(sample, tmp_path, monkeypatch):
    out = run_cli("validate", sample, tmp_path, monkeypatch)
    metrics = json.loads((out / "metrics.json").read_text())
    # Only views (items 1, -3 and 8) are anchors. Item 5 is a favorite only.
    assert metrics["all"]["queries"] == 3
    assert metrics["all"]["ranked_recall@100"] == 1.0
    assert metrics["last_view"]["queries"] == 1
