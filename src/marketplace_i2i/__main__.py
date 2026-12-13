"""Run from the root of the checkout. Model inference needs only a CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path

# Fix BLAS parallelism before NumPy or CatBoost imports their shared libraries.
os.environ["OPENBLAS_NUM_THREADS"] = "2"
CONFIG = Path("config")
WEIGHTS = Path("weights")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_weights(command, release):
    """Check all shared files and the four trees specific to the selected time window."""
    for name, expected in release["files"].items():
        path = WEIGHTS / name
        if path.parent.name in {"validate", "predict"} and path.parent.name != command:
            continue
        if not path.is_file() or sha(path) != expected:
            raise ValueError(f"Missing or damaged weights: {path}")


def models(command):
    from catboost import CatBoostClassifier

    from marketplace_i2i.anchor_model import AnchorPredictor, Config
    from marketplace_i2i.context_inference import ContextPredictor
    from marketplace_i2i.intent_model import IntentModel

    options = json.loads((CONFIG / "anchor.json").read_text(encoding="utf-8"))
    cfg = Config(**options["selected"])
    root = WEIGHTS / command
    base = AnchorPredictor(
        CatBoostClassifier().load_model(str(root / f"{cfg.model}.cbm")),
        cfg,
        options["heuristic_weights"],
        CatBoostClassifier().load_model(str(root / "classifier.cbm")),
    )
    return ContextPredictor(base, WEIGHTS, command, options), IntentModel(
        WEIGHTS / "intent", CONFIG / "intent.json"
    )


def main():
    import numpy as np

    from marketplace_i2i.intent_release import predict_intent
    from marketplace_i2i.ranking_data import prepare_ranking_cache

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["predict", "validate"])
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/index"))
    parser.add_argument("--out", type=Path, help="New directory for output files")
    args = parser.parse_args()
    output = args.out or Path("runs") / args.command
    if output.exists():
        parser.error(f"{output} already exists. Choose a fresh directory with --out")
    release = json.loads((CONFIG / "release.json").read_text(encoding="utf-8"))
    for name in release["inputs"]:
        if not (args.data / name).is_file():
            parser.error(f"Missing input: {args.data / name}")
    verify_weights(args.command, release)
    predictor, model = models(args.command)
    prepare_ranking_cache(args.data, args.cache)
    inputs = json.loads((args.cache / "manifest.json").read_text(encoding="utf-8"))["inputs"]
    contacts = np.load(args.cache / "contacts.npy", mmap_mode="r")
    output.mkdir(parents=True, exist_ok=False)
    if args.command == "validate":
        from marketplace_i2i.validation import validate

        validate(args.data, args.cache, output, contacts, predictor, model)
        return
    predict_intent(args.data, args.cache, output, contacts, predictor, model)
    path = output / "answer.csv"
    if inputs == release["inputs"]:
        if sha(path) != release["output"]["sha256"]:
            raise ValueError(f"Output differs from the submitted file: {sha(path)}")
        print("Verified submission SHA-256", flush=True)
    else:
        print("Different input dataset. Reference SHA-256 does not apply.", flush=True)
    print(path.resolve())


if __name__ == "__main__":
    main()
