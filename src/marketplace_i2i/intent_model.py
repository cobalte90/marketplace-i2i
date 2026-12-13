"""CPU inference for the listwise and repeat-visit models exported from PyTorch."""

import hashlib
import json

import numpy as np


def _forward(z, state):
    z = z @ state["0.weight"].T + state["0.bias"]
    z = (z - state["1.running_mean"]) * (
        state["1.weight"] / np.sqrt(state["1.running_var"] + 1e-5)
    ) + state["1.bias"]
    z /= 1 + np.exp(-z)
    z = z @ state["4.weight"].T + state["4.bias"]
    z /= 1 + np.exp(-z)
    return (z @ state["7.weight"].T + state["7.bias"]).ravel()


class IntentModel:
    def __init__(self, path, config_path):
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.models = {}
        for name, checkpoints in self.config["models"].items():
            self.models[name] = []
            for filename, digest in checkpoints:
                file = path / filename
                if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Checkpoint checksum mismatch for {filename}")
                with np.load(file) as arrays:
                    self.models[name].append(dict(arrays))

    def predict(self, name, features):
        result = []
        for start in range(0, len(features), 32768):
            x = features[start : start + 32768].copy()
            if name == "pool":
                x[:, 123:139] *= 2000
            x = np.sign(x) * np.log1p(np.abs(x))
            if name == "pool":
                x = x.astype(np.float16).astype(np.float32)
            models = self.models[name]
            state = models[0]
            z = np.clip((x - state["mu"]) / state["sd"], -5, 5)
            if name == "pool":
                z = z.astype(np.float16).astype(np.float32)
            result.append(np.mean([_forward(z, model) for model in models], axis=0))
        return np.concatenate(result) if result else np.empty(0, dtype=np.float32)
