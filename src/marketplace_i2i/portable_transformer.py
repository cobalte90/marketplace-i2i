"""Deterministic CPU inference for the selected single-layer candidate Transformer."""

import json

import numpy as np
from scipy.special import erf


class PortableTransformer:
    def __init__(self, path):
        with np.load(path) as saved:
            self.metadata = json.loads(str(saved["metadata"]))
            self.weights = {
                key: saved[key].astype(np.float64) for key in saved.files if key != "metadata"
            }
        if self.metadata["variant"] != "residual_transformer":
            raise ValueError("Unexpected Transformer architecture")

    def linear(self, x, name):
        return x @ self.weights[f"{name}.weight"].T + self.weights[f"{name}.bias"]

    def norm(self, x, name):
        centered = x - x.mean(axis=-1, keepdims=True)
        return (
            centered
            / np.sqrt((centered**2).mean(axis=-1, keepdims=True) + 1e-5)
            * self.weights[f"{name}.weight"]
            + self.weights[f"{name}.bias"]
        )

    @staticmethod
    def gelu(x):
        return 0.5 * x * (1 + erf(x / np.sqrt(2)))

    def attention(self, x, mask):
        batch, length, width = x.shape
        projected = (
            x @ self.weights["encoder.self_attn.in_proj_weight"].T
            + self.weights["encoder.self_attn.in_proj_bias"]
        )
        projected = projected.reshape(batch, length, 3, 4, width // 4)
        q, k, v = (projected[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        score = q @ k.transpose(0, 1, 3, 2) / np.sqrt(width // 4)
        visible = mask.copy()
        visible[:, 0] = True
        score = np.where(visible[:, None, None, :], score, -1e9)
        probability = np.exp(score - score.max(axis=-1, keepdims=True))
        probability /= probability.sum(axis=-1, keepdims=True)
        attended = (probability @ v).transpose(0, 2, 1, 3).reshape(batch, length, width)
        return self.linear(attended, "encoder.self_attn.out_proj")

    def predict(self, features, mask):
        if features.shape[-1] != self.metadata["feature_width"]:
            raise ValueError("Unexpected Transformer feature schema")
        x = np.clip((features - self.weights["mean"]) / self.weights["scale"], -8, 8)
        encoded = self.gelu(self.norm(self.linear(x, "input.0"), "input.1"))
        encoded += self.attention(self.norm(encoded, "encoder.norm1"), mask)
        ff = self.gelu(self.linear(self.norm(encoded, "encoder.norm2"), "encoder.linear1"))
        encoded += self.linear(ff, "encoder.linear2")
        adjustment = self.linear(encoded, "head").squeeze(-1)
        return -1.5 * np.log1p(np.arange(features.shape[1]) / 4) + 2.5 * np.tanh(adjustment / 2.5)
