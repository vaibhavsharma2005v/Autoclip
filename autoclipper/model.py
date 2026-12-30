from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


def normalize_features(features: Sequence[float]) -> list[float]:
    if len(features) != 3:
        raise ValueError("Expected features: audio RMS dB, motion, and scene score")

    audio_rms_db, motion, scene_score = features
    audio = max(0.0, min(1.0, (float(audio_rms_db) + 60.0) / 60.0))
    motion_normalized = max(0.0, min(1.0, float(motion) / 30.0))
    scene_normalized = max(0.0, min(1.0, float(scene_score) / 0.5))
    return [audio, motion_normalized, scene_normalized]


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


@dataclass
class HighlightRanker:
    weights: list[float]
    bias: float

    @classmethod
    def load(cls, path: str | Path) -> "HighlightRanker":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("type") != "logistic":
            raise ValueError("Only local logistic ranker models are supported")
        weights = data.get("weights")
        if not isinstance(weights, list) or len(weights) != 3:
            raise ValueError("Model weights must contain three values")
        bias = data.get("bias")
        if not isinstance(bias, (int, float)):
            raise ValueError("Model bias must be numeric")
        return cls([float(value) for value in weights], float(bias))

    def predict(self, features: Sequence[float]) -> float:
        normalized = normalize_features(features)
        score = self.bias
        for weight, feature in zip(self.weights, normalized):
            score += weight * feature
        return sigmoid(score)

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(
                {
                    "type": "logistic",
                    "weights": self.weights,
                    "bias": self.bias,
                    "feature_order": ["audio_rms_db", "motion", "scene_score"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


def train_ranker(
    samples: Iterable[tuple[Sequence[float], float]],
    *,
    epochs: int = 500,
    learning_rate: float = 0.1,
    seed: int = 42,
) -> HighlightRanker:
    rows = list(samples)
    if not rows:
        raise ValueError("Training requires at least one labeled sample")
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    weights = [0.0, 0.0, 0.0]
    bias = 0.0
    rng = random.Random(seed)

    for _ in range(epochs):
        rng.shuffle(rows)
        for features, label in rows:
            normalized = normalize_features(features)
            label_value = max(0.0, min(1.0, float(label)))
            prediction = sigmoid(bias + sum(w * x for w, x in zip(weights, normalized)))
            error = prediction - label_value
            for index, feature in enumerate(normalized):
                weights[index] -= learning_rate * error * feature
            bias -= learning_rate * error

    return HighlightRanker(weights, bias)


def load_training_samples(path: str | Path) -> list[tuple[list[float], float]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    samples = data.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("Training JSON must contain a non-empty 'samples' list")

    parsed: list[tuple[list[float], float]] = []
    for index, sample in enumerate(samples):
        features = sample.get("features")
        label = sample.get("label")
        if not isinstance(features, list) or len(features) != 3:
            raise ValueError(f"Sample {index} must contain three features")
        if not isinstance(label, (int, float)):
            raise ValueError(f"Sample {index} must contain a numeric label")
        parsed.append(([float(value) for value in features], float(label)))
    return parsed
