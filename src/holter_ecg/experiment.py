"""Train both models and test them on heartbeats they have never seen."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import keras
import numpy as np

from .features import build_inputs
from .metrics import group_interval, scores
from .model import Scaler, balance, train_forest, train_network
from .split import group_similar_beats, grouped_split


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    n_groups: int = 400
    n_groups_hard: int = 50  # coarser groups, so the test beats differ more from the training beats
    test_parts: int = 4  # one quarter of the data is the test set
    validation_parts: int = 8  # one eighth of the rest decides when training stops
    epochs: int = 60


@dataclass
class Run:
    network: keras.Model
    scaler: Scaler
    history: dict[str, list[float]]
    results: dict[str, Any]
    y_test: np.ndarray
    probability: np.ndarray


def run_split(x: np.ndarray, y: np.ndarray, groups: np.ndarray, settings: Settings, verbose: int = 0) -> Run:
    """Split by group, train on one side, score the other side."""
    train_all, test = grouped_split(y, groups, settings.test_parts, settings.seed)
    inner, stop = grouped_split(y[train_all], groups[train_all], settings.validation_parts, settings.seed)
    train, validation = train_all[inner], train_all[stop]

    scaler = Scaler.fit(x[train])
    x_train, x_val, x_test = (scaler.transform(x[rows]) for rows in (train, validation, test))
    x_balanced, y_balanced = balance(x_train, y[train], settings.seed)

    network, history = train_network(
        x_balanced, y_balanced, x_val, y[validation], settings.seed, settings.epochs, verbose
    )
    forest = train_forest(x_balanced, y_balanced, settings.seed)

    results: dict[str, Any] = {
        "beats": {"train": len(train), "validation": len(validation), "test": len(test)},
        "always_abnormal_accuracy": float(y[test].mean()),
        "network_weights": int(network.count_params()),
        "epochs_trained": len(history["loss"]),
    }
    probability = np.empty(0)
    for name in ("random_forest", "neural_network"):
        if name == "neural_network":
            on_train, probability = (network.predict(v, batch_size=512, verbose=0)[:, 0] for v in (x_train, x_test))
        else:
            on_train, probability = (forest.predict_proba(v)[:, 1] for v in (x_train, x_test))
        test_scores = scores(y[test], probability)
        results[name] = {
            "train": scores(y[train], on_train),
            "test": test_scores,
            "test_interval_95": group_interval(y[test], probability, groups[test], settings.seed),
        }
    return Run(network, scaler, history, results, y[test], probability)


def run_all(beats: np.ndarray, y: np.ndarray, settings: Settings, verbose: int = 0) -> tuple[Run, dict[str, Any]]:
    """Three tests, from easy to hard. The model of the strict test is the one that is kept."""
    x = build_inputs(beats)
    random = run_split(x, y, np.arange(len(y)), settings, verbose)
    strict = run_split(x, y, group_similar_beats(beats, settings.n_groups), settings, verbose)
    hard = run_split(x, y, group_similar_beats(beats, settings.n_groups_hard), settings, verbose)
    return strict, {"random_split": random.results, "strict_split": strict.results, "hard_split": hard.results}


def save_model(run: Run, folder: str | Path) -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    run.network.save(folder / "network.keras")
    np.savez(folder / "scaler.npz", mean=run.scaler.mean, scale=run.scaler.scale)


def predict(beats: np.ndarray, folder: str | Path) -> np.ndarray:
    """Probability that each raw heartbeat (187 samples) is abnormal."""
    folder = Path(folder)
    network = keras.models.load_model(folder / "network.keras")
    with np.load(folder / "scaler.npz") as stored:
        scaler = Scaler(stored["mean"], stored["scale"])
    return network.predict(scaler.transform(build_inputs(beats)), batch_size=512, verbose=0)[:, 0]


def write_json(results: dict[str, Any], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
