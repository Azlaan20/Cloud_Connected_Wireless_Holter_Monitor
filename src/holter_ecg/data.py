"""Load and check the heartbeat files."""

from pathlib import Path

import numpy as np
import pandas as pd

BEAT_LENGTH = 187
SAMPLING_RATE = 125.0
FILES = {"ptbdb_normal.csv": 0, "ptbdb_abnormal.csv": 1}


def load_beats(folder: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the heartbeats (one per row) and their labels, without duplicates."""
    signals, labels = [], []
    for name, expected in FILES.items():
        path = Path(folder) / name
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. See the section 'Data' in the README.")
        table = pd.read_csv(path, header=None).to_numpy(dtype=float)
        if table.shape[1] != BEAT_LENGTH + 1:
            raise ValueError(f"{name}: expected {BEAT_LENGTH + 1} columns, found {table.shape[1]}")
        if not np.isfinite(table).all():
            raise ValueError(f"{name} contains missing or infinite values")
        if not (table[:, -1] == expected).all():
            raise ValueError(f"{name}: the last column should only contain the label {expected}")
        signals.append(table[:, :-1])
        labels.append(table[:, -1].astype(int))
    beats, y = np.vstack(signals), np.concatenate(labels)

    unique, first, inverse = np.unique(beats, axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    lowest = np.full(len(unique), 2)
    highest = np.full(len(unique), -1)
    np.minimum.at(lowest, inverse, y)
    np.maximum.at(highest, inverse, y)
    keep = np.sort(first[lowest == highest])  # a beat with both labels is dropped
    return beats[keep], y[keep]
