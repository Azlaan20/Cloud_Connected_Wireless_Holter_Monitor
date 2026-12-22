import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import pytest

from holter_ecg.data import BEAT_LENGTH


def make_beats(count: int, abnormal: bool, seed: int) -> np.ndarray:
    """Synthetic heartbeats: a sharp peak and a wave, wider and lower when abnormal."""
    rng = np.random.default_rng(seed)
    t = np.arange(BEAT_LENGTH)
    centre = rng.normal(70 if abnormal else 45, 4, (count, 1))
    width = rng.normal(14 if abnormal else 7, 1, (count, 1))
    beats = np.exp(-t / 3)[None] + 0.5 * np.exp(-(((t - centre) / width) ** 2))
    return np.clip(beats + rng.normal(0, 0.01, beats.shape), 0, None)


@pytest.fixture(scope="session")
def dataset() -> tuple[np.ndarray, np.ndarray]:
    normal, abnormal = make_beats(150, False, 1), make_beats(350, True, 2)
    return np.vstack([normal, abnormal]), np.repeat([0, 1], [150, 350])


@pytest.fixture
def data_folder(tmp_path, dataset):
    beats, y = dataset
    for name, label in (("ptbdb_normal.csv", 0), ("ptbdb_abnormal.csv", 1)):
        rows = beats[y == label]
        rows = np.vstack([rows, rows[:3]])  # three duplicates
        np.savetxt(tmp_path / name, np.column_stack([rows, np.full(len(rows), label)]), delimiter=",")
    return tmp_path
