"""Filter each heartbeat and describe it with seven numbers."""

import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from scipy.stats import kurtosis, skew

from .data import BEAT_LENGTH, SAMPLING_RATE

FEATURE_NAMES = [
    "spectral_sum",
    "spectral_max",
    "spectral_max_freq",
    "spectral_mean",
    "spectral_std",
    "skewness",
    "kurtosis",
]


def lowpass(beats: np.ndarray, cutoff: float = 50.0, order: int = 5) -> np.ndarray:
    """Butterworth low-pass along each heartbeat, without phase shift."""
    sos = butter(order, cutoff, btype="low", fs=SAMPLING_RATE, output="sos")
    return sosfiltfilt(sos, beats, axis=1)


def beat_features(beats: np.ndarray) -> np.ndarray:
    """Spectral and statistical features, one row per heartbeat."""
    _, power = welch(beats, fs=SAMPLING_RATE, nperseg=beats.shape[1], axis=1)
    columns = [
        power.sum(axis=1),
        power.max(axis=1),
        power.argmax(axis=1),
        power.mean(axis=1),
        power.std(axis=1),
        skew(beats, axis=1),
        kurtosis(beats, axis=1),
    ]
    return np.nan_to_num(np.column_stack(columns))


def build_inputs(beats: np.ndarray) -> np.ndarray:
    """Network input: the filtered heartbeat followed by its features."""
    beats = np.atleast_2d(np.asarray(beats, dtype=float))
    if beats.shape[1] != BEAT_LENGTH:
        raise ValueError(f"expected {BEAT_LENGTH} samples per heartbeat, found {beats.shape[1]}")
    if not np.isfinite(beats).all():
        raise ValueError("the heartbeats contain missing or infinite values")
    filtered = lowpass(beats)
    return np.hstack([filtered, beat_features(filtered)])
