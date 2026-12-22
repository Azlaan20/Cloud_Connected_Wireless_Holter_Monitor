"""Split the data so that lookalike heartbeats never sit on both sides.

The files hold no patient numbers. Heartbeats of one patient look alike, so a plain random split
puts near copies of training beats into the test set. Here, similar heartbeats are first grouped
(without looking at the labels), and whole groups go to one side of the split. This is a
stand-in for a split by patient, not a replacement.
"""

import fastcluster
import numpy as np
from scipy.cluster.hierarchy import fcluster
from sklearn.model_selection import StratifiedGroupKFold


def group_similar_beats(beats: np.ndarray, n_groups: int = 400) -> np.ndarray:
    """Ward clustering of the raw heartbeats. Returns one group number per heartbeat."""
    return fcluster(fastcluster.linkage_vector(beats, method="ward"), n_groups, criterion="maxclust")


def grouped_split(y: np.ndarray, groups: np.ndarray, parts: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hold out about 1/parts of the data. Class shares stay similar, groups stay whole."""
    folds = StratifiedGroupKFold(parts, shuffle=True, random_state=seed)
    return next(folds.split(np.zeros(len(y)), y, groups))
