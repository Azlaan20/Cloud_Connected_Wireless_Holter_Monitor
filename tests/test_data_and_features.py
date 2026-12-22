import numpy as np
import pytest

from holter_ecg.data import BEAT_LENGTH, load_beats
from holter_ecg.features import FEATURE_NAMES, beat_features, build_inputs, lowpass


def test_duplicates_go_and_the_label_is_not_an_input(data_folder):
    beats, y = load_beats(data_folder)
    assert beats.shape == (500, BEAT_LENGTH)
    assert np.bincount(y).tolist() == [150, 350]
    assert build_inputs(beats).shape == (500, BEAT_LENGTH + len(FEATURE_NAMES))


def test_a_beat_with_both_labels_is_dropped(data_folder):
    path = data_folder / "ptbdb_abnormal.csv"
    table = np.loadtxt(path, delimiter=",")
    normal = np.loadtxt(data_folder / "ptbdb_normal.csv", delimiter=",")
    table[10, :-1] = normal[10, :-1]
    np.savetxt(path, table, delimiter=",")
    beats, y = load_beats(data_folder)
    assert np.bincount(y).tolist() == [149, 349]


def test_bad_files_are_refused(data_folder, tmp_path_factory):
    with pytest.raises(FileNotFoundError):
        load_beats(tmp_path_factory.mktemp("empty"))
    path = data_folder / "ptbdb_normal.csv"
    table = np.loadtxt(path, delimiter=",")
    table[0, -1] = 1
    np.savetxt(path, table, delimiter=",")
    with pytest.raises(ValueError, match="last column"):
        load_beats(data_folder)
    table[0, -1] = np.nan
    np.savetxt(path, table, delimiter=",")
    with pytest.raises(ValueError, match="missing"):
        load_beats(data_folder)
    np.savetxt(path, table[:, 1:], delimiter=",")
    with pytest.raises(ValueError, match="columns"):
        load_beats(data_folder)


def test_each_beat_is_processed_on_its_own(dataset):
    beats, _ = dataset
    together = build_inputs(beats[:20])
    alone = np.vstack([build_inputs(beat) for beat in beats[:20]])
    np.testing.assert_allclose(together, alone, atol=1e-12)


def test_the_filter_keeps_slow_and_removes_fast_parts():
    t = np.arange(BEAT_LENGTH) / 125.0
    slow, fast = np.sin(2 * np.pi * 10 * t), np.sin(2 * np.pi * 60 * t)
    middle = slice(40, -40)
    np.testing.assert_allclose(lowpass(slow[None])[0][middle], slow[middle], atol=0.01)
    assert np.abs(lowpass(fast[None])[0][middle]).max() < 0.05


def test_features_are_finite_for_a_flat_line_and_differ_between_beats(dataset):
    assert np.isfinite(beat_features(np.zeros((1, BEAT_LENGTH)))).all()
    assert (beat_features(dataset[0][:50]).std(axis=0)[[0, 1, 3, 4, 5, 6]] > 0).all()


def test_wrong_input_is_refused():
    with pytest.raises(ValueError, match="187"):
        build_inputs(np.zeros((1, 188)))
    with pytest.raises(ValueError, match="missing"):
        build_inputs(np.full((1, BEAT_LENGTH), np.nan))
