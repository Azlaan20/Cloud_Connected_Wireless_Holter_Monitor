import json

import numpy as np
import pytest

from holter_ecg import cli, experiment
from holter_ecg.features import build_inputs
from holter_ecg.metrics import group_interval, scores
from holter_ecg.model import Scaler, balance, build_network
from holter_ecg.split import group_similar_beats, grouped_split


def test_near_copies_land_on_the_same_side(dataset):
    beats, y = dataset
    copies = beats + np.random.default_rng(0).normal(0, 1e-4, beats.shape)
    groups = group_similar_beats(np.vstack([beats, copies]), 60)
    assert (groups[:500] == groups[500:]).all()
    train, test = grouped_split(np.tile(y, 2), groups, 4, 1)
    assert not set(groups[train]) & set(groups[test])
    assert len(train) + len(test) == 1000
    assert abs(np.tile(y, 2)[test].mean() - 0.7) < 0.1


def test_smote_balances_and_keeps_the_real_beats(dataset):
    x, y = build_inputs(dataset[0]), dataset[1]
    x_new, y_new = balance(x, y, 0)
    assert np.bincount(y_new).tolist() == [350, 350]
    np.testing.assert_array_equal(x_new[:500], x)


def test_scaler_uses_only_the_data_it_was_fitted_on():
    scaler = Scaler.fit(np.array([[0.0, 5.0], [2.0, 5.0]]))
    np.testing.assert_allclose(scaler.transform(np.array([[3.0, 6.0]])), [[2.0, 1.0]])


def test_network_is_small():
    assert build_network(194).count_params() < 40_000


def test_scores():
    result = scores(np.array([1, 1, 1, 0, 0]), np.array([0.9, 0.8, 0.2, 0.1, 0.7]))
    assert result["sensitivity"] == pytest.approx(2 / 3)
    assert result["specificity"] == pytest.approx(1 / 2)
    assert result["missed_abnormal"] == 1 and result["false_alarm"] == 1


def test_interval_contains_the_score():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    probability = np.where(rng.random(400) < 0.9, y, 1 - y).astype(float)
    low, high = group_interval(y, probability, np.arange(400) // 4, 0, rounds=200)
    assert low < scores(y, probability)["balanced_accuracy"] < high


def test_random_labels_give_chance_level(dataset):
    """If any information leaked from the test side, this score would rise above chance."""
    x = build_inputs(dataset[0])
    y = np.random.default_rng(3).permutation(dataset[1])
    run = experiment.run_split(x, y, np.arange(500), experiment.Settings(epochs=3))
    for name in ("neural_network", "random_forest"):
        assert 0.3 < run.results[name]["test"]["auc"] < 0.7


def test_command_line_trains_saves_and_predicts(data_folder, tmp_path, capsys, dataset):
    out, model = tmp_path / "out", tmp_path / "model"
    cli.main(["train", "--data", str(data_folder), "--results", str(out), "--model", str(model), "--epochs", "15"])
    results = json.loads((out / "results.json").read_text())
    assert results["strict_split"]["neural_network"]["test"]["auc"] > 0.9
    assert (out / "confusion_matrix.png").exists() and (out / "learning_curve.png").exists()

    np.savetxt(tmp_path / "new.csv", dataset[0][[0, 499]], delimiter=",")
    capsys.readouterr()
    cli.main(["predict", str(tmp_path / "new.csv"), "--model", str(model)])
    assert [line.split()[1] for line in capsys.readouterr().out.splitlines()] == ["normal", "abnormal"]
