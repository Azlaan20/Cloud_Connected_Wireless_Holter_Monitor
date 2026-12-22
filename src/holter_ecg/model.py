"""The neural network, the comparison model and the balancing step."""

from dataclasses import dataclass

import keras
import numpy as np
from imblearn.over_sampling import SMOTE
from keras import layers, regularizers
from sklearn.ensemble import RandomForestClassifier

from .data import BEAT_LENGTH


@dataclass
class Scaler:
    """Mean and spread of the training data, applied unchanged to all other data."""

    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Scaler":
        scale = x.std(axis=0)
        return cls(x.mean(axis=0), np.where(scale > 0, scale, 1.0))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.scale


def balance(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """SMOTE. Only ever call this on training data."""
    neighbours = min(55, int(np.bincount(y).min()) - 1)
    return SMOTE(k_neighbors=neighbours, random_state=seed).fit_resample(x, y)


def build_network(n_inputs: int, filters: tuple[int, ...] = (16, 32, 32)) -> keras.Model:
    """Three small convolution blocks for the waveform, joined with the seven features."""
    inputs = keras.Input((n_inputs,))
    x = layers.Reshape((BEAT_LENGTH, 1))(inputs[:, :BEAT_LENGTH])
    for count, width in zip(filters, (7, 5, 3), strict=True):
        x = layers.Conv1D(count, width, padding="same", use_bias=False, kernel_regularizer=regularizers.l2(1e-3))(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling1D(2)(x)
    x = layers.SpatialDropout1D(0.2)(x)
    x = layers.Concatenate()([layers.Flatten()(x), inputs[:, BEAT_LENGTH:]])
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(1e-3))(x)
    x = layers.Dropout(0.4)(x)
    model = keras.Model(inputs, layers.Dense(1, activation="sigmoid")(x), name="ecg_heartbeat_network")
    model.compile(keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=["accuracy"])
    return model


def train_network(
    x: np.ndarray, y: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, seed: int, epochs: int, verbose: int = 0
) -> tuple[keras.Model, dict[str, list[float]]]:
    """Train until the validation loss stops falling, then keep the best weights."""
    keras.utils.set_random_seed(seed)
    model = build_network(x.shape[1])
    share = y_val.mean()
    weights = np.where(y_val == 1, 0.5 / share, 0.5 / (1 - share))  # both classes count the same
    history = model.fit(
        x,
        y,
        validation_data=(x_val, y_val, weights),
        epochs=epochs,
        batch_size=128,
        verbose=verbose,
        callbacks=[
            keras.callbacks.EarlyStopping("val_loss", patience=8, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=3),
        ],
    )
    return model, {k: [float(v) for v in values] for k, values in history.history.items()}


def train_forest(x: np.ndarray, y: np.ndarray, seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1).fit(x, y)
