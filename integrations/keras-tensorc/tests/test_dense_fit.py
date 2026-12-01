import os
import tempfile

os.environ["KERAS_BACKEND"] = "tensorc"
os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"

import keras
import numpy as np


def test_keras_dense_trains_on_tensorc():
    x = np.linspace(-1, 1, 16, dtype="float32").reshape(-1, 1)
    y = 2 * x + 0.5
    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(0.05), loss="mse")

    history = model.fit(x, y, epochs=30, batch_size=16, shuffle=False, verbose=0)

    assert history.history["loss"][-1] < history.history["loss"][0]


def test_fit_runs_callbacks_and_honors_stop_training():
    x = np.linspace(-1, 1, 16, dtype="float32").reshape(-1, 1)
    y = 2 * x + 0.5

    class StopAfterFirstEpoch(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.events = []

        def on_train_begin(self, logs=None):
            self.events.append("train_begin")

        def on_epoch_end(self, epoch, logs=None):
            self.events.append(("epoch_end", epoch, "loss" in logs))
            self.model.stop_training = True

        def on_train_end(self, logs=None):
            self.events.append("train_end")

    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(0.05), loss="mse")
    callback = StopAfterFirstEpoch()

    history = model.fit(x, y, epochs=5, batch_size=8, verbose=0, callbacks=[callback])

    assert callback.events == ["train_begin", ("epoch_end", 0, True), "train_end"]
    assert history.epoch == [0]


def test_fit_reports_mae_metric():
    x = np.linspace(-1, 1, 16, dtype="float32").reshape(-1, 1)
    y = 2 * x + 0.5
    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(0.05), loss="mse", metrics=["mae"])

    history = model.fit(x, y, epochs=2, batch_size=16, shuffle=False, verbose=0)

    assert "mae" in history.history
    assert len(history.history["mae"]) == 2
    assert np.isfinite(history.history["mae"]).all()


def test_keras_archive_round_trip():
    x = np.linspace(-1, 1, 16, dtype="float32").reshape(-1, 1)
    y = 2 * x + 0.5
    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(0.05), loss="mse")
    model.fit(x, y, epochs=2, batch_size=16, shuffle=False, verbose=0)
    expected = model.predict(x, verbose=0)

    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "model.keras")
        model.save(path)
        restored = keras.models.load_model(path)

    np.testing.assert_allclose(restored.predict(x, verbose=0), expected)


def test_fit_reports_validation_loss():
    x = np.linspace(-1, 1, 20, dtype="float32").reshape(-1, 1)
    y = 2 * x + 0.5
    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(0.05), loss="mse")

    history = model.fit(
        x, y, epochs=2, batch_size=8, validation_split=0.2, shuffle=False, verbose=0
    )

    assert "val_loss" in history.history
    assert len(history.history["val_loss"]) == 2
    assert np.isfinite(history.history["val_loss"]).all()


def test_fit_accepts_validation_pair_and_frequency():
    x = np.linspace(-1, 1, 20, dtype="float32").reshape(-1, 1)
    y = 2 * x + 0.5
    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.SGD(0.05), loss="mse")

    history = model.fit(
        x[:16], y[:16], epochs=2, batch_size=8,
        validation_data=(x[16:], y[16:]), validation_freq=2, verbose=0
    )

    assert len(history.history["val_loss"]) == 1
    assert np.isfinite(history.history["val_loss"][0])


if __name__ == "__main__":
    test_keras_dense_trains_on_tensorc()
    test_fit_runs_callbacks_and_honors_stop_training()
    test_fit_reports_mae_metric()
    test_keras_archive_round_trip()
    test_fit_reports_validation_loss()
    test_fit_accepts_validation_pair_and_frequency()
