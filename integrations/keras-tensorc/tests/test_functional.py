import os

os.environ["KERAS_BACKEND"] = "tensorc"
os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"

import keras
import numpy as np


def test_functional_dense_predicts_and_trains():
    inputs = keras.Input(shape=(1,), dtype="float32")
    outputs = keras.layers.Dense(1, kernel_initializer="ones")(inputs)
    model = keras.Model(inputs, outputs)
    x = np.array([[-1], [0], [1]], dtype="float32")
    y = 2 * x + 1

    assert keras.backend.backend() == "tensorc"
    assert model.output_shape == (None, 1)
    np.testing.assert_allclose(keras.ops.convert_to_numpy(model(x)), x)
    np.testing.assert_allclose(model.predict(x, batch_size=2, verbose=0), x)
    model.compile(optimizer=keras.optimizers.SGD(0.1), loss="mse")
    initial_kernel, initial_bias = model.get_weights()
    history = model.fit(x, y, epochs=2, batch_size=3, shuffle=False, verbose=0)

    kernel, bias = model.get_weights()
    assert not np.array_equal(kernel, initial_kernel)
    assert not np.array_equal(bias, initial_bias)
    assert history.history["loss"][1] < history.history["loss"][0]
    assert np.mean((model.predict(x, verbose=0) - y) ** 2) < history.history["loss"][1]
