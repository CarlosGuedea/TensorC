import math
import os

import numpy as np
import pytest
import tensorc

os.environ["KERAS_BACKEND"] = "tensorc"
os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"


@pytest.mark.parametrize("epsilon_hat", [None, 1e-7])
def test_native_adam_epsilon(epsilon_hat):
    weight = tensorc.Tensor([0.0], requires_grad=True)
    optimizer = tensorc.Adam([weight], 0.001, epsilon_hat=epsilon_hat)
    expected = momentum = velocity = 0.0

    for step, gradient in enumerate([1e-6, -3e-6, 2e-6], start=1):
        weight.mul(tensorc.Tensor([gradient])).sum().backward()
        assert optimizer.step() == 1
        weight.zero_grad()

        momentum = 0.9 * momentum + 0.1 * gradient
        velocity = 0.999 * velocity + 0.001 * gradient**2
        if epsilon_hat is None:
            expected -= 0.001 * momentum / (1 - 0.9**step) / (
                math.sqrt(velocity / (1 - 0.999**step)) + 1e-8
            )
        else:
            alpha = 0.001 * math.sqrt(1 - 0.999**step) / (1 - 0.9**step)
            expected -= alpha * momentum / (math.sqrt(velocity) + epsilon_hat)
        assert weight.data[0] == pytest.approx(expected, abs=3e-8)


def test_native_adam_large_epsilon_hat_preserves_nonzero_update():
    epsilon_hat = 1e38
    gradient = 1e10
    weight = tensorc.Tensor([0.0], requires_grad=True)
    optimizer = tensorc.Adam([weight], 1.0, epsilon_hat=epsilon_hat)
    weight.mul(tensorc.Tensor([gradient])).sum().backward()
    assert optimizer.step() == 1

    scaled_gradient = math.sqrt(1 - 0.999) * gradient
    expected = -scaled_gradient / (scaled_gradient + epsilon_hat)
    assert weight.data[0] == pytest.approx(expected, rel=3e-5, abs=0.0)


def test_keras_adam_updates_dense_weights_across_fit_calls():
    import keras

    x = np.linspace(-1, 1, 16, dtype="float32").reshape(-1, 1)
    y = 2 * x + 0.5

    def compiled_model():
        model = keras.Sequential([
            keras.Input(shape=(1,)),
            keras.layers.Dense(1, kernel_initializer="zeros"),
        ])
        model.compile(optimizer=keras.optimizers.Adam(0.05), loss="mse")
        return model

    model = compiled_model()
    continuous = compiled_model()
    initial = model.get_weights()
    first = model.fit(x, y, epochs=3, batch_size=8, shuffle=False, verbose=0)
    second = model.fit(x, y, epochs=7, batch_size=8, shuffle=False, verbose=0)
    continuous.fit(x, y, epochs=10, batch_size=8, shuffle=False, verbose=0)

    assert second.history["loss"][-1] < first.history["loss"][0]
    assert int(model.optimizer.iterations.numpy()) == 20
    for before, after, expected in zip(
        initial, model.get_weights(), continuous.get_weights()
    ):
        assert not np.array_equal(before, after)
        np.testing.assert_allclose(after, expected, rtol=1e-6)


@pytest.mark.parametrize(
    "config",
    [
        {"beta_1": 0.8},
        {"epsilon": 1e-8},
        {"amsgrad": True},
        {"clipnorm": 1.0},
        {"learning_rate": lambda: 0.05},
    ],
)
def test_keras_adam_rejects_unsupported_options(config):
    import keras

    x = np.ones((2, 1), dtype="float32")
    model = keras.Sequential([keras.layers.Dense(1)])
    model.compile(optimizer=keras.optimizers.Adam(**config), loss="mse")

    with pytest.raises(NotImplementedError, match="Adam"):
        model.fit(x, x, verbose=0)
