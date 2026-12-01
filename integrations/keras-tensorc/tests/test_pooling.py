import os

os.environ["KERAS_BACKEND"] = "tensorc"
os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"

import keras
import numpy as np
import pytest
import tensorc


@pytest.mark.parametrize("use_layer", [True, False])
def test_max_pooling_drops_partial_windows_and_routes_gradients(use_layer):
    values = np.arange(35, dtype="float32").reshape(1, 5, 7)
    x = tensorc.Tensor(
        np.stack((values - 40, -values - 1), axis=-1), requires_grad=True
    )
    if use_layer:
        result = keras.layers.MaxPooling2D((2, 3))(x)
    else:
        result = keras.ops.max_pool(x, (2, 3))
    result.sum().backward()

    np.testing.assert_array_equal(
        keras.ops.convert_to_numpy(result),
        [[[[-31, -1], [-28, -4]], [[-17, -15], [-14, -18]]]],
    )
    expected_grad = np.zeros(x.shape, dtype="float32")
    expected_grad[0, (1, 1, 3, 3), (2, 5, 2, 5), 0] = 1
    expected_grad[0, (0, 0, 2, 2), (0, 3, 0, 3), 1] = 1
    np.testing.assert_array_equal(x.grad, expected_grad.ravel())


def test_max_pooling_routes_negative_infinity_gradient_within_its_window():
    values = np.array([2, 1, -np.inf, -np.inf], dtype="float32").reshape(1, 1, 4, 1)
    x = tensorc.Tensor(values, requires_grad=True)

    result = keras.layers.MaxPooling2D((1, 2))(x)
    result.sum().backward()

    np.testing.assert_array_equal(
        keras.ops.convert_to_numpy(result), [[[[2], [-np.inf]]]]
    )
    np.testing.assert_array_equal(x.grad, [1, 0, 1, 0])


@pytest.mark.parametrize(
    "options, message",
    [
        ({"data_format": "channels_first"}, "channels_last"),
        ({"padding": "same"}, "valid"),
        ({"strides": 1}, "strides"),
    ],
)
def test_max_pooling_rejects_unsupported_options(options, message):
    layer = keras.layers.MaxPooling2D(2, **options)
    with pytest.raises(NotImplementedError, match=message):
        layer(np.ones((1, 4, 4, 4), dtype="float32"))


def test_max_pooling_rejects_windows_larger_than_input():
    layer = keras.layers.MaxPooling2D((2, 3))
    with pytest.raises(ValueError, match="pool_size"):
        layer(np.ones((1, 1, 5, 1), dtype="float32"))


def test_max_pooling_fit_updates_preceding_convolution():
    x = np.arange(1, 5, dtype="float32").reshape(1, 2, 2, 1)
    y = np.full((1, 1, 1, 1), 8, dtype="float32")
    conv = keras.layers.Conv2D(1, 1, kernel_initializer="ones", use_bias=False)
    model = keras.Sequential(
        [keras.Input(shape=x.shape[1:]), conv, keras.layers.MaxPooling2D(2, strides=2)]
    )
    model.compile(optimizer=keras.optimizers.SGD(0.025), loss="mse")

    history = model.fit(x, y, epochs=2, batch_size=1, shuffle=False, verbose=0)

    np.testing.assert_allclose(history.history["loss"], [16, 0.64], rtol=1e-6)
    np.testing.assert_allclose(keras.ops.convert_to_numpy(conv.kernel), 1.96, rtol=1e-6)
