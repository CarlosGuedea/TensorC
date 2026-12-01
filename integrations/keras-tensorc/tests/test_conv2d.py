import os

os.environ["KERAS_BACKEND"] = "tensorc"
os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"

import keras
import numpy as np
import tensorc


def test_conv2d_channels_last_with_bias_and_strides():
    x = np.arange(24, dtype="float32").reshape(1, 3, 4, 2)
    kernel = np.zeros((2, 2, 2, 2), dtype="float32")
    kernel[0, 0, 0, 0] = 1
    kernel[1, 1, 1, 0] = 2
    kernel[0, 1, 1, 1] = -1
    kernel[1, 0, 0, 1] = 3
    layer = keras.layers.Conv2D(
        2,
        (2, 2),
        strides=(1, 2),
        data_format="channels_last",
    )

    layer.build(x.shape)
    layer.set_weights([kernel, np.array([1, -2], dtype="float32")])

    result = keras.ops.convert_to_numpy(layer(x))

    assert result.shape == (1, 2, 2, 2)
    np.testing.assert_array_equal(
        result, [[[[23, 19], [35, 27]], [[47, 35], [59, 43]]]]
    )


def test_conv2d_same_padding_preserves_input_gradients():
    x = tensorc.Tensor(
        np.arange(1, 10, dtype="float32").reshape(1, 3, 3, 1),
        requires_grad=True,
    )
    layer = keras.layers.Conv2D(
        1, 4, strides=2, padding="same", use_bias=False, kernel_initializer="ones"
    )

    result = layer(x)
    result.sum().backward()

    assert result.shape == (1, 2, 2, 1)
    np.testing.assert_array_equal(
        keras.ops.convert_to_numpy(result)[0, :, :, 0], [[45, 33], [39, 28]]
    )
    np.testing.assert_array_equal(x.grad, [1, 2, 2, 2, 4, 4, 2, 4, 4])


def test_conv2d_fit_updates_kernel_and_bias():
    x = np.ones((2, 2, 2, 1), dtype="float32")
    layer = keras.layers.Conv2D(1, 1, kernel_initializer="zeros")
    model = keras.Sequential([keras.Input(shape=x.shape[1:]), layer])
    model.compile(optimizer=keras.optimizers.SGD(0.1), loss="mse")

    history = model.fit(x, 3 * x, epochs=2, batch_size=2, shuffle=False, verbose=0)

    np.testing.assert_allclose(history.history["loss"], [9, 3.24], rtol=1e-6)
    np.testing.assert_allclose(keras.ops.convert_to_numpy(layer.kernel), 0.96, rtol=1e-6)
    np.testing.assert_allclose(keras.ops.convert_to_numpy(layer.bias), 0.96, rtol=1e-6)
