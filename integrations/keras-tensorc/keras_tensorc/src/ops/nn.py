from keras.src.utils.argument_validation import standardize_tuple
from tensorc import Tensor

from keras_tensorc.src.ops.core import _tensor


def relu(x):
    return _tensor(x).relu()


def conv(inputs, kernel, strides=1, padding="valid", data_format=None, dilation_rate=1):
    inputs, kernel = _tensor(inputs), _tensor(kernel)
    if (
        data_format not in (None, "channels_last")
        or len(inputs.shape) != 4
        or len(kernel.shape) != 4
    ):
        raise NotImplementedError("TensorC Keras backend supports channels-last Conv2D only")
    if inputs.shape[-1] != kernel.shape[-2]:
        raise NotImplementedError("TensorC Keras backend does not support grouped Conv2D")
    if standardize_tuple(dilation_rate, 2, "dilation_rate") != (1, 1):
        raise NotImplementedError("TensorC Keras backend does not support dilated Conv2D")
    strides = standardize_tuple(strides, 2, "strides")
    inputs = inputs.permute((0, 3, 1, 2))
    kernel = kernel.permute((3, 2, 0, 1))
    symmetric_padding = [0, 0]
    if padding == "same":
        for index, (size, kernel_size, stride) in enumerate(
            zip(inputs.shape[2:], kernel.shape[2:], strides)
        ):
            output_size = (size + stride - 1) // stride
            total_padding = max(0, (output_size - 1) * stride + kernel_size - size)
            symmetric_padding[index], extra = divmod(total_padding, 2)
            if extra:
                # Keras puts odd padding on the bottom or right.
                axis = index + 2
                shape = list(inputs.shape)
                shape[axis] = 1
                inputs = inputs.concat(Tensor.zeros(shape), axis=axis)
    elif padding != "valid":
        raise ValueError("Conv2D padding must be 'valid' or 'same'")

    outputs = inputs.conv2d(kernel, stride=strides, padding=tuple(symmetric_padding))
    return outputs.permute((0, 2, 3, 1))


def max_pool(inputs, pool_size, strides=None, padding="valid", data_format=None):
    inputs = _tensor(inputs)
    if data_format not in (None, "channels_last") or len(inputs.shape) != 4:
        raise NotImplementedError(
            "TensorC Keras backend supports channels_last MaxPooling2D only"
        )
    if padding != "valid":
        raise NotImplementedError("TensorC MaxPooling2D supports only valid padding")
    pool_size = standardize_tuple(pool_size, 2, "pool_size")
    if strides is not None and standardize_tuple(strides, 2, "strides") != pool_size:
        raise NotImplementedError("MaxPooling2D requires strides equal to pool_size")

    # Native pooling needs whole windows. Keras valid pooling drops partial windows.
    for axis, window in enumerate(pool_size, start=1):
        size = inputs.shape[axis]
        if size < window:
            raise ValueError("MaxPooling2D pool_size exceeds a spatial dimension")
        cropped_size = size - size % window
        if cropped_size != size:
            inputs = inputs.slice_axis(axis, 0, cropped_size)

    outputs = inputs.permute((0, 3, 1, 2)).maxpool2d(*pool_size)
    return outputs.permute((0, 2, 3, 1))


def __getattr__(name):
    def unsupported(*args, **kwargs):
        raise NotImplementedError("TensorC Keras backend does not implement nn.%s" % name)

    return unsupported
