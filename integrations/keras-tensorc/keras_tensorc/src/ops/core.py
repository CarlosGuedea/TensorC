import numpy as np

import tensorc
from keras.src.backend.common.keras_tensor import KerasTensor


def _tensor(value, requires_grad=False):
    if isinstance(value, tensorc.Tensor):
        return value
    if hasattr(value, "value") and isinstance(value.value, tensorc.Tensor):
        return value.value
    array = np.ascontiguousarray(value, dtype=np.float32)
    return tensorc.Tensor(array, requires_grad=requires_grad)


def convert_to_tensor(x, dtype=None, sparse=None, ragged=None):
    del sparse, ragged
    if dtype not in (None, "float32", np.float32):
        raise NotImplementedError("TensorC Keras prototype supports float32 only")
    return _tensor(x)


def convert_to_numpy(x):
    if hasattr(x, "value") and isinstance(x.value, tensorc.Tensor):
        x = x.value
    if isinstance(x, tensorc.Tensor):
        return np.asarray(x.data, dtype=np.float32).reshape(x.shape)
    return np.asarray(x)


def is_tensor(x):
    return isinstance(x, tensorc.Tensor) or (
        hasattr(x, "value") and isinstance(x.value, tensorc.Tensor)
    )


def shape(x):
    return tuple(x.shape) if is_tensor(x) else np.shape(x)


def cast(x, dtype):
    if dtype not in ("float32", np.float32):
        raise NotImplementedError("TensorC Keras prototype supports float32 only")
    return _tensor(x)


def stop_gradient(x):
    return convert_to_tensor(convert_to_numpy(x))


def compute_output_spec(fn, *args, **kwargs):
    shapes = [getattr(arg, "shape", None) for arg in args]
    shapes = [shape if shape is not None else np.shape(arg)
              for arg, shape in zip(args, shapes)]
    if hasattr(fn, "compute_output_shape") and shapes:
        return KerasTensor(fn.compute_output_shape(shapes[0]), dtype="float32")
    raise NotImplementedError("symbolic output inference is not implemented")


def grad(fn, argnums=0):
    def gradient(*args, **kwargs):
        indexes = (argnums,) if isinstance(argnums, int) else tuple(argnums)
        mutable = list(args)
        watched = []
        for index in indexes:
            watched.append(_tensor(args[index], requires_grad=True))
            mutable[index] = watched[-1]
        output = _tensor(fn(*mutable, **kwargs))
        if np.prod(output.shape, dtype=np.int64) != 1:
            raise NotImplementedError("TensorC grad currently requires scalar output")
        output.backward()
        gradients = [
            tensorc.Tensor(
                np.asarray(value.grad or np.zeros(value.shape), dtype=np.float32)
                .reshape(value.shape)
            )
            for value in watched
        ]
        return gradients[0] if isinstance(argnums, int) else tuple(gradients)

    return gradient


def device_scope(device_name):
    if not str(device_name).startswith("cpu"):
        raise NotImplementedError("TensorC Keras prototype supports CPU only")
    from contextlib import nullcontext

    return nullcontext()


def __getattr__(name):
    def unsupported(*args, **kwargs):
        raise NotImplementedError("TensorC Keras backend does not implement core.%s" % name)

    return unsupported
