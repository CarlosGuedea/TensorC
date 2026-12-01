import numpy as np

from keras_tensorc.src.ops.core import _tensor


def add(x1, x2):
    return _tensor(x1).add(_tensor(x2))


def multiply(x1, x2):
    return _tensor(x1).mul(_tensor(x2))


def matmul(x1, x2):
    return _tensor(x1).matmul(_tensor(x2))


def reshape(x, newshape):
    # shortcut: Supports explicit dimensions until a caller needs shape inference.
    return _tensor(x).reshape(newshape)


def zeros(shape, dtype="float32"):
    return _tensor(np.zeros(shape, dtype=dtype))


def ones(shape, dtype="float32"):
    return _tensor(np.ones(shape, dtype=dtype))


def __getattr__(name):
    def unsupported(*args, **kwargs):
        raise NotImplementedError("TensorC Keras backend does not implement numpy.%s" % name)

    return unsupported
