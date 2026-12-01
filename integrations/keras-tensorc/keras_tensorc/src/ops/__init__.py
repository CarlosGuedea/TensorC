from keras_tensorc.src.ops import core
from keras_tensorc.src.ops import nn
from keras_tensorc.src.ops import numpy
from keras_tensorc.src.ops.core import cast
from keras_tensorc.src.ops.core import compute_output_spec
from keras_tensorc.src.ops.core import convert_to_numpy
from keras_tensorc.src.ops.core import convert_to_tensor
from keras_tensorc.src.ops.core import grad
from keras_tensorc.src.ops.core import is_tensor
from keras_tensorc.src.ops.core import shape
from keras_tensorc.src.ops.core import stop_gradient
from types import SimpleNamespace


def _unsupported(name):
    def call(*args, **kwargs):
        raise NotImplementedError("TensorC Keras backend does not implement ops.%s" % name)

    return call


class _MissingOps:
    def __init__(self, namespace):
        self.namespace = namespace

    def __getattr__(self, name):
        return _unsupported("%s.%s" % (self.namespace, name))


math = _MissingOps("math")
linalg = _MissingOps("linalg")
image = _MissingOps("image")

__all__ = [
    "cast", "compute_output_spec", "convert_to_numpy", "convert_to_tensor",
    "core", "grad", "image", "is_tensor", "linalg", "math", "nn",
    "numpy", "shape", "stop_gradient",
]


def __getattr__(name):
    if name in __all__:
        return globals()[name]
    return _unsupported(name)
