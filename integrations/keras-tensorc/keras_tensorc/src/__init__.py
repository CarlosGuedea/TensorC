from keras.src.backend.common.name_scope import name_scope

from keras_tensorc.src import ops
from keras_tensorc.src import random
from keras_tensorc.src.ops.core import cast
from keras_tensorc.src.ops.core import compute_output_spec
from keras_tensorc.src.ops.core import convert_to_numpy
from keras_tensorc.src.ops.core import convert_to_tensor
from keras_tensorc.src.ops.core import device_scope
from keras_tensorc.src.ops.core import is_tensor
from keras_tensorc.src.ops.core import shape
from keras_tensorc.src.variable import Variable

SUPPORTS_COMPLEX_DTYPES = False
SUPPORTS_GRADIENT = True
SUPPORTS_RAGGED_TENSORS = False
SUPPORTS_SPARSE_TENSORS = False
IS_THREAD_SAFE = False
distribution_lib = None

__all__ = [
    "IS_THREAD_SAFE",
    "SUPPORTS_COMPLEX_DTYPES",
    "SUPPORTS_GRADIENT",
    "SUPPORTS_RAGGED_TENSORS",
    "SUPPORTS_SPARSE_TENSORS",
    "Variable",
    "compute_output_spec",
    "convert_to_numpy",
    "convert_to_tensor",
    "cast",
    "device_scope",
    "distribution_lib",
    "is_tensor",
    "name_scope",
    "ops",
    "random",
    "shape",
]
