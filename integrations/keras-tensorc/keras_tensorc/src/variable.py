import numpy as np

import tensorc
from keras.src.backend.common import KerasVariable

from keras_tensorc.src.ops.core import _tensor
from keras_tensorc.src.ops.core import convert_to_numpy


class Variable(KerasVariable):
    def _initialize(self, value):
        if self.dtype != "float32":
            if self.trainable:
                raise NotImplementedError(
                    "trainable TensorC Keras variables must use float32"
                )
            self._value = np.asarray(convert_to_numpy(value), dtype=self.dtype)
            return
        self._value = _tensor(
            convert_to_numpy(value), requires_grad=self.trainable
        )

    def _direct_assign(self, value):
        if not isinstance(self._value, tensorc.Tensor):
            self._value[...] = convert_to_numpy(value)
            return
        self._value.copy_(_tensor(value))

    def _convert_to_tensor(self, value, dtype=None):
        if dtype not in (None, "float32", np.float32):
            if self.trainable:
                raise NotImplementedError(
                    "trainable TensorC Keras variables must use float32"
                )
            return np.asarray(convert_to_numpy(value), dtype=dtype)
        return _tensor(value)

    def __array__(self, dtype=None, *, copy=None):
        value = convert_to_numpy(self.value)
        if copy is None:
            return np.asarray(value, dtype=dtype)
        return np.array(value, dtype=dtype, copy=copy)
