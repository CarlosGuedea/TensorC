import numpy as np
from keras.src.random.seed_generator import SeedGenerator

from keras_tensorc.src.ops.core import _tensor
from keras_tensorc.src.ops.core import convert_to_numpy


def seed_dtype():
    return "float32"


def make_default_seed():
    return int(np.random.randint(1, 1_000_000_000))


def uniform(shape, minval=0.0, maxval=1.0, dtype="float32", seed=None):
    if dtype not in ("float32", np.float32):
        raise NotImplementedError("TensorC Keras prototype supports float32 only")
    if hasattr(seed, "shape"):
        seed = int(np.asarray(convert_to_numpy(seed), dtype=np.float32).sum())
    return _tensor(
        np.random.default_rng(seed).uniform(minval, maxval, size=shape).astype(
            np.float32
        )
    )


def normal(shape, mean=0.0, stddev=1.0, dtype="float32", seed=None):
    if dtype not in ("float32", np.float32):
        raise NotImplementedError("TensorC Keras prototype supports float32 only")
    if hasattr(seed, "shape"):
        seed = int(np.asarray(convert_to_numpy(seed), dtype=np.float32).sum())
    return _tensor(
        np.random.default_rng(seed).normal(mean, stddev, size=shape).astype(
            np.float32
        )
    )


def __getattr__(name):
    def unsupported(*args, **kwargs):
        raise NotImplementedError("TensorC Keras backend does not implement random.%s" % name)

    return unsupported
