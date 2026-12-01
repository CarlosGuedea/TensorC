from keras_tensorc.src.ops.core import _tensor


def relu(x):
    return _tensor(x).relu()


def __getattr__(name):
    def unsupported(*args, **kwargs):
        raise NotImplementedError("TensorC Keras backend does not implement nn.%s" % name)

    return unsupported
