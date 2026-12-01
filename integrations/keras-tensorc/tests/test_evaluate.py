import os

os.environ["KERAS_BACKEND"] = "tensorc"
os.environ["KERAS_ALLOW_UNOFFICIAL_BACKEND"] = "1"

import keras
import numpy as np
import pytest


@pytest.fixture
def evaluation_data():
    x = np.array([[1], [2], [9]], dtype=np.float32)
    y = np.zeros_like(x)
    return x, y


def make_model(**compile_options):
    model = keras.Sequential([
        keras.Input((1,)),
        keras.layers.Dense(1, kernel_initializer="ones", use_bias=False),
    ])
    options = {"optimizer": "sgd", "loss": "mse", **compile_options}
    model.compile(**options)
    return model


@pytest.mark.parametrize("metric", ["mae", "mean_absolute_error"])
@pytest.mark.parametrize("batch_size", [2, np.uint64(2)])
def test_evaluate_returns_list_and_dict_for_uneven_batches(
    evaluation_data, metric, batch_size
):
    x, y = evaluation_data
    model = make_model(metrics=[metric])

    result = model.evaluate(x, y, batch_size=batch_size, verbose=0)
    assert result == pytest.approx([86 / 3, 4])
    result = model.evaluate(x, y, batch_size=batch_size, return_dict=True, verbose=0)
    assert result == pytest.approx({"loss": 86 / 3, metric: 4})


def test_evaluate_returns_scalar_for_loss_only(evaluation_data):
    x, y = evaluation_data
    model = make_model()

    assert model.evaluate(x, y, verbose=0) == pytest.approx(86 / 3)
    assert model.evaluate(x, x, verbose=0) == 0


def test_evaluate_runs_test_callbacks_without_training(evaluation_data):
    x, y = evaluation_data
    model = make_model(metrics=["mae"])
    events = []
    callback = keras.callbacks.LambdaCallback(
        on_test_begin=lambda logs: events.append("begin"),
        on_test_batch_begin=lambda batch, logs: events.append(("start", batch)),
        on_test_batch_end=lambda batch, logs: events.append(("batch", batch, logs)),
        on_test_end=lambda logs: events.append(("end", logs)),
    )

    result = model.evaluate(
        x, y, batch_size=2, callbacks=[callback], return_dict=True, verbose=0
    )

    assert events == [
        "begin",
        ("start", 0),
        ("batch", 0, {"loss": 2.5, "mae": 1.5}),
        ("start", 1),
        ("batch", 1, result),
        ("end", result),
    ]
    assert callback.model is model
    assert callback.params["steps"] == 2
    np.testing.assert_array_equal(model.get_weights()[0], [[1]])
    assert int(model.optimizer.iterations.numpy()) == 0


def test_evaluate_honors_stop_evaluating_and_resets_it(evaluation_data):
    x, y = evaluation_data
    model = make_model()

    def stop_after_first_batch(batch, logs):
        model.stop_evaluating = True

    callback = keras.callbacks.LambdaCallback(on_test_batch_end=stop_after_first_batch)

    assert model.evaluate(x, y, batch_size=2, callbacks=[callback], verbose=0) == 2.5
    assert model.evaluate(x, y, batch_size=2, verbose=0) == pytest.approx(86 / 3)


@pytest.mark.parametrize(
    "kwargs, unsupported",
    [
        ({"sample_weight": np.ones(3, dtype=np.float32)}, "sample_weight"),
        ({"steps": 2}, "steps"),
    ],
)
def test_evaluate_rejects_unsupported_arguments(evaluation_data, kwargs, unsupported):
    x, y = evaluation_data
    with pytest.raises(NotImplementedError, match=unsupported):
        make_model().evaluate(x, y, verbose=0, **kwargs)


def test_evaluate_rejects_datasets(evaluation_data):
    x, y = evaluation_data
    with pytest.raises(NotImplementedError, match="NumPy"):
        make_model().evaluate(iter([(x, y)]), verbose=0)


@pytest.mark.parametrize(
    "kwargs, unsupported",
    [
        ({"loss": "mae"}, "MSE"),
        ({"metrics": ["accuracy"]}, "MAE"),
        ({"loss_weights": [1.0]}, "loss_weights"),
        ({"weighted_metrics": ["mae"]}, "weighted_metrics"),
        ({"steps_per_execution": 2}, "steps_per_execution"),
        ({"jit_compile": True}, "jit_compile"),
    ],
)
def test_evaluate_rejects_unsupported_compile_options(evaluation_data, kwargs, unsupported):
    x, y = evaluation_data
    with pytest.raises(NotImplementedError, match=unsupported):
        make_model(**kwargs).evaluate(x, y, verbose=0)


def test_evaluate_rejects_invalid_batches(evaluation_data):
    x, y = evaluation_data
    model = make_model()
    with pytest.raises(ValueError, match="batch dimensions"):
        model.evaluate(x, y[:-1], verbose=0)
    with pytest.raises(ValueError, match="batch_size"):
        model.evaluate(x, y, batch_size=0, verbose=0)


@pytest.mark.parametrize("method", ["fit", "evaluate"])
@pytest.mark.parametrize(
    "loss_source", ["kernel_regularizer", "activity_regularizer", "add_loss"]
)
def test_trainer_rejects_layer_losses_before_updating_weights(
    evaluation_data, method, loss_source
):
    class DenseWithLoss(keras.layers.Dense):
        def call(self, inputs):
            self.add_loss(keras.ops.ones(()))
            return super().call(inputs)

    x, y = evaluation_data
    layer_options = {"kernel_initializer": "ones", "use_bias": False}
    if loss_source == "add_loss":
        layer = DenseWithLoss(1, **layer_options)
    else:
        layer = keras.layers.Dense(1, **layer_options, **{loss_source: "l2"})
    model = keras.Sequential([layer])
    if loss_source == "activity_regularizer":
        model.build((None, 1))
    model.compile(optimizer="sgd", loss="mse")

    with pytest.raises(NotImplementedError, match="regularization and layer losses"):
        getattr(model, method)(x, y, batch_size=2, verbose=0)

    np.testing.assert_array_equal(model.get_weights()[0], [[1]])
    assert int(model.optimizer.iterations.numpy()) == 0
