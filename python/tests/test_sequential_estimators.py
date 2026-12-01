import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import tensorc


class SequentialEstimatorTests(unittest.TestCase):
    def test_regression_learns_continuous_multioutput_targets(self):
        X = np.linspace(-2, 2, 17, dtype=np.float32).reshape(-1, 1)
        y = np.column_stack((2 * X[:, 0] + 3, -X[:, 0] - 2))
        model = tensorc.Sequential([tensorc.DenseLayer(1, 2, seed=7)])
        regressor = tensorc.TensorCRegressor(
            model=model, epochs=70, batch_size=4, learning_rate=0.08, verbose=False
        )

        with self.assertRaisesRegex(RuntimeError, "fit"):
            regressor.predict(X)
        self.assertIs(regressor.fit(tensorc.Tensor(X), y), regressor)
        predictions = regressor.predict(X)

        self.assertEqual(predictions.dtype, np.float32)
        self.assertEqual(predictions.shape, y.shape)
        np.testing.assert_allclose(predictions, y, atol=0.03)
        self.assertEqual(len(regressor.history_["loss"]), 70)
        self.assertLess(regressor.history_["loss"][-1], 0.001)

    def test_regression_preserves_single_target_rank_and_validates_shape(self):
        X = np.array([[0], [1], [2]], dtype=np.float32)
        y = np.array([0.5, 1.5, 2.5], dtype=np.float32)
        model = tensorc.Sequential([tensorc.DenseLayer(1, 1, seed=7)])
        regressor = tensorc.TensorCRegressor(model=model, epochs=1, verbose=False)

        with self.assertRaisesRegex(ValueError, "muestras"):
            regressor.fit(X, y[:-1])
        with self.assertRaisesRegex(ValueError, "DenseLayer"):
            regressor.fit(X, np.column_stack((y, y)))
        x_tensor = tensorc.Tensor(X)
        initial = np.asarray(model.forward(x_tensor).data)
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            model._fit_regressor(x_tensor, tensorc.Tensor(y), 1, 3, 1e40, False, 1)
        regressor.fit(X, y)
        self.assertAlmostEqual(
            regressor.history_["loss"][0], np.mean((initial - y) ** 2), places=5
        )
        self.assertEqual(regressor.predict(X).shape, (3,))
        regressor.fit(X, tensorc.Tensor(y.reshape(-1, 1)))
        self.assertEqual(regressor.predict(X).shape, (3, 1))

    def test_classifier_still_predicts_probabilities_and_labels(self):
        X = np.array([[-2], [-1], [1], [2]], dtype=np.float32)
        y = np.array(["a", "a", "b", "b"])
        model = tensorc.Sequential([tensorc.DenseLayer(1, 2, seed=7)])
        classifier = tensorc.TensorCClassifier(
            model=model, epochs=60, batch_size=3, learning_rate=0.1, verbose=False
        )

        classifier.fit(X, y)

        np.testing.assert_allclose(classifier.predict_proba(X).sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(classifier.predict(X), y)

    def test_classifier_set_params_rebuilds_optimizer_for_new_params(self):
        X = np.array([[-2], [-1], [1], [2]], dtype=np.float32)
        y = np.array([0, 0, 1, 1])
        old = tensorc.Tensor([[0, 0]], requires_grad=True)
        current = tensorc.Tensor([[0, 0]], requires_grad=True)
        classifier = tensorc.TensorCClassifier(
            lambda x: x.matmul(current), [old], epochs=2, verbose=False
        )

        self.assertIs(classifier.set_params(params=[current]), classifier)
        classifier.fit(X, y)

        np.testing.assert_array_equal(old.data, [[0, 0]])
        self.assertFalse(np.array_equal(current.data, [[0, 0]]))

    def test_model_fit_rejects_nonpositive_epochs_and_log_interval(self):
        weight = tensorc.Tensor([[1]], requires_grad=True)
        model = tensorc.Model(lambda x: x.matmul(weight), [weight])
        x = tensorc.Tensor([[1]])

        for kwargs in ({"epochs": 0}, {"log_every": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(
                ValueError, "positivos"
            ):
                model.fit(x, x, verbose=False, **kwargs)

    def test_regressor_params_r2_and_checkpoint_round_trip(self):
        X = np.linspace(-1, 1, 9, dtype=np.float32).reshape(-1, 1)
        y = 2 * X[:, 0] + 1
        model = tensorc.Sequential([tensorc.DenseLayer(1, 1, seed=7)])
        regressor = tensorc.TensorCRegressor(model=model, epochs=50,
                                             learning_rate=0.1, verbose=False)
        self.assertEqual(regressor.get_params()["model"], model)
        self.assertIs(regressor.set_params(epochs=60), regressor)
        self.assertEqual(regressor.get_params()["epochs"], 60)
        with self.assertRaisesRegex(ValueError, "desconocidos"):
            regressor.set_params(unknown=1)
        regressor.fit(X, y)
        self.assertGreater(regressor.score(X, y), 0.99)

        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "regressor.tck"
            self.assertIs(regressor.save(checkpoint), regressor)
            restored = tensorc.TensorCRegressor(
                model=tensorc.Sequential([tensorc.DenseLayer(1, 1, seed=9)]),
                verbose=False,
            )
            self.assertIs(restored.load_weights(checkpoint), restored)
            self.assertEqual(restored.get_params()["model"], restored.model)
            self.assertTrue(restored.is_fitted_)
            np.testing.assert_allclose(restored.predict(X), regressor.predict(X))
