from numbers import Integral, Real

import numpy as np

import tensorc
from keras.src.callbacks import callback_list as callbacks_module
from keras.src.trainers.data_adapters import data_adapter_utils
from keras.src.trainers.trainer import BaseTrainer

from keras_tensorc.src.ops.core import convert_to_numpy


class Trainer(BaseTrainer):
    def _resolve_auto_jit_compile(self):
        return False

    def _validate_loss_and_weights(self):
        loss = getattr(self._compile_loss, "_user_loss", None)
        if loss not in ("mse", "mean_squared_error"):
            raise NotImplementedError("the TensorC Keras prototype supports MSE only")
        if getattr(self._compile_loss, "_user_loss_weights", None) is not None:
            raise NotImplementedError("loss_weights are not supported yet")
        if getattr(self._compile_metrics, "_user_weighted_metrics", None):
            raise NotImplementedError("weighted_metrics are not supported yet")

    def _mae_metric_name(self):
        metrics = getattr(self._compile_metrics, "_user_metrics", None)
        if not metrics:
            return None
        metrics = metrics if isinstance(metrics, (list, tuple)) else [metrics]
        if len(metrics) != 1 or metrics[0] not in ("mae", "mean_absolute_error"):
            raise NotImplementedError("the TensorC Keras prototype supports MAE only")
        return metrics[0]

    def _forward_without_layer_losses(self, inputs, *, training):
        message = "regularization and layer losses are not supported yet"
        # Keras evaluates activity regularizers during the forward pass.
        if any(
            layer.activity_regularizer is not None for layer in self._flatten_layers()
        ):
            raise NotImplementedError(message)
        prediction = self(inputs, training=training)
        # Reading self.losses would evaluate weight regularizers.
        if (
            any(weight.regularizer is not None for weight in self.trainable_weights)
            or self.losses
        ):
            raise NotImplementedError(message)
        return prediction

    def _adam_step(self, loss, learning_rate):
        optimizer = self.optimizer
        params = tuple(variable.value for variable in self.trainable_variables)
        state = getattr(optimizer, "_tensorc_adam", None)
        if state is None:
            if not params:
                return
            if optimizer.built or optimizer.iterations.numpy().item():
                raise NotImplementedError(
                    "TensorC Adam requires a fresh or in-memory optimizer"
                )
            native_adam = tensorc.Adam(params, learning_rate, epsilon_hat=1e-7)
            optimizer._tensorc_adam = (params, native_adam)
        else:
            previous_params, native_adam = state
            if params != previous_params:
                raise ValueError("TensorC Adam requires the same trainable variables")
            native_adam.set_lr(learning_rate)
        loss.backward()
        native_adam.step()
        for param in params:
            param.zero_grad()
        optimizer.iterations.assign(optimizer.iterations.numpy() + 1)

    def fit(
        self,
        x=None,
        y=None,
        batch_size=32,
        epochs=1,
        verbose="auto",
        callbacks=None,
        validation_split=0.0,
        validation_data=None,
        shuffle=True,
        class_weight=None,
        sample_weight=None,
        initial_epoch=0,
        steps_per_epoch=None,
        validation_steps=None,
        validation_batch_size=None,
        validation_freq=1,
    ):
        from keras.src.optimizers.adam import Adam
        from keras.src.optimizers.sgd import SGD

        self._assert_compile_called("fit")
        if any(value is not None for value in (
            class_weight, sample_weight, steps_per_epoch, validation_steps
        )):
            raise NotImplementedError("sample/class weights and explicit steps are not supported yet")
        if not isinstance(validation_freq, int) or validation_freq <= 0:
            raise NotImplementedError("validation_freq must be a positive integer")
        self._validate_loss_and_weights()
        optimizer = self.optimizer
        use_adam = type(optimizer) is Adam
        if use_adam:
            hyperparameters = (optimizer.beta_1, optimizer.beta_2, optimizer.epsilon)
            unsupported = (
                optimizer.weight_decay,
                optimizer.clipnorm,
                optimizer.clipvalue,
                optimizer.global_clipnorm,
                optimizer.loss_scale_factor,
                optimizer.gradient_accumulation_steps,
            )
            if (
                not all(isinstance(value, Real) for value in hyperparameters)
                or hyperparameters != (0.9, 0.999, 1e-7)
                or any(option is not None for option in unsupported)
                or optimizer.amsgrad
                or optimizer.use_ema
                or callable(optimizer._learning_rate)
            ):
                raise NotImplementedError(
                    "TensorC Adam requires default betas and epsilon, a scalar "
                    "learning rate, and no optimizer extensions"
                )
        elif type(optimizer) is SGD:
            unsupported = (
                optimizer.weight_decay,
                optimizer.clipnorm,
                optimizer.clipvalue,
                optimizer.global_clipnorm,
                optimizer.loss_scale_factor,
                optimizer.gradient_accumulation_steps,
            )
            if (
                optimizer.momentum != 0
                or optimizer.nesterov
                or any(option is not None for option in unsupported)
                or optimizer.use_ema
                or callable(optimizer._learning_rate)
            ):
                raise NotImplementedError(
                    "TensorC SGD requires zero momentum and no optimizer extensions"
                )
        else:
            raise NotImplementedError("TensorC supports plain SGD and default Adam")
        metric_name = self._mae_metric_name()

        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        if x.ndim < 2 or y.ndim < 2 or x.shape[0] != y.shape[0] or not x.shape[0]:
            raise ValueError("x and y must have matching non-empty batch dimensions")
        val_x = val_y = None
        if validation_data is not None and validation_split:
            raise ValueError("validation_data and validation_split cannot be used together")
        if validation_data is not None:
            if not isinstance(validation_data, (tuple, list)) or len(validation_data) != 2:
                raise NotImplementedError("validation_data must be an (x, y) NumPy pair")
            val_x, val_y = (np.asarray(value, dtype=np.float32) for value in validation_data)
        elif validation_split:
            if not 0 < validation_split < 1:
                raise ValueError("validation_split must be between 0 and 1")
            split_at = int(len(x) * (1 - validation_split))
            if not 0 < split_at < len(x):
                raise ValueError("validation_split must leave training and validation samples")
            val_x, val_y = x[split_at:], y[split_at:]
            x, y = x[:split_at], y[:split_at]
        if val_x is not None and (
            val_x.ndim < 2 or val_y.ndim < 2 or val_x.shape[0] != val_y.shape[0]
            or not val_x.shape[0]
        ):
            raise ValueError("validation x and y must have matching non-empty batch dimensions")
        batch_size = int(batch_size or len(x))
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        validation_batch_size = int(validation_batch_size or batch_size)
        if validation_batch_size <= 0:
            raise ValueError("validation_batch_size must be positive")

        steps = (len(x) + batch_size - 1) // batch_size
        if not isinstance(callbacks, callbacks_module.CallbackList):
            callbacks = callbacks_module.CallbackList(
                callbacks,
                add_history=True,
                add_progbar=verbose != 0,
                verbose=verbose,
                epochs=epochs,
                steps=steps,
                model=self,
            )
        self.stop_training = False
        callbacks.on_train_begin()
        logs = {}
        for epoch in range(initial_epoch, epochs):
            callbacks.on_epoch_begin(epoch)
            order = np.arange(len(x))
            if shuffle:
                np.random.shuffle(order)
            total = 0.0
            metric_total = 0.0
            seen = 0
            for batch, start in enumerate(range(0, len(x), batch_size)):
                callbacks.on_train_batch_begin(batch)
                rows = order[start : start + batch_size]
                xb = tensorc.Tensor(np.ascontiguousarray(x[rows]))
                yb = tensorc.Tensor(np.ascontiguousarray(y[rows]))
                prediction = self._forward_without_layer_losses(xb, training=True)
                loss_tensor = prediction.mse_loss(yb)
                count = len(rows)
                total += float(loss_tensor.data[0]) * count
                batch_metrics = {"loss": float(loss_tensor.data[0])}
                if metric_name:
                    batch_metric = np.mean(
                        np.abs(convert_to_numpy(prediction) - y[rows])
                    )
                    metric_total += float(batch_metric) * count
                    batch_metrics[metric_name] = float(batch_metric)
                seen += count
                logs = batch_metrics
                learning_rate = float(
                    np.asarray(convert_to_numpy(self.optimizer.learning_rate)).item()
                )
                if use_adam:
                    self._adam_step(loss_tensor, learning_rate)
                else:
                    loss_tensor.backward()
                    for variable in self.trainable_variables:
                        variable.value.sgd_step(learning_rate)
                        variable.value.zero_grad()
                    optimizer.iterations.assign(optimizer.iterations.numpy() + 1)
                callbacks.on_train_batch_end(batch, logs)
                if self.stop_training:
                    break
            logs = {"loss": total / seen}
            if metric_name:
                logs[metric_name] = metric_total / seen
            if val_x is not None and (epoch + 1) % validation_freq == 0:
                callbacks.on_test_begin()
                val_total = 0.0
                val_metric_total = 0.0
                val_seen = 0
                for batch, start in enumerate(range(0, len(val_x), validation_batch_size)):
                    callbacks.on_test_batch_begin(batch)
                    rows = slice(start, start + validation_batch_size)
                    xb = val_x[rows]
                    val_batch_logs = self._test_batch(xb, val_y[rows], metric_name)
                    count = len(xb)
                    val_total += val_batch_logs["loss"] * count
                    if metric_name:
                        val_metric_total += val_batch_logs[metric_name] * count
                    val_seen += count
                    callbacks.on_test_batch_end(batch, val_batch_logs)
                val_logs = {"loss": val_total / val_seen}
                if metric_name:
                    val_logs[metric_name] = val_metric_total / val_seen
                callbacks.on_test_end(val_logs)
                logs.update({f"val_{name}": value for name, value in val_logs.items()})
            callbacks.on_epoch_end(epoch, logs)
            if self.stop_training:
                break
        callbacks.on_train_end(logs)
        return self.history

    def evaluate(
        self,
        x=None,
        y=None,
        batch_size=None,
        verbose="auto",
        sample_weight=None,
        steps=None,
        callbacks=None,
        return_dict=False,
    ):
        self._assert_compile_called("evaluate")
        if sample_weight is not None or steps is not None:
            raise NotImplementedError(
                "sample_weight and explicit steps are not supported yet"
            )
        if not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray):
            raise NotImplementedError("evaluate requires NumPy arrays for x and y")
        if self.steps_per_execution != 1 or self.jit_compile:
            raise NotImplementedError(
                "steps_per_execution and jit_compile are not supported yet"
            )
        self._validate_loss_and_weights()
        self._mae_metric_name()

        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        if (
            x.ndim < 2 or y.ndim < 2 or x.shape[0] != y.shape[0]
            or not x.size or not y.size
        ):
            raise ValueError("x and y must have matching non-empty batch dimensions")
        batch_size = 32 if batch_size is None else batch_size
        if not isinstance(batch_size, Integral) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        batch_size = int(batch_size)

        if not isinstance(callbacks, callbacks_module.CallbackList):
            callbacks = callbacks_module.CallbackList(
                callbacks,
                add_progbar=verbose != 0,
                verbose=verbose,
                epochs=1,
                steps=(len(x) + batch_size - 1) // batch_size,
                model=self,
            )
        self.stop_evaluating = False
        callbacks.on_test_begin()
        totals = {}
        seen = 0
        for batch, start in enumerate(range(0, len(x), batch_size)):
            callbacks.on_test_batch_begin(batch)
            rows = slice(start, start + batch_size)
            xb = x[rows]
            batch_logs = self.test_step((xb, y[rows]))
            count = len(xb)
            seen += count
            for name, value in batch_logs.items():
                totals[name] = totals.get(name, 0.0) + value * count
            logs = {name: total / seen for name, total in totals.items()}
            callbacks.on_test_batch_end(batch, logs)
            if self.stop_evaluating:
                break
        callbacks.on_test_end(logs)
        return logs if return_dict else self._flatten_metrics_in_order(logs)

    def predict(self, x, batch_size=None, verbose="auto", steps=None, callbacks=None):
        del verbose
        if steps is not None or callbacks:
            raise NotImplementedError("steps and callbacks are not supported yet")
        x = np.asarray(x, dtype=np.float32)
        batch_size = int(batch_size or len(x))
        outputs = []
        for start in range(0, len(x), batch_size):
            batch = tensorc.Tensor(np.ascontiguousarray(x[start : start + batch_size]))
            outputs.append(convert_to_numpy(self(batch, training=False)))
        return np.concatenate(outputs, axis=0)

    def test_step(self, data):
        x, y, sample_weight = data_adapter_utils.unpack_x_y_sample_weight(data)
        if sample_weight is not None:
            raise NotImplementedError("sample_weight is not supported yet")
        return self._test_batch(x, y, self._mae_metric_name())

    def _test_batch(self, x, y, metric_name):
        inputs = tensorc.Tensor(np.ascontiguousarray(x))
        prediction = self._forward_without_layer_losses(inputs, training=False)
        loss = prediction.mse_loss(tensorc.Tensor(np.ascontiguousarray(y)))
        logs = {"loss": float(loss.data[0])}
        if metric_name:
            logs[metric_name] = float(np.mean(np.abs(convert_to_numpy(prediction) - y)))
        return logs
