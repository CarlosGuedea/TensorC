# Keras backend experimental para TensorC

Prototipo de backend enchufable para Keras. Requiere el código actual de Keras
con soporte de backends no oficiales; la versión estable de Keras aún no expone
este punto de extensión. No es compatible con `KERAS_BACKEND=tensorc` en Keras
3.15.x.

Instala el backend localmente junto con TensorC. En desarrollo, usa la rama
actual de Keras (`keras-team/keras`) y activa el backend no oficial antes de
importar Keras:

```sh
python -m pip install -e python
python -m pip install -e integrations/keras-tensorc --no-deps
KERAS_BACKEND=tensorc KERAS_ALLOW_UNOFFICIAL_BACKEND=1 \
  PYTHONPATH=/path/to/keras python integrations/keras-tensorc/examples/dense_fit.py
```

El prototipo solo cubre `keras.Sequential` con `Dense`, MSE, SGD sin momentum,
datos NumPy, CPU y `float32`. `fit` ejecuta los hooks estándar de callbacks y
respeta `model.stop_training`; admite `validation_split`, un par NumPy
`validation_data`, `validation_freq` y las métricas `"mae"` o
`"mean_absolute_error"`. El roundtrip `.keras` está cubierto para este modelo.
Sample/class weights, datasets, la API Functional y otras capas/optimizadores
siguen fuera de alcance.
