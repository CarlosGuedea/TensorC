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

El prototipo cubre `Sequential` y `Input → Dense → Model` con datos NumPy, CPU y
`float32`. También admite `Conv2D` en formato channels-last, con sesgo, strides
y padding `valid`/`same`; grupos, dilatación y channels-first no están
implementados. Para entrenamiento admite MSE, SGD sin momentum y Adam con
betas/epsilon predeterminados; `fit` ejecuta
callbacks, respeta `model.stop_training`, soporta validación NumPy y las
métricas `"mae"`/`"mean_absolute_error"`. Los momentos de Adam se conservan
entre llamadas a `fit` en el mismo proceso. El roundtrip `.keras` está probado
para `Sequential(Dense)`; guardar el modelo no guarda los momentos de Adam para
reanudar el entrenamiento. Sample/class weights y datasets siguen fuera de
alcance.
