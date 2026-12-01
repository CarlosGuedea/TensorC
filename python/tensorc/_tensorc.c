/*
 * Python bindings for TensorC: a CPython extension module (C11) that wraps
 * the tc_tensor_nd autograd API. The numerical core lives entirely in
 * ndtensor.c; this file only converts between Python objects and tensors.
 *
 * Usage:
 *   import tensorc
 *   x = tensorc.Tensor([1, 2, 3, 4], shape=(2, 2), requires_grad=True)
 *   y = x.matmul(w).relu()
 *   loss = y.sum()
 *   loss.backward()
 *   x.sgd_step(0.01)
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <tensorc/tensorc.h>

typedef struct {
    PyObject_HEAD
    tc_tensor_nd *tensor;
} TensorObject;

static PyTypeObject TensorType;

static TensorObject *tensor_wrap(tc_tensor_nd *tensor) {
    if (!tensor) {
        PyErr_SetString(PyExc_RuntimeError, "operación TensorC falló");
        return NULL;
    }
    TensorObject *obj = PyObject_New(TensorObject, &TensorType);
    if (!obj) {
        tc_tensor_nd_free(tensor);
        return NULL;
    }
    obj->tensor = tensor;
    return obj;
}

/* Extrae el tc_tensor_nd subyacente de un TensorObject. */
static tc_tensor_nd *as_tensor(PyObject *obj) {
    if (!PyObject_TypeCheck(obj, &TensorType)) {
        PyErr_SetString(PyExc_TypeError, "se esperaba un tensorc.Tensor");
        return NULL;
    }
    return ((TensorObject *)obj)->tensor;
}

static void tensor_dealloc(TensorObject *self) {
    tc_tensor_nd_free(self->tensor);
    PyObject_Del(self);
}

/* Convierte una tupla/lista de Python en shape de tama_t. */
static int parse_shape(PyObject *obj, size_t *shape, size_t *ndim) {
    PyObject *seq = PySequence_Fast(obj, "shape debe ser una secuencia");
    if (!seq) return -1;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    if (n < 1 || n > 8) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "shape debe tener entre 1 y 8 dims");
        return -1;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        const long dim = PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i));
        if (dim < 0 || PyErr_Occurred()) {
            Py_DECREF(seq);
            PyErr_SetString(PyExc_ValueError, "dimensiones inválidas en shape");
            return -1;
        }
        shape[i] = (size_t)dim;
    }
    *ndim = (size_t)n;
    Py_DECREF(seq);
    return 0;
}

/* Rellena `out` desde un Py_buffer contiguo cuyo formato ya fue validado:
   'f' (float32) se copia tal cual, 'd' (float64) se convierte a float. */
static void copy_from_buffer(float *out, const Py_buffer *view) {
    const size_t count = (size_t)view->len / (size_t)view->itemsize;
    if (view->itemsize == (Py_ssize_t)sizeof(float)) {
        memcpy(out, view->buf, count * sizeof(float));
    } else {
        const double *src = (const double *)view->buf;
        for (size_t i = 0; i < count; ++i) out[i] = (float)src[i];
    }
}

static PyObject *tensor_new(PyTypeObject *type, PyObject *args,
                            PyObject *kwargs) {
    static char *names[] = {"data", "shape", "requires_grad", NULL};
    PyObject *data_obj, *shape_obj = NULL;
    int requires_grad = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|Op", names, &data_obj,
                                     &shape_obj, &requires_grad))
        return NULL;

    /* Ruta rápida: objetos con protocolo de buffer (NumPy, array, ...).
       Soporta float32 y float64, y la shape se infiere del buffer. */
    float *data = NULL;
    Py_ssize_t count = 0;
    size_t shape[8], ndim = 0;
    int have_shape = 0;
    Py_buffer view;
    if (PyObject_CheckBuffer(data_obj) &&
        PyObject_GetBuffer(data_obj, &view,
                           PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) == 0) {
        char type = '\0';
        if (view.format) {
            const char *f = view.format;
            if (*f == '@' || *f == '=' || *f == '<' || *f == '>' || *f == '!')
                ++f;
            while (*f >= '0' && *f <= '9') ++f;
            type = *f;
        }
        const int is_f32 = type == 'f' && view.itemsize == 4;
        const int is_f64 = type == 'd' && view.itemsize == 8;
        if (is_f32 || is_f64) {
            count = view.len / view.itemsize;
            if (view.ndim >= 1 && view.ndim <= 8 && view.shape) {
                ndim = (size_t)view.ndim;
                for (Py_ssize_t i = 0; i < view.ndim; ++i) {
                    if (view.shape[i] < 0) {
                        PyBuffer_Release(&view);
                        PyErr_SetString(PyExc_ValueError,
                                        "shape con dimensión negativa");
                        return NULL;
                    }
                    shape[i] = (size_t)view.shape[i];
                }
                have_shape = 1;
            }
            data = (float *)PyMem_Malloc((size_t)(count > 0 ? count : 1) *
                                         sizeof(float));
            if (!data) {
                PyBuffer_Release(&view);
                return PyErr_NoMemory();
            }
            copy_from_buffer(data, &view);
        }
        PyBuffer_Release(&view);
    }

    /* Ruta general: cualquier secuencia de números (listas, tuplas). */
    if (!data) {
        PyObject *seq =
            PySequence_Fast(data_obj, "data debe ser una secuencia o buffer");
        if (!seq) return NULL;
        count = PySequence_Fast_GET_SIZE(seq);
        data = (float *)PyMem_Malloc((size_t)(count > 0 ? count : 1) *
                                     sizeof(float));
        if (!data) {
            Py_DECREF(seq);
            return PyErr_NoMemory();
        }
        for (Py_ssize_t i = 0; i < count; ++i) {
            const float value =
                (float)PyFloat_AsDouble(PySequence_Fast_GET_ITEM(seq, i));
            if (PyErr_Occurred()) {
                PyMem_Free(data);
                Py_DECREF(seq);
                return NULL;
            }
            data[i] = value;
        }
        Py_DECREF(seq);
    }

    size_t final_shape[8], final_ndim;
    if (shape_obj) {
        if (parse_shape(shape_obj, final_shape, &final_ndim) < 0) {
            PyMem_Free(data);
            return NULL;
        }
    } else if (have_shape) {
        memcpy(final_shape, shape, ndim * sizeof(size_t));
        final_ndim = ndim;
    } else {
        final_shape[0] = (size_t)count;
        final_ndim = 1;
    }
    size_t expected = 1;
    for (size_t i = 0; i < final_ndim; ++i) expected *= final_shape[i];
    if ((Py_ssize_t)expected != count) {
        PyMem_Free(data);
        PyErr_SetString(PyExc_ValueError,
                        "el número de datos no coincide con shape");
        return NULL;
    }
    tc_tensor_nd *tensor =
        tc_tensor_nd_from_data(final_shape, final_ndim, data, requires_grad);
    PyMem_Free(data);
    return (PyObject *)tensor_wrap(tensor);
}

static PyObject *tensor_zeros(PyTypeObject *type, PyObject *args,
                              PyObject *kwargs) {
    static char *names[] = {"shape", "requires_grad", NULL};
    PyObject *shape_obj;
    int requires_grad = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|p", names, &shape_obj,
                                     &requires_grad))
        return NULL;
    size_t shape[8], ndim;
    if (parse_shape(shape_obj, shape, &ndim) < 0) return NULL;
    return (PyObject *)tensor_wrap(tc_tensor_nd_create(shape, ndim,
                                                       requires_grad));
}

static PyObject *shape_as_tuple(const tc_tensor_nd *tensor) {
    const size_t ndim = tc_tensor_nd_ndim(tensor);
    const size_t *shape = tc_tensor_nd_shape(tensor);
    PyObject *tuple = PyTuple_New((Py_ssize_t)ndim);
    for (size_t i = 0; i < ndim; ++i)
        PyTuple_SET_ITEM(tuple, (Py_ssize_t)i, PyLong_FromSize_t(shape[i]));
    return tuple;
}

static PyObject *float_list(const float *values, size_t count) {
    PyObject *list = PyList_New((Py_ssize_t)count);
    for (size_t i = 0; i < count; ++i)
        PyList_SET_ITEM(list, (Py_ssize_t)i, PyFloat_FromDouble(values[i]));
    return list;
}

static PyObject *tensor_get_shape(TensorObject *self, void *closure) {
    (void)closure;
    return shape_as_tuple(self->tensor);
}

static PyObject *tensor_get_data(TensorObject *self, void *closure) {
    (void)closure;
    return float_list(tc_tensor_nd_const_data(self->tensor),
                      tc_tensor_nd_numel(self->tensor));
}

static PyObject *tensor_get_grad(TensorObject *self, void *closure) {
    (void)closure;
    const float *grad = tc_tensor_nd_grad(self->tensor);
    if (!grad) Py_RETURN_NONE;
    return float_list(grad, tc_tensor_nd_numel(self->tensor));
}

static PyObject *tensor_backward(TensorObject *self, PyObject *args) {
    (void)args;
    if (!tc_tensor_nd_backward(self->tensor)) {
        PyErr_SetString(PyExc_RuntimeError,
                        "backward requiere un escalar con requires_grad");
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *tensor_sgd_step(TensorObject *self, PyObject *args) {
    float learning_rate;
    if (!PyArg_ParseTuple(args, "f", &learning_rate)) return NULL;
    tc_tensor_nd_sgd_step(self->tensor, learning_rate);
    Py_RETURN_NONE;
}

#define BINARY_OP(name, c_name)                                              \
    static PyObject *tensor_##name(TensorObject *self, PyObject *args) {     \
        PyObject *other;                                                     \
        if (!PyArg_ParseTuple(args, "O", &other)) return NULL;               \
        tc_tensor_nd *b = as_tensor(other);                                  \
        if (!b) return NULL;                                                 \
        return (PyObject *)tensor_wrap(c_name(self->tensor, b));             \
    }

BINARY_OP(add, tc_tensor_nd_add)
BINARY_OP(mul, tc_tensor_nd_mul)
BINARY_OP(matmul, tc_tensor_nd_matmul)
BINARY_OP(mse_loss, tc_tensor_nd_mse_loss)
BINARY_OP(cross_entropy, tc_tensor_nd_cross_entropy)
BINARY_OP(embedding, tc_tensor_nd_embedding)
BINARY_OP(cross_entropy_sparse, tc_tensor_nd_cross_entropy_sparse)

static PyObject *tensor_relu(TensorObject *self, PyObject *args) {
    (void)args;
    return (PyObject *)tensor_wrap(tc_tensor_nd_relu(self->tensor));
}

static PyObject *tensor_sigmoid(TensorObject *self, PyObject *args) {
    (void)args;
    return (PyObject *)tensor_wrap(tc_tensor_nd_sigmoid(self->tensor));
}

static PyObject *tensor_tanh(TensorObject *self, PyObject *args) {
    (void)args;
    return (PyObject *)tensor_wrap(tc_tensor_nd_tanh(self->tensor));
}

static PyObject *tensor_softmax(TensorObject *self, PyObject *args) {
    (void)args;
    return (PyObject *)tensor_wrap(tc_tensor_nd_softmax(self->tensor));
}

static PyObject *tensor_sum(TensorObject *self, PyObject *args) {
    (void)args;
    return (PyObject *)tensor_wrap(tc_tensor_nd_sum(self->tensor));
}

static PyObject *tensor_maxpool2d(TensorObject *self, PyObject *args) {
    size_t pool_h, pool_w;
    if (!PyArg_ParseTuple(args, "nn", &pool_h, &pool_w)) return NULL;
    return (PyObject *)tensor_wrap(
        tc_tensor_nd_maxpool2d(self->tensor, pool_h, pool_w));
}

static PyObject *tensor_avgpool2d(TensorObject *self, PyObject *args) {
    size_t pool_h, pool_w;
    if (!PyArg_ParseTuple(args, "nn", &pool_h, &pool_w)) return NULL;
    return (PyObject *)tensor_wrap(
        tc_tensor_nd_avgpool2d(self->tensor, pool_h, pool_w));
}

static PyObject *tensor_save(TensorObject *self, PyObject *args) {
    const char *path;
    if (!PyArg_ParseTuple(args, "s", &path)) return NULL;
    if (!tc_tensor_nd_save(self->tensor, path)) {
        PyErr_SetString(PyExc_IOError, "no se pudo guardar el tensor");
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *tensor_copy_(TensorObject *self, PyObject *args) {
    PyObject *src_obj;
    if (!PyArg_ParseTuple(args, "O", &src_obj)) return NULL;
    tc_tensor_nd *src = as_tensor(src_obj);
    if (!src) return NULL;
    if (!tc_tensor_nd_copy_(self->tensor, src)) {
        PyErr_SetString(PyExc_ValueError,
                        "copy_ requiere tensores con la misma forma");
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *tensor_reshape(TensorObject *self, PyObject *args) {
    PyObject *shape_obj;
    if (!PyArg_ParseTuple(args, "O", &shape_obj)) return NULL;
    size_t shape[8], ndim;
    if (parse_shape(shape_obj, shape, &ndim) < 0) return NULL;
    return (PyObject *)tensor_wrap(
        tc_tensor_nd_reshape_to(self->tensor, shape, ndim));
}

static PyObject *tensor_conv2d(TensorObject *self, PyObject *args,
                               PyObject *kwargs) {
    static char *names[] = {"kernel", "stride", "padding", NULL};
    PyObject *kernel_obj, *stride_obj = NULL, *padding_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|OO", names, &kernel_obj,
                                     &stride_obj, &padding_obj))
        return NULL;
    tc_tensor_nd *kernel = as_tensor(kernel_obj);
    if (!kernel) return NULL;
    tc_conv2d_options options = TC_CONV2D_DEFAULT;
    if (stride_obj) {
        if (!PyArg_ParseTuple(stride_obj, "nn", &options.stride_h,
                              &options.stride_w))
            return NULL;
    }
    if (padding_obj) {
        if (!PyArg_ParseTuple(padding_obj, "nn", &options.pad_h,
                              &options.pad_w))
            return NULL;
    }
    return (PyObject *)tensor_wrap(
        tc_tensor_nd_conv2d_ex(self->tensor, kernel, options));
}

static PyObject *tensor_slice_axis(TensorObject *self, PyObject *args) {
    size_t axis, start, length;
    if (!PyArg_ParseTuple(args, "nnn", &axis, &start, &length)) return NULL;
    return (PyObject *)tensor_wrap(
        tc_tensor_nd_slice_axis(self->tensor, axis, start, length));
}

static PyObject *tensor_transpose(TensorObject *self, PyObject *args) {
    (void)args;
    return (PyObject *)tensor_wrap(tc_tensor_nd_transpose(self->tensor));
}

static PyObject *tensor_layer_norm(TensorObject *self, PyObject *args) {
    (void)args;
    return (PyObject *)tensor_wrap(tc_tensor_nd_layer_norm(self->tensor));
}

static PyObject *tensor_rms_norm(TensorObject *self, PyObject *args) {
    (void)args;
    return (PyObject *)tensor_wrap(tc_tensor_nd_rms_norm(self->tensor));
}

static PyObject *tensor_zero_grad(TensorObject *self, PyObject *args) {
    (void)args;
    tc_tensor_nd_zero_grad(self->tensor);
    Py_RETURN_NONE;
}

/* concat(others, axis=0): others es un Tensor o una secuencia de Tensor.
   self se concatena primero, seguido de los elementos de others. */
static PyObject *tensor_concat(TensorObject *self, PyObject *args,
                               PyObject *kwargs) {
    static char *names[] = {"others", "axis", NULL};
    PyObject *others_obj;
    size_t axis = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|n", names, &others_obj,
                                     &axis))
        return NULL;

    int is_single = PyObject_TypeCheck(others_obj, &TensorType);
    PyObject *seq = is_single ? NULL
        : PySequence_Fast(others_obj,
                          "others debe ser un Tensor o una secuencia");
    const Py_ssize_t extra = is_single ? 1
                                       : PySequence_Fast_GET_SIZE(seq);
    if (!is_single && extra < 0) {
        Py_DECREF(seq);
        return NULL;
    }
    tc_tensor_nd **items = (tc_tensor_nd **)PyMem_Malloc(
        (size_t)(extra + 1) * sizeof(*items));
    if (!items) {
        Py_XDECREF(seq);
        return PyErr_NoMemory();
    }
    items[0] = self->tensor;
    if (is_single) {
        items[1] = as_tensor(others_obj);
        if (!items[1]) {
            PyMem_Free(items);
            return NULL;
        }
    } else {
        for (Py_ssize_t i = 0; i < extra; ++i) {
            items[i + 1] = as_tensor(PySequence_Fast_GET_ITEM(seq, i));
            if (!items[i + 1]) {
                PyMem_Free(items);
                Py_DECREF(seq);
                return NULL;
            }
        }
    }
    tc_tensor_nd *result =
        tc_tensor_nd_concat((const tc_tensor_nd *const *)items,
                            (size_t)(extra + 1), axis);
    PyMem_Free(items);
    Py_XDECREF(seq);
    return (PyObject *)tensor_wrap(result);
}

static PyObject *tensor_attention(TensorObject *self, PyObject *args,
                                  PyObject *kwargs) {
    static char *names[] = {"key", "value", "causal", NULL};
    PyObject *key_obj, *value_obj;
    int causal = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|p", names, &key_obj,
                                     &value_obj, &causal))
        return NULL;
    tc_tensor_nd *key = as_tensor(key_obj);
    if (!key) return NULL;
    tc_tensor_nd *value = as_tensor(value_obj);
    if (!value) return NULL;
    return (PyObject *)tensor_wrap(
        tc_tensor_nd_attention(self->tensor, key, value, causal));
}

static PyObject *tensor_permute(TensorObject *self, PyObject *args) {
    PyObject *axes_obj;
    if (!PyArg_ParseTuple(args, "O", &axes_obj)) return NULL;
    PyObject *seq = PySequence_Fast(axes_obj, "axes debe ser una secuencia");
    if (!seq) return NULL;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    size_t axes[8];
    if (n < 1 || n > 8) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "axes debe tener entre 1 y 8 ejes");
        return NULL;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        const long a = PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i));
        if (a < 0 || PyErr_Occurred()) {
            Py_DECREF(seq);
            PyErr_SetString(PyExc_ValueError, "ejes inválidos en axes");
            return NULL;
        }
        axes[i] = (size_t)a;
    }
    Py_DECREF(seq);
    return (PyObject *)tensor_wrap(
        tc_tensor_nd_permute(self->tensor, axes, (size_t)n));
}

static PyObject *tensor_multihead_attention(TensorObject *self, PyObject *args,
                                            PyObject *kwargs) {
    static char *names[] = {"key", "value", "heads", "causal", NULL};
    PyObject *key_obj, *value_obj;
    unsigned long heads;
    int causal = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOk|p", names, &key_obj,
                                     &value_obj, &heads, &causal))
        return NULL;
    tc_tensor_nd *key = as_tensor(key_obj);
    if (!key) return NULL;
    tc_tensor_nd *value = as_tensor(value_obj);
    if (!value) return NULL;
    return (PyObject *)tensor_wrap(tc_tensor_nd_multihead_attention(
        self->tensor, key, value, (size_t)heads, causal));
}

static PyMethodDef tensor_methods[] = {
    {"zeros", (PyCFunction)tensor_zeros, METH_VARARGS | METH_KEYWORDS | METH_CLASS,
     "Tensor.zeros(shape, requires_grad=False)"},
    {"backward", (PyCFunction)tensor_backward, METH_NOARGS,
     "Propagates gradients from a scalar loss."},
    {"sgd_step", (PyCFunction)tensor_sgd_step, METH_VARARGS,
     "Applies one SGD update using the current gradient."},
    {"add", (PyCFunction)tensor_add, METH_VARARGS, "Elementwise add."},
    {"mul", (PyCFunction)tensor_mul, METH_VARARGS, "Elementwise multiply."},
    {"matmul", (PyCFunction)tensor_matmul, METH_VARARGS, "Matrix multiply."},
    {"relu", (PyCFunction)tensor_relu, METH_NOARGS, "ReLU."},
    {"sigmoid", (PyCFunction)tensor_sigmoid, METH_NOARGS,
     "Sigmoid (numerically stable)."},
    {"tanh", (PyCFunction)tensor_tanh, METH_NOARGS, "Hyperbolic tangent."},
    {"softmax", (PyCFunction)tensor_softmax, METH_NOARGS,
     "Softmax over the last dimension."},
    {"sum", (PyCFunction)tensor_sum, METH_NOARGS, "Sum of all elements."},
    {"mse_loss", (PyCFunction)tensor_mse_loss, METH_VARARGS, "MSE loss."},
    {"cross_entropy", (PyCFunction)tensor_cross_entropy, METH_VARARGS,
     "Mean cross-entropy over rows."},
    {"embedding", (PyCFunction)tensor_embedding, METH_VARARGS,
     "embedding(ids): gather de filas de la tabla [vocab, dim] según ids."},
    {"cross_entropy_sparse", (PyCFunction)tensor_cross_entropy_sparse,
     METH_VARARGS,
     "cross_entropy_sparse(ids): CE con clase entera por fila [rows]."},
    {"maxpool2d", (PyCFunction)tensor_maxpool2d, METH_VARARGS,
     "maxpool2d(pool_h, pool_w)"},
    {"avgpool2d", (PyCFunction)tensor_avgpool2d, METH_VARARGS,
     "avgpool2d(pool_h, pool_w)"},
    {"save", (PyCFunction)tensor_save, METH_VARARGS,
     "save(path) -> guarda el tensor en un archivo binario."},
    {"copy_", (PyCFunction)tensor_copy_, METH_VARARGS,
     "copy_(src) -> copia los datos de src (misma forma); no toca gradientes."},
    {"reshape", (PyCFunction)tensor_reshape, METH_VARARGS, "reshape(shape)"},
    {"conv2d", (PyCFunction)tensor_conv2d, METH_VARARGS | METH_KEYWORDS,
     "conv2d(kernel, stride=(1,1), padding=(0,0))"},
    {"slice_axis", (PyCFunction)tensor_slice_axis, METH_VARARGS,
     "slice_axis(axis, start, length)"},
    {"transpose", (PyCFunction)tensor_transpose, METH_NOARGS,
     "Transposición de matriz [M, N] -> [N, M]."},
    {"layer_norm", (PyCFunction)tensor_layer_norm, METH_NOARGS,
     "LayerNorm sobre la última dimensión (sin afín)."},
    {"rms_norm", (PyCFunction)tensor_rms_norm, METH_NOARGS,
     "RMSNorm sobre la última dimensión (sin afín, eps 1e-6)."},
    {"zero_grad", (PyCFunction)tensor_zero_grad, METH_NOARGS,
     "Pone el gradiente acumulado a cero."},
    {"concat", (PyCFunction)tensor_concat, METH_VARARGS | METH_KEYWORDS,
     "concat(others, axis=0): others es un Tensor o secuencia de Tensor."},
    {"attention", (PyCFunction)tensor_attention,
     METH_VARARGS | METH_KEYWORDS,
     "attention(key, value, causal=False) sobre [batch, seq, depth]."},
    {"permute", (PyCFunction)tensor_permute, METH_VARARGS,
     "permute(axes): out[i] = in[axes[i]] por dimensión."},
    {"multihead_attention", (PyCFunction)tensor_multihead_attention,
     METH_VARARGS | METH_KEYWORDS,
     "multihead_attention(key, value, heads, causal=False) sobre [batch, seq, depth]."},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef tensor_getset[] = {
    {"shape", (getter)tensor_get_shape, NULL, "Tensor shape.", NULL},
    {"data", (getter)tensor_get_data, NULL, "Flat row-major data.", NULL},
    {"grad", (getter)tensor_get_grad, NULL, "Flat gradient or None.", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject TensorType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tensorc.Tensor",
    .tp_basicsize = sizeof(TensorObject),
    .tp_dealloc = (destructor)tensor_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = tensor_methods,
    .tp_getset = tensor_getset,
    .tp_new = tensor_new,
    .tp_doc = "TensorC tensor with automatic differentiation.",
};

/* --- Capa convolucional --- */
typedef struct {
    PyObject_HEAD
    tc_conv2d_layer *layer;
} LayerObject;

static PyTypeObject LayerType;

static void layer_dealloc(LayerObject *self) {
    tc_conv2d_layer_free(self->layer);
    PyObject_Del(self);
}

static PyObject *layer_kernel(LayerObject *self, void *closure) {
    (void)closure;
    tc_tensor_nd_retain(tc_conv2d_layer_kernel(self->layer));
    return (PyObject *)tensor_wrap(tc_conv2d_layer_kernel(self->layer));
}

static PyObject *layer_bias(LayerObject *self, void *closure) {
    (void)closure;
    tc_tensor_nd_retain(tc_conv2d_layer_bias(self->layer));
    return (PyObject *)tensor_wrap(tc_conv2d_layer_bias(self->layer));
}

static PyObject *layer_forward(LayerObject *self, PyObject *args) {
    PyObject *input_obj;
    if (!PyArg_ParseTuple(args, "O", &input_obj)) return NULL;
    tc_tensor_nd *input = as_tensor(input_obj);
    if (!input) return NULL;
    return (PyObject *)tensor_wrap(
        tc_conv2d_layer_forward(self->layer, input));
}

static PyObject *layer_new(PyTypeObject *type, PyObject *args,
                           PyObject *kwargs) {
    static char *names[] = {"in_channels", "out_channels", "kernel_h",
                            "kernel_w", "stride", "padding", "seed", NULL};
    unsigned long in_c, out_c, kh, kw, seed = 1;
    PyObject *stride_obj = NULL, *padding_obj = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "kkkk|OOk", names, &in_c,
                                     &out_c, &kh, &kw, &stride_obj,
                                     &padding_obj, &seed))
        return NULL;
    tc_conv2d_options options = TC_CONV2D_DEFAULT;
    if (stride_obj &&
        !PyArg_ParseTuple(stride_obj, "nn", &options.stride_h,
                          &options.stride_w))
        return NULL;
    if (padding_obj &&
        !PyArg_ParseTuple(padding_obj, "nn", &options.pad_h, &options.pad_w))
        return NULL;
    LayerObject *obj = PyObject_New(LayerObject, &LayerType);
    if (!obj) return NULL;
    obj->layer = tc_conv2d_layer_create(in_c, out_c, kh, kw, options,
                                        (unsigned int)seed);
    if (!obj->layer) {
        PyObject_Del(obj);
        PyErr_SetString(PyExc_RuntimeError,
                        "no se pudo crear la capa convolucional");
        return NULL;
    }
    return (PyObject *)obj;
}

static PyMethodDef layer_methods[] = {
    {"forward", (PyCFunction)layer_forward, METH_VARARGS,
     "forward(input) -> conv + bias"},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef layer_getset[] = {
    {"kernel", (getter)layer_kernel, NULL, "Trainable kernel tensor.", NULL},
    {"bias", (getter)layer_bias, NULL, "Trainable bias tensor.", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject LayerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tensorc.Conv2DLayer",
    .tp_basicsize = sizeof(LayerObject),
    .tp_dealloc = (destructor)layer_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = layer_methods,
    .tp_getset = layer_getset,
    .tp_new = layer_new,
    .tp_doc = "Trainable 2D convolution layer.",
};

/* Guarda un Tensor o una secuencia de Tensors como checkpoint. */
static PyObject *module_save(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *obj;
    const char *path;
    if (!PyArg_ParseTuple(args, "Os", &obj, &path)) return NULL;

    PyObject *seq = NULL;
    if (PyObject_TypeCheck(obj, &TensorType)) {
        const tc_tensor_nd *single[] = {((TensorObject *)obj)->tensor};
        if (!tc_save_checkpoint(single, 1, path)) {
            PyErr_SetString(PyExc_IOError, "no se pudo guardar el checkpoint");
            return NULL;
        }
        Py_RETURN_NONE;
    }
    seq = PySequence_Fast(obj, "se esperaba un Tensor o una secuencia de Tensors");
    if (!seq) return NULL;
    const Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    const tc_tensor_nd **tensors =
        (const tc_tensor_nd **)malloc((size_t)(n > 0 ? n : 1) * sizeof(*tensors));
    if (!tensors) {
        Py_DECREF(seq);
        return PyErr_NoMemory();
    }
    int valid = 1;
    for (Py_ssize_t i = 0; i < n; ++i) {
        tensors[i] = as_tensor(PySequence_Fast_GET_ITEM(seq, i));
        if (!tensors[i]) {
            valid = 0;
            break;
        }
    }
    const int saved =
        valid && tc_save_checkpoint(tensors, (size_t)n, path);
    free(tensors);
    Py_DECREF(seq);
    if (!saved) {
        if (!PyErr_Occurred())
            PyErr_SetString(PyExc_IOError, "no se pudo guardar el checkpoint");
        return NULL;
    }
    Py_RETURN_NONE;
}

/* Carga un tensor único o un checkpoint; devuelve Tensor o lista de Tensors. */
static PyObject *module_load(PyObject *self, PyObject *args,
                             PyObject *kwargs) {
    (void)self;
    static char *names[] = {"path", "requires_grad", NULL};
    const char *path;
    int requires_grad = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "s|p", names, &path,
                                     &requires_grad))
        return NULL;

    char magic[8];
    FILE *file = fopen(path, "rb");
    if (!file) {
        PyErr_SetString(PyExc_FileNotFoundError, path);
        return NULL;
    }
    const size_t got = fread(magic, 1, sizeof(magic), file);
    fclose(file);

    if (got == sizeof(magic) && memcmp(magic, "TCND0001", 8) == 0)
        return (PyObject *)tensor_wrap(tc_tensor_nd_load(path, requires_grad));
    if (got == sizeof(magic) && memcmp(magic, "TCKP0001", 8) == 0) {
        size_t count = 0;
        tc_tensor_nd **loaded = tc_load_checkpoint(path, &count, requires_grad);
        if (!loaded) {
            PyErr_SetString(PyExc_RuntimeError, "archivo de checkpoint inválido");
            return NULL;
        }
        PyObject *list = PyList_New((Py_ssize_t)count);
        if (!list) {
            tc_free_checkpoint(loaded, count);
            return NULL;
        }
        for (size_t i = 0; i < count; ++i) {
            TensorObject *item = tensor_wrap(loaded[i]);
            if (!item) {
                /* tensor_wrap ya liberó loaded[i] ante fallo. */
                for (size_t j = i + 1; j < count; ++j)
                    tc_tensor_nd_free(loaded[j]);
                free(loaded);
                Py_DECREF(list);
                return NULL;
            }
            PyList_SET_ITEM(list, (Py_ssize_t)i, (PyObject *)item);
        }
        free(loaded);
        return list;
    }
    PyErr_SetString(PyExc_RuntimeError, "archivo no reconocible como tensorc");
    return NULL;
}

/* Definida más abajo; declaración anticipada para la tabla de métodos. */
static PyObject *module_sinusoidal_positions(PyObject *self, PyObject *args);

/* Backend CUDA: consulta sin #ifdef; sin el backend devuelven False/-1. */
static PyObject *module_cuda_available(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    return PyBool_FromLong(tc_cuda_available());
}

static PyObject *module_metal_available(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    return PyBool_FromLong(tc_metal_available());
}

static PyObject *module_cuda_set_device(PyObject *self, PyObject *args) {
    int device;
    (void)self;
    if (!PyArg_ParseTuple(args, "i", &device)) return NULL;
    return PyBool_FromLong(tc_cuda_set_device(device));
}

static PyObject *module_cuda_device(PyObject *self, PyObject *args) {
    (void)self;
    (void)args;
    return PyLong_FromLong(tc_cuda_device());
}

static PyObject *module_preprocess_mnist_images(PyObject *self,
                                               PyObject *args) {
    (void)self;
    PyObject *images_obj;
    if (!PyArg_ParseTuple(args, "O", &images_obj)) return NULL;
    Py_buffer view;
    if (PyObject_GetBuffer(images_obj, &view,
                           PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | PyBUF_ND) < 0)
        return NULL;
    const char *format = view.format;
    if (format && (*format == '@' || *format == '=' || *format == '<' ||
                   *format == '>' || *format == '!')) ++format;
    if (view.ndim != 3 || view.itemsize != 1 || !format || *format != 'B' ||
        !view.shape || view.shape[0] <= 0 || view.shape[1] <= 0 ||
        view.shape[2] <= 0) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_TypeError,
                        "images debe ser un array uint8 contiguo [N, alto, ancho]");
        return NULL;
    }
    const size_t n = (size_t)view.shape[0];
    const size_t height = (size_t)view.shape[1];
    const size_t width = (size_t)view.shape[2];
    if (n > SIZE_MAX / height || n * height > SIZE_MAX / width ||
        n * height * width > SIZE_MAX / sizeof(float) ||
        n * height * width != (size_t)view.len) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_OverflowError, "images es demasiado grande o inválido");
        return NULL;
    }
    const size_t count = n * height * width;
    const uint8_t *source = (const uint8_t *)view.buf;
    const size_t shape[] = {n, 1, height, width};
    tc_tensor_nd *tensor = NULL;
    float *converted = NULL;
    Py_BEGIN_ALLOW_THREADS
    tensor = tc_tensor_nd_create(shape, 4, 0);
    converted = tensor ? tc_tensor_nd_data(tensor) : NULL;
    if (converted)
    for (size_t i = 0; i < count; ++i)
        converted[i] = (float)source[i] * (1.0f / 255.0f);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&view);
    if (!tensor || !converted) {
        tc_tensor_nd_free(tensor);
        PyErr_SetString(PyExc_MemoryError,
                        "no se pudo reservar Tensor para las imágenes");
        return NULL;
    }
    return (PyObject *)tensor_wrap(tensor);
}

static PyMethodDef module_methods[] = {
    {"sinusoidal_positions", (PyCFunction)module_sinusoidal_positions,
     METH_VARARGS,
     "sinusoidal_positions(seq, depth) -> codificación posicional [seq, depth]."},
    {"save", (PyCFunction)module_save, METH_VARARGS,
     "save(tensor_o_lista, path) -> guarda un checkpoint binario."},
    {"load", (PyCFunction)module_load, METH_VARARGS | METH_KEYWORDS,
     "load(path, requires_grad=False) -> Tensor o lista de Tensors."},
    {"cuda_available", (PyCFunction)module_cuda_available, METH_NOARGS,
     "cuda_available() -> True si el paquete se compiló con backend CUDA y hay GPU."},
    {"metal_available", (PyCFunction)module_metal_available, METH_NOARGS,
     "metal_available() -> True si el paquete se compiló con backend Metal y hay GPU."},
    {"cuda_set_device", (PyCFunction)module_cuda_set_device, METH_VARARGS,
     "cuda_set_device(i) -> True si el dispositivo i quedó activo."},
    {"cuda_device", (PyCFunction)module_cuda_device, METH_NOARGS,
     "cuda_device() -> índice del dispositivo activo o -1 sin backend."},
    {"preprocess_mnist_images", (PyCFunction)module_preprocess_mnist_images,
     METH_VARARGS,
     "Convierte imágenes uint8 [N,H,W] a Tensor float32 normalizado [N,1,H,W]."},
    {NULL, NULL, 0, NULL}
};

/* --- Capa densa --- */
typedef struct {
    PyObject_HEAD
    tc_dense_layer *layer;
} DenseLayerObject;

static PyTypeObject DenseLayerType;

static void dense_layer_dealloc(DenseLayerObject *self) {
    tc_dense_layer_free(self->layer);
    PyObject_Del(self);
}

static PyObject *dense_layer_weight(DenseLayerObject *self, void *closure) {
    (void)closure;
    tc_tensor_nd_retain(tc_dense_layer_weight(self->layer));
    return (PyObject *)tensor_wrap(tc_dense_layer_weight(self->layer));
}

static PyObject *dense_layer_bias(DenseLayerObject *self, void *closure) {
    (void)closure;
    tc_tensor_nd_retain(tc_dense_layer_bias(self->layer));
    return (PyObject *)tensor_wrap(tc_dense_layer_bias(self->layer));
}

static PyObject *dense_layer_forward(DenseLayerObject *self, PyObject *args) {
    PyObject *input_obj;
    if (!PyArg_ParseTuple(args, "O", &input_obj)) return NULL;
    tc_tensor_nd *input = as_tensor(input_obj);
    if (!input) return NULL;
    return (PyObject *)tensor_wrap(
        tc_dense_layer_forward(self->layer, input));
}

static PyObject *dense_layer_new(PyTypeObject *type, PyObject *args,
                                 PyObject *kwargs) {
    static char *names[] = {"in_features", "out_features", "seed", NULL};
    unsigned long in_features, out_features, seed = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "kk|k", names, &in_features,
                                     &out_features, &seed))
        return NULL;
    DenseLayerObject *obj = PyObject_New(DenseLayerObject, &DenseLayerType);
    if (!obj) return NULL;
    obj->layer = tc_dense_layer_create(in_features, out_features,
                                       (unsigned int)seed);
    if (!obj->layer) {
        PyObject_Del(obj);
        PyErr_SetString(PyExc_RuntimeError,
                        "no se pudo crear la capa densa");
        return NULL;
    }
    return (PyObject *)obj;
}

static PyMethodDef dense_layer_methods[] = {
    {"forward", (PyCFunction)dense_layer_forward, METH_VARARGS,
     "forward(input) -> matmul + bias"},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef dense_layer_getset[] = {
    {"weight", (getter)dense_layer_weight, NULL, "Trainable weight tensor.",
     NULL},
    {"bias", (getter)dense_layer_bias, NULL, "Trainable bias tensor.", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject DenseLayerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tensorc.DenseLayer",
    .tp_basicsize = sizeof(DenseLayerObject),
    .tp_dealloc = (destructor)dense_layer_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = dense_layer_methods,
    .tp_getset = dense_layer_getset,
    .tp_new = dense_layer_new,
    .tp_doc = "Trainable fully-connected layer.",
};

/* --- Operaciones para secuencias nativas --- */
typedef struct {
    PyObject_HEAD
    size_t height, width;
} NativeOpObject;

static PyTypeObject ReLULayerType;
static PyTypeObject MaxPool2DLayerType;
static PyTypeObject FlattenLayerType;

static void native_op_dealloc(NativeOpObject *self) { PyObject_Del(self); }

static PyObject *native_op_new(PyTypeObject *type, PyObject *args,
                               PyObject *kwargs) {
    (void)kwargs;
    if (type == &MaxPool2DLayerType) {
        Py_ssize_t height, width;
        if (!PyArg_ParseTuple(args, "nn", &height, &width)) return NULL;
        if (!height || !width) {
            PyErr_SetString(PyExc_ValueError, "pool dimensions must be positive");
            return NULL;
        }
        NativeOpObject *self = PyObject_New(NativeOpObject, type);
        if (!self) return NULL;
        self->height = (size_t)height;
        self->width = (size_t)width;
        return (PyObject *)self;
    }
    if (PyTuple_GET_SIZE(args) != 0 || (kwargs && PyDict_Size(kwargs) != 0)) {
        PyErr_SetString(PyExc_TypeError, "this layer takes no arguments");
        return NULL;
    }
    NativeOpObject *self = PyObject_New(NativeOpObject, type);
    if (!self) return NULL;
    self->height = self->width = 0;
    return (PyObject *)self;
}

static PyTypeObject ReLULayerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tensorc.ReLULayer",
    .tp_basicsize = sizeof(NativeOpObject),
    .tp_dealloc = (destructor)native_op_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = native_op_new,
    .tp_doc = "Native ReLU operation for Sequential.",
};

static PyTypeObject MaxPool2DLayerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tensorc.MaxPool2DLayer",
    .tp_basicsize = sizeof(NativeOpObject),
    .tp_dealloc = (destructor)native_op_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = native_op_new,
    .tp_doc = "Native max-pooling operation for Sequential.",
};

static PyTypeObject FlattenLayerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tensorc.FlattenLayer",
    .tp_basicsize = sizeof(NativeOpObject),
    .tp_dealloc = (destructor)native_op_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_new = native_op_new,
    .tp_doc = "Native flatten operation for Sequential.",
};

typedef struct {
    PyObject_HEAD
    tc_lstm_layer *layer;
} LSTMLayerObject;

static PyTypeObject LSTMLayerType;

typedef struct {
    PyObject_HEAD
    tc_transformer_block *block;
} TransformerBlockObject;

static PyTypeObject TransformerBlockType;

typedef enum {
    SEQ_CONV2D,
    SEQ_DENSE,
    SEQ_RELU,
    SEQ_MAXPOOL2D,
    SEQ_FLATTEN,
    SEQ_LSTM,
    SEQ_TRANSFORMER
} SequentialKind;

typedef struct {
    SequentialKind kind;
    PyObject *owner;
    size_t height, width;
} SequentialItem;

typedef struct {
    PyObject_HEAD
    SequentialItem *items;
    size_t count;
    PyObject *params;
    tc_tensor_nd_optimizer *optimizer;
} SequentialObject;

static PyTypeObject SequentialType;

static int sequential_add_param(SequentialObject *self, tc_tensor_nd *param) {
    tc_tensor_nd_retain(param);
    PyObject *wrapped = (PyObject *)tensor_wrap(param);
    if (!wrapped) return -1;
    const int result = PyList_Append(self->params, wrapped);
    Py_DECREF(wrapped);
    return result;
}

static void sequential_dealloc(SequentialObject *self) {
    if (self->items)
        for (size_t i = 0; i < self->count; ++i) Py_XDECREF(self->items[i].owner);
    PyMem_Free(self->items);
    tc_tensor_nd_optimizer_free(self->optimizer);
    Py_XDECREF(self->params);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *sequential_new(PyTypeObject *type, PyObject *args,
                                PyObject *kwargs) {
    static char *names[] = {"layers", NULL};
    PyObject *layers_obj;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O", names, &layers_obj))
        return NULL;
    PyObject *layers = PySequence_Fast(layers_obj, "layers must be a sequence");
    if (!layers) return NULL;
    const Py_ssize_t count = PySequence_Fast_GET_SIZE(layers);
    if (count == 0) {
        Py_DECREF(layers);
        PyErr_SetString(PyExc_ValueError, "layers cannot be empty");
        return NULL;
    }
    SequentialObject *self = (SequentialObject *)type->tp_alloc(type, 0);
    if (!self) {
        Py_DECREF(layers);
        return NULL;
    }
    self->count = (size_t)count;
    self->items = PyMem_Calloc(self->count, sizeof(*self->items));
    self->params = PyList_New(0);
    if (!self->items || !self->params) {
        Py_DECREF(layers);
        Py_DECREF(self);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *layer = PySequence_Fast_GET_ITEM(layers, i);
        SequentialItem *item = &self->items[i];
        if (PyObject_TypeCheck(layer, &LayerType)) {
            LayerObject *conv = (LayerObject *)layer;
            item->kind = SEQ_CONV2D;
            if (sequential_add_param(self, tc_conv2d_layer_kernel(conv->layer)) < 0 ||
                sequential_add_param(self, tc_conv2d_layer_bias(conv->layer)) < 0)
                goto fail;
        } else if (PyObject_TypeCheck(layer, &DenseLayerType)) {
            DenseLayerObject *dense = (DenseLayerObject *)layer;
            item->kind = SEQ_DENSE;
            if (sequential_add_param(self, tc_dense_layer_weight(dense->layer)) < 0 ||
                sequential_add_param(self, tc_dense_layer_bias(dense->layer)) < 0)
                goto fail;
        } else if (PyObject_TypeCheck(layer, &ReLULayerType)) {
            item->kind = SEQ_RELU;
        } else if (PyObject_TypeCheck(layer, &MaxPool2DLayerType)) {
            NativeOpObject *pool = (NativeOpObject *)layer;
            item->kind = SEQ_MAXPOOL2D;
            item->height = pool->height;
            item->width = pool->width;
        } else if (PyObject_TypeCheck(layer, &FlattenLayerType)) {
            item->kind = SEQ_FLATTEN;
        } else if (PyObject_TypeCheck(layer, &LSTMLayerType)) {
            LSTMLayerObject *lstm = (LSTMLayerObject *)layer;
            item->kind = SEQ_LSTM;
            if (sequential_add_param(self, tc_lstm_layer_weight_ih(lstm->layer)) < 0 ||
                sequential_add_param(self, tc_lstm_layer_weight_hh(lstm->layer)) < 0 ||
                sequential_add_param(self, tc_lstm_layer_bias(lstm->layer)) < 0)
                goto fail;
        } else if (PyObject_TypeCheck(layer, &TransformerBlockType)) {
            TransformerBlockObject *transformer = (TransformerBlockObject *)layer;
            item->kind = SEQ_TRANSFORMER;
            const size_t param_count =
                tc_transformer_block_param_count(transformer->block);
            for (size_t p = 0; p < param_count; ++p)
                if (sequential_add_param(self,
                        tc_transformer_block_param(transformer->block, p)) < 0)
                    goto fail;
        } else {
            PyErr_SetString(PyExc_TypeError,
                            "Sequential supports Conv2DLayer, DenseLayer, "
                            "ReLULayer, MaxPool2DLayer, FlattenLayer, "
                            "LSTMLayer, and TransformerBlock");
            goto fail;
        }
        Py_INCREF(layer);
        item->owner = layer;
    }
    Py_DECREF(layers);
    if (self->items[self->count - 1].kind != SEQ_DENSE) {
        Py_DECREF(self);
        PyErr_SetString(PyExc_ValueError, "Sequential must end in DenseLayer");
        return NULL;
    }
    return (PyObject *)self;
fail:
    Py_DECREF(layers);
    Py_DECREF(self);
    return NULL;
}

static tc_tensor_nd *sequential_forward_tensor(SequentialObject *self,
                                               const tc_tensor_nd *input) {
    tc_tensor_nd *owned = NULL;
    const tc_tensor_nd *current = input;
    for (size_t i = 0; i < self->count; ++i) {
        SequentialItem *item = &self->items[i];
        tc_tensor_nd *next = NULL;
        switch (item->kind) {
        case SEQ_CONV2D:
            next = tc_conv2d_layer_forward(((LayerObject *)item->owner)->layer,
                                           current);
            break;
        case SEQ_DENSE:
            next = tc_dense_layer_forward(((DenseLayerObject *)item->owner)->layer,
                                          current);
            break;
        case SEQ_RELU:
            next = tc_tensor_nd_relu(current);
            break;
        case SEQ_MAXPOOL2D:
            next = tc_tensor_nd_maxpool2d(current, item->height, item->width);
            break;
        case SEQ_FLATTEN: {
            const size_t n = tc_tensor_nd_shape(current)[0];
            if (!n) break;
            const size_t shape[] = {n, tc_tensor_nd_numel(current) / n};
            next = tc_tensor_nd_reshape_to(current, shape, 2);
            break;
        }
        case SEQ_LSTM: {
            const size_t time_major_axes[] = {1, 0, 2};
            tc_tensor_nd *time_major =
                tc_tensor_nd_permute(current, time_major_axes, 3);
            tc_tensor_nd *output = time_major
                ? tc_lstm_layer_forward(
                      ((LSTMLayerObject *)item->owner)->layer, time_major)
                : NULL;
            tc_tensor_nd_free(time_major);
            next = output
                ? tc_tensor_nd_permute(output, time_major_axes, 3)
                : NULL;
            tc_tensor_nd_free(output);
            break;
        }
        case SEQ_TRANSFORMER:
            next = tc_transformer_block_forward(
                ((TransformerBlockObject *)item->owner)->block, current);
            break;
        }
        tc_tensor_nd_free(owned);
        if (!next) return NULL;
        owned = next;
        current = owned;
    }
    return owned;
}

static PyObject *sequential_forward(SequentialObject *self, PyObject *args) {
    PyObject *input_obj;
    if (!PyArg_ParseTuple(args, "O", &input_obj)) return NULL;
    tc_tensor_nd *input = as_tensor(input_obj);
    if (!input) return NULL;
    return (PyObject *)tensor_wrap(sequential_forward_tensor(self, input));
}

static PyObject *sequential_get_params(SequentialObject *self, void *closure) {
    (void)closure;
    return PyList_GetSlice(self->params, 0, PyList_GET_SIZE(self->params));
}

static uint32_t sequential_rng(uint32_t *state) {
    uint32_t value = *state ? *state : 1u;
    value ^= value << 13;
    value ^= value >> 17;
    value ^= value << 5;
    *state = value;
    return value;
}

static int buffer_is_int32(const Py_buffer *view) {
    const char *format = view->format;
    if (!format) return 0;
    if (*format == '@' || *format == '=' || *format == '<' ||
        *format == '>' || *format == '!') ++format;
    return *format == 'i' && view->itemsize == (Py_ssize_t)sizeof(int32_t);
}

static size_t sequential_output_width(SequentialObject *self) {
    DenseLayerObject *last = (DenseLayerObject *)self->items[self->count - 1].owner;
    return tc_tensor_nd_shape(tc_dense_layer_bias(last->layer))[1];
}

static PyObject *sequential_fit(SequentialObject *self, const tc_tensor_nd *x,
                                PyObject *labels_obj, Py_ssize_t classes_arg,
                                const tc_tensor_nd *regression_target,
                                Py_ssize_t epochs_arg, Py_ssize_t batch_arg,
                                double learning_rate, int shuffle,
                                unsigned long seed) {
    const size_t ndim = tc_tensor_nd_ndim(x);
    const size_t *shape = tc_tensor_nd_shape(x);
    const size_t n = ndim ? shape[0] : 0;
    const size_t numel = tc_tensor_nd_numel(x);
    if (ndim < 2 || ndim > 8 || n == 0 ||
        (!regression_target && classes_arg < 2) ||
        epochs_arg <= 0 || batch_arg <= 0 || !(learning_rate > 0.0) ||
        !isfinite(learning_rate) || n > SIZE_MAX / sizeof(size_t)) {
        PyErr_SetString(PyExc_ValueError, regression_target
            ? "invalid native regressor input or options"
            : "invalid native classifier input or options");
        return NULL;
    }
    const size_t width = sequential_output_width(self);
    Py_buffer labels_view = {0};
    const int32_t *labels = NULL;
    const float *target_data = NULL;
    if (regression_target) {
        const size_t target_ndim = tc_tensor_nd_ndim(regression_target);
        const size_t *target_shape = tc_tensor_nd_shape(regression_target);
        if ((target_ndim != 1 && target_ndim != 2) || target_shape[0] != n) {
            PyErr_SetString(PyExc_ValueError, "expected one target row per sample");
            return NULL;
        }
        if ((target_ndim == 1 ? 1 : target_shape[1]) != width) {
            PyErr_SetString(PyExc_ValueError, "targets do not match final DenseLayer");
            return NULL;
        }
        target_data = tc_tensor_nd_const_data(regression_target);
        if (!target_data) {
            PyErr_SetString(PyExc_RuntimeError, "could not read native regression targets");
            return NULL;
        }
    } else {
        if (width != (size_t)classes_arg) {
            PyErr_SetString(PyExc_ValueError, "classes do not match final DenseLayer");
            return NULL;
        }
        if (PyObject_GetBuffer(labels_obj, &labels_view,
                               PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
            return NULL;
        if (!buffer_is_int32(&labels_view) ||
            labels_view.len != (Py_ssize_t)n * (Py_ssize_t)sizeof(int32_t)) {
            PyBuffer_Release(&labels_view);
            PyErr_SetString(PyExc_TypeError, "native labels must be contiguous int32 with one label per row");
            return NULL;
        }
        labels = (const int32_t *)labels_view.buf;
        for (size_t i = 0; i < n; ++i) {
            if (labels[i] < 0 || labels[i] >= classes_arg) {
                PyBuffer_Release(&labels_view);
                PyErr_SetString(PyExc_ValueError, "encoded label is outside classes range");
                return NULL;
            }
        }
    }
    const size_t sample_size = numel / n;
    const size_t batch_size = (size_t)batch_arg < n ? (size_t)batch_arg : n;
    if (!sample_size || sample_size > SIZE_MAX / batch_size / sizeof(float) ||
        width > SIZE_MAX / batch_size / sizeof(float)) {
        PyBuffer_Release(&labels_view);
        PyErr_SetString(PyExc_OverflowError, "native batch is too large");
        return NULL;
    }
    size_t *order = (size_t *)malloc(n * sizeof(size_t));
    float *batch_data = (float *)malloc(batch_size * sample_size * sizeof(float));
    float *targets = (float *)malloc(batch_size * width * sizeof(float));
    float *epoch_losses = (float *)calloc((size_t)epochs_arg, sizeof(float));
    const size_t param_count = (size_t)PyList_GET_SIZE(self->params);
    tc_tensor_nd **params = (tc_tensor_nd **)malloc(param_count * sizeof(*params));
    if (!order || !batch_data || !targets || !epoch_losses || !params) {
        free(order); free(batch_data); free(targets); free(epoch_losses); free(params);
        PyBuffer_Release(&labels_view);
        return PyErr_NoMemory();
    }
    for (size_t i = 0; i < param_count; ++i)
        params[i] = ((TensorObject *)PyList_GET_ITEM(self->params, (Py_ssize_t)i))->tensor;
    if (!self->optimizer)
        self->optimizer = tc_tensor_nd_optimizer_adam(
            params, param_count, (float)learning_rate);
    else
        tc_tensor_nd_optimizer_set_lr(self->optimizer, (float)learning_rate);
    if (!self->optimizer) {
        free(order); free(batch_data); free(targets); free(epoch_losses); free(params);
        PyBuffer_Release(&labels_view);
        PyErr_SetString(PyExc_RuntimeError, "could not create native Adam optimizer");
        return NULL;
    }
    const float *x_data = tc_tensor_nd_const_data(x);
    int ok = x_data != NULL;
    uint32_t rng = (uint32_t)seed;
    Py_BEGIN_ALLOW_THREADS
    for (size_t epoch = 0; ok && epoch < (size_t)epochs_arg; ++epoch) {
        for (size_t i = 0; i < n; ++i) order[i] = i;
        if (shuffle) {
            for (size_t i = n; i > 1; --i) {
                const size_t j = sequential_rng(&rng) % i;
                const size_t tmp = order[i - 1];
                order[i - 1] = order[j];
                order[j] = tmp;
            }
        }
        float total_loss = 0.0f;
        size_t seen = 0;
        for (size_t start = 0; ok && start < n; start += batch_size) {
            const size_t count = n - start < batch_size ? n - start : batch_size;
            if (!regression_target) memset(targets, 0, count * width * sizeof(float));
            for (size_t row = 0; row < count; ++row) {
                const size_t source = order[start + row];
                memcpy(batch_data + row * sample_size,
                       x_data + source * sample_size,
                       sample_size * sizeof(float));
                if (regression_target) {
                    memcpy(targets + row * width, target_data + source * width,
                           width * sizeof(float));
                } else {
                    targets[row * width + (size_t)labels[source]] = 1.0f;
                }
            }
            size_t input_shape[8];
            memcpy(input_shape, shape, ndim * sizeof(size_t));
            input_shape[0] = count;
            const size_t target_shape[] = {count, width};
            tc_tensor_nd *input = tc_tensor_nd_from_data(input_shape, ndim,
                                                         batch_data, 0);
            tc_tensor_nd *target = tc_tensor_nd_from_data(target_shape, 2,
                                                          targets, 0);
            tc_tensor_nd *prediction = input ? sequential_forward_tensor(self, input) : NULL;
            tc_tensor_nd *probabilities = !regression_target && prediction
                ? tc_tensor_nd_softmax(prediction) : NULL;
            tc_tensor_nd *loss = regression_target
                ? tc_tensor_nd_mse_loss(prediction, target)
                : (probabilities ? tc_tensor_nd_cross_entropy(probabilities, target) : NULL);
            ok = loss &&
                 tc_tensor_nd_backward(loss) &&
                 tc_tensor_nd_optimizer_step(self->optimizer);
            if (ok) {
                const float *loss_data = tc_tensor_nd_const_data(loss);
                ok = loss_data != NULL;
                if (ok) total_loss += loss_data[0] * (float)count;
                if (ok) seen += count;
            }
            tc_tensor_nd_free(loss);
            tc_tensor_nd_free(probabilities);
            tc_tensor_nd_free(prediction);
            tc_tensor_nd_free(target);
            tc_tensor_nd_free(input);
        }
        if (ok && seen) epoch_losses[epoch] = total_loss / (float)seen;
        else ok = 0;
    }
    Py_END_ALLOW_THREADS
    free(order); free(batch_data); free(targets); free(params);
    PyBuffer_Release(&labels_view);
    if (!ok) {
        free(epoch_losses);
        PyErr_SetString(PyExc_RuntimeError, "native C training step failed");
        return NULL;
    }
    PyObject *losses = PyList_New(epochs_arg);
    if (!losses) { free(epoch_losses); return NULL; }
    for (Py_ssize_t i = 0; i < epochs_arg; ++i) {
        PyObject *value = PyFloat_FromDouble(epoch_losses[i]);
        if (!value) {
            Py_DECREF(losses);
            free(epoch_losses);
            return NULL;
        }
        PyList_SET_ITEM(losses, i, value);
    }
    free(epoch_losses);
    return losses;
}

static PyObject *sequential_fit_classifier(SequentialObject *self,
                                           PyObject *args,
                                           PyObject *kwargs) {
    static char *names[] = {"x", "labels", "classes", "epochs",
                            "batch_size", "learning_rate", "shuffle",
                            "seed", NULL};
    PyObject *x_obj, *labels;
    Py_ssize_t classes, epochs, batch_size;
    double learning_rate;
    int shuffle;
    unsigned long seed;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOnnndpk", names,
                                     &x_obj, &labels, &classes, &epochs,
                                     &batch_size, &learning_rate, &shuffle, &seed))
        return NULL;
    const tc_tensor_nd *x = as_tensor(x_obj);
    return x ? sequential_fit(self, x, labels, classes, NULL,
                              epochs, batch_size, learning_rate, shuffle, seed) : NULL;
}

static PyObject *sequential_fit_regressor(SequentialObject *self,
                                          PyObject *args,
                                          PyObject *kwargs) {
    static char *names[] = {"x", "targets", "epochs", "batch_size",
                            "learning_rate", "shuffle", "seed", NULL};
    PyObject *x_obj, *target_obj;
    Py_ssize_t epochs, batch_size;
    double learning_rate;
    int shuffle;
    unsigned long seed;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OOnndpk", names,
                                     &x_obj, &target_obj, &epochs,
                                     &batch_size, &learning_rate, &shuffle, &seed))
        return NULL;
    const tc_tensor_nd *x = as_tensor(x_obj);
    if (!x) return NULL;
    const tc_tensor_nd *target = as_tensor(target_obj);
    if (!target) return NULL;
    if (learning_rate > FLT_MAX || !(learning_rate > 0.0) ||
        (float)learning_rate == 0.0f) {
        PyErr_SetString(PyExc_ValueError, "learning_rate must be a positive float32");
        return NULL;
    }
    return sequential_fit(self, x, NULL, 0, target,
                          epochs, batch_size, learning_rate, shuffle, seed);
}

static PyObject *sequential_predict_output(SequentialObject *self, PyObject *args,
                                          PyObject *kwargs, int apply_softmax) {
    static char *names[] = {"x", "batch_size", NULL};
    PyObject *x_obj;
    Py_ssize_t batch_arg = 256;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|n", names,
                                     &x_obj, &batch_arg)) return NULL;
    tc_tensor_nd *x = as_tensor(x_obj);
    if (!x) return NULL;
    const size_t ndim = tc_tensor_nd_ndim(x);
    const size_t *shape = tc_tensor_nd_shape(x);
    const size_t n = ndim ? shape[0] : 0;
    const size_t numel = tc_tensor_nd_numel(x);
    const size_t width = sequential_output_width(self);
    if (ndim < 2 || ndim > 8 || n == 0 || batch_arg <= 0 ||
        width > SIZE_MAX / n / sizeof(float)) {
        PyErr_SetString(PyExc_ValueError, "invalid native prediction input");
        return NULL;
    }
    const size_t sample_size = numel / n;
    const size_t batch_size = (size_t)batch_arg < n ? (size_t)batch_arg : n;
    if (!sample_size || sample_size > SIZE_MAX / batch_size / sizeof(float)) {
        PyErr_SetString(PyExc_OverflowError, "native prediction batch is too large");
        return NULL;
    }
    float *batch_data = (float *)malloc(batch_size * sample_size * sizeof(float));
    float *output = (float *)malloc(n * width * sizeof(float));
    if (!batch_data || !output) {
        free(batch_data); free(output);
        return PyErr_NoMemory();
    }
    const float *x_data = tc_tensor_nd_const_data(x);
    int ok = x_data != NULL;
    Py_BEGIN_ALLOW_THREADS
    for (size_t start = 0; ok && start < n; start += batch_size) {
        const size_t count = n - start < batch_size ? n - start : batch_size;
        memcpy(batch_data, x_data + start * sample_size,
               count * sample_size * sizeof(float));
        size_t input_shape[8];
        memcpy(input_shape, shape, ndim * sizeof(size_t));
        input_shape[0] = count;
        tc_tensor_nd *input = tc_tensor_nd_from_data(input_shape, ndim,
                                                     batch_data, 0);
        tc_tensor_nd *prediction = input ? sequential_forward_tensor(self, input) : NULL;
        if (apply_softmax && prediction) {
            tc_tensor_nd *probabilities = tc_tensor_nd_softmax(prediction);
            tc_tensor_nd_free(prediction);
            prediction = probabilities;
        }
        const float *values = tc_tensor_nd_const_data(prediction);
        ok = values && tc_tensor_nd_numel(prediction) == count * width;
        if (ok) memcpy(output + start * width, values,
                       count * width * sizeof(float));
        tc_tensor_nd_free(prediction);
        tc_tensor_nd_free(input);
    }
    Py_END_ALLOW_THREADS
    free(batch_data);
    if (!ok) {
        free(output);
        PyErr_SetString(PyExc_RuntimeError, "native C prediction failed");
        return NULL;
    }
    const size_t out_shape[] = {n, width};
    tc_tensor_nd *result = tc_tensor_nd_from_data(out_shape, 2, output, 0);
    free(output);
    return (PyObject *)tensor_wrap(result);
}

static PyObject *sequential_predict(SequentialObject *self, PyObject *args,
                                    PyObject *kwargs) {
    return sequential_predict_output(self, args, kwargs, 0);
}

static PyObject *sequential_predict_proba(SequentialObject *self, PyObject *args,
                                          PyObject *kwargs) {
    return sequential_predict_output(self, args, kwargs, 1);
}

static PyMethodDef sequential_methods[] = {
    {"forward", (PyCFunction)sequential_forward, METH_VARARGS,
     "Run the native C forward pass."},
    {"_fit_classifier", (PyCFunction)sequential_fit_classifier,
     METH_VARARGS | METH_KEYWORDS, "Train in C with cross-entropy and Adam."},
    {"_fit_regressor", (PyCFunction)sequential_fit_regressor,
     METH_VARARGS | METH_KEYWORDS, "Train in C with MSE and Adam."},
    {"predict", (PyCFunction)sequential_predict,
     METH_VARARGS | METH_KEYWORDS, "Predict raw outputs in C."},
    {"predict_proba", (PyCFunction)sequential_predict_proba,
     METH_VARARGS | METH_KEYWORDS, "Predict probabilities in C."},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef sequential_getset[] = {
    {"params", (getter)sequential_get_params, NULL, "Trainable tensors.", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject SequentialType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tensorc.Sequential",
    .tp_basicsize = sizeof(SequentialObject),
    .tp_dealloc = (destructor)sequential_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = sequential_methods,
    .tp_getset = sequential_getset,
    .tp_new = sequential_new,
    .tp_doc = "Sequential TensorC layers executed by the native C core.",
};

/* --- Capa LSTM --- */

static void lstm_layer_dealloc(LSTMLayerObject *self) {
    tc_lstm_layer_free(self->layer);
    PyObject_Del(self);
}

static PyObject *lstm_layer_weight_ih(LSTMLayerObject *self, void *closure) {
    (void)closure;
    tc_tensor_nd_retain(tc_lstm_layer_weight_ih(self->layer));
    return (PyObject *)tensor_wrap(tc_lstm_layer_weight_ih(self->layer));
}

static PyObject *lstm_layer_weight_hh(LSTMLayerObject *self, void *closure) {
    (void)closure;
    tc_tensor_nd_retain(tc_lstm_layer_weight_hh(self->layer));
    return (PyObject *)tensor_wrap(tc_lstm_layer_weight_hh(self->layer));
}

static PyObject *lstm_layer_bias(LSTMLayerObject *self, void *closure) {
    (void)closure;
    tc_tensor_nd_retain(tc_lstm_layer_bias(self->layer));
    return (PyObject *)tensor_wrap(tc_lstm_layer_bias(self->layer));
}

/* forward(x): x es [seq, batch, in] (time-major); devuelve [seq, batch, hidden]. */
static PyObject *lstm_layer_forward(LSTMLayerObject *self, PyObject *args) {
    PyObject *input_obj;
    if (!PyArg_ParseTuple(args, "O", &input_obj)) return NULL;
    tc_tensor_nd *input = as_tensor(input_obj);
    if (!input) return NULL;
    return (PyObject *)tensor_wrap(tc_lstm_layer_forward(self->layer, input));
}

static PyObject *lstm_layer_new(PyTypeObject *type, PyObject *args,
                                PyObject *kwargs) {
    static char *names[] = {"in_features", "hidden", "seed", NULL};
    unsigned long in_features, hidden, seed = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "kk|k", names, &in_features,
                                     &hidden, &seed))
        return NULL;
    LSTMLayerObject *obj = PyObject_New(LSTMLayerObject, &LSTMLayerType);
    if (!obj) return NULL;
    obj->layer = tc_lstm_layer_create(in_features, hidden, (unsigned int)seed);
    if (!obj->layer) {
        PyObject_Del(obj);
        PyErr_SetString(PyExc_RuntimeError, "no se pudo crear la capa LSTM");
        return NULL;
    }
    return (PyObject *)obj;
}

static PyMethodDef lstm_layer_methods[] = {
    {"forward", (PyCFunction)lstm_layer_forward, METH_VARARGS,
     "forward(x) con x [seq, batch, in] -> [seq, batch, hidden]"},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef lstm_layer_getset[] = {
    {"weight_ih", (getter)lstm_layer_weight_ih, NULL,
     "Pesos entrada->puertas [4*hidden, in].", NULL},
    {"weight_hh", (getter)lstm_layer_weight_hh, NULL,
     "Pesos oculta->puertas [4*hidden, hidden].", NULL},
    {"bias", (getter)lstm_layer_bias, NULL, "Sesgo de puertas [1, 4*hidden].",
     NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject LSTMLayerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tensorc.LSTMLayer",
    .tp_basicsize = sizeof(LSTMLayerObject),
    .tp_dealloc = (destructor)lstm_layer_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = lstm_layer_methods,
    .tp_getset = lstm_layer_getset,
    .tp_new = lstm_layer_new,
    .tp_doc = "LSTM sobre una secuencia completa [seq, batch, in] "
              "(time-major, h0/c0 en cero).",
};

/* --- Capa Transformer (bloque pre-norm) --- */
static void transformer_block_dealloc(TransformerBlockObject *self) {
    tc_transformer_block_free(self->block);
    PyObject_Del(self);
}

/* forward(x): x es [batch, seq, model_dim]; devuelve la misma forma. */
static PyObject *transformer_block_forward(TransformerBlockObject *self,
                                           PyObject *args) {
    PyObject *input_obj;
    if (!PyArg_ParseTuple(args, "O", &input_obj)) return NULL;
    tc_tensor_nd *input = as_tensor(input_obj);
    if (!input) return NULL;
    return (PyObject *)tensor_wrap(
        tc_transformer_block_forward(self->block, input));
}

/* params: lista de los 8 tensores entrenables (para Adam). */
static PyObject *transformer_block_params(TransformerBlockObject *self,
                                          void *closure) {
    (void)closure;
    const size_t count = tc_transformer_block_param_count(self->block);
    PyObject *list = PyList_New((Py_ssize_t)count);
    if (!list) return NULL;
    for (size_t i = 0; i < count; ++i) {
        tc_tensor_nd_retain(tc_transformer_block_param(self->block, i));
        PyList_SET_ITEM(list, (Py_ssize_t)i,
                        (PyObject *)tensor_wrap(
                            tc_transformer_block_param(self->block, i)));
    }
    return list;
}

static PyObject *transformer_block_new(PyTypeObject *type, PyObject *args,
                                       PyObject *kwargs) {
    static char *names[] = {"model_dim", "ff_dim", "heads", "seed", NULL};
    unsigned long model_dim, ff_dim, heads, seed = 1;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "kkk|k", names, &model_dim,
                                     &ff_dim, &heads, &seed))
        return NULL;
    TransformerBlockObject *obj =
        PyObject_New(TransformerBlockObject, &TransformerBlockType);
    if (!obj) return NULL;
    obj->block = tc_transformer_block_create(model_dim, ff_dim, heads,
                                             (unsigned int)seed);
    if (!obj->block) {
        PyObject_Del(obj);
        PyErr_SetString(PyExc_RuntimeError,
                        "no se pudo crear el bloque transformer "
                        "(model_dim debe ser divisible entre heads)");
        return NULL;
    }
    return (PyObject *)obj;
}

static PyMethodDef transformer_block_methods[] = {
    {"forward", (PyCFunction)transformer_block_forward, METH_VARARGS,
     "forward(x) con x [batch, seq, model_dim] -> misma forma"},
    {NULL, NULL, 0, NULL}
};

static PyGetSetDef transformer_block_getset[] = {
    {"params", (getter)transformer_block_params, NULL,
     "Lista de los 8 tensores entrenables (para Adam).", NULL},
    {NULL, NULL, NULL, NULL, NULL}
};

static PyTypeObject TransformerBlockType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tensorc.TransformerBlock",
    .tp_basicsize = sizeof(TransformerBlockObject),
    .tp_dealloc = (destructor)transformer_block_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = transformer_block_methods,
    .tp_getset = transformer_block_getset,
    .tp_new = transformer_block_new,
    .tp_doc = "Bloque Transformer pre-norm (MHA + residual + FFN + residual).",
};

/* Codificación posicional sinusoidal [seq, depth]. */
static PyObject *module_sinusoidal_positions(PyObject *self, PyObject *args) {
    (void)self;
    unsigned long seq, depth;
    if (!PyArg_ParseTuple(args, "kk", &seq, &depth)) return NULL;
    return (PyObject *)tensor_wrap(
        tc_tensor_nd_sinusoidal_positions((size_t)seq, (size_t)depth));
}

/* --- Optimizador Adam --- */
typedef struct {
    PyObject_HEAD
    tc_tensor_nd_optimizer *optimizer;
} OptimizerObject;

static PyTypeObject OptimizerType;

static void optimizer_dealloc(OptimizerObject *self) {
    tc_tensor_nd_optimizer_free(self->optimizer);
    PyObject_Del(self);
}

static PyObject *optimizer_step(OptimizerObject *self, PyObject *args) {
    (void)args;
    return PyLong_FromLong(
        tc_tensor_nd_optimizer_step(self->optimizer));
}

static PyObject *optimizer_set_lr(OptimizerObject *self, PyObject *args) {
    float learning_rate;
    if (!PyArg_ParseTuple(args, "f", &learning_rate)) return NULL;
    tc_tensor_nd_optimizer_set_lr(self->optimizer, learning_rate);
    Py_RETURN_NONE;
}

static PyObject *optimizer_new(PyTypeObject *type, PyObject *args,
                               PyObject *kwargs) {
    static char *names[] = {"params", "learning_rate", NULL};
    PyObject *params_obj;
    float learning_rate;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Of", names, &params_obj,
                                     &learning_rate))
        return NULL;
    PyObject *seq = PySequence_Fast(params_obj,
                                    "params debe ser una secuencia de Tensor");
    if (!seq) return NULL;
    const Py_ssize_t count = PySequence_Fast_GET_SIZE(seq);
    tc_tensor_nd **params =
        (tc_tensor_nd **)PyMem_Malloc((size_t)(count > 0 ? count : 1) *
                                      sizeof(*params));
    if (!params) {
        Py_DECREF(seq);
        return PyErr_NoMemory();
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        params[i] = as_tensor(PySequence_Fast_GET_ITEM(seq, i));
        if (!params[i]) {
            PyMem_Free(params);
            Py_DECREF(seq);
            return NULL;
        }
    }
    Py_DECREF(seq);
    OptimizerObject *obj = PyObject_New(OptimizerObject, &OptimizerType);
    if (!obj) {
        PyMem_Free(params);
        return NULL;
    }
    obj->optimizer = tc_tensor_nd_optimizer_adam(
        params, (size_t)count, learning_rate);
    PyMem_Free(params);
    if (!obj->optimizer) {
        PyObject_Del(obj);
        PyErr_SetString(PyExc_RuntimeError,
                        "no se pudo crear el optimizador Adam");
        return NULL;
    }
    return (PyObject *)obj;
}

static PyMethodDef optimizer_methods[] = {
    {"step", (PyCFunction)optimizer_step, METH_NOARGS,
     "Aplica un paso de Adam; devuelve cuántos parámetros se actualizaron."},
    {"set_lr", (PyCFunction)optimizer_set_lr, METH_VARARGS,
     "set_lr(lr) -> cambia el learning rate (warmup, schedules)."},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject OptimizerType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "tensorc.Adam",
    .tp_basicsize = sizeof(OptimizerObject),
    .tp_dealloc = (destructor)optimizer_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_methods = optimizer_methods,
    .tp_new = optimizer_new,
    .tp_doc = "Adam optimizer over a list of parameter tensors.",
};

static struct PyModuleDef tensorc_module = {
    PyModuleDef_HEAD_INIT, "tensorc._tensorc",
    "TensorC: neural network framework in C11 with autograd.", -1,
    module_methods, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__tensorc(void) {
    if (PyType_Ready(&TensorType) < 0) return NULL;
    if (PyType_Ready(&LayerType) < 0) return NULL;
    if (PyType_Ready(&DenseLayerType) < 0) return NULL;
    if (PyType_Ready(&ReLULayerType) < 0) return NULL;
    if (PyType_Ready(&MaxPool2DLayerType) < 0) return NULL;
    if (PyType_Ready(&FlattenLayerType) < 0) return NULL;
    if (PyType_Ready(&SequentialType) < 0) return NULL;
    if (PyType_Ready(&LSTMLayerType) < 0) return NULL;
    if (PyType_Ready(&TransformerBlockType) < 0) return NULL;
    if (PyType_Ready(&OptimizerType) < 0) return NULL;
    PyObject *module = PyModule_Create(&tensorc_module);
    if (!module) return NULL;
    Py_INCREF(&TensorType);
    if (PyModule_AddObject(module, "Tensor", (PyObject *)&TensorType) < 0) {
        Py_DECREF(&TensorType);
        Py_DECREF(module);
        return NULL;
    }
    Py_INCREF(&LayerType);
    if (PyModule_AddObject(module, "Conv2DLayer", (PyObject *)&LayerType) < 0) {
        Py_DECREF(&LayerType);
        Py_DECREF(module);
        return NULL;
    }
    Py_INCREF(&DenseLayerType);
    if (PyModule_AddObject(module, "DenseLayer",
                           (PyObject *)&DenseLayerType) < 0) {
        Py_DECREF(&DenseLayerType);
        Py_DECREF(module);
        return NULL;
    }
    Py_INCREF(&ReLULayerType);
    if (PyModule_AddObject(module, "ReLULayer",
                           (PyObject *)&ReLULayerType) < 0) {
        Py_DECREF(&ReLULayerType);
        Py_DECREF(module);
        return NULL;
    }
    Py_INCREF(&MaxPool2DLayerType);
    if (PyModule_AddObject(module, "MaxPool2DLayer",
                           (PyObject *)&MaxPool2DLayerType) < 0) {
        Py_DECREF(&MaxPool2DLayerType);
        Py_DECREF(module);
        return NULL;
    }
    Py_INCREF(&FlattenLayerType);
    if (PyModule_AddObject(module, "FlattenLayer",
                           (PyObject *)&FlattenLayerType) < 0) {
        Py_DECREF(&FlattenLayerType);
        Py_DECREF(module);
        return NULL;
    }
    Py_INCREF(&SequentialType);
    if (PyModule_AddObject(module, "Sequential",
                           (PyObject *)&SequentialType) < 0) {
        Py_DECREF(&SequentialType);
        Py_DECREF(module);
        return NULL;
    }
    Py_INCREF(&LSTMLayerType);
    if (PyModule_AddObject(module, "LSTMLayer",
                           (PyObject *)&LSTMLayerType) < 0) {
        Py_DECREF(&LSTMLayerType);
        Py_DECREF(module);
        return NULL;
    }
    Py_INCREF(&TransformerBlockType);
    if (PyModule_AddObject(module, "TransformerBlock",
                           (PyObject *)&TransformerBlockType) < 0) {
        Py_DECREF(&TransformerBlockType);
        Py_DECREF(module);
        return NULL;
    }
    Py_INCREF(&OptimizerType);
    if (PyModule_AddObject(module, "Adam", (PyObject *)&OptimizerType) < 0) {
        Py_DECREF(&OptimizerType);
        Py_DECREF(module);
        return NULL;
    }
    return module;
}
