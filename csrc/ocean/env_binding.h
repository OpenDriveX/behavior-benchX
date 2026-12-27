/*
 * Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
 * SPDX-License-Identifier: AGPL-3.0
 *
 * This source code is derived from PufferDrive V2.0
 * (https://github.com/Emerge-Lab/PufferDrive/)
 * Copyright (c) 2026 PufferDrive, licensed under the MIT license.
 */

#include "env_config.h"
#include <Python.h>
#include <numpy/arrayobject.h>

#ifdef _OPENMP
#include <omp.h>
#endif

// Forward declarations for env-specific functions supplied by user
static int my_log(PyObject *dict, Log *log);
static int my_init(Env *env, PyObject *args, PyObject *kwargs);

static PyObject *my_shared(PyObject *self, PyObject *args, PyObject *kwargs);
#ifndef MY_SHARED
static PyObject *my_shared(PyObject *self, PyObject *args, PyObject *kwargs) { return NULL; }
#endif

static PyObject *my_get(PyObject *dict, Env *env);
#ifndef MY_GET
static PyObject *my_get(PyObject *dict, Env *env) { return NULL; }
#endif

static int my_put(Env *env, PyObject *args, PyObject *kwargs);
#ifndef MY_PUT
static int my_put(Env *env, PyObject *args, PyObject *kwargs) { return 0; }
#endif

#ifndef MY_METHODS
#define MY_METHODS {NULL, NULL, 0, NULL}
#endif

static Env *unpack_env(PyObject *args) {
    PyObject *handle_obj = PyTuple_GetItem(args, 0);
    if (!PyObject_TypeCheck(handle_obj, &PyLong_Type)) {
        PyErr_SetString(PyExc_TypeError, "env_handle must be an integer");
        return NULL;
    }

    Env *env = (Env *)PyLong_AsVoidPtr(handle_obj);
    if (!env) {
        PyErr_SetString(PyExc_ValueError, "Invalid env handle");
        return NULL;
    }

    return env;
}

// Python function to initialize the environment
static PyObject *env_init(PyObject *self, PyObject *args, PyObject *kwargs) {
    if (PyTuple_Size(args) != 6) {
        PyErr_SetString(PyExc_TypeError, "Environment requires 5 arguments");
        return NULL;
    }

    Env *env = (Env *)calloc(1, sizeof(Env));
    if (!env) {
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate environment");
        return NULL;
    }

    PyObject *obs = PyTuple_GetItem(args, 0);
    if (!PyObject_TypeCheck(obs, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Observations must be a NumPy array");
        return NULL;
    }
    PyArrayObject *observations = (PyArrayObject *)obs;
    if (!PyArray_ISCONTIGUOUS(observations)) {
        PyErr_SetString(PyExc_ValueError, "Observations must be contiguous");
        return NULL;
    }
    env->observations = PyArray_DATA(observations);

    PyObject *act = PyTuple_GetItem(args, 1);
    if (!PyObject_TypeCheck(act, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Actions must be a NumPy array");
        return NULL;
    }
    PyArrayObject *actions = (PyArrayObject *)act;
    if (!PyArray_ISCONTIGUOUS(actions)) {
        PyErr_SetString(PyExc_ValueError, "Actions must be contiguous");
        return NULL;
    }
    env->actions = PyArray_DATA(actions);
    if (PyArray_ITEMSIZE(actions) == sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "Action tensor passed as float64 (pass np.float32 buffer)");
        return NULL;
    }

    PyObject *rew = PyTuple_GetItem(args, 2);
    if (!PyObject_TypeCheck(rew, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Rewards must be a NumPy array");
        return NULL;
    }
    PyArrayObject *rewards = (PyArrayObject *)rew;
    if (!PyArray_ISCONTIGUOUS(rewards)) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be contiguous");
        return NULL;
    }
    if (PyArray_NDIM(rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be 1D");
        return NULL;
    }
    env->rewards = PyArray_DATA(rewards);

    PyObject *term = PyTuple_GetItem(args, 3);
    if (!PyObject_TypeCheck(term, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Terminals must be a NumPy array");
        return NULL;
    }
    PyArrayObject *terminals = (PyArrayObject *)term;
    if (!PyArray_ISCONTIGUOUS(terminals)) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be contiguous");
        return NULL;
    }
    if (PyArray_NDIM(terminals) != 1) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be 1D");
        return NULL;
    }
    env->terminals = PyArray_DATA(terminals);

    PyObject *trunc = PyTuple_GetItem(args, 4);
    if (!PyObject_TypeCheck(trunc, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Truncations must be a NumPy array");
        return NULL;
    }
    PyArrayObject *truncations = (PyArrayObject *)trunc;
    if (!PyArray_ISCONTIGUOUS(truncations)) {
        PyErr_SetString(PyExc_ValueError, "Truncations must be contiguous");
        return NULL;
    }
    if (PyArray_NDIM(truncations) != 1) {
        PyErr_SetString(PyExc_ValueError, "Truncations must be 1D");
        return NULL;
    }
    env->truncations = PyArray_DATA(truncations);

    PyObject *seed_arg = PyTuple_GetItem(args, 5);
    if (!PyObject_TypeCheck(seed_arg, &PyLong_Type)) {
        PyErr_SetString(PyExc_TypeError, "seed must be an integer");
        return NULL;
    }
    int seed = PyLong_AsLong(seed_arg);

    // Assumes each process has the same number of environments
    srand(seed);

    // If kwargs is NULL, create a new dictionary
    if (kwargs == NULL) {
        kwargs = PyDict_New();
    } else {
        Py_INCREF(kwargs); // We need to increment the reference since we'll be modifying it
    }

    // Add the seed to kwargs
    PyObject *py_seed = PyLong_FromLong(seed);
    if (PyDict_SetItemString(kwargs, "seed", py_seed) < 0) {
        PyErr_SetString(PyExc_RuntimeError, "Failed to set seed in kwargs");
        Py_DECREF(py_seed);
        Py_DECREF(kwargs);
        return NULL;
    }
    Py_DECREF(py_seed);

    PyObject *empty_args = PyTuple_New(0);
    my_init(env, empty_args, kwargs);
    Py_DECREF(empty_args);
    Py_DECREF(kwargs);
    if (PyErr_Occurred()) {
        free(env);
        return NULL;
    }

    return PyLong_FromVoidPtr(env);
}

// Python function to reset the environment
static PyObject *env_reset(PyObject *self, PyObject *args) {
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "env_reset requires 2 arguments");
        return NULL;
    }

    Env *env = unpack_env(args);
    if (!env) {
        return NULL;
    }
    c_reset(env);
    Py_RETURN_NONE;
}

// Python function to step the environment
static PyObject *env_step(PyObject *self, PyObject *args) {
    int num_args = PyTuple_Size(args);
    if (num_args != 1) {
        PyErr_SetString(PyExc_TypeError, "vec_render requires 1 argument");
        return NULL;
    }

    Env *env = unpack_env(args);
    if (!env) {
        return NULL;
    }
    c_step(env);
    Py_RETURN_NONE;
}

// Python function to step the environment
static PyObject *env_render(PyObject *self, PyObject *args) {
    Env *env = unpack_env(args);
    if (!env) {
        return NULL;
    }
    c_render(env);
    Py_RETURN_NONE;
}

// Python function to close the environment
static PyObject *env_close(PyObject *self, PyObject *args) {
    Env *env = unpack_env(args);
    if (!env) {
        return NULL;
    }
    c_close(env);
    free(env);
    Py_RETURN_NONE;
}

static PyObject *env_get(PyObject *self, PyObject *args) {
    Env *env = unpack_env(args);
    if (!env) {
        return NULL;
    }
    PyObject *dict = PyDict_New();
    my_get(dict, env);
    if (PyErr_Occurred()) {
        return NULL;
    }
    return dict;
}

static PyObject *env_put(PyObject *self, PyObject *args, PyObject *kwargs) {
    int num_args = PyTuple_Size(args);
    if (num_args != 1) {
        PyErr_SetString(PyExc_TypeError, "env_put requires 1 positional argument");
        return NULL;
    }

    Env *env = unpack_env(args);
    if (!env) {
        return NULL;
    }

    PyObject *empty_args = PyTuple_New(0);
    my_put(env, empty_args, kwargs);
    Py_DECREF(empty_args);
    if (PyErr_Occurred()) {
        return NULL;
    }

    Py_RETURN_NONE;
}

typedef struct {
    Env **envs;
    int num_envs;
    int num_workers;
} VecEnv;

static VecEnv *unpack_vecenv(PyObject *args) {
    PyObject *handle_obj = PyTuple_GetItem(args, 0);
    if (!PyObject_TypeCheck(handle_obj, &PyLong_Type)) {
        PyErr_SetString(PyExc_TypeError, "env_handle must be an integer");
        return NULL;
    }

    VecEnv *vec = (VecEnv *)PyLong_AsVoidPtr(handle_obj);
    if (!vec) {
        PyErr_SetString(PyExc_ValueError, "Missing or invalid vec env handle");
        return NULL;
    }

    if (vec->num_envs <= 0) {
        PyErr_SetString(PyExc_ValueError, "Missing or invalid vec env handle");
        return NULL;
    }

    return vec;
}

static PyObject *vec_init(PyObject *self, PyObject *args, PyObject *kwargs) {
    if (PyTuple_Size(args) != 7) {
        PyErr_SetString(PyExc_TypeError, "vec_init requires 6 arguments");
        return NULL;
    }

    PyObject *num_envs_arg = PyTuple_GetItem(args, 5);
    if (!PyObject_TypeCheck(num_envs_arg, &PyLong_Type)) {
        PyErr_SetString(PyExc_TypeError, "num_envs must be an integer");
        return NULL;
    }
    int num_envs = PyLong_AsLong(num_envs_arg);
    if (num_envs <= 0) {
        PyErr_SetString(PyExc_TypeError, "num_envs must be greater than 0");
        return NULL;
    }

    PyObject *seed_obj = PyTuple_GetItem(args, 6);
    if (!PyObject_TypeCheck(seed_obj, &PyLong_Type)) {
        PyErr_SetString(PyExc_TypeError, "seed must be an integer");
        return NULL;
    }
    int seed = PyLong_AsLong(seed_obj);

    PyObject *obs = PyTuple_GetItem(args, 0);
    if (!PyObject_TypeCheck(obs, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Observations must be a NumPy array");
        return NULL;
    }
    PyArrayObject *observations = (PyArrayObject *)obs;
    if (!PyArray_ISCONTIGUOUS(observations)) {
        PyErr_SetString(PyExc_ValueError, "Observations must be contiguous");
        return NULL;
    }
    if (PyArray_NDIM(observations) < 2) {
        PyErr_SetString(PyExc_ValueError, "Batched Observations must be at least 2D");
        return NULL;
    }

    PyObject *act = PyTuple_GetItem(args, 1);
    if (!PyObject_TypeCheck(act, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Actions must be a NumPy array");
        return NULL;
    }
    PyArrayObject *actions = (PyArrayObject *)act;
    if (!PyArray_ISCONTIGUOUS(actions)) {
        PyErr_SetString(PyExc_ValueError, "Actions must be contiguous");
        return NULL;
    }
    if (PyArray_ITEMSIZE(actions) == sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "Action tensor passed as float64 (pass np.float32 buffer)");
        return NULL;
    }

    PyObject *rew = PyTuple_GetItem(args, 2);
    if (!PyObject_TypeCheck(rew, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Rewards must be a NumPy array");
        return NULL;
    }
    PyArrayObject *rewards = (PyArrayObject *)rew;
    if (!PyArray_ISCONTIGUOUS(rewards)) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be contiguous");
        return NULL;
    }
    if (PyArray_NDIM(rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be 1D");
        return NULL;
    }

    PyObject *term = PyTuple_GetItem(args, 3);
    if (!PyObject_TypeCheck(term, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Terminals must be a NumPy array");
        return NULL;
    }
    PyArrayObject *terminals = (PyArrayObject *)term;
    if (!PyArray_ISCONTIGUOUS(terminals)) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be contiguous");
        return NULL;
    }
    if (PyArray_NDIM(terminals) != 1) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be 1D");
        return NULL;
    }

    PyObject *trunc = PyTuple_GetItem(args, 4);
    if (!PyObject_TypeCheck(trunc, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Truncations must be a NumPy array");
        return NULL;
    }
    PyArrayObject *truncations = (PyArrayObject *)trunc;
    if (!PyArray_ISCONTIGUOUS(truncations)) {
        PyErr_SetString(PyExc_ValueError, "Truncations must be contiguous");
        return NULL;
    }
    if (PyArray_NDIM(truncations) != 1) {
        PyErr_SetString(PyExc_ValueError, "Truncations must be 1D");
        return NULL;
    }

    VecEnv *vec = (VecEnv *)calloc(1, sizeof(VecEnv));
    if (!vec) {
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate vec env");
        return NULL;
    }
    vec->num_envs = num_envs;
    vec->envs = (Env **)calloc(num_envs, sizeof(Env *));
    if (!vec->envs) {
        free(vec);
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate vec env");
        return NULL;
    }

    // If kwargs is NULL, create a new dictionary
    if (kwargs == NULL) {
        kwargs = PyDict_New();
        if (!kwargs) {
            free(vec->envs);
            free(vec);
            return NULL;
        }
    } else {
        Py_INCREF(kwargs); // We need to increment the reference since we'll be modifying it
    }

    int initialized = 0;
    for (int i = 0; i < num_envs; i++) {
        Env *env = (Env *)calloc(1, sizeof(Env));
        if (!env) {
            PyErr_SetString(PyExc_MemoryError, "Failed to allocate environment");
            goto fail;
        }
        vec->envs[i] = env;

        // // Make sure the log is initialized to 0
        memset(&env->log, 0, sizeof(Log));

        env->observations = (void *)((char *)PyArray_DATA(observations) + i * PyArray_STRIDE(observations, 0));
        env->actions = (void *)((char *)PyArray_DATA(actions) + i * PyArray_STRIDE(actions, 0));
        env->rewards = (void *)((char *)PyArray_DATA(rewards) + i * PyArray_STRIDE(rewards, 0));
        env->terminals = (void *)((char *)PyArray_DATA(terminals) + i * PyArray_STRIDE(terminals, 0));
        env->truncations = (void*)((char*)PyArray_DATA(truncations) + i*PyArray_STRIDE(truncations, 0));

        // Assumes each process has the same number of environments
        int env_seed = i + seed * vec->num_envs;
        srand(env_seed);

        // Add the seed to kwargs for this environment
        PyObject *py_seed = PyLong_FromLong(env_seed);
        if (!py_seed || PyDict_SetItemString(kwargs, "seed", py_seed) < 0) {
            Py_XDECREF(py_seed);
            if (!PyErr_Occurred()) {
                PyErr_SetString(PyExc_RuntimeError, "Failed to set seed in kwargs");
            }
            free(env);
            vec->envs[i] = NULL;
            goto fail;
        }
        Py_DECREF(py_seed);

        PyObject *empty_args = PyTuple_New(0);
        if (!empty_args) {
            free(env);
            vec->envs[i] = NULL;
            goto fail;
        }
        my_init(env, empty_args, kwargs);
        Py_DECREF(empty_args);
        if (PyErr_Occurred()) {
            free(env);
            vec->envs[i] = NULL;
            goto fail;
        }
        initialized = i + 1;
    }

    Py_DECREF(kwargs);
    return PyLong_FromVoidPtr(vec);

fail:
    for (int j = 0; j < initialized; j++) {
        if (vec->envs[j]) {
            c_close(vec->envs[j]);
            free(vec->envs[j]);
        }
    }
    free(vec->envs);
    free(vec);
    Py_DECREF(kwargs);
    return NULL;
}

// Python function to close the environment
static PyObject *vectorize(PyObject *self, PyObject *args) {
    int num_envs = PyTuple_Size(args);
    if (num_envs == 0) {
        PyErr_SetString(PyExc_TypeError, "make_vec requires at least 1 env id");
        return NULL;
    }

    VecEnv *vec = (VecEnv *)calloc(1, sizeof(VecEnv));
    if (!vec) {
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate vec env");
        return NULL;
    }

    vec->envs = (Env **)calloc(num_envs, sizeof(Env *));
    if (!vec->envs) {
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate vec env");
        return NULL;
    }

    vec->num_envs = num_envs;
    for (int i = 0; i < num_envs; i++) {
        PyObject *handle_obj = PyTuple_GetItem(args, i);
        if (!PyObject_TypeCheck(handle_obj, &PyLong_Type)) {
            PyErr_SetString(PyExc_TypeError,
                            "Env ids must be integers. Pass them as separate args with *env_ids, not as a list.");
            return NULL;
        }
        vec->envs[i] = (Env *)PyLong_AsVoidPtr(handle_obj);
    }

    return PyLong_FromVoidPtr(vec);
}

static PyObject *vec_reset(PyObject *self, PyObject *args) {
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_reset requires 2 arguments");
        return NULL;
    }

    VecEnv *vec = unpack_vecenv(args);
    if (!vec) {
        return NULL;
    }

    PyObject *seed_arg = PyTuple_GetItem(args, 1);
    if (!PyObject_TypeCheck(seed_arg, &PyLong_Type)) {
        PyErr_SetString(PyExc_TypeError, "seed must be an integer");
        return NULL;
    }
    int seed = PyLong_AsLong(seed_arg);

#ifdef ENV_IS_RAND_FREE
    int all_rand_free = 1;
    for (int i = 0; i < vec->num_envs; i++) {
        if (!ENV_IS_RAND_FREE(vec->envs[i])) {
            all_rand_free = 0;
            break;
        }
    }
    if (all_rand_free) {
        Py_BEGIN_ALLOW_THREADS
#ifdef BBX_DRIVE_PARALLEL_FOR
        if (vec->num_workers > 1 && vec->num_envs >= 4) {
            BBX_DRIVE_PARALLEL_FOR(vec->num_envs, vec->num_workers, bbx_vec_reset_cb, vec->envs);
        } else
#endif
        {
            for (int i = 0; i < vec->num_envs; i++) {
                c_reset(vec->envs[i]);
            }
        }
        Py_END_ALLOW_THREADS
        Py_RETURN_NONE;
    }
#endif

    for (int i = 0; i < vec->num_envs; i++) {
        // Assumes each process has the same number of environments
        srand(i + seed * vec->num_envs);
        c_reset(vec->envs[i]);
    }
    Py_RETURN_NONE;
}

static PyObject *vec_step(PyObject *self, PyObject *arg) {
    int num_args = PyTuple_Size(arg);
    if (num_args != 1) {
        PyErr_SetString(PyExc_TypeError, "vec_step requires 1 argument");
        return NULL;
    }

    VecEnv *vec = unpack_vecenv(arg);
    if (!vec) {
        return NULL;
    }

    // DISABLED FOR SPS: OpenMP parallel for caused massive thread contention
    // with typical multi-worker training (num_workers × OMP_threads).
    // #ifdef _OPENMP
    // #pragma omp parallel for schedule(dynamic)
    // #endif
#ifdef ENV_IS_RAND_FREE
    int all_rand_free = 1;
    for (int i = 0; i < vec->num_envs; i++) {
        if (!ENV_IS_RAND_FREE(vec->envs[i])) {
            all_rand_free = 0;
            break;
        }
    }
    if (all_rand_free) {
        Py_BEGIN_ALLOW_THREADS
#ifdef BBX_VEC_STEP_PARALLEL_FOR
        if (vec->num_workers > 1 && vec->num_envs >= 4) {
            BBX_VEC_STEP_PARALLEL_FOR(vec->num_envs, vec->num_workers, bbx_vec_step_cb, vec->envs);
        } else
#endif
        {
            for (int i = 0; i < vec->num_envs; i++) {
                c_step(vec->envs[i]);
            }
        }
        Py_END_ALLOW_THREADS
        Py_RETURN_NONE;
    }
#endif
    for (int i = 0; i < vec->num_envs; i++) {
        c_step(vec->envs[i]);
    }
    Py_RETURN_NONE;
}

static PyObject *vec_render(PyObject *self, PyObject *args) {
    int num_args = PyTuple_Size(args);
    if (num_args != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_render requires 2 arguments");
        return NULL;
    }

    VecEnv *vec = (VecEnv *)PyLong_AsVoidPtr(PyTuple_GetItem(args, 0));
    if (!vec) {
        PyErr_SetString(PyExc_ValueError, "Invalid vec_env handle");
        return NULL;
    }

    PyObject *env_id_arg = PyTuple_GetItem(args, 1);
    if (!PyObject_TypeCheck(env_id_arg, &PyLong_Type)) {
        PyErr_SetString(PyExc_TypeError, "env_id must be an integer");
        return NULL;
    }
    int env_id = PyLong_AsLong(env_id_arg);
    if (env_id < 0 || env_id >= vec->num_envs || vec->envs[env_id] == NULL) {
        PyErr_SetString(PyExc_IndexError, "vec_render: env_id out of bounds");
        return NULL;
    }

    c_render(vec->envs[env_id]);
    Py_RETURN_NONE;
}

static int assign_to_dict(PyObject *dict, char *key, float value) {
    PyObject *v = PyFloat_FromDouble(value);
    if (v == NULL) {
        PyErr_SetString(PyExc_TypeError, "Failed to convert log value");
        return 1;
    }
    if (PyDict_SetItemString(dict, key, v) < 0) {
        PyErr_SetString(PyExc_TypeError, "Failed to set log value");
        return 1;
    }
    Py_DECREF(v);
    return 0;
}

static PyObject *vec_log(PyObject *self, PyObject *args) {
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_log requires 2 arguments");
        return NULL;
    }

    VecEnv *vec = unpack_vecenv(args);
    if (!vec) {
        return NULL;
    }

    // Iterates over logs one float at a time. Will break
    // horribly if Log has non-float data.
    PyObject *num_agents_arg = PyTuple_GetItem(args, 1);
    float num_agents = (float)PyLong_AsLong(num_agents_arg);

    Log aggregate = {0};
    int num_keys = sizeof(Log) / sizeof(float);
    for (int i = 0; i < vec->num_envs; i++) {
        Env *env = vec->envs[i];
        for (int j = 0; j < num_keys; j++) {
            ((float *)&aggregate)[j] += ((float *)&env->log)[j];
        }
    }

    PyObject *dict = PyDict_New();

    // Only log if we have at least num_agents worth of data
    if (aggregate.n < num_agents) {
        return dict;
    }

    // Got enough data. Reset logs and return metrics
    for (int i = 0; i < vec->num_envs; i++) {
        Env *env = vec->envs[i];
        for (int j = 0; j < num_keys; j++) {
            ((float *)&env->log)[j] = 0.0f;
        }
    }

    float n = aggregate.n;
    if (n <= 0.0f) {
        return dict;
    }

    // Average across agents
    for (int i = 0; i < num_keys; i++) {
        ((float *)&aggregate)[i] /= n;
    }

    // Compute completion_rate from aggregated counts
    aggregate.completion_rate = (aggregate.goals_sampled_this_episode > 0.0f)
        ? (aggregate.goals_reached_this_episode / aggregate.goals_sampled_this_episode)
        : 0.0f;

    // User populates dict
    my_log(dict, &aggregate);
    assign_to_dict(dict, "n", n);

    return dict;
}

static PyObject* vec_get(PyObject* self, PyObject* args) {
    VecEnv* vec = unpack_vecenv(args);
     if (!vec) {


        PyErr_SetString(PyExc_ValueError, "Invalid VecEnv handle");
        return NULL;
    }

    PyObject* list = PyList_New(vec->num_envs);
    if (!list) return NULL;

    for (int i = 0; i < vec->num_envs; i++) {
        Env* env = vec->envs[i];
        if (!env) {
            Py_INCREF(Py_None);
            PyList_SetItem(list, i, Py_None);
            continue;
        }
        PyObject* dict = PyDict_New();
        if (!dict) { Py_DECREF(list); return NULL; }
        PyObject* res = my_get(dict, env);
        if (res == NULL) {
            Py_DECREF(dict);
            Py_DECREF(list);
            return NULL;
        }
        /* my_get returns the dict (or NULL on error) */
        PyList_SetItem(list, i, dict);
    }

    return list;
}

static PyObject* vec_close(PyObject* self, PyObject* args) {
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) {
        return NULL;
    }

    Py_BEGIN_ALLOW_THREADS
#ifdef BBX_VEC_CLOSE_PARALLEL_FOR
    if (vec->num_workers > 1 && vec->num_envs >= 8) {
        BBX_VEC_CLOSE_PARALLEL_FOR(vec->num_envs, vec->num_workers, bbx_vec_close_cb, vec->envs);
    } else
#endif
    {
        for (int i = 0; i < vec->num_envs; i++) {
            c_close(vec->envs[i]);
            free(vec->envs[i]);
        }
    }
    free(vec->envs);
    free(vec);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

static PyObject *get_global_agent_state(PyObject *self, PyObject *args) {
    if (PyTuple_Size(args) != 9) {
        PyErr_SetString(PyExc_TypeError, "get_global_agent_state requires 9 arguments");
        return NULL;
    }

    Env *env = unpack_env(args);
    if (!env) {
        return NULL;
    }

    Drive *drive = (Drive *)env; // Cast to Drive*

    // Get the numpy arrays from arguments
    PyObject *x_arr = PyTuple_GetItem(args, 1);
    PyObject *y_arr = PyTuple_GetItem(args, 2);
    PyObject *z_arr = PyTuple_GetItem(args, 3);
    PyObject *heading_arr = PyTuple_GetItem(args, 4);
    PyObject *id_arr = PyTuple_GetItem(args, 5);
    PyObject *length_arr = PyTuple_GetItem(args, 6);
    PyObject *width_arr = PyTuple_GetItem(args, 7);
    PyObject *type_arr = PyTuple_GetItem(args, 8);

    if (!PyArray_Check(x_arr) || !PyArray_Check(y_arr) || !PyArray_Check(z_arr) || !PyArray_Check(heading_arr) ||
        !PyArray_Check(id_arr) || !PyArray_Check(length_arr) || !PyArray_Check(width_arr) ||
        !PyArray_Check(type_arr)) {
        PyErr_SetString(PyExc_TypeError, "All output arrays must be NumPy arrays");
        return NULL;
    }

    float *x_data = (float *)PyArray_DATA((PyArrayObject *)x_arr);
    float *y_data = (float *)PyArray_DATA((PyArrayObject *)y_arr);
    float *z_data = (float *)PyArray_DATA((PyArrayObject *)z_arr);
    float *heading_data = (float *)PyArray_DATA((PyArrayObject *)heading_arr);
    int *id_data = (int *)PyArray_DATA((PyArrayObject *)id_arr);
    float *length_data = (float *)PyArray_DATA((PyArrayObject *)length_arr);
    float *width_data = (float *)PyArray_DATA((PyArrayObject *)width_arr);
    int *type_data = (int *)PyArray_DATA((PyArrayObject *)type_arr);

    c_get_global_agent_state(drive, x_data, y_data, z_data, heading_data, id_data, length_data, width_data, type_data);

    Py_RETURN_NONE;
}
#ifdef BBX_DRIVE_PARALLEL_FOR
typedef struct BbxVecGlobalStateCtx {
    Drive **envs;
    const int *offsets;
    float *x_base;
    float *y_base;
    float *z_base;
    float *heading_base;
    int *id_base;
    float *length_base;
    float *width_base;
    int *type_base;
} BbxVecGlobalStateCtx;

static void bbx_vec_global_state_cb(int i, void *ctx_v) {
    BbxVecGlobalStateCtx *c = (BbxVecGlobalStateCtx *)ctx_v;
    int off = c->offsets[i];
    c_get_global_agent_state(
        c->envs[i], &c->x_base[off], &c->y_base[off], &c->z_base[off], &c->heading_base[off],
        &c->id_base[off], &c->length_base[off], &c->width_base[off], &c->type_base[off]);
}
#endif

static PyObject *vec_get_global_agent_state(PyObject *self, PyObject *args) {
    if (PyTuple_Size(args) != 9) {
        PyErr_SetString(PyExc_TypeError, "vec_get_global_agent_state requires 9 arguments");
        return NULL;
    }

    VecEnv *vec = unpack_vecenv(args);
    if (!vec) {
        return NULL;
    }

    // Get the numpy arrays from arguments
    PyObject *x_arr = PyTuple_GetItem(args, 1);
    PyObject *y_arr = PyTuple_GetItem(args, 2);
    PyObject *z_arr = PyTuple_GetItem(args, 3);
    PyObject *heading_arr = PyTuple_GetItem(args, 4);
    PyObject *id_arr = PyTuple_GetItem(args, 5);
    PyObject *length_arr = PyTuple_GetItem(args, 6);
    PyObject *width_arr = PyTuple_GetItem(args, 7);
    PyObject *type_arr = PyTuple_GetItem(args, 8);

    if (!PyArray_Check(x_arr) || !PyArray_Check(y_arr) || !PyArray_Check(z_arr) || !PyArray_Check(heading_arr) ||
        !PyArray_Check(id_arr) || !PyArray_Check(length_arr) || !PyArray_Check(width_arr) ||
        !PyArray_Check(type_arr)) {
        PyErr_SetString(PyExc_TypeError, "All output arrays must be NumPy arrays");
        return NULL;
    }

    PyArrayObject *x_array = (PyArrayObject *)x_arr;
    PyArrayObject *y_array = (PyArrayObject *)y_arr;
    PyArrayObject *z_array = (PyArrayObject *)z_arr;
    PyArrayObject *heading_array = (PyArrayObject *)heading_arr;
    PyArrayObject *id_array = (PyArrayObject *)id_arr;
    PyArrayObject *length_array = (PyArrayObject *)length_arr;
    PyArrayObject *width_array = (PyArrayObject *)width_arr;
    PyArrayObject *type_array = (PyArrayObject *)type_arr;

    // Get base pointers to the arrays
    float *x_base = (float *)PyArray_DATA(x_array);
    float *y_base = (float *)PyArray_DATA(y_array);
    float *z_base = (float *)PyArray_DATA(z_array);
    float *heading_base = (float *)PyArray_DATA(heading_array);
    int *id_base = (int *)PyArray_DATA(id_array);
    float *length_base = (float *)PyArray_DATA(length_array);
    float *width_base = (float *)PyArray_DATA(width_array);
    int *type_base = (int *)PyArray_DATA(type_array);

    // Iterate through environments and write to correct offsets
#ifdef BBX_DRIVE_PARALLEL_FOR
    if (vec->num_workers > 1 && vec->num_envs >= 8) {
        int B = vec->num_envs;
        int off_stack[1024];
        int *offsets = (B <= 1024) ? off_stack : (int *)malloc((size_t)B * sizeof(int));
        if (offsets) {
            int offset = 0;
            for (int i = 0; i < B; i++) {
                offsets[i] = offset;
                offset += ((Drive *)vec->envs[i])->active_agent_count;
            }
            BbxVecGlobalStateCtx gctx = {
                (Drive **)vec->envs, offsets, x_base, y_base, z_base, heading_base,
                id_base, length_base, width_base, type_base
            };
            Py_BEGIN_ALLOW_THREADS
            BBX_DRIVE_PARALLEL_FOR(B, vec->num_workers, bbx_vec_global_state_cb, &gctx);
            Py_END_ALLOW_THREADS
            if (offsets != off_stack) free(offsets);
            Py_RETURN_NONE;
        }
    }
#endif
    int offset = 0;
    for (int i = 0; i < vec->num_envs; i++) {
        Drive *drive = (Drive *)vec->envs[i];

        // Write to the arrays at the current offset
        c_get_global_agent_state(drive, &x_base[offset], &y_base[offset], &z_base[offset], &heading_base[offset],
                                 &id_base[offset], &length_base[offset], &width_base[offset], &type_base[offset]);

        // Move offset forward by the number of agents in this environment
        offset += drive->active_agent_count;
    }

    Py_RETURN_NONE;
}

static int _validate_gt_traj_arrays(
        PyArrayObject *x_array, PyArrayObject *y_array, PyArrayObject *z_array,
        PyArrayObject *heading_array, PyArrayObject *valid_array,
        PyArrayObject *id_array, PyArrayObject *scenario_id_array, PyArrayObject *is_vehicle_array,
        int *out_max_agents, int *out_num_timesteps) {
    PyArrayObject *arr2d[5] = {x_array, y_array, z_array, heading_array, valid_array};
    const int types2d[5] = {NPY_FLOAT32, NPY_FLOAT32, NPY_FLOAT32, NPY_FLOAT32, NPY_INT32};
    for (int i = 0; i < 5; i++) {
        if (!PyArray_ISCONTIGUOUS(arr2d[i]) || !PyArray_ISWRITEABLE(arr2d[i]) ||
            PyArray_NDIM(arr2d[i]) != 2 || PyArray_TYPE(arr2d[i]) != types2d[i]) {
            PyErr_SetString(
                PyExc_ValueError,
                "Trajectory buffers (x, y, z, heading float32; valid int32) must be writeable C-contiguous 2D arrays");
            return 0;
        }
        if (i > 0 && (PyArray_DIM(arr2d[i], 0) != PyArray_DIM(x_array, 0) ||
                      PyArray_DIM(arr2d[i], 1) != PyArray_DIM(x_array, 1))) {
            PyErr_SetString(PyExc_ValueError, "All 2D ground-truth trajectory buffers must have matching shapes");
            return 0;
        }
    }
    npy_intp n_agents = PyArray_DIM(x_array, 0);
    npy_intp n_steps = PyArray_DIM(x_array, 1);
    if (n_agents < 0 || n_agents > INT_MAX || n_steps < 0 || n_steps > INT_MAX) {
        PyErr_SetString(PyExc_ValueError, "Ground-truth trajectory buffer dimensions out of range");
        return 0;
    }
    PyArrayObject *arr1d[3] = {id_array, scenario_id_array, is_vehicle_array};
    for (int i = 0; i < 3; i++) {
        if (!PyArray_ISCONTIGUOUS(arr1d[i]) || !PyArray_ISWRITEABLE(arr1d[i]) ||
            PyArray_NDIM(arr1d[i]) != 1 || PyArray_TYPE(arr1d[i]) != NPY_INT32 ||
            PyArray_DIM(arr1d[i], 0) != n_agents) {
            PyErr_SetString(
                PyExc_ValueError,
                "Metadata buffers (id, scenario_id, is_vehicle) must be writeable C-contiguous 1D int32 arrays matching num_agents");
            return 0;
        }
    }
    *out_max_agents = (int)n_agents;
    *out_num_timesteps = (int)n_steps;
    return 1;
}

static PyObject *get_ground_truth_trajectories(PyObject *self, PyObject *args) {
    if (PyTuple_Size(args) != 9) {
        PyErr_SetString(PyExc_TypeError, "get_ground_truth_trajectories requires 9 arguments");
        return NULL;
    }

    Env *env = unpack_env(args);
    if (!env) {
        return NULL;
    }

    Drive *drive = (Drive *)env;

    // Get the numpy arrays from arguments
    PyObject *x_arr = PyTuple_GetItem(args, 1);
    PyObject *y_arr = PyTuple_GetItem(args, 2);
    PyObject *z_arr = PyTuple_GetItem(args, 3);
    PyObject *heading_arr = PyTuple_GetItem(args, 4);
    PyObject *valid_arr = PyTuple_GetItem(args, 5);
    PyObject *id_arr = PyTuple_GetItem(args, 6);
    PyObject *scenario_id_arr = PyTuple_GetItem(args, 7);
    PyObject *is_vehicle_arr = PyTuple_GetItem(args, 8);

    if (!PyArray_Check(x_arr) || !PyArray_Check(y_arr) || !PyArray_Check(z_arr) || !PyArray_Check(heading_arr) ||
        !PyArray_Check(valid_arr) || !PyArray_Check(id_arr) || !PyArray_Check(scenario_id_arr) ||
        !PyArray_Check(is_vehicle_arr)) {
        PyErr_SetString(PyExc_TypeError, "All output arrays must be NumPy arrays");
        return NULL;
    }

    int max_agents = 0, num_timesteps = 0;
    if (!_validate_gt_traj_arrays((PyArrayObject *)x_arr, (PyArrayObject *)y_arr, (PyArrayObject *)z_arr,
                                  (PyArrayObject *)heading_arr, (PyArrayObject *)valid_arr,
                                  (PyArrayObject *)id_arr, (PyArrayObject *)scenario_id_arr,
                                  (PyArrayObject *)is_vehicle_arr, &max_agents, &num_timesteps)) {
        return NULL;
    }

    float *x_data = (float *)PyArray_DATA((PyArrayObject *)x_arr);
    float *y_data = (float *)PyArray_DATA((PyArrayObject *)y_arr);
    float *z_data = (float *)PyArray_DATA((PyArrayObject *)z_arr);
    float *heading_data = (float *)PyArray_DATA((PyArrayObject *)heading_arr);
    int *valid_data = (int *)PyArray_DATA((PyArrayObject *)valid_arr);
    int *id_data = (int *)PyArray_DATA((PyArrayObject *)id_arr);
    int *scenario_id_data = (int *)PyArray_DATA((PyArrayObject *)scenario_id_arr);
    int *is_vehicle_data = (int *)PyArray_DATA((PyArrayObject *)is_vehicle_arr);

    c_get_global_ground_truth_trajectories_bounded(
        drive, x_data, y_data, z_data, heading_data, valid_data, id_data,
        scenario_id_data, is_vehicle_data, max_agents, num_timesteps);

    Py_RETURN_NONE;
}

#ifdef BBX_DRIVE_PARALLEL_FOR
typedef struct BbxVecGtTrajCtx {
    Drive **envs;
    const int *agent_offsets;
    const int *rem_agents;
    int num_timesteps;
    float *x_base;
    float *y_base;
    float *z_base;
    float *heading_base;
    int *valid_base;
    int *id_base;
    int *scenario_id_base;
    int *is_vehicle_base;
} BbxVecGtTrajCtx;

static void bbx_vec_gt_traj_cb(int i, void *ctx_v) {
    BbxVecGtTrajCtx *c = (BbxVecGtTrajCtx *)ctx_v;
    int rem = c->rem_agents[i];
    if (rem <= 0) return;
    int aoff = c->agent_offsets[i];
    size_t toff = (size_t)aoff * (size_t)c->num_timesteps;
    c_get_global_ground_truth_trajectories_bounded(
        c->envs[i], &c->x_base[toff], &c->y_base[toff], &c->z_base[toff],
        &c->heading_base[toff], &c->valid_base[toff],
        &c->id_base[aoff], &c->scenario_id_base[aoff],
        &c->is_vehicle_base[aoff], rem, c->num_timesteps);
}
#endif

static PyObject *vec_get_global_ground_truth_trajectories(PyObject *self, PyObject *args) {
    if (PyTuple_Size(args) != 9) {
        PyErr_SetString(PyExc_TypeError, "vec_get_global_ground_truth_trajectories requires 9 arguments");
        return NULL;
    }

    VecEnv *vec = unpack_vecenv(args);
    if (!vec) {
        return NULL;
    }

    // Get the numpy arrays from arguments
    PyObject *x_arr = PyTuple_GetItem(args, 1);
    PyObject *y_arr = PyTuple_GetItem(args, 2);
    PyObject *z_arr = PyTuple_GetItem(args, 3);
    PyObject *heading_arr = PyTuple_GetItem(args, 4);
    PyObject *valid_arr = PyTuple_GetItem(args, 5);
    PyObject *id_arr = PyTuple_GetItem(args, 6);
    PyObject *scenario_id_arr = PyTuple_GetItem(args, 7);
    PyObject *is_vehicle_arr = PyTuple_GetItem(args, 8);

    if (!PyArray_Check(x_arr) || !PyArray_Check(y_arr) || !PyArray_Check(z_arr) || !PyArray_Check(heading_arr) ||
        !PyArray_Check(valid_arr) || !PyArray_Check(id_arr) || !PyArray_Check(scenario_id_arr) ||
        !PyArray_Check(is_vehicle_arr)) {
        PyErr_SetString(PyExc_TypeError, "All output arrays must be NumPy arrays");
        return NULL;
    }

    PyArrayObject *x_array = (PyArrayObject *)x_arr;
    PyArrayObject *y_array = (PyArrayObject *)y_arr;
    PyArrayObject *z_array = (PyArrayObject *)z_arr;
    PyArrayObject *heading_array = (PyArrayObject *)heading_arr;
    PyArrayObject *valid_array = (PyArrayObject *)valid_arr;
    PyArrayObject *id_array = (PyArrayObject *)id_arr;
    PyArrayObject *scenario_id_array = (PyArrayObject *)scenario_id_arr;
    PyArrayObject *is_vehicle_array = (PyArrayObject *)is_vehicle_arr;

    int max_agents = 0, num_timesteps = 0;
    if (!_validate_gt_traj_arrays(x_array, y_array, z_array, heading_array, valid_array,
                                  id_array, scenario_id_array, is_vehicle_array,
                                  &max_agents, &num_timesteps)) {
        return NULL;
    }

    // Get base pointers to the arrays
    float *x_base = (float *)PyArray_DATA(x_array);
    float *y_base = (float *)PyArray_DATA(y_array);
    float *z_base = (float *)PyArray_DATA(z_array);
    float *heading_base = (float *)PyArray_DATA(heading_array);
    int *valid_base = (int *)PyArray_DATA(valid_array);
    int *id_base = (int *)PyArray_DATA(id_array);
    int *scenario_id_base = (int *)PyArray_DATA(scenario_id_array);
    int *is_vehicle_base = (int *)PyArray_DATA(is_vehicle_array);

#ifdef BBX_DRIVE_PARALLEL_FOR
    if (vec->num_workers > 1 && vec->num_envs >= 8) {
        int B = vec->num_envs;
        int off_stack[1024];
        int rem_stack[1024];
        int *aoffs = (B <= 1024) ? off_stack : (int *)malloc((size_t)B * sizeof(int));
        int *rems = (B <= 1024) ? rem_stack : (int *)malloc((size_t)B * sizeof(int));
        if (aoffs && rems) {
            int agent_offset = 0;
            int active_envs = 0;
            for (int i = 0; i < B; i++) {
                int rem = max_agents - agent_offset;
                if (rem <= 0) break;
                aoffs[i] = agent_offset;
                rems[i] = rem;
                Drive *drive = (Drive *)vec->envs[i];
                int written = (drive->active_agent_count < rem) ? drive->active_agent_count : rem;
                agent_offset += written;
                active_envs = i + 1;
            }
            if (active_envs > 0) {
                BbxVecGtTrajCtx ctx = {
                    (Drive **)vec->envs, aoffs, rems, num_timesteps,
                    x_base, y_base, z_base, heading_base, valid_base,
                    id_base, scenario_id_base, is_vehicle_base
                };
                Py_BEGIN_ALLOW_THREADS
                BBX_DRIVE_PARALLEL_FOR(active_envs, vec->num_workers, bbx_vec_gt_traj_cb, &ctx);
                Py_END_ALLOW_THREADS
            }
            if (aoffs != off_stack) free(aoffs);
            if (rems != rem_stack) free(rems);
            Py_RETURN_NONE;
        }
        if (aoffs && aoffs != off_stack) free(aoffs);
        if (rems && rems != rem_stack) free(rems);
    }
#endif

    // Iterate through environments and write to correct offsets (clamped to buffer bounds)
    int agent_offset = 0;      // Offset for 1D arrays (id, scenario_id, is_vehicle)
    size_t traj_offset = 0;    // Offset for 2D arrays (x, y, z, heading, valid)

    for (int i = 0; i < vec->num_envs; i++) {
        Drive *drive = (Drive *)vec->envs[i];
        int rem_agents = max_agents - agent_offset;
        if (rem_agents <= 0) {
            break;
        }

        c_get_global_ground_truth_trajectories_bounded(
            drive, &x_base[traj_offset], &y_base[traj_offset], &z_base[traj_offset],
            &heading_base[traj_offset], &valid_base[traj_offset],
            &id_base[agent_offset], &scenario_id_base[agent_offset],
            &is_vehicle_base[agent_offset], rem_agents, num_timesteps);

        int written = (drive->active_agent_count < rem_agents) ? drive->active_agent_count : rem_agents;
        agent_offset += written;
        traj_offset += (size_t)written * (size_t)num_timesteps;
    }

    Py_RETURN_NONE;
}

static PyObject *vec_get_road_edge_counts(PyObject *self, PyObject *args) {
    VecEnv *vec = unpack_vecenv(args);
    if (!vec)
        return NULL;

    int total_polylines = 0, total_points = 0;
    for (int i = 0; i < vec->num_envs; i++) {
        Drive *drive = (Drive *)vec->envs[i];
        int np, tp;
        c_get_road_edge_counts(drive, &np, &tp);
        total_polylines += np;
        total_points += tp;
    }
    return Py_BuildValue("(ii)", total_polylines, total_points);
}

#ifdef BBX_DRIVE_PARALLEL_FOR
typedef struct BbxVecRoadEdgesCtx {
    Drive **envs;
    const int *poly_offsets;
    const int *pt_offsets;
    float *x_base;
    float *y_base;
    int *lengths_base;
    int *scenario_ids_base;
} BbxVecRoadEdgesCtx;

static void bbx_vec_road_edges_cb(int i, void *ctx_v) {
    BbxVecRoadEdgesCtx *c = (BbxVecRoadEdgesCtx *)ctx_v;
    c_get_road_edge_polylines(
        c->envs[i],
        &c->x_base[c->pt_offsets[i]],
        &c->y_base[c->pt_offsets[i]],
        &c->lengths_base[c->poly_offsets[i]],
        &c->scenario_ids_base[c->poly_offsets[i]]);
}
#endif

static PyObject *vec_get_road_edge_polylines(PyObject *self, PyObject *args) {
    if (PyTuple_Size(args) != 5) {
        PyErr_SetString(PyExc_TypeError, "vec_get_road_edge_polylines requires 5 arguments");
        return NULL;
    }

    VecEnv *vec = unpack_vecenv(args);
    if (!vec)
        return NULL;

    PyObject *x_arr = PyTuple_GetItem(args, 1);
    PyObject *y_arr = PyTuple_GetItem(args, 2);
    PyObject *lengths_arr = PyTuple_GetItem(args, 3);
    PyObject *scenario_ids_arr = PyTuple_GetItem(args, 4);

    if (!PyArray_Check(x_arr) || !PyArray_Check(y_arr) || !PyArray_Check(lengths_arr) ||
        !PyArray_Check(scenario_ids_arr)) {
        PyErr_SetString(PyExc_TypeError, "All output arrays must be NumPy arrays");
        return NULL;
    }

    float *x_base = (float *)PyArray_DATA((PyArrayObject *)x_arr);
    float *y_base = (float *)PyArray_DATA((PyArrayObject *)y_arr);
    int *lengths_base = (int *)PyArray_DATA((PyArrayObject *)lengths_arr);
    int *scenario_ids_base = (int *)PyArray_DATA((PyArrayObject *)scenario_ids_arr);

#ifdef BBX_DRIVE_PARALLEL_FOR
    if (vec->num_workers > 1 && vec->num_envs >= 8) {
        int B = vec->num_envs;
        int po_stack[1024];
        int pto_stack[1024];
        int *poly_offs = (B <= 1024) ? po_stack : (int *)malloc((size_t)B * sizeof(int));
        int *pt_offs = (B <= 1024) ? pto_stack : (int *)malloc((size_t)B * sizeof(int));
        if (poly_offs && pt_offs) {
            int poly_offset = 0, pt_offset = 0;
            for (int i = 0; i < B; i++) {
                poly_offs[i] = poly_offset;
                pt_offs[i] = pt_offset;
                int np, tp;
                c_get_road_edge_counts((Drive *)vec->envs[i], &np, &tp);
                poly_offset += np;
                pt_offset += tp;
            }
            BbxVecRoadEdgesCtx rctx = {
                (Drive **)vec->envs, poly_offs, pt_offs,
                x_base, y_base, lengths_base, scenario_ids_base
            };
            Py_BEGIN_ALLOW_THREADS
            BBX_DRIVE_PARALLEL_FOR(B, vec->num_workers, bbx_vec_road_edges_cb, &rctx);
            Py_END_ALLOW_THREADS
            if (poly_offs != po_stack) free(poly_offs);
            if (pt_offs != pto_stack) free(pt_offs);
            Py_RETURN_NONE;
        }
        if (poly_offs && poly_offs != po_stack) free(poly_offs);
        if (pt_offs && pt_offs != pto_stack) free(pt_offs);
    }
#endif

    int poly_offset = 0, pt_offset = 0;
    for (int i = 0; i < vec->num_envs; i++) {
        Drive *drive = (Drive *)vec->envs[i];
        int np, tp;
        c_get_road_edge_counts(drive, &np, &tp);
        c_get_road_edge_polylines(drive, &x_base[pt_offset], &y_base[pt_offset], &lengths_base[poly_offset],
                                  &scenario_ids_base[poly_offset]);
        poly_offset += np;
        pt_offset += tp;
    }
    Py_RETURN_NONE;
}

// --- All road types (lanes + lines + edges) ---
static PyObject *vec_get_all_road_counts(PyObject *self, PyObject *args) {
    VecEnv *vec = unpack_vecenv(args);
    if (!vec)
        return NULL;

    int total_polylines = 0, total_points = 0;
    for (int i = 0; i < vec->num_envs; i++) {
        Drive *drive = (Drive *)vec->envs[i];
        int np, tp;
        c_get_all_road_counts(drive, &np, &tp);
        total_polylines += np;
        total_points += tp;
    }
    return Py_BuildValue("(ii)", total_polylines, total_points);
}

static PyObject *vec_get_all_road_polylines(PyObject *self, PyObject *args) {
    if (PyTuple_Size(args) != 6) {
        PyErr_SetString(PyExc_TypeError, "vec_get_all_road_polylines requires 6 arguments: vec, x, y, lengths, types, scenario_ids");
        return NULL;
    }

    VecEnv *vec = unpack_vecenv(args);
    if (!vec)
        return NULL;

    PyObject *x_arr = PyTuple_GetItem(args, 1);
    PyObject *y_arr = PyTuple_GetItem(args, 2);
    PyObject *lengths_arr = PyTuple_GetItem(args, 3);
    PyObject *types_arr = PyTuple_GetItem(args, 4);
    PyObject *scenario_ids_arr = PyTuple_GetItem(args, 5);

    if (!PyArray_Check(x_arr) || !PyArray_Check(y_arr) || !PyArray_Check(lengths_arr) ||
        !PyArray_Check(types_arr) || !PyArray_Check(scenario_ids_arr)) {
        PyErr_SetString(PyExc_TypeError, "All output arrays must be NumPy arrays");
        return NULL;
    }

    float *x_base = (float *)PyArray_DATA((PyArrayObject *)x_arr);
    float *y_base = (float *)PyArray_DATA((PyArrayObject *)y_arr);
    int *lengths_base = (int *)PyArray_DATA((PyArrayObject *)lengths_arr);
    int *types_base = (int *)PyArray_DATA((PyArrayObject *)types_arr);
    int *scenario_ids_base = (int *)PyArray_DATA((PyArrayObject *)scenario_ids_arr);

    int poly_offset = 0, pt_offset = 0;
    for (int i = 0; i < vec->num_envs; i++) {
        Drive *drive = (Drive *)vec->envs[i];
        int np, tp;
        c_get_all_road_counts(drive, &np, &tp);
        c_get_all_road_polylines(drive, &x_base[pt_offset], &y_base[pt_offset],
                                 &lengths_base[poly_offset], &types_base[poly_offset],
                                 &scenario_ids_base[poly_offset]);
        poly_offset += np;
        pt_offset += tp;
    }
    Py_RETURN_NONE;
}

static double unpack(PyObject *kwargs, char *key) {
    PyObject *val = PyDict_GetItemString(kwargs, key);
    if (val == NULL) {
        char error_msg[100];
        snprintf(error_msg, sizeof(error_msg), "Missing required keyword argument '%s'", key);
        PyErr_SetString(PyExc_TypeError, error_msg);
        return 1;
    }
    if (PyLong_Check(val)) {
        long out = PyLong_AsLong(val);
        if (out > INT_MAX || out < INT_MIN) {
            char error_msg[100];
            snprintf(error_msg, sizeof(error_msg), "Value %ld of integer argument %s is out of range", out, key);
            PyErr_SetString(PyExc_TypeError, error_msg);
            return 1;
        }
        // Cast on return. Safe because double can represent all 32-bit ints exactly
        return out;
    }
    if (PyFloat_Check(val)) {
        return PyFloat_AsDouble(val);
    }
    char error_msg[100];
    snprintf(error_msg, sizeof(error_msg), "Failed to unpack keyword %s as int", key);
    PyErr_SetString(PyExc_TypeError, error_msg);
    return 1;
}

static char *unpack_str(PyObject *kwargs, char *key) {
    PyObject *val = PyDict_GetItemString(kwargs, key);
    if (val == NULL) {
        char error_msg[100];
        snprintf(error_msg, sizeof(error_msg), "Missing required keyword argument '%s'", key);
        PyErr_SetString(PyExc_TypeError, error_msg);
        return NULL;
    }
    if (!PyUnicode_Check(val)) {
        char error_msg[100];
        snprintf(error_msg, sizeof(error_msg), "Keyword argument '%s' must be a string", key);
        PyErr_SetString(PyExc_TypeError, error_msg);
        return NULL;
    }
    const char *str_val = PyUnicode_AsUTF8(val);
    if (str_val == NULL) {
        // PyUnicode_AsUTF8 sets an error on failure
        return NULL;
    }
    char *ret = strdup(str_val);
    if (ret == NULL) {
        PyErr_SetString(PyExc_MemoryError, "strdup failed in unpack_str");
    }
    return ret;
}

// Method table
static PyMethodDef methods[] = {
    {"env_init", (PyCFunction)env_init, METH_VARARGS | METH_KEYWORDS,
     "Init environment with observation, action, reward, terminal, truncation arrays"},
    {"env_reset", env_reset, METH_VARARGS, "Reset the environment"},
    {"env_step", env_step, METH_VARARGS, "Step the environment"},
    {"env_render", env_render, METH_VARARGS, "Render the environment"},
    {"env_close", env_close, METH_VARARGS, "Close the environment"},
    {"env_get", env_get, METH_VARARGS, "Get the environment state"},
    {"env_put", (PyCFunction)env_put, METH_VARARGS | METH_KEYWORDS, "Put stuff into env"},
    {"vectorize", vectorize, METH_VARARGS, "Make a vector of environment handles"},
    {"vec_init", (PyCFunction)vec_init, METH_VARARGS | METH_KEYWORDS, "Initialize a vector of environments"},
    {"vec_reset", vec_reset, METH_VARARGS, "Reset the vector of environments"},
    {"vec_step", vec_step, METH_VARARGS, "Step the vector of environments"},
    {"vec_log", vec_log, METH_VARARGS, "Log the vector of environments"},
    {"vec_render", vec_render, METH_VARARGS, "Render the vector of environments"},
    {"vec_close", vec_close, METH_VARARGS, "Close the vector of environments"},
    {"shared", (PyCFunction)my_shared, METH_VARARGS | METH_KEYWORDS, "Shared state"},
    {"vec_get", vec_get, METH_VARARGS, "Get attributes from each env in a VecEnv"},
    {"get_global_agent_state", get_global_agent_state, METH_VARARGS, "Get global agent state"},
    {"vec_get_global_agent_state", vec_get_global_agent_state, METH_VARARGS, "Get agent state from vectorized env"},
    {"get_ground_truth_trajectories", get_ground_truth_trajectories, METH_VARARGS, "Get ground truth trajectories"},
    {"vec_get_global_ground_truth_trajectories", vec_get_global_ground_truth_trajectories, METH_VARARGS,
     "Get ground truth trajectories from vectorized env"},
    {"vec_get_road_edge_counts", vec_get_road_edge_counts, METH_VARARGS,
     "Get road edge polyline counts from vectorized env"},
    {"vec_get_road_edge_polylines", vec_get_road_edge_polylines, METH_VARARGS,
     "Get road edge polylines from vectorized env"},
    {"vec_get_all_road_counts", vec_get_all_road_counts, METH_VARARGS,
     "Get all road polyline counts (lanes+lines+edges) from vectorized env"},
    {"vec_get_all_road_polylines", vec_get_all_road_polylines, METH_VARARGS,
     "Get all road polylines (lanes+lines+edges) from vectorized env"},
    MY_METHODS,
    {NULL, NULL, 0, NULL}};

// Module definition
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "binding", NULL, -1, methods};

PyMODINIT_FUNC PyInit_binding(void) {
    import_array();
    PyObject *m = PyModule_Create(&module); // Changed variable name from 'module' to 'm'

    if (m == NULL) {
        return NULL;
    }

    // Make constants accessible from Python
    PyModule_AddIntConstant(m, "MAX_ROAD_SEGMENT_OBSERVATIONS", MAX_ROAD_SEGMENT_OBSERVATIONS);
    PyModule_AddIntConstant(m, "MAX_AGENTS", MAX_AGENTS);
    PyModule_AddIntConstant(m, "MAX_OBS_PARTNERS", MAX_OBS_PARTNERS);
    PyModule_AddIntConstant(m, "TRAJECTORY_LENGTH", TRAJECTORY_LENGTH);
    PyModule_AddIntConstant(m, "MAX_ENTITIES_PER_CELL", MAX_ENTITIES_PER_CELL);

    PyModule_AddIntConstant(m, "ROAD_FEATURES", ROAD_FEATURES);
    PyModule_AddIntConstant(m, "PARTNER_FEATURES", PARTNER_FEATURES);
    PyModule_AddIntConstant(m, "EGO_FEATURES_CLASSIC", EGO_FEATURES_CLASSIC);
    PyModule_AddIntConstant(m, "EGO_FEATURES_JERK", EGO_FEATURES_JERK);
    PyModule_AddIntConstant(m, "CREWARD_FEATURES", CREWARD_FEATURES);
    PyModule_AddIntConstant(m, "GLOBAL_STATE_FEATURES", GLOBAL_STATE_FEATURES);

    return m;
}
