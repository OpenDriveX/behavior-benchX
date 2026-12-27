/*
 * Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
 * SPDX-License-Identifier: AGPL-3.0
 *
 * This source code is derived from PufferDrive V2.0
 * (https://github.com/Emerge-Lab/PufferDrive/)
 * Copyright (c) 2026 PufferDrive, licensed under the MIT license.
 */

#include <Python.h>
#include "drive.h"
#define Env Drive
#define MY_SHARED
#define MY_PUT
#define MY_GET

// Forward declarations for snapshot functions
static PyObject* vec_create_snapshot(PyObject* self, PyObject* args);
static PyObject* vec_restore_snapshot(PyObject* self, PyObject* args);
static PyObject* vec_restore_snapshot_broadcast(PyObject* self, PyObject* args);
static PyObject* vec_clone_from_env(PyObject* self, PyObject* args);
static PyObject* vec_free_snapshot(PyObject* self, PyObject* args);
static PyObject* vec_get_ego_positions(PyObject* self, PyObject* args);
static PyObject* vec_get_agent_log(PyObject* self, PyObject* args);
static PyObject* vec_set_movement_mode(PyObject* self, PyObject* args);
static PyObject* vec_set_idm_proposals(PyObject* self, PyObject* args);
static PyObject* vec_set_idm_target_velocity(PyObject* self, PyObject* args);
static PyObject* vec_get_ego_state(PyObject* self, PyObject* args);
static PyObject* vec_set_idm_params(PyObject* self, PyObject* args);
static PyObject* vec_set_goals(PyObject* self, PyObject* args);
static PyObject* vec_set_positions(PyObject* self, PyObject* args);
// Forward declarations for observation-only env
static PyObject* init_obs_env(PyObject* self, PyObject* args);
static PyObject* compute_obs_external(PyObject* self, PyObject* args);
static PyObject* free_obs_env(PyObject* self, PyObject* args);
// Forward declarations for BehaviorBenchX fast-path bindings (algo_exact)
static PyObject* vec_rollout_pdm(PyObject* self, PyObject* args);
static PyObject* vec_get_active_agent_indices(PyObject* self, PyObject* args);
static PyObject* vec_get_num_objects(PyObject* self, PyObject* args);
static PyObject* vec_get_eval_step_snapshot(PyObject* self, PyObject* args);
static PyObject* vec_get_ego_collision_info(PyObject* self, PyObject* args);
static PyObject* vec_get_ego_goals_reached(PyObject* self, PyObject* args);
static PyObject* vec_set_obs_ego_only(PyObject* self, PyObject* args);
static PyObject* vec_set_skip_observations(PyObject* self, PyObject* args);
static PyObject* vec_set_skip_metrics(PyObject* self, PyObject* args);
static PyObject* vec_eval_episode_c_native(PyObject* self, PyObject* args);
static PyObject* vec_eval_episode_pdm(PyObject* self, PyObject* args);
static PyObject* eval_maps_batch(PyObject* self, PyObject* args, PyObject* kwargs);
static PyObject* vec_get_active_agent_speeds(PyObject* self, PyObject* args);
static PyObject* vec_get_road_lanes(PyObject* self, PyObject* args);
static PyObject* vec_rollout_c_native(PyObject* self, PyObject* args);
static PyObject* shared_with_assets(PyObject* self, PyObject* args, PyObject* kwargs);
static PyObject* vec_init_from_assets(PyObject* self, PyObject* args, PyObject* kwargs);
static PyObject* crc32c_bytes(PyObject* self, PyObject* args);
static PyObject* parse_scenario_connectivity_bytes(PyObject* self, PyObject* args);
static PyObject* extract_tfrecord_connectivity_file(PyObject* self, PyObject* args);
static PyObject* read_binary_scenario_c(PyObject* self, PyObject* args);
static PyObject* vec_create_subview_handles(PyObject* self, PyObject* args);
static PyObject* vec_set_obs_ego_only_per_env(PyObject* self, PyObject* args);
static PyObject* vec_compute_observations(PyObject* self, PyObject* args);
static PyObject* vec_configure_idm_traffic_batch(PyObject* self, PyObject* args);
static PyObject* vec_configure_expert_traffic_batch(PyObject* self, PyObject* args);
static PyObject* vec_get_batch_agent_snapshots(PyObject* self, PyObject* args);
static PyObject* vec_get_batch_roadgraphs(PyObject* self, PyObject* args);
static PyObject* vec_record_global_agent_state_step(PyObject* self, PyObject* args);
static PyObject* vec_wosac_record_and_step(PyObject* self, PyObject* args);
static PyObject* vec_wosac_record_stage_step(PyObject* self, PyObject* args);
static PyObject* vec_wosac_commit_rollout(PyObject* self, PyObject* args);
static PyObject* vec_wosac_fill_id(PyObject* self, PyObject* args);
static PyObject* vec_eval_batch_create(PyObject* self, PyObject* args);
static PyObject* vec_eval_batch_gather_inputs(PyObject* self, PyObject* args);
static PyObject* vec_eval_batch_step(PyObject* self, PyObject* args);
static PyObject* vec_eval_batch_finalize(PyObject* self, PyObject* args);
static PyObject* clear_get_state_cache(PyObject* self, PyObject* args);

// Define MY_METHODS to include snapshot functions in the method table
#define MY_METHODS \
    {"vec_create_snapshot", vec_create_snapshot, METH_VARARGS, "Create snapshots for all environments in a VecEnv"}, \
    {"vec_restore_snapshot", vec_restore_snapshot, METH_VARARGS, "Restore snapshots for all environments in a VecEnv"}, \
    {"vec_restore_snapshot_broadcast", vec_restore_snapshot_broadcast, METH_VARARGS, "Restore one snapshot into all environments in a VecEnv"}, \
    {"vec_clone_from_env", vec_clone_from_env, METH_VARARGS, "Clone a single environment into a VecEnv batch"}, \
    {"vec_free_snapshot", vec_free_snapshot, METH_VARARGS, "Free a list of snapshots"}, \
    {"vec_get_ego_positions", vec_get_ego_positions, METH_VARARGS, "Get ego agent positions for all environments"}, \
    {"vec_get_agent_log", vec_get_agent_log, METH_VARARGS, "Get per-agent logs for a specific agent"}, \
    {"vec_set_movement_mode", vec_set_movement_mode, METH_VARARGS, "Set movement mode for agents (0=dynamics, 1=IDM)"}, \
    {"vec_set_idm_proposals", vec_set_idm_proposals, METH_VARARGS, "Set IDM mode with per-env velocity and lateral offset"}, \
    {"vec_set_idm_target_velocity", vec_set_idm_target_velocity, METH_VARARGS, "Set IDM target velocity for given agents"}, \
    {"vec_get_ego_state", vec_get_ego_state, METH_VARARGS, "Get ego agent speed and heading for all envs"}, \
    {"vec_set_idm_params", vec_set_idm_params, METH_VARARGS, "Set IDM parameters (min_gap, headway_time, accel_max, decel_max) on all sub-envs"}, \
    {"vec_set_goals", vec_set_goals, METH_VARARGS, "Set goal positions for specific agents"}, \
    {"vec_set_positions", vec_set_positions, METH_VARARGS, "Set positions and headings for specific agents"}, \
    {"init_obs_env", init_obs_env, METH_VARARGS, "Init lightweight env for observation computation from .bin"}, \
    {"compute_obs_external", compute_obs_external, METH_VARARGS, "Compute observations with external ego/agent state"}, \
    {"free_obs_env", free_obs_env, METH_VARARGS, "Free lightweight observation env allocated by init_obs_env"}, \
    {"vec_rollout_pdm", vec_rollout_pdm, METH_VARARGS, "Fast C-level PDM proposal rollout across batch clones"}, \
    {"vec_get_active_agent_indices", vec_get_active_agent_indices, METH_VARARGS, "Get active_agent_indices list for a sub-env"}, \
    {"vec_get_num_objects", vec_get_num_objects, METH_VARARGS, "Get num_objects for sub-env 0"}, \
    {"vec_get_eval_step_snapshot", vec_get_eval_step_snapshot, METH_VARARGS, "Fill object kinematics buffer and return ego pre-step kinematics"}, \
    {"vec_get_ego_collision_info", vec_get_ego_collision_info, METH_VARARGS, "Return ego post-step collision state and contact coordinates"}, \
    {"vec_get_ego_goals_reached", vec_get_ego_goals_reached, METH_VARARGS, "Return ego goals_reached_this_episode float without allocating a dict"}, \
    {"vec_set_obs_ego_only", vec_set_obs_ego_only, METH_VARARGS, "Restrict compute_observations to a single ego active index (-1 for all)"}, \
    {"vec_set_skip_observations", vec_set_skip_observations, METH_VARARGS, "Set skip_observations flag (0 or 1) on all sub-envs"}, \
    {"vec_set_skip_metrics", vec_set_skip_metrics, METH_VARARGS, "Set skip_metrics flag (0 or 1) on all sub-envs"}, \
    {"vec_eval_episode_c_native", vec_eval_episode_c_native, METH_VARARGS, "Run full pure-C IDM/CV evaluation episode without Python step loop or GIL"}, \
    {"vec_eval_episode_pdm", vec_eval_episode_pdm, METH_VARARGS, "Run full PDM evaluation episode in C without Python step loop, 15x clones, or GIL"}, \
    {"eval_maps_batch", (PyCFunction)(void (*)(void))eval_maps_batch, METH_VARARGS | METH_KEYWORDS, "Run full multi-map pure-C IDM/CV/PDM evaluation batch in parallel C threads without GIL or obs buffers"}, \
    {"vec_get_active_agent_speeds", vec_get_active_agent_speeds, METH_VARARGS, "Fill active agent speeds for a sub-env into a float32 buffer"}, \
    {"vec_get_road_lanes", vec_get_road_lanes, METH_VARARGS, "Return minimal ROAD_LANE polyline list for collision classification"}, \
    {"vec_rollout_c_native", vec_rollout_c_native, METH_VARARGS, "Fast C-level multi-rollout stepping for IDM / constant-velocity planners (algo_exact)"}, \
    {"shared_with_assets", (PyCFunction)(void (*)(void))shared_with_assets, METH_VARARGS | METH_KEYWORDS, "Scan maps and return retained MapAsset capsule alongside (agent_offsets, map_ids, num_envs)"}, \
    {"vec_init_from_assets", (PyCFunction)(void (*)(void))vec_init_from_assets, METH_VARARGS | METH_KEYWORDS, "Batch-initialize VecEnv from preloaded MapAssets with parallel C threads"}, \
    {"crc32c_bytes", crc32c_bytes, METH_VARARGS, "Compute Castagnoli CRC32C checksum of a contiguous bytes-like buffer"}, \
    {"parse_scenario_connectivity_bytes", parse_scenario_connectivity_bytes, METH_VARARGS, "Parse Waymo Scenario protobuf bytes and return (scenario_id, connectivity)"}, \
    {"extract_tfrecord_connectivity_file", extract_tfrecord_connectivity_file, METH_VARARGS, "Read an uncompressed WOMD TFRecord file with CRC32C verification and extract lane connectivity"}, \
    {"read_binary_scenario_c", read_binary_scenario_c, METH_VARARGS, "Fast C reader for .bin scenario files matching binary_reader.read_binary_scenario"}, \
    {"vec_create_subview_handles", vec_create_subview_handles, METH_VARARGS, "Create lightweight 1-env non-owning VecEnv view handles for every sub-env in a VecEnv"}, \
    {"vec_set_obs_ego_only_per_env", vec_set_obs_ego_only_per_env, METH_VARARGS, "Set per-env obs_ego_only_idx across all sub-envs in a VecEnv"}, \
    {"vec_compute_observations", vec_compute_observations, METH_VARARGS, "Run compute_observations across all sub-envs in parallel C threads"}, \
    {"vec_configure_idm_traffic_batch", vec_configure_idm_traffic_batch, METH_VARARGS, "Configure C-native IDM traffic for all non-ego agents across all sub-envs in parallel C threads"}, \
    {"vec_configure_expert_traffic_batch", vec_configure_expert_traffic_batch, METH_VARARGS, "Configure C-native EXPERT traffic for all non-ego agents across all sub-envs"}, \
    {"vec_get_batch_agent_snapshots", vec_get_batch_agent_snapshots, METH_VARARGS, "Extract active agent kinematics, counts, ego goals, and optional world means for all sub-envs in parallel C threads"}, \
    {"vec_get_batch_roadgraphs", vec_get_batch_roadgraphs, METH_VARARGS, "Extract all mean-centered road polylines (lanes, lines, edges, crosswalks) for all sub-envs in compact NumPy arrays"}, \
    {"vec_record_global_agent_state_step", vec_record_global_agent_state_step, METH_VARARGS, "Write global agent state directly into (N, R, T) WOSAC trajectory arrays in parallel C threads"}, \
    {"vec_wosac_record_and_step", vec_wosac_record_and_step, METH_VARARGS, "Fused single-barrier contiguous WOSAC step recorder + action copy + vec_step"}, \
    {"vec_wosac_record_stage_step", vec_wosac_record_stage_step, METH_VARARGS, "Write global agent state contiguously into (T, N) WOSAC staging arrays in parallel C threads"}, \
    {"vec_wosac_commit_rollout", vec_wosac_commit_rollout, METH_VARARGS, "Parallel cache-tiled transpose (T, N) -> (N, R, T) + fused sim_valid detection"}, \
    {"vec_wosac_fill_id", vec_wosac_fill_id, METH_VARARGS, "Parallel streaming broadcast fill int32[N] -> writeable contiguous int32[N, R, T]"}, \
    {"vec_eval_batch_create", vec_eval_batch_create, METH_VARARGS, "Create reusable multi-map closed-loop evaluation batch state capsule"}, \
    {"vec_eval_batch_gather_inputs", vec_eval_batch_gather_inputs, METH_VARARGS, "Gather ego obs and/or compact agent snapshots for active sub-envs in parallel C threads"}, \
    {"vec_eval_batch_step", vec_eval_batch_step, METH_VARARGS, "Advance all active closed-loop eval sub-envs one step in parallel C threads with exact metrics and collision capture"}, \
    {"vec_eval_batch_finalize", vec_eval_batch_finalize, METH_VARARGS, "Finalize multi-map evaluation batch state and return per-env metric/collision payloads"}, \
    {"clear_get_state_cache", clear_get_state_cache, METH_NOARGS, "Release cached Python objects held by env.get_state() LRU cache"}

static void bbx_vec_reset_cb(int idx, void *ctx) {
    Drive **envs = (Drive **)ctx;
    if (envs[idx]) c_reset(envs[idx]);
}
static void bbx_vec_step_cb(int idx, void *ctx) {
    Drive **envs = (Drive **)ctx;
    if (envs[idx]) c_step(envs[idx]);
}
static void bbx_vec_close_cb(int idx, void *ctx) {
    Drive **envs = (Drive **)ctx;
    if (envs[idx]) {
        c_close(envs[idx]);
        free(envs[idx]);
        envs[idx] = NULL;
    }
}
#define BBX_DRIVE_PARALLEL_FOR(n, nw, fn, ctx) bbx_drive_parallel_for((n), (nw), (fn), (ctx))
#define BBX_VEC_STEP_PARALLEL_FOR(n, nw, fn, ctx) bbx_drive_parallel_for((n), (nw), (fn), (ctx))
#define BBX_VEC_CLOSE_PARALLEL_FOR(n, nw, fn, ctx) bbx_drive_parallel_for((n), (nw), (fn), (ctx))
#define ENV_IS_RAND_FREE(e) bbx_drive_is_rand_free((const Drive *)(e))
#include "../env_binding.h"

static int my_put(Env *env, PyObject *args, PyObject *kwargs) {
    PyObject *obs = PyDict_GetItemString(kwargs, "observations");
    if (!PyObject_TypeCheck(obs, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Observations must be a NumPy array");
        return 1;
    }
    PyArrayObject *observations = (PyArrayObject *)obs;
    if (!PyArray_ISCONTIGUOUS(observations)) {
        PyErr_SetString(PyExc_ValueError, "Observations must be contiguous");
        return 1;
    }
    env->observations = PyArray_DATA(observations);

    PyObject *act = PyDict_GetItemString(kwargs, "actions");
    if (!PyObject_TypeCheck(act, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Actions must be a NumPy array");
        return 1;
    }
    PyArrayObject *actions = (PyArrayObject *)act;
    if (!PyArray_ISCONTIGUOUS(actions)) {
        PyErr_SetString(PyExc_ValueError, "Actions must be contiguous");
        return 1;
    }
    env->actions = PyArray_DATA(actions);
    if (PyArray_ITEMSIZE(actions) == sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "Action tensor passed as float64 (pass np.float32 buffer)");
        return 1;
    }

    PyObject *rew = PyDict_GetItemString(kwargs, "rewards");
    if (!PyObject_TypeCheck(rew, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Rewards must be a NumPy array");
        return 1;
    }
    PyArrayObject *rewards = (PyArrayObject *)rew;
    if (!PyArray_ISCONTIGUOUS(rewards)) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be contiguous");
        return 1;
    }
    if (PyArray_NDIM(rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be 1D");
        return 1;
    }
    env->rewards = PyArray_DATA(rewards);

    PyObject *term = PyDict_GetItemString(kwargs, "terminals");
    if (!PyObject_TypeCheck(term, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Terminals must be a NumPy array");
        return 1;
    }
    PyArrayObject *terminals = (PyArrayObject *)term;
    if (!PyArray_ISCONTIGUOUS(terminals)) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be contiguous");
        return 1;
    }
    if (PyArray_NDIM(terminals) != 1) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be 1D");
        return 1;
    }
    env->terminals = PyArray_DATA(terminals);

    PyObject *trunc = PyDict_GetItemString(kwargs, "truncations");
    if (!PyObject_TypeCheck(trunc, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Truncations must be a NumPy array");
        return 1;
    }
    PyArrayObject *truncations = (PyArrayObject *)trunc;
    if (!PyArray_ISCONTIGUOUS(truncations)) {
        PyErr_SetString(PyExc_ValueError, "Truncations must be contiguous");
        return 1;
    }
    if (PyArray_NDIM(truncations) != 1) {
        PyErr_SetString(PyExc_ValueError, "Truncations must be 1D");
        return 1;
    }
    env->truncations = PyArray_DATA(truncations);
    return 0;
}


typedef struct BbxMyGetKeys {
    int ready;
    PyObject *py_zero_f;
    PyObject *py_zero_i;
    PyObject *py_one_i;
    PyObject *active_agent_count, *num_entities, *map_name, *active_agent_indices, *static_car_indices;
    PyObject *entities, *grid_cols, *grid_rows, *map_corners, *grid_cells, *agent_observations;
    PyObject *type, *array_size, *traj_x, *traj_y, *traj_z, *traj_vx, *traj_vy, *traj_vz, *traj_heading, *traj_valid;
    PyObject *width, *length, *height, *goal_position_x, *goal_position_y, *goal_position_z;
    PyObject *mark_as_expert, *collision_state, *x, *y, *z, *vx, *vy, *vz, *heading, *heading_x, *heading_y;
    PyObject *valid, *collided_before_goal, *reached_goal_this_episode, *active_agent, *removed, *stopped;
    PyObject *movement_mode, *collided_with_index, *collision_x, *collision_y, *collision_other_x, *collision_other_y;
    PyObject *steering_angle, *route_x, *route_y;
} BbxMyGetKeys;

static BbxMyGetKeys g_my_get_keys = {0};

static int bbx_init_my_get_keys(void) {
    if (g_my_get_keys.ready) return 0;
#define _INTERN_K(field) do { \
    g_my_get_keys.field = PyUnicode_InternFromString(#field); \
    if (!g_my_get_keys.field) return -1; \
} while (0)
    g_my_get_keys.py_zero_f = PyFloat_FromDouble(0.0);
    g_my_get_keys.py_zero_i = PyLong_FromLong(0);
    g_my_get_keys.py_one_i = PyLong_FromLong(1);
    if (!g_my_get_keys.py_zero_f || !g_my_get_keys.py_zero_i || !g_my_get_keys.py_one_i) return -1;
    _INTERN_K(active_agent_count); _INTERN_K(num_entities); _INTERN_K(map_name);
    _INTERN_K(active_agent_indices); _INTERN_K(static_car_indices); _INTERN_K(entities);
    _INTERN_K(grid_cols); _INTERN_K(grid_rows); _INTERN_K(map_corners);
    _INTERN_K(grid_cells); _INTERN_K(agent_observations);
    _INTERN_K(type); _INTERN_K(array_size);
    _INTERN_K(traj_x); _INTERN_K(traj_y); _INTERN_K(traj_z);
    _INTERN_K(traj_vx); _INTERN_K(traj_vy); _INTERN_K(traj_vz);
    _INTERN_K(traj_heading); _INTERN_K(traj_valid);
    _INTERN_K(width); _INTERN_K(length); _INTERN_K(height);
    _INTERN_K(goal_position_x); _INTERN_K(goal_position_y); _INTERN_K(goal_position_z);
    _INTERN_K(mark_as_expert); _INTERN_K(collision_state);
    _INTERN_K(x); _INTERN_K(y); _INTERN_K(z);
    _INTERN_K(vx); _INTERN_K(vy); _INTERN_K(vz);
    _INTERN_K(heading); _INTERN_K(heading_x); _INTERN_K(heading_y);
    _INTERN_K(valid); _INTERN_K(collided_before_goal); _INTERN_K(reached_goal_this_episode);
    _INTERN_K(active_agent); _INTERN_K(removed); _INTERN_K(stopped); _INTERN_K(movement_mode);
    _INTERN_K(collided_with_index); _INTERN_K(collision_x); _INTERN_K(collision_y);
    _INTERN_K(collision_other_x); _INTERN_K(collision_other_y);
    _INTERN_K(steering_angle); _INTERN_K(route_x); _INTERN_K(route_y);
#undef _INTERN_K
    g_my_get_keys.ready = 1;
    return 0;
}

static PyObject* g_my_get_entity_base = NULL;

static int bbx_init_my_get_entity_base(void) {
    if (g_my_get_entity_base) return 0;
    const BbxMyGetKeys* K = &g_my_get_keys;
    PyObject* d = PyDict_New();
    if (!d) return -1;
    PyObject* z0 = PyLong_FromLong(0);
    PyObject* zf = K->py_zero_f;
    if (!z0) { Py_DECREF(d); return -1; }
    int ok = 1;
    ok = ok && (PyDict_SetItem(d, K->type, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->array_size, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->traj_x, Py_None) == 0);
    ok = ok && (PyDict_SetItem(d, K->traj_y, Py_None) == 0);
    ok = ok && (PyDict_SetItem(d, K->traj_z, Py_None) == 0);
    ok = ok && (PyDict_SetItem(d, K->traj_vx, Py_None) == 0);
    ok = ok && (PyDict_SetItem(d, K->traj_vy, Py_None) == 0);
    ok = ok && (PyDict_SetItem(d, K->traj_vz, Py_None) == 0);
    ok = ok && (PyDict_SetItem(d, K->traj_heading, Py_None) == 0);
    ok = ok && (PyDict_SetItem(d, K->traj_valid, Py_None) == 0);
    ok = ok && (PyDict_SetItem(d, K->width, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->length, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->height, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->goal_position_x, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->goal_position_y, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->goal_position_z, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->mark_as_expert, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->collision_state, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->x, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->y, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->z, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->vx, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->vy, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->vz, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->heading, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->heading_x, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->heading_y, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->valid, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->collided_before_goal, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->reached_goal_this_episode, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->active_agent, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->removed, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->stopped, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->movement_mode, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->collided_with_index, z0) == 0);
    ok = ok && (PyDict_SetItem(d, K->collision_x, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->collision_y, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->collision_other_x, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->collision_other_y, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->steering_angle, zf) == 0);
    ok = ok && (PyDict_SetItem(d, K->route_x, Py_None) == 0);
    ok = ok && (PyDict_SetItem(d, K->route_y, Py_None) == 0);
    Py_DECREF(z0);
    if (!ok) { Py_DECREF(d); return -1; }
    g_my_get_entity_base = d;
    return 0;
}

static inline int bbx_is_pos_zero(float v) {
    return (v == 0.0f && !signbit(v));
}

static inline PyObject* bbx_float_obj(float v) {
    if (v == 0.0f && !signbit(v)) {
        Py_INCREF(g_my_get_keys.py_zero_f);
        return g_my_get_keys.py_zero_f;
    }
    return PyFloat_FromDouble((double)v);
}

static PyObject* bbx_float_array_to_pylist(const float* arr, int n) {
    if (!arr || n <= 0) {
        Py_RETURN_NONE;
    }
    PyObject* lst = PyList_New(n);
    if (!lst) return NULL;
    for (int j = 0; j < n; j++) {
        PyObject* fv = bbx_float_obj(arr[j]);
        if (!fv) { Py_DECREF(lst); return NULL; }
        PyList_SET_ITEM(lst, j, fv);
    }
    return lst;
}

static inline PyObject* bbx_int_obj(int v) {
    if (v == 0) {
        Py_INCREF(g_my_get_keys.py_zero_i);
        return g_my_get_keys.py_zero_i;
    }
    if (v == 1) {
        Py_INCREF(g_my_get_keys.py_one_i);
        return g_my_get_keys.py_one_i;
    }
    return PyLong_FromLong(v);
}

static PyObject* bbx_int_array_to_pylist(const int* arr, int n) {
    if (!arr || n <= 0) {
        Py_RETURN_NONE;
    }
    PyObject* lst = PyList_New(n);
    if (!lst) return NULL;
    for (int j = 0; j < n; j++) {
        PyObject* iv = bbx_int_obj(arr[j]);
        if (!iv) { Py_DECREF(lst); return NULL; }
        PyList_SET_ITEM(lst, j, iv);
    }
    return lst;
}

static inline int bbx_dict_set_new(PyObject* d, PyObject* key, PyObject* val) {
    if (!val) return -1;
    int rc = PyDict_SetItem(d, key, val);
    Py_DECREF(val);
    return rc;
}

static PyObject* bbx_build_entity_dict_uncached(const Entity* e) {
    const BbxMyGetKeys* K = &g_my_get_keys;
    PyObject* ent = PyDict_Copy(g_my_get_entity_base);
    if (!ent) return NULL;
    if (e->type != 0 && bbx_dict_set_new(ent, K->type, PyLong_FromLong(e->type)) < 0) goto fail;
    if (e->array_size != 0 && bbx_dict_set_new(ent, K->array_size, PyLong_FromLong(e->array_size)) < 0) goto fail;
    if (e->traj_x && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_x, bbx_float_array_to_pylist(e->traj_x, e->array_size)) < 0) goto fail;
    if (e->traj_y && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_y, bbx_float_array_to_pylist(e->traj_y, e->array_size)) < 0) goto fail;
    if (e->traj_z && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_z, bbx_float_array_to_pylist(e->traj_z, e->array_size)) < 0) goto fail;
    if (e->traj_vx && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_vx, bbx_float_array_to_pylist(e->traj_vx, e->array_size)) < 0) goto fail;
    if (e->traj_vy && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_vy, bbx_float_array_to_pylist(e->traj_vy, e->array_size)) < 0) goto fail;
    if (e->traj_vz && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_vz, bbx_float_array_to_pylist(e->traj_vz, e->array_size)) < 0) goto fail;
    if (e->traj_heading && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_heading, bbx_float_array_to_pylist(e->traj_heading, e->array_size)) < 0) goto fail;
    if (e->traj_valid && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_valid, bbx_int_array_to_pylist(e->traj_valid, e->array_size)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->width) && bbx_dict_set_new(ent, K->width, PyFloat_FromDouble((double)e->width)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->length) && bbx_dict_set_new(ent, K->length, PyFloat_FromDouble((double)e->length)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->height) && bbx_dict_set_new(ent, K->height, PyFloat_FromDouble((double)e->height)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->goal_position_x) && bbx_dict_set_new(ent, K->goal_position_x, PyFloat_FromDouble((double)e->goal_position_x)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->goal_position_y) && bbx_dict_set_new(ent, K->goal_position_y, PyFloat_FromDouble((double)e->goal_position_y)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->goal_position_z) && bbx_dict_set_new(ent, K->goal_position_z, PyFloat_FromDouble((double)e->goal_position_z)) < 0) goto fail;
    if (e->mark_as_expert != 0 && bbx_dict_set_new(ent, K->mark_as_expert, PyLong_FromLong(e->mark_as_expert)) < 0) goto fail;
    if (e->collision_state != 0 && bbx_dict_set_new(ent, K->collision_state, PyLong_FromLong(e->collision_state)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->x) && bbx_dict_set_new(ent, K->x, PyFloat_FromDouble((double)e->x)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->y) && bbx_dict_set_new(ent, K->y, PyFloat_FromDouble((double)e->y)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->z) && bbx_dict_set_new(ent, K->z, PyFloat_FromDouble((double)e->z)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->vx) && bbx_dict_set_new(ent, K->vx, PyFloat_FromDouble((double)e->vx)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->vy) && bbx_dict_set_new(ent, K->vy, PyFloat_FromDouble((double)e->vy)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->vz) && bbx_dict_set_new(ent, K->vz, PyFloat_FromDouble((double)e->vz)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->heading) && bbx_dict_set_new(ent, K->heading, PyFloat_FromDouble((double)e->heading)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->heading_x) && bbx_dict_set_new(ent, K->heading_x, PyFloat_FromDouble((double)e->heading_x)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->heading_y) && bbx_dict_set_new(ent, K->heading_y, PyFloat_FromDouble((double)e->heading_y)) < 0) goto fail;
    if (e->valid != 0 && bbx_dict_set_new(ent, K->valid, PyLong_FromLong(e->valid)) < 0) goto fail;
    if (e->collided_before_goal != 0 && bbx_dict_set_new(ent, K->collided_before_goal, PyLong_FromLong(e->collided_before_goal)) < 0) goto fail;
    if (e->current_goal_reached != 0 && bbx_dict_set_new(ent, K->reached_goal_this_episode, PyLong_FromLong(e->current_goal_reached)) < 0) goto fail;
    if (e->active_agent != 0 && bbx_dict_set_new(ent, K->active_agent, PyLong_FromLong(e->active_agent)) < 0) goto fail;
    if (e->removed != 0 && bbx_dict_set_new(ent, K->removed, PyLong_FromLong(e->removed)) < 0) goto fail;
    if (e->stopped != 0 && bbx_dict_set_new(ent, K->stopped, PyLong_FromLong(e->stopped)) < 0) goto fail;
    if (e->movement_mode != 0 && bbx_dict_set_new(ent, K->movement_mode, PyLong_FromLong(e->movement_mode)) < 0) goto fail;
    if (e->collided_with_index != 0 && bbx_dict_set_new(ent, K->collided_with_index, PyLong_FromLong(e->collided_with_index)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->collision_x) && bbx_dict_set_new(ent, K->collision_x, PyFloat_FromDouble((double)e->collision_x)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->collision_y) && bbx_dict_set_new(ent, K->collision_y, PyFloat_FromDouble((double)e->collision_y)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->collision_other_x) && bbx_dict_set_new(ent, K->collision_other_x, PyFloat_FromDouble((double)e->collision_other_x)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->collision_other_y) && bbx_dict_set_new(ent, K->collision_other_y, PyFloat_FromDouble((double)e->collision_other_y)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->steering_angle) && bbx_dict_set_new(ent, K->steering_angle, PyFloat_FromDouble((double)e->steering_angle)) < 0) goto fail;
    if (e->route_x && e->route_y && e->route_size > 0) {
        if (bbx_dict_set_new(ent, K->route_x, bbx_float_array_to_pylist(e->route_x, e->route_size)) < 0) goto fail;
        if (bbx_dict_set_new(ent, K->route_y, bbx_float_array_to_pylist(e->route_y, e->route_size)) < 0) goto fail;
    }
    return ent;
fail:
    Py_DECREF(ent);
    return NULL;
}

static PyObject* bbx_build_road_entity_dict_uncached(const Entity* e) {
    const BbxMyGetKeys* K = &g_my_get_keys;
    PyObject* ent = PyDict_Copy(g_my_get_entity_base);
    if (!ent) return NULL;
    if (e->type != 0 && bbx_dict_set_new(ent, K->type, bbx_int_obj(e->type)) < 0) goto fail;
    if (e->array_size != 0 && bbx_dict_set_new(ent, K->array_size, PyLong_FromLong(e->array_size)) < 0) goto fail;
    if (e->traj_x && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_x, bbx_float_array_to_pylist(e->traj_x, e->array_size)) < 0) goto fail;
    if (e->traj_y && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_y, bbx_float_array_to_pylist(e->traj_y, e->array_size)) < 0) goto fail;
    if (e->traj_z && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_z, bbx_float_array_to_pylist(e->traj_z, e->array_size)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->width) && bbx_dict_set_new(ent, K->width, PyFloat_FromDouble((double)e->width)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->length) && bbx_dict_set_new(ent, K->length, PyFloat_FromDouble((double)e->length)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->height) && bbx_dict_set_new(ent, K->height, PyFloat_FromDouble((double)e->height)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->goal_position_x) && bbx_dict_set_new(ent, K->goal_position_x, PyFloat_FromDouble((double)e->goal_position_x)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->goal_position_y) && bbx_dict_set_new(ent, K->goal_position_y, PyFloat_FromDouble((double)e->goal_position_y)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->goal_position_z) && bbx_dict_set_new(ent, K->goal_position_z, PyFloat_FromDouble((double)e->goal_position_z)) < 0) goto fail;
    if (e->mark_as_expert != 0 && bbx_dict_set_new(ent, K->mark_as_expert, bbx_int_obj(e->mark_as_expert)) < 0) goto fail;
    return ent;
fail:
    Py_DECREF(ent);
    return NULL;
}

// ============================================================================
// Lazy C-backed list subclasses for env.get_state() (my_get)
// ============================================================================
// Eliminates eager Python object/dict/list materialization in my_get() while
// preserving 100% Python list/dict semantics, 0-ULP values, and copy-on-write
// mutation isolation across calls and across env.step().

typedef struct BbxListMethodCache {
    PyObject *extend;
    PyObject *pop;
    PyObject *remove;
    PyObject *sort;
    PyObject *index;
    PyObject *count;
    PyObject *reversed;
} BbxListMethodCache;

static BbxListMethodCache g_list_methods = {0};
static int g_bbx_lazy_types_ready = 0;

static int bbx_init_list_methods(void) {
    if (g_list_methods.extend) return 0;
#define _FETCH_LM(name, pyname) do { \
    PyObject *_m = PyObject_GetAttrString((PyObject*)&PyList_Type, pyname); \
    if (!_m) return -1; \
    g_list_methods.name = _m; \
} while (0)
    _FETCH_LM(extend, "extend");
    _FETCH_LM(pop, "pop");
    _FETCH_LM(remove, "remove");
    _FETCH_LM(sort, "sort");
    _FETCH_LM(index, "index");
    _FETCH_LM(count, "count");
    _FETCH_LM(reversed, "__reversed__");
#undef _FETCH_LM
    return 0;
}

static void bbx_clear_list_methods(void) {
    Py_CLEAR(g_list_methods.extend);
    Py_CLEAR(g_list_methods.pop);
    Py_CLEAR(g_list_methods.remove);
    Py_CLEAR(g_list_methods.sort);
    Py_CLEAR(g_list_methods.index);
    Py_CLEAR(g_list_methods.count);
    Py_CLEAR(g_list_methods.reversed);
}

static PyObject* bbx_call_list_method(PyObject* fn, PyObject* self, PyObject* args, PyObject* kwargs) {
    Py_ssize_t nargs = args ? PyTuple_GET_SIZE(args) : 0;
    PyObject* full = PyTuple_New(nargs + 1);
    if (!full) return NULL;
    Py_INCREF(self);
    PyTuple_SET_ITEM(full, 0, self);
    for (Py_ssize_t i = 0; i < nargs; i++) {
        PyObject* a = PyTuple_GET_ITEM(args, i);
        Py_INCREF(a);
        PyTuple_SET_ITEM(full, i + 1, a);
    }
    PyObject* res = PyObject_Call(fn, full, kwargs);
    Py_DECREF(full);
    return res;
}

static int bbx_adjust_index_bounds(Py_ssize_t len, PyObject* args, PyObject** out_val, Py_ssize_t* out_start, Py_ssize_t* out_stop) {
    Py_ssize_t start = 0;
    Py_ssize_t stop = len;
    PyObject* val = NULL;
    if (!PyArg_ParseTuple(args, "O|nn:index", &val, &start, &stop)) return -1;
    if (start < 0) {
        start += len;
        if (start < 0) start = 0;
    }
    if (stop < 0) {
        stop += len;
        if (stop < 0) stop = 0;
    }
    if (start > len) start = len;
    if (stop > len) stop = len;
    *out_val = val;
    *out_start = start;
    *out_stop = stop;
    return 0;
}

// Forward declarations of types
static PyTypeObject BbxFloatListType;
static PyTypeObject BbxFloatListIterType;
static PyTypeObject BbxIntListType;
static PyTypeObject BbxIntListIterType;
static PyTypeObject BbxEntityListType;
static PyTypeObject BbxEntityListIterType;
static PyObject* bbx_lazy_list_nb_add(PyObject* v, PyObject* w);

static PyNumberMethods bbx_lazy_list_as_number = {
    .nb_add = bbx_lazy_list_nb_add,
};

// --- BbxFloatList ---
typedef struct BbxFloatList {
    PyListObject base;
    int materialized;
    int length;
    const float* data;
    MapAsset* asset_owner;
    RouteData* route_owner;
    float* owned_buf;
} BbxFloatList;

typedef struct BbxFloatListIter {
    PyObject_HEAD
    BbxFloatList* seq;
    Py_ssize_t index;
    int reversed;
} BbxFloatListIter;

static void bbx_float_list_release_backing(BbxFloatList* self) {
    if (self->asset_owner) {
        map_asset_release(self->asset_owner);
        self->asset_owner = NULL;
    }
    if (self->route_owner) {
        route_data_release(self->route_owner);
        self->route_owner = NULL;
    }
    if (self->owned_buf) {
        free(self->owned_buf);
        self->owned_buf = NULL;
    }
    self->data = NULL;
    self->length = 0;
}

static int bbx_float_list_materialize(BbxFloatList* self) {
    if (self->materialized) return 0;
    if (bbx_init_my_get_keys() < 0) return -1;
    int n = self->length;
    if (n > 0) {
        PyObject* tmp = PyList_New(n);
        if (!tmp) return -1;
        const float* d = self->data;
        for (int i = 0; i < n; i++) {
            PyObject* fv = bbx_float_obj(d[i]);
            if (!fv) { Py_DECREF(tmp); return -1; }
            PyList_SET_ITEM(tmp, i, fv);
        }
        int rc = PyList_SetSlice((PyObject*)self, 0, 0, tmp);
        Py_DECREF(tmp);
        if (rc < 0) return -1;
    }
    bbx_float_list_release_backing(self);
    self->materialized = 1;
    return 0;
}

static PyObject* bbx_float_list_to_plain_list(BbxFloatList* self) {
    if (self->materialized) {
        return PyList_GetSlice((PyObject*)self, 0, PyList_GET_SIZE(self));
    }
    if (bbx_init_my_get_keys() < 0) return NULL;
    PyObject* out = PyList_New(self->length);
    if (!out) return NULL;
    const float* d = self->data;
    for (int i = 0; i < self->length; i++) {
        PyObject* fv = bbx_float_obj(d[i]);
        if (!fv) { Py_DECREF(out); return NULL; }
        PyList_SET_ITEM(out, i, fv);
    }
    return out;
}

static void bbx_float_list_dealloc(BbxFloatList* self) {
    bbx_float_list_release_backing(self);
    PyList_Type.tp_dealloc((PyObject*)self);
}

static int bbx_float_list_traverse(BbxFloatList* self, visitproc visit, void* arg) {
    return PyList_Type.tp_traverse((PyObject*)self, visit, arg);
}

static int bbx_float_list_clear(BbxFloatList* self) {
    return PyList_Type.tp_clear((PyObject*)self);
}

static Py_ssize_t bbx_float_list_len(BbxFloatList* self) {
    return self->materialized ? PyList_GET_SIZE(self) : (Py_ssize_t)self->length;
}

static PyObject* bbx_float_list_item(BbxFloatList* self, Py_ssize_t i) {
    if (self->materialized) {
        return PyList_Type.tp_as_sequence->sq_item((PyObject*)self, i);
    }
    if (i < 0 || i >= self->length) {
        PyErr_SetString(PyExc_IndexError, "list index out of range");
        return NULL;
    }
    if (bbx_init_my_get_keys() < 0) return NULL;
    return bbx_float_obj(self->data[i]);
}

static PyObject* bbx_float_list_subscript(BbxFloatList* self, PyObject* item) {
    if (self->materialized) {
        return PyList_Type.tp_as_mapping->mp_subscript((PyObject*)self, item);
    }
    if (PyIndex_Check(item)) {
        Py_ssize_t i = PyNumber_AsSsize_t(item, PyExc_IndexError);
        if (i == -1 && PyErr_Occurred()) return NULL;
        if (i < 0) i += self->length;
        return bbx_float_list_item(self, i);
    }
    if (PySlice_Check(item)) {
        Py_ssize_t start, stop, step;
        if (PySlice_Unpack(item, &start, &stop, &step) < 0) return NULL;
        Py_ssize_t slicelen = PySlice_AdjustIndices(self->length, &start, &stop, step);
        if (bbx_init_my_get_keys() < 0) return NULL;
        PyObject* out = PyList_New(slicelen);
        if (!out) return NULL;
        Py_ssize_t cur = start;
        for (Py_ssize_t k = 0; k < slicelen; k++, cur += step) {
            PyObject* fv = bbx_float_obj(self->data[cur]);
            if (!fv) { Py_DECREF(out); return NULL; }
            PyList_SET_ITEM(out, k, fv);
        }
        return out;
    }
    PyErr_Format(PyExc_TypeError, "list indices must be integers or slices, not %.200s", Py_TYPE(item)->tp_name);
    return NULL;
}

static int bbx_float_list_ass_item(BbxFloatList* self, Py_ssize_t i, PyObject* v) {
    if (bbx_float_list_materialize(self) < 0) return -1;
    return PyList_Type.tp_as_sequence->sq_ass_item((PyObject*)self, i, v);
}

static int bbx_float_list_ass_subscript(BbxFloatList* self, PyObject* item, PyObject* value) {
    if (bbx_float_list_materialize(self) < 0) return -1;
    return PyList_Type.tp_as_mapping->mp_ass_subscript((PyObject*)self, item, value);
}

static int bbx_float_list_contains(BbxFloatList* self, PyObject* el) {
    if (self->materialized) {
        return PyList_Type.tp_as_sequence->sq_contains((PyObject*)self, el);
    }
    if (PyFloat_CheckExact(el)) {
        double v = PyFloat_AS_DOUBLE(el);
        for (int i = 0; i < self->length; i++) {
            if ((double)self->data[i] == v) return 1;
        }
        return 0;
    }
    if (bbx_init_my_get_keys() < 0) return -1;
    for (int i = 0; i < self->length; i++) {
        PyObject* fv = bbx_float_obj(self->data[i]);
        if (!fv) return -1;
        int cmp = PyObject_RichCompareBool(fv, el, Py_EQ);
        Py_DECREF(fv);
        if (cmp != 0) return cmp;
    }
    return 0;
}

static PyObject* bbx_float_list_concat(BbxFloatList* self, PyObject* other) {
    if (!PyList_Check(other)) {
        PyErr_Format(PyExc_TypeError, "can only concatenate list (not \"%.200s\") to list", Py_TYPE(other)->tp_name);
        return NULL;
    }
    PyObject* out = bbx_float_list_to_plain_list(self);
    if (!out) return NULL;
    if (PyList_CheckExact(other)) {
        Py_ssize_t n2 = PyList_GET_SIZE(other);
        for (Py_ssize_t i = 0; i < n2; i++) {
            if (PyList_Append(out, PyList_GET_ITEM(other, i)) < 0) { Py_DECREF(out); return NULL; }
        }
        return out;
    }
    PyObject* it = PyObject_GetIter(other);
    if (!it) { Py_DECREF(out); return NULL; }
    PyObject* item;
    while ((item = PyIter_Next(it)) != NULL) {
        int rc = PyList_Append(out, item);
        Py_DECREF(item);
        if (rc < 0) { Py_DECREF(it); Py_DECREF(out); return NULL; }
    }
    Py_DECREF(it);
    if (PyErr_Occurred()) { Py_DECREF(out); return NULL; }
    return out;
}

static PyObject* bbx_float_list_repeat(BbxFloatList* self, Py_ssize_t n) {
    if (self->materialized) {
        return PyList_Type.tp_as_sequence->sq_repeat((PyObject*)self, n);
    }
    if (n <= 0 || self->length == 0) return PyList_New(0);
    if (self->length > PY_SSIZE_T_MAX / n) return PyErr_NoMemory();
    Py_ssize_t total = (Py_ssize_t)self->length * n;
    if (bbx_init_my_get_keys() < 0) return NULL;
    PyObject* out = PyList_New(total);
    if (!out) return NULL;
    for (int i = 0; i < self->length; i++) {
        PyObject* fv = bbx_float_obj(self->data[i]);
        if (!fv) { Py_DECREF(out); return NULL; }
        PyList_SET_ITEM(out, i, fv);
        for (Py_ssize_t r = 1; r < n; r++) {
            Py_INCREF(fv);
            PyList_SET_ITEM(out, r * (Py_ssize_t)self->length + i, fv);
        }
    }
    return out;
}

static PyObject* bbx_float_list_inplace_concat(BbxFloatList* self, PyObject* other) {
    if (bbx_float_list_materialize(self) < 0) return NULL;
    return PyList_Type.tp_as_sequence->sq_inplace_concat((PyObject*)self, other);
}

static PyObject* bbx_float_list_inplace_repeat(BbxFloatList* self, Py_ssize_t n) {
    if (bbx_float_list_materialize(self) < 0) return NULL;
    return PyList_Type.tp_as_sequence->sq_inplace_repeat((PyObject*)self, n);
}

static PyObject* bbx_float_list_repr(BbxFloatList* self) {
    if (self->materialized) return PyList_Type.tp_repr((PyObject*)self);
    PyObject* plain = bbx_float_list_to_plain_list(self);
    if (!plain) return NULL;
    PyObject* r = PyObject_Repr(plain);
    Py_DECREF(plain);
    return r;
}

static PyObject* bbx_float_list_richcompare(PyObject* v, PyObject* w, int op) {
    if (!PyList_Check(w)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    BbxFloatList* a = (BbxFloatList*)v;
    if (v == w && (op == Py_EQ || op == Py_NE)) {
        return PyBool_FromLong(op == Py_EQ);
    }
    if (a->materialized && PyList_CheckExact(w)) {
        return PyList_Type.tp_richcompare(v, w, op);
    }
    if (!a->materialized && Py_IS_TYPE(w, &BbxFloatListType) && !((BbxFloatList*)w)->materialized) {
        BbxFloatList* b = (BbxFloatList*)w;
        int na = a->length, nb = b->length;
        if (op == Py_EQ || op == Py_NE) {
            if (na != nb) return PyBool_FromLong(op == Py_NE);
            for (int i = 0; i < na; i++) {
                if (!(a->data[i] == b->data[i])) return PyBool_FromLong(op == Py_NE);
            }
            return PyBool_FromLong(op == Py_EQ);
        }
        int nmin = (na < nb) ? na : nb;
        for (int i = 0; i < nmin; i++) {
            double da = (double)a->data[i];
            double db = (double)b->data[i];
            if (!(da == db)) {
                int res = 0;
                switch (op) {
                    case Py_LT: res = (da < db); break;
                    case Py_LE: res = (da <= db); break;
                    case Py_GT: res = (da > db); break;
                    case Py_GE: res = (da >= db); break;
                    default: break;
                }
                return PyBool_FromLong(res);
            }
        }
        int res = 0;
        switch (op) {
            case Py_LT: res = (na < nb); break;
            case Py_LE: res = (na <= nb); break;
            case Py_GT: res = (na > nb); break;
            case Py_GE: res = (na >= nb); break;
            default: break;
        }
        return PyBool_FromLong(res);
    }
    // General case against plain list or materialized subclass
    Py_ssize_t na = bbx_float_list_len(a);
    Py_ssize_t nb = PySequence_Size(w);
    if (nb < 0) return NULL;
    if ((op == Py_EQ || op == Py_NE) && na != nb) {
        return PyBool_FromLong(op == Py_NE);
    }
    Py_ssize_t nmin = (na < nb) ? na : nb;
    if (bbx_init_my_get_keys() < 0) return NULL;
    int w_exact = PyList_CheckExact(w);
    for (Py_ssize_t i = 0; i < nmin; i++) {
        PyObject* bi = w_exact ? PyList_GET_ITEM(w, i) : PySequence_GetItem(w, i);
        if (!bi) return NULL;
        if (!a->materialized && PyFloat_CheckExact(bi)) {
            double da = (double)a->data[i];
            double db = PyFloat_AS_DOUBLE(bi);
            if (!w_exact) Py_DECREF(bi);
            if (da == db) continue;
            if (op == Py_EQ) Py_RETURN_FALSE;
            if (op == Py_NE) Py_RETURN_TRUE;
            int res = 0;
            switch (op) {
                case Py_LT: res = (da < db); break;
                case Py_LE: res = (da <= db); break;
                case Py_GT: res = (da > db); break;
                case Py_GE: res = (da >= db); break;
                default: break;
            }
            return PyBool_FromLong(res);
        }
        PyObject* ai = a->materialized ? Py_NewRef(PyList_GET_ITEM(a, i)) : bbx_float_obj(a->data[i]);
        if (!ai) { if (!w_exact) Py_DECREF(bi); return NULL; }
        int eq = PyObject_RichCompareBool(ai, bi, Py_EQ);
        if (eq < 0) { Py_DECREF(ai); if (!w_exact) Py_DECREF(bi); return NULL; }
        if (!eq) {
            if (op == Py_EQ) { Py_DECREF(ai); if (!w_exact) Py_DECREF(bi); Py_RETURN_FALSE; }
            if (op == Py_NE) { Py_DECREF(ai); if (!w_exact) Py_DECREF(bi); Py_RETURN_TRUE; }
            PyObject* r = PyObject_RichCompare(ai, bi, op);
            Py_DECREF(ai);
            if (!w_exact) Py_DECREF(bi);
            return r;
        }
        Py_DECREF(ai);
        if (!w_exact) Py_DECREF(bi);
    }
    int res = 0;
    switch (op) {
        case Py_EQ: res = (na == nb); break;
        case Py_NE: res = (na != nb); break;
        case Py_LT: res = (na < nb); break;
        case Py_LE: res = (na <= nb); break;
        case Py_GT: res = (na > nb); break;
        case Py_GE: res = (na >= nb); break;
        default: break;
    }
    return PyBool_FromLong(res);
}

static PyObject* bbx_float_list_iter_new(BbxFloatList* seq, int reversed) {
    BbxFloatListIter* it = PyObject_GC_New(BbxFloatListIter, &BbxFloatListIterType);
    if (!it) return NULL;
    Py_INCREF(seq);
    it->seq = seq;
    it->reversed = reversed;
    it->index = reversed ? (bbx_float_list_len(seq) - 1) : 0;
    PyObject_GC_Track(it);
    return (PyObject*)it;
}

static PyObject* bbx_float_list_iter(BbxFloatList* self) {
    if (self->materialized) return PyList_Type.tp_iter((PyObject*)self);
    return bbx_float_list_iter_new(self, 0);
}

static void bbx_float_list_iter_dealloc(BbxFloatListIter* it) {
    PyObject_GC_UnTrack(it);
    Py_XDECREF(it->seq);
    PyObject_GC_Del(it);
}

static int bbx_float_list_iter_traverse(BbxFloatListIter* it, visitproc visit, void* arg) {
    Py_VISIT(it->seq);
    return 0;
}

static int bbx_float_list_iter_clear(BbxFloatListIter* it) {
    Py_CLEAR(it->seq);
    return 0;
}

static PyObject* bbx_float_list_iter_next(BbxFloatListIter* it) {
    BbxFloatList* seq = it->seq;
    if (!seq) return NULL;
    Py_ssize_t len = bbx_float_list_len(seq);
    if (it->reversed) {
        if (it->index < 0 || it->index >= len) {
            Py_CLEAR(it->seq);
            return NULL;
        }
        Py_ssize_t idx = it->index--;
        if (seq->materialized) {
            PyObject* item = PyList_GET_ITEM(seq, idx);
            Py_INCREF(item);
            return item;
        }
        if (bbx_init_my_get_keys() < 0) return NULL;
        return bbx_float_obj(seq->data[idx]);
    }
    if (it->index >= len) {
        Py_CLEAR(it->seq);
        return NULL;
    }
    Py_ssize_t idx = it->index++;
    if (seq->materialized) {
        PyObject* item = PyList_GET_ITEM(seq, idx);
        Py_INCREF(item);
        return item;
    }
    if (bbx_init_my_get_keys() < 0) return NULL;
    return bbx_float_obj(seq->data[idx]);
}

static PyObject* bbx_float_list_iter_len_hint(BbxFloatListIter* it, PyObject* Py_UNUSED(ignored)) {
    if (!it->seq) return PyLong_FromLong(0);
    Py_ssize_t len = bbx_float_list_len(it->seq);
    Py_ssize_t rem = it->reversed ? (it->index + 1) : (len - it->index);
    if (rem < 0) rem = 0;
    if (rem > len) rem = len;
    return PyLong_FromSsize_t(rem);
}

static PyMethodDef bbx_float_list_iter_methods[] = {
    {"__length_hint__", (PyCFunction)bbx_float_list_iter_len_hint, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject BbxFloatListIterType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pufferlib.ocean.drive.binding._BbxFloatListIter",
    .tp_basicsize = sizeof(BbxFloatListIter),
    .tp_dealloc = (destructor)bbx_float_list_iter_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_traverse = (traverseproc)bbx_float_list_iter_traverse,
    .tp_clear = (inquiry)bbx_float_list_iter_clear,
    .tp_iter = PyObject_SelfIter,
    .tp_iternext = (iternextfunc)bbx_float_list_iter_next,
    .tp_methods = bbx_float_list_iter_methods,
};

static PyObject* bbx_fl_append(BbxFloatList* self, PyObject* arg) {
    if (bbx_float_list_materialize(self) < 0) return NULL;
    if (PyList_Append((PyObject*)self, arg) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_fl_insert(BbxFloatList* self, PyObject* args) {
    Py_ssize_t idx;
    PyObject* obj;
    if (!PyArg_ParseTuple(args, "nO:insert", &idx, &obj)) return NULL;
    if (bbx_float_list_materialize(self) < 0) return NULL;
    if (PyList_Insert((PyObject*)self, idx, obj) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_fl_extend(BbxFloatList* self, PyObject* args) {
    if (bbx_float_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.extend, (PyObject*)self, args, NULL);
}
static PyObject* bbx_fl_pop(BbxFloatList* self, PyObject* args) {
    if (bbx_float_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.pop, (PyObject*)self, args, NULL);
}
static PyObject* bbx_fl_remove(BbxFloatList* self, PyObject* args) {
    if (bbx_float_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.remove, (PyObject*)self, args, NULL);
}
static PyObject* bbx_fl_clear(BbxFloatList* self, PyObject* Py_UNUSED(ignored)) {
    if (!self->materialized) {
        bbx_float_list_release_backing(self);
        self->materialized = 1;
        Py_RETURN_NONE;
    }
    if (PyList_SetSlice((PyObject*)self, 0, PyList_GET_SIZE(self), NULL) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_fl_sort(BbxFloatList* self, PyObject* args, PyObject* kwargs) {
    if (bbx_float_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.sort, (PyObject*)self, args, kwargs);
}
static PyObject* bbx_fl_reverse(BbxFloatList* self, PyObject* Py_UNUSED(ignored)) {
    if (bbx_float_list_materialize(self) < 0) return NULL;
    if (PyList_Reverse((PyObject*)self) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_fl_copy(BbxFloatList* self, PyObject* Py_UNUSED(ignored)) {
    return bbx_float_list_to_plain_list(self);
}
static PyObject* bbx_fl_index(BbxFloatList* self, PyObject* args) {
    if (self->materialized) {
        if (bbx_init_list_methods() < 0) return NULL;
        return bbx_call_list_method(g_list_methods.index, (PyObject*)self, args, NULL);
    }
    PyObject* val = NULL;
    Py_ssize_t start = 0, stop = 0;
    if (bbx_adjust_index_bounds(self->length, args, &val, &start, &stop) < 0) return NULL;
    if (PyFloat_CheckExact(val)) {
        double target = PyFloat_AS_DOUBLE(val);
        for (Py_ssize_t i = start; i < stop; i++) {
            if ((double)self->data[i] == target) return PyLong_FromSsize_t(i);
        }
        PyErr_Format(PyExc_ValueError, "%R is not in list", val);
        return NULL;
    }
    if (bbx_init_my_get_keys() < 0) return NULL;
    for (Py_ssize_t i = start; i < stop; i++) {
        PyObject* fv = bbx_float_obj(self->data[i]);
        if (!fv) return NULL;
        int eq = PyObject_RichCompareBool(fv, val, Py_EQ);
        Py_DECREF(fv);
        if (eq < 0) return NULL;
        if (eq) return PyLong_FromSsize_t(i);
    }
    PyErr_Format(PyExc_ValueError, "%R is not in list", val);
    return NULL;
}
static PyObject* bbx_fl_count(BbxFloatList* self, PyObject* val) {
    if (self->materialized) {
        if (bbx_init_list_methods() < 0) return NULL;
        PyObject* t = PyTuple_Pack(1, val);
        if (!t) return NULL;
        PyObject* r = bbx_call_list_method(g_list_methods.count, (PyObject*)self, t, NULL);
        Py_DECREF(t);
        return r;
    }
    Py_ssize_t cnt = 0;
    if (PyFloat_CheckExact(val)) {
        double target = PyFloat_AS_DOUBLE(val);
        for (int i = 0; i < self->length; i++) {
            if ((double)self->data[i] == target) cnt++;
        }
        return PyLong_FromSsize_t(cnt);
    }
    if (bbx_init_my_get_keys() < 0) return NULL;
    for (int i = 0; i < self->length; i++) {
        PyObject* fv = bbx_float_obj(self->data[i]);
        if (!fv) return NULL;
        int eq = PyObject_RichCompareBool(fv, val, Py_EQ);
        Py_DECREF(fv);
        if (eq < 0) return NULL;
        if (eq) cnt++;
    }
    return PyLong_FromSsize_t(cnt);
}
static PyObject* bbx_fl_reversed(BbxFloatList* self, PyObject* Py_UNUSED(ignored)) {
    if (self->materialized) {
        if (bbx_init_list_methods() < 0) return NULL;
        return bbx_call_list_method(g_list_methods.reversed, (PyObject*)self, NULL, NULL);
    }
    return bbx_float_list_iter_new(self, 1);
}
static PyObject* bbx_fl_reduce(BbxFloatList* self, PyObject* args) {
    (void)args;
    PyObject* plain = bbx_float_list_to_plain_list(self);
    if (!plain) return NULL;
    PyObject* tup = Py_BuildValue("(O(N))", (PyObject*)&PyList_Type, plain);
    return tup;
}
static PyObject* bbx_fl_deepcopy(BbxFloatList* self, PyObject* memo) {
    (void)memo;
    return bbx_float_list_to_plain_list(self);
}
static PyObject* bbx_fl_array(BbxFloatList* self, PyObject* args, PyObject* kwargs) {
    static char* kwlist[] = {"dtype", "copy", NULL};
    PyObject* dtype_obj = Py_None;
    PyObject* copy_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|OO:__array__", kwlist, &dtype_obj, &copy_obj)) {
        return NULL;
    }
    if (copy_obj != Py_None) {
        int copy_flag = PyObject_IsTrue(copy_obj);
        if (copy_flag < 0) return NULL;
        if (!copy_flag) {
            PyErr_SetString(PyExc_ValueError, "Unable to avoid copy while creating an array as requested.");
            return NULL;
        }
    }
    PyArray_Descr* descr = NULL;
    if (dtype_obj != Py_None) {
        if (!PyArray_DescrConverter(dtype_obj, &descr)) return NULL;
    }
    if (self->materialized) {
        PyObject* plain = bbx_float_list_to_plain_list(self);
        if (!plain) { Py_XDECREF(descr); return NULL; }
        PyObject* res = PyArray_FromAny(plain, descr, 0, 0, NPY_ARRAY_ENSURECOPY, NULL);
        Py_DECREF(plain);
        return res;
    }
    npy_intp dim = (npy_intp)self->length;
    if (descr && descr->type_num == NPY_FLOAT && PyArray_ISNBO(descr->byteorder)) {
        Py_DECREF(descr);
        PyObject* arr = PyArray_SimpleNew(1, &dim, NPY_FLOAT);
        if (!arr) return NULL;
        if (self->length > 0) {
            memcpy(PyArray_DATA((PyArrayObject*)arr), self->data, (size_t)self->length * sizeof(float));
        }
        return arr;
    }
    PyObject* arr = PyArray_SimpleNew(1, &dim, NPY_DOUBLE);
    if (!arr) { Py_XDECREF(descr); return NULL; }
    double* dst = (double*)PyArray_DATA((PyArrayObject*)arr);
    const float* src = self->data;
    for (int i = 0; i < self->length; i++) dst[i] = (double)src[i];
    if (descr) {
        if (descr->type_num == NPY_DOUBLE && PyArray_ISNBO(descr->byteorder)) {
            Py_DECREF(descr);
            return arr;
        }
        PyObject* cast = PyArray_FromArray((PyArrayObject*)arr, descr, NPY_ARRAY_FORCECAST);
        Py_DECREF(arr);
        return cast;
    }
    return arr;
}

static PySequenceMethods bbx_float_list_as_seq = {
    .sq_length = (lenfunc)bbx_float_list_len,
    .sq_concat = (binaryfunc)bbx_float_list_concat,
    .sq_repeat = (ssizeargfunc)bbx_float_list_repeat,
    .sq_item = (ssizeargfunc)bbx_float_list_item,
    .sq_ass_item = (ssizeobjargproc)bbx_float_list_ass_item,
    .sq_contains = (objobjproc)bbx_float_list_contains,
    .sq_inplace_concat = (binaryfunc)bbx_float_list_inplace_concat,
    .sq_inplace_repeat = (ssizeargfunc)bbx_float_list_inplace_repeat,
};

static PyMappingMethods bbx_float_list_as_map = {
    .mp_length = (lenfunc)bbx_float_list_len,
    .mp_subscript = (binaryfunc)bbx_float_list_subscript,
    .mp_ass_subscript = (objobjargproc)bbx_float_list_ass_subscript,
};

static PyMethodDef bbx_float_list_methods[] = {
    {"append", (PyCFunction)bbx_fl_append, METH_O, NULL},
    {"insert", (PyCFunction)bbx_fl_insert, METH_VARARGS, NULL},
    {"extend", (PyCFunction)bbx_fl_extend, METH_VARARGS, NULL},
    {"pop", (PyCFunction)bbx_fl_pop, METH_VARARGS, NULL},
    {"remove", (PyCFunction)bbx_fl_remove, METH_VARARGS, NULL},
    {"clear", (PyCFunction)bbx_fl_clear, METH_NOARGS, NULL},
    {"sort", (PyCFunction)(void (*)(void))bbx_fl_sort, METH_VARARGS | METH_KEYWORDS, NULL},
    {"reverse", (PyCFunction)bbx_fl_reverse, METH_NOARGS, NULL},
    {"copy", (PyCFunction)bbx_fl_copy, METH_NOARGS, NULL},
    {"index", (PyCFunction)bbx_fl_index, METH_VARARGS, NULL},
    {"count", (PyCFunction)bbx_fl_count, METH_O, NULL},
    {"__reversed__", (PyCFunction)bbx_fl_reversed, METH_NOARGS, NULL},
    {"__reduce__", (PyCFunction)bbx_fl_reduce, METH_VARARGS, NULL},
    {"__reduce_ex__", (PyCFunction)bbx_fl_reduce, METH_VARARGS, NULL},
    {"__deepcopy__", (PyCFunction)bbx_fl_deepcopy, METH_O, NULL},
    {"__array__", (PyCFunction)(void (*)(void))bbx_fl_array, METH_VARARGS | METH_KEYWORDS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject BbxFloatListType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pufferlib.ocean.drive.binding._BbxFloatList",
    .tp_basicsize = sizeof(BbxFloatList),
    .tp_dealloc = (destructor)bbx_float_list_dealloc,
    .tp_repr = (reprfunc)bbx_float_list_repr,
    .tp_as_number = &bbx_lazy_list_as_number,
    .tp_as_sequence = &bbx_float_list_as_seq,
    .tp_as_mapping = &bbx_float_list_as_map,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_traverse = (traverseproc)bbx_float_list_traverse,
    .tp_clear = (inquiry)bbx_float_list_clear,
    .tp_richcompare = bbx_float_list_richcompare,
    .tp_iter = (getiterfunc)bbx_float_list_iter,
    .tp_methods = bbx_float_list_methods,
    .tp_base = &PyList_Type,
};

static PyObject* bbx_float_list_new_asset(const float* data, int n, MapAsset* asset) {
    if (!data || n <= 0) Py_RETURN_NONE;
    BbxFloatList* obj = (BbxFloatList*)BbxFloatListType.tp_alloc(&BbxFloatListType, 0);
    if (!obj) return NULL;
    obj->materialized = 0;
    obj->length = n;
    obj->data = data;
    obj->asset_owner = map_asset_retain(asset);
    return (PyObject*)obj;
}

static PyObject* bbx_float_list_new_route(const float* data, int n, RouteData* rd) {
    if (!data || n <= 0) Py_RETURN_NONE;
    BbxFloatList* obj = (BbxFloatList*)BbxFloatListType.tp_alloc(&BbxFloatListType, 0);
    if (!obj) return NULL;
    obj->materialized = 0;
    obj->length = n;
    obj->data = data;
    obj->route_owner = route_data_retain(rd);
    return (PyObject*)obj;
}

static PyObject* bbx_float_list_new_copy(const float* data, int n) {
    if (!data || n <= 0) Py_RETURN_NONE;
    float* buf = (float*)malloc((size_t)n * sizeof(float));
    if (!buf) return PyErr_NoMemory();
    memcpy(buf, data, (size_t)n * sizeof(float));
    BbxFloatList* obj = (BbxFloatList*)BbxFloatListType.tp_alloc(&BbxFloatListType, 0);
    if (!obj) { free(buf); return NULL; }
    obj->materialized = 0;
    obj->length = n;
    obj->data = buf;
    obj->owned_buf = buf;
    return (PyObject*)obj;
}

// --- BbxIntList ---
typedef struct BbxIntList {
    PyListObject base;
    int materialized;
    int length;
    const int* data;
    MapAsset* asset_owner;
    int* owned_buf;
} BbxIntList;

typedef struct BbxIntListIter {
    PyObject_HEAD
    BbxIntList* seq;
    Py_ssize_t index;
    int reversed;
} BbxIntListIter;

static void bbx_int_list_release_backing(BbxIntList* self) {
    if (self->asset_owner) {
        map_asset_release(self->asset_owner);
        self->asset_owner = NULL;
    }
    if (self->owned_buf) {
        free(self->owned_buf);
        self->owned_buf = NULL;
    }
    self->data = NULL;
    self->length = 0;
}

static int bbx_int_list_materialize(BbxIntList* self) {
    if (self->materialized) return 0;
    if (bbx_init_my_get_keys() < 0) return -1;
    int n = self->length;
    if (n > 0) {
        PyObject* tmp = PyList_New(n);
        if (!tmp) return -1;
        const int* d = self->data;
        for (int i = 0; i < n; i++) {
            PyObject* iv = bbx_int_obj(d[i]);
            if (!iv) { Py_DECREF(tmp); return -1; }
            PyList_SET_ITEM(tmp, i, iv);
        }
        int rc = PyList_SetSlice((PyObject*)self, 0, 0, tmp);
        Py_DECREF(tmp);
        if (rc < 0) return -1;
    }
    bbx_int_list_release_backing(self);
    self->materialized = 1;
    return 0;
}

static PyObject* bbx_int_list_to_plain_list(BbxIntList* self) {
    if (self->materialized) {
        return PyList_GetSlice((PyObject*)self, 0, PyList_GET_SIZE(self));
    }
    if (bbx_init_my_get_keys() < 0) return NULL;
    PyObject* out = PyList_New(self->length);
    if (!out) return NULL;
    const int* d = self->data;
    for (int i = 0; i < self->length; i++) {
        PyObject* iv = bbx_int_obj(d[i]);
        if (!iv) { Py_DECREF(out); return NULL; }
        PyList_SET_ITEM(out, i, iv);
    }
    return out;
}

static void bbx_int_list_dealloc(BbxIntList* self) {
    bbx_int_list_release_backing(self);
    PyList_Type.tp_dealloc((PyObject*)self);
}

static int bbx_int_list_traverse(BbxIntList* self, visitproc visit, void* arg) {
    return PyList_Type.tp_traverse((PyObject*)self, visit, arg);
}

static int bbx_int_list_clear(BbxIntList* self) {
    return PyList_Type.tp_clear((PyObject*)self);
}

static Py_ssize_t bbx_int_list_len(BbxIntList* self) {
    return self->materialized ? PyList_GET_SIZE(self) : (Py_ssize_t)self->length;
}

static PyObject* bbx_int_list_item(BbxIntList* self, Py_ssize_t i) {
    if (self->materialized) {
        return PyList_Type.tp_as_sequence->sq_item((PyObject*)self, i);
    }
    if (i < 0 || i >= self->length) {
        PyErr_SetString(PyExc_IndexError, "list index out of range");
        return NULL;
    }
    if (bbx_init_my_get_keys() < 0) return NULL;
    return bbx_int_obj(self->data[i]);
}

static PyObject* bbx_int_list_subscript(BbxIntList* self, PyObject* item) {
    if (self->materialized) {
        return PyList_Type.tp_as_mapping->mp_subscript((PyObject*)self, item);
    }
    if (PyIndex_Check(item)) {
        Py_ssize_t i = PyNumber_AsSsize_t(item, PyExc_IndexError);
        if (i == -1 && PyErr_Occurred()) return NULL;
        if (i < 0) i += self->length;
        return bbx_int_list_item(self, i);
    }
    if (PySlice_Check(item)) {
        Py_ssize_t start, stop, step;
        if (PySlice_Unpack(item, &start, &stop, &step) < 0) return NULL;
        Py_ssize_t slicelen = PySlice_AdjustIndices(self->length, &start, &stop, step);
        if (bbx_init_my_get_keys() < 0) return NULL;
        PyObject* out = PyList_New(slicelen);
        if (!out) return NULL;
        Py_ssize_t cur = start;
        for (Py_ssize_t k = 0; k < slicelen; k++, cur += step) {
            PyObject* iv = bbx_int_obj(self->data[cur]);
            if (!iv) { Py_DECREF(out); return NULL; }
            PyList_SET_ITEM(out, k, iv);
        }
        return out;
    }
    PyErr_Format(PyExc_TypeError, "list indices must be integers or slices, not %.200s", Py_TYPE(item)->tp_name);
    return NULL;
}

static int bbx_int_list_ass_item(BbxIntList* self, Py_ssize_t i, PyObject* v) {
    if (bbx_int_list_materialize(self) < 0) return -1;
    return PyList_Type.tp_as_sequence->sq_ass_item((PyObject*)self, i, v);
}

static int bbx_int_list_ass_subscript(BbxIntList* self, PyObject* item, PyObject* value) {
    if (bbx_int_list_materialize(self) < 0) return -1;
    return PyList_Type.tp_as_mapping->mp_ass_subscript((PyObject*)self, item, value);
}

static int bbx_int_list_contains(BbxIntList* self, PyObject* el) {
    if (self->materialized) {
        return PyList_Type.tp_as_sequence->sq_contains((PyObject*)self, el);
    }
    if (PyLong_CheckExact(el)) {
        int ov = 0;
        long v = PyLong_AsLongAndOverflow(el, &ov);
        if (ov != 0 || v < INT_MIN || v > INT_MAX) return 0;
        for (int i = 0; i < self->length; i++) {
            if (self->data[i] == (int)v) return 1;
        }
        return 0;
    }
    if (bbx_init_my_get_keys() < 0) return -1;
    for (int i = 0; i < self->length; i++) {
        PyObject* iv = bbx_int_obj(self->data[i]);
        if (!iv) return -1;
        int cmp = PyObject_RichCompareBool(iv, el, Py_EQ);
        Py_DECREF(iv);
        if (cmp != 0) return cmp;
    }
    return 0;
}

static PyObject* bbx_int_list_concat(BbxIntList* self, PyObject* other) {
    if (!PyList_Check(other)) {
        PyErr_Format(PyExc_TypeError, "can only concatenate list (not \"%.200s\") to list", Py_TYPE(other)->tp_name);
        return NULL;
    }
    PyObject* out = bbx_int_list_to_plain_list(self);
    if (!out) return NULL;
    if (PyList_CheckExact(other)) {
        Py_ssize_t n2 = PyList_GET_SIZE(other);
        for (Py_ssize_t i = 0; i < n2; i++) {
            if (PyList_Append(out, PyList_GET_ITEM(other, i)) < 0) { Py_DECREF(out); return NULL; }
        }
        return out;
    }
    PyObject* it = PyObject_GetIter(other);
    if (!it) { Py_DECREF(out); return NULL; }
    PyObject* item;
    while ((item = PyIter_Next(it)) != NULL) {
        int rc = PyList_Append(out, item);
        Py_DECREF(item);
        if (rc < 0) { Py_DECREF(it); Py_DECREF(out); return NULL; }
    }
    Py_DECREF(it);
    if (PyErr_Occurred()) { Py_DECREF(out); return NULL; }
    return out;
}

static PyObject* bbx_int_list_repeat(BbxIntList* self, Py_ssize_t n) {
    if (self->materialized) {
        return PyList_Type.tp_as_sequence->sq_repeat((PyObject*)self, n);
    }
    if (n <= 0 || self->length == 0) return PyList_New(0);
    if (self->length > PY_SSIZE_T_MAX / n) return PyErr_NoMemory();
    Py_ssize_t total = (Py_ssize_t)self->length * n;
    if (bbx_init_my_get_keys() < 0) return NULL;
    PyObject* out = PyList_New(total);
    if (!out) return NULL;
    for (int i = 0; i < self->length; i++) {
        PyObject* iv = bbx_int_obj(self->data[i]);
        if (!iv) { Py_DECREF(out); return NULL; }
        PyList_SET_ITEM(out, i, iv);
        for (Py_ssize_t r = 1; r < n; r++) {
            Py_INCREF(iv);
            PyList_SET_ITEM(out, r * (Py_ssize_t)self->length + i, iv);
        }
    }
    return out;
}

static PyObject* bbx_int_list_inplace_concat(BbxIntList* self, PyObject* other) {
    if (bbx_int_list_materialize(self) < 0) return NULL;
    return PyList_Type.tp_as_sequence->sq_inplace_concat((PyObject*)self, other);
}

static PyObject* bbx_int_list_inplace_repeat(BbxIntList* self, Py_ssize_t n) {
    if (bbx_int_list_materialize(self) < 0) return NULL;
    return PyList_Type.tp_as_sequence->sq_inplace_repeat((PyObject*)self, n);
}

static PyObject* bbx_int_list_repr(BbxIntList* self) {
    if (self->materialized) return PyList_Type.tp_repr((PyObject*)self);
    PyObject* plain = bbx_int_list_to_plain_list(self);
    if (!plain) return NULL;
    PyObject* r = PyObject_Repr(plain);
    Py_DECREF(plain);
    return r;
}

static PyObject* bbx_int_list_richcompare(PyObject* v, PyObject* w, int op) {
    if (!PyList_Check(w)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    BbxIntList* a = (BbxIntList*)v;
    if (v == w && (op == Py_EQ || op == Py_NE)) {
        return PyBool_FromLong(op == Py_EQ);
    }
    if (a->materialized && PyList_CheckExact(w)) {
        return PyList_Type.tp_richcompare(v, w, op);
    }
    if (!a->materialized && Py_IS_TYPE(w, &BbxIntListType) && !((BbxIntList*)w)->materialized) {
        BbxIntList* b = (BbxIntList*)w;
        int na = a->length, nb = b->length;
        if (op == Py_EQ || op == Py_NE) {
            if (na != nb) return PyBool_FromLong(op == Py_NE);
            if (a->data == b->data || memcmp(a->data, b->data, (size_t)na * sizeof(int)) == 0) {
                return PyBool_FromLong(op == Py_EQ);
            }
            return PyBool_FromLong(op == Py_NE);
        }
        int nmin = (na < nb) ? na : nb;
        for (int i = 0; i < nmin; i++) {
            if (a->data[i] != b->data[i]) {
                int res = 0;
                switch (op) {
                    case Py_LT: res = (a->data[i] < b->data[i]); break;
                    case Py_LE: res = (a->data[i] <= b->data[i]); break;
                    case Py_GT: res = (a->data[i] > b->data[i]); break;
                    case Py_GE: res = (a->data[i] >= b->data[i]); break;
                    default: break;
                }
                return PyBool_FromLong(res);
            }
        }
        int res = 0;
        switch (op) {
            case Py_LT: res = (na < nb); break;
            case Py_LE: res = (na <= nb); break;
            case Py_GT: res = (na > nb); break;
            case Py_GE: res = (na >= nb); break;
            default: break;
        }
        return PyBool_FromLong(res);
    }
    Py_ssize_t na = bbx_int_list_len(a);
    Py_ssize_t nb = PySequence_Size(w);
    if (nb < 0) return NULL;
    if ((op == Py_EQ || op == Py_NE) && na != nb) {
        return PyBool_FromLong(op == Py_NE);
    }
    Py_ssize_t nmin = (na < nb) ? na : nb;
    if (bbx_init_my_get_keys() < 0) return NULL;
    int w_exact = PyList_CheckExact(w);
    for (Py_ssize_t i = 0; i < nmin; i++) {
        PyObject* bi = w_exact ? PyList_GET_ITEM(w, i) : PySequence_GetItem(w, i);
        if (!bi) return NULL;
        if (!a->materialized && PyLong_CheckExact(bi)) {
            int ov = 0;
            long vb = PyLong_AsLongAndOverflow(bi, &ov);
            if (!w_exact) Py_DECREF(bi);
            if (ov == 0 && (long)a->data[i] == vb) continue;
            if (op == Py_EQ) Py_RETURN_FALSE;
            if (op == Py_NE) Py_RETURN_TRUE;
            int lt = (ov > 0) || (ov == 0 && (long)a->data[i] < vb);
            int res = (op == Py_LT || op == Py_LE) ? lt : !lt;
            return PyBool_FromLong(res);
        }
        PyObject* ai = a->materialized ? Py_NewRef(PyList_GET_ITEM(a, i)) : bbx_int_obj(a->data[i]);
        if (!ai) { if (!w_exact) Py_DECREF(bi); return NULL; }
        int eq = PyObject_RichCompareBool(ai, bi, Py_EQ);
        if (eq < 0) { Py_DECREF(ai); if (!w_exact) Py_DECREF(bi); return NULL; }
        if (!eq) {
            if (op == Py_EQ) { Py_DECREF(ai); if (!w_exact) Py_DECREF(bi); Py_RETURN_FALSE; }
            if (op == Py_NE) { Py_DECREF(ai); if (!w_exact) Py_DECREF(bi); Py_RETURN_TRUE; }
            PyObject* r = PyObject_RichCompare(ai, bi, op);
            Py_DECREF(ai);
            if (!w_exact) Py_DECREF(bi);
            return r;
        }
        Py_DECREF(ai);
        if (!w_exact) Py_DECREF(bi);
    }
    int res = 0;
    switch (op) {
        case Py_EQ: res = (na == nb); break;
        case Py_NE: res = (na != nb); break;
        case Py_LT: res = (na < nb); break;
        case Py_LE: res = (na <= nb); break;
        case Py_GT: res = (na > nb); break;
        case Py_GE: res = (na >= nb); break;
        default: break;
    }
    return PyBool_FromLong(res);
}

static PyObject* bbx_int_list_iter_new(BbxIntList* seq, int reversed) {
    BbxIntListIter* it = PyObject_GC_New(BbxIntListIter, &BbxIntListIterType);
    if (!it) return NULL;
    Py_INCREF(seq);
    it->seq = seq;
    it->reversed = reversed;
    it->index = reversed ? (bbx_int_list_len(seq) - 1) : 0;
    PyObject_GC_Track(it);
    return (PyObject*)it;
}

static PyObject* bbx_int_list_iter(BbxIntList* self) {
    if (self->materialized) return PyList_Type.tp_iter((PyObject*)self);
    return bbx_int_list_iter_new(self, 0);
}

static void bbx_int_list_iter_dealloc(BbxIntListIter* it) {
    PyObject_GC_UnTrack(it);
    Py_XDECREF(it->seq);
    PyObject_GC_Del(it);
}

static int bbx_int_list_iter_traverse(BbxIntListIter* it, visitproc visit, void* arg) {
    Py_VISIT(it->seq);
    return 0;
}

static int bbx_int_list_iter_clear(BbxIntListIter* it) {
    Py_CLEAR(it->seq);
    return 0;
}

static PyObject* bbx_int_list_iter_next(BbxIntListIter* it) {
    BbxIntList* seq = it->seq;
    if (!seq) return NULL;
    Py_ssize_t len = bbx_int_list_len(seq);
    if (it->reversed) {
        if (it->index < 0 || it->index >= len) {
            Py_CLEAR(it->seq);
            return NULL;
        }
        Py_ssize_t idx = it->index--;
        if (seq->materialized) {
            PyObject* item = PyList_GET_ITEM(seq, idx);
            Py_INCREF(item);
            return item;
        }
        if (bbx_init_my_get_keys() < 0) return NULL;
        return bbx_int_obj(seq->data[idx]);
    }
    if (it->index >= len) {
        Py_CLEAR(it->seq);
        return NULL;
    }
    Py_ssize_t idx = it->index++;
    if (seq->materialized) {
        PyObject* item = PyList_GET_ITEM(seq, idx);
        Py_INCREF(item);
        return item;
    }
    if (bbx_init_my_get_keys() < 0) return NULL;
    return bbx_int_obj(seq->data[idx]);
}

static PyObject* bbx_int_list_iter_len_hint(BbxIntListIter* it, PyObject* Py_UNUSED(ignored)) {
    if (!it->seq) return PyLong_FromLong(0);
    Py_ssize_t len = bbx_int_list_len(it->seq);
    Py_ssize_t rem = it->reversed ? (it->index + 1) : (len - it->index);
    if (rem < 0) rem = 0;
    if (rem > len) rem = len;
    return PyLong_FromSsize_t(rem);
}

static PyMethodDef bbx_int_list_iter_methods[] = {
    {"__length_hint__", (PyCFunction)bbx_int_list_iter_len_hint, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject BbxIntListIterType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pufferlib.ocean.drive.binding._BbxIntListIter",
    .tp_basicsize = sizeof(BbxIntListIter),
    .tp_dealloc = (destructor)bbx_int_list_iter_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_traverse = (traverseproc)bbx_int_list_iter_traverse,
    .tp_clear = (inquiry)bbx_int_list_iter_clear,
    .tp_iter = PyObject_SelfIter,
    .tp_iternext = (iternextfunc)bbx_int_list_iter_next,
    .tp_methods = bbx_int_list_iter_methods,
};

static PyObject* bbx_il_append(BbxIntList* self, PyObject* arg) {
    if (bbx_int_list_materialize(self) < 0) return NULL;
    if (PyList_Append((PyObject*)self, arg) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_il_insert(BbxIntList* self, PyObject* args) {
    Py_ssize_t idx;
    PyObject* obj;
    if (!PyArg_ParseTuple(args, "nO:insert", &idx, &obj)) return NULL;
    if (bbx_int_list_materialize(self) < 0) return NULL;
    if (PyList_Insert((PyObject*)self, idx, obj) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_il_extend(BbxIntList* self, PyObject* args) {
    if (bbx_int_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.extend, (PyObject*)self, args, NULL);
}
static PyObject* bbx_il_pop(BbxIntList* self, PyObject* args) {
    if (bbx_int_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.pop, (PyObject*)self, args, NULL);
}
static PyObject* bbx_il_remove(BbxIntList* self, PyObject* args) {
    if (bbx_int_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.remove, (PyObject*)self, args, NULL);
}
static PyObject* bbx_il_clear(BbxIntList* self, PyObject* Py_UNUSED(ignored)) {
    if (!self->materialized) {
        bbx_int_list_release_backing(self);
        self->materialized = 1;
        Py_RETURN_NONE;
    }
    if (PyList_SetSlice((PyObject*)self, 0, PyList_GET_SIZE(self), NULL) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_il_sort(BbxIntList* self, PyObject* args, PyObject* kwargs) {
    if (bbx_int_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.sort, (PyObject*)self, args, kwargs);
}
static PyObject* bbx_il_reverse(BbxIntList* self, PyObject* Py_UNUSED(ignored)) {
    if (bbx_int_list_materialize(self) < 0) return NULL;
    if (PyList_Reverse((PyObject*)self) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_il_copy(BbxIntList* self, PyObject* Py_UNUSED(ignored)) {
    return bbx_int_list_to_plain_list(self);
}
static PyObject* bbx_il_index(BbxIntList* self, PyObject* args) {
    if (self->materialized) {
        if (bbx_init_list_methods() < 0) return NULL;
        return bbx_call_list_method(g_list_methods.index, (PyObject*)self, args, NULL);
    }
    PyObject* val = NULL;
    Py_ssize_t start = 0, stop = 0;
    if (bbx_adjust_index_bounds(self->length, args, &val, &start, &stop) < 0) return NULL;
    if (PyLong_CheckExact(val)) {
        int ov = 0;
        long target = PyLong_AsLongAndOverflow(val, &ov);
        if (ov == 0 && target >= INT_MIN && target <= INT_MAX) {
            for (Py_ssize_t i = start; i < stop; i++) {
                if (self->data[i] == (int)target) return PyLong_FromSsize_t(i);
            }
        }
        PyErr_Format(PyExc_ValueError, "%R is not in list", val);
        return NULL;
    }
    if (bbx_init_my_get_keys() < 0) return NULL;
    for (Py_ssize_t i = start; i < stop; i++) {
        PyObject* iv = bbx_int_obj(self->data[i]);
        if (!iv) return NULL;
        int eq = PyObject_RichCompareBool(iv, val, Py_EQ);
        Py_DECREF(iv);
        if (eq < 0) return NULL;
        if (eq) return PyLong_FromSsize_t(i);
    }
    PyErr_Format(PyExc_ValueError, "%R is not in list", val);
    return NULL;
}
static PyObject* bbx_il_count(BbxIntList* self, PyObject* val) {
    if (self->materialized) {
        if (bbx_init_list_methods() < 0) return NULL;
        PyObject* t = PyTuple_Pack(1, val);
        if (!t) return NULL;
        PyObject* r = bbx_call_list_method(g_list_methods.count, (PyObject*)self, t, NULL);
        Py_DECREF(t);
        return r;
    }
    Py_ssize_t cnt = 0;
    if (PyLong_CheckExact(val)) {
        int ov = 0;
        long target = PyLong_AsLongAndOverflow(val, &ov);
        if (ov == 0 && target >= INT_MIN && target <= INT_MAX) {
            for (int i = 0; i < self->length; i++) {
                if (self->data[i] == (int)target) cnt++;
            }
        }
        return PyLong_FromSsize_t(cnt);
    }
    if (bbx_init_my_get_keys() < 0) return NULL;
    for (int i = 0; i < self->length; i++) {
        PyObject* iv = bbx_int_obj(self->data[i]);
        if (!iv) return NULL;
        int eq = PyObject_RichCompareBool(iv, val, Py_EQ);
        Py_DECREF(iv);
        if (eq < 0) return NULL;
        if (eq) cnt++;
    }
    return PyLong_FromSsize_t(cnt);
}
static PyObject* bbx_il_reversed(BbxIntList* self, PyObject* Py_UNUSED(ignored)) {
    if (self->materialized) {
        if (bbx_init_list_methods() < 0) return NULL;
        return bbx_call_list_method(g_list_methods.reversed, (PyObject*)self, NULL, NULL);
    }
    return bbx_int_list_iter_new(self, 1);
}
static PyObject* bbx_il_reduce(BbxIntList* self, PyObject* args) {
    (void)args;
    PyObject* plain = bbx_int_list_to_plain_list(self);
    if (!plain) return NULL;
    return Py_BuildValue("(O(N))", (PyObject*)&PyList_Type, plain);
}
static PyObject* bbx_il_deepcopy(BbxIntList* self, PyObject* memo) {
    (void)memo;
    return bbx_int_list_to_plain_list(self);
}
static PyObject* bbx_il_array(BbxIntList* self, PyObject* args, PyObject* kwargs) {
    static char* kwlist[] = {"dtype", "copy", NULL};
    PyObject* dtype_obj = Py_None;
    PyObject* copy_obj = Py_None;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|OO:__array__", kwlist, &dtype_obj, &copy_obj)) {
        return NULL;
    }
    if (copy_obj != Py_None) {
        int copy_flag = PyObject_IsTrue(copy_obj);
        if (copy_flag < 0) return NULL;
        if (!copy_flag) {
            PyErr_SetString(PyExc_ValueError, "Unable to avoid copy while creating an array as requested.");
            return NULL;
        }
    }
    PyArray_Descr* descr = NULL;
    if (dtype_obj != Py_None) {
        if (!PyArray_DescrConverter(dtype_obj, &descr)) return NULL;
    }
    if (self->materialized) {
        PyObject* plain = bbx_int_list_to_plain_list(self);
        if (!plain) { Py_XDECREF(descr); return NULL; }
        PyObject* res = PyArray_FromAny(plain, descr, 0, 0, NPY_ARRAY_ENSURECOPY, NULL);
        Py_DECREF(plain);
        return res;
    }
    npy_intp dim = (npy_intp)self->length;
    if (descr && descr->type_num == NPY_INT32 && PyArray_ISNBO(descr->byteorder) && sizeof(int) == 4) {
        Py_DECREF(descr);
        PyObject* arr = PyArray_SimpleNew(1, &dim, NPY_INT32);
        if (!arr) return NULL;
        if (self->length > 0) {
            memcpy(PyArray_DATA((PyArrayObject*)arr), self->data, (size_t)self->length * sizeof(int));
        }
        return arr;
    }
    PyObject* arr = PyArray_SimpleNew(1, &dim, NPY_INT64);
    if (!arr) { Py_XDECREF(descr); return NULL; }
    int64_t* dst = (int64_t*)PyArray_DATA((PyArrayObject*)arr);
    const int* src = self->data;
    for (int i = 0; i < self->length; i++) dst[i] = (int64_t)src[i];
    if (descr) {
        if (descr->type_num == NPY_INT64 && PyArray_ISNBO(descr->byteorder)) {
            Py_DECREF(descr);
            return arr;
        }
        PyObject* cast = PyArray_FromArray((PyArrayObject*)arr, descr, NPY_ARRAY_FORCECAST);
        Py_DECREF(arr);
        return cast;
    }
    return arr;
}

static PySequenceMethods bbx_int_list_as_seq = {
    .sq_length = (lenfunc)bbx_int_list_len,
    .sq_concat = (binaryfunc)bbx_int_list_concat,
    .sq_repeat = (ssizeargfunc)bbx_int_list_repeat,
    .sq_item = (ssizeargfunc)bbx_int_list_item,
    .sq_ass_item = (ssizeobjargproc)bbx_int_list_ass_item,
    .sq_contains = (objobjproc)bbx_int_list_contains,
    .sq_inplace_concat = (binaryfunc)bbx_int_list_inplace_concat,
    .sq_inplace_repeat = (ssizeargfunc)bbx_int_list_inplace_repeat,
};

static PyMappingMethods bbx_int_list_as_map = {
    .mp_length = (lenfunc)bbx_int_list_len,
    .mp_subscript = (binaryfunc)bbx_int_list_subscript,
    .mp_ass_subscript = (objobjargproc)bbx_int_list_ass_subscript,
};

static PyMethodDef bbx_int_list_methods[] = {
    {"append", (PyCFunction)bbx_il_append, METH_O, NULL},
    {"insert", (PyCFunction)bbx_il_insert, METH_VARARGS, NULL},
    {"extend", (PyCFunction)bbx_il_extend, METH_VARARGS, NULL},
    {"pop", (PyCFunction)bbx_il_pop, METH_VARARGS, NULL},
    {"remove", (PyCFunction)bbx_il_remove, METH_VARARGS, NULL},
    {"clear", (PyCFunction)bbx_il_clear, METH_NOARGS, NULL},
    {"sort", (PyCFunction)(void (*)(void))bbx_il_sort, METH_VARARGS | METH_KEYWORDS, NULL},
    {"reverse", (PyCFunction)bbx_il_reverse, METH_NOARGS, NULL},
    {"copy", (PyCFunction)bbx_il_copy, METH_NOARGS, NULL},
    {"index", (PyCFunction)bbx_il_index, METH_VARARGS, NULL},
    {"count", (PyCFunction)bbx_il_count, METH_O, NULL},
    {"__reversed__", (PyCFunction)bbx_il_reversed, METH_NOARGS, NULL},
    {"__reduce__", (PyCFunction)bbx_il_reduce, METH_VARARGS, NULL},
    {"__reduce_ex__", (PyCFunction)bbx_il_reduce, METH_VARARGS, NULL},
    {"__deepcopy__", (PyCFunction)bbx_il_deepcopy, METH_O, NULL},
    {"__array__", (PyCFunction)(void (*)(void))bbx_il_array, METH_VARARGS | METH_KEYWORDS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject BbxIntListType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pufferlib.ocean.drive.binding._BbxIntList",
    .tp_basicsize = sizeof(BbxIntList),
    .tp_dealloc = (destructor)bbx_int_list_dealloc,
    .tp_repr = (reprfunc)bbx_int_list_repr,
    .tp_as_number = &bbx_lazy_list_as_number,
    .tp_as_sequence = &bbx_int_list_as_seq,
    .tp_as_mapping = &bbx_int_list_as_map,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_traverse = (traverseproc)bbx_int_list_traverse,
    .tp_clear = (inquiry)bbx_int_list_clear,
    .tp_richcompare = bbx_int_list_richcompare,
    .tp_iter = (getiterfunc)bbx_int_list_iter,
    .tp_methods = bbx_int_list_methods,
    .tp_base = &PyList_Type,
};

static PyObject* bbx_int_list_new_asset(const int* data, int n, MapAsset* asset) {
    if (!data || n <= 0) Py_RETURN_NONE;
    BbxIntList* obj = (BbxIntList*)BbxIntListType.tp_alloc(&BbxIntListType, 0);
    if (!obj) return NULL;
    obj->materialized = 0;
    obj->length = n;
    obj->data = data;
    obj->asset_owner = map_asset_retain(asset);
    return (PyObject*)obj;
}

// --- BbxEntitySnap & BbxEntityList ---
typedef struct BbxEntitySnap {
    int type;
    int array_size;
    int mark_as_expert;
    int collision_state;
    int valid;
    int collided_before_goal;
    int current_goal_reached;
    int active_agent;
    int removed;
    int stopped;
    int movement_mode;
    int collided_with_index;
    int route_size;
    float width;
    float length;
    float height;
    float goal_position_x;
    float goal_position_y;
    float goal_position_z;
    float x;
    float y;
    float z;
    float vx;
    float vy;
    float vz;
    float heading;
    float heading_x;
    float heading_y;
    float collision_x;
    float collision_y;
    float collision_other_x;
    float collision_other_y;
    float steering_angle;
    RouteData* route_data;
    float* owned_route_xy;
} BbxEntitySnap;

#define BBX_ENTITY_INLINE_SLOTS 4
typedef struct BbxEntityList {
    PyListObject base;
    int materialized;
    int num_entities;
    int num_objects;
    int inline_cnt;
    int inline_idx[BBX_ENTITY_INLINE_SLOTS];
    PyObject* inline_val[BBX_ENTITY_INLINE_SLOTS];
    MapAsset* asset;
    BbxEntitySnap* snaps;   // [num_objects]
    PyObject** slots;       // lazily allocated [num_entities] only when >4 distinct entities accessed
} BbxEntityList;

typedef struct BbxEntityListIter {
    PyObject_HEAD
    BbxEntityList* seq;
    Py_ssize_t index;
    int reversed;
} BbxEntityListIter;

static PyObject* bbx_build_road_entity_dict_lazy(const Entity* e, MapAsset* asset) {
    const BbxMyGetKeys* K = &g_my_get_keys;
    PyObject* ent = PyDict_Copy(g_my_get_entity_base);
    if (!ent) return NULL;
    if (e->type != 0 && bbx_dict_set_new(ent, K->type, bbx_int_obj(e->type)) < 0) goto fail;
    if (e->array_size != 0 && bbx_dict_set_new(ent, K->array_size, PyLong_FromLong(e->array_size)) < 0) goto fail;
    if (e->traj_x && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_x, bbx_float_list_new_asset(e->traj_x, e->array_size, asset)) < 0) goto fail;
    if (e->traj_y && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_y, bbx_float_list_new_asset(e->traj_y, e->array_size, asset)) < 0) goto fail;
    if (e->traj_z && e->array_size > 0 && bbx_dict_set_new(ent, K->traj_z, bbx_float_list_new_asset(e->traj_z, e->array_size, asset)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->width) && bbx_dict_set_new(ent, K->width, PyFloat_FromDouble((double)e->width)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->length) && bbx_dict_set_new(ent, K->length, PyFloat_FromDouble((double)e->length)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->height) && bbx_dict_set_new(ent, K->height, PyFloat_FromDouble((double)e->height)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->goal_position_x) && bbx_dict_set_new(ent, K->goal_position_x, PyFloat_FromDouble((double)e->goal_position_x)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->goal_position_y) && bbx_dict_set_new(ent, K->goal_position_y, PyFloat_FromDouble((double)e->goal_position_y)) < 0) goto fail;
    if (!bbx_is_pos_zero(e->goal_position_z) && bbx_dict_set_new(ent, K->goal_position_z, PyFloat_FromDouble((double)e->goal_position_z)) < 0) goto fail;
    if (e->mark_as_expert != 0 && bbx_dict_set_new(ent, K->mark_as_expert, bbx_int_obj(e->mark_as_expert)) < 0) goto fail;
    return ent;
fail:
    Py_DECREF(ent);
    return NULL;
}

static PyObject* bbx_build_snap_entity_dict_lazy(const BbxEntitySnap* s, const Entity* te, MapAsset* asset) {
    const BbxMyGetKeys* K = &g_my_get_keys;
    PyObject* ent = PyDict_Copy(g_my_get_entity_base);
    if (!ent) return NULL;
    if (s->type != 0 && bbx_dict_set_new(ent, K->type, bbx_int_obj(s->type)) < 0) goto fail;
    if (s->array_size != 0 && bbx_dict_set_new(ent, K->array_size, PyLong_FromLong(s->array_size)) < 0) goto fail;
    if (te && s->array_size > 0) {
        if (te->traj_x && bbx_dict_set_new(ent, K->traj_x, bbx_float_list_new_asset(te->traj_x, s->array_size, asset)) < 0) goto fail;
        if (te->traj_y && bbx_dict_set_new(ent, K->traj_y, bbx_float_list_new_asset(te->traj_y, s->array_size, asset)) < 0) goto fail;
        if (te->traj_z && bbx_dict_set_new(ent, K->traj_z, bbx_float_list_new_asset(te->traj_z, s->array_size, asset)) < 0) goto fail;
        if (te->traj_vx && bbx_dict_set_new(ent, K->traj_vx, bbx_float_list_new_asset(te->traj_vx, s->array_size, asset)) < 0) goto fail;
        if (te->traj_vy && bbx_dict_set_new(ent, K->traj_vy, bbx_float_list_new_asset(te->traj_vy, s->array_size, asset)) < 0) goto fail;
        if (te->traj_vz && bbx_dict_set_new(ent, K->traj_vz, bbx_float_list_new_asset(te->traj_vz, s->array_size, asset)) < 0) goto fail;
        if (te->traj_heading && bbx_dict_set_new(ent, K->traj_heading, bbx_float_list_new_asset(te->traj_heading, s->array_size, asset)) < 0) goto fail;
        if (te->traj_valid && bbx_dict_set_new(ent, K->traj_valid, bbx_int_list_new_asset(te->traj_valid, s->array_size, asset)) < 0) goto fail;
    }
    if (!bbx_is_pos_zero(s->width) && bbx_dict_set_new(ent, K->width, PyFloat_FromDouble((double)s->width)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->length) && bbx_dict_set_new(ent, K->length, PyFloat_FromDouble((double)s->length)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->height) && bbx_dict_set_new(ent, K->height, PyFloat_FromDouble((double)s->height)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->goal_position_x) && bbx_dict_set_new(ent, K->goal_position_x, PyFloat_FromDouble((double)s->goal_position_x)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->goal_position_y) && bbx_dict_set_new(ent, K->goal_position_y, PyFloat_FromDouble((double)s->goal_position_y)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->goal_position_z) && bbx_dict_set_new(ent, K->goal_position_z, PyFloat_FromDouble((double)s->goal_position_z)) < 0) goto fail;
    if (s->mark_as_expert != 0 && bbx_dict_set_new(ent, K->mark_as_expert, bbx_int_obj(s->mark_as_expert)) < 0) goto fail;
    if (s->collision_state != 0 && bbx_dict_set_new(ent, K->collision_state, bbx_int_obj(s->collision_state)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->x) && bbx_dict_set_new(ent, K->x, PyFloat_FromDouble((double)s->x)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->y) && bbx_dict_set_new(ent, K->y, PyFloat_FromDouble((double)s->y)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->z) && bbx_dict_set_new(ent, K->z, PyFloat_FromDouble((double)s->z)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->vx) && bbx_dict_set_new(ent, K->vx, PyFloat_FromDouble((double)s->vx)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->vy) && bbx_dict_set_new(ent, K->vy, PyFloat_FromDouble((double)s->vy)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->vz) && bbx_dict_set_new(ent, K->vz, PyFloat_FromDouble((double)s->vz)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->heading) && bbx_dict_set_new(ent, K->heading, PyFloat_FromDouble((double)s->heading)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->heading_x) && bbx_dict_set_new(ent, K->heading_x, PyFloat_FromDouble((double)s->heading_x)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->heading_y) && bbx_dict_set_new(ent, K->heading_y, PyFloat_FromDouble((double)s->heading_y)) < 0) goto fail;
    if (s->valid != 0 && bbx_dict_set_new(ent, K->valid, bbx_int_obj(s->valid)) < 0) goto fail;
    if (s->collided_before_goal != 0 && bbx_dict_set_new(ent, K->collided_before_goal, bbx_int_obj(s->collided_before_goal)) < 0) goto fail;
    if (s->current_goal_reached != 0 && bbx_dict_set_new(ent, K->reached_goal_this_episode, bbx_int_obj(s->current_goal_reached)) < 0) goto fail;
    if (s->active_agent != 0 && bbx_dict_set_new(ent, K->active_agent, bbx_int_obj(s->active_agent)) < 0) goto fail;
    if (s->removed != 0 && bbx_dict_set_new(ent, K->removed, bbx_int_obj(s->removed)) < 0) goto fail;
    if (s->stopped != 0 && bbx_dict_set_new(ent, K->stopped, bbx_int_obj(s->stopped)) < 0) goto fail;
    if (s->movement_mode != 0 && bbx_dict_set_new(ent, K->movement_mode, bbx_int_obj(s->movement_mode)) < 0) goto fail;
    if (s->collided_with_index != 0 && bbx_dict_set_new(ent, K->collided_with_index, PyLong_FromLong(s->collided_with_index)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->collision_x) && bbx_dict_set_new(ent, K->collision_x, PyFloat_FromDouble((double)s->collision_x)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->collision_y) && bbx_dict_set_new(ent, K->collision_y, PyFloat_FromDouble((double)s->collision_y)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->collision_other_x) && bbx_dict_set_new(ent, K->collision_other_x, PyFloat_FromDouble((double)s->collision_other_x)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->collision_other_y) && bbx_dict_set_new(ent, K->collision_other_y, PyFloat_FromDouble((double)s->collision_other_y)) < 0) goto fail;
    if (!bbx_is_pos_zero(s->steering_angle) && bbx_dict_set_new(ent, K->steering_angle, PyFloat_FromDouble((double)s->steering_angle)) < 0) goto fail;
    if (s->route_size > 0) {
        if (s->route_data) {
            if (bbx_dict_set_new(ent, K->route_x, bbx_float_list_new_route(s->route_data->x, s->route_size, s->route_data)) < 0) goto fail;
            if (bbx_dict_set_new(ent, K->route_y, bbx_float_list_new_route(s->route_data->y, s->route_size, s->route_data)) < 0) goto fail;
        } else if (s->owned_route_xy) {
            if (bbx_dict_set_new(ent, K->route_x, bbx_float_list_new_copy(s->owned_route_xy, s->route_size)) < 0) goto fail;
            if (bbx_dict_set_new(ent, K->route_y, bbx_float_list_new_copy(s->owned_route_xy + s->route_size, s->route_size)) < 0) goto fail;
        }
    }
    return ent;
fail:
    Py_DECREF(ent);
    return NULL;
}

static void bbx_entity_list_release_backing(BbxEntityList* self) {
    for (int k = 0; k < self->inline_cnt; k++) {
        Py_CLEAR(self->inline_val[k]);
    }
    self->inline_cnt = 0;
    if (self->slots) {
        for (int i = 0; i < self->num_entities; i++) {
            Py_CLEAR(self->slots[i]);
        }
        free(self->slots);
        self->slots = NULL;
    }
    if (self->snaps) {
        for (int i = 0; i < self->num_objects; i++) {
            if (self->snaps[i].route_data) {
                route_data_release(self->snaps[i].route_data);
                self->snaps[i].route_data = NULL;
            }
            if (self->snaps[i].owned_route_xy) {
                free(self->snaps[i].owned_route_xy);
                self->snaps[i].owned_route_xy = NULL;
            }
        }
        free(self->snaps);
        self->snaps = NULL;
    }
    if (self->asset) {
        map_asset_release(self->asset);
        self->asset = NULL;
    }
    self->num_entities = 0;
    self->num_objects = 0;
}

static inline int bbx_entity_list_has_cached_slot(const BbxEntityList* self, Py_ssize_t i) {
    if (self->slots) return self->slots[i] != NULL;
    for (int k = 0; k < self->inline_cnt; k++) {
        if (self->inline_idx[k] == (int)i && self->inline_val[k] != NULL) return 1;
    }
    return 0;
}

static PyObject* bbx_entity_list_get_slot(BbxEntityList* self, Py_ssize_t i) {
    if (self->materialized) {
        if (i < 0 || i >= PyList_GET_SIZE(self)) {
            PyErr_SetString(PyExc_IndexError, "list index out of range");
            return NULL;
        }
        PyObject* item = PyList_GET_ITEM(self, i);
        Py_INCREF(item);
        return item;
    }
    if (i < 0 || i >= self->num_entities) {
        PyErr_SetString(PyExc_IndexError, "list index out of range");
        return NULL;
    }
    if (self->slots) {
        if (self->slots[i]) {
            Py_INCREF(self->slots[i]);
            return self->slots[i];
        }
    } else {
        for (int k = 0; k < self->inline_cnt; k++) {
            if (self->inline_idx[k] == (int)i && self->inline_val[k]) {
                Py_INCREF(self->inline_val[k]);
                return self->inline_val[k];
            }
        }
    }
    if (bbx_init_my_get_keys() < 0 || bbx_init_my_get_entity_base() < 0) return NULL;
    const Entity* te = &self->asset->template_entities[i];
    PyObject* ent = NULL;
    if (i < self->num_objects) {
        ent = bbx_build_snap_entity_dict_lazy(&self->snaps[i], te, self->asset);
    } else if (te->type >= 4 && !te->traj_vx && !te->route_x) {
        ent = bbx_build_road_entity_dict_lazy(te, self->asset);
    } else {
        ent = bbx_build_entity_dict_uncached(te);
    }
    if (!ent) return NULL;
    if (self->slots) {
        self->slots[i] = ent;
    } else if (self->inline_cnt < BBX_ENTITY_INLINE_SLOTS) {
        int k = self->inline_cnt++;
        self->inline_idx[k] = (int)i;
        self->inline_val[k] = ent;
    } else {
        self->slots = (PyObject**)calloc((size_t)self->num_entities, sizeof(PyObject*));
        if (!self->slots) { Py_DECREF(ent); return PyErr_NoMemory(); }
        for (int k = 0; k < self->inline_cnt; k++) {
            self->slots[self->inline_idx[k]] = self->inline_val[k];
            self->inline_val[k] = NULL;
        }
        self->inline_cnt = 0;
        self->slots[i] = ent;
    }
    Py_INCREF(ent);
    return ent;
}

static int bbx_entity_list_materialize(BbxEntityList* self) {
    if (self->materialized) return 0;
    int n = self->num_entities;
    if (n > 0) {
        PyObject* tmp = PyList_New(n);
        if (!tmp) return -1;
        for (int i = 0; i < n; i++) {
            PyObject* ent = bbx_entity_list_get_slot(self, i);
            if (!ent) { Py_DECREF(tmp); return -1; }
            PyList_SET_ITEM(tmp, i, ent);
        }
        int rc = PyList_SetSlice((PyObject*)self, 0, 0, tmp);
        Py_DECREF(tmp);
        if (rc < 0) return -1;
    }
    bbx_entity_list_release_backing(self);
    self->materialized = 1;
    return 0;
}

static PyObject* bbx_entity_list_to_plain_list(BbxEntityList* self) {
    if (self->materialized) {
        return PyList_GetSlice((PyObject*)self, 0, PyList_GET_SIZE(self));
    }
    int n = self->num_entities;
    PyObject* out = PyList_New(n);
    if (!out) return NULL;
    for (int i = 0; i < n; i++) {
        PyObject* ent = bbx_entity_list_get_slot(self, i);
        if (!ent) { Py_DECREF(out); return NULL; }
        PyList_SET_ITEM(out, i, ent);
    }
    return out;
}

static void bbx_entity_list_dealloc(BbxEntityList* self) {
    bbx_entity_list_release_backing(self);
    PyList_Type.tp_dealloc((PyObject*)self);
}

static int bbx_entity_list_traverse(BbxEntityList* self, visitproc visit, void* arg) {
    for (int k = 0; k < self->inline_cnt; k++) {
        Py_VISIT(self->inline_val[k]);
    }
    if (self->slots) {
        for (int i = 0; i < self->num_entities; i++) {
            Py_VISIT(self->slots[i]);
        }
    }
    return PyList_Type.tp_traverse((PyObject*)self, visit, arg);
}

static int bbx_entity_list_clear(BbxEntityList* self) {
    for (int k = 0; k < self->inline_cnt; k++) {
        Py_CLEAR(self->inline_val[k]);
    }
    self->inline_cnt = 0;
    if (self->slots) {
        for (int i = 0; i < self->num_entities; i++) {
            Py_CLEAR(self->slots[i]);
        }
    }
    return PyList_Type.tp_clear((PyObject*)self);
}

static Py_ssize_t bbx_entity_list_len(BbxEntityList* self) {
    return self->materialized ? PyList_GET_SIZE(self) : (Py_ssize_t)self->num_entities;
}

static PyObject* bbx_entity_list_subscript(BbxEntityList* self, PyObject* item) {
    if (self->materialized) {
        return PyList_Type.tp_as_mapping->mp_subscript((PyObject*)self, item);
    }
    if (PyIndex_Check(item)) {
        Py_ssize_t i = PyNumber_AsSsize_t(item, PyExc_IndexError);
        if (i == -1 && PyErr_Occurred()) return NULL;
        if (i < 0) i += self->num_entities;
        return bbx_entity_list_get_slot(self, i);
    }
    if (PySlice_Check(item)) {
        Py_ssize_t start, stop, step;
        if (PySlice_Unpack(item, &start, &stop, &step) < 0) return NULL;
        Py_ssize_t slicelen = PySlice_AdjustIndices(self->num_entities, &start, &stop, step);
        PyObject* out = PyList_New(slicelen);
        if (!out) return NULL;
        Py_ssize_t cur = start;
        for (Py_ssize_t k = 0; k < slicelen; k++, cur += step) {
            PyObject* ent = bbx_entity_list_get_slot(self, cur);
            if (!ent) { Py_DECREF(out); return NULL; }
            PyList_SET_ITEM(out, k, ent);
        }
        return out;
    }
    PyErr_Format(PyExc_TypeError, "list indices must be integers or slices, not %.200s", Py_TYPE(item)->tp_name);
    return NULL;
}

static int bbx_entity_list_ass_item(BbxEntityList* self, Py_ssize_t i, PyObject* v) {
    if (bbx_entity_list_materialize(self) < 0) return -1;
    return PyList_Type.tp_as_sequence->sq_ass_item((PyObject*)self, i, v);
}

static int bbx_entity_list_ass_subscript(BbxEntityList* self, PyObject* item, PyObject* value) {
    if (bbx_entity_list_materialize(self) < 0) return -1;
    return PyList_Type.tp_as_mapping->mp_ass_subscript((PyObject*)self, item, value);
}

static int bbx_entity_list_contains(BbxEntityList* self, PyObject* el) {
    if (self->materialized) {
        return PyList_Type.tp_as_sequence->sq_contains((PyObject*)self, el);
    }
    for (int i = 0; i < self->num_entities; i++) {
        PyObject* ent = bbx_entity_list_get_slot(self, i);
        if (!ent) return -1;
        int eq = PyObject_RichCompareBool(ent, el, Py_EQ);
        Py_DECREF(ent);
        if (eq != 0) return eq;
    }
    return 0;
}

static PyObject* bbx_entity_list_concat(BbxEntityList* self, PyObject* other) {
    if (!PyList_Check(other)) {
        PyErr_Format(PyExc_TypeError, "can only concatenate list (not \"%.200s\") to list", Py_TYPE(other)->tp_name);
        return NULL;
    }
    PyObject* out = bbx_entity_list_to_plain_list(self);
    if (!out) return NULL;
    if (PyList_CheckExact(other)) {
        Py_ssize_t n2 = PyList_GET_SIZE(other);
        for (Py_ssize_t i = 0; i < n2; i++) {
            if (PyList_Append(out, PyList_GET_ITEM(other, i)) < 0) { Py_DECREF(out); return NULL; }
        }
        return out;
    }
    PyObject* it = PyObject_GetIter(other);
    if (!it) { Py_DECREF(out); return NULL; }
    PyObject* item;
    while ((item = PyIter_Next(it)) != NULL) {
        int rc = PyList_Append(out, item);
        Py_DECREF(item);
        if (rc < 0) { Py_DECREF(it); Py_DECREF(out); return NULL; }
    }
    Py_DECREF(it);
    if (PyErr_Occurred()) { Py_DECREF(out); return NULL; }
    return out;
}

static PyObject* bbx_entity_list_repeat(BbxEntityList* self, Py_ssize_t n) {
    if (self->materialized) {
        return PyList_Type.tp_as_sequence->sq_repeat((PyObject*)self, n);
    }
    if (n <= 0 || self->num_entities == 0) return PyList_New(0);
    if (self->num_entities > PY_SSIZE_T_MAX / n) return PyErr_NoMemory();
    Py_ssize_t total = (Py_ssize_t)self->num_entities * n;
    PyObject* out = PyList_New(total);
    if (!out) return NULL;
    for (int i = 0; i < self->num_entities; i++) {
        PyObject* ent = bbx_entity_list_get_slot(self, i);
        if (!ent) { Py_DECREF(out); return NULL; }
        PyList_SET_ITEM(out, i, ent);
        for (Py_ssize_t r = 1; r < n; r++) {
            Py_INCREF(ent);
            PyList_SET_ITEM(out, r * (Py_ssize_t)self->num_entities + i, ent);
        }
    }
    return out;
}

static PyObject* bbx_entity_list_inplace_concat(BbxEntityList* self, PyObject* other) {
    if (bbx_entity_list_materialize(self) < 0) return NULL;
    return PyList_Type.tp_as_sequence->sq_inplace_concat((PyObject*)self, other);
}

static PyObject* bbx_entity_list_inplace_repeat(BbxEntityList* self, Py_ssize_t n) {
    if (bbx_entity_list_materialize(self) < 0) return NULL;
    return PyList_Type.tp_as_sequence->sq_inplace_repeat((PyObject*)self, n);
}

static PyObject* bbx_entity_list_repr(BbxEntityList* self) {
    if (self->materialized) return PyList_Type.tp_repr((PyObject*)self);
    PyObject* plain = bbx_entity_list_to_plain_list(self);
    if (!plain) return NULL;
    PyObject* r = PyObject_Repr(plain);
    Py_DECREF(plain);
    return r;
}

static int bbx_farr_eq(const float* a, const float* b, int n) {
    if (!a && !b) return 1;
    if (!a || !b) return 0;
    for (int i = 0; i < n; i++) {
        if (!(a[i] == b[i])) return 0; // preserves NaN != NaN and -0.0 == +0.0
    }
    return 1;
}

static int bbx_iarr_eq(const int* a, const int* b, int n) {
    if (!a && !b) return 1;
    if (!a || !b) return 0;
    if (a == b) return 1;
    return memcmp(a, b, (size_t)n * sizeof(int)) == 0;
}

static int bbx_snap_eq_fast(const BbxEntitySnap* a, const Entity* ta, const BbxEntitySnap* b, const Entity* tb) {
    if (a->type != b->type || a->array_size != b->array_size ||
        a->mark_as_expert != b->mark_as_expert || a->collision_state != b->collision_state ||
        a->valid != b->valid || a->collided_before_goal != b->collided_before_goal ||
        a->current_goal_reached != b->current_goal_reached || a->active_agent != b->active_agent ||
        a->removed != b->removed || a->stopped != b->stopped ||
        a->movement_mode != b->movement_mode || a->collided_with_index != b->collided_with_index ||
        a->route_size != b->route_size) {
        return 0;
    }
    if (!(a->width == b->width && a->length == b->length && a->height == b->height &&
          a->goal_position_x == b->goal_position_x && a->goal_position_y == b->goal_position_y &&
          a->goal_position_z == b->goal_position_z &&
          a->x == b->x && a->y == b->y && a->z == b->z &&
          a->vx == b->vx && a->vy == b->vy && a->vz == b->vz &&
          a->heading == b->heading && a->heading_x == b->heading_x && a->heading_y == b->heading_y &&
          a->collision_x == b->collision_x && a->collision_y == b->collision_y &&
          a->collision_other_x == b->collision_other_x && a->collision_other_y == b->collision_other_y &&
          a->steering_angle == b->steering_angle)) {
        return 0;
    }
    if (a->array_size > 0) {
        if (!ta || !tb) return 0;
        if (!bbx_farr_eq(ta->traj_x, tb->traj_x, a->array_size) ||
            !bbx_farr_eq(ta->traj_y, tb->traj_y, a->array_size) ||
            !bbx_farr_eq(ta->traj_z, tb->traj_z, a->array_size) ||
            !bbx_farr_eq(ta->traj_vx, tb->traj_vx, a->array_size) ||
            !bbx_farr_eq(ta->traj_vy, tb->traj_vy, a->array_size) ||
            !bbx_farr_eq(ta->traj_vz, tb->traj_vz, a->array_size) ||
            !bbx_farr_eq(ta->traj_heading, tb->traj_heading, a->array_size) ||
            !bbx_iarr_eq(ta->traj_valid, tb->traj_valid, a->array_size)) {
            return 0;
        }
    }
    if (a->route_size > 0) {
        const float* arx = a->route_data ? a->route_data->x : a->owned_route_xy;
        const float* ary = a->route_data ? a->route_data->y : (a->owned_route_xy ? a->owned_route_xy + a->route_size : NULL);
        const float* brx = b->route_data ? b->route_data->x : b->owned_route_xy;
        const float* bry = b->route_data ? b->route_data->y : (b->owned_route_xy ? b->owned_route_xy + b->route_size : NULL);
        if (!bbx_farr_eq(arx, brx, a->route_size) || !bbx_farr_eq(ary, bry, a->route_size)) {
            return 0;
        }
    }
    return 1;
}

static int bbx_road_eq_fast(const Entity* ta, const Entity* tb) {
    if (ta->type != tb->type || ta->array_size != tb->array_size || ta->mark_as_expert != tb->mark_as_expert) {
        return 0;
    }
    if (!(ta->width == tb->width && ta->length == tb->length && ta->height == tb->height &&
          ta->goal_position_x == tb->goal_position_x && ta->goal_position_y == tb->goal_position_y &&
          ta->goal_position_z == tb->goal_position_z)) {
        return 0;
    }
    if (ta->array_size > 0) {
        if (!bbx_farr_eq(ta->traj_x, tb->traj_x, ta->array_size) ||
            !bbx_farr_eq(ta->traj_y, tb->traj_y, ta->array_size) ||
            !bbx_farr_eq(ta->traj_z, tb->traj_z, ta->array_size)) {
            return 0;
        }
    }
    return 1;
}

static PyObject* bbx_entity_list_richcompare(PyObject* v, PyObject* w, int op) {
    if (!PyList_Check(w)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    BbxEntityList* a = (BbxEntityList*)v;
    if (v == w && (op == Py_EQ || op == Py_NE)) {
        return PyBool_FromLong(op == Py_EQ);
    }
    if (a->materialized && PyList_CheckExact(w)) {
        return PyList_Type.tp_richcompare(v, w, op);
    }
    Py_ssize_t na = bbx_entity_list_len(a);
    Py_ssize_t nb = PySequence_Size(w);
    if (nb < 0) return NULL;
    if ((op == Py_EQ || op == Py_NE) && na != nb) {
        return PyBool_FromLong(op == Py_NE);
    }
    int both_lazy = (!a->materialized && Py_IS_TYPE(w, &BbxEntityListType) && !((BbxEntityList*)w)->materialized);
    BbxEntityList* b = both_lazy ? (BbxEntityList*)w : NULL;
    int w_exact = PyList_CheckExact(w);
    Py_ssize_t nmin = (na < nb) ? na : nb;
    for (Py_ssize_t i = 0; i < nmin; i++) {
        if (both_lazy &&
            !bbx_entity_list_has_cached_slot(a, i) &&
            !bbx_entity_list_has_cached_slot(b, i)) {
            const Entity* ta = &a->asset->template_entities[i];
            const Entity* tb = &b->asset->template_entities[i];
            int eq_fast = 0;
            if (i < a->num_objects && i < b->num_objects) {
                eq_fast = bbx_snap_eq_fast(&a->snaps[i], ta, &b->snaps[i], tb);
            } else if (i >= a->num_objects && i >= b->num_objects &&
                       ta->type >= 4 && !ta->traj_vx && !ta->route_x &&
                       tb->type >= 4 && !tb->traj_vx && !tb->route_x) {
                eq_fast = bbx_road_eq_fast(ta, tb);
            } else {
                goto slow_item_cmp;
            }
            if (eq_fast) continue;
            if (op == Py_EQ) Py_RETURN_FALSE;
            if (op == Py_NE) Py_RETURN_TRUE;
        }
    slow_item_cmp:;
        PyObject* ai = bbx_entity_list_get_slot(a, i);
        if (!ai) return NULL;
        PyObject* bi = w_exact ? Py_NewRef(PyList_GET_ITEM(w, i)) : PySequence_GetItem(w, i);
        if (!bi) { Py_DECREF(ai); return NULL; }
        int eq = PyObject_RichCompareBool(ai, bi, Py_EQ);
        if (eq < 0) { Py_DECREF(ai); Py_DECREF(bi); return NULL; }
        if (!eq) {
            if (op == Py_EQ) { Py_DECREF(ai); Py_DECREF(bi); Py_RETURN_FALSE; }
            if (op == Py_NE) { Py_DECREF(ai); Py_DECREF(bi); Py_RETURN_TRUE; }
            PyObject* r = PyObject_RichCompare(ai, bi, op);
            Py_DECREF(ai);
            Py_DECREF(bi);
            return r;
        }
        Py_DECREF(ai);
        Py_DECREF(bi);
    }
    int res = 0;
    switch (op) {
        case Py_EQ: res = (na == nb); break;
        case Py_NE: res = (na != nb); break;
        case Py_LT: res = (na < nb); break;
        case Py_LE: res = (na <= nb); break;
        case Py_GT: res = (na > nb); break;
        case Py_GE: res = (na >= nb); break;
        default: break;
    }
    return PyBool_FromLong(res);
}

static PyObject* bbx_entity_list_iter_new(BbxEntityList* seq, int reversed) {
    BbxEntityListIter* it = PyObject_GC_New(BbxEntityListIter, &BbxEntityListIterType);
    if (!it) return NULL;
    Py_INCREF(seq);
    it->seq = seq;
    it->reversed = reversed;
    it->index = reversed ? (bbx_entity_list_len(seq) - 1) : 0;
    PyObject_GC_Track(it);
    return (PyObject*)it;
}

static PyObject* bbx_entity_list_iter(BbxEntityList* self) {
    if (self->materialized) return PyList_Type.tp_iter((PyObject*)self);
    return bbx_entity_list_iter_new(self, 0);
}

static void bbx_entity_list_iter_dealloc(BbxEntityListIter* it) {
    PyObject_GC_UnTrack(it);
    Py_XDECREF(it->seq);
    PyObject_GC_Del(it);
}

static int bbx_entity_list_iter_traverse(BbxEntityListIter* it, visitproc visit, void* arg) {
    Py_VISIT(it->seq);
    return 0;
}

static int bbx_entity_list_iter_clear(BbxEntityListIter* it) {
    Py_CLEAR(it->seq);
    return 0;
}

static PyObject* bbx_entity_list_iter_next(BbxEntityListIter* it) {
    BbxEntityList* seq = it->seq;
    if (!seq) return NULL;
    Py_ssize_t len = bbx_entity_list_len(seq);
    if (it->reversed) {
        if (it->index < 0 || it->index >= len) {
            Py_CLEAR(it->seq);
            return NULL;
        }
        return bbx_entity_list_get_slot(seq, it->index--);
    }
    if (it->index >= len) {
        Py_CLEAR(it->seq);
        return NULL;
    }
    return bbx_entity_list_get_slot(seq, it->index++);
}

static PyObject* bbx_entity_list_iter_len_hint(BbxEntityListIter* it, PyObject* Py_UNUSED(ignored)) {
    if (!it->seq) return PyLong_FromLong(0);
    Py_ssize_t len = bbx_entity_list_len(it->seq);
    Py_ssize_t rem = it->reversed ? (it->index + 1) : (len - it->index);
    if (rem < 0) rem = 0;
    if (rem > len) rem = len;
    return PyLong_FromSsize_t(rem);
}

static PyMethodDef bbx_entity_list_iter_methods[] = {
    {"__length_hint__", (PyCFunction)bbx_entity_list_iter_len_hint, METH_NOARGS, NULL},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject BbxEntityListIterType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pufferlib.ocean.drive.binding._BbxEntityListIter",
    .tp_basicsize = sizeof(BbxEntityListIter),
    .tp_dealloc = (destructor)bbx_entity_list_iter_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_traverse = (traverseproc)bbx_entity_list_iter_traverse,
    .tp_clear = (inquiry)bbx_entity_list_iter_clear,
    .tp_iter = PyObject_SelfIter,
    .tp_iternext = (iternextfunc)bbx_entity_list_iter_next,
    .tp_methods = bbx_entity_list_iter_methods,
};

static PyObject* bbx_el_append(BbxEntityList* self, PyObject* arg) {
    if (bbx_entity_list_materialize(self) < 0) return NULL;
    if (PyList_Append((PyObject*)self, arg) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_el_insert(BbxEntityList* self, PyObject* args) {
    Py_ssize_t idx;
    PyObject* obj;
    if (!PyArg_ParseTuple(args, "nO:insert", &idx, &obj)) return NULL;
    if (bbx_entity_list_materialize(self) < 0) return NULL;
    if (PyList_Insert((PyObject*)self, idx, obj) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_el_extend(BbxEntityList* self, PyObject* args) {
    if (bbx_entity_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.extend, (PyObject*)self, args, NULL);
}
static PyObject* bbx_el_pop(BbxEntityList* self, PyObject* args) {
    if (bbx_entity_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.pop, (PyObject*)self, args, NULL);
}
static PyObject* bbx_el_remove(BbxEntityList* self, PyObject* args) {
    if (bbx_entity_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.remove, (PyObject*)self, args, NULL);
}
static PyObject* bbx_el_clear(BbxEntityList* self, PyObject* Py_UNUSED(ignored)) {
    if (!self->materialized) {
        bbx_entity_list_release_backing(self);
        self->materialized = 1;
        Py_RETURN_NONE;
    }
    if (PyList_SetSlice((PyObject*)self, 0, PyList_GET_SIZE(self), NULL) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_el_sort(BbxEntityList* self, PyObject* args, PyObject* kwargs) {
    if (bbx_entity_list_materialize(self) < 0 || bbx_init_list_methods() < 0) return NULL;
    return bbx_call_list_method(g_list_methods.sort, (PyObject*)self, args, kwargs);
}
static PyObject* bbx_el_reverse(BbxEntityList* self, PyObject* Py_UNUSED(ignored)) {
    if (bbx_entity_list_materialize(self) < 0) return NULL;
    if (PyList_Reverse((PyObject*)self) < 0) return NULL;
    Py_RETURN_NONE;
}
static PyObject* bbx_el_copy(BbxEntityList* self, PyObject* Py_UNUSED(ignored)) {
    return bbx_entity_list_to_plain_list(self);
}
static PyObject* bbx_el_index(BbxEntityList* self, PyObject* args) {
    if (self->materialized) {
        if (bbx_init_list_methods() < 0) return NULL;
        return bbx_call_list_method(g_list_methods.index, (PyObject*)self, args, NULL);
    }
    PyObject* val = NULL;
    Py_ssize_t start = 0, stop = 0;
    if (bbx_adjust_index_bounds(self->num_entities, args, &val, &start, &stop) < 0) return NULL;
    for (Py_ssize_t i = start; i < stop; i++) {
        PyObject* ent = bbx_entity_list_get_slot(self, i);
        if (!ent) return NULL;
        int eq = PyObject_RichCompareBool(ent, val, Py_EQ);
        Py_DECREF(ent);
        if (eq < 0) return NULL;
        if (eq) return PyLong_FromSsize_t(i);
    }
    PyErr_Format(PyExc_ValueError, "%R is not in list", val);
    return NULL;
}
static PyObject* bbx_el_count(BbxEntityList* self, PyObject* val) {
    if (self->materialized) {
        if (bbx_init_list_methods() < 0) return NULL;
        PyObject* t = PyTuple_Pack(1, val);
        if (!t) return NULL;
        PyObject* r = bbx_call_list_method(g_list_methods.count, (PyObject*)self, t, NULL);
        Py_DECREF(t);
        return r;
    }
    Py_ssize_t cnt = 0;
    for (int i = 0; i < self->num_entities; i++) {
        PyObject* ent = bbx_entity_list_get_slot(self, i);
        if (!ent) return NULL;
        int eq = PyObject_RichCompareBool(ent, val, Py_EQ);
        Py_DECREF(ent);
        if (eq < 0) return NULL;
        if (eq) cnt++;
    }
    return PyLong_FromSsize_t(cnt);
}
static PyObject* bbx_el_reversed(BbxEntityList* self, PyObject* Py_UNUSED(ignored)) {
    if (self->materialized) {
        if (bbx_init_list_methods() < 0) return NULL;
        return bbx_call_list_method(g_list_methods.reversed, (PyObject*)self, NULL, NULL);
    }
    return bbx_entity_list_iter_new(self, 1);
}
static PyObject* bbx_el_reduce(BbxEntityList* self, PyObject* args) {
    (void)args;
    PyObject* plain = bbx_entity_list_to_plain_list(self);
    if (!plain) return NULL;
    return Py_BuildValue("(O(N))", (PyObject*)&PyList_Type, plain);
}
static PyObject* bbx_el_deepcopy(BbxEntityList* self, PyObject* memo) {
    PyObject* copy_mod = PyImport_ImportModule("copy");
    if (!copy_mod) return NULL;
    PyObject* dc_fn = PyObject_GetAttrString(copy_mod, "deepcopy");
    Py_DECREF(copy_mod);
    if (!dc_fn) return NULL;
    Py_ssize_t n = bbx_entity_list_len(self);
    PyObject* out = PyList_New(n);
    if (!out) { Py_DECREF(dc_fn); return NULL; }
    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject* ent = bbx_entity_list_get_slot(self, i);
        if (!ent) { Py_DECREF(out); Py_DECREF(dc_fn); return NULL; }
        PyObject* dup = PyObject_CallFunctionObjArgs(dc_fn, ent, memo, NULL);
        Py_DECREF(ent);
        if (!dup) { Py_DECREF(out); Py_DECREF(dc_fn); return NULL; }
        PyList_SET_ITEM(out, i, dup);
    }
    Py_DECREF(dc_fn);
    return out;
}

static PySequenceMethods bbx_entity_list_as_seq = {
    .sq_length = (lenfunc)bbx_entity_list_len,
    .sq_concat = (binaryfunc)bbx_entity_list_concat,
    .sq_repeat = (ssizeargfunc)bbx_entity_list_repeat,
    .sq_item = (ssizeargfunc)bbx_entity_list_get_slot,
    .sq_ass_item = (ssizeobjargproc)bbx_entity_list_ass_item,
    .sq_contains = (objobjproc)bbx_entity_list_contains,
    .sq_inplace_concat = (binaryfunc)bbx_entity_list_inplace_concat,
    .sq_inplace_repeat = (ssizeargfunc)bbx_entity_list_inplace_repeat,
};

static PyMappingMethods bbx_entity_list_as_map = {
    .mp_length = (lenfunc)bbx_entity_list_len,
    .mp_subscript = (binaryfunc)bbx_entity_list_subscript,
    .mp_ass_subscript = (objobjargproc)bbx_entity_list_ass_subscript,
};

static PyMethodDef bbx_entity_list_methods[] = {
    {"append", (PyCFunction)bbx_el_append, METH_O, NULL},
    {"insert", (PyCFunction)bbx_el_insert, METH_VARARGS, NULL},
    {"extend", (PyCFunction)bbx_el_extend, METH_VARARGS, NULL},
    {"pop", (PyCFunction)bbx_el_pop, METH_VARARGS, NULL},
    {"remove", (PyCFunction)bbx_el_remove, METH_VARARGS, NULL},
    {"clear", (PyCFunction)bbx_el_clear, METH_NOARGS, NULL},
    {"sort", (PyCFunction)(void (*)(void))bbx_el_sort, METH_VARARGS | METH_KEYWORDS, NULL},
    {"reverse", (PyCFunction)bbx_el_reverse, METH_NOARGS, NULL},
    {"copy", (PyCFunction)bbx_el_copy, METH_NOARGS, NULL},
    {"index", (PyCFunction)bbx_el_index, METH_VARARGS, NULL},
    {"count", (PyCFunction)bbx_el_count, METH_O, NULL},
    {"__reversed__", (PyCFunction)bbx_el_reversed, METH_NOARGS, NULL},
    {"__reduce__", (PyCFunction)bbx_el_reduce, METH_VARARGS, NULL},
    {"__reduce_ex__", (PyCFunction)bbx_el_reduce, METH_VARARGS, NULL},
    {"__deepcopy__", (PyCFunction)bbx_el_deepcopy, METH_O, NULL},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject BbxEntityListType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "pufferlib.ocean.drive.binding._BbxEntityList",
    .tp_basicsize = sizeof(BbxEntityList),
    .tp_dealloc = (destructor)bbx_entity_list_dealloc,
    .tp_repr = (reprfunc)bbx_entity_list_repr,
    .tp_as_number = &bbx_lazy_list_as_number,
    .tp_as_sequence = &bbx_entity_list_as_seq,
    .tp_as_mapping = &bbx_entity_list_as_map,
    .tp_flags = Py_TPFLAGS_DEFAULT | Py_TPFLAGS_HAVE_GC,
    .tp_traverse = (traverseproc)bbx_entity_list_traverse,
    .tp_clear = (inquiry)bbx_entity_list_clear,
    .tp_richcompare = bbx_entity_list_richcompare,
    .tp_iter = (getiterfunc)bbx_entity_list_iter,
    .tp_methods = bbx_entity_list_methods,
    .tp_base = &PyList_Type,
};

static int bbx_append_list_like(PyObject* out, PyObject* src) {
    if (PyList_CheckExact(src)) {
        Py_ssize_t n = PyList_GET_SIZE(src);
        for (Py_ssize_t i = 0; i < n; i++) {
            if (PyList_Append(out, PyList_GET_ITEM(src, i)) < 0) return -1;
        }
        return 0;
    }
    if (Py_IS_TYPE(src, &BbxFloatListType)) {
        BbxFloatList* fl = (BbxFloatList*)src;
        if (!fl->materialized) {
            if (bbx_init_my_get_keys() < 0) return -1;
            for (int i = 0; i < fl->length; i++) {
                PyObject* fv = bbx_float_obj(fl->data[i]);
                if (!fv) return -1;
                int rc = PyList_Append(out, fv);
                Py_DECREF(fv);
                if (rc < 0) return -1;
            }
            return 0;
        }
        Py_ssize_t n = PyList_GET_SIZE(src);
        for (Py_ssize_t i = 0; i < n; i++) {
            if (PyList_Append(out, PyList_GET_ITEM(src, i)) < 0) return -1;
        }
        return 0;
    }
    if (Py_IS_TYPE(src, &BbxIntListType)) {
        BbxIntList* il = (BbxIntList*)src;
        if (!il->materialized) {
            if (bbx_init_my_get_keys() < 0) return -1;
            for (int i = 0; i < il->length; i++) {
                PyObject* iv = bbx_int_obj(il->data[i]);
                if (!iv) return -1;
                int rc = PyList_Append(out, iv);
                Py_DECREF(iv);
                if (rc < 0) return -1;
            }
            return 0;
        }
        Py_ssize_t n = PyList_GET_SIZE(src);
        for (Py_ssize_t i = 0; i < n; i++) {
            if (PyList_Append(out, PyList_GET_ITEM(src, i)) < 0) return -1;
        }
        return 0;
    }
    if (Py_IS_TYPE(src, &BbxEntityListType)) {
        BbxEntityList* el = (BbxEntityList*)src;
        Py_ssize_t n = bbx_entity_list_len(el);
        for (Py_ssize_t i = 0; i < n; i++) {
            PyObject* ent = bbx_entity_list_get_slot(el, i);
            if (!ent) return -1;
            int rc = PyList_Append(out, ent);
            Py_DECREF(ent);
            if (rc < 0) return -1;
        }
        return 0;
    }
    PyObject* it = PyObject_GetIter(src);
    if (!it) return -1;
    PyObject* item;
    while ((item = PyIter_Next(it)) != NULL) {
        int rc = PyList_Append(out, item);
        Py_DECREF(item);
        if (rc < 0) { Py_DECREF(it); return -1; }
    }
    Py_DECREF(it);
    return PyErr_Occurred() ? -1 : 0;
}

static PyObject* bbx_lazy_list_nb_add(PyObject* v, PyObject* w) {
    if (!PyList_Check(v) || !PyList_Check(w)) {
        Py_RETURN_NOTIMPLEMENTED;
    }
    PyObject* out = PyList_New(0);
    if (!out) return NULL;
    if (bbx_append_list_like(out, v) < 0 || bbx_append_list_like(out, w) < 0) {
        Py_DECREF(out);
        return NULL;
    }
    return out;
}

static PyObject* bbx_sequence_fast(PyObject* obj, const char* err) {
    if (Py_IS_TYPE(obj, &BbxFloatListType)) {
        if (bbx_float_list_materialize((BbxFloatList*)obj) < 0) return NULL;
    } else if (Py_IS_TYPE(obj, &BbxIntListType)) {
        if (bbx_int_list_materialize((BbxIntList*)obj) < 0) return NULL;
    } else if (Py_IS_TYPE(obj, &BbxEntityListType)) {
        if (bbx_entity_list_materialize((BbxEntityList*)obj) < 0) return NULL;
    }
    return PySequence_Fast(obj, err);
}

static int bbx_init_lazy_types(void) {
    if (g_bbx_lazy_types_ready) return 0;
    if (PyType_Ready(&BbxFloatListIterType) < 0) return -1;
    if (PyType_Ready(&BbxFloatListType) < 0) return -1;
    if (PyType_Ready(&BbxIntListIterType) < 0) return -1;
    if (PyType_Ready(&BbxIntListType) < 0) return -1;
    if (PyType_Ready(&BbxEntityListIterType) < 0) return -1;
    if (PyType_Ready(&BbxEntityListType) < 0) return -1;
    g_bbx_lazy_types_ready = 1;
    return 0;
}

static PyObject* bbx_entity_list_new_from_env(const Env* env) {
    if (bbx_init_lazy_types() < 0) return NULL;
    BbxEntityList* obj = (BbxEntityList*)BbxEntityListType.tp_alloc(&BbxEntityListType, 0);
    if (!obj) return NULL;
    int n_ent = env->num_entities;
    int n_obj = env->num_objects;
    obj->materialized = 0;
    obj->num_entities = n_ent;
    obj->num_objects = n_obj;
    obj->asset = map_asset_retain(env->map_asset);
    if (n_obj > 0) {
        obj->snaps = (BbxEntitySnap*)malloc((size_t)n_obj * sizeof(BbxEntitySnap));
        if (!obj->snaps) { Py_DECREF(obj); return PyErr_NoMemory(); }
        for (int i = 0; i < n_obj; i++) {
            obj->snaps[i].route_size = 0;
            obj->snaps[i].route_data = NULL;
            obj->snaps[i].owned_route_xy = NULL;
        }
        for (int i = 0; i < n_obj; i++) {
            const Entity* e = &env->entities[i];
            const Entity* te = &env->map_asset->template_entities[i];
            int same_traj = (e->array_size == te->array_size &&
                             !e->owns_traj_xy &&
                             e->traj_x == te->traj_x &&
                             e->traj_y == te->traj_y &&
                             e->traj_z == te->traj_z &&
                             e->traj_vx == te->traj_vx &&
                             e->traj_vy == te->traj_vy &&
                             e->traj_vz == te->traj_vz &&
                             e->traj_heading == te->traj_heading &&
                             e->traj_valid == te->traj_valid);
            if (!same_traj) {
                if (!obj->slots) {
                    obj->slots = (PyObject**)calloc((size_t)n_ent, sizeof(PyObject*));
                    if (!obj->slots) { Py_DECREF(obj); return PyErr_NoMemory(); }
                }
                obj->slots[i] = bbx_build_entity_dict_uncached(e);
                if (!obj->slots[i]) { Py_DECREF(obj); return NULL; }
                continue;
            }
            BbxEntitySnap* s = &obj->snaps[i];
            s->type = e->type;
            s->array_size = e->array_size;
            s->mark_as_expert = e->mark_as_expert;
            s->collision_state = e->collision_state;
            s->valid = e->valid;
            s->collided_before_goal = e->collided_before_goal;
            s->current_goal_reached = e->current_goal_reached;
            s->active_agent = e->active_agent;
            s->removed = e->removed;
            s->stopped = e->stopped;
            s->movement_mode = e->movement_mode;
            s->collided_with_index = e->collided_with_index;
            s->width = e->width;
            s->length = e->length;
            s->height = e->height;
            s->goal_position_x = e->goal_position_x;
            s->goal_position_y = e->goal_position_y;
            s->goal_position_z = e->goal_position_z;
            s->x = e->x;
            s->y = e->y;
            s->z = e->z;
            s->vx = e->vx;
            s->vy = e->vy;
            s->vz = e->vz;
            s->heading = e->heading;
            s->heading_x = e->heading_x;
            s->heading_y = e->heading_y;
            s->collision_x = e->collision_x;
            s->collision_y = e->collision_y;
            s->collision_other_x = e->collision_other_x;
            s->collision_other_y = e->collision_other_y;
            s->steering_angle = e->steering_angle;
            if (e->route_x && e->route_y && e->route_size > 0) {
                s->route_size = e->route_size;
                if (e->route_data &&
                    e->route_x == e->route_data->x &&
                    e->route_y == e->route_data->y &&
                    e->route_size == e->route_data->size) {
                    s->route_data = route_data_retain(e->route_data);
                } else {
                    float* rbuf = (float*)malloc((size_t)e->route_size * 2 * sizeof(float));
                    if (!rbuf) { Py_DECREF(obj); return PyErr_NoMemory(); }
                    memcpy(rbuf, e->route_x, (size_t)e->route_size * sizeof(float));
                    memcpy(rbuf + e->route_size, e->route_y, (size_t)e->route_size * sizeof(float));
                    s->owned_route_xy = rbuf;
                }
            }
        }
    }
    return (PyObject*)obj;
}

static void bbx_my_get_cache_clear_all(void) {
    bbx_clear_list_methods();
    Py_CLEAR(g_my_get_entity_base);
    Py_CLEAR(g_my_get_keys.py_zero_f);
    Py_CLEAR(g_my_get_keys.py_zero_i);
    Py_CLEAR(g_my_get_keys.py_one_i);
    g_my_get_keys.ready = 0;
}

static PyObject* clear_get_state_cache(PyObject* self, PyObject* args) {
    (void)self;
    (void)args;
    bbx_my_get_cache_clear_all();
    Py_RETURN_NONE;
}

static PyObject* my_get(PyObject* dict, Env* env) {
    if (!env) {
        PyErr_SetString(PyExc_ValueError, "env is NULL");
        return NULL;
    }
    if (bbx_init_my_get_keys() < 0) return NULL;
    if (bbx_init_my_get_entity_base() < 0) return NULL;
    bbx_ensure_idm_routes(env);

    const BbxMyGetKeys* K = &g_my_get_keys;
    if (bbx_dict_set_new(dict, K->active_agent_count, PyLong_FromLong(env->active_agent_count)) < 0) return NULL;
    if (bbx_dict_set_new(dict, K->num_entities, PyLong_FromLong(env->num_entities)) < 0) return NULL;

    if (env->map_name) {
        if (bbx_dict_set_new(dict, K->map_name, PyUnicode_FromString(env->map_name)) < 0) return NULL;
    } else {
        if (PyDict_SetItem(dict, K->map_name, Py_None) < 0) return NULL;
    }

    if (env->active_agent_indices && env->active_agent_count > 0) {
        if (bbx_dict_set_new(dict, K->active_agent_indices,
                             bbx_int_array_to_pylist(env->active_agent_indices, env->active_agent_count)) < 0) return NULL;
    } else {
        if (PyDict_SetItem(dict, K->active_agent_indices, Py_None) < 0) return NULL;
    }

    if (env->static_agent_indices && env->static_agent_count > 0) {
        if (bbx_dict_set_new(dict, K->static_car_indices,
                             bbx_int_array_to_pylist(env->static_agent_indices, env->static_agent_count)) < 0) return NULL;
    } else {
        if (PyDict_SetItem(dict, K->static_car_indices, Py_None) < 0) return NULL;
    }

    if (env->entities && env->num_entities > 0) {
        PyObject* ent_list = NULL;
        if (env->map_asset &&
            env->num_objects >= 0 &&
            env->num_objects == env->map_asset->num_objects &&
            env->num_entities == env->map_asset->num_entities) {
            ent_list = bbx_entity_list_new_from_env(env);
            if (!ent_list) return NULL;
        } else {
            ent_list = PyList_New(env->num_entities);
            if (!ent_list) return NULL;
            int n_obj = (env->num_objects >= 0 && env->num_objects <= env->num_entities)
                ? env->num_objects : env->num_entities;
            for (int i = 0; i < n_obj; i++) {
                PyObject* ent = bbx_build_entity_dict_uncached(&env->entities[i]);
                if (!ent) { Py_DECREF(ent_list); return NULL; }
                PyList_SET_ITEM(ent_list, i, ent);
            }
            for (int i = n_obj; i < env->num_entities; i++) {
                const Entity* e = &env->entities[i];
                PyObject* ent = (e->type >= 4 && !e->traj_vx && !e->route_x)
                    ? bbx_build_road_entity_dict_uncached(e)
                    : bbx_build_entity_dict_uncached(e);
                if (!ent) { Py_DECREF(ent_list); return NULL; }
                PyList_SET_ITEM(ent_list, i, ent);
            }
        }
        if (bbx_dict_set_new(dict, K->entities, ent_list) < 0) return NULL;
    } else {
        if (PyDict_SetItem(dict, K->entities, Py_None) < 0) return NULL;
    }

    map_asset_ensure_grid(env);
    if (bbx_dict_set_new(dict, K->grid_cols, PyLong_FromLong(env->grid_map->grid_cols)) < 0) return NULL;
    if (bbx_dict_set_new(dict, K->grid_rows, PyLong_FromLong(env->grid_map->grid_rows)) < 0) return NULL;

    if (env->map_corners) {
        if (bbx_dict_set_new(dict, K->map_corners, bbx_float_array_to_pylist(env->map_corners, 4)) < 0) return NULL;
    } else {
        if (PyDict_SetItem(dict, K->map_corners, Py_None) < 0) return NULL;
    }

    if (PyDict_SetItem(dict, K->grid_cells, Py_None) < 0) return NULL;
    if (PyDict_SetItem(dict, K->agent_observations, Py_None) < 0) return NULL;
    return dict;
}


typedef struct SharedMapAssets {
    int count;
    MapAsset **assets;
} SharedMapAssets;

#define SHARED_MAP_ASSETS_CAPSULE_NAME "pufferlib.drive.map_assets"

static void _free_shared_map_assets_capsule(PyObject *capsule) {
    SharedMapAssets *sma = (SharedMapAssets *)PyCapsule_GetPointer(capsule, SHARED_MAP_ASSETS_CAPSULE_NAME);
    if (!sma) {
        PyErr_Clear();
        return;
    }
    if (sma->assets) {
        for (int i = 0; i < sma->count; i++) {
            map_asset_release(sma->assets[i]);
        }
        free(sma->assets);
    }
    free(sma);
}

typedef struct BbxSharedScanCtx {
    const char *data_root;
    const char *split;
    int init_mode;
    int control_mode;
    int init_steps;
    int max_controlled_agents;
    int goal_behavior;
    float goal_target_distance;
    float goal_lane_change_prob;
    int has_mix_ppo;
    int has_mix_idm;
    int has_mix_expert;
    int has_idm_rand;
    int has_idm_def_vel;
    float opt_mix_ppo;
    float opt_mix_idm;
    float opt_mix_expert;
    int opt_idm_rand;
    float opt_idm_def_vel;
    int return_assets;
    const int *explicit_map_ids;
    MapAsset **slot_assets;
    int *slot_counts;
    int *slot_loaded;
} BbxSharedScanCtx;

static void bbx_shared_scan_cb(int slot_idx, void *ctx_v) {
    BbxSharedScanCtx *ctx = (BbxSharedScanCtx *)ctx_v;
    int map_id = ctx->explicit_map_ids ? ctx->explicit_map_ids[slot_idx] : slot_idx;
    char map_file[4096];
    snprintf(map_file, sizeof(map_file), "%s/%s/map_%06d.bin", ctx->data_root, ctx->split, map_id);
    MapAsset *asset = map_asset_get_or_load(map_file);
    if (!asset) {
        ctx->slot_loaded[slot_idx] = 0;
        ctx->slot_counts[slot_idx] = 0;
        ctx->slot_assets[slot_idx] = NULL;
        return;
    }
    ctx->slot_loaded[slot_idx] = 1;
    Drive env;
    memset(&env, 0, sizeof(Drive));
    env.init_mode = ctx->init_mode;
    env.control_mode = ctx->control_mode;
    env.init_steps = ctx->init_steps;
    env.max_controlled_agents = ctx->max_controlled_agents;
    env.goal_behavior = ctx->goal_behavior;
    env.goal_target_distance = ctx->goal_target_distance;
    env.goal_lane_change_prob = ctx->goal_lane_change_prob;
    if (ctx->has_mix_ppo) env.traffic_mix_ppo = ctx->opt_mix_ppo;
    if (ctx->has_mix_idm) env.traffic_mix_idm = ctx->opt_mix_idm;
    if (ctx->has_mix_expert) env.traffic_mix_expert = ctx->opt_mix_expert;
    if (ctx->has_idm_rand) env.idm_random_velocity = ctx->opt_idm_rand;
    if (ctx->has_idm_def_vel) env.idm_default_velocity = ctx->opt_idm_def_vel;
    env.sdc_track_index = asset->sdc_track_index;
    env.num_tracks_to_predict = asset->num_tracks_to_predict;
    env.tracks_to_predict_indices = asset->tracks_to_predict_indices;
    env.num_objects = asset->num_objects;
    env.num_roads = asset->num_roads;
    env.num_entities = asset->num_entities;
    int n_obj = asset->num_objects;
    Entity *tmp_ents = (Entity *)malloc((size_t)(n_obj > 0 ? n_obj : 1) * sizeof(Entity));
    if (!tmp_ents) {
        map_asset_release(asset);
        ctx->slot_loaded[slot_idx] = 0;
        ctx->slot_counts[slot_idx] = 0;
        ctx->slot_assets[slot_idx] = NULL;
        return;
    }
    if (n_obj > 0) {
        memcpy(tmp_ents, asset->template_entities, (size_t)n_obj * sizeof(Entity));
    }
    env.entities = tmp_ents;
    set_active_agents(&env);
    int cnt = env.active_agent_count;
    free(tmp_ents);
    free(env.active_agent_indices);
    free(env.static_agent_indices);
    free(env.expert_static_agent_indices);
    if (cnt > 0) {
        ctx->slot_counts[slot_idx] = cnt;
        if (ctx->return_assets) {
            ctx->slot_assets[slot_idx] = asset;
        } else {
            map_asset_release(asset);
            ctx->slot_assets[slot_idx] = NULL;
        }
    } else {
        ctx->slot_counts[slot_idx] = 0;
        ctx->slot_assets[slot_idx] = NULL;
        map_asset_release(asset);
    }
}

static PyObject* _my_shared_impl(PyObject* kwargs, int return_assets) {
    //char* map_dir = unpack_str(kwargs, "map_dir");
    char* split = unpack_str(kwargs, "split");
    char* data_root = unpack_str(kwargs, "data_root");

    int num_agents = unpack(kwargs, "num_agents");
    int num_maps = unpack(kwargs, "num_maps");

    if (!data_root || !split) {
        free(split);
        free(data_root);
        PyErr_SetString(PyExc_TypeError, "data_root and split must be set");
        return NULL;
    }
    assert(data_root && split);

    int init_mode = unpack(kwargs, "init_mode");
    int control_mode = unpack(kwargs, "control_mode");
    int init_steps = unpack(kwargs, "init_steps");
    int max_controlled_agents = unpack(kwargs, "max_controlled_agents");
    int goal_behavior = unpack(kwargs, "goal_behavior");
    float goal_target_distance = unpack(kwargs, "goal_target_distance");
    float goal_lane_change_prob = (float)unpack(kwargs, "goal_lane_change_prob");
    int use_all_maps = unpack(kwargs, "use_all_maps");
    int specific_map_id = unpack(kwargs, "map_id");  // Default: -1
    if (PyErr_Occurred()) {
        free(split);
        free(data_root);
        return NULL;
    }
    int num_workers = 1;
    int return_slot_map = 0;
    int has_explicit_map_ids = 0;
    int *explicit_map_ids = NULL;
    int num_explicit_maps = 0;
    if (kwargs) {
        PyObject *nw_obj = PyDict_GetItemString(kwargs, "num_workers");
        if (nw_obj && nw_obj != Py_None) {
            long nw_l = PyLong_AsLong(nw_obj);
            if (nw_l == -1 && PyErr_Occurred()) {
                PyErr_Clear();
            } else if (nw_l > 1) {
                num_workers = (nw_l > 128) ? 128 : (int)nw_l;
            }
        }
        PyObject *rsm_obj = PyDict_GetItemString(kwargs, "return_slot_map");
        if (rsm_obj && PyObject_IsTrue(rsm_obj) == 1) {
            return_slot_map = 1;
        }
        PyObject *mids_obj = PyDict_GetItemString(kwargs, "map_ids");
        if (mids_obj && mids_obj != Py_None) {
            PyObject *mseq = bbx_sequence_fast(mids_obj, "map_ids must be a sequence of integers");
            if (!mseq) {
                free(split);
                free(data_root);
                return NULL;
            }
            has_explicit_map_ids = 1;
            Py_ssize_t mlen = PySequence_Fast_GET_SIZE(mseq);
            num_explicit_maps = (int)mlen;
            if (num_explicit_maps > 0) {
                explicit_map_ids = (int *)malloc((size_t)num_explicit_maps * sizeof(int));
                if (!explicit_map_ids) {
                    Py_DECREF(mseq);
                    free(split);
                    free(data_root);
                    return PyErr_NoMemory();
                }
                PyObject **mitems = PySequence_Fast_ITEMS(mseq);
                for (int i = 0; i < num_explicit_maps; i++) {
                    long mid_v = PyLong_AsLong(mitems[i]);
                    if (PyErr_Occurred() || mid_v < 0 || mid_v > INT_MAX) {
                        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "map_ids must contain non-negative integers");
                        free(explicit_map_ids);
                        Py_DECREF(mseq);
                        free(split);
                        free(data_root);
                        return NULL;
                    }
                    explicit_map_ids[i] = (int)mid_v;
                }
            }
            Py_DECREF(mseq);
        }
    }
    if (!has_explicit_map_ids && specific_map_id < 0 && !use_all_maps) {
        if (num_maps <= 0) {
            free(split);
            free(data_root);
            PyErr_SetString(PyExc_ValueError, "num_maps must be positive");
            return NULL;
        }
        clock_gettime(CLOCK_REALTIME, &ts);
        srand(ts.tv_nsec);
    }
    int total_agent_count = 0;
    int env_count = 0;
    int max_envs = has_explicit_map_ids ? num_explicit_maps : ((specific_map_id >= 0) ? 1 : (use_all_maps ? num_maps : num_agents));
    if (max_envs < 0) {
        free(explicit_map_ids);
        free(split);
        free(data_root);
        PyErr_SetString(PyExc_ValueError, "max_envs (num_maps / num_agents) must be non-negative");
        return NULL;
    }
    int map_idx = 0;
    int maps_checked = 0;
    PyObject* agent_offsets = PyList_New(max_envs+1);
    PyObject* map_ids = PyList_New(max_envs);
    PyObject* loaded_slots = return_slot_map ? PyList_New(0) : NULL;
    if (!agent_offsets || !map_ids || (return_slot_map && !loaded_slots)) {
        free(explicit_map_ids);
        free(split);
        free(data_root);
        Py_XDECREF(agent_offsets);
        Py_XDECREF(map_ids);
        Py_XDECREF(loaded_slots);
        return NULL;
    }
    MapAsset** retained_assets = NULL;
    if (return_assets && max_envs > 0) {
        retained_assets = (MapAsset**)calloc((size_t)max_envs, sizeof(MapAsset*));
        if (!retained_assets) {
            free(explicit_map_ids);
            free(split);
            free(data_root);
            Py_DECREF(agent_offsets);
            Py_DECREF(map_ids);
            Py_XDECREF(loaded_slots);
            PyErr_NoMemory();
            return NULL;
        }
    }

    float opt_mix_ppo = 0.0f, opt_mix_idm = 0.0f, opt_mix_expert = 0.0f, opt_idm_def_vel = 0.0f;
    int has_mix_ppo = 0, has_mix_idm = 0, has_mix_expert = 0, has_idm_rand = 0, has_idm_def_vel = 0;
    int opt_idm_rand = 0;
    if (kwargs) {
        if (PyDict_GetItemString(kwargs, "traffic_mix_ppo")) {
            opt_mix_ppo = (float)unpack(kwargs, "traffic_mix_ppo");
            has_mix_ppo = 1;
        }
        if (PyDict_GetItemString(kwargs, "traffic_mix_idm")) {
            opt_mix_idm = (float)unpack(kwargs, "traffic_mix_idm");
            has_mix_idm = 1;
        }
        if (PyDict_GetItemString(kwargs, "traffic_mix_expert")) {
            opt_mix_expert = (float)unpack(kwargs, "traffic_mix_expert");
            has_mix_expert = 1;
        }
        if (PyDict_GetItemString(kwargs, "idm_random_velocity")) {
            opt_idm_rand = (int)unpack(kwargs, "idm_random_velocity");
            has_idm_rand = 1;
        }
        if (PyDict_GetItemString(kwargs, "idm_default_velocity")) {
            opt_idm_def_vel = (float)unpack(kwargs, "idm_default_velocity");
            has_idm_def_vel = 1;
        }
    }

    // Fast parallel deterministic map scan for explicit map_ids OR use_all_maps=True
    if ((explicit_map_ids != NULL && num_explicit_maps > 0) ||
        (specific_map_id < 0 && use_all_maps && num_maps >= 4 && num_workers > 1)) {
        int n_scan = (explicit_map_ids != NULL) ? num_explicit_maps : num_maps;
        MapAsset **slot_assets = (MapAsset **)calloc((size_t)n_scan, sizeof(MapAsset *));
        int *slot_counts = (int *)calloc((size_t)n_scan, sizeof(int));
        int *slot_loaded = (int *)calloc((size_t)n_scan, sizeof(int));
        if (slot_assets && slot_counts && slot_loaded) {
            BbxSharedScanCtx sctx;
            sctx.data_root = data_root;
            sctx.split = split;
            sctx.init_mode = init_mode;
            sctx.control_mode = control_mode;
            sctx.init_steps = init_steps;
            sctx.max_controlled_agents = max_controlled_agents;
            sctx.goal_behavior = goal_behavior;
            sctx.goal_target_distance = goal_target_distance;
            sctx.goal_lane_change_prob = goal_lane_change_prob;
            sctx.has_mix_ppo = has_mix_ppo;
            sctx.has_mix_idm = has_mix_idm;
            sctx.has_mix_expert = has_mix_expert;
            sctx.has_idm_rand = has_idm_rand;
            sctx.has_idm_def_vel = has_idm_def_vel;
            sctx.opt_mix_ppo = opt_mix_ppo;
            sctx.opt_mix_idm = opt_mix_idm;
            sctx.opt_mix_expert = opt_mix_expert;
            sctx.opt_idm_rand = opt_idm_rand;
            sctx.opt_idm_def_vel = opt_idm_def_vel;
            sctx.return_assets = return_assets;
            sctx.explicit_map_ids = explicit_map_ids;
            sctx.slot_assets = slot_assets;
            sctx.slot_counts = slot_counts;
            sctx.slot_loaded = slot_loaded;
            Py_BEGIN_ALLOW_THREADS
            if (num_workers > 1 && n_scan >= 2) {
                bbx_drive_parallel_for(n_scan, num_workers, bbx_shared_scan_cb, &sctx);
            } else {
                for (int s = 0; s < n_scan; s++) bbx_shared_scan_cb(s, &sctx);
            }
            Py_END_ALLOW_THREADS
            for (int s = 0; s < n_scan; s++) {
                if (!slot_loaded[s] || slot_counts[s] <= 0) continue;
                int actual_mid = explicit_map_ids ? explicit_map_ids[s] : s;
                PyObject *map_id_obj = PyLong_FromLong(actual_mid);
                PyList_SetItem(map_ids, env_count, map_id_obj);
                PyObject *offset = PyLong_FromLong(total_agent_count);
                PyList_SetItem(agent_offsets, env_count, offset);
                total_agent_count += slot_counts[s];
                if (retained_assets) {
                    retained_assets[env_count] = slot_assets[s];
                }
                if (loaded_slots) {
                    PyObject *si = PyLong_FromLong(s);
                    PyList_Append(loaded_slots, si);
                    Py_DECREF(si);
                }
                env_count++;
            }
            free(slot_assets);
            free(slot_counts);
            free(slot_loaded);
            map_idx = max_envs;  // Skip serial loop below
        } else {
            free(slot_assets);
            free(slot_counts);
            free(slot_loaded);
        }
    }

    // getting env count
    while (!has_explicit_map_ids &&
           ((specific_map_id >= 0 && env_count == 0) ||
            (specific_map_id < 0 && (use_all_maps ? map_idx < max_envs : total_agent_count < num_agents && env_count < max_envs)))) {
        char map_file[4096];
        int map_id = (specific_map_id >= 0) ? specific_map_id : (use_all_maps ? map_idx++ : rand() % num_maps);
        Drive* env = calloc(1, sizeof(Drive));
        snprintf(map_file, sizeof(map_file), "%s/%s/map_%06d.bin", data_root, split, map_id);
        env->init_mode = init_mode;
        env->control_mode = control_mode;
        env->init_steps = init_steps;
        env->max_controlled_agents = max_controlled_agents;
        env->goal_behavior = goal_behavior;
        env->goal_target_distance = goal_target_distance;
        env->goal_lane_change_prob = goal_lane_change_prob;
        if (has_mix_ppo) env->traffic_mix_ppo = opt_mix_ppo;
        if (has_mix_idm) env->traffic_mix_idm = opt_mix_idm;
        if (has_mix_expert) env->traffic_mix_expert = opt_mix_expert;
        if (has_idm_rand) env->idm_random_velocity = opt_idm_rand;
        if (has_idm_def_vel) env->idm_default_velocity = opt_idm_def_vel;

        // Load via LRU MapAsset cache (and keep ref for my_init when return_assets=1 so N>128 never thrashes!)
        MapAsset *asset = NULL;
        Py_BEGIN_ALLOW_THREADS
        asset = map_asset_get_or_load(map_file);
        if (asset != NULL) {
            env->sdc_track_index = asset->sdc_track_index;
            env->num_tracks_to_predict = asset->num_tracks_to_predict;
            env->tracks_to_predict_indices = asset->tracks_to_predict_indices;
            env->num_objects = asset->num_objects;
            env->num_roads = asset->num_roads;
            env->num_entities = asset->num_entities;
            env->entities = (Entity *)malloc((size_t)(asset->num_objects > 0 ? asset->num_objects : 1) * sizeof(Entity));
            if (asset->num_objects > 0) {
                memcpy(env->entities, asset->template_entities, (size_t)asset->num_objects * sizeof(Entity));
            }
            set_active_agents(env);
        }
        Py_END_ALLOW_THREADS
        if (asset == NULL) {
            maps_checked++;
            free(env);
            if (maps_checked >= num_maps * 3) {
                if (retained_assets) {
                    for (int k = 0; k < env_count; k++) map_asset_release(retained_assets[k]);
                    free(retained_assets);
                }
                free(split);
                free(data_root);
                PyErr_SetString(PyExc_RuntimeError, "Too many map load failures");
                Py_DECREF(agent_offsets);
                Py_DECREF(map_ids);
                Py_XDECREF(loaded_slots);
                return NULL;
            }
            continue;
        }

        // Skip map if it doesn't contain any controllable agents
        if (env->active_agent_count == 0) {
            free(env->entities);
            free(env->active_agent_indices);
            free(env->static_agent_indices);
            free(env->expert_static_agent_indices);
            free(env);
            map_asset_release(asset);
            if (!use_all_maps) {
                maps_checked++;
                if (maps_checked >= num_maps) {
                    if (retained_assets) {
                        for (int k = 0; k < env_count; k++) map_asset_release(retained_assets[k]);
                        free(retained_assets);
                    }
                    free(split);
                    free(data_root);
                    Py_DECREF(agent_offsets);
                    Py_DECREF(map_ids);
                    Py_XDECREF(loaded_slots);
                    char error_msg[256];
                    snprintf(error_msg, sizeof(error_msg), "No controllable agents found in any of the %d available maps", num_maps);
                    PyErr_SetString(PyExc_ValueError, error_msg);
                    return NULL;
                }
            }
            continue;
        }

        // Store map_id
        PyObject *map_id_obj = PyLong_FromLong(map_id);
        PyList_SetItem(map_ids, env_count, map_id_obj);
        // Store agent offset
        PyObject *offset = PyLong_FromLong(total_agent_count);
        PyList_SetItem(agent_offsets, env_count, offset);
        total_agent_count += env->active_agent_count;
        if (retained_assets) {
            retained_assets[env_count] = asset; // transfer caller ref
        } else {
            map_asset_release(asset);
        }
        env_count++;
        free(env->entities);
        free(env->active_agent_indices);
        free(env->static_agent_indices);
        free(env->expert_static_agent_indices);
        free(env);
    }
    int had_explicit_maps = has_explicit_map_ids;
    free(explicit_map_ids);
    free(split);
    free(data_root);
    if (!had_explicit_maps && !use_all_maps && total_agent_count >= num_agents) {
        total_agent_count = num_agents;
    }
    PyObject *final_total_agent_count = PyLong_FromLong(total_agent_count);
    PyList_SetItem(agent_offsets, env_count, final_total_agent_count);
    PyObject *final_env_count = PyLong_FromLong(env_count);
    // resize lists
    PyObject *resized_agent_offsets = PyList_GetSlice(agent_offsets, 0, env_count + 1);
    PyObject *resized_map_ids = PyList_GetSlice(map_ids, 0, env_count);
    Py_DECREF(agent_offsets);
    Py_DECREF(map_ids);
    if (return_assets) {
        SharedMapAssets *sma = (SharedMapAssets *)malloc(sizeof(SharedMapAssets));
        if (!sma) {
            if (retained_assets) {
                for (int k = 0; k < env_count; k++) map_asset_release(retained_assets[k]);
                free(retained_assets);
            }
            Py_DECREF(resized_agent_offsets);
            Py_DECREF(resized_map_ids);
            Py_DECREF(final_env_count);
            Py_XDECREF(loaded_slots);
            PyErr_NoMemory();
            return NULL;
        }
        sma->count = env_count;
        sma->assets = retained_assets;
        PyObject *cap = PyCapsule_New(sma, SHARED_MAP_ASSETS_CAPSULE_NAME, _free_shared_map_assets_capsule);
        if (!cap) {
            if (sma->assets) {
                for (int k = 0; k < sma->count; k++) map_asset_release(sma->assets[k]);
                free(sma->assets);
            }
            free(sma);
            Py_DECREF(resized_agent_offsets);
            Py_DECREF(resized_map_ids);
            Py_DECREF(final_env_count);
            Py_XDECREF(loaded_slots);
            return NULL;
        }
        PyObject *tuple = PyTuple_New(loaded_slots ? 5 : 4);
        PyTuple_SetItem(tuple, 0, resized_agent_offsets);
        PyTuple_SetItem(tuple, 1, resized_map_ids);
        PyTuple_SetItem(tuple, 2, final_env_count);
        PyTuple_SetItem(tuple, 3, cap);
        if (loaded_slots) PyTuple_SetItem(tuple, 4, loaded_slots);
        return tuple;
    }
    Py_XDECREF(loaded_slots);
    PyObject *tuple = PyTuple_New(3);
    PyTuple_SetItem(tuple, 0, resized_agent_offsets);
    PyTuple_SetItem(tuple, 1, resized_map_ids);
    PyTuple_SetItem(tuple, 2, final_env_count);
    return tuple;
}

static PyObject* my_shared(PyObject* self, PyObject* args, PyObject* kwargs) {
    (void)self;
    (void)args;
    return _my_shared_impl(kwargs, 0);
}

static PyObject* shared_with_assets(PyObject* self, PyObject* args, PyObject* kwargs) {
    (void)self;
    (void)args;
    return _my_shared_impl(kwargs, 1);
}

#define INI_CACHE_SIZE 8
typedef struct IniCacheSlot {
    char path[1024];
    dev_t dev;
    ino_t ino;
    off_t fsize;
    time_t mtime;
    long mtime_nsec;
    uint64_t lru_tick;
    int valid;
    env_init_config conf;
} IniCacheSlot;

static pthread_mutex_t g_ini_cache_mutex = PTHREAD_MUTEX_INITIALIZER;
static IniCacheSlot g_ini_cache[INI_CACHE_SIZE];
static uint64_t g_ini_cache_clock = 0;

static int parse_ini_cached(const char *ini_file, env_init_config *out_conf) {
    memset(out_conf, 0, sizeof(*out_conf));
    if (!ini_file) return -1;
    struct stat st;
    int have_stat = (stat(ini_file, &st) == 0 && strlen(ini_file) < sizeof(g_ini_cache[0].path));
    long mtime_nsec = have_stat ? _stat_mtime_nsec(&st) : 0L;
    if (have_stat) {
        pthread_mutex_lock(&g_ini_cache_mutex);
        for (int i = 0; i < INI_CACHE_SIZE; i++) {
            if (g_ini_cache[i].valid &&
                g_ini_cache[i].dev == st.st_dev &&
                g_ini_cache[i].ino == st.st_ino &&
                g_ini_cache[i].fsize == st.st_size &&
                g_ini_cache[i].mtime == st.st_mtime &&
                g_ini_cache[i].mtime_nsec == mtime_nsec &&
                strcmp(g_ini_cache[i].path, ini_file) == 0) {
                g_ini_cache[i].lru_tick = ++g_ini_cache_clock;
                *out_conf = g_ini_cache[i].conf;
                pthread_mutex_unlock(&g_ini_cache_mutex);
                return 0;
            }
        }
        pthread_mutex_unlock(&g_ini_cache_mutex);
    }
    int rc = ini_parse(ini_file, handler, out_conf);
    if (rc >= 0 && have_stat) {
        time_t now_sec = time(NULL);
        long long dt_sec = (long long)now_sec - (long long)st.st_mtime;
        if (dt_sec > 1 || dt_sec < -1) {
            pthread_mutex_lock(&g_ini_cache_mutex);
            int victim = 0;
            uint64_t oldest = UINT64_MAX;
            for (int i = 0; i < INI_CACHE_SIZE; i++) {
                if (!g_ini_cache[i].valid) { victim = i; break; }
                if (strcmp(g_ini_cache[i].path, ini_file) == 0) { victim = i; break; }
                if (g_ini_cache[i].lru_tick < oldest) { oldest = g_ini_cache[i].lru_tick; victim = i; }
            }
            strncpy(g_ini_cache[victim].path, ini_file, sizeof(g_ini_cache[victim].path) - 1);
            g_ini_cache[victim].path[sizeof(g_ini_cache[victim].path) - 1] = '\0';
            g_ini_cache[victim].dev = st.st_dev;
            g_ini_cache[victim].ino = st.st_ino;
            g_ini_cache[victim].fsize = st.st_size;
            g_ini_cache[victim].mtime = st.st_mtime;
            g_ini_cache[victim].mtime_nsec = mtime_nsec;
            g_ini_cache[victim].lru_tick = ++g_ini_cache_clock;
            g_ini_cache[victim].valid = 1;
            g_ini_cache[victim].conf = *out_conf;
            pthread_mutex_unlock(&g_ini_cache_mutex);
        }
    }
    return rc;
}

// Shared helper: unpack all env-invariant kwargs & INI config into `env`.
// Sets `*out_split` and `*out_data_root` (caller frees) and `env->ini_file` (caller frees).
static int bbx_unpack_drive_common_kwargs(Drive *env, PyObject *kwargs, char **out_split, char **out_data_root) {
    *out_split = NULL;
    *out_data_root = NULL;
    env->human_agent_idx = unpack(kwargs, "human_agent_idx");
    env->ini_file = unpack_str(kwargs, "ini_file");
    if (PyErr_Occurred()) return -1;
    env_init_config conf = {0};
    if (parse_ini_cached(env->ini_file, &conf) < 0) {
        printf("Error while loading %s", env->ini_file);
    }
    PyObject *v_ep = kwargs ? PyDict_GetItemString(kwargs, "episode_length") : NULL;
    if (v_ep && v_ep != Py_None) {
        conf.episode_length = (int)unpack(kwargs, "episode_length");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_speed_limit")) {
        conf.reward_speed_limit = (float)unpack(kwargs, "reward_speed_limit");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_lane_alignment")) {
        conf.reward_lane_alignment = (float)unpack(kwargs, "reward_lane_alignment");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_lane_distance")) {
        conf.reward_lane_distance = (float)unpack(kwargs, "reward_lane_distance");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_velocity")) {
        conf.reward_velocity = (float)unpack(kwargs, "reward_velocity");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_comfort")) {
        conf.reward_comfort = (float)unpack(kwargs, "reward_comfort");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_l_align")) {
        conf.reward_l_align = (float)unpack(kwargs, "reward_l_align");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_l_align_vel")) {
        conf.reward_l_align_vel = (float)unpack(kwargs, "reward_l_align_vel");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_l_center")) {
        conf.reward_l_center = (float)unpack(kwargs, "reward_l_center");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_l_center_bias")) {
        conf.reward_l_center_bias = (float)unpack(kwargs, "reward_l_center_bias");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_reverse")) {
        conf.reward_reverse = (float)unpack(kwargs, "reward_reverse");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_jerk_legacy")) {
        conf.reward_jerk_legacy = (float)unpack(kwargs, "reward_jerk_legacy");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_conditioning")) {
        conf.reward_conditioning = (int)unpack(kwargs, "reward_conditioning");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "action_type_override")) {
        conf.action_type = (int)unpack(kwargs, "action_type_override");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "dynamics_model_override")) {
        conf.dynamics_model = (int)unpack(kwargs, "dynamics_model_override");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "reward_timestep")) {
        conf.reward_timestep = (float)unpack(kwargs, "reward_timestep");
    }

    env->creward_deterministic = 0;
    if (kwargs && PyDict_GetItemString(kwargs, "creward_deterministic")) {
        env->creward_deterministic = (int)unpack(kwargs, "creward_deterministic");
    }
    env->emit_jerk_ego_obs = 0;
    if (kwargs && PyDict_GetItemString(kwargs, "emit_jerk_ego_obs")) {
        env->emit_jerk_ego_obs = (int)unpack(kwargs, "emit_jerk_ego_obs");
    }
    env->ego_entity_idx = -1;
    if (kwargs && PyDict_GetItemString(kwargs, "ego_entity_idx")) {
        env->ego_entity_idx = (int)unpack(kwargs, "ego_entity_idx");
    }
    static const char *CREWARD_FIELDS[CREWARD_FEATURES] = {
        "delta_goal", "alpha_collision", "alpha_boundary", "alpha_comfort",
        "alpha_l_align", "alpha_vel_align", "alpha_l_center",
        "alpha_center_bias", "alpha_reverse", "goal_speed",
    };
    for (int i = 0; i < CREWARD_FEATURES; i++) {
        char key[64];
        snprintf(key, sizeof(key), "creward_ego_%s", CREWARD_FIELDS[i]);
        env->creward_ego[i] = (kwargs && PyDict_GetItemString(kwargs, key))
            ? (float)unpack(kwargs, key) : 0.0f;
    }
    env->creward_traffic_count = 1;
    if (kwargs && PyDict_GetItemString(kwargs, "creward_traffic_count")) {
        env->creward_traffic_count = (int)unpack(kwargs, "creward_traffic_count");
    }
    if (env->creward_traffic_count < 1) env->creward_traffic_count = 1;
    if (env->creward_traffic_count > MAX_TRAFFIC_PROFILES) env->creward_traffic_count = MAX_TRAFFIC_PROFILES;
    for (int p = 0; p < env->creward_traffic_count; p++) {
        for (int i = 0; i < CREWARD_FEATURES; i++) {
            char key[64];
            snprintf(key, sizeof(key), "creward_traffic_%d_%s", p, CREWARD_FIELDS[i]);
            env->creward_traffic[p][i] = (kwargs && PyDict_GetItemString(kwargs, key))
                ? (float)unpack(kwargs, key) : 0.0f;
        }
    }
    if (conf.episode_length <= 0) {
        PyErr_SetString(PyExc_ValueError, "episode_length must be > 0 (set in INI or kwargs)");
        return -1;
    }
    env->action_type = conf.action_type;
    env->dynamics_model = conf.dynamics_model;
    env->reward_vehicle_collision = conf.reward_vehicle_collision;
    env->reward_offroad_collision = conf.reward_offroad_collision;
    env->reward_speed_limit = conf.reward_speed_limit;
    env->reward_lane_alignment = conf.reward_lane_alignment;
    env->reward_lane_distance = conf.reward_lane_distance;
    env->reward_velocity = conf.reward_velocity;
    env->reward_comfort = conf.reward_comfort;
    env->reward_l_align = conf.reward_l_align;
    env->reward_l_align_vel = conf.reward_l_align_vel;
    env->reward_l_center = conf.reward_l_center;
    env->reward_l_center_bias = conf.reward_l_center_bias;
    env->reward_reverse = conf.reward_reverse;
    env->reward_jerk_legacy = conf.reward_jerk_legacy;
    env->reward_conditioning = conf.reward_conditioning;
    env->reward_timestep = conf.reward_timestep;
    env->reward_goal = conf.reward_goal;
    env->reward_goal_post_respawn = conf.reward_goal_post_respawn;
    env->episode_length = conf.episode_length;
    env->termination_mode = conf.termination_mode;
    env->collision_behavior = conf.collision_behavior;
    env->offroad_behavior = conf.offroad_behavior;
    env->max_controlled_agents = unpack(kwargs, "max_controlled_agents");
    env->idm_others = (int)unpack(kwargs, "idm_others");
    env->dt = conf.dt;
    env->collision_shrink = conf.collision_shrink;
    env->init_mode = (int)unpack(kwargs, "init_mode");
    env->control_mode = (int)unpack(kwargs, "control_mode");
    env->goal_behavior = (int)unpack(kwargs, "goal_behavior");
    env->goal_target_distance = (float)unpack(kwargs, "goal_target_distance");
    env->goal_lane_change_prob = (float)unpack(kwargs, "goal_lane_change_prob");
    env->goal_radius = (float)unpack(kwargs, "goal_radius");
    env->goal_speed = (float)unpack(kwargs, "goal_speed");
    *out_split = unpack_str(kwargs, "split");
    *out_data_root = unpack_str(kwargs, "data_root");
    int init_steps = unpack(kwargs, "init_steps");
    env->init_steps = init_steps;
    env->timestep = init_steps;

    env->include_global_state = 0;
    if (kwargs && PyDict_GetItemString(kwargs, "include_global_state")) {
        env->include_global_state = (int)unpack(kwargs, "include_global_state");
    }
    env->placeholder_agents = 0;
    if (kwargs && PyDict_GetItemString(kwargs, "placeholder_agents")) {
        env->placeholder_agents = (int)unpack(kwargs, "placeholder_agents");
    }
    env->max_obs_partners = MAX_OBS_PARTNERS;
    if (kwargs && PyDict_GetItemString(kwargs, "max_obs_partners")) {
        env->max_obs_partners = (int)unpack(kwargs, "max_obs_partners");
    }
    env->traffic_mix_ppo = 0.0f;
    env->traffic_mix_idm = 0.0f;
    env->traffic_mix_expert = 0.0f;
    env->idm_random_velocity = 0;
    env->idm_default_velocity = 15.0f;
    if (kwargs && PyDict_GetItemString(kwargs, "traffic_mix_ppo")) {
        env->traffic_mix_ppo = (float)unpack(kwargs, "traffic_mix_ppo");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "traffic_mix_idm")) {
        env->traffic_mix_idm = (float)unpack(kwargs, "traffic_mix_idm");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "traffic_mix_expert")) {
        env->traffic_mix_expert = (float)unpack(kwargs, "traffic_mix_expert");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "idm_random_velocity")) {
        env->idm_random_velocity = (int)unpack(kwargs, "idm_random_velocity");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "idm_default_velocity")) {
        env->idm_default_velocity = (float)unpack(kwargs, "idm_default_velocity");
    }
    if (PyErr_Occurred() || !*out_split || !*out_data_root) {
        free(*out_split);
        free(*out_data_root);
        *out_split = NULL;
        *out_data_root = NULL;
        return -1;
    }
    return 0;
}

static int my_init(Env *env, PyObject *args, PyObject *kwargs) {
    (void)args;
    char *split = NULL;
    char *data_root = NULL;
    if (bbx_unpack_drive_common_kwargs(env, kwargs, &split, &data_root) < 0) {
        return -1;
    }

    // Optional per-step reward breakdown buffer (shape: [max_agents, REWARD_COMPONENT_COUNT]).
    env->reward_components = NULL;
    env->reward_components_raw = NULL;
    if (kwargs) {
        const char *rc_keys[2] = {"reward_components", "reward_components_raw"};
        float **rc_ptrs[2] = {&env->reward_components, &env->reward_components_raw};
        for (int k = 0; k < 2; k++) {
            PyObject *rc_obj = PyDict_GetItemString(kwargs, rc_keys[k]);
            if (rc_obj && rc_obj != Py_None) {
                if (!PyObject_TypeCheck(rc_obj, &PyArray_Type)) {
                    free(split); free(data_root);
                    PyErr_Format(PyExc_TypeError, "%s must be a NumPy array", rc_keys[k]);
                    return -1;
                }
                PyArrayObject *rc_arr = (PyArrayObject *)rc_obj;
                if (!PyArray_ISCONTIGUOUS(rc_arr)) {
                    free(split); free(data_root);
                    PyErr_Format(PyExc_ValueError, "%s must be contiguous", rc_keys[k]);
                    return -1;
                }
                if (PyArray_TYPE(rc_arr) != NPY_FLOAT32) {
                    free(split); free(data_root);
                    PyErr_Format(PyExc_ValueError, "%s must be float32", rc_keys[k]);
                    return -1;
                }
                *rc_ptrs[k] = PyArray_DATA(rc_arr);
            }
        }
    }

    int map_id = unpack(kwargs, "map_id");
    int max_agents = unpack(kwargs, "max_agents");
    if (PyErr_Occurred()) {
        free(split);
        free(data_root);
        return -1;
    }
    env->map_id = map_id;

    char map_file[4096];
    snprintf(map_file, sizeof(map_file), "%s/%s/map_%06d.bin", data_root, split, map_id);
    free(split);
    free(data_root);
    env->num_agents = max_agents;
    env->map_name = strdup(map_file);

    // Consume preloaded MapAsset from binding.shared_with_assets when provided (avoids N>128 cache thrashing)
    if (env->placeholder_agents == 0 && kwargs) {
        PyObject *cap_obj = PyDict_GetItemString(kwargs, "preloaded_assets");
        PyObject *idx_obj = PyDict_GetItemString(kwargs, "preloaded_idx");
        if (cap_obj && cap_obj != Py_None && idx_obj && PyCapsule_IsValid(cap_obj, SHARED_MAP_ASSETS_CAPSULE_NAME)) {
            SharedMapAssets *sma = (SharedMapAssets *)PyCapsule_GetPointer(cap_obj, SHARED_MAP_ASSETS_CAPSULE_NAME);
            long pidx = PyLong_AsLong(idx_obj);
            if (sma && sma->assets && !PyErr_Occurred() && pidx >= 0 && pidx < sma->count && sma->assets[pidx] != NULL) {
                env->map_asset = map_asset_retain(sma->assets[pidx]);
            } else {
                PyErr_Clear();
            }
        }
    }

    if (bbx_drive_is_rand_free(env)) {
        Py_BEGIN_ALLOW_THREADS
        init(env);
        Py_END_ALLOW_THREADS
    } else {
        init(env);
    }
    if (!env->entities) {
        PyErr_Format(
            PyExc_ValueError,
            "Failed to load binary map '%s' (corrupted, truncated, or unsupported format)",
            env->map_name ? env->map_name : "<null>"
        );
        return -1;
    }
    return 0;
}

static void bbx_vec_init_env_cb(int idx, void *ctx) {
    Drive **envs = (Drive **)ctx;
    init(envs[idx]);
}

// Batch-initialize all sub-envs in one C call with parallel init(env) across pthreads.
// Args: (observations, actions, rewards, terminals, truncations,
//        reward_components, reward_components_raw,
//        agent_offsets, map_ids, preloaded_assets, seed, num_workers, **common_kwargs)
static PyObject* vec_init_from_assets(PyObject* self, PyObject* args, PyObject* kwargs) {
    (void)self;
    if (PyTuple_Size(args) != 12) {
        PyErr_SetString(PyExc_TypeError, "vec_init_from_assets requires 12 positional arguments");
        return NULL;
    }

    PyObject *obs_o = PyTuple_GetItem(args, 0);
    PyObject *act_o = PyTuple_GetItem(args, 1);
    PyObject *rew_o = PyTuple_GetItem(args, 2);
    PyObject *term_o = PyTuple_GetItem(args, 3);
    PyObject *trunc_o = PyTuple_GetItem(args, 4);
    PyObject *rc_o = PyTuple_GetItem(args, 5);
    PyObject *rc_raw_o = PyTuple_GetItem(args, 6);
    PyObject *offsets_o = PyTuple_GetItem(args, 7);
    PyObject *map_ids_o = PyTuple_GetItem(args, 8);
    PyObject *cap_o = PyTuple_GetItem(args, 9);
    PyObject *seed_o = PyTuple_GetItem(args, 10);
    PyObject *nw_o = PyTuple_GetItem(args, 11);

    int init_skip_obs = 0;
    int init_skip_metrics = 0;
    int init_obs_ego_only = -1;
    if (kwargs) {
        PyObject *v = PyDict_GetItemString(kwargs, "skip_observations");
        if (v && v != Py_None) init_skip_obs = (int)PyLong_AsLong(v) ? 1 : 0;
        v = PyDict_GetItemString(kwargs, "skip_metrics");
        if (v && v != Py_None) {
            long sm = PyLong_AsLong(v);
            init_skip_metrics = (sm == 2) ? 2 : (sm ? 1 : 0);
        }
        v = PyDict_GetItemString(kwargs, "obs_ego_only_idx");
        if (v && v != Py_None) init_obs_ego_only = (int)PyLong_AsLong(v);
        if (PyErr_Occurred()) return NULL;
    }

    int obs_is_none = (obs_o == Py_None);
    if (obs_is_none && !init_skip_obs) {
        PyErr_SetString(PyExc_TypeError, "observations may be None only when skip_observations=1");
        return NULL;
    }
    if ((!obs_is_none && !PyArray_Check(obs_o)) || !PyArray_Check(act_o) || !PyArray_Check(rew_o) ||
        !PyArray_Check(term_o) || !PyArray_Check(trunc_o)) {
        PyErr_SetString(PyExc_TypeError, "obs/act/rew/term/trunc must be NumPy arrays");
        return NULL;
    }
    PyArrayObject *obs_arr = obs_is_none ? NULL : (PyArrayObject *)obs_o;
    PyArrayObject *act_arr = (PyArrayObject *)act_o;
    PyArrayObject *rew_arr = (PyArrayObject *)rew_o;
    PyArrayObject *term_arr = (PyArrayObject *)term_o;
    PyArrayObject *trunc_arr = (PyArrayObject *)trunc_o;
    if ((obs_arr && !PyArray_ISCONTIGUOUS(obs_arr)) || !PyArray_ISCONTIGUOUS(act_arr) ||
        !PyArray_ISCONTIGUOUS(rew_arr) || !PyArray_ISCONTIGUOUS(term_arr) ||
        !PyArray_ISCONTIGUOUS(trunc_arr)) {
        PyErr_SetString(PyExc_ValueError, "obs/act/rew/term/trunc must be C-contiguous");
        return NULL;
    }
    if ((obs_arr && !PyArray_ISWRITEABLE(obs_arr)) || !PyArray_ISWRITEABLE(act_arr) ||
        !PyArray_ISWRITEABLE(rew_arr) || !PyArray_ISWRITEABLE(term_arr) ||
        !PyArray_ISWRITEABLE(trunc_arr)) {
        PyErr_SetString(PyExc_ValueError, "obs/act/rew/term/trunc must be writeable");
        return NULL;
    }
    if ((obs_arr && PyArray_NDIM(obs_arr) < 1) || PyArray_NDIM(act_arr) < 1 ||
        PyArray_NDIM(rew_arr) != 1 || PyArray_NDIM(term_arr) != 1 || PyArray_NDIM(trunc_arr) != 1) {
        PyErr_SetString(PyExc_ValueError, "Invalid array ndim for vec_init_from_assets");
        return NULL;
    }
    if (obs_arr && PyArray_TYPE(obs_arr) != NPY_FLOAT32) {
        PyErr_SetString(PyExc_ValueError, "observations must have dtype float32");
        return NULL;
    }
    if (PyArray_ITEMSIZE(act_arr) == sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "Action tensor passed as float64 (pass np.float32 buffer)");
        return NULL;
    }
    if (PyArray_TYPE(act_arr) != NPY_FLOAT32 && PyArray_TYPE(act_arr) != NPY_INT32) {
        PyErr_SetString(PyExc_ValueError, "actions must have dtype float32 or int32");
        return NULL;
    }
    if (PyArray_TYPE(rew_arr) != NPY_FLOAT32) {
        PyErr_SetString(PyExc_ValueError, "rewards must have dtype float32");
        return NULL;
    }
    if ((PyArray_TYPE(term_arr) != NPY_BOOL && PyArray_TYPE(term_arr) != NPY_UINT8) ||
        (PyArray_TYPE(trunc_arr) != NPY_BOOL && PyArray_TYPE(trunc_arr) != NPY_UINT8)) {
        PyErr_SetString(PyExc_ValueError, "terminals/truncations must have dtype bool or uint8");
        return NULL;
    }

    PyArrayObject *rc_arr = NULL;
    PyArrayObject *rc_raw_arr = NULL;
    if (rc_o != Py_None) {
        if (!PyArray_Check(rc_o)) { PyErr_SetString(PyExc_TypeError, "reward_components must be a NumPy array"); return NULL; }
        rc_arr = (PyArrayObject *)rc_o;
        if (!PyArray_ISCONTIGUOUS(rc_arr) || !PyArray_ISWRITEABLE(rc_arr) ||
            PyArray_TYPE(rc_arr) != NPY_FLOAT32 || PyArray_NDIM(rc_arr) != 2 ||
            PyArray_DIM(rc_arr, 1) != REWARD_COMPONENT_COUNT) {
            PyErr_SetString(PyExc_ValueError, "reward_components must be contiguous writeable 2D float32 (N, REWARD_COMPONENT_COUNT)");
            return NULL;
        }
    }
    if (rc_raw_o != Py_None) {
        if (!PyArray_Check(rc_raw_o)) { PyErr_SetString(PyExc_TypeError, "reward_components_raw must be a NumPy array"); return NULL; }
        rc_raw_arr = (PyArrayObject *)rc_raw_o;
        if (!PyArray_ISCONTIGUOUS(rc_raw_arr) || !PyArray_ISWRITEABLE(rc_raw_arr) ||
            PyArray_TYPE(rc_raw_arr) != NPY_FLOAT32 || PyArray_NDIM(rc_raw_arr) != 2 ||
            PyArray_DIM(rc_raw_arr, 1) != REWARD_COMPONENT_COUNT) {
            PyErr_SetString(PyExc_ValueError, "reward_components_raw must be contiguous writeable 2D float32 (N, REWARD_COMPONENT_COUNT)");
            return NULL;
        }
    }

    PyObject *offsets_seq = bbx_sequence_fast(offsets_o, "agent_offsets must be a sequence");
    if (!offsets_seq) return NULL;
    PyObject *map_ids_seq = bbx_sequence_fast(map_ids_o, "map_ids must be a sequence");
    if (!map_ids_seq) { Py_DECREF(offsets_seq); return NULL; }

    Py_ssize_t num_envs_ss = PySequence_Fast_GET_SIZE(map_ids_seq);
    if (num_envs_ss <= 0 || PySequence_Fast_GET_SIZE(offsets_seq) != num_envs_ss + 1) {
        Py_DECREF(offsets_seq);
        Py_DECREF(map_ids_seq);
        PyErr_SetString(PyExc_ValueError, "num_envs must be > 0 and len(agent_offsets) == len(map_ids) + 1");
        return NULL;
    }
    int num_envs = (int)num_envs_ss;

    long seed_l = PyLong_AsLong(seed_o);
    if (seed_l == -1 && PyErr_Occurred()) { Py_DECREF(offsets_seq); Py_DECREF(map_ids_seq); return NULL; }
    int seed = (int)seed_l;

    long nw_l = PyLong_AsLong(nw_o);
    if (nw_l == -1 && PyErr_Occurred()) { Py_DECREF(offsets_seq); Py_DECREF(map_ids_seq); return NULL; }
    int num_workers = (nw_l > 1) ? (nw_l > 128 ? 128 : (int)nw_l) : 1;

    SharedMapAssets *sma = NULL;
    if (cap_o && cap_o != Py_None && PyCapsule_IsValid(cap_o, SHARED_MAP_ASSETS_CAPSULE_NAME)) {
        sma = (SharedMapAssets *)PyCapsule_GetPointer(cap_o, SHARED_MAP_ASSETS_CAPSULE_NAME);
    }

    Drive tmpl;
    memset(&tmpl, 0, sizeof(Drive));
    char *split = NULL;
    char *data_root = NULL;
    if (bbx_unpack_drive_common_kwargs(&tmpl, kwargs, &split, &data_root) < 0) {
        free(tmpl.ini_file);
        Py_DECREF(offsets_seq);
        Py_DECREF(map_ids_seq);
        return NULL;
    }

    VecEnv *vec = (VecEnv *)calloc(1, sizeof(VecEnv));
    if (!vec) {
        free(tmpl.ini_file); free(split); free(data_root);
        Py_DECREF(offsets_seq); Py_DECREF(map_ids_seq);
        return PyErr_NoMemory();
    }
    vec->num_envs = num_envs;
    vec->num_workers = num_workers;
    vec->envs = (Env **)calloc((size_t)num_envs, sizeof(Env *));
    if (!vec->envs) {
        free(vec); free(tmpl.ini_file); free(split); free(data_root);
        Py_DECREF(offsets_seq); Py_DECREF(map_ids_seq);
        return PyErr_NoMemory();
    }

    npy_intp obs_stride0 = obs_arr ? PyArray_STRIDE(obs_arr, 0) : 0;
    npy_intp act_stride0 = PyArray_STRIDE(act_arr, 0);
    npy_intp rew_stride0 = PyArray_STRIDE(rew_arr, 0);
    npy_intp term_stride0 = PyArray_STRIDE(term_arr, 0);
    npy_intp trunc_stride0 = PyArray_STRIDE(trunc_arr, 0);
    npy_intp rc_stride0 = rc_arr ? PyArray_STRIDE(rc_arr, 0) : 0;
    npy_intp rc_raw_stride0 = rc_raw_arr ? PyArray_STRIDE(rc_raw_arr, 0) : 0;
    npy_intp max_rows = PyArray_DIM(rew_arr, 0);
    if (obs_arr && PyArray_DIM(obs_arr, 0) < max_rows) max_rows = PyArray_DIM(obs_arr, 0);
    if (PyArray_DIM(act_arr, 0) < max_rows) max_rows = PyArray_DIM(act_arr, 0);
    if (PyArray_DIM(term_arr, 0) < max_rows) max_rows = PyArray_DIM(term_arr, 0);
    if (PyArray_DIM(trunc_arr, 0) < max_rows) max_rows = PyArray_DIM(trunc_arr, 0);
    if (rc_arr && PyArray_DIM(rc_arr, 0) < max_rows) max_rows = PyArray_DIM(rc_arr, 0);
    if (rc_raw_arr && PyArray_DIM(rc_raw_arr, 0) < max_rows) max_rows = PyArray_DIM(rc_raw_arr, 0);

    PyObject *ego_ent_seq = NULL;
    PyObject **ego_ent_items = NULL;
    if (kwargs) {
        PyObject *ee_o = PyDict_GetItemString(kwargs, "ego_entity_indices");
        if (ee_o && ee_o != Py_None) {
            ego_ent_seq = bbx_sequence_fast(ee_o, "ego_entity_indices must be a sequence");
            if (!ego_ent_seq) {
                free(vec->envs); free(vec); free(tmpl.ini_file); free(split); free(data_root);
                Py_DECREF(offsets_seq); Py_DECREF(map_ids_seq);
                return NULL;
            }
            if (PySequence_Fast_GET_SIZE(ego_ent_seq) != num_envs) {
                Py_DECREF(ego_ent_seq);
                free(vec->envs); free(vec); free(tmpl.ini_file); free(split); free(data_root);
                Py_DECREF(offsets_seq); Py_DECREF(map_ids_seq);
                PyErr_SetString(PyExc_ValueError, "len(ego_entity_indices) must equal num_envs");
                return NULL;
            }
            ego_ent_items = PySequence_Fast_ITEMS(ego_ent_seq);
        }
    }

    PyObject **off_items = PySequence_Fast_ITEMS(offsets_seq);
    PyObject **mid_items = PySequence_Fast_ITEMS(map_ids_seq);
    int setup_err = 0;
    int created = 0;
    for (int i = 0; i < num_envs; i++) {
        long cur = PyLong_AsLong(off_items[i]);
        long nxt = PyLong_AsLong(off_items[i + 1]);
        long mid = PyLong_AsLong(mid_items[i]);
        long e_ent = ego_ent_items ? PyLong_AsLong(ego_ent_items[i]) : tmpl.ego_entity_idx;
        if (PyErr_Occurred() || cur < 0 || nxt < cur || nxt > max_rows) {
            if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "agent_offsets out of bounds");
            setup_err = 1;
            break;
        }
        Drive *env = (Drive *)calloc(1, sizeof(Drive));
        if (!env) { PyErr_NoMemory(); setup_err = 1; break; }
        *env = tmpl;
        env->ego_entity_idx = (int)e_ent;
        env->ini_file = tmpl.ini_file ? strdup(tmpl.ini_file) : NULL;
        env->observations = obs_arr ? (float *)((char *)PyArray_DATA(obs_arr) + (size_t)cur * (size_t)obs_stride0) : NULL;
        env->actions = (float *)((char *)PyArray_DATA(act_arr) + (size_t)cur * (size_t)act_stride0);
        env->rewards = (float *)((char *)PyArray_DATA(rew_arr) + (size_t)cur * (size_t)rew_stride0);
        env->terminals = (unsigned char *)((char *)PyArray_DATA(term_arr) + (size_t)cur * (size_t)term_stride0);
        env->truncations = (unsigned char *)((char *)PyArray_DATA(trunc_arr) + (size_t)cur * (size_t)trunc_stride0);
        env->reward_components = rc_arr ? (float *)((char *)PyArray_DATA(rc_arr) + (size_t)cur * (size_t)rc_stride0) : NULL;
        env->reward_components_raw = rc_raw_arr ? (float *)((char *)PyArray_DATA(rc_raw_arr) + (size_t)cur * (size_t)rc_raw_stride0) : NULL;
        env->map_id = (int)mid;
        env->num_agents = (int)(nxt - cur);
        char map_file[4096];
        snprintf(map_file, sizeof(map_file), "%s/%s/map_%06d.bin", data_root, split, (int)mid);
        env->map_name = strdup(map_file);
        if (env->placeholder_agents == 0 && sma && sma->assets && i < sma->count && sma->assets[i] != NULL) {
            env->map_asset = map_asset_retain(sma->assets[i]);
        }
        vec->envs[i] = env;
        created++;
    }
    free(tmpl.ini_file);
    free(split);
    free(data_root);
    Py_XDECREF(ego_ent_seq);
    Py_DECREF(offsets_seq);
    Py_DECREF(map_ids_seq);

    if (setup_err) {
        for (int i = 0; i < created; i++) {
            Drive *e = (Drive *)vec->envs[i];
            if (e->map_asset) map_asset_release(e->map_asset);
            free(e->ini_file);
            free(e->map_name);
            free(e);
        }
        free(vec->envs);
        free(vec);
        return NULL;
    }

    int is_rand_free = bbx_drive_is_rand_free(&tmpl);
    if (is_rand_free) {
        Py_BEGIN_ALLOW_THREADS
        if (num_workers > 1 && num_envs >= 4) {
            bbx_drive_parallel_for(num_envs, num_workers, bbx_vec_init_env_cb, vec->envs);
        } else {
            for (int i = 0; i < num_envs; i++) {
                init(vec->envs[i]);
            }
        }
        Py_END_ALLOW_THREADS
    } else {
        srand(seed);
        for (int i = 0; i < num_envs; i++) {
            srand(seed);
            init(vec->envs[i]);
        }
    }

    int failed_idx = -1;
    for (int i = 0; i < num_envs; i++) {
        if (!vec->envs[i]->entities) {
            failed_idx = i;
            break;
        }
    }
    if (failed_idx >= 0) {
        char err_path[4096];
        snprintf(err_path, sizeof(err_path), "%s",
                 vec->envs[failed_idx]->map_name ? vec->envs[failed_idx]->map_name : "<null>");
        for (int i = 0; i < num_envs; i++) {
            Drive *e = (Drive *)vec->envs[i];
            if (e->entities) {
                c_close(e);
            } else {
                if (e->map_asset) map_asset_release(e->map_asset);
                free(e->ini_file);
                free(e->map_name);
            }
            free(e);
        }
        free(vec->envs);
        free(vec);
        PyErr_Format(
            PyExc_ValueError,
            "Failed to load binary map '%s' (corrupted, truncated, or unsupported format)",
            err_path
        );
        return NULL;
    }

    int use_obs_stream = (obs_arr && (size_t)PyArray_NBYTES(obs_arr) >= (size_t)(32 * 1024 * 1024));
    if (init_skip_obs || init_skip_metrics || init_obs_ego_only >= 0 || use_obs_stream) {
        for (int i = 0; i < num_envs; i++) {
            Drive *e = (Drive *)vec->envs[i];
            if (init_skip_obs) e->skip_observations = 1;
            if (init_skip_metrics) e->skip_metrics = init_skip_metrics;
            if (init_obs_ego_only >= 0) e->obs_ego_only_idx = init_obs_ego_only;
            if (use_obs_stream) e->obs_stream_stores = 1;
        }
    }

    return PyLong_FromVoidPtr(vec);
}

static int my_log(PyObject *dict, Log *log) {
    assign_to_dict(dict, "n", log->n);
    assign_to_dict(dict, "score", log->score);
    assign_to_dict(dict, "offroad_rate", log->offroad_rate);
    assign_to_dict(dict, "collision_rate", log->collision_rate);
    assign_to_dict(dict, "episode_length", log->episode_length);
    assign_to_dict(dict, "episode_return", log->episode_return);
    assign_to_dict(dict, "dnf_rate", log->dnf_rate);
    assign_to_dict(dict, "completion_rate", log->completion_rate);
    assign_to_dict(dict, "lane_alignment_rate", log->lane_alignment_rate);
    assign_to_dict(dict, "lane_aligned_steps", log->lane_aligned_steps);
    assign_to_dict(dict, "lane_distance_count", log->lane_distance_count);
    assign_to_dict(dict, "speed_limit_rate", log->speed_limit_rate);
    assign_to_dict(dict, "lane_distance_avg", log->lane_distance_count > 0 ? log->lane_distance_avg / log->lane_distance_count : 0.0f);
    assign_to_dict(dict, "velocity_reward_total", log->velocity_reward_total);
    assign_to_dict(dict, "comfort_violations", log->comfort_violations);
    assign_to_dict(dict, "offroad_per_agent", log->offroad_per_agent);
    assign_to_dict(dict, "collisions_per_agent", log->collisions_per_agent);
    assign_to_dict(dict, "goals_sampled_this_episode", log->goals_sampled_this_episode);
    assign_to_dict(dict, "goals_reached_this_episode", log->goals_reached_this_episode);
    assign_to_dict(dict, "speed_at_goal", log->speed_at_goal);
    // assign_to_dict(dict, "avg_displacement_error", log->avg_displacement_error);
    return 0;
}

// ============================================================================
// OBSERVATION-ONLY ENV (for nuPlan integration)
// ============================================================================

// init_obs_env(bin_path, obs_array) -> env_handle
// Creates a lightweight Drive env that only loads roads and builds the grid.
// No stepping, no rewards — just for compute_observations().
static PyObject* init_obs_env(PyObject* self, PyObject* args) {
    const char* bin_path;
    PyObject* obs_obj;

    if (!PyArg_ParseTuple(args, "sO", &bin_path, &obs_obj)) {
        return NULL;
    }
    if (!PyObject_TypeCheck(obs_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "obs must be a NumPy array");
        return NULL;
    }
    PyArrayObject* obs_array = (PyArrayObject*)obs_obj;
    if (!PyArray_ISCONTIGUOUS(obs_array)) {
        PyErr_SetString(PyExc_ValueError, "obs array must be contiguous");
        return NULL;
    }
    if (PyArray_TYPE(obs_array) != NPY_FLOAT32) {
        PyErr_SetString(PyExc_ValueError, "obs array must have dtype float32");
        return NULL;
    }
    npy_intp required_obs = (npy_intp)(EGO_FEATURES_CLASSIC
        + PARTNER_FEATURES * MAX_OBS_PARTNERS
        + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS);
    if (PyArray_SIZE(obs_array) < required_obs) {
        PyErr_Format(
            PyExc_ValueError,
            "obs array too small: got %ld float32 elements, need at least %ld",
            (long)PyArray_SIZE(obs_array),
            (long)required_obs
        );
        return NULL;
    }

    Drive* env = (Drive*)calloc(1, sizeof(Drive));
    if (!env) {
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate Drive env");
        return NULL;
    }

    env->observations = (float*)PyArray_DATA(obs_array);
    env->map_name = strdup(bin_path);
    env->num_agents = MAX_AGENTS;
    env->max_obs_partners = MAX_OBS_PARTNERS;
    env->init_steps = 0;
    env->timestep = 0;
    env->dynamics_model = 0;  // CLASSIC
    env->include_global_state = 0;
    env->max_controlled_agents = 1;
    env->control_mode = 1;  // CONTROL_SDC_ONLY

    // Load binary via uncached MapAsset so init_obs_env gets lazy per-cell
    // PrecompRoadSeg caching (skipping eager full-grid neighbor caching) while
    // never colliding on reused temporary .bin paths.
    MapAsset* asset = _map_asset_build(env->map_name);
    if (!asset) {
        free(env->map_name);
        free(env);
        PyErr_SetString(PyExc_IOError, "Failed to load map binary");
        return NULL;
    }
    attach_map_asset_to_env(env, asset);
    set_active_agents(env);
    set_start_position(env);

    // Allocate dummy buffers that init() normally doesn't need
    if (env->active_agent_count > 0) {
        env->logs = (Log*)calloc(env->active_agent_count, sizeof(Log));
    }

    // Pre-allocate static_agent_indices large enough for compute_obs_external
    // (set_active_agents allocated for static_agent_count which may be 0)
    {
        int* new_buf = (int*)calloc(MAX_AGENTS, sizeof(int));
        // Copy existing static indices if any
        for (int i = 0; i < env->static_agent_count && i < MAX_AGENTS; i++) {
            new_buf[i] = env->static_agent_indices[i];
        }
        if (env->static_agent_indices) {
            free(env->static_agent_indices);
        }
        env->static_agent_indices = new_buf;
    }
    env->static_agent_count = 0;

    return PyLong_FromVoidPtr(env);
}

static PyObject* free_obs_env(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    if (!PyArg_ParseTuple(args, "O", &handle_obj)) {
        return NULL;
    }
    Drive* env = (Drive*)PyLong_AsVoidPtr(handle_obj);
    if (PyErr_Occurred()) {
        return NULL;
    }
    if (env) {
        c_close(env);
        free(env);
    }
    Py_RETURN_NONE;
}

// compute_obs_external(env_handle, ego_x, ego_y, heading, vx, vy, width, length,
//                      goal_x, goal_y, agents_array)
// Updates ego + agent entities, then calls compute_observations().
// agents_array: Nx8 float32 numpy [x, y, heading, vx, vy, width, length, type]
// Result goes into the obs numpy buffer passed to init_obs_env.
static PyObject* compute_obs_external(PyObject* self, PyObject* args) {
    PyObject* handle_obj;
    float ego_x, ego_y, ego_heading, ego_vx, ego_vy, ego_width, ego_length;
    float goal_x, goal_y;
    PyObject* agents_obj;

    if (!PyArg_ParseTuple(args, "OfffffffffO",
            &handle_obj,
            &ego_x, &ego_y, &ego_heading, &ego_vx, &ego_vy,
            &ego_width, &ego_length, &goal_x, &goal_y,
            &agents_obj)) {
        return NULL;
    }

    Drive* env = (Drive*)PyLong_AsVoidPtr(handle_obj);
    if (!env) {
        if (!PyErr_Occurred()) {
            PyErr_SetString(PyExc_ValueError, "Invalid env handle");
        }
        return NULL;
    }

    // Validate/normalize agent entities (tracked objects from nuPlan) before mutating env
    PyArrayObject* agents_array = NULL;
    int num_agents = 0;
    if (agents_obj != Py_None) {
        agents_array = (PyArrayObject*)PyArray_FROM_OTF(
            agents_obj,
            NPY_FLOAT32,
            NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_ALIGNED | NPY_ARRAY_FORCECAST
        );
        if (!agents_array) {
            return NULL;
        }
        if (PyArray_NDIM(agents_array) != 2 || PyArray_DIM(agents_array, 1) < 7) {
            Py_DECREF(agents_array);
            PyErr_SetString(
                PyExc_ValueError,
                "agents_array must be a 2D array with at least 7 columns"
            );
            return NULL;
        }
        num_agents = (int)PyArray_DIM(agents_array, 0);
    }

    // Subtract world mean (coordinates were centered during init)
    float cx = ego_x - env->world_mean_x;
    float cy = ego_y - env->world_mean_y;
    float gx = goal_x - env->world_mean_x;
    float gy = goal_y - env->world_mean_y;

    // Update ego entity
    if (env->active_agent_count > 0) {
        int ego_idx = env->active_agent_indices[0];
        Entity* ego = &env->entities[ego_idx];
        ego->x = cx;
        ego->y = cy;
        ego->heading = ego_heading;
        ego->heading_x = cosf(ego_heading);
        ego->heading_y = sinf(ego_heading);
        ego->vx = ego_vx;
        ego->vy = ego_vy;
        ego->width = ego_width;
        ego->length = ego_length;
        ego->goal_position_x = gx;
        ego->goal_position_y = gy;
        ego->collision_state = 0;
    }

    // Only reset and re-populate agents when an agents array is provided.
    // When agents_obj is None, keep existing agent positions from the .bin.
    if (agents_array) {
        // Reset non-ego object entities to invalid
        for (int i = 0; i < env->num_objects; i++) {
            int is_ego = 0;
            for (int a = 0; a < env->active_agent_count; a++) {
                if (env->active_agent_indices[a] == i) { is_ego = 1; break; }
            }
            if (is_ego) continue;

            Entity* e = &env->entities[i];
            if (e->type < 1 || e->type > 3) continue;
            e->x = INVALID_POSITION;
            e->y = INVALID_POSITION;
        }
    }

    // Compute observations: ego features + roads from compute_observations,
    // then overwrite partner features directly from the agents array.
    // This avoids the entity-slot limitation where the binary might not have
    // enough slots for all tracked objects (e.g. dynamically spawned pedestrians).

    // First, clear all non-ego entities so compute_observations writes zero partners
    env->static_agent_count = 0;
    env->num_actors = env->active_agent_count;

    // Run compute_observations for ego + road features (partners will be zero)
    compute_observations(env);

    // Now write partner features directly from the agents array
    if (agents_array && num_agents > 0 && env->active_agent_count > 0) {
        float* agent_data = (float*)PyArray_DATA(agents_array);
        int cols = (int)PyArray_DIM(agents_array, 1);

        // Get ego state for relative transforms
        int ego_idx = env->active_agent_indices[0];
        Entity* ego = &env->entities[ego_idx];
        float cos_h = ego->heading_x;
        float sin_h = ego->heading_y;

        // Collect candidates sorted by distance (closest first)
        struct { int idx; float dist_sq; } candidates[1024];
        int num_candidates = 0;

        for (int j = 0; j < num_agents && num_candidates < 1024; j++) {
            float* row = &agent_data[j * cols];
            float ax = row[0] - env->world_mean_x;
            float ay = row[1] - env->world_mean_y;
            float dx = ax - ego->x;
            float dy = ay - ego->y;
            float dist_sq = dx * dx + dy * dy;
            if (!(dist_sq <= 2500.0f)) continue;  // > 50m away or non-finite
            candidates[num_candidates].idx = j;
            candidates[num_candidates].dist_sq = dist_sq;
            num_candidates++;
        }

        // Sort by distance
        for (int a = 1; a < num_candidates; a++) {
            int tmp_idx = candidates[a].idx;
            float tmp_dist = candidates[a].dist_sq;
            int b = a - 1;
            while (b >= 0 && candidates[b].dist_sq > tmp_dist) {
                candidates[b + 1] = candidates[b];
                b--;
            }
            candidates[b + 1].idx = tmp_idx;
            candidates[b + 1].dist_sq = tmp_dist;
        }

        // Write closest partners into observation buffer
        int ego_dim = (env->dynamics_model == JERK || env->emit_jerk_ego_obs) ? EGO_FEATURES_JERK : EGO_FEATURES_CLASSIC;
        int limit = (num_candidates < env->max_obs_partners) ? num_candidates : env->max_obs_partners;
        float* obs = env->observations;

        for (int c = 0; c < limit; c++) {
            float* row = &agent_data[candidates[c].idx * cols];
            float ax = row[0] - env->world_mean_x;
            float ay = row[1] - env->world_mean_y;
            float a_heading = row[2];
            float a_vx = row[3];
            float a_vy = row[4];
            float a_width = row[5];
            float a_length = row[6];

            float a_type = (cols >= 8) ? row[7] : 1.0f;  // default: vehicle

            float dx = ax - ego->x;
            float dy = ay - ego->y;
            float rel_x = dx * cos_h + dy * sin_h;
            float rel_y = -dx * sin_h + dy * cos_h;

            float a_hx = cosf(a_heading);
            float a_hy = sinf(a_heading);
            float rel_hx = a_hx * cos_h + a_hy * sin_h;
            float rel_hy = a_hy * cos_h - a_hx * sin_h;

            float speed = sqrtf(a_vx * a_vx + a_vy * a_vy);
            float v_dot_h = a_vx * a_hx + a_vy * a_hy;
            float signed_speed = (v_dot_h >= 0) ? speed : -speed;

            int obs_idx = ego_dim + c * PARTNER_FEATURES;
            obs[obs_idx + 0] = rel_x * 0.02f;
            obs[obs_idx + 1] = rel_y * 0.02f;
            obs[obs_idx + 2] = a_width / MAX_VEH_WIDTH;
            obs[obs_idx + 3] = a_length / MAX_VEH_LEN;
            obs[obs_idx + 4] = rel_hx;
            obs[obs_idx + 5] = rel_hy;
            obs[obs_idx + 6] = signed_speed / MAX_SPEED;
            obs[obs_idx + 7] = a_type;
        }
    }

    Py_XDECREF(agents_array);
    Py_RETURN_NONE;
}


// ============================================================================
// SNAPSHOT BINDINGS
// ============================================================================

// Create snapshots for all environments in a VecEnv
// Args: (vec_handle[, save_obs=1])
// Returns a list of snapshot handles (integers)
static PyObject* vec_create_snapshot(PyObject* self, PyObject* args) {
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs < 1 || nargs > 2) {
        PyErr_SetString(PyExc_TypeError, "vec_create_snapshot requires (vec_handle[, save_obs])");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) {
        return NULL;
    }
    int save_obs = 1;
    if (nargs == 2) {
        save_obs = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
        if (PyErr_Occurred()) return NULL;
    }

    PyObject* snapshot_list = PyList_New(vec->num_envs);
    if (!snapshot_list) {
        return NULL;
    }

    for (int i = 0; i < vec->num_envs; i++) {
        bbx_ensure_idm_routes(vec->envs[i]);
        DriveSnapshot* snapshot = create_snapshot_ex(vec->envs[i], save_obs);
        if (!snapshot) {
            // Clean up already created snapshots
            for (int j = 0; j < i; j++) {
                PyObject* handle = PyList_GetItem(snapshot_list, j);
                DriveSnapshot* prev_snap = (DriveSnapshot*)PyLong_AsVoidPtr(handle);
                free_snapshot(prev_snap);
            }
            Py_DECREF(snapshot_list);
            PyErr_SetString(PyExc_MemoryError, "Failed to create snapshot");
            return NULL;
        }
        PyObject* handle = PyLong_FromVoidPtr(snapshot);
        PyList_SetItem(snapshot_list, i, handle);  // steals reference
    }

    return snapshot_list;
}

// Restore snapshots for all environments in a VecEnv
// Takes the vec handle and a list of snapshot handles
static PyObject* vec_restore_snapshot(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_restore_snapshot requires 2 arguments: vec_handle, snapshot_list");
        return NULL;
    }

    VecEnv* vec = unpack_vecenv(args);
    if (!vec) {
        return NULL;
    }

    PyObject* snapshot_list = PyTuple_GetItem(args, 1);
    if (!PyList_Check(snapshot_list)) {
        PyErr_SetString(PyExc_TypeError, "Second argument must be a list of snapshot handles");
        return NULL;
    }

    Py_ssize_t list_size = PyList_Size(snapshot_list);
    if (list_size != vec->num_envs) {
        PyErr_SetString(PyExc_ValueError, "Snapshot list size must match number of environments");
        return NULL;
    }

    for (int i = 0; i < vec->num_envs; i++) {
        PyObject* handle = PyList_GetItem(snapshot_list, i);
        if (!PyLong_Check(handle)) {
            PyErr_SetString(PyExc_TypeError, "Snapshot handles must be integers");
            return NULL;
        }
        DriveSnapshot* snapshot = (DriveSnapshot*)PyLong_AsVoidPtr(handle);
        if (!snapshot) {
            PyErr_SetString(PyExc_ValueError, "Invalid snapshot handle");
            return NULL;
        }
        restore_snapshot(vec->envs[i], snapshot);
    }

    Py_RETURN_NONE;
}

// Restore a single snapshot into all environments in a VecEnv
// Takes the vec handle and a single snapshot handle
static PyObject* vec_restore_snapshot_broadcast(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_restore_snapshot_broadcast requires 2 arguments: vec_handle, snapshot_handle");
        return NULL;
    }

    VecEnv* vec = unpack_vecenv(args);
    if (!vec) {
        return NULL;
    }

    PyObject* handle = PyTuple_GetItem(args, 1);
    if (!PyLong_Check(handle)) {
        PyErr_SetString(PyExc_TypeError, "Snapshot handle must be an integer");
        return NULL;
    }
    DriveSnapshot* snapshot = (DriveSnapshot*)PyLong_AsVoidPtr(handle);
    if (!snapshot) {
        PyErr_SetString(PyExc_ValueError, "Invalid snapshot handle");
        return NULL;
    }

    for (int i = 0; i < vec->num_envs; i++) {
        restore_snapshot(vec->envs[i], snapshot);
    }

    Py_RETURN_NONE;
}

static void bbx_init_cloned_drive(Drive* env, Drive* src, DriveSnapshot* snapshot, int restore_obs) {
    env->action_type = src->action_type;
    env->reward_vehicle_collision = src->reward_vehicle_collision;
    env->reward_offroad_collision = src->reward_offroad_collision;
    env->reward_speed_limit = src->reward_speed_limit;
    env->reward_lane_alignment = src->reward_lane_alignment;
    env->reward_lane_distance = src->reward_lane_distance;
    env->reward_velocity = src->reward_velocity;
    env->reward_comfort = src->reward_comfort;
    env->reward_l_align = src->reward_l_align;
    env->reward_l_align_vel = src->reward_l_align_vel;
    env->reward_l_center = src->reward_l_center;
    env->reward_l_center_bias = src->reward_l_center_bias;
    env->reward_reverse = src->reward_reverse;
    env->reward_jerk_legacy = src->reward_jerk_legacy;
    env->reward_conditioning = src->reward_conditioning;
    env->reward_components = NULL;
    env->reward_components_raw = NULL;
    env->creward_deterministic = src->creward_deterministic;
    env->emit_jerk_ego_obs = src->emit_jerk_ego_obs;
    env->ego_entity_idx = src->ego_entity_idx;
    env->creward_traffic_count = src->creward_traffic_count;
    for (int j = 0; j < CREWARD_FEATURES; j++) {
        env->creward_ego[j] = src->creward_ego[j];
    }
    for (int p = 0; p < MAX_TRAFFIC_PROFILES; p++) {
        for (int j = 0; j < CREWARD_FEATURES; j++) {
            env->creward_traffic[p][j] = src->creward_traffic[p][j];
        }
    }
    env->reward_timestep = src->reward_timestep;
    env->reward_goal = src->reward_goal;
    env->reward_goal_post_respawn = src->reward_goal_post_respawn;
    env->goal_radius = src->goal_radius;
    env->goal_speed = src->goal_speed;
    env->dt = src->dt;
    env->episode_length = src->episode_length;
    env->termination_mode = src->termination_mode;
    env->goal_behavior = src->goal_behavior;
    env->goal_target_distance = src->goal_target_distance;
    env->goal_lane_change_prob = src->goal_lane_change_prob;
    env->collision_behavior = src->collision_behavior;
    env->offroad_behavior = src->offroad_behavior;
    env->init_mode = src->init_mode;
    env->control_mode = src->control_mode;
    env->use_goal_generation = src->use_goal_generation;
    env->scenario_length = src->scenario_length;
    env->control_non_vehicles = src->control_non_vehicles;
    env->max_controlled_agents = src->max_controlled_agents;
    env->idm_others = src->idm_others;
    env->human_agent_idx = src->human_agent_idx;
    env->placeholder_agents = src->placeholder_agents;
    env->max_obs_partners = src->max_obs_partners;
    env->num_agents = src->num_agents;
    env->init_steps = src->init_steps;
    env->timestep = src->init_steps;
    env->collision_shrink = src->collision_shrink;
    env->dynamics_model = src->dynamics_model;
    env->include_global_state = src->include_global_state;
    env->map_id = src->map_id;
    env->idm_min_gap = src->idm_min_gap;
    env->idm_headway_time = src->idm_headway_time;
    env->idm_accel_max = src->idm_accel_max;
    env->idm_decel_max = src->idm_decel_max;

    if (src->map_name) {
        env->map_name = strdup(src->map_name);
    }
    if (src->ini_file) {
        env->ini_file = strdup(src->ini_file);
    }

    if (!init_clone_from_env(env, src)) {
        if (env->active_agent_indices) {
            free(env->active_agent_indices);
            env->active_agent_indices = NULL;
        }
        if (env->static_agent_indices) {
            free(env->static_agent_indices);
            env->static_agent_indices = NULL;
        }
        if (env->expert_static_agent_indices) {
            free(env->expert_static_agent_indices);
            env->expert_static_agent_indices = NULL;
        }
        if (env->logs) {
            free(env->logs);
            env->logs = NULL;
        }
    }

    env->active_agent_count = src->active_agent_count;
    env->static_agent_count = src->static_agent_count;
    env->expert_static_agent_count = src->expert_static_agent_count;
    env->logs_capacity = src->logs_capacity;

    if (env->active_agent_count > 0) {
        env->active_agent_indices = (int*)malloc((size_t)env->active_agent_count * sizeof(int));
        memcpy(env->active_agent_indices, src->active_agent_indices, (size_t)env->active_agent_count * sizeof(int));
    }
    if (env->static_agent_count > 0) {
        env->static_agent_indices = (int*)malloc((size_t)env->static_agent_count * sizeof(int));
        memcpy(env->static_agent_indices, src->static_agent_indices, (size_t)env->static_agent_count * sizeof(int));
    }
    if (env->expert_static_agent_count > 0) {
        env->expert_static_agent_indices = (int*)malloc((size_t)env->expert_static_agent_count * sizeof(int));
        memcpy(env->expert_static_agent_indices, src->expert_static_agent_indices, (size_t)env->expert_static_agent_count * sizeof(int));
    }
    if (env->active_agent_count > 0) {
        env->logs = (Log*)calloc((size_t)env->active_agent_count, sizeof(Log));
        if (src->logs) {
            memcpy(env->logs, src->logs, (size_t)env->active_agent_count * sizeof(Log));
        }
    }

    env->num_actors = env->active_agent_count + env->static_agent_count;
    restore_snapshot_ex(env, snapshot, restore_obs);
}

// Clone a single environment into a VecEnv batch
// Args: src_vec_handle, observations, actions, rewards, terminals, truncations,
//       collision_rewards, offroad_rewards, goal_rewards, goal_distances, jerk_rewards,
//       lane_distances, lane_alignments, num_envs, agents_per_env
static PyObject* vec_clone_from_env(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 15) {
        PyErr_SetString(PyExc_TypeError, "vec_clone_from_env requires 15 arguments");
        return NULL;
    }

    VecEnv* src_vec = unpack_vecenv(args);
    if (!src_vec) {
        return NULL;
    }
    if (src_vec->num_envs != 1 || src_vec->envs[0] == NULL) {
        PyErr_SetString(PyExc_ValueError, "vec_clone_from_env requires a single-env VecEnv");
        return NULL;
    }
    bbx_ensure_idm_routes(src_vec->envs[0]);

    PyObject* obs_obj = PyTuple_GetItem(args, 1);
    if (!PyObject_TypeCheck(obs_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Observations must be a NumPy array");
        return NULL;
    }
    PyArrayObject* observations = (PyArrayObject*)obs_obj;
    if (!PyArray_ISCONTIGUOUS(observations)) {
        PyErr_SetString(PyExc_ValueError, "Observations must be contiguous");
        return NULL;
    }
    if (PyArray_NDIM(observations) < 2) {
        PyErr_SetString(PyExc_ValueError, "Observations must be at least 2D");
        return NULL;
    }

    PyObject* act_obj = PyTuple_GetItem(args, 2);
    if (!PyObject_TypeCheck(act_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Actions must be a NumPy array");
        return NULL;
    }
    PyArrayObject* actions = (PyArrayObject*)act_obj;
    if (!PyArray_ISCONTIGUOUS(actions)) {
        PyErr_SetString(PyExc_ValueError, "Actions must be contiguous");
        return NULL;
    }
    if (PyArray_ITEMSIZE(actions) == sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "Action tensor passed as float64 (pass np.float32 buffer)");
        return NULL;
    }

    PyObject* rew_obj = PyTuple_GetItem(args, 3);
    if (!PyObject_TypeCheck(rew_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Rewards must be a NumPy array");
        return NULL;
    }
    PyArrayObject* rewards = (PyArrayObject*)rew_obj;
    if (!PyArray_ISCONTIGUOUS(rewards)) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be contiguous");
        return NULL;
    }
    if (PyArray_NDIM(rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be 1D");
        return NULL;
    }

    PyObject* term_obj = PyTuple_GetItem(args, 4);
    if (!PyObject_TypeCheck(term_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Terminals must be a NumPy array");
        return NULL;
    }
    PyArrayObject* terminals = (PyArrayObject*)term_obj;
    if (!PyArray_ISCONTIGUOUS(terminals)) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be contiguous");
        return NULL;
    }
    if (PyArray_NDIM(terminals) != 1) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be 1D");
        return NULL;
    }

    PyObject* trunc_obj = PyTuple_GetItem(args, 5);
    if (!PyObject_TypeCheck(trunc_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Truncations must be a NumPy array");
        return NULL;
    }
    PyArrayObject* truncations = (PyArrayObject*)trunc_obj;
    if (!PyArray_ISCONTIGUOUS(truncations)) {
        PyErr_SetString(PyExc_ValueError, "Truncations must be contiguous");
        return NULL;
    }
    if (PyArray_NDIM(truncations) != 1) {
        PyErr_SetString(PyExc_ValueError, "Truncations must be 1D");
        return NULL;
    }

    // Decomposed rewards arrays
    PyObject* coll_rew_obj = PyTuple_GetItem(args, 6);
    if (!PyObject_TypeCheck(coll_rew_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "collision_rewards must be a NumPy array");
        return NULL;
    }
    PyArrayObject* collision_rewards = (PyArrayObject*)coll_rew_obj;
    if (!PyArray_ISCONTIGUOUS(collision_rewards) || PyArray_NDIM(collision_rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "collision_rewards must be contiguous 1D");
        return NULL;
    }

    PyObject* offr_rew_obj = PyTuple_GetItem(args, 7);
    if (!PyObject_TypeCheck(offr_rew_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "offroad_rewards must be a NumPy array");
        return NULL;
    }
    PyArrayObject* offroad_rewards = (PyArrayObject*)offr_rew_obj;
    if (!PyArray_ISCONTIGUOUS(offroad_rewards) || PyArray_NDIM(offroad_rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "offroad_rewards must be contiguous 1D");
        return NULL;
    }

    PyObject* goal_rew_obj = PyTuple_GetItem(args, 8);
    if (!PyObject_TypeCheck(goal_rew_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "goal_rewards must be a NumPy array");
        return NULL;
    }
    PyArrayObject* goal_rewards = (PyArrayObject*)goal_rew_obj;
    if (!PyArray_ISCONTIGUOUS(goal_rewards) || PyArray_NDIM(goal_rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "goal_rewards must be contiguous 1D");
        return NULL;
    }

    PyObject* goal_dist_obj = PyTuple_GetItem(args, 9);
    if (!PyObject_TypeCheck(goal_dist_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "goal_distances must be a NumPy array");
        return NULL;
    }
    PyArrayObject* goal_distances = (PyArrayObject*)goal_dist_obj;
    if (!PyArray_ISCONTIGUOUS(goal_distances) || PyArray_NDIM(goal_distances) != 1) {
        PyErr_SetString(PyExc_ValueError, "goal_distances must be contiguous 1D");
        return NULL;
    }

    PyObject* jerk_rew_obj = PyTuple_GetItem(args, 10);
    if (!PyObject_TypeCheck(jerk_rew_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "jerk_rewards must be a NumPy array");
        return NULL;
    }
    PyArrayObject* jerk_rewards = (PyArrayObject*)jerk_rew_obj;
    if (!PyArray_ISCONTIGUOUS(jerk_rewards) || PyArray_NDIM(jerk_rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "jerk_rewards must be contiguous 1D");
        return NULL;
    }

    PyObject* lane_dist_obj = PyTuple_GetItem(args, 11);
    if (!PyObject_TypeCheck(lane_dist_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "lane_distances must be a NumPy array");
        return NULL;
    }
    PyArrayObject* lane_distances = (PyArrayObject*)lane_dist_obj;
    if (!PyArray_ISCONTIGUOUS(lane_distances) || PyArray_NDIM(lane_distances) != 1) {
        PyErr_SetString(PyExc_ValueError, "lane_distances must be contiguous 1D");
        return NULL;
    }

    PyObject* lane_align_obj = PyTuple_GetItem(args, 12);
    if (!PyObject_TypeCheck(lane_align_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "lane_alignments must be a NumPy array");
        return NULL;
    }
    PyArrayObject* lane_alignments = (PyArrayObject*)lane_align_obj;
    if (!PyArray_ISCONTIGUOUS(lane_alignments) || PyArray_NDIM(lane_alignments) != 1) {
        PyErr_SetString(PyExc_ValueError, "lane_alignments must be contiguous 1D");
        return NULL;
    }

    PyObject* num_envs_obj = PyTuple_GetItem(args, 13);
    if (!PyObject_TypeCheck(num_envs_obj, &PyLong_Type)) {
        PyErr_SetString(PyExc_TypeError, "num_envs must be an integer");
        return NULL;
    }
    int num_envs = (int)PyLong_AsLong(num_envs_obj);
    if (num_envs <= 0) {
        PyErr_SetString(PyExc_ValueError, "num_envs must be > 0");
        return NULL;
    }

    PyObject* agents_per_env_obj = PyTuple_GetItem(args, 14);
    if (!PyObject_TypeCheck(agents_per_env_obj, &PyLong_Type)) {
        PyErr_SetString(PyExc_TypeError, "agents_per_env must be an integer");
        return NULL;
    }
    int agents_per_env = (int)PyLong_AsLong(agents_per_env_obj);
    if (agents_per_env <= 0) {
        PyErr_SetString(PyExc_ValueError, "agents_per_env must be > 0");
        return NULL;
    }

    Drive* src = (Drive*)src_vec->envs[0];
    if (agents_per_env != src->num_agents) {
        PyErr_SetString(PyExc_ValueError, "agents_per_env must match source env num_agents");
        return NULL;
    }

    DriveSnapshot* snapshot = create_snapshot(src);
    if (!snapshot) {
        PyErr_SetString(PyExc_MemoryError, "Failed to create snapshot for cloning");
        return NULL;
    }

    VecEnv* vec = (VecEnv*)calloc(1, sizeof(VecEnv));
    if (!vec) {
        free_snapshot(snapshot);
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate vec env");
        return NULL;
    }
    vec->num_envs = num_envs;
    vec->envs = (Env**)calloc(num_envs, sizeof(Env*));
    if (!vec->envs) {
        free_snapshot(snapshot);
        free(vec);
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate vec env");
        return NULL;
    }

    char* obs_base = (char*)PyArray_DATA(observations);
    char* act_base = (char*)PyArray_DATA(actions);
    char* rew_base = (char*)PyArray_DATA(rewards);
    char* term_base = (char*)PyArray_DATA(terminals);
    char* trunc_base = (char*)PyArray_DATA(truncations);
    char* coll_rew_base = (char*)PyArray_DATA(collision_rewards);
    char* offr_rew_base = (char*)PyArray_DATA(offroad_rewards);
    char* goal_rew_base = (char*)PyArray_DATA(goal_rewards);
    char* goal_dist_base = (char*)PyArray_DATA(goal_distances);
    char* jerk_rew_base = (char*)PyArray_DATA(jerk_rewards);
    char* lane_dist_base = (char*)PyArray_DATA(lane_distances);
    char* lane_align_base = (char*)PyArray_DATA(lane_alignments);
    npy_intp obs_stride = PyArray_STRIDE(observations, 0);
    npy_intp act_stride = PyArray_STRIDE(actions, 0);
    npy_intp rew_stride = PyArray_STRIDE(rewards, 0);
    npy_intp term_stride = PyArray_STRIDE(terminals, 0);
    npy_intp trunc_stride = PyArray_STRIDE(truncations, 0);
    npy_intp coll_rew_stride = PyArray_STRIDE(collision_rewards, 0);
    npy_intp offr_rew_stride = PyArray_STRIDE(offroad_rewards, 0);
    npy_intp goal_rew_stride = PyArray_STRIDE(goal_rewards, 0);
    npy_intp goal_dist_stride = PyArray_STRIDE(goal_distances, 0);
    npy_intp jerk_rew_stride = PyArray_STRIDE(jerk_rewards, 0);
    npy_intp lane_dist_stride = PyArray_STRIDE(lane_distances, 0);
    npy_intp lane_align_stride = PyArray_STRIDE(lane_alignments, 0);

    int alloc_failed = 0;
    Py_BEGIN_ALLOW_THREADS
    for (int i = 0; i < num_envs; i++) {
        Drive* env = (Drive*)calloc(1, sizeof(Drive));
        if (!env) {
            alloc_failed = 1;
            break;
        }
        vec->envs[i] = (Env*)env;

        int agent_offset = i * agents_per_env;
        env->observations = (void*)(obs_base + agent_offset * obs_stride);
        env->actions = (void*)(act_base + agent_offset * act_stride);
        env->rewards = (void*)(rew_base + agent_offset * rew_stride);
        env->terminals = (void*)(term_base + agent_offset * term_stride);
        env->truncations = (void*)(trunc_base + agent_offset * trunc_stride);
        // Decomposed rewards for CEM
        env->collision_rewards = (void*)(coll_rew_base + agent_offset * coll_rew_stride);
        env->offroad_rewards = (void*)(offr_rew_base + agent_offset * offr_rew_stride);
        env->goal_rewards = (void*)(goal_rew_base + agent_offset * goal_rew_stride);
        env->goal_distances = (void*)(goal_dist_base + agent_offset * goal_dist_stride);
        env->jerk_rewards = (void*)(jerk_rew_base + agent_offset * jerk_rew_stride);
        env->lane_distances = (void*)(lane_dist_base + agent_offset * lane_dist_stride);
        env->lane_alignments = (void*)(lane_align_base + agent_offset * lane_align_stride);

        bbx_init_cloned_drive(env, src, snapshot, 1);
    }
    Py_END_ALLOW_THREADS

    free_snapshot(snapshot);
    if (alloc_failed) {
        for (int i = 0; i < num_envs; i++) {
            if (vec->envs[i]) {
                c_close((Drive*)vec->envs[i]);
                free(vec->envs[i]);
            }
        }
        free(vec->envs);
        free(vec);
        PyErr_SetString(PyExc_MemoryError, "Failed to allocate environment");
        return NULL;
    }
    return PyLong_FromVoidPtr(vec);
}

// Free snapshots from a list of snapshot handles
static PyObject* vec_free_snapshot(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 1) {
        PyErr_SetString(PyExc_TypeError, "vec_free_snapshot requires 1 argument: snapshot_list");
        return NULL;
    }

    PyObject* snapshot_list = PyTuple_GetItem(args, 0);
    if (!PyList_Check(snapshot_list)) {
        PyErr_SetString(PyExc_TypeError, "Argument must be a list of snapshot handles");
        return NULL;
    }

    Py_ssize_t list_size = PyList_Size(snapshot_list);
    for (Py_ssize_t i = 0; i < list_size; i++) {
        PyObject* handle = PyList_GetItem(snapshot_list, i);
        if (!PyLong_Check(handle)) {
            PyErr_SetString(PyExc_TypeError, "Snapshot handles must be integers");
            return NULL;
        }
        DriveSnapshot* snapshot = (DriveSnapshot*)PyLong_AsVoidPtr(handle);
        if (snapshot) {
            free_snapshot(snapshot);
        }
    }

    Py_RETURN_NONE;
}

// Get ego agent positions for all environments in a VecEnv
// Args: vec_handle, out_x (numpy array), out_y (numpy array)
// Returns positions of the first active agent in each environment
static PyObject* vec_get_ego_positions(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 4) {
        PyErr_SetString(PyExc_TypeError, "vec_get_ego_positions requires 4 arguments: vec_handle, out_x, out_y, ego_agent_idx");
        return NULL;
    }

    VecEnv* vec = unpack_vecenv(args);
    if (!vec) {
        return NULL;
    }

    PyObject* x_obj = PyTuple_GetItem(args, 1);
    PyObject* y_obj = PyTuple_GetItem(args, 2);
    int ego_agent_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 3));

    if (!PyObject_TypeCheck(x_obj, &PyArray_Type) || !PyObject_TypeCheck(y_obj, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "out_x and out_y must be NumPy arrays");
        return NULL;
    }

    PyArrayObject* out_x = (PyArrayObject*)x_obj;
    PyArrayObject* out_y = (PyArrayObject*)y_obj;

    if (!PyArray_ISCONTIGUOUS(out_x) || !PyArray_ISCONTIGUOUS(out_y)) {
        PyErr_SetString(PyExc_ValueError, "Output arrays must be contiguous");
        return NULL;
    }

    if (PyArray_NDIM(out_x) != 1 || PyArray_NDIM(out_y) != 1) {
        PyErr_SetString(PyExc_ValueError, "Output arrays must be 1D");
        return NULL;
    }

    npy_intp n_envs = PyArray_DIM(out_x, 0);
    if (n_envs != vec->num_envs || PyArray_DIM(out_y, 0) != vec->num_envs) {
        PyErr_SetString(PyExc_ValueError, "Output arrays must have length equal to num_envs");
        return NULL;
    }

    float* x_data = (float*)PyArray_DATA(out_x);
    float* y_data = (float*)PyArray_DATA(out_y);

    // Extract ego positions from each environment
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static)
    #endif
    for (int i = 0; i < vec->num_envs; i++) {
        Drive* env = vec->envs[i];
        if (env && ego_agent_idx < env->active_agent_count && env->active_agent_indices) {
            int ego_idx = env->active_agent_indices[ego_agent_idx];
            Entity* ego = &env->entities[ego_idx];
            // Get current position from entity state (not trajectory arrays)
            x_data[i] = ego->x;
            y_data[i] = ego->y;
        } else {
            x_data[i] = 0.0f;
            y_data[i] = 0.0f;
        }
    }

    Py_RETURN_NONE;
}

// Get per-agent logs for a specific agent index
static PyObject* vec_get_agent_log(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_get_agent_log requires 2 arguments: vec_handle, agent_idx");
        return NULL;
    }

    VecEnv* vec = unpack_vecenv(args);
    if (!vec) {
        return NULL;
    }

    PyObject* agent_idx_obj = PyTuple_GetItem(args, 1);
    if (!PyLong_Check(agent_idx_obj)) {
        PyErr_SetString(PyExc_TypeError, "agent_idx must be an integer");
        return NULL;
    }
    int agent_idx = (int)PyLong_AsLong(agent_idx_obj);

    // For now, assume single env and get logs from first env
    if (vec->num_envs < 1 || !vec->envs[0]) {
        PyErr_SetString(PyExc_ValueError, "No environments in VecEnv");
        return NULL;
    }

    Drive* env = vec->envs[0];
    if (agent_idx < 0 || agent_idx >= env->active_agent_count) {
        PyErr_SetString(PyExc_IndexError, "agent_idx out of range");
        return NULL;
    }

    PyObject* dict = PyDict_New();
    if (!dict) return NULL;

    // Get per-agent log
    Log* agent_log = &env->logs[agent_idx];

    // Also get entity info for goal reached status
    int entity_idx = env->active_agent_indices[agent_idx];
    Entity* entity = &env->entities[entity_idx];

    assign_to_dict(dict, "episode_return", agent_log->episode_return);
    assign_to_dict(dict, "episode_length", agent_log->episode_length);
    assign_to_dict(dict, "collision_rate", agent_log->collision_rate);
    assign_to_dict(dict, "offroad_rate", agent_log->offroad_rate);
    assign_to_dict(dict, "lane_alignment_rate", agent_log->lane_alignment_rate);
    assign_to_dict(dict, "lane_aligned_steps", agent_log->lane_aligned_steps);
    assign_to_dict(dict, "lane_distance_count", agent_log->lane_distance_count);
    assign_to_dict(dict, "speed_limit_rate", agent_log->speed_limit_rate);
    assign_to_dict(dict, "lane_distance_avg", agent_log->lane_distance_count > 0 ? agent_log->lane_distance_avg / agent_log->lane_distance_count : 0.0f);
    assign_to_dict(dict, "velocity_reward_total", agent_log->velocity_reward_total);
    assign_to_dict(dict, "comfort_violations", agent_log->comfort_violations);
    assign_to_dict(dict, "speed_at_goal", agent_log->speed_at_goal);
    assign_to_dict(dict, "collisions_per_agent", agent_log->collisions_per_agent);
    assign_to_dict(dict, "offroad_per_agent", agent_log->offroad_per_agent);

    // Add entity-level metrics
    assign_to_dict(dict, "goals_reached_this_episode", entity->goals_reached_this_episode);
    assign_to_dict(dict, "goals_sampled_this_episode", entity->goals_sampled_this_episode);
    float completion_rate = entity->goals_sampled_this_episode > 0 ?
        entity->goals_reached_this_episode / entity->goals_sampled_this_episode : 0.0f;
    assign_to_dict(dict, "completion_rate", completion_rate);
    assign_to_dict(dict, "stopped", (float)entity->stopped);
    assign_to_dict(dict, "removed", (float)entity->removed);

    return dict;
}

// Set movement mode for specific agents in all environments
// Args: vec_handle, agent_indices (list of int), mode (int)
static PyObject* vec_set_movement_mode(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 3) {
        PyErr_SetString(PyExc_TypeError, "vec_set_movement_mode requires 3 arguments: vec_handle, agent_indices, mode");
        return NULL;
    }

    VecEnv* vec = unpack_vecenv(args);
    if (!vec) {
        return NULL;
    }

    PyObject* indices_obj = PyTuple_GetItem(args, 1);
    if (!PyList_Check(indices_obj)) {
        PyErr_SetString(PyExc_TypeError, "agent_indices must be a list of integers");
        return NULL;
    }

    PyObject* mode_obj = PyTuple_GetItem(args, 2);
    if (!PyLong_Check(mode_obj)) {
        PyErr_SetString(PyExc_TypeError, "mode must be an integer");
        return NULL;
    }
    int mode = (int)PyLong_AsLong(mode_obj);

    Py_ssize_t num_indices = PyList_Size(indices_obj);
    int idx_stack[128];
    int* idx_buf = idx_stack;
    if (num_indices > 128) {
        idx_buf = (int*)malloc((size_t)num_indices * sizeof(int));
        if (!idx_buf) {
            PyErr_NoMemory();
            return NULL;
        }
    }
    for (Py_ssize_t j = 0; j < num_indices; j++) {
        PyObject* idx_obj = PyList_GetItem(indices_obj, j);
        if (!PyLong_Check(idx_obj)) {
            if (idx_buf != idx_stack) free(idx_buf);
            PyErr_SetString(PyExc_TypeError, "agent_indices elements must be integers");
            return NULL;
        }
        idx_buf[j] = (int)PyLong_AsLong(idx_obj);
    }

    Py_BEGIN_ALLOW_THREADS
    for (int i = 0; i < vec->num_envs; i++) {
        Drive* env = vec->envs[i];
        if (!env) continue;

        for (Py_ssize_t j = 0; j < num_indices; j++) {
            int action_idx = idx_buf[j];
            if (action_idx < 0 || action_idx >= env->active_agent_count) continue;
            int agent_idx = env->active_agent_indices[action_idx];
            int prev_mode = env->entities[agent_idx].movement_mode;
            env->entities[agent_idx].movement_mode = mode;
            // Defer IDM route rebuild until first c_step/my_get/snapshot so multi-map
            // batches build routes across parallel C threads instead of serially on main thread.
            if (mode == MOVEMENT_IDM &&
                (prev_mode != MOVEMENT_IDM || env->entities[agent_idx].route_size == 0)) {
                free_entity_routes(&env->entities[agent_idx]);
                env->routes_dirty = 1;
            }
        }
    }
    Py_END_ALLOW_THREADS

    if (idx_buf != idx_stack) free(idx_buf);
    Py_RETURN_NONE;
}

// Set IDM proposals: per-env velocity and lateral offset for a given action_idx
// Args: vec_handle, action_idx (int), velocities (numpy float32), offsets (numpy float32)
static PyObject* vec_set_idm_proposals(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 4) {
        PyErr_SetString(PyExc_TypeError, "vec_set_idm_proposals requires 4 arguments: vec_handle, action_idx, velocities, offsets");
        return NULL;
    }

    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    PyObject* idx_obj = PyTuple_GetItem(args, 1);
    if (!PyLong_Check(idx_obj)) {
        PyErr_SetString(PyExc_TypeError, "action_idx must be an integer");
        return NULL;
    }
    int action_idx = (int)PyLong_AsLong(idx_obj);

    PyObject* vel_obj = PyTuple_GetItem(args, 2);
    PyObject* off_obj = PyTuple_GetItem(args, 3);
    if (!PyArray_Check(vel_obj) || !PyArray_Check(off_obj)) {
        PyErr_SetString(PyExc_TypeError, "velocities and offsets must be NumPy float32 arrays");
        return NULL;
    }
    PyArrayObject* vel_arr = (PyArrayObject*)vel_obj;
    PyArrayObject* off_arr = (PyArrayObject*)off_obj;
    float* velocities = (float*)PyArray_DATA(vel_arr);
    float* offsets = (float*)PyArray_DATA(off_arr);

    // Optimization: when all batch clones share identical ego pose/map (standard PDM),
    // build the ego route once and copy it to all other clones instead of rebuilding N times.
    Entity* first_rebuilt = NULL;
    MapAsset* first_asset = NULL;
    for (int i = 0; i < vec->num_envs; i++) {
        Drive* env = vec->envs[i];
        if (!env) continue;
        bbx_ensure_idm_routes(env);
        if (action_idx < 0 || action_idx >= env->active_agent_count) continue;
        int agent_idx = env->active_agent_indices[action_idx];
        Entity* e = &env->entities[agent_idx];
        int prev_mode = e->movement_mode;
        e->movement_mode = MOVEMENT_IDM;
        e->idm_target_velocity = velocities[i];
        e->idm_lateral_offset = offsets[i];
        if (prev_mode != MOVEMENT_IDM || e->route_size == 0) {
            if (first_rebuilt && first_asset && env->map_asset == first_asset &&
                e->x == first_rebuilt->x && e->y == first_rebuilt->y &&
                e->heading == first_rebuilt->heading && e->removed == first_rebuilt->removed) {
                if (e->route_data != first_rebuilt->route_data) {
                    free_entity_routes(e);
                    if (first_rebuilt->route_data) {
                        e->route_data = route_data_retain(first_rebuilt->route_data);
                        e->route_x = e->route_data->x;
                        e->route_y = e->route_data->y;
                        e->route_heading = e->route_data->heading;
                        e->route_size = e->route_data->size;
                        e->route_cap = e->route_data->size;
                    }
                }
                e->route_progress = first_rebuilt->route_progress;
            } else {
                build_route_for_agent(env, agent_idx);
                if (!first_rebuilt) {
                    first_rebuilt = e;
                    first_asset = env->map_asset;
                }
            }
        }
    }

    Py_RETURN_NONE;
}

// Set IDM target velocity for given agent indices across all envs
// Args: vec_handle, agent_indices (list of int), target_velocity (float)
static PyObject* vec_set_idm_target_velocity(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 3) {
        PyErr_SetString(PyExc_TypeError, "vec_set_idm_target_velocity requires 3 arguments: vec_handle, agent_indices, target_velocity");
        return NULL;
    }

    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    PyObject* indices_list = PyTuple_GetItem(args, 1);
    if (!PyList_Check(indices_list)) {
        PyErr_SetString(PyExc_TypeError, "agent_indices must be a list");
        return NULL;
    }

    PyObject* vel_obj = PyTuple_GetItem(args, 2);
    float target_velocity = (float)PyFloat_AsDouble(vel_obj);

    Py_ssize_t num_indices = PyList_Size(indices_list);

    for (int i = 0; i < vec->num_envs; i++) {
        Drive* env = vec->envs[i];
        if (!env) continue;
        for (Py_ssize_t j = 0; j < num_indices; j++) {
            int action_idx = (int)PyLong_AsLong(PyList_GetItem(indices_list, j));
            if (action_idx < 0 || action_idx >= env->active_agent_count) continue;
            int agent_idx = env->active_agent_indices[action_idx];
            env->entities[agent_idx].idm_target_velocity = target_velocity;
        }
    }

    Py_RETURN_NONE;
}

// Set IDM parameters on all sub-envs
// Args: vec_handle, min_gap (float), headway_time (float), accel_max (float), decel_max (float)
static PyObject* vec_set_idm_params(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 5) {
        PyErr_SetString(PyExc_TypeError, "vec_set_idm_params requires 5 arguments: vec_handle, min_gap, headway_time, accel_max, decel_max");
        return NULL;
    }

    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    float min_gap = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 1));
    float headway_time = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 2));
    float accel_max = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 3));
    float decel_max = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 4));

    for (int i = 0; i < vec->num_envs; i++) {
        Drive* env = vec->envs[i];
        if (!env) continue;
        env->idm_min_gap = min_gap;
        env->idm_headway_time = headway_time;
        env->idm_accel_max = accel_max;
        env->idm_decel_max = decel_max;
    }

    Py_RETURN_NONE;
}

// Set goal positions for specific agents
// Args: vec_handle, agent_indices (list of int), goal_xs (list of float), goal_ys (list of float)
static PyObject* vec_set_goals(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 4) {
        PyErr_SetString(PyExc_TypeError, "vec_set_goals requires 4 arguments: vec_handle, agent_indices, goal_xs, goal_ys");
        return NULL;
    }

    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    PyObject* indices_list = PyTuple_GetItem(args, 1);
    PyObject* gx_list = PyTuple_GetItem(args, 2);
    PyObject* gy_list = PyTuple_GetItem(args, 3);

    if (!PyList_Check(indices_list) || !PyList_Check(gx_list) || !PyList_Check(gy_list)) {
        PyErr_SetString(PyExc_TypeError, "agent_indices, goal_xs, goal_ys must be lists");
        return NULL;
    }

    Py_ssize_t n = PyList_Size(indices_list);
    if (PyList_Size(gx_list) != n || PyList_Size(gy_list) != n) {
        PyErr_SetString(PyExc_ValueError, "All lists must have the same length");
        return NULL;
    }

    for (int i = 0; i < vec->num_envs; i++) {
        Drive* env = vec->envs[i];
        if (!env) continue;
        bbx_ensure_idm_routes(env);
        for (Py_ssize_t j = 0; j < n; j++) {
            int action_idx = (int)PyLong_AsLong(PyList_GetItem(indices_list, j));
            if (action_idx < 0 || action_idx >= env->active_agent_count) continue;
            int agent_idx = env->active_agent_indices[action_idx];
            float gx = (float)PyFloat_AsDouble(PyList_GetItem(gx_list, j));
            float gy = (float)PyFloat_AsDouble(PyList_GetItem(gy_list, j));
            env->entities[agent_idx].goal_position_x = gx;
            env->entities[agent_idx].goal_position_y = gy;
        }
    }

    Py_RETURN_NONE;
}

// Set positions and headings for specific agents
// Args: vec_handle, agent_indices (list of int), xs (list of float), ys (list of float), headings (list of float)
static PyObject* vec_set_positions(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 5) {
        PyErr_SetString(PyExc_TypeError, "vec_set_positions requires 5 arguments: vec_handle, agent_indices, xs, ys, headings");
        return NULL;
    }

    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    PyObject* indices_list = PyTuple_GetItem(args, 1);
    PyObject* x_list = PyTuple_GetItem(args, 2);
    PyObject* y_list = PyTuple_GetItem(args, 3);
    PyObject* h_list = PyTuple_GetItem(args, 4);

    if (!PyList_Check(indices_list) || !PyList_Check(x_list) || !PyList_Check(y_list) || !PyList_Check(h_list)) {
        PyErr_SetString(PyExc_TypeError, "agent_indices, xs, ys, headings must be lists");
        return NULL;
    }

    Py_ssize_t n = PyList_Size(indices_list);
    if (PyList_Size(x_list) != n || PyList_Size(y_list) != n || PyList_Size(h_list) != n) {
        PyErr_SetString(PyExc_ValueError, "All lists must have the same length");
        return NULL;
    }

    for (int i = 0; i < vec->num_envs; i++) {
        Drive* env = vec->envs[i];
        if (!env) continue;
        bbx_ensure_idm_routes(env);
        for (Py_ssize_t j = 0; j < n; j++) {
            int action_idx = (int)PyLong_AsLong(PyList_GetItem(indices_list, j));
            if (action_idx < 0 || action_idx >= env->active_agent_count) continue;
            int agent_idx = env->active_agent_indices[action_idx];
            float x = (float)PyFloat_AsDouble(PyList_GetItem(x_list, j));
            float y = (float)PyFloat_AsDouble(PyList_GetItem(y_list, j));
            float h = (float)PyFloat_AsDouble(PyList_GetItem(h_list, j));
            env->entities[agent_idx].x = x;
            env->entities[agent_idx].y = y;
            env->entities[agent_idx].heading = h;
            env->entities[agent_idx].heading_x = cosf(h);
            env->entities[agent_idx].heading_y = sinf(h);
            env->entities[agent_idx].vx = 0.0f;
            env->entities[agent_idx].vy = 0.0f;
            env->entities[agent_idx].removed = 0;
            env->entities[agent_idx].valid = 1;
        }
    }

    Py_RETURN_NONE;
}

// Get ego agent (action_idx=0) speed and heading for all envs
// Args: vec_handle, speeds_out (numpy float32), headings_out (numpy float32)
static PyObject* vec_get_ego_state(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 3) {
        PyErr_SetString(PyExc_TypeError, "vec_get_ego_state requires 3 arguments: vec_handle, speeds_out, headings_out");
        return NULL;
    }

    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    PyArrayObject* speeds_arr = (PyArrayObject*)PyTuple_GetItem(args, 1);
    PyArrayObject* headings_arr = (PyArrayObject*)PyTuple_GetItem(args, 2);
    float* speeds = (float*)PyArray_DATA(speeds_arr);
    float* headings = (float*)PyArray_DATA(headings_arr);

    for (int i = 0; i < vec->num_envs; i++) {
        Drive* env = vec->envs[i];
        if (!env) continue;
        if (env->active_agent_count <= 0) {
            speeds[i] = 0.0f;
            headings[i] = 0.0f;
            continue;
        }
        int agent_idx = env->active_agent_indices[0];
        Entity* e = &env->entities[agent_idx];
        speeds[i] = sqrtf(e->vx * e->vx + e->vy * e->vy);
        headings[i] = e->heading;
    }

    Py_RETURN_NONE;
}

// ============================================================================
// BehaviorBenchX Fast-Path Bindings (algo_exact)
// ============================================================================

// C-level PDM proposal evaluation across all N batch clones in a single call.
// Skips unused observation computation (1151 floats * num_agents per step) and
// parallelizes across clones with OpenMP when c_step is pure-deterministic.
// Args (17):
//   0: vec_handle, 1: snapshot_handle, 2: ego_action_idx,
//   3: velocities (f32[N]), 4: offsets (f32[N]), 5: other_mode (int: 0=DYNAMICS, 1=IDM),
//   6: effective_H (int), 7: target_speed_norm (float), 8: extract_trajectories (int),
//   9: out_coll (f32[N]), 10: out_offr (f32[N]), 11: out_jerk (f32[N]),
//   12: out_speed (f32[N]), 13: out_lane_dist (f32[N]), 14: out_init_gd (f32[N]),
//   15: out_final_gd (f32[N]), 16: out_trajs (f32[N, H+1, 2] or None)
static void bbx_rollout_pdm_core(
    Drive** envs,
    int n_clones,
    int N,
    DriveSnapshot* snapshot,
    int ego_action_idx,
    const float* velocities,
    const float* offsets,
    int other_mode,
    int effective_H,
    float target_speed_norm,
    int extract_trajs,
    int allow_omp,
    PackedIdmSoA* bg_idm_soa,
    PackedCollSoA* bg_coll_soa,
    float* out_coll,
    float* out_offr,
    float* out_jerk,
    float* out_speed,
    float* out_lane_dist,
    float* out_init_gd,
    float* out_final_gd,
    float* out_trajs,
    int traj_H1,
    RouteData** out_ro_route) {
    if (N <= 0 || n_clones <= 0 || !envs || !envs[0]) {
        if (out_ro_route) *out_ro_route = NULL;
        return;
    }

    // 1. Pre-build shared ego route on clone 0 and retain its immutable RouteData
    //    (zero malloc/memcpy, 100% OpenMP-safe via atomic refcounting).
    Drive* e0 = envs[0];
    restore_snapshot_ex(e0, snapshot, 0);
    RouteData* ro_route = NULL;
    int ro_route_progress = 0;
    int ego_route_rebuilt = 0;
    if (ego_action_idx >= 0 && ego_action_idx < e0->active_agent_count) {
        int ego_ent_idx = e0->active_agent_indices[ego_action_idx];
        Entity* ego0 = &e0->entities[ego_ent_idx];
        int prev_mode = ego0->movement_mode;
        ego0->movement_mode = MOVEMENT_IDM;
        ego0->idm_target_velocity = velocities[0];
        ego0->idm_lateral_offset = offsets[0];
        if (prev_mode != MOVEMENT_IDM || ego0->route_size == 0) {
            build_route_for_agent(e0, ego_ent_idx);
            ego_route_rebuilt = 1;
        }
        ro_route = route_data_retain(ego0->route_data);
        ro_route_progress = ego0->route_progress;
    }

    // OpenMP is 100% deterministic when c_step never calls rand() (goal_behavior 1/2/3/4, no creward)
    int can_omp = (allow_omp && n_clones >= N && N >= 4 && !e0->reward_conditioning &&
                   (e0->goal_behavior == GOAL_GENERATE_NEW ||
                    e0->goal_behavior == GOAL_STOP ||
                    e0->goal_behavior == GOAL_REMOVE ||
                    e0->goal_behavior == GOAL_CONTINUE));

    // Shared-background exact fast path for PDM with constant-velocity non-ego agents:
    // When other_mode == MOVEMENT_DYNAMICS (action=[0,0]) and no static agent uses IDM,
    // all non-ego & static actors follow identical trajectories across all N proposals unless
    // ego collides with them. Pre-simulate the background ONCE on e0, then step ONLY the single
    // ego agent across all N proposals (falling back to full c_step on any rare collision/reset edge case).
    int can_shared_bg = 0;
    int bg_ego_ent_idx = (ego_action_idx >= 0 && ego_action_idx < e0->active_agent_count)
                         ? e0->active_agent_indices[ego_action_idx] : -1;
    if (N >= 2 && effective_H > 0 && effective_H <= 128 &&
        other_mode == MOVEMENT_DYNAMICS &&
        e0->action_type == 1 &&
        e0->num_actors <= MAX_AGENTS &&
        bg_idm_soa != NULL && bg_coll_soa != NULL &&
        bg_ego_ent_idx >= 0 &&
        (e0->active_agent_count > 1 || e0->termination_mode != 1) &&
        !e0->reward_conditioning && !e0->idm_others &&
        e0->dynamics_model == CLASSIC &&
        e0->entities[bg_ego_ent_idx].respawn_count == 0 &&
        !(e0->termination_mode == 1 && e0->entities[bg_ego_ent_idx].stopped == 1) &&
        (e0->goal_behavior == GOAL_GENERATE_NEW ||
         e0->goal_behavior == GOAL_STOP ||
         e0->goal_behavior == GOAL_REMOVE ||
         e0->goal_behavior == GOAL_CONTINUE)) {
        can_shared_bg = 1;
        for (int s_i = 0; s_i < e0->expert_static_agent_count; s_i++) {
            int ex_idx = e0->expert_static_agent_indices[s_i];
            if (e0->entities[ex_idx].movement_mode == MOVEMENT_IDM) {
                can_shared_bg = 0;
                break;
            }
        }
    }

    unsigned char bg_is_reset[128];
    int bg_other_alive[128];
    int bg_min_other_alive_after[128];
    int bg_last_vcoll_t[MAX_AGENTS];
    unsigned char bg_offroad_checked_ok[MAX_AGENTS];
    unsigned char bg_stat_clean[MAX_AGENTS];
    unsigned char bg_was_active[MAX_AGENTS];
    unsigned char bg_is_expert_static[MAX_AGENTS];
    int any_bg_reset = 0;
    int e0_dirty = 0;
    // Save e0's pre-rollout goal_distances[ego_action_idx] before using e0 for background pass
    float e0_saved_init_gd = (e0->goal_distances && bg_ego_ent_idx >= 0) ? e0->goal_distances[ego_action_idx] : 0.0f;

    if (can_shared_bg) {
        memset(bg_is_reset, 0, (size_t)effective_H);
        memset(bg_offroad_checked_ok, 0, sizeof(bg_offroad_checked_ok));
        memset(bg_stat_clean, 0, sizeof(bg_stat_clean));
        memset(bg_was_active, 0, sizeof(bg_was_active));
        memset(bg_is_expert_static, 0, sizeof(bg_is_expert_static));
        // Prepare e0 from snapshot with non-ego active agents set to MOVEMENT_DYNAMICS (action=[0,0])
        // and ego parked at INVALID_POSITION so it never interferes with background collisions.
        e0_dirty = 1;
        int n_act = e0->num_actors;
        int act_cnt = e0->active_agent_count;
        const int* act_idx = e0->active_agent_indices;
        const int* sta_idx = e0->static_agent_indices;
        Entity* ents = e0->entities;
        for (int a = 0; a < act_cnt && a < MAX_AGENTS; a++) {
            bg_last_vcoll_t[a] = -1;
        }
        for (int a = 0; a < act_cnt; a++) {
            if (a == ego_action_idx) continue;
            ents[act_idx[a]].movement_mode = MOVEMENT_DYNAMICS;
        }
        if (e0->actions && act_cnt > 0) {
            memset(e0->actions, 0, (size_t)act_cnt * 2 * sizeof(float));
        }
        ents[bg_ego_ent_idx].x = INVALID_POSITION;
        ents[bg_ego_ent_idx].y = INVALID_POSITION;
        ents[bg_ego_ent_idx].removed = 1;

        // Precompute invariant half-dims and circumradii once across the entire horizon
        float pre_hl[MAX_AGENTS], pre_hw[MAX_AGENTS], pre_r[MAX_AGENTS];
        int n_pre = (n_act < MAX_AGENTS) ? n_act : MAX_AGENTS;
        for (int j = 0; j < n_pre; j++) {
            int idx_e = (j < act_cnt) ? act_idx[j] : sta_idx[j - act_cnt];
            if (idx_e == -1) {
                pre_hl[j] = pre_hw[j] = pre_r[j] = 0.0f;
                continue;
            }
            float hl = ents[idx_e].length * 0.5f;
            float hw = ents[idx_e].width * 0.5f;
            pre_hl[j] = hl;
            pre_hw[j] = hw;
            pre_r[j] = sqrtf(hl * hl + hw * hw);
            if (j >= act_cnt) {
                for (int si = 0; si < e0->expert_static_agent_count; si++) {
                    if (e0->expert_static_agent_indices[si] == idx_e) {
                        bg_is_expert_static[j] = 1;
                        break;
                    }
                }
            }
        }

        int need_coll = (e0->collision_behavior == STOP_AGENT || e0->collision_behavior == REMOVE_AGENT);
        int need_offr = (e0->offroad_behavior == STOP_AGENT || e0->offroad_behavior == REMOVE_AGENT);
        const int use_avx2 = bbx_drive_has_avx2();
        (void)use_avx2;
        int full_coll_step = 1;

        for (int t = 0; t < effective_H; t++) {
            e0->timestep++;
            int other_alive = 0;
            for (int a = 0; a < act_cnt; a++) {
                if (a == ego_action_idx) continue;
                int ai = act_idx[a];
                if ((ents[ai].respawn_count + ents[ai].stopped + ents[ai].removed) == 0) {
                    other_alive++;
                }
            }
            bg_other_alive[t] = other_alive;
            if (e0->termination_mode == 1 && other_alive == 0) {
                // All non-ego agents dead; whether c_reset fires depends on ego's own state -> fallback
                can_shared_bg = 0;
                break;
            }
            if (e0->timestep == e0->episode_length) {
                bg_is_reset[t] = 1;
                any_bg_reset = 1;
                memset(bg_offroad_checked_ok, 0, sizeof(bg_offroad_checked_ok));
                memset(bg_stat_clean, 0, sizeof(bg_stat_clean));
                memset(bg_was_active, 0, sizeof(bg_was_active));
                full_coll_step = 1;
                bg_idm_soa[t].count = 0;
                float* s_rc = e0->reward_components;
                float* s_rcr = e0->reward_components_raw;
                e0->reward_components = NULL;
                e0->reward_components_raw = NULL;
                e0->skip_observations = 1;
                c_reset(e0);
                e0->skip_observations = 0;
                e0->reward_components = s_rc;
                e0->reward_components_raw = s_rcr;
                for (int a = 0; a < act_cnt; a++) {
                    if (a == ego_action_idx) continue;
                    ents[act_idx[a]].movement_mode = MOVEMENT_DYNAMICS;
                }
                // Snapshot post-reset non-ego actors for exact ego reset-time metrics check
                PackedCollSoA* csoa = &bg_coll_soa[t];
                int ncoll = 0;
                for (int j = 0; j < n_pre && ncoll < MAX_AGENTS; j++) {
                    int idx_e = (j < act_cnt) ? act_idx[j] : sta_idx[j - act_cnt];
                    if (idx_e == -1 || idx_e == bg_ego_ent_idx) continue;
                    Entity* e = &ents[idx_e];
                    if (e->respawn_timestep != -1) continue;
                    csoa->x[ncoll] = e->x; csoa->y[ncoll] = e->y;
                    csoa->hl[ncoll] = pre_hl[j]; csoa->hw[ncoll] = pre_hw[j];
                    csoa->hx[ncoll] = e->heading_x; csoa->hy[ncoll] = e->heading_y;
                    csoa->r[ncoll] = pre_r[j];
                    csoa->idx[ncoll] = idx_e;
                    ncoll++;
                }
                csoa->count = ncoll;
                for (int p = 0; p < 8; p++) {
                    csoa->x[ncoll + p] = NAN; csoa->y[ncoll + p] = NAN; csoa->r[ncoll + p] = 0.0f;
                }
                ents[bg_ego_ent_idx].x = INVALID_POSITION;
                ents[bg_ego_ent_idx].y = INVALID_POSITION;
                ents[bg_ego_ent_idx].removed = 1;
                continue;
            }

            // 1. Move static expert agents
            for (int si = 0; si < e0->expert_static_agent_count; si++) {
                int expert_idx = e0->expert_static_agent_indices[si];
                if (ents[expert_idx].x == INVALID_POSITION) continue;
                move_expert(e0, e0->actions, expert_idx);
            }
            // 2. Move non-ego active agents BEFORE ego_action_idx
            for (int a = 0; a < ego_action_idx; a++) {
                int ai = act_idx[a];
                ents[ai].collision_state = 0;
                move_dynamics(e0, a, ai);
            }
            // 3. Snapshot exact actor kinematics visible to ego during move_idm (SoA, valid-only)
            PackedIdmSoA* isoa = &bg_idm_soa[t];
            int nidm = 0;
            for (int ii = 0; ii < n_pre && nidm < MAX_AGENTS; ii++) {
                int idx_e = (ii < act_cnt) ? act_idx[ii] : sta_idx[ii - act_cnt];
                if (idx_e == -1 || idx_e == bg_ego_ent_idx) continue;
                Entity* o = &ents[idx_e];
                if (o->type < VEHICLE || o->type > CYCLIST) continue;
                if (o->x == INVALID_POSITION || o->removed) continue;
                isoa->ent_idx[nidm] = idx_e;
                isoa->x[nidm] = o->x; isoa->y[nidm] = o->y;
                isoa->hl[nidm] = pre_hl[ii]; isoa->hw[nidm] = pre_hw[ii];
                isoa->c[nidm] = o->heading_x; isoa->s[nidm] = o->heading_y;
                isoa->vx[nidm] = o->vx; isoa->vy[nidm] = o->vy;
                isoa->r[nidm] = pre_r[ii];
                nidm++;
            }
            isoa->count = nidm;
            for (int p = 0; p < 8; p++) {
                isoa->x[nidm + p] = NAN; isoa->y[nidm + p] = NAN; isoa->r[nidm + p] = 0.0f;
            }

            // 4. Move non-ego active agents AFTER ego_action_idx
            for (int a = ego_action_idx + 1; a < act_cnt; a++) {
                int ai = act_idx[a];
                ents[ai].collision_state = 0;
                move_dynamics(e0, a, ai);
            }
            // 5. Snapshot exact collision actors at post-move step t+1 (SoA, excluding ego)
            //    and build compact moving-only SoA so stationary collision-free agents skip
            //    redundant stationary-vs-stationary OBB tests on t > 0 (100% bit-exact).
            PackedCollSoA* csoa = &bg_coll_soa[t];
            PackedCollSoA mov_csoa;
            int coll_act_slot[MAX_AGENTS];
            int act_coll_pos[MAX_AGENTS];
            int ncoll = 0;
            int nmov = 0;
            float mov_minx = INFINITY, mov_maxx = -INFINITY;
            float mov_miny = INFINITY, mov_maxy = -INFINITY;
            float mov_maxr = 0.0f;
            for (int a = 0; a < act_cnt && a < MAX_AGENTS; a++) act_coll_pos[a] = -1;
            for (int j = 0; j < n_pre && ncoll < MAX_AGENTS; j++) {
                int idx_e = (j < act_cnt) ? act_idx[j] : sta_idx[j - act_cnt];
                if (idx_e == -1 || idx_e == bg_ego_ent_idx) continue;
                Entity* e = &ents[idx_e];
                if (e->respawn_timestep != -1) {
                    bg_was_active[j] = 0;
                    continue;
                }
                int cslot = ncoll++;
                float ex = e->x, ey = e->y, er = pre_r[j];
                csoa->x[cslot] = ex; csoa->y[cslot] = ey;
                csoa->hl[cslot] = pre_hl[j]; csoa->hw[cslot] = pre_hw[j];
                csoa->hx[cslot] = e->heading_x; csoa->hy[cslot] = e->heading_y;
                csoa->r[cslot] = er;
                csoa->idx[cslot] = idx_e;
                if (j < act_cnt) {
                    coll_act_slot[cslot] = j;
                    act_coll_pos[j] = cslot;
                } else {
                    coll_act_slot[cslot] = -1;
                }
                if (!full_coll_step && (need_coll || need_offr)) {
                    int is_mov = (!bg_was_active[j]) ||
                                 ((j < act_cnt)
                                      ? (e->vx != 0.0f || e->vy != 0.0f || !bg_stat_clean[j])
                                      : (bg_is_expert_static[j] != 0));
                    if (is_mov && ex != INVALID_POSITION && ex > -9000.0f) {
                        int mslot = nmov++;
                        mov_csoa.x[mslot] = ex; mov_csoa.y[mslot] = ey;
                        mov_csoa.hl[mslot] = pre_hl[j]; mov_csoa.hw[mslot] = pre_hw[j];
                        mov_csoa.hx[mslot] = e->heading_x; mov_csoa.hy[mslot] = e->heading_y;
                        mov_csoa.r[mslot] = er;
                        mov_csoa.idx[mslot] = idx_e;
                        if (ex < mov_minx) mov_minx = ex;
                        if (ex > mov_maxx) mov_maxx = ex;
                        if (ey < mov_miny) mov_miny = ey;
                        if (ey > mov_maxy) mov_maxy = ey;
                        if (er > mov_maxr) mov_maxr = er;
                    }
                }
                bg_was_active[j] = 1;
            }
            csoa->count = ncoll;
            for (int p = 0; p < 8; p++) {
                csoa->x[ncoll + p] = NAN; csoa->y[ncoll + p] = NAN; csoa->r[ncoll + p] = 0.0f;
            }
            mov_csoa.count = nmov;
            for (int p = 0; p < 8; p++) {
                mov_csoa.x[nmov + p] = NAN; mov_csoa.y[nmov + p] = NAN; mov_csoa.r[nmov + p] = 0.0f;
            }

            // 6. Update non-ego stopped/removed transitions identically to c_step
            unsigned char bg_vcoll[MAX_AGENTS];
            if (act_cnt > 0 && act_cnt <= MAX_AGENTS) {
                memset(bg_vcoll, 0, (size_t)act_cnt);
            }
            if ((need_coll || need_offr) && act_cnt <= MAX_AGENTS) {
#if BBX_HAVE_X86_SIMD
                if (use_avx2 && ncoll >= 8) {
                    const int has_avx512 = bbx_drive_has_avx512();
                    for (int a = 0; a < act_cnt; a++) {
                        if (a == ego_action_idx) continue;
                        int ai = act_idx[a];
                        Entity* cur = &ents[ai];
                        if (cur->removed == 1 || cur->stopped == 1 ||
                            cur->x == INVALID_POSITION || cur->respawn_timestep != -1) {
                            continue;
                        }
                        if (bg_vcoll[a]) {
                            continue;
                        }
                        int ci = act_coll_pos[a];
                        if (ci < 0) continue;
                        float ax1 = csoa->x[ci], ay1 = csoa->y[ci], r1 = csoa->r[ci];
                        int hit_ent = -1;
                        if (!full_coll_step && bg_stat_clean[a] && cur->vx == 0.0f && cur->vy == 0.0f) {
                            if (nmov == 0) continue;
                            float rpad = r1 + mov_maxr + 1e-3f;
                            if (rpad > 15.0f) rpad = 15.0f;
                            if (ax1 < mov_minx - rpad || ax1 > mov_maxx + rpad ||
                                ay1 < mov_miny - rpad || ay1 > mov_maxy + rpad) {
                                continue;
                            }
                            if (has_avx512 && nmov >= 16) {
                                hit_ent = bbx_drive_coll_check_soa_avx512(
                                    &mov_csoa, ai, ax1, ay1, csoa->hl[ci], csoa->hw[ci],
                                    csoa->hx[ci], csoa->hy[ci], r1);
                            } else if (nmov >= 8) {
                                hit_ent = bbx_drive_coll_check_soa_avx2(
                                    &mov_csoa, ai, ax1, ay1, csoa->hl[ci], csoa->hw[ci],
                                    csoa->hx[ci], csoa->hy[ci], r1);
                            } else {
                                for (int mj = 0; mj < nmov; mj++) {
                                    if (mov_csoa.idx[mj] == ai) continue;
                                    float dx = mov_csoa.x[mj] - ax1;
                                    float dy = mov_csoa.y[mj] - ay1;
                                    float mr = r1 + mov_csoa.r[mj] + 1e-3f;
                                    float mr2 = mr * mr;
                                    if (mr2 > 225.0f) mr2 = 225.0f;
                                    if (dx * dx + dy * dy > mr2) continue;
                                    if (obb_overlap_cs(ax1, ay1, csoa->hl[ci], csoa->hw[ci], csoa->hx[ci], csoa->hy[ci],
                                                       mov_csoa.x[mj], mov_csoa.y[mj], mov_csoa.hl[mj], mov_csoa.hw[mj],
                                                       mov_csoa.hx[mj], mov_csoa.hy[mj])) {
                                        hit_ent = mov_csoa.idx[mj];
                                        break;
                                    }
                                }
                            }
                        } else {
                            hit_ent = (has_avx512 && ncoll >= 16)
                                ? bbx_drive_coll_check_soa_avx512(
                                    csoa, ai, ax1, ay1, csoa->hl[ci], csoa->hw[ci],
                                    csoa->hx[ci], csoa->hy[ci], r1)
                                : bbx_drive_coll_check_soa_avx2(
                                    csoa, ai, ax1, ay1, csoa->hl[ci], csoa->hw[ci],
                                    csoa->hx[ci], csoa->hy[ci], r1);
                        }
                        if (hit_ent != -1) {
                            bg_vcoll[a] = 1;
                            bg_last_vcoll_t[a] = t;
                        }
                    }
                } else
#endif
                {
                    for (int a = 0; a < act_cnt; a++) {
                        if (a == ego_action_idx) continue;
                        int ai = act_idx[a];
                        Entity* cur = &ents[ai];
                        if (cur->removed == 1 || cur->stopped == 1 ||
                            cur->x == INVALID_POSITION || cur->respawn_timestep != -1) {
                            continue;
                        }
                        int ci = act_coll_pos[a];
                        if (ci < 0) continue;
                        float ax1 = csoa->x[ci], ay1 = csoa->y[ci], r1 = csoa->r[ci];
                        if (!full_coll_step && bg_stat_clean[a] && cur->vx == 0.0f && cur->vy == 0.0f) {
                            if (nmov == 0) continue;
                            float rpad = r1 + mov_maxr + 1e-3f;
                            if (rpad > 15.0f) rpad = 15.0f;
                            if (ax1 < mov_minx - rpad || ax1 > mov_maxx + rpad ||
                                ay1 < mov_miny - rpad || ay1 > mov_maxy + rpad) {
                                continue;
                            }
                            for (int mj = 0; mj < nmov; mj++) {
                                if (mov_csoa.idx[mj] == ai) continue;
                                float dx = mov_csoa.x[mj] - ax1;
                                float dy = mov_csoa.y[mj] - ay1;
                                float mr = r1 + mov_csoa.r[mj] + 1e-3f;
                                float mr2 = mr * mr;
                                if (mr2 > 225.0f) mr2 = 225.0f;
                                if (dx * dx + dy * dy > mr2) continue;
                                if (obb_overlap_cs(ax1, ay1, csoa->hl[ci], csoa->hw[ci], csoa->hx[ci], csoa->hy[ci],
                                                   mov_csoa.x[mj], mov_csoa.y[mj], mov_csoa.hl[mj], mov_csoa.hw[mj],
                                                   mov_csoa.hx[mj], mov_csoa.hy[mj])) {
                                    bg_vcoll[a] = 1;
                                    bg_last_vcoll_t[a] = t;
                                    break;
                                }
                            }
                            continue;
                        }
                        for (int j = 0; j < ncoll; j++) {
                            if (j == ci) continue;
                            int j_act = coll_act_slot[j];
                            if (j_act >= 0 && j_act < a) {
                                Entity* je = &ents[act_idx[j_act]];
                                if (je->removed == 0 && je->stopped == 0 && je->x != INVALID_POSITION) {
                                    continue;
                                }
                            }
                            float dx = csoa->x[j] - ax1;
                            float dy = csoa->y[j] - ay1;
                            float mr = r1 + csoa->r[j] + 1e-3f;
                            float mr2 = mr * mr;
                            if (mr2 > 225.0f) mr2 = 225.0f;
                            if (dx * dx + dy * dy > mr2) continue;
                            if (obb_overlap_cs(ax1, ay1, csoa->hl[ci], csoa->hw[ci], csoa->hx[ci], csoa->hy[ci],
                                               csoa->x[j], csoa->y[j], csoa->hl[j], csoa->hw[j], csoa->hx[j], csoa->hy[j])) {
                                bg_vcoll[a] = 1;
                                bg_last_vcoll_t[a] = t;
                                if (j_act >= 0) {
                                    bg_vcoll[j_act] = 1;
                                    bg_last_vcoll_t[j_act] = t;
                                }
                            }
                        }
                    }
                }
            }
            full_coll_step = 0;
            for (int a = 0; a < act_cnt; a++) {
                if (a == ego_action_idx) continue;
                int ai = act_idx[a];
                Entity* cur = &ents[ai];
                cur->collision_state = 0;
                if (cur->removed == 1 || cur->stopped == 1) {
                    if (act_cnt <= MAX_AGENTS) bg_stat_clean[a] = 0;
                    continue;
                }
                int collided = 0;
                if (need_coll || need_offr) {
                    int hit_v = (act_cnt <= MAX_AGENTS)
                        ? (int)bg_vcoll[a]
                        : (collision_check_soa(csoa, e0, ai) != -1);
                    if (hit_v) {
                        collided = VEHICLE_COLLISION;
                    } else if (need_offr) {
                        // Stationary constant-velocity agents never move between steps:
                        // once offroad-clear on static road edges, skip redundant checks.
                        if (act_cnt <= MAX_AGENTS && cur->vx == 0.0f && cur->vy == 0.0f) {
                            if (!bg_offroad_checked_ok[a]) {
                                if (check_offroad_only_fast(e0, ai)) {
                                    collided = OFFROAD;
                                } else {
                                    bg_offroad_checked_ok[a] = 1;
                                }
                            }
                        } else {
                            if (act_cnt <= MAX_AGENTS) bg_offroad_checked_ok[a] = 0;
                            if (check_offroad_only_fast(e0, ai)) {
                                collided = OFFROAD;
                            }
                        }
                    }
                }
                if (act_cnt <= MAX_AGENTS) {
                    bg_stat_clean[a] = (collided == 0 && cur->x != INVALID_POSITION &&
                                        cur->respawn_timestep == -1 &&
                                        cur->vx == 0.0f && cur->vy == 0.0f) ? 1 : 0;
                }
                cur->collision_state = collided;
                if (collided == VEHICLE_COLLISION) {
                    if (e0->collision_behavior == STOP_AGENT && !cur->stopped) cur->stopped = 1;
                    else if (e0->collision_behavior == REMOVE_AGENT && !cur->removed) cur->removed = 1;
                } else if (collided == OFFROAD) {
                    if (e0->offroad_behavior == STOP_AGENT && !cur->stopped) cur->stopped = 1;
                    else if (e0->offroad_behavior == REMOVE_AGENT && !cur->removed) cur->removed = 1;
                }
                if ((e0->goal_behavior == GOAL_REMOVE || e0->goal_behavior == GOAL_STOP) &&
                    !cur->current_goal_reached) {
                    float dist_g = relative_distance_2d(cur->x, cur->y, cur->goal_position_x, cur->goal_position_y);
                    if (dist_g < e0->goal_radius) {
                        float spd = sqrtf(cur->vx * cur->vx + cur->vy * cur->vy);
                        if (spd <= e0->goal_speed) {
                            if (e0->goal_behavior == GOAL_REMOVE) {
                                if (cur->removed != 1) cur->removed = 1;
                            } else {
                                if (cur->stopped != 1) cur->stopped = 1;
                            }
                        }
                    }
                }
            }
            for (int a = 0; a < act_cnt; a++) {
                if (a == ego_action_idx) continue;
                int ai = act_idx[a];
                if (ents[ai].stopped == 1) {
                    ents[ai].vx = ents[ai].vy = 0.0f;
                } else if (ents[ai].removed == 1) {
                    ents[ai].x = ents[ai].y = -10000.0f;
                }
            }
        }
        if (can_shared_bg) {
            int running_min = INT_MAX;
            for (int t = effective_H - 1; t >= 0; t--) {
                bg_min_other_alive_after[t] = running_min;
                if (bg_other_alive[t] < running_min) running_min = bg_other_alive[t];
            }
        }
    }

    StepLeadCache lead_cache[128];
    int use_lead_cache = (can_shared_bg && !can_omp && effective_H <= 128 && ro_route != NULL);
    if (use_lead_cache) {
        for (int t = 0; t < effective_H; t++) {
            lead_cache[t].count = 0;
        }
    }

    int idx;
    #pragma omp parallel for schedule(static) if(can_omp)
    for (idx = 0; idx < N; idx++) {
        Drive* env = (n_clones == 1) ? envs[0] : envs[idx];
        if (!env) continue;

        int ego_ent_idx = (ego_action_idx >= 0 && ego_action_idx < env->active_agent_count)
                          ? env->active_agent_indices[ego_action_idx] : -1;
        if (out_init_gd) {
            float init_gd_val = ((idx == 0 || n_clones == 1) && e0_dirty)
                ? e0_saved_init_gd
                : ((env->goal_distances && ego_ent_idx >= 0) ? env->goal_distances[ego_action_idx] : 0.0f);
            out_init_gd[idx] = init_gd_val;
        }

        if (can_shared_bg && ego_ent_idx >= 0) {
            // Fast 1-agent ego rollout against precomputed shared background
            Entity* ego = &env->entities[ego_ent_idx];
            const EntitySnapshot* es = &snapshot->entity_snapshots[ego_ent_idx];
            env->timestep = snapshot->timestep;
            ego->x = es->x; ego->y = es->y; ego->z = es->z;
            ego->vx = es->vx; ego->vy = es->vy; ego->vz = es->vz;
            ego->heading = es->heading; ego->heading_x = es->heading_x; ego->heading_y = es->heading_y;
            ego->collision_state = es->collision_state;
            ego->valid = es->valid;
            ego->respawn_timestep = es->respawn_timestep;
            ego->respawn_count = es->respawn_count;
            ego->collided_before_goal = es->collided_before_goal;
            ego->goals_reached_this_episode = es->goals_reached_this_episode;
            ego->goals_sampled_this_episode = es->goals_sampled_this_episode;
            ego->current_goal_reached = es->current_goal_reached;
            ego->stopped = es->stopped;
            ego->removed = es->removed;
            ego->a_long = es->a_long; ego->a_lat = es->a_lat;
            ego->jerk_long = es->jerk_long; ego->jerk_lat = es->jerk_lat;
            ego->steering_angle = es->steering_angle;
            ego->goal_position_x = es->goal_position_x;
            ego->goal_position_y = es->goal_position_y;
            ego->current_lane_idx = es->current_lane_idx;
            memcpy(ego->metrics_array, es->metrics_array, 5 * sizeof(float));

            ego->movement_mode = MOVEMENT_IDM;
            ego->idm_target_velocity = velocities[idx];
            ego->idm_lateral_offset = offsets[idx];
            if (ro_route != NULL) {
                if (ego->route_data != ro_route) {
                    free_entity_routes(ego);
                    ego->route_data = route_data_retain(ro_route);
                    ego->route_x = ro_route->x;
                    ego->route_y = ro_route->y;
                    ego->route_heading = ro_route->heading;
                    ego->route_size = ro_route->size;
                    ego->route_cap = ro_route->size;
                }
                ego->route_progress = ro_route_progress;
            } else if (ego_route_rebuilt) {
                free_entity_routes(ego);
                ego->route_progress = 0;
            }

            if (out_trajs) {
                float* tr = out_trajs + (size_t)idx * traj_H1 * 2;
                tr[0] = ego->x;
                tr[1] = ego->y;
            }

            float tot_coll = 0.0f, tot_offr = 0.0f, tot_jerk = 0.0f;
            float tot_speed = 0.0f, tot_lane_dist = 0.0f, final_gd = 0.0f;
            int done_flag = 0;
            int need_fallback = 0;

            for (int t = 0; t < effective_H; t++) {
                int prev_done = done_flag;
                if (bg_is_reset[t]) {
                    env->timestep = env->init_steps;
                    int step = env->init_steps;
                    if (step >= ego->array_size) step = ego->array_size - 1;
                    if (step < 0) step = 0;
                    ego->x = ego->traj_x[step];
                    ego->y = ego->traj_y[step];
                    ego->z = ego->traj_z[step];
                    ego->valid = ego->traj_valid[env->init_steps];
                    if (!ego->valid || ego->x == INVALID_POSITION || ego->y == INVALID_POSITION) {
                        ego->x = INVALID_POSITION; ego->y = INVALID_POSITION;
                        ego->valid = 0; ego->vx = 0; ego->vy = 0; ego->vz = 0;
                        ego->removed = 1; ego->collided_before_goal = 0;
                    } else {
                        ego->vx = ego->traj_vx[env->init_steps];
                        ego->vy = ego->traj_vy[env->init_steps];
                        ego->vz = ego->traj_vz[env->init_steps];
                        ego->heading = ego->traj_heading[env->init_steps];
                        ego->heading_x = cosf(ego->heading);
                        ego->heading_y = sinf(ego->heading);
                        ego->collision_state = 0;
                        ego->collided_with_index = -1;
                        ego->respawn_timestep = -1;
                        ego->stopped = 0;
                        ego->removed = 0;
                        ego->respawn_count = 0;
                        ego->collided_before_goal = 0;
                        ego->current_goal_reached = 0;
                        ego->a_long = ego->a_lat = ego->jerk_long = ego->jerk_lat = ego->steering_angle = 0.0f;
                        ego->goal_position_x = ego->init_goal_x;
                        ego->goal_position_y = ego->init_goal_y;
                        ego->goals_reached_this_episode = 0.0f;
                        ego->goals_sampled_this_episode = 1.0f;
                        ego->route_progress = 0;
                        compute_agent_metrics_ex(env, ego_ent_idx, ego_action_idx, &bg_coll_soa[t]);
                        if (ego->collision_state == VEHICLE_COLLISION ||
                            (ego->stopped == 1 && env->termination_mode == 1 && (t + 1 < effective_H))) {
                            need_fallback = 1;
                            break;
                        }
                    }
                    if (env->goal_distances) env->goal_distances[ego_action_idx] = 0.0f;
                    if (!prev_done) {
                        final_gd = 0.0f;
                        float speed_mag = sqrtf(ego->vx * ego->vx + ego->vy * ego->vy);
                        float v_dot = ego->vx * ego->heading_x + ego->vy * ego->heading_y;
                        if (copysignf(speed_mag, v_dot) / MAX_SPEED > target_speed_norm) {
                            tot_speed += -1.0f;
                        }
                    }
                    if (out_trajs) {
                        float* tr = out_trajs + (size_t)idx * traj_H1 * 2;
                        if (done_flag) {
                            tr[(t + 1) * 2] = tr[t * 2];
                            tr[(t + 1) * 2 + 1] = tr[t * 2 + 1];
                        } else {
                            tr[(t + 1) * 2] = ego->x;
                            tr[(t + 1) * 2 + 1] = ego->y;
                        }
                    }
                    continue;
                }

                env->timestep++;
                unsigned char term_ego = 0;
                unsigned char trunc_ego = (env->timestep == (env->episode_length - 1)) ? 1 : 0;
                float c_rew = 0.0f, o_rew = 0.0f, g_dist = 0.0f, j_rew = 0.0f, l_dist = 0.0f;

                ego->collision_state = 0;
                float prev_vx = ego->vx, prev_vy = ego->vy;
                move_idm_ex_cached(env, ego_ent_idx, &bg_idm_soa[t], use_lead_cache ? &lead_cache[t] : NULL);

                // Classic acceleration / jerk
                float delta_vx = ego->vx - prev_vx;
                float delta_vy = ego->vy - prev_vy;
                float hx = ego->heading_x, hy = ego->heading_y;
                float prev_al = ego->a_long, prev_alat = ego->a_lat;
                float new_al = (delta_vx * hx + delta_vy * hy) / env->dt;
                float new_alat = (-delta_vx * hy + delta_vy * hx) / env->dt;
                ego->jerk_long = (new_al - prev_al) / env->dt;
                ego->jerk_lat = (new_alat - prev_alat) / env->dt;
                ego->a_long = new_al;
                ego->a_lat = new_alat;
                if (env->reward_jerk_legacy != 0.0f) {
                    j_rew = env->reward_jerk_legacy * sqrtf(delta_vx * delta_vx + delta_vy * delta_vy) / env->dt;
                }

                if (ego->removed == 1 || ego->stopped == 1) {
                    if (ego->stopped == 1 && env->termination_mode == 1 && (t + 1 < effective_H)) {
                        need_fallback = 1;
                        break;
                    }
                    term_ego = 1;
                } else {
                    compute_agent_metrics_ex(env, ego_ent_idx, ego_action_idx, &bg_coll_soa[t]);
                    int cstate = ego->collision_state;
                    if (cstate == VEHICLE_COLLISION) {
                        int need_fb = 0;
                        if (env->collision_behavior == 0) {
                            need_fb = 1;
                        } else if (env->termination_mode == 1 && (t + 1 < effective_H)) {
                            if (env->collision_behavior == REMOVE_AGENT && !any_bg_reset &&
                                env->active_agent_count <= MAX_AGENTS) {
                                const PackedCollSoA* csoa_t = &bg_coll_soa[t];
                                int nc_t = csoa_t->count;
                                float ex1 = ego->x, ey1 = ego->y;
                                float hl1 = ego->length * 0.5f, hw1 = ego->width * 0.5f;
                                float c1 = ego->heading_x, s1 = ego->heading_y;
                                float r1 = sqrtf(hl1 * hl1 + hw1 * hw1);
                                int n_hit_active = 0;
                                int hit_coll_later = 0;
                                for (int cj = 0; cj < nc_t; cj++) {
                                    float dx = csoa_t->x[cj] - ex1;
                                    float dy = csoa_t->y[cj] - ey1;
                                    float mr = r1 + csoa_t->r[cj] + 1e-3f;
                                    float mr2 = mr * mr;
                                    if (mr2 > 225.0f) mr2 = 225.0f;
                                    if (dx * dx + dy * dy > mr2) continue;
                                    if (!obb_overlap_cs(ex1, ey1, hl1, hw1, c1, s1,
                                                        csoa_t->x[cj], csoa_t->y[cj],
                                                        csoa_t->hl[cj], csoa_t->hw[cj],
                                                        csoa_t->hx[cj], csoa_t->hy[cj])) {
                                        continue;
                                    }
                                    int hit_slot = -1;
                                    for (int a = 0; a < env->active_agent_count; a++) {
                                        if (env->active_agent_indices[a] == csoa_t->idx[cj]) {
                                            hit_slot = a;
                                            break;
                                        }
                                    }
                                    if (hit_slot >= 0) {
                                        n_hit_active++;
                                        if (bg_last_vcoll_t[hit_slot] > t) {
                                            hit_coll_later = 1;
                                            break;
                                        }
                                    }
                                }
                                if (hit_coll_later ||
                                    (n_hit_active > 0 && bg_min_other_alive_after[t] < n_hit_active + 1)) {
                                    need_fb = 1;
                                }
                            } else {
                                need_fb = 1;
                            }
                        }
                        if (need_fb) {
                            need_fallback = 1;
                            break;
                        }
                    }
                    float cur_spd = sqrtf(ego->vx * ego->vx + ego->vy * ego->vy);
                    if (cstate == VEHICLE_COLLISION) {
                        c_rew = env->reward_vehicle_collision - 0.1f * cur_spd;
                    } else if (cstate == OFFROAD) {
                        o_rew = env->reward_offroad_collision;
                    }
                    g_dist = relative_distance_2d(ego->x, ego->y, ego->goal_position_x, ego->goal_position_y);
                    l_dist = ego->metrics_array[LANE_DISTANCE_IDX];
                    if (g_dist < env->goal_radius && cur_spd <= env->goal_speed && !ego->current_goal_reached) {
                        if (env->goal_behavior == GOAL_GENERATE_NEW) {
                            sample_new_goal(env, ego_ent_idx);
                            ego->current_goal_reached = 0;
                            ego->goals_reached_this_episode += 1.0f;
                        } else if (env->goal_behavior == GOAL_REMOVE) {
                            if (ego->removed != 1) ego->removed = 1;
                        } else if (env->goal_behavior == GOAL_STOP) {
                            if (ego->stopped != 1) ego->stopped = 1;
                        } else if (env->goal_behavior == GOAL_CONTINUE) {
                            ego->current_goal_reached = 1;
                        }
                    }
                    if (ego->stopped == 1) {
                        if (env->termination_mode == 1 && (t + 1 < effective_H)) {
                            need_fallback = 1;
                            break;
                        }
                        term_ego = 1;
                        ego->vx = ego->vy = 0.0f;
                    } else if (ego->removed == 1) {
                        term_ego = 1;
                        ego->x = ego->y = -10000.0f;
                    }
                }

                if (term_ego || trunc_ego) {
                    done_flag = 1;
                }
                tot_coll += c_rew;
                tot_offr += o_rew;
                if (!prev_done) {
                    tot_jerk += j_rew;
                    tot_lane_dist += l_dist;
                    final_gd = g_dist;
                    float speed_mag = sqrtf(ego->vx * ego->vx + ego->vy * ego->vy);
                    float v_dot = ego->vx * ego->heading_x + ego->vy * ego->heading_y;
                    if (copysignf(speed_mag, v_dot) / MAX_SPEED > target_speed_norm) {
                        tot_speed += -1.0f;
                    }
                }
                if (out_trajs) {
                    float* tr = out_trajs + (size_t)idx * traj_H1 * 2;
                    if (done_flag) {
                        tr[(t + 1) * 2] = tr[t * 2];
                        tr[(t + 1) * 2 + 1] = tr[t * 2 + 1];
                    } else {
                        tr[(t + 1) * 2] = ego->x;
                        tr[(t + 1) * 2 + 1] = ego->y;
                    }
                }
                if (env->goal_distances) env->goal_distances[ego_action_idx] = g_dist;
                if (done_flag && !any_bg_reset &&
                    (ego->removed == 1 || (ego->stopped == 1 && env->termination_mode == 0))) {
                    if (env->goal_distances && t + 1 < effective_H) {
                        env->goal_distances[ego_action_idx] = 0.0f;
                    }
                    if (out_trajs) {
                        float* tr = out_trajs + (size_t)idx * traj_H1 * 2;
                        float fx = tr[(t + 1) * 2];
                        float fy = tr[(t + 1) * 2 + 1];
                        for (int rem = t + 1; rem < effective_H; rem++) {
                            tr[(rem + 1) * 2] = fx;
                            tr[(rem + 1) * 2 + 1] = fy;
                        }
                    }
                    break;
                }
            }

            if (!need_fallback) {
                out_coll[idx] = tot_coll;
                out_offr[idx] = tot_offr;
                out_jerk[idx] = tot_jerk;
                out_speed[idx] = tot_speed;
                out_lane_dist[idx] = tot_lane_dist;
                out_final_gd[idx] = final_gd;
                continue;
            }
        }

        if (idx > 0 || e0_dirty) {
            restore_snapshot_ex(env, snapshot, 0);
            if ((idx == 0 || n_clones == 1) && e0_dirty && env->goal_distances && ego_ent_idx >= 0) {
                env->goal_distances[ego_action_idx] = e0_saved_init_gd;
            }
            if (ego_action_idx >= 0 && ego_action_idx < env->active_agent_count) {
                Entity* ego = &env->entities[ego_ent_idx];
                ego->movement_mode = MOVEMENT_IDM;
                ego->idm_target_velocity = velocities[idx];
                ego->idm_lateral_offset = offsets[idx];
                if (ro_route != NULL) {
                    if (ego->route_data != ro_route) {
                        free_entity_routes(ego);
                        ego->route_data = route_data_retain(ro_route);
                        ego->route_x = ro_route->x;
                        ego->route_y = ro_route->y;
                        ego->route_heading = ro_route->heading;
                        ego->route_size = ro_route->size;
                        ego->route_cap = ro_route->size;
                    }
                    ego->route_progress = ro_route_progress;
                } else if (ego_route_rebuilt) {
                    free_entity_routes(ego);
                    ego->route_progress = 0;
                }
            }
        }

        // Set movement mode for all other active agents
        for (int a = 0; a < env->active_agent_count; a++) {
            if (a == ego_action_idx) continue;
            int ent_i = env->active_agent_indices[a];
            Entity* oe = &env->entities[ent_i];
            int prev_m = oe->movement_mode;
            oe->movement_mode = other_mode;
            if (other_mode == MOVEMENT_IDM && (prev_m != MOVEMENT_IDM || oe->route_size == 0)) {
                build_route_for_agent(env, ent_i);
            }
        }

        // Neutral actions (all zeros for continuous 2D action buffer)
        if (env->actions && env->active_agent_count > 0) {
            memset(env->actions, 0, (size_t)env->active_agent_count * 2 * sizeof(float));
        }

        if (out_trajs && ego_ent_idx >= 0) {
            float* tr = out_trajs + (size_t)idx * traj_H1 * 2;
            tr[0] = env->entities[ego_ent_idx].x;
            tr[1] = env->entities[ego_ent_idx].y;
        }

        float tot_coll = 0.0f;
        float tot_offr = 0.0f;
        float tot_jerk = 0.0f;
        float tot_speed = 0.0f;
        float tot_lane_dist = 0.0f;
        float final_gd = 0.0f;
        int done_flag = 0;

        float *saved_rc = env->reward_components;
        float *saved_rc_raw = env->reward_components_raw;
        env->reward_components = NULL;
        env->reward_components_raw = NULL;
        env->skip_observations = 1;
        env->pdm_ego_only_idx = ego_action_idx;
        for (int t = 0; t < effective_H; t++) {
            c_step(env);

            int prev_done = done_flag;
            if (ego_ent_idx >= 0) {
                if (env->terminals[ego_action_idx] || env->truncations[ego_action_idx]) {
                    done_flag = 1;
                }
                float c_rew = env->collision_rewards ? env->collision_rewards[ego_action_idx] : 0.0f;
                float o_rew = env->offroad_rewards ? env->offroad_rewards[ego_action_idx] : 0.0f;
                float g_dist = env->goal_distances ? env->goal_distances[ego_action_idx] : 0.0f;
                float j_rew = env->jerk_rewards ? env->jerk_rewards[ego_action_idx] : 0.0f;
                float l_dist = env->lane_distances ? env->lane_distances[ego_action_idx] : 0.0f;

                tot_coll += c_rew;
                tot_offr += o_rew;

                if (!prev_done) {
                    tot_jerk += j_rew;
                    tot_lane_dist += l_dist;
                    final_gd = g_dist;

                    // Bit-exact signed_speed / MAX_SPEED matching compute_observations obs[2]
                    Entity* ego = &env->entities[ego_ent_idx];
                    float speed_mag = sqrtf(ego->vx * ego->vx + ego->vy * ego->vy);
                    float v_dot = ego->vx * ego->heading_x + ego->vy * ego->heading_y;
                    float signed_spd_norm = copysignf(speed_mag, v_dot) / MAX_SPEED;
                    if (signed_spd_norm > target_speed_norm) {
                        tot_speed += -1.0f;
                    }
                }

                if (out_trajs) {
                    float* tr = out_trajs + (size_t)idx * traj_H1 * 2;
                    if (done_flag) {
                        tr[(t + 1) * 2]     = tr[t * 2];
                        tr[(t + 1) * 2 + 1] = tr[t * 2 + 1];
                    } else {
                        tr[(t + 1) * 2]     = env->entities[ego_ent_idx].x;
                        tr[(t + 1) * 2 + 1] = env->entities[ego_ent_idx].y;
                    }
                }

                if (done_flag && env->termination_mode == 0 &&
                    (env->timestep + (effective_H - 1 - t) < env->episode_length) &&
                    (env->entities[ego_ent_idx].stopped || env->entities[ego_ent_idx].removed)) {
                    if (env->goal_distances && t + 1 < effective_H) {
                        env->goal_distances[ego_action_idx] = 0.0f;
                    }
                    if (out_trajs) {
                        float* tr = out_trajs + (size_t)idx * traj_H1 * 2;
                        float fx = tr[(t + 1) * 2];
                        float fy = tr[(t + 1) * 2 + 1];
                        for (int rem = t + 1; rem < effective_H; rem++) {
                            tr[(rem + 1) * 2]     = fx;
                            tr[(rem + 1) * 2 + 1] = fy;
                        }
                    }
                    break;
                }
            }
        }
        env->pdm_ego_only_idx = -1;
        env->skip_observations = 0;
        env->reward_components = saved_rc;
        env->reward_components_raw = saved_rc_raw;

        out_coll[idx] = tot_coll;
        out_offr[idx] = tot_offr;
        out_jerk[idx] = tot_jerk;
        out_speed[idx] = tot_speed;
        out_lane_dist[idx] = tot_lane_dist;
        out_final_gd[idx] = final_gd;
    }

    if (out_ro_route) {
        *out_ro_route = ro_route;
    } else {
        route_data_release(ro_route);
    }
}

static int _bbx_validate_pdm_f32_1d(
        PyObject* obj, const char* name, int min_len, int require_writeable, float** out_ptr) {
    if (!PyArray_Check(obj)) {
        PyErr_Format(PyExc_TypeError, "vec_rollout_pdm: %s must be a numpy ndarray", name);
        return 0;
    }
    PyArrayObject* arr = (PyArrayObject*)obj;
    if (PyArray_TYPE(arr) != NPY_FLOAT32) {
        PyErr_Format(PyExc_ValueError, "vec_rollout_pdm: %s must have dtype float32", name);
        return 0;
    }
    if (!PyArray_IS_C_CONTIGUOUS(arr)) {
        PyErr_Format(PyExc_ValueError, "vec_rollout_pdm: %s must be C-contiguous", name);
        return 0;
    }
    if (require_writeable && !PyArray_ISWRITEABLE(arr)) {
        PyErr_Format(PyExc_ValueError, "vec_rollout_pdm: %s must be writeable", name);
        return 0;
    }
    if (PyArray_NDIM(arr) != 1 || PyArray_DIM(arr, 0) < min_len) {
        PyErr_Format(PyExc_ValueError, "vec_rollout_pdm: %s must be 1D with length >= %d", name, min_len);
        return 0;
    }
    *out_ptr = (float*)PyArray_DATA(arr);
    return 1;
}

static PyObject* vec_rollout_pdm(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 17) {
        PyErr_SetString(PyExc_TypeError, "vec_rollout_pdm requires 17 arguments");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    DriveSnapshot* snapshot = (DriveSnapshot*)PyLong_AsVoidPtr(PyTuple_GetItem(args, 1));
    if (PyErr_Occurred()) return NULL;
    if (!snapshot) {
        PyErr_SetString(PyExc_ValueError, "Invalid snapshot handle");
        return NULL;
    }
    long ego_action_idx_l = PyLong_AsLong(PyTuple_GetItem(args, 2));
    if (PyErr_Occurred()) return NULL;
    long other_mode_l = PyLong_AsLong(PyTuple_GetItem(args, 5));
    if (PyErr_Occurred()) return NULL;
    long effective_H_l = PyLong_AsLong(PyTuple_GetItem(args, 6));
    if (PyErr_Occurred()) return NULL;
    double target_speed_norm_d = PyFloat_AsDouble(PyTuple_GetItem(args, 7));
    if (PyErr_Occurred()) return NULL;
    long extract_trajs_l = PyLong_AsLong(PyTuple_GetItem(args, 8));
    if (PyErr_Occurred()) return NULL;
    if (effective_H_l < 0) {
        PyErr_SetString(PyExc_ValueError, "vec_rollout_pdm: effective_H must be >= 0");
        return NULL;
    }
    int ego_action_idx = (int)ego_action_idx_l;
    int other_mode = (int)other_mode_l;
    int effective_H = (int)effective_H_l;
    float target_speed_norm = (float)target_speed_norm_d;
    int extract_trajs = (int)extract_trajs_l;

    int N = vec->num_envs;
    int req_n = N > 0 ? N : 0;

    float *velocities = NULL, *offsets = NULL;
    float *out_coll = NULL, *out_offr = NULL, *out_jerk = NULL, *out_speed = NULL;
    float *out_lane_dist = NULL, *out_init_gd = NULL, *out_final_gd = NULL;
    if (!_bbx_validate_pdm_f32_1d(PyTuple_GetItem(args, 3), "velocities", req_n, 0, &velocities)) return NULL;
    if (!_bbx_validate_pdm_f32_1d(PyTuple_GetItem(args, 4), "offsets", req_n, 0, &offsets)) return NULL;
    if (!_bbx_validate_pdm_f32_1d(PyTuple_GetItem(args, 9), "out_coll", req_n, 1, &out_coll)) return NULL;
    if (!_bbx_validate_pdm_f32_1d(PyTuple_GetItem(args, 10), "out_offr", req_n, 1, &out_offr)) return NULL;
    if (!_bbx_validate_pdm_f32_1d(PyTuple_GetItem(args, 11), "out_jerk", req_n, 1, &out_jerk)) return NULL;
    if (!_bbx_validate_pdm_f32_1d(PyTuple_GetItem(args, 12), "out_speed", req_n, 1, &out_speed)) return NULL;
    if (!_bbx_validate_pdm_f32_1d(PyTuple_GetItem(args, 13), "out_lane_dist", req_n, 1, &out_lane_dist)) return NULL;
    if (!_bbx_validate_pdm_f32_1d(PyTuple_GetItem(args, 14), "out_init_gd", req_n, 1, &out_init_gd)) return NULL;
    if (!_bbx_validate_pdm_f32_1d(PyTuple_GetItem(args, 15), "out_final_gd", req_n, 1, &out_final_gd)) return NULL;

    float* out_trajs = NULL;
    int traj_H1 = 0;
    PyObject* trajs_obj = PyTuple_GetItem(args, 16);
    if (extract_trajs && trajs_obj != Py_None) {
        if (!PyArray_Check(trajs_obj)) {
            PyErr_SetString(PyExc_TypeError, "vec_rollout_pdm: out_trajs must be a numpy ndarray or None");
            return NULL;
        }
        PyArrayObject* trajs_arr = (PyArrayObject*)trajs_obj;
        if (PyArray_TYPE(trajs_arr) != NPY_FLOAT32 || !PyArray_IS_C_CONTIGUOUS(trajs_arr) || !PyArray_ISWRITEABLE(trajs_arr)) {
            PyErr_SetString(PyExc_ValueError, "vec_rollout_pdm: out_trajs must be writeable C-contiguous float32");
            return NULL;
        }
        if (PyArray_NDIM(trajs_arr) != 3 ||
            PyArray_DIM(trajs_arr, 0) < req_n ||
            PyArray_DIM(trajs_arr, 1) < (npy_intp)effective_H + 1 ||
            PyArray_DIM(trajs_arr, 2) != 2) {
            PyErr_Format(
                PyExc_ValueError,
                "vec_rollout_pdm: out_trajs must have shape (>=%d, >=%d, 2)",
                req_n, effective_H + 1);
            return NULL;
        }
        out_trajs = (float*)PyArray_DATA(trajs_arr);
        traj_H1 = (int)PyArray_DIM(trajs_arr, 1);
    }

    if (N <= 0) Py_RETURN_NONE;

    int need_bg_buf = (N >= 2 && effective_H > 0 && effective_H <= 128 && other_mode == MOVEMENT_DYNAMICS);
    PackedIdmSoA* bg_idm_soa = need_bg_buf ? (PackedIdmSoA*)malloc((size_t)effective_H * sizeof(PackedIdmSoA)) : NULL;
    PackedCollSoA* bg_coll_soa = need_bg_buf ? (PackedCollSoA*)malloc((size_t)effective_H * sizeof(PackedCollSoA)) : NULL;
    if (need_bg_buf && (!bg_idm_soa || !bg_coll_soa)) {
        free(bg_idm_soa);
        free(bg_coll_soa);
        bg_idm_soa = NULL;
        bg_coll_soa = NULL;
    }

    int rand_free = 1;
    for (int i = 0; i < N; i++) {
        if (!bbx_drive_is_rand_free((const Drive*)vec->envs[i])) {
            rand_free = 0;
            break;
        }
    }
    if (rand_free) {
        Py_BEGIN_ALLOW_THREADS
        bbx_rollout_pdm_core(
            (Drive**)vec->envs, N, N, snapshot, ego_action_idx,
            velocities, offsets, other_mode, effective_H, target_speed_norm,
            extract_trajs, 1, bg_idm_soa, bg_coll_soa,
            out_coll, out_offr, out_jerk, out_speed, out_lane_dist,
            out_init_gd, out_final_gd, out_trajs, traj_H1, NULL);
        Py_END_ALLOW_THREADS
    } else {
        bbx_rollout_pdm_core(
            (Drive**)vec->envs, N, N, snapshot, ego_action_idx,
            velocities, offsets, other_mode, effective_H, target_speed_norm,
            extract_trajs, 0, bg_idm_soa, bg_coll_soa,
            out_coll, out_offr, out_jerk, out_speed, out_lane_dist,
            out_init_gd, out_final_gd, out_trajs, traj_H1, NULL);
    }

    free(bg_idm_soa);
    free(bg_coll_soa);
    Py_RETURN_NONE;
}

// Return active_agent_indices as a Python list without serializing full scene state.
static PyObject* vec_get_active_agent_indices(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) < 1 || PyTuple_Size(args) > 2) {
        PyErr_SetString(PyExc_TypeError, "vec_get_active_agent_indices requires (vec_handle[, env_idx])");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int env_idx = (PyTuple_Size(args) == 2) ? (int)PyLong_AsLong(PyTuple_GetItem(args, 1)) : 0;
    if (PyErr_Occurred()) return NULL;
    if (env_idx < 0 || env_idx >= vec->num_envs || !vec->envs[env_idx]) {
        return PyList_New(0);
    }
    Drive* env = (Drive*)vec->envs[env_idx];
    PyObject* lst = PyList_New(env->active_agent_count);
    for (int i = 0; i < env->active_agent_count; i++) {
        PyList_SET_ITEM(lst, i, PyLong_FromLong(env->active_agent_indices[i]));
    }
    return lst;
}

static PyObject* vec_get_num_objects(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 1) {
        PyErr_SetString(PyExc_TypeError, "vec_get_num_objects requires (vec_handle,)");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    if (vec->num_envs <= 0 || !vec->envs[0]) return PyLong_FromLong(0);
    Drive* env = (Drive*)vec->envs[0];
    return PyLong_FromLong(env->num_objects);
}

// Fill reusable (num_objects, 8) float32 array with [x, y, vx, vy, heading, length, width, type]
// and return tuple (ego_entity_idx, ego_x, ego_y, ego_vx, ego_vy).
static PyObject* vec_get_eval_step_snapshot(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 3) {
        PyErr_SetString(PyExc_TypeError, "vec_get_eval_step_snapshot requires (vec_handle, ego_action_idx, out_buf)");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int ego_action_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
    if (PyErr_Occurred()) return NULL;
    PyObject* buf_obj = PyTuple_GetItem(args, 2);
    Drive* env = (vec->num_envs > 0) ? (Drive*)vec->envs[0] : NULL;
    if (!env) {
        return Py_BuildValue("(iffff)", -1, -10000.0f, -10000.0f, 0.0f, 0.0f);
    }

    if (buf_obj != Py_None && PyArray_Check(buf_obj)) {
        PyArrayObject* arr = (PyArrayObject*)buf_obj;
        float* out = (float*)PyArray_DATA(arr);
        int cap = (int)PyArray_DIM(arr, 0);
        int n = (env->num_objects < cap) ? env->num_objects : cap;
        for (int i = 0; i < n; i++) {
            const Entity* e = &env->entities[i];
            float* row = out + (size_t)i * 8;
            row[0] = e->x;
            row[1] = e->y;
            row[2] = e->vx;
            row[3] = e->vy;
            row[4] = e->heading;
            row[5] = e->length;
            row[6] = e->width;
            row[7] = (float)e->type;
        }
    }

    if (ego_action_idx < 0 || ego_action_idx >= env->active_agent_count) {
        return Py_BuildValue("(iffff)", -1, -10000.0f, -10000.0f, 0.0f, 0.0f);
    }
    int ego_ent_idx = env->active_agent_indices[ego_action_idx];
    const Entity* ego = &env->entities[ego_ent_idx];
    return Py_BuildValue("(iffff)", ego_ent_idx, ego->x, ego->y, ego->vx, ego->vy);
}

// Return post-step collision info tuple for ego without full scene serialization:
// (collision_state, collided_with_index, collision_x, collision_y, collision_other_x, collision_other_y)
static PyObject* vec_get_ego_collision_info(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_get_ego_collision_info requires (vec_handle, ego_action_idx)");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int ego_action_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
    if (PyErr_Occurred()) return NULL;
    Drive* env = (vec->num_envs > 0) ? (Drive*)vec->envs[0] : NULL;
    if (!env || ego_action_idx < 0 || ego_action_idx >= env->active_agent_count) {
        return Py_BuildValue("(iiffff)", 0, -1, 0.0f, 0.0f, 0.0f, 0.0f);
    }
    int ego_ent_idx = env->active_agent_indices[ego_action_idx];
    const Entity* ego = &env->entities[ego_ent_idx];
    return Py_BuildValue("(iiffff)",
        ego->collision_state, ego->collided_with_index,
        ego->collision_x, ego->collision_y,
        ego->collision_other_x, ego->collision_other_y);
}

// Return ego->goals_reached_this_episode as a Python float (zero dict allocation per step).
static PyObject* vec_get_ego_goals_reached(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_get_ego_goals_reached requires (vec_handle, ego_action_idx)");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int ego_action_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
    if (PyErr_Occurred()) return NULL;
    Drive* env = (vec->num_envs > 0) ? (Drive*)vec->envs[0] : NULL;
    if (!env || ego_action_idx < 0 || ego_action_idx >= env->active_agent_count) {
        return PyFloat_FromDouble(0.0);
    }
    int ego_ent_idx = env->active_agent_indices[ego_action_idx];
    return PyFloat_FromDouble((double)env->entities[ego_ent_idx].goals_reached_this_episode);
}

// Restrict compute_observations to ego_action_idx (-1 = compute all active agents).
static PyObject* vec_set_obs_ego_only(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_set_obs_ego_only requires (vec_handle, ego_action_idx)");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int ego_action_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
    if (PyErr_Occurred()) return NULL;
    for (int i = 0; i < vec->num_envs; i++) {
        Drive* env = (Drive*)vec->envs[i];
        if (env) env->obs_ego_only_idx = ego_action_idx;
    }
    Py_RETURN_NONE;
}

static PyObject* vec_set_skip_observations(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_set_skip_observations requires (vec_handle, skip_flag)");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int skip_flag = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
    if (PyErr_Occurred()) return NULL;
    if (!skip_flag) {
        for (int i = 0; i < vec->num_envs; i++) {
            Drive* env = (Drive*)vec->envs[i];
            if (env && !env->observations) {
                PyErr_SetString(PyExc_ValueError,
                    "Cannot enable observations on a Drive initialized with skip_observations=True (no observation buffer allocated)");
                return NULL;
            }
        }
    }
    for (int i = 0; i < vec->num_envs; i++) {
        Drive* env = (Drive*)vec->envs[i];
        if (env) env->skip_observations = skip_flag ? 1 : 0;
    }
    Py_RETURN_NONE;
}

static PyObject* vec_set_skip_metrics(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_set_skip_metrics requires (vec_handle, skip_flag)");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int skip_flag = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
    if (PyErr_Occurred()) return NULL;
    int mode = (skip_flag == 2) ? 2 : (skip_flag ? 1 : 0);
    for (int i = 0; i < vec->num_envs; i++) {
        Drive* env = (Drive*)vec->envs[i];
        if (env) env->skip_metrics = mode;
    }
    Py_RETURN_NONE;
}

typedef struct BbxEvalEpisodeResult {
    double total_reward;
    double final_goal_distance;
    double ego_speed_sum;
    double planning_time_ms;
    int num_steps;
    int ego_speed_steps;
    int has_vec_log;
    int had_collision;
    int col_valid_rows;
    int col_step;
    int col_other_idx;
    float col_x, col_y, col_ox, col_oy;
    float col_ego_row[8];
    float col_other_row[8];
    double col_hist_x[4];
    double col_hist_y[4];
    int col_hist_len;
} BbxEvalEpisodeResult;

static inline double bbx_monotonic_ms(void) {
    struct timespec t_now;
    clock_gettime(CLOCK_MONOTONIC, &t_now);
    return (double)t_now.tv_sec * 1000.0 + (double)t_now.tv_nsec * 1e-6;
}

static inline void bbx_eval_ego_goal_obs(const Drive* env, int ego_action_idx, float* out_obs0, float* out_obs1) {
    for (int p = 0; p <= ego_action_idx; p++) {
        if (env->entities[env->active_agent_indices[p]].type > 3) {
            *out_obs0 = 0.0f;
            *out_obs1 = 0.0f;
            return;
        }
    }
    const Entity* ego = &env->entities[env->active_agent_indices[ego_action_idx]];
    float cos_h = ego->heading_x;
    float sin_h = ego->heading_y;
    float gx = ego->goal_position_x - ego->x;
    float gy = ego->goal_position_y - ego->y;
    float rel_gx = gx * cos_h + gy * sin_h;
    float rel_gy = -gx * sin_h + gy * cos_h;
    *out_obs0 = rel_gx * 0.005f;
    *out_obs1 = rel_gy * 0.005f;
}

static int bbx_eval_step_advance(
    Drive* env,
    int ego_action_idx,
    int step_idx,
    int episode_length,
    int should_end_on_done,
    int report_interval,
    int* tick_io,
    float* pre_vxh_buf,
    int pre_obj_cap,
    double* hist_x,
    double* hist_y,
    int* hist_count_io,
    double* comp_totals,
    double* comp_totals_raw,
    BbxEvalEpisodeResult* res) {
    int n_obj = env->num_objects;
    int ego_ent_idx = env->active_agent_indices[ego_action_idx];
    const Entity* ego = &env->entities[ego_ent_idx];
    float pre_ego_x = ego->x;
    float pre_ego_y = ego->y;
    float pre_ego_vx = ego->vx;
    float pre_ego_vy = ego->vy;

    if (!res->had_collision && pre_vxh_buf) {
        int n_copy = (n_obj < pre_obj_cap) ? n_obj : pre_obj_cap;
        for (int i = 0; i < n_copy; i++) {
            const Entity* e = &env->entities[i];
            float* dst = pre_vxh_buf + (size_t)i * 3;
            dst[0] = e->vx;
            dst[1] = e->vy;
            dst[2] = e->heading;
        }
    }

    int na = env->active_agent_count;
    if (na > 0) {
        memset(env->terminals, 0, (size_t)na * sizeof(unsigned char));
        memset(env->truncations, 0, (size_t)na * sizeof(unsigned char));
    }

    c_step(env);
    (*tick_io)++;

    res->total_reward += (double)env->rewards[ego_action_idx];
    res->num_steps++;

    if (env->reward_components && comp_totals) {
        const float* rcp = env->reward_components + (size_t)ego_action_idx * REWARD_COMPONENT_COUNT;
        for (int c = 0; c < REWARD_COMPONENT_COUNT; c++) {
            comp_totals[c] += (double)rcp[c];
        }
    }
    if (env->reward_components_raw && comp_totals_raw) {
        const float* rcrp = env->reward_components_raw + (size_t)ego_action_idx * REWARD_COMPONENT_COUNT;
        for (int c = 0; c < REWARD_COMPONENT_COUNT; c++) {
            comp_totals_raw[c] += (double)rcrp[c];
        }
    }

    if (!env->terminals[ego_action_idx]) {
        float obs0 = 0.0f, obs1 = 0.0f;
        bbx_eval_ego_goal_obs(env, ego_action_idx, &obs0, &obs1);
        res->final_goal_distance = hypot((double)obs0, (double)obs1);
    }

    if (ego_ent_idx >= 0 && pre_ego_x > -9000.0f) {
        int hc = *hist_count_io;
        if (hc < 4) {
            hist_x[hc] = (double)pre_ego_x;
            hist_y[hc] = (double)pre_ego_y;
            *hist_count_io = hc + 1;
        } else {
            hist_x[0] = hist_x[1]; hist_x[1] = hist_x[2]; hist_x[2] = hist_x[3]; hist_x[3] = (double)pre_ego_x;
            hist_y[0] = hist_y[1]; hist_y[1] = hist_y[2]; hist_y[2] = hist_y[3]; hist_y[3] = (double)pre_ego_y;
        }
        res->ego_speed_sum += hypot((double)pre_ego_vx, (double)pre_ego_vy);
        res->ego_speed_steps++;
    }

    if (!res->had_collision && ego->collision_state == 1) {
        res->had_collision = 1;
        res->col_step = step_idx;
        res->col_other_idx = ego->collided_with_index;
        res->col_x = ego->collision_x;
        res->col_y = ego->collision_y;
        res->col_ox = ego->collision_other_x;
        res->col_oy = ego->collision_other_y;
        if (pre_vxh_buf && res->col_other_idx >= 0 && res->col_other_idx < pre_obj_cap &&
            ego_ent_idx >= 0 && ego_ent_idx < pre_obj_cap) {
            res->col_valid_rows = 1;
            const float* ev = pre_vxh_buf + (size_t)ego_ent_idx * 3;
            const float* ov = pre_vxh_buf + (size_t)res->col_other_idx * 3;
            const Entity* oe = &env->entities[res->col_other_idx];
            res->col_ego_row[0] = ego->collision_x;
            res->col_ego_row[1] = ego->collision_y;
            res->col_ego_row[2] = ev[0];
            res->col_ego_row[3] = ev[1];
            res->col_ego_row[4] = ev[2];
            res->col_ego_row[5] = ego->length;
            res->col_ego_row[6] = ego->width;
            res->col_ego_row[7] = (float)ego->type;
            res->col_other_row[0] = ego->collision_other_x;
            res->col_other_row[1] = ego->collision_other_y;
            res->col_other_row[2] = ov[0];
            res->col_other_row[3] = ov[1];
            res->col_other_row[4] = ov[2];
            res->col_other_row[5] = oe->length;
            res->col_other_row[6] = oe->width;
            res->col_other_row[7] = (float)oe->type;
            res->col_hist_len = *hist_count_io;
            for (int h = 0; h < res->col_hist_len; h++) {
                res->col_hist_x[h] = hist_x[h];
                res->col_hist_y[h] = hist_y[h];
            }
        }
    }

    int next_step = step_idx + 1;
    int ego_reached_goal = (ego->goals_reached_this_episode > 0.0f);
    int done = (env->truncations[ego_action_idx] != 0 ||
                next_step >= episode_length ||
                (should_end_on_done && env->terminals[ego_action_idx] != 0) ||
                ego_reached_goal);

    if (report_interval > 0 && ((*tick_io) % report_interval == 0)) {
        if (env->log.n >= (float)env->num_agents) {
            if (done) {
                res->has_vec_log = 1;
            } else {
                memset(&env->log, 0, sizeof(Log));
            }
        }
    }
    return done;
}

static PyObject* bbx_build_eval_episode_return(const BbxEvalEpisodeResult* res) {
    PyObject* col_obj = Py_None;
    if (res->had_collision) {
        if (res->col_valid_rows) {
            PyObject* hist_list = PyList_New(res->col_hist_len);
            if (!hist_list) return NULL;
            for (int h = 0; h < res->col_hist_len; h++) {
                PyObject* pt = Py_BuildValue("(dd)", res->col_hist_x[h], res->col_hist_y[h]);
                if (!pt) { Py_DECREF(hist_list); return NULL; }
                PyList_SET_ITEM(hist_list, h, pt);
            }
            col_obj = Py_BuildValue(
                "(iiffff(ffffffff)(ffffffff)O)",
                res->col_step, res->col_other_idx,
                res->col_x, res->col_y, res->col_ox, res->col_oy,
                res->col_ego_row[0], res->col_ego_row[1], res->col_ego_row[2], res->col_ego_row[3],
                res->col_ego_row[4], res->col_ego_row[5], res->col_ego_row[6], res->col_ego_row[7],
                res->col_other_row[0], res->col_other_row[1], res->col_other_row[2], res->col_other_row[3],
                res->col_other_row[4], res->col_other_row[5], res->col_other_row[6], res->col_other_row[7],
                hist_list);
            Py_DECREF(hist_list);
            if (!col_obj) return NULL;
        } else {
            col_obj = Py_BuildValue("(ii)", res->col_step, res->col_other_idx);
            if (!col_obj) return NULL;
        }
    } else {
        Py_INCREF(Py_None);
    }

    PyObject* ret = Py_BuildValue(
        "(diddidiO)",
        res->total_reward,
        res->num_steps,
        res->final_goal_distance,
        res->ego_speed_sum,
        res->ego_speed_steps,
        res->planning_time_ms,
        res->has_vec_log,
        col_obj);
    Py_DECREF(col_obj);
    return ret;
}

static void bbx_run_eval_episode_c_native_core(
    Drive* env,
    int ego_action_idx,
    int episode_length,
    int should_end_on_done,
    int report_interval,
    double* comp_totals,
    double* comp_totals_raw,
    BbxEvalEpisodeResult* res) {
    int n_obj = env->num_objects;
    float pre_vxh_stack[256 * 3];
    float* pre_vxh_buf = (n_obj <= 256) ? pre_vxh_stack : (float*)malloc((size_t)n_obj * 3 * sizeof(float));
    int pre_obj_cap = pre_vxh_buf ? n_obj : 0;

    int saved_skip = env->skip_observations;
    env->skip_observations = 1;
    if (env->actions && env->active_agent_count > 0) {
        size_t abytes = (env->action_type == 1)
            ? (size_t)env->active_agent_count * 2 * sizeof(float)
            : (size_t)env->active_agent_count * sizeof(int);
        memset(env->actions, 0, abytes);
    }

    double hist_x[4] = {0}, hist_y[4] = {0};
    int hist_count = 0;
    int tick = 0;
    for (int step_idx = 0; step_idx < episode_length; step_idx++) {
        int done = bbx_eval_step_advance(
            env, ego_action_idx, step_idx, episode_length, should_end_on_done,
            report_interval, &tick, pre_vxh_buf, pre_obj_cap,
            hist_x, hist_y, &hist_count, comp_totals, comp_totals_raw, res);
        if (done) break;
    }

    env->skip_observations = saved_skip;
    if (pre_vxh_buf && pre_vxh_buf != pre_vxh_stack) free(pre_vxh_buf);
}

// Run a complete pure-C IDM/CV evaluation episode in one GIL-free C call.
// Args: (vec_handle, ego_action_idx, episode_length, should_end_on_done,
//        report_interval, comp_totals_f64, comp_totals_raw_f64)
static PyObject* vec_eval_episode_c_native(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 7) {
        PyErr_SetString(PyExc_TypeError, "vec_eval_episode_c_native requires 7 arguments");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    Drive* env = (vec->num_envs > 0) ? (Drive*)vec->envs[0] : NULL;
    int ego_action_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
    int episode_length = (int)PyLong_AsLong(PyTuple_GetItem(args, 2));
    int should_end_on_done = (int)PyLong_AsLong(PyTuple_GetItem(args, 3));
    int report_interval = (int)PyLong_AsLong(PyTuple_GetItem(args, 4));
    if (PyErr_Occurred()) return NULL;

    PyObject* ct_obj = PyTuple_GetItem(args, 5);
    PyObject* ctr_obj = PyTuple_GetItem(args, 6);
    double* comp_totals = NULL;
    double* comp_totals_raw = NULL;
    if (ct_obj != Py_None && PyArray_Check(ct_obj)) {
        PyArrayObject* a = (PyArrayObject*)ct_obj;
        if (PyArray_TYPE(a) == NPY_FLOAT64 && PyArray_ISCONTIGUOUS(a) && PyArray_SIZE(a) >= REWARD_COMPONENT_COUNT) {
            comp_totals = (double*)PyArray_DATA(a);
        }
    }
    if (ctr_obj != Py_None && PyArray_Check(ctr_obj)) {
        PyArrayObject* a = (PyArrayObject*)ctr_obj;
        if (PyArray_TYPE(a) == NPY_FLOAT64 && PyArray_ISCONTIGUOUS(a) && PyArray_SIZE(a) >= REWARD_COMPONENT_COUNT) {
            comp_totals_raw = (double*)PyArray_DATA(a);
        }
    }

    BbxEvalEpisodeResult res;
    memset(&res, 0, sizeof(res));
    res.final_goal_distance = INFINITY;
    res.col_step = -1;
    res.col_other_idx = -1;

    if (!env || ego_action_idx < 0 || ego_action_idx >= env->active_agent_count || episode_length <= 0) {
        return bbx_build_eval_episode_return(&res);
    }

    int rand_free = bbx_drive_is_rand_free(env);
    if (rand_free) {
        Py_BEGIN_ALLOW_THREADS
        bbx_run_eval_episode_c_native_core(
            env, ego_action_idx, episode_length, should_end_on_done,
            report_interval, comp_totals, comp_totals_raw, &res);
        Py_END_ALLOW_THREADS
    } else {
        bbx_run_eval_episode_c_native_core(
            env, ego_action_idx, episode_length, should_end_on_done,
            report_interval, comp_totals, comp_totals_raw, &res);
    }
    return bbx_build_eval_episode_return(&res);
}

// Reusable per-worker scratch arena for eval_maps_batch: eliminates per-map
// mmap/munmap, kernel page faults, and TLB shootdowns across 24..64 threads
// (freed immediately when eval_maps_batch returns; zero retained state).
typedef struct BbxWorkerArena {
    Entity* env_entities;
    int env_entities_cap;
    Entity* scratch_entities;
    int scratch_entities_cap;
    float* scratch_f;
    int scratch_f_cap;
    unsigned char* scratch_b;
    int scratch_b_cap;
    PackedIdmSoA* bg_idm_soa;
    PackedCollSoA* bg_coll_soa;
    int bg_cap;
    float* scores_buf;
    int scores_cap;
    float* pre_vxh_buf;
    int pre_vxh_cap;
    DriveSnapshot snap;
    int snap_ent_cap;
    int snap_act_cap;
    int snap_active_routes;
} BbxWorkerArena;

static void bbx_worker_arena_release_snap_routes(BbxWorkerArena* ar) {
    if (!ar || !ar->snap.entity_snapshots) return;
    int n = ar->snap_active_routes;
    for (int i = 0; i < n; i++) {
        if (ar->snap.entity_snapshots[i].route_data) {
            route_data_release(ar->snap.entity_snapshots[i].route_data);
            ar->snap.entity_snapshots[i].route_data = NULL;
        }
    }
    ar->snap_active_routes = 0;
}

static void bbx_worker_arena_free(BbxWorkerArena* ar) {
    if (!ar) return;
    bbx_worker_arena_release_snap_routes(ar);
    free(ar->snap.entity_snapshots);
    free(ar->snap.logs);
    free(ar->snap.rewards);
    free(ar->snap.terminals);
    free(ar->env_entities);
    free(ar->scratch_entities);
    free(ar->scratch_f);
    free(ar->scratch_b);
    free(ar->bg_idm_soa);
    free(ar->bg_coll_soa);
    free(ar->scores_buf);
    free(ar->pre_vxh_buf);
    memset(ar, 0, sizeof(*ar));
}

static DriveSnapshot* bbx_arena_prepare_snap_no_obs(BbxWorkerArena* ar, Drive* env) {
    bbx_worker_arena_release_snap_routes(ar);
    int n_snap = env->num_objects;
    if (n_snap > env->num_entities) n_snap = env->num_entities;
    int need_e = (n_snap > 0) ? n_snap : 1;
    int na = (env->active_agent_count > 0) ? env->active_agent_count : 1;
    if (need_e > ar->snap_ent_cap) {
        int ncap = (need_e < 256) ? 256 : need_e;
        EntitySnapshot* p = (EntitySnapshot*)realloc(ar->snap.entity_snapshots, (size_t)ncap * sizeof(EntitySnapshot));
        if (!p) return NULL;
        ar->snap.entity_snapshots = p;
        ar->snap_ent_cap = ncap;
    }
    if (na > ar->snap_act_cap) {
        int ncap = (na < 128) ? 128 : na;
        Log* lg = (Log*)realloc(ar->snap.logs, (size_t)ncap * sizeof(Log));
        float* rw = (float*)realloc(ar->snap.rewards, (size_t)ncap * sizeof(float));
        unsigned char* tm = (unsigned char*)realloc(ar->snap.terminals, (size_t)ncap * sizeof(unsigned char));
        if (!lg || !rw || !tm) {
            if (lg) ar->snap.logs = lg;
            if (rw) ar->snap.rewards = rw;
            if (tm) ar->snap.terminals = tm;
            return NULL;
        }
        ar->snap.logs = lg;
        ar->snap.rewards = rw;
        ar->snap.terminals = tm;
        ar->snap_act_cap = ncap;
    }
    for (int i = 0; i < n_snap; i++) {
        ar->snap.entity_snapshots[i].route_data = NULL;
    }
    ar->snap.num_entities = n_snap;
    ar->snap.active_agent_count = env->active_agent_count;
    ar->snap.num_agents = env->num_agents;
    ar->snap.obs_size = 0;
    ar->snap.observations = NULL;
    snapshot_refresh_no_obs(&ar->snap, env);
    ar->snap_active_routes = n_snap;
    return &ar->snap;
}

static int bbx_run_eval_episode_pdm_core(
    Drive* env,
    int ego_action_idx,
    int episode_length,
    int should_end_on_done,
    int report_interval,
    const float* velocities,
    const float* offsets,
    int N,
    int other_mode,
    int horizon,
    float target_speed_norm,
    int pdm_episode_length,
    double* comp_totals,
    double* comp_totals_raw,
    BbxEvalEpisodeResult* res,
    BbxWorkerArena* ar) {
    int na = env->num_agents > 0 ? env->num_agents : 1;
    int n_obj = env->num_objects;
    int alloc_err = 0;

    Drive scratch_local;
    memset(&scratch_local, 0, sizeof(Drive));
    Drive* scratch = &scratch_local;
    float* scratch_f = NULL;
    unsigned char* scratch_b = NULL;
    DriveSnapshot* snap = NULL;
    int bg_cap = (other_mode == MOVEMENT_DYNAMICS && horizon > 0) ? (horizon <= 128 ? horizon : 128) : 0;
    PackedIdmSoA* bg_idm_soa = NULL;
    PackedCollSoA* bg_coll_soa = NULL;
    float* scores_buf = NULL;
    float pre_vxh_stack[256 * 3];
    float* pre_vxh_buf = NULL;
    int pre_obj_cap = 0;

    if (ar != NULL) {
        if (env->map_asset && env->num_entities > 0) {
            if (env->num_entities > ar->scratch_entities_cap) {
                int ncap = env->num_entities + (env->num_entities >> 2);
                if (ncap < 2048) ncap = 2048;
                Entity* ep = (Entity*)realloc(ar->scratch_entities, (size_t)ncap * sizeof(Entity));
                if (ep) {
                    ar->scratch_entities = ep;
                    ar->scratch_entities_cap = ncap;
                }
            }
            if (ar->scratch_entities && ar->scratch_entities_cap >= env->num_entities) {
                scratch->entities = ar->scratch_entities;
                scratch->entities_borrowed = 1;
            }
        }
        int need_sf = na * 10;
        if (need_sf > ar->scratch_f_cap) {
            int ncap = (need_sf < 1280) ? 1280 : need_sf;
            float* p = (float*)realloc(ar->scratch_f, (size_t)ncap * sizeof(float));
            if (p) { ar->scratch_f = p; ar->scratch_f_cap = ncap; }
        }
        if (ar->scratch_f && ar->scratch_f_cap >= need_sf) {
            scratch_f = ar->scratch_f;
            memset(scratch_f, 0, (size_t)need_sf * sizeof(float));
        }
        int need_sb = na * 2;
        if (need_sb > ar->scratch_b_cap) {
            int ncap = (need_sb < 256) ? 256 : need_sb;
            unsigned char* p = (unsigned char*)realloc(ar->scratch_b, (size_t)ncap * sizeof(unsigned char));
            if (p) { ar->scratch_b = p; ar->scratch_b_cap = ncap; }
        }
        if (ar->scratch_b && ar->scratch_b_cap >= need_sb) {
            scratch_b = ar->scratch_b;
            memset(scratch_b, 0, (size_t)need_sb * sizeof(unsigned char));
        }
        if (bg_cap > 0) {
            if (bg_cap > ar->bg_cap) {
                int ncap = (bg_cap < 64) ? 64 : bg_cap;
                PackedIdmSoA* pi = (PackedIdmSoA*)realloc(ar->bg_idm_soa, (size_t)ncap * sizeof(PackedIdmSoA));
                PackedCollSoA* pc = (PackedCollSoA*)realloc(ar->bg_coll_soa, (size_t)ncap * sizeof(PackedCollSoA));
                if (pi) ar->bg_idm_soa = pi;
                if (pc) ar->bg_coll_soa = pc;
                if (pi && pc) ar->bg_cap = ncap;
            }
            if (ar->bg_cap >= bg_cap) {
                bg_idm_soa = ar->bg_idm_soa;
                bg_coll_soa = ar->bg_coll_soa;
            }
        }
        int need_sc = N * 6;
        if (need_sc > ar->scores_cap) {
            int ncap = (need_sc < 128) ? 128 : need_sc;
            float* p = (float*)realloc(ar->scores_buf, (size_t)ncap * sizeof(float));
            if (p) { ar->scores_buf = p; ar->scores_cap = ncap; }
        }
        if (ar->scores_buf && ar->scores_cap >= need_sc) scores_buf = ar->scores_buf;
        if (n_obj <= 256) {
            pre_vxh_buf = pre_vxh_stack;
        } else {
            int need_pv = n_obj * 3;
            if (need_pv > ar->pre_vxh_cap) {
                float* p = (float*)realloc(ar->pre_vxh_buf, (size_t)need_pv * sizeof(float));
                if (p) { ar->pre_vxh_buf = p; ar->pre_vxh_cap = need_pv; }
            }
            if (ar->pre_vxh_buf && ar->pre_vxh_cap >= need_pv) pre_vxh_buf = ar->pre_vxh_buf;
        }
        snap = bbx_arena_prepare_snap_no_obs(ar, env);
    } else {
        scratch_f = (float*)calloc((size_t)na * 10, sizeof(float));
        scratch_b = (unsigned char*)calloc((size_t)na * 2, sizeof(unsigned char));
        snap = create_snapshot_ex(env, 0);
        bg_idm_soa = (bg_cap > 0) ? (PackedIdmSoA*)malloc((size_t)bg_cap * sizeof(PackedIdmSoA)) : NULL;
        bg_coll_soa = (bg_cap > 0) ? (PackedCollSoA*)malloc((size_t)bg_cap * sizeof(PackedCollSoA)) : NULL;
        scores_buf = (float*)malloc((size_t)N * 6 * sizeof(float));
        pre_vxh_buf = (n_obj <= 256) ? pre_vxh_stack : (float*)malloc((size_t)n_obj * 3 * sizeof(float));
    }
    pre_obj_cap = pre_vxh_buf ? n_obj : 0;

    if (!scratch_f || !scratch_b || !snap || !scores_buf ||
        (bg_cap > 0 && (!bg_idm_soa || !bg_coll_soa))) {
        alloc_err = 1;
    } else {
        scratch->observations = NULL;
        scratch->actions = scratch_f;
        scratch->rewards = scratch_f + (size_t)na * 2;
        scratch->collision_rewards = scratch_f + (size_t)na * 3;
        scratch->offroad_rewards = scratch_f + (size_t)na * 4;
        scratch->goal_rewards = scratch_f + (size_t)na * 5;
        scratch->goal_distances = scratch_f + (size_t)na * 6;
        scratch->jerk_rewards = scratch_f + (size_t)na * 7;
        scratch->lane_distances = scratch_f + (size_t)na * 8;
        scratch->lane_alignments = scratch_f + (size_t)na * 9;
        scratch->terminals = scratch_b;
        scratch->truncations = scratch_b + (size_t)na;
        bbx_init_cloned_drive(scratch, env, snap, 0);
        scratch->skip_observations = 1;

        float* out_coll = scores_buf;
        float* out_offr = scores_buf + (size_t)N;
        float* out_jerk = scores_buf + (size_t)N * 2;
        float* out_speed = scores_buf + (size_t)N * 3;
        float* out_lane_dist = scores_buf + (size_t)N * 4;
        float* out_final_gd = scores_buf + (size_t)N * 5;

        int saved_skip = env->skip_observations;
        env->skip_observations = 1;
        if (env->actions && env->active_agent_count > 0) {
            size_t abytes = (env->action_type == 1)
                ? (size_t)env->active_agent_count * 2 * sizeof(float)
                : (size_t)env->active_agent_count * sizeof(int);
            memset(env->actions, 0, abytes);
        }

        double hist_x[4] = {0}, hist_y[4] = {0};
        int hist_count = 0;
        int tick = 0;
        int ego_ent_idx = env->active_agent_indices[ego_action_idx];

        for (int step_idx = 0; step_idx < episode_length; step_idx++) {
            double t0_ms = bbx_monotonic_ms();
            if (step_idx > 0) {
                snapshot_refresh_no_obs(snap, env);
            }
            int effective_H = pdm_episode_length - step_idx;
            if (effective_H > horizon) effective_H = horizon;
            if (effective_H < 0) effective_H = 0;

            memset(scores_buf, 0, (size_t)N * 6 * sizeof(float));
            RouteData* step_ro_route = NULL;
            bbx_rollout_pdm_core(
                &scratch, 1, N, snap, ego_action_idx,
                velocities, offsets, other_mode, effective_H, target_speed_norm,
                0, 0, bg_idm_soa, bg_coll_soa,
                out_coll, out_offr, out_jerk, out_speed, out_lane_dist,
                NULL, out_final_gd, NULL, 0, &step_ro_route);

            float gd_min = out_final_gd[0], gd_max = out_final_gd[0];
            float ld_min = out_lane_dist[0], ld_max = out_lane_dist[0];
            float jk_min = out_jerk[0], jk_max = out_jerk[0];
            for (int k = 1; k < N; k++) {
                if (out_final_gd[k] < gd_min) gd_min = out_final_gd[k];
                if (out_final_gd[k] > gd_max) gd_max = out_final_gd[k];
                if (out_lane_dist[k] < ld_min) ld_min = out_lane_dist[k];
                if (out_lane_dist[k] > ld_max) ld_max = out_lane_dist[k];
                if (out_jerk[k] < jk_min) jk_min = out_jerk[k];
                if (out_jerk[k] > jk_max) jk_max = out_jerk[k];
            }
            float gd_span = gd_max - gd_min;
            float ld_span = ld_max - ld_min;
            float jk_span = jk_max - jk_min;
            int best_idx = 0;
            float best_cost = INFINITY;
            for (int k = 0; k < N; k++) {
                float gds = (gd_max > gd_min) ? (2.0f * (1.0f - (out_final_gd[k] - gd_min) / gd_span)) : 2.0f;
                float lds = (ld_max > ld_min) ? (1.0f - (out_lane_dist[k] - ld_min) / ld_span) : 1.0f;
                float sps = (out_speed[k] < 0.0f) ? 0.0f : 1.0f;
                float jks = (jk_max > jk_min) ? ((out_jerk[k] - jk_min) / jk_span) : 1.0f;
                float rew = ((gds + lds) + sps) + jks;
                if (out_coll[k] < 0.0f || out_offr[k] < 0.0f) {
                    rew = 0.0f;
                }
                float cost = -rew;
                if (k == 0 || cost < best_cost) {
                    best_cost = cost;
                    best_idx = k;
                }
            }

            Entity* ego = &env->entities[ego_ent_idx];
            int prev_m = ego->movement_mode;
            ego->movement_mode = MOVEMENT_IDM;
            ego->idm_target_velocity = velocities[best_idx];
            ego->idm_lateral_offset = offsets[best_idx];
            if (prev_m != MOVEMENT_IDM || ego->route_size == 0) {
                if (step_ro_route != NULL) {
                    if (ego->route_data != step_ro_route) {
                        free_entity_routes(ego);
                        ego->route_data = route_data_retain(step_ro_route);
                        ego->route_x = step_ro_route->x;
                        ego->route_y = step_ro_route->y;
                        ego->route_heading = step_ro_route->heading;
                        ego->route_size = step_ro_route->size;
                        ego->route_cap = step_ro_route->size;
                    }
                } else {
                    build_route_for_agent(env, ego_ent_idx);
                }
            }
            route_data_release(step_ro_route);
            res->planning_time_ms += (bbx_monotonic_ms() - t0_ms);

            int done = bbx_eval_step_advance(
                env, ego_action_idx, step_idx, episode_length, should_end_on_done,
                report_interval, &tick, pre_vxh_buf, pre_obj_cap,
                hist_x, hist_y, &hist_count, comp_totals, comp_totals_raw, res);
            if (done) break;
        }
        env->skip_observations = saved_skip;
        c_close(scratch);
    }

    if (ar != NULL) {
        bbx_worker_arena_release_snap_routes(ar);
    } else {
        if (snap) free_snapshot(snap);
        free(scratch_f);
        free(scratch_b);
        free(bg_idm_soa);
        free(bg_coll_soa);
        free(scores_buf);
        if (pre_vxh_buf && pre_vxh_buf != pre_vxh_stack) free(pre_vxh_buf);
    }
    return alloc_err ? -1 : 0;
}

// Run a complete pure-C PDM evaluation episode in one GIL-free C call using a
// single reusable scratch Drive clone, a single reusable DriveSnapshot, and
// exact float32 proposal scoring matching PDMPlanner._evaluate_proposals().
// Args (13 or 14):
//   (vec_handle, ego_action_idx, episode_length, should_end_on_done, report_interval,
//    velocities_f32, offsets_f32, other_mode, horizon, target_speed_norm,
//    comp_totals_f64, comp_totals_raw_f64, allow_omp[, pdm_episode_length])
static PyObject* vec_eval_episode_pdm(PyObject* self, PyObject* args) {
    (void)self;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs != 13 && nargs != 14) {
        PyErr_SetString(PyExc_TypeError, "vec_eval_episode_pdm requires 13 or 14 arguments");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    Drive* env = (vec->num_envs > 0) ? (Drive*)vec->envs[0] : NULL;
    int ego_action_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
    int episode_length = (int)PyLong_AsLong(PyTuple_GetItem(args, 2));
    int should_end_on_done = (int)PyLong_AsLong(PyTuple_GetItem(args, 3));
    int report_interval = (int)PyLong_AsLong(PyTuple_GetItem(args, 4));
    PyObject* vel_obj = PyTuple_GetItem(args, 5);
    PyObject* off_obj = PyTuple_GetItem(args, 6);
    int other_mode = (int)PyLong_AsLong(PyTuple_GetItem(args, 7));
    int horizon = (int)PyLong_AsLong(PyTuple_GetItem(args, 8));
    float target_speed_norm = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 9));
    PyObject* ct_obj = PyTuple_GetItem(args, 10);
    PyObject* ctr_obj = PyTuple_GetItem(args, 11);
    int allow_omp = (int)PyLong_AsLong(PyTuple_GetItem(args, 12));
    int pdm_episode_length = (nargs == 14) ? (int)PyLong_AsLong(PyTuple_GetItem(args, 13)) : episode_length;
    (void)allow_omp;
    if (PyErr_Occurred()) return NULL;

    if (!PyArray_Check(vel_obj) || !PyArray_Check(off_obj)) {
        PyErr_SetString(PyExc_TypeError, "velocities and offsets must be NumPy float32 arrays");
        return NULL;
    }
    PyArrayObject* vel_arr = (PyArrayObject*)vel_obj;
    PyArrayObject* off_arr = (PyArrayObject*)off_obj;
    if (PyArray_TYPE(vel_arr) != NPY_FLOAT32 || PyArray_TYPE(off_arr) != NPY_FLOAT32 ||
        !PyArray_ISCONTIGUOUS(vel_arr) || !PyArray_ISCONTIGUOUS(off_arr) ||
        PyArray_SIZE(vel_arr) != PyArray_SIZE(off_arr)) {
        PyErr_SetString(PyExc_ValueError, "velocities and offsets must be contiguous float32 arrays of equal length");
        return NULL;
    }
    int N = (int)PyArray_SIZE(vel_arr);
    const float* velocities = (const float*)PyArray_DATA(vel_arr);
    const float* offsets = (const float*)PyArray_DATA(off_arr);

    double* comp_totals = NULL;
    double* comp_totals_raw = NULL;
    if (ct_obj != Py_None && PyArray_Check(ct_obj)) {
        PyArrayObject* a = (PyArrayObject*)ct_obj;
        if (PyArray_TYPE(a) == NPY_FLOAT64 && PyArray_ISCONTIGUOUS(a) && PyArray_SIZE(a) >= REWARD_COMPONENT_COUNT) {
            comp_totals = (double*)PyArray_DATA(a);
        }
    }
    if (ctr_obj != Py_None && PyArray_Check(ctr_obj)) {
        PyArrayObject* a = (PyArrayObject*)ctr_obj;
        if (PyArray_TYPE(a) == NPY_FLOAT64 && PyArray_ISCONTIGUOUS(a) && PyArray_SIZE(a) >= REWARD_COMPONENT_COUNT) {
            comp_totals_raw = (double*)PyArray_DATA(a);
        }
    }

    BbxEvalEpisodeResult res;
    memset(&res, 0, sizeof(res));
    res.final_goal_distance = INFINITY;
    res.col_step = -1;
    res.col_other_idx = -1;

    if (!env || N <= 0 || ego_action_idx < 0 || ego_action_idx >= env->active_agent_count || episode_length <= 0) {
        return bbx_build_eval_episode_return(&res);
    }

    int rand_free = bbx_drive_is_rand_free(env);
    int rc = 0;
    if (rand_free) {
        Py_BEGIN_ALLOW_THREADS
        rc = bbx_run_eval_episode_pdm_core(
            env, ego_action_idx, episode_length, should_end_on_done, report_interval,
            velocities, offsets, N, other_mode, horizon, target_speed_norm, pdm_episode_length,
            comp_totals, comp_totals_raw, &res, NULL);
        Py_END_ALLOW_THREADS
    } else {
        rc = bbx_run_eval_episode_pdm_core(
            env, ego_action_idx, episode_length, should_end_on_done, report_interval,
            velocities, offsets, N, other_mode, horizon, target_speed_norm, pdm_episode_length,
            comp_totals, comp_totals_raw, &res, NULL);
    }
    if (rc < 0) {
        PyErr_NoMemory();
        return NULL;
    }
    return bbx_build_eval_episode_return(&res);
}

typedef struct BbxBatchMapResult {
    int skipped;
    int alloc_err;
    int actual_map_id;
    int ego_action_idx;
    double map_time_s;
    double comp_totals[REWARD_COMPONENT_COUNT];
    double comp_totals_raw[REWARD_COMPONENT_COUNT];
    BbxEvalEpisodeResult ep;
    int has_ego_info;
    float log_completion_rate;
    float log_collision_rate;
    float log_offroad_rate;
    float log_episode_return;
    float log_score;
    float log_lane_alignment_rate;
    float log_lane_distance_count;
    float log_comfort_violations;
    float log_lane_aligned_steps;
    float log_lane_distance_avg;
    MapAsset* col_asset;
} BbxBatchMapResult;

typedef struct BbxBatchEvalCtx {
    Drive tmpl;
    const char* data_root;
    const char* split;
    const int* map_ids;
    const int* ego_ent_reqs;
    const int* order;
    int planner_mode;   // 0=CV, 1=IDM, 2=PDM
    float p_tv, p_mg, p_ht, p_am, p_dm;
    int traffic_mode;   // 0=CV, 1=IDM
    float t_tv, t_mg, t_ht, t_am, t_dm;
    int episode_length;
    int should_end_on_done;
    int report_interval;
    const float* pdm_vels;
    const float* pdm_offs;
    int pdm_N;
    int pdm_other_mode;
    int pdm_horizon;
    float pdm_target_speed_norm;
    int pdm_episode_length;
    BbxBatchMapResult* results;
    BbxWorkerArena* arenas;
} BbxBatchEvalCtx;

static void bbx_eval_batch_map_cb(int task_i, int worker_id, void* ctx_v) {
    BbxBatchEvalCtx* c = (BbxBatchEvalCtx*)ctx_v;
    BbxWorkerArena* ar = c->arenas ? &c->arenas[worker_id] : NULL;
    int orig_idx = c->order[task_i];
    BbxBatchMapResult* out = &c->results[orig_idx];
    double t0_ms = bbx_monotonic_ms();

    int map_id = c->map_ids[orig_idx];
    int ego_ent_req = c->ego_ent_reqs[orig_idx];
    out->actual_map_id = map_id;
    out->ep.final_goal_distance = INFINITY;
    out->ep.col_step = -1;
    out->ep.col_other_idx = -1;

    char map_file[4096];
    snprintf(map_file, sizeof(map_file), "%s/%s/map_%06d.bin", c->data_root, c->split, map_id);
    MapAsset* asset = map_asset_get_or_load(map_file);
    if (!asset) {
        out->skipped = 1;
        return;
    }

    Drive env = c->tmpl;
    env.ini_file = NULL;
    env.map_name = map_file;
    env.map_id = map_id;
    env.ego_entity_idx = ego_ent_req;
    env.num_agents = 0;  // match shared_with_assets -> set_active_agents (MAX_AGENTS cap)
    env.observations = NULL;
    env.map_asset = asset;  // takes ownership of caller ref
    env.entities = NULL;
    env.entities_borrowed = 0;
    if (ar != NULL && env.placeholder_agents == 0 && asset->num_entities > 0) {
        if (asset->num_entities > ar->env_entities_cap) {
            int ncap = asset->num_entities + (asset->num_entities >> 2);
            if (ncap < 2048) ncap = 2048;
            Entity* ep = (Entity*)realloc(ar->env_entities, (size_t)ncap * sizeof(Entity));
            if (ep) {
                ar->env_entities = ep;
                ar->env_entities_cap = ncap;
            }
        }
        if (ar->env_entities && ar->env_entities_cap >= asset->num_entities) {
            env.entities = ar->env_entities;
            env.entities_borrowed = 1;
        }
    }

    init(&env);
    if (!env.entities || env.active_agent_count <= 0) {
        env.map_name = NULL;
        if (env.entities) {
            c_close(&env);
        } else if (env.map_asset) {
            map_asset_release(env.map_asset);
        }
        out->skipped = 1;
        return;
    }

    int na = env.active_agent_count;
    env.num_agents = na;

    // Resolve requested ego entity index -> active agent slot (exact match to Evaluator._evaluate_map)
    int ego_action_idx = 0;
    if (ego_ent_req != 0) {
        ego_action_idx = -1;
        for (int a = 0; a < na; a++) {
            if (env.active_agent_indices[a] == ego_ent_req) {
                ego_action_idx = a;
                break;
            }
        }
        if (ego_action_idx < 0) {
            env.map_name = NULL;
            c_close(&env);
            out->skipped = 1;
            return;
        }
    }
    out->ego_action_idx = ego_action_idx;

    // Allocate lightweight per-agent scratch buffers (NO unused observations buffer!)
    // Stack fast path for na <= 128 (~12.8 KB), heap fallback for larger maps.
    float f_stack[128 * (2 + 1 + 2 * REWARD_COMPONENT_COUNT)];
    unsigned char b_stack[128 * 2];
    size_t f_need = (size_t)na * (size_t)(2 + 1 + 2 * REWARD_COMPONENT_COUNT);
    size_t b_need = (size_t)na * 2;
    float* f_buf = (na <= 128) ? f_stack : (float*)calloc(f_need, sizeof(float));
    unsigned char* b_buf = (na <= 128) ? b_stack : (unsigned char*)calloc(b_need, sizeof(unsigned char));
    if (!f_buf || !b_buf) {
        if (f_buf && f_buf != f_stack) free(f_buf);
        if (b_buf && b_buf != b_stack) free(b_buf);
        env.map_name = NULL;
        c_close(&env);
        out->alloc_err = 1;
        return;
    }
    if (na <= 128) {
        memset(f_buf, 0, f_need * sizeof(float));
        memset(b_buf, 0, b_need);
    }

    env.actions = f_buf;
    env.rewards = f_buf + (size_t)na * 2;
    env.reward_components = f_buf + (size_t)na * 3;
    env.reward_components_raw = f_buf + (size_t)na * (3 + REWARD_COMPONENT_COUNT);
    env.terminals = b_buf;
    env.truncations = b_buf + (size_t)na;

    // Reset with skip_observations=1
    env.skip_observations = 1;
    c_reset(&env);

    // Configure traffic agents first (exact order as Evaluator._evaluate_map)
    if (na > 1 && c->traffic_mode == MOVEMENT_IDM) {
        for (int a = 0; a < na; a++) {
            if (a == ego_action_idx) continue;
            int ent_idx = env.active_agent_indices[a];
            Entity* ent = &env.entities[ent_idx];
            int prev_m = ent->movement_mode;
            ent->movement_mode = MOVEMENT_IDM;
            ent->idm_target_velocity = c->t_tv;
            if (prev_m != MOVEMENT_IDM || ent->route_size == 0) {
                build_route_for_agent(&env, ent_idx);
            }
        }
        env.idm_min_gap = c->t_mg;
        env.idm_headway_time = c->t_ht;
        env.idm_accel_max = c->t_am;
        env.idm_decel_max = c->t_dm;
    }

    // Configure ego agent second and run episode
    int rc = 0;
    if (c->planner_mode == 2) {
        int ego_ent = env.active_agent_indices[ego_action_idx];
        Entity* ego = &env.entities[ego_ent];
        int prev_m = ego->movement_mode;
        ego->movement_mode = MOVEMENT_IDM;
        if (prev_m != MOVEMENT_IDM || ego->route_size == 0) {
            build_route_for_agent(&env, ego_ent);
        }
        env.idm_min_gap = c->p_mg;
        env.idm_headway_time = c->p_ht;
        env.idm_accel_max = c->p_am;
        env.idm_decel_max = c->p_dm;
        rc = bbx_run_eval_episode_pdm_core(
            &env, ego_action_idx, c->episode_length, c->should_end_on_done, c->report_interval,
            c->pdm_vels, c->pdm_offs, c->pdm_N, c->pdm_other_mode, c->pdm_horizon,
            c->pdm_target_speed_norm, c->pdm_episode_length,
            out->comp_totals, out->comp_totals_raw, &out->ep, ar);
    } else {
        if (c->planner_mode == 1) {
            int ego_ent = env.active_agent_indices[ego_action_idx];
            Entity* ego = &env.entities[ego_ent];
            int prev_m = ego->movement_mode;
            ego->movement_mode = MOVEMENT_IDM;
            ego->idm_target_velocity = c->p_tv;
            if (prev_m != MOVEMENT_IDM || ego->route_size == 0) {
                build_route_for_agent(&env, ego_ent);
            }
            env.idm_min_gap = c->p_mg;
            env.idm_headway_time = c->p_ht;
            env.idm_accel_max = c->p_am;
            env.idm_decel_max = c->p_dm;
        }
        bbx_run_eval_episode_c_native_core(
            &env, ego_action_idx, c->episode_length, c->should_end_on_done, c->report_interval,
            out->comp_totals, out->comp_totals_raw, &out->ep);
    }
    if (rc < 0) out->alloc_err = 1;

    // Extract ego_info matching Evaluator._finalize_c_episode_result bit-for-bit
    int vec_log_nonempty = (out->ep.has_vec_log && env.log.n >= (float)env.num_agents);
    if (vec_log_nonempty) {
        if (ego_action_idx == 0) {
            Log agg = env.log;
            int nkeys = (int)(sizeof(Log) / sizeof(float));
            float inv_n = agg.n;
            for (int k = 0; k < nkeys; k++) {
                ((float*)&agg)[k] /= inv_n;
            }
            out->has_ego_info = 1;
            out->log_completion_rate = agg.completion_rate;
            out->log_collision_rate = agg.collision_rate;
            out->log_offroad_rate = agg.offroad_rate;
            out->log_episode_return = agg.episode_return;
            out->log_score = agg.score;
            out->log_lane_alignment_rate = agg.lane_alignment_rate;
            out->log_lane_distance_count = agg.lane_distance_count;
            out->log_comfort_violations = agg.comfort_violations;
            out->log_lane_aligned_steps = agg.lane_aligned_steps;
            out->log_lane_distance_avg = (agg.lane_distance_count > 0.0f) ? (agg.lane_distance_avg / agg.lane_distance_count) : 0.0f;
        } else {
            // Exact parity with evaluator.py:487: len(infos)==1 <= ego_agent_idx -> ego_info=infos (list, not dict)
            out->has_ego_info = 0;
        }
    } else {
        const Log* alog = &env.logs[ego_action_idx];
        const Entity* ego = &env.entities[env.active_agent_indices[ego_action_idx]];
        out->has_ego_info = 1;
        out->log_completion_rate = (ego->goals_sampled_this_episode > 0.0f)
            ? (ego->goals_reached_this_episode / ego->goals_sampled_this_episode) : 0.0f;
        out->log_collision_rate = alog->collision_rate;
        out->log_offroad_rate = alog->offroad_rate;
        out->log_episode_return = alog->episode_return;
        out->log_score = -1.0f;  // vec_get_agent_log does not populate "score"
        out->log_lane_alignment_rate = alog->lane_alignment_rate;
        out->log_lane_distance_count = alog->lane_distance_count;
        out->log_comfort_violations = alog->comfort_violations;
        out->log_lane_aligned_steps = alog->lane_aligned_steps;
        out->log_lane_distance_avg = (alog->lane_distance_count > 0.0f) ? (alog->lane_distance_avg / alog->lane_distance_count) : 0.0f;
    }

    if (out->ep.had_collision && out->ep.col_valid_rows && env.map_asset) {
        out->col_asset = map_asset_retain(env.map_asset);
    }

    env.map_name = NULL;
    c_close(&env);
    if (f_buf != f_stack) free(f_buf);
    if (b_buf != b_stack) free(b_buf);
    out->map_time_s = (bbx_monotonic_ms() - t0_ms) * 1e-3;
}

typedef struct BbxLptItem {
    int orig_idx;
    off_t fsize;
} BbxLptItem;

static int bbx_lpt_cmp(const void* a, const void* b) {
    const BbxLptItem* pa = (const BbxLptItem*)a;
    const BbxLptItem* pb = (const BbxLptItem*)b;
    if (pa->fsize > pb->fsize) return -1;
    if (pa->fsize < pb->fsize) return 1;
    return (pa->orig_idx < pb->orig_idx) ? -1 : ((pa->orig_idx > pb->orig_idx) ? 1 : 0);
}

static PyObject* bbx_build_road_lanes_from_asset(const MapAsset* asset) {
    PyObject* lanes = PyList_New(0);
    if (!lanes || !asset) return lanes;
    if (bbx_init_lazy_types() < 0) {
        Py_DECREF(lanes);
        return NULL;
    }
    PyObject* k_type = PyUnicode_InternFromString("type");
    PyObject* k_tx = PyUnicode_InternFromString("traj_x");
    PyObject* k_ty = PyUnicode_InternFromString("traj_y");
    PyObject* v_lane = PyLong_FromLong(ROAD_LANE);
    if (!k_type || !k_tx || !k_ty || !v_lane) {
        Py_XDECREF(k_type); Py_XDECREF(k_tx); Py_XDECREF(k_ty); Py_XDECREF(v_lane);
        Py_DECREF(lanes);
        return NULL;
    }
    for (int i = asset->num_objects; i < asset->num_entities; i++) {
        const Entity* e = &asset->template_entities[i];
        if (e->type != ROAD_LANE || e->array_size < 2 || !e->traj_x || !e->traj_y) continue;
        PyObject* d = PyDict_New();
        PyObject* tx = bbx_float_list_new_asset(e->traj_x, e->array_size, (MapAsset*)asset);
        PyObject* ty = bbx_float_list_new_asset(e->traj_y, e->array_size, (MapAsset*)asset);
        if (!d || !tx || !ty ||
            PyDict_SetItem(d, k_type, v_lane) < 0 ||
            PyDict_SetItem(d, k_tx, tx) < 0 ||
            PyDict_SetItem(d, k_ty, ty) < 0 ||
            PyList_Append(lanes, d) < 0) {
            Py_XDECREF(d); Py_XDECREF(tx); Py_XDECREF(ty);
            Py_DECREF(k_type); Py_DECREF(k_tx); Py_DECREF(k_ty); Py_DECREF(v_lane);
            Py_DECREF(lanes);
            return NULL;
        }
        Py_DECREF(tx);
        Py_DECREF(ty);
        Py_DECREF(d);
    }
    Py_DECREF(k_type);
    Py_DECREF(k_tx);
    Py_DECREF(k_ty);
    Py_DECREF(v_lane);
    return lanes;
}

// Args (24 positional + **drive_kwargs):
//   (map_ids, ego_ent_reqs, num_workers,
//    planner_mode, p_tv, p_mg, p_ht, p_am, p_dm,
//    traffic_mode, t_tv, t_mg, t_ht, t_am, t_dm,
//    episode_length, should_end_on_done, report_interval,
//    pdm_vels, pdm_offs, pdm_other_mode, pdm_horizon, pdm_target_speed_norm, pdm_episode_length)
static PyObject* eval_maps_batch(PyObject* self, PyObject* args, PyObject* kwargs) {
    (void)self;
    if (PyTuple_Size(args) != 24) {
        PyErr_SetString(PyExc_TypeError, "eval_maps_batch requires 24 positional arguments");
        return NULL;
    }
    PyObject* mids_seq = bbx_sequence_fast(PyTuple_GetItem(args, 0), "map_ids must be a sequence");
    if (!mids_seq) return NULL;
    PyObject* egos_seq = bbx_sequence_fast(PyTuple_GetItem(args, 1), "ego_ent_reqs must be a sequence");
    if (!egos_seq) { Py_DECREF(mids_seq); return NULL; }

    Py_ssize_t n_maps_ss = PySequence_Fast_GET_SIZE(mids_seq);
    if (PySequence_Fast_GET_SIZE(egos_seq) != n_maps_ss) {
        Py_DECREF(mids_seq); Py_DECREF(egos_seq);
        PyErr_SetString(PyExc_ValueError, "map_ids and ego_ent_reqs must have equal length");
        return NULL;
    }
    int n_maps = (int)n_maps_ss;
    if (n_maps == 0) {
        Py_DECREF(mids_seq); Py_DECREF(egos_seq);
        return PyList_New(0);
    }

    int num_workers = (int)PyLong_AsLong(PyTuple_GetItem(args, 2));
    int planner_mode = (int)PyLong_AsLong(PyTuple_GetItem(args, 3));
    float p_tv = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 4));
    float p_mg = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 5));
    float p_ht = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 6));
    float p_am = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 7));
    float p_dm = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 8));
    int traffic_mode = (int)PyLong_AsLong(PyTuple_GetItem(args, 9));
    float t_tv = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 10));
    float t_mg = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 11));
    float t_ht = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 12));
    float t_am = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 13));
    float t_dm = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 14));
    int episode_length = (int)PyLong_AsLong(PyTuple_GetItem(args, 15));
    int should_end_on_done = (int)PyLong_AsLong(PyTuple_GetItem(args, 16));
    int report_interval = (int)PyLong_AsLong(PyTuple_GetItem(args, 17));
    PyObject* vel_obj = PyTuple_GetItem(args, 18);
    PyObject* off_obj = PyTuple_GetItem(args, 19);
    int pdm_other_mode = (int)PyLong_AsLong(PyTuple_GetItem(args, 20));
    int pdm_horizon = (int)PyLong_AsLong(PyTuple_GetItem(args, 21));
    float pdm_target_speed_norm = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 22));
    int pdm_episode_length = (int)PyLong_AsLong(PyTuple_GetItem(args, 23));
    if (PyErr_Occurred()) {
        Py_DECREF(mids_seq); Py_DECREF(egos_seq);
        return NULL;
    }

    const float* pdm_vels = NULL;
    const float* pdm_offs = NULL;
    int pdm_N = 0;
    if (planner_mode == 2) {
        if (!PyArray_Check(vel_obj) || !PyArray_Check(off_obj)) {
            Py_DECREF(mids_seq); Py_DECREF(egos_seq);
            PyErr_SetString(PyExc_TypeError, "PDM velocities and offsets must be float32 NumPy arrays");
            return NULL;
        }
        PyArrayObject* va = (PyArrayObject*)vel_obj;
        PyArrayObject* oa = (PyArrayObject*)off_obj;
        if (PyArray_TYPE(va) != NPY_FLOAT32 || PyArray_TYPE(oa) != NPY_FLOAT32 ||
            !PyArray_ISCONTIGUOUS(va) || !PyArray_ISCONTIGUOUS(oa) ||
            PyArray_SIZE(va) != PyArray_SIZE(oa) || PyArray_SIZE(va) <= 0) {
            Py_DECREF(mids_seq); Py_DECREF(egos_seq);
            PyErr_SetString(PyExc_ValueError, "PDM velocities and offsets must be non-empty contiguous float32 arrays of equal length");
            return NULL;
        }
        pdm_N = (int)PyArray_SIZE(va);
        pdm_vels = (const float*)PyArray_DATA(va);
        pdm_offs = (const float*)PyArray_DATA(oa);
    }

    BbxBatchEvalCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    char* split = NULL;
    char* data_root = NULL;
    if (bbx_unpack_drive_common_kwargs(&ctx.tmpl, kwargs, &split, &data_root) < 0) {
        free(ctx.tmpl.ini_file);
        Py_DECREF(mids_seq); Py_DECREF(egos_seq);
        return NULL;
    }
    free(ctx.tmpl.ini_file);
    ctx.tmpl.ini_file = NULL;

    int* map_ids_c = (int*)malloc((size_t)n_maps * sizeof(int));
    int* ego_reqs_c = (int*)malloc((size_t)n_maps * sizeof(int));
    int* order_c = (int*)malloc((size_t)n_maps * sizeof(int));
    BbxBatchMapResult* results = (BbxBatchMapResult*)calloc((size_t)n_maps, sizeof(BbxBatchMapResult));
    if (!map_ids_c || !ego_reqs_c || !order_c || !results) {
        free(map_ids_c); free(ego_reqs_c); free(order_c); free(results);
        free(split); free(data_root);
        Py_DECREF(mids_seq); Py_DECREF(egos_seq);
        return PyErr_NoMemory();
    }

    PyObject** m_items = PySequence_Fast_ITEMS(mids_seq);
    PyObject** e_items = PySequence_Fast_ITEMS(egos_seq);
    for (int i = 0; i < n_maps; i++) {
        map_ids_c[i] = (int)PyLong_AsLong(m_items[i]);
        ego_reqs_c[i] = (int)PyLong_AsLong(e_items[i]);
        order_c[i] = i;
    }
    Py_DECREF(mids_seq);
    Py_DECREF(egos_seq);
    if (PyErr_Occurred()) {
        free(map_ids_c); free(ego_reqs_c); free(order_c); free(results);
        free(split); free(data_root);
        return NULL;
    }

    if (num_workers < 1) num_workers = 1;
    if (num_workers > 128) num_workers = 128;
    if (!bbx_drive_is_rand_free(&ctx.tmpl)) num_workers = 1;

    // LPT order by .bin file size when running in parallel (eliminates heavy-map tail stragglers)
    if (num_workers > 1 && n_maps > num_workers) {
        BbxLptItem* lpt = (BbxLptItem*)malloc((size_t)n_maps * sizeof(BbxLptItem));
        if (lpt) {
            Py_BEGIN_ALLOW_THREADS
            for (int i = 0; i < n_maps; i++) {
                char mf[4096];
                struct stat st;
                snprintf(mf, sizeof(mf), "%s/%s/map_%06d.bin", data_root, split, map_ids_c[i]);
                lpt[i].orig_idx = i;
                lpt[i].fsize = (stat(mf, &st) == 0) ? st.st_size : 0;
            }
            qsort(lpt, (size_t)n_maps, sizeof(BbxLptItem), bbx_lpt_cmp);
            for (int i = 0; i < n_maps; i++) order_c[i] = lpt[i].orig_idx;
            Py_END_ALLOW_THREADS
            free(lpt);
        }
    }

    ctx.data_root = data_root;
    ctx.split = split;
    ctx.map_ids = map_ids_c;
    ctx.ego_ent_reqs = ego_reqs_c;
    ctx.order = order_c;
    ctx.planner_mode = planner_mode;
    ctx.p_tv = p_tv; ctx.p_mg = p_mg; ctx.p_ht = p_ht; ctx.p_am = p_am; ctx.p_dm = p_dm;
    ctx.traffic_mode = traffic_mode;
    ctx.t_tv = t_tv; ctx.t_mg = t_mg; ctx.t_ht = t_ht; ctx.t_am = t_am; ctx.t_dm = t_dm;
    ctx.episode_length = episode_length;
    ctx.should_end_on_done = should_end_on_done;
    ctx.report_interval = report_interval;
    ctx.pdm_vels = pdm_vels;
    ctx.pdm_offs = pdm_offs;
    ctx.pdm_N = pdm_N;
    ctx.pdm_other_mode = pdm_other_mode;
    ctx.pdm_horizon = pdm_horizon;
    ctx.pdm_target_speed_norm = pdm_target_speed_norm;
    ctx.pdm_episode_length = pdm_episode_length;
    ctx.results = results;

    int n_arenas = (num_workers < n_maps) ? num_workers : n_maps;
    if (n_arenas < 1) n_arenas = 1;
    BbxWorkerArena* arenas = (BbxWorkerArena*)calloc((size_t)n_arenas, sizeof(BbxWorkerArena));
    ctx.arenas = arenas;

    if (bbx_drive_is_rand_free(&ctx.tmpl)) {
        Py_BEGIN_ALLOW_THREADS
        bbx_drive_parallel_for_tid(n_maps, num_workers, bbx_eval_batch_map_cb, &ctx);
        Py_END_ALLOW_THREADS
    } else {
        for (int i = 0; i < n_maps; i++) {
            bbx_eval_batch_map_cb(i, 0, &ctx);
        }
    }
    if (arenas) {
        for (int w = 0; w < n_arenas; w++) {
            bbx_worker_arena_free(&arenas[w]);
        }
        free(arenas);
    }

    int any_oom = 0;
    for (int i = 0; i < n_maps; i++) {
        if (results[i].alloc_err) any_oom = 1;
    }

    PyObject* py_list = any_oom ? NULL : PyList_New(n_maps);
    if (!py_list) {
        for (int i = 0; i < n_maps; i++) {
            if (results[i].col_asset) map_asset_release(results[i].col_asset);
        }
        free(map_ids_c); free(ego_reqs_c); free(order_c); free(results);
        free(split); free(data_root);
        return any_oom ? PyErr_NoMemory() : NULL;
    }

    for (int i = 0; i < n_maps; i++) {
        BbxBatchMapResult* r = &results[i];
        if (r->skipped) {
            if (r->col_asset) { map_asset_release(r->col_asset); r->col_asset = NULL; }
            Py_INCREF(Py_None);
            PyList_SET_ITEM(py_list, i, Py_None);
            continue;
        }
        PyObject* ep_obj = bbx_build_eval_episode_return(&r->ep);
        PyObject* comp_list = PyList_New(REWARD_COMPONENT_COUNT);
        PyObject* comp_raw_list = PyList_New(REWARD_COMPONENT_COUNT);
        if (!ep_obj || !comp_list || !comp_raw_list) {
            Py_XDECREF(ep_obj); Py_XDECREF(comp_list); Py_XDECREF(comp_raw_list);
            for (int k = i; k < n_maps; k++) if (results[k].col_asset) map_asset_release(results[k].col_asset);
            Py_DECREF(py_list);
            free(map_ids_c); free(ego_reqs_c); free(order_c); free(results);
            free(split); free(data_root);
            return NULL;
        }
        for (int c = 0; c < REWARD_COMPONENT_COUNT; c++) {
            PyList_SET_ITEM(comp_list, c, PyFloat_FromDouble(r->comp_totals[c]));
            PyList_SET_ITEM(comp_raw_list, c, PyFloat_FromDouble(r->comp_totals_raw[c]));
        }
        PyObject* log_obj;
        if (r->has_ego_info) {
            log_obj = Py_BuildValue(
                "(ffffffffff)",
                r->log_completion_rate, r->log_collision_rate, r->log_offroad_rate,
                r->log_episode_return, r->log_score, r->log_lane_alignment_rate,
                r->log_lane_distance_count, r->log_comfort_violations,
                r->log_lane_aligned_steps, r->log_lane_distance_avg);
        } else {
            Py_INCREF(Py_None);
            log_obj = Py_None;
        }
        PyObject* lanes_obj;
        if (r->col_asset) {
            lanes_obj = bbx_build_road_lanes_from_asset(r->col_asset);
            map_asset_release(r->col_asset);
            r->col_asset = NULL;
        } else {
            Py_INCREF(Py_None);
            lanes_obj = Py_None;
        }
        if (!log_obj || !lanes_obj) {
            Py_DECREF(ep_obj); Py_DECREF(comp_list); Py_DECREF(comp_raw_list);
            Py_XDECREF(log_obj); Py_XDECREF(lanes_obj);
            for (int k = i + 1; k < n_maps; k++) if (results[k].col_asset) map_asset_release(results[k].col_asset);
            Py_DECREF(py_list);
            free(map_ids_c); free(ego_reqs_c); free(order_c); free(results);
            free(split); free(data_root);
            return NULL;
        }
        PyObject* item = PyTuple_New(8);
        PyTuple_SET_ITEM(item, 0, PyLong_FromLong(r->actual_map_id));
        PyTuple_SET_ITEM(item, 1, PyLong_FromLong(r->ego_action_idx));
        PyTuple_SET_ITEM(item, 2, PyFloat_FromDouble(r->map_time_s));
        PyTuple_SET_ITEM(item, 3, ep_obj);
        PyTuple_SET_ITEM(item, 4, comp_list);
        PyTuple_SET_ITEM(item, 5, comp_raw_list);
        PyTuple_SET_ITEM(item, 6, log_obj);
        PyTuple_SET_ITEM(item, 7, lanes_obj);
        PyList_SET_ITEM(py_list, i, item);
    }

    free(map_ids_c);
    free(ego_reqs_c);
    free(order_c);
    free(results);
    free(split);
    free(data_root);
    return py_list;
}

// Fill out_speeds[0..min(active_agent_count, len)-1] with sqrt(vx^2 + vy^2) for sub-env env_idx.
static PyObject* vec_get_active_agent_speeds(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) != 3) {
        PyErr_SetString(PyExc_TypeError, "vec_get_active_agent_speeds requires (vec_handle, env_idx, out_speeds)");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int env_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
    if (PyErr_Occurred()) return NULL;
    PyObject* out_obj = PyTuple_GetItem(args, 2);
    if (!PyArray_Check(out_obj)) {
        PyErr_SetString(PyExc_TypeError, "out_speeds must be a NumPy array");
        return NULL;
    }
    PyArrayObject* out_arr = (PyArrayObject*)out_obj;
    if (PyArray_TYPE(out_arr) != NPY_FLOAT32 || !PyArray_ISCONTIGUOUS(out_arr)) {
        PyErr_SetString(PyExc_ValueError, "out_speeds must be contiguous float32");
        return NULL;
    }
    if (env_idx < 0 || env_idx >= vec->num_envs || !vec->envs[env_idx]) {
        return PyLong_FromLong(0);
    }
    Drive* env = (Drive*)vec->envs[env_idx];
    float* dst = (float*)PyArray_DATA(out_arr);
    int cap = (int)PyArray_SIZE(out_arr);
    int n = (env->active_agent_count < cap) ? env->active_agent_count : cap;
    for (int i = 0; i < n; i++) {
        int ent_idx = env->active_agent_indices[i];
        const Entity* e = &env->entities[ent_idx];
        dst[i] = sqrtf(e->vx * e->vx + e->vy * e->vy);
    }
    return PyLong_FromLong(n);
}

// Return minimal list of ROAD_LANE dicts [{"type": 4, "traj_x": [...], "traj_y": [...]}]
// for collision_classifier.is_at_fault() (called at most once per map on collision).
static PyObject* vec_get_road_lanes(PyObject* self, PyObject* args) {
    if (PyTuple_Size(args) < 1 || PyTuple_Size(args) > 2) {
        PyErr_SetString(PyExc_TypeError, "vec_get_road_lanes requires (vec_handle[, env_idx])");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int env_idx = (PyTuple_Size(args) == 2) ? (int)PyLong_AsLong(PyTuple_GetItem(args, 1)) : 0;
    if (PyErr_Occurred()) return NULL;
    if (env_idx < 0 || env_idx >= vec->num_envs || !vec->envs[env_idx]) {
        return PyList_New(0);
    }
    Drive* env = (Drive*)vec->envs[env_idx];
    PyObject* lanes = PyList_New(0);
    for (int i = env->num_objects; i < env->num_entities; i++) {
        const Entity* e = &env->entities[i];
        if (e->type != ROAD_LANE || e->array_size < 2) continue;
        PyObject* d = PyDict_New();
        PyObject* t_obj = PyLong_FromLong(ROAD_LANE);
        PyDict_SetItemString(d, "type", t_obj);
        Py_DECREF(t_obj);
        PyObject* tx = PyList_New(e->array_size);
        PyObject* ty = PyList_New(e->array_size);
        for (int k = 0; k < e->array_size; k++) {
            PyList_SET_ITEM(tx, k, PyFloat_FromDouble((double)e->traj_x[k]));
            PyList_SET_ITEM(ty, k, PyFloat_FromDouble((double)e->traj_y[k]));
        }
        PyDict_SetItemString(d, "traj_x", tx);
        PyDict_SetItemString(d, "traj_y", ty);
        Py_DECREF(tx);
        Py_DECREF(ty);
        PyList_Append(lanes, d);
        Py_DECREF(d);
    }
    return lanes;
}

// Fast C-native multi-rollout loop for pure-C planners (IDM / constant velocity)
// that do not consume observations. Skips compute_observations(), resets serially
// in exact vec_reset seed order, and runs per-map c_step loops in parallel via
// OpenMP whenever c_step is strictly rand()-free.
typedef struct BbxRolloutDetCtx {
    VecEnv *vec;
    const int *env_offsets;
    int max_agents_out;
    int out_R;
    int out_S;
    int sim_steps;
    int num_rollouts;
    int movement_mode;
    float idm_tv;
    float idm_min_gap;
    float idm_headway;
    float idm_accel;
    float idm_decel;
    float *x_out;
    float *y_out;
    float *z_out;
    float *h_out;
    int *id_out;
    uint8_t *valid_out;
    int valid_R;
} BbxRolloutDetCtx;

static inline void bbx_fill_valid_row(const float *xs, uint8_t *vs, int sim_steps) {
    if (sim_steps <= 0) return;
    float x0 = xs[0];
    uint8_t ok = (!isfinite(x0) || x0 < -9000.0f) ? 0u : 1u;
    vs[0] = ok;
    for (int s = 1; s < sim_steps; s++) {
        if (ok) {
            float v = xs[s];
            if (!isfinite(v) || v < -9000.0f || fabsf(v - x0) > 5000.0f) ok = 0u;
        }
        vs[s] = ok;
    }
}

static void bbx_rollout_det_prep_cb(int e, void *ctx_v) {
    BbxRolloutDetCtx *c = (BbxRolloutDetCtx *)ctx_v;
    Drive *env = (Drive *)c->vec->envs[e];
    if (!env) return;

    c_reset(env);
    if (c->movement_mode == MOVEMENT_IDM) {
        env->idm_min_gap = c->idm_min_gap;
        env->idm_headway_time = c->idm_headway;
        env->idm_accel_max = c->idm_accel;
        env->idm_decel_max = c->idm_decel;
        for (int a = 0; a < env->active_agent_count; a++) {
            int agent_idx = env->active_agent_indices[a];
            Entity *ent = &env->entities[agent_idx];
            int prev_mode = ent->movement_mode;
            ent->movement_mode = MOVEMENT_IDM;
            ent->idm_target_velocity = c->idm_tv;
            if (prev_mode != MOVEMENT_IDM || ent->route_size == 0) {
                build_route_for_agent(env, agent_idx);
            }
        }
    } else if (c->movement_mode == 0) {
        for (int a = 0; a < env->active_agent_count; a++) {
            int agent_idx = env->active_agent_indices[a];
            env->entities[agent_idx].movement_mode = MOVEMENT_DYNAMICS;
        }
    }
    if (env->actions && env->active_agent_count > 0) {
        size_t act_bytes = (env->action_type == 1)
            ? (size_t)env->active_agent_count * 2 * sizeof(float)
            : (size_t)env->active_agent_count * sizeof(int);
        memset(env->actions, 0, act_bytes);
    }
}

static void bbx_rollout_det_sim_cb(int e, void *ctx_v) {
    BbxRolloutDetCtx *c = (BbxRolloutDetCtx *)ctx_v;
    Drive *env = (Drive *)c->vec->envs[e];
    if (!env) return;

    int base = c->env_offsets[e];
    int na = env->active_agent_count;
    int limit = (base + na <= c->max_agents_out) ? na : (c->max_agents_out - base);
    if (limit < 0) limit = 0;

    int out_R = c->out_R;
    int out_S = c->out_S;
    int sim_steps = c->sim_steps;
    int num_rollouts = c->num_rollouts;
    float *x_out = c->x_out;
    float *y_out = c->y_out;
    float *z_out = c->z_out;
    float *h_out = c->h_out;
    int *id_out = c->id_out;
    uint8_t *valid_out = c->valid_out;
    int valid_R = c->valid_R;

    for (int s = 0; s < sim_steps; s++) {
        float wmx = env->world_mean_x;
        float wmy = env->world_mean_y;
        for (int a = 0; a < limit; a++) {
            int agent_idx = env->active_agent_indices[a];
            const Entity *ag = &env->entities[agent_idx];
            size_t dst = ((size_t)(base + a) * (size_t)out_R) * (size_t)out_S + (size_t)s;
            if (ag->removed) {
                x_out[dst] = -10000.0f;
                y_out[dst] = -10000.0f;
                z_out[dst] = 0.0f;
                h_out[dst] = 0.0f;
                id_out[dst] = get_track_id_or_placeholder(env, agent_idx);
            } else {
                x_out[dst] = ag->x + wmx;
                y_out[dst] = ag->y + wmy;
                z_out[dst] = ag->z;
                h_out[dst] = ag->heading;
                id_out[dst] = get_track_id_or_placeholder(env, agent_idx);
            }
        }
        c_step(env);
    }

    size_t s_fbytes = (size_t)sim_steps * sizeof(float);
    size_t s_ibytes = (size_t)sim_steps * sizeof(int);
    size_t s_bbytes = (size_t)sim_steps * sizeof(uint8_t);
    for (int a = 0; a < limit; a++) {
        size_t src = ((size_t)(base + a) * (size_t)out_R) * (size_t)out_S;
        size_t vsrc = ((size_t)(base + a) * (size_t)valid_R) * (size_t)out_S;
        if (valid_out) {
            bbx_fill_valid_row(x_out + src, valid_out + vsrc, sim_steps);
        }
        if (num_rollouts > 1) {
            const float *xp = x_out + src;
            const float *yp = y_out + src;
            const float *zp = z_out + src;
            const float *hp = h_out + src;
            const int *ip = id_out + src;
            const uint8_t *vp = (valid_out && valid_R > 1) ? (valid_out + vsrc) : NULL;
            for (int r = 1; r < num_rollouts; r++) {
                size_t roff = (size_t)r * (size_t)out_S;
                memcpy(x_out + src + roff, xp, s_fbytes);
                memcpy(y_out + src + roff, yp, s_fbytes);
                memcpy(z_out + src + roff, zp, s_fbytes);
                memcpy(h_out + src + roff, hp, s_fbytes);
                memcpy(id_out + src + roff, ip, s_ibytes);
                if (vp) memcpy(valid_out + vsrc + roff, vp, s_bbytes);
            }
        }
    }
}

// Args:
//   (vec_handle, sim_steps, num_rollouts, movement_mode,
//    idm_target_velocity, idm_min_gap, idm_headway_time, idm_accel_max, idm_decel_max,
//    seed, x_out, y_out, z_out, heading_out, id_out [, num_workers [, valid_out]])
// Output arrays must be C-contiguous with shape (total_agents, num_rollouts, sim_steps).
static PyObject* vec_rollout_c_native(PyObject* self, PyObject* args) {
    (void)self;
    Py_ssize_t nargs = PyTuple_Size(args);
    if (nargs < 15 || nargs > 17) {
        PyErr_SetString(PyExc_TypeError, "vec_rollout_c_native requires 15 to 17 arguments");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    long sim_steps_l = PyLong_AsLong(PyTuple_GetItem(args, 1));
    if (sim_steps_l == -1 && PyErr_Occurred()) return NULL;
    long num_rollouts_l = PyLong_AsLong(PyTuple_GetItem(args, 2));
    if (num_rollouts_l == -1 && PyErr_Occurred()) return NULL;
    long movement_mode_l = PyLong_AsLong(PyTuple_GetItem(args, 3));
    if (movement_mode_l == -1 && PyErr_Occurred()) return NULL;
    double idm_tv_d = PyFloat_AsDouble(PyTuple_GetItem(args, 4));
    if (idm_tv_d == -1.0 && PyErr_Occurred()) return NULL;
    double idm_min_gap_d = PyFloat_AsDouble(PyTuple_GetItem(args, 5));
    if (idm_min_gap_d == -1.0 && PyErr_Occurred()) return NULL;
    double idm_headway_d = PyFloat_AsDouble(PyTuple_GetItem(args, 6));
    if (idm_headway_d == -1.0 && PyErr_Occurred()) return NULL;
    double idm_accel_d = PyFloat_AsDouble(PyTuple_GetItem(args, 7));
    if (idm_accel_d == -1.0 && PyErr_Occurred()) return NULL;
    double idm_decel_d = PyFloat_AsDouble(PyTuple_GetItem(args, 8));
    if (idm_decel_d == -1.0 && PyErr_Occurred()) return NULL;
    long seed_l = PyLong_AsLong(PyTuple_GetItem(args, 9));
    if (seed_l == -1 && PyErr_Occurred()) return NULL;

    if (sim_steps_l < 0 || sim_steps_l > INT_MAX ||
        num_rollouts_l < 0 || num_rollouts_l > INT_MAX ||
        movement_mode_l < INT_MIN || movement_mode_l > INT_MAX ||
        seed_l < INT_MIN || seed_l > INT_MAX) {
        PyErr_SetString(
            PyExc_ValueError,
            "sim_steps and num_rollouts must be non-negative 32-bit ints; movement_mode and seed must fit in 32-bit int");
        return NULL;
    }

    int sim_steps = (int)sim_steps_l;
    int num_rollouts = (int)num_rollouts_l;
    int movement_mode = (int)movement_mode_l;
    float idm_tv = (float)idm_tv_d;
    float idm_min_gap = (float)idm_min_gap_d;
    float idm_headway = (float)idm_headway_d;
    float idm_accel = (float)idm_accel_d;
    float idm_decel = (float)idm_decel_d;
    int seed = (int)seed_l;

    int num_workers = (vec->num_workers > 1) ? vec->num_workers : 1;
    if (nargs >= 16) {
        PyObject *nw_obj = PyTuple_GetItem(args, 15);
        if (nw_obj && nw_obj != Py_None) {
            long nw_l = PyLong_AsLong(nw_obj);
            if (nw_l == -1 && PyErr_Occurred()) return NULL;
            if (nw_l >= 1) {
                num_workers = (nw_l > 128) ? 128 : (int)nw_l;
            }
        }
    }

    PyObject* x_obj = PyTuple_GetItem(args, 10);
    PyObject* y_obj = PyTuple_GetItem(args, 11);
    PyObject* z_obj = PyTuple_GetItem(args, 12);
    PyObject* h_obj = PyTuple_GetItem(args, 13);
    PyObject* id_obj = PyTuple_GetItem(args, 14);
    if (!PyArray_Check(x_obj) || !PyArray_Check(y_obj) || !PyArray_Check(z_obj) ||
        !PyArray_Check(h_obj) || !PyArray_Check(id_obj)) {
        PyErr_SetString(PyExc_TypeError, "Output buffers must be NumPy arrays");
        return NULL;
    }

    PyArrayObject* x_arr = (PyArrayObject*)x_obj;
    PyArrayObject* y_arr = (PyArrayObject*)y_obj;
    PyArrayObject* z_arr = (PyArrayObject*)z_obj;
    PyArrayObject* h_arr = (PyArrayObject*)h_obj;
    PyArrayObject* id_arr = (PyArrayObject*)id_obj;

    PyArrayObject* all_arrs[5] = {x_arr, y_arr, z_arr, h_arr, id_arr};
    const int expected_types[5] = {NPY_FLOAT32, NPY_FLOAT32, NPY_FLOAT32, NPY_FLOAT32, NPY_INT32};
    const char* arr_names[5] = {"x_out", "y_out", "z_out", "heading_out", "id_out"};
    for (int i = 0; i < 5; i++) {
        if (!PyArray_ISCONTIGUOUS(all_arrs[i])) {
            PyErr_Format(PyExc_ValueError, "%s must be C-contiguous", arr_names[i]);
            return NULL;
        }
        if (!PyArray_ISWRITEABLE(all_arrs[i])) {
            PyErr_Format(PyExc_ValueError, "%s must be writeable", arr_names[i]);
            return NULL;
        }
        if (PyArray_NDIM(all_arrs[i]) != 3) {
            PyErr_Format(PyExc_ValueError, "%s must be a 3D array, got %dD",
                         arr_names[i], PyArray_NDIM(all_arrs[i]));
            return NULL;
        }
        if (PyArray_TYPE(all_arrs[i]) != expected_types[i]) {
            PyErr_Format(PyExc_ValueError, "%s must have dtype %s",
                         arr_names[i], (expected_types[i] == NPY_INT32) ? "int32" : "float32");
            return NULL;
        }
        if (i > 0 && (PyArray_DIM(all_arrs[i], 0) != PyArray_DIM(x_arr, 0) ||
                      PyArray_DIM(all_arrs[i], 1) != PyArray_DIM(x_arr, 1) ||
                      PyArray_DIM(all_arrs[i], 2) != PyArray_DIM(x_arr, 2))) {
            PyErr_Format(
                PyExc_ValueError,
                "%s shape (%ld, %ld, %ld) must match x_out shape (%ld, %ld, %ld)",
                arr_names[i],
                (long)PyArray_DIM(all_arrs[i], 0),
                (long)PyArray_DIM(all_arrs[i], 1),
                (long)PyArray_DIM(all_arrs[i], 2),
                (long)PyArray_DIM(x_arr, 0),
                (long)PyArray_DIM(x_arr, 1),
                (long)PyArray_DIM(x_arr, 2)
            );
            return NULL;
        }
    }

    uint8_t *valid_out = NULL;
    int valid_R = 0;
    if (nargs >= 17) {
        PyObject *v_obj = PyTuple_GetItem(args, 16);
        if (v_obj && v_obj != Py_None) {
            if (!PyArray_Check(v_obj)) {
                PyErr_SetString(PyExc_TypeError, "valid_out must be a NumPy array or None");
                return NULL;
            }
            PyArrayObject *v_arr = (PyArrayObject *)v_obj;
            if (!PyArray_ISCONTIGUOUS(v_arr) || !PyArray_ISWRITEABLE(v_arr) ||
                PyArray_NDIM(v_arr) != 3 || PyArray_TYPE(v_arr) != NPY_BOOL) {
                PyErr_SetString(PyExc_ValueError, "valid_out must be contiguous writeable 3D bool array matching x_out shape (or R=1)");
                return NULL;
            }
            npy_intp vdim1 = PyArray_DIM(v_arr, 1);
            if (PyArray_DIM(v_arr, 0) != PyArray_DIM(x_arr, 0) ||
                (vdim1 != PyArray_DIM(x_arr, 1) && vdim1 != 1) ||
                PyArray_DIM(v_arr, 2) != PyArray_DIM(x_arr, 2)) {
                PyErr_SetString(PyExc_ValueError, "valid_out must be contiguous writeable 3D bool array matching x_out shape (or R=1)");
                return NULL;
            }
            valid_out = (uint8_t *)PyArray_DATA(v_arr);
            valid_R = (int)vdim1;
        }
    }

    float* x_out = (float*)PyArray_DATA(x_arr);
    float* y_out = (float*)PyArray_DATA(y_arr);
    float* z_out = (float*)PyArray_DATA(z_arr);
    float* h_out = (float*)PyArray_DATA(h_arr);
    int* id_out = (int*)PyArray_DATA(id_arr);

    npy_intp dim0 = PyArray_DIM(x_arr, 0);
    npy_intp dim1 = PyArray_DIM(x_arr, 1);
    npy_intp dim2 = PyArray_DIM(x_arr, 2);
    if (dim0 > INT_MAX || dim1 > INT_MAX || dim2 > INT_MAX) {
        PyErr_SetString(PyExc_ValueError, "Output buffer dimensions exceed INT_MAX");
        return NULL;
    }
    int max_agents_out = (int)dim0;
    int out_R = (int)dim1;
    int out_S = (int)dim2;
    if (num_rollouts > out_R || sim_steps > out_S) {
        PyErr_SetString(PyExc_ValueError, "Output buffer shape smaller than (num_rollouts, sim_steps)");
        return NULL;
    }

    int N = vec->num_envs;
    if (N <= 0 || sim_steps <= 0 || num_rollouts <= 0) {
        Py_RETURN_NONE;
    }

    int* env_offsets = (int*)malloc((size_t)N * sizeof(int));
    int* saved_skip_obs = (int*)malloc((size_t)N * sizeof(int));
    int* saved_skip_metrics = (int*)malloc((size_t)N * sizeof(int));
    float** saved_rc = (float**)malloc((size_t)N * sizeof(float*));
    float** saved_rc_raw = (float**)malloc((size_t)N * sizeof(float*));
    if (!env_offsets || !saved_skip_obs || !saved_skip_metrics || !saved_rc || !saved_rc_raw) {
        free(env_offsets);
        free(saved_skip_obs);
        free(saved_skip_metrics);
        free(saved_rc);
        free(saved_rc_raw);
        PyErr_NoMemory();
        return NULL;
    }

    int total_agents = 0;
    int is_det = 1;
    for (int e = 0; e < N; e++) {
        Drive* env = (Drive*)vec->envs[e];
        env_offsets[e] = total_agents;
        saved_skip_obs[e] = env ? env->skip_observations : 0;
        saved_skip_metrics[e] = env ? env->skip_metrics : 0;
        saved_rc[e] = env ? env->reward_components : NULL;
        saved_rc_raw[e] = env ? env->reward_components_raw : NULL;
        if (env) {
            total_agents += env->active_agent_count;
            env->skip_observations = 1;
            if (!env->reward_conditioning &&
                (env->collision_behavior == 0 || env->collision_behavior == STOP_AGENT || env->collision_behavior == REMOVE_AGENT) &&
                (env->offroad_behavior == 0 || env->offroad_behavior == STOP_AGENT || env->offroad_behavior == REMOVE_AGENT)) {
                if (env->collision_behavior == 0 && env->offroad_behavior == 0 && env->goal_behavior == GOAL_CONTINUE) {
                    env->skip_metrics = 1;
                } else if (env->goal_behavior == GOAL_REMOVE || env->goal_behavior == GOAL_STOP || env->goal_behavior == GOAL_CONTINUE) {
                    env->skip_metrics = 2;
                }
            }
            env->reward_components = NULL;
            env->reward_components_raw = NULL;
            if (!bbx_drive_is_rand_free(env)) {
                is_det = 0;
            }
        }
    }

    Py_BEGIN_ALLOW_THREADS
    if (is_det) {
        BbxRolloutDetCtx rctx;
        rctx.vec = vec;
        rctx.env_offsets = env_offsets;
        rctx.max_agents_out = max_agents_out;
        rctx.out_R = out_R;
        rctx.out_S = out_S;
        rctx.sim_steps = sim_steps;
        rctx.num_rollouts = num_rollouts;
        rctx.movement_mode = movement_mode;
        rctx.idm_tv = idm_tv;
        rctx.idm_min_gap = idm_min_gap;
        rctx.idm_headway = idm_headway;
        rctx.idm_accel = idm_accel;
        rctx.idm_decel = idm_decel;
        rctx.x_out = x_out;
        rctx.y_out = y_out;
        rctx.z_out = z_out;
        rctx.h_out = h_out;
        rctx.id_out = id_out;
        rctx.valid_out = valid_out;
        rctx.valid_R = valid_R;
        // Phase 1: reset + route construction (heap allocations complete before multi-GB output page faults)
        bbx_drive_parallel_for(N, num_workers, bbx_rollout_det_prep_cb, &rctx);
        // Phase 2: simulate r=0 + L1-hot broadcast r=1..num_rollouts-1 & valid_out fill
        bbx_drive_parallel_for(N, num_workers, bbx_rollout_det_sim_cb, &rctx);
    } else {
        for (int r = 0; r < num_rollouts; r++) {
            for (int e = 0; e < N; e++) {
                Drive* env = (Drive*)vec->envs[e];
                if (!env) continue;
                srand(e + seed * N);
                c_reset(env);
                if (movement_mode == MOVEMENT_IDM) {
                    env->idm_min_gap = idm_min_gap;
                    env->idm_headway_time = idm_headway;
                    env->idm_accel_max = idm_accel;
                    env->idm_decel_max = idm_decel;
                    for (int a = 0; a < env->active_agent_count; a++) {
                        int agent_idx = env->active_agent_indices[a];
                        Entity* ent = &env->entities[agent_idx];
                        int prev_mode = ent->movement_mode;
                        ent->movement_mode = MOVEMENT_IDM;
                        ent->idm_target_velocity = idm_tv;
                        if (prev_mode != MOVEMENT_IDM || ent->route_size == 0) {
                            build_route_for_agent(env, agent_idx);
                        }
                    }
                } else if (movement_mode == 0) {
                    for (int a = 0; a < env->active_agent_count; a++) {
                        int agent_idx = env->active_agent_indices[a];
                        env->entities[agent_idx].movement_mode = MOVEMENT_DYNAMICS;
                    }
                }
                if (env->actions && env->active_agent_count > 0) {
                    size_t act_bytes = (env->action_type == 1)
                        ? (size_t)env->active_agent_count * 2 * sizeof(float)
                        : (size_t)env->active_agent_count * sizeof(int);
                    memset(env->actions, 0, act_bytes);
                }
            }
            for (int e = 0; e < N; e++) {
                Drive* env = (Drive*)vec->envs[e];
                if (!env) continue;
                int base = env_offsets[e];
                int na = env->active_agent_count;
                int limit = (base + na <= max_agents_out) ? na : (max_agents_out - base);
                if (limit < 0) limit = 0;
                for (int s = 0; s < sim_steps; s++) {
                    float wmx = env->world_mean_x;
                    float wmy = env->world_mean_y;
                    for (int a = 0; a < limit; a++) {
                        int agent_idx = env->active_agent_indices[a];
                        const Entity* ag = &env->entities[agent_idx];
                        size_t dst = ((size_t)(base + a) * (size_t)out_R + (size_t)r) * (size_t)out_S + (size_t)s;
                        if (ag->removed) {
                            x_out[dst] = -10000.0f;
                            y_out[dst] = -10000.0f;
                            z_out[dst] = 0.0f;
                            h_out[dst] = 0.0f;
                            id_out[dst] = get_track_id_or_placeholder(env, agent_idx);
                        } else {
                            x_out[dst] = ag->x + wmx;
                            y_out[dst] = ag->y + wmy;
                            z_out[dst] = ag->z;
                            h_out[dst] = ag->heading;
                            id_out[dst] = get_track_id_or_placeholder(env, agent_idx);
                        }
                    }
                    c_step(env);
                }
                if (valid_out) {
                    for (int a = 0; a < limit; a++) {
                        size_t row = ((size_t)(base + a) * (size_t)out_R + (size_t)r) * (size_t)out_S;
                        if (valid_R > 1) {
                            size_t vrow = ((size_t)(base + a) * (size_t)valid_R + (size_t)r) * (size_t)out_S;
                            bbx_fill_valid_row(x_out + row, valid_out + vrow, sim_steps);
                        } else {
                            size_t vrow = (size_t)(base + a) * (size_t)out_S;
                            if (r == 0) {
                                bbx_fill_valid_row(x_out + row, valid_out + vrow, sim_steps);
                            } else {
                                uint8_t *vptr = valid_out + vrow;
                                const float *xs = x_out + row;
                                float x0 = xs[0];
                                uint8_t ok = (x0 < -9000.0f) ? 0u : 1u;
                                vptr[0] = (uint8_t)(vptr[0] & ok);
                                for (int s = 1; s < sim_steps; s++) {
                                    if (ok) {
                                        float v = xs[s];
                                        if (v < -9000.0f || fabsf(v - x0) > 5000.0f) ok = 0u;
                                    }
                                    vptr[s] = (uint8_t)(vptr[s] & ok);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Py_END_ALLOW_THREADS

    for (int e = 0; e < N; e++) {
        Drive* env = (Drive*)vec->envs[e];
        if (env) {
            env->skip_observations = saved_skip_obs[e];
            env->skip_metrics = saved_skip_metrics[e];
            env->reward_components = saved_rc[e];
            env->reward_components_raw = saved_rc_raw[e];
        }
    }
    free(env_offsets);
    free(saved_skip_obs);
    free(saved_skip_metrics);
    free(saved_rc);
    free(saved_rc_raw);
    Py_RETURN_NONE;
}

// ============================================================================
// Hardware-accelerated 3-way pipelined / slicing-by-8 Castagnoli CRC32C
// ============================================================================
#if BBX_HAVE_X86_SIMD
#include <nmmintrin.h>

static uint32_t g_crc32c_shift_long[4][256];   // shift by 8192 bytes (65536 zero bits)
static uint32_t g_crc32c_shift_short[4][256];  // shift by 256 bytes (2048 zero bits)
static pthread_once_t g_crc32c_shift_once = PTHREAD_ONCE_INIT;

static uint32_t bbx_gf2_mat_vec(const uint32_t mat[32], uint32_t vec) {
    uint32_t sum = 0u;
    int i = 0;
    while (vec) {
        if (vec & 1u) sum ^= mat[i];
        vec >>= 1;
        i++;
    }
    return sum;
}

static void bbx_gf2_mat_sq(uint32_t dst[32], const uint32_t src[32]) {
    for (int i = 0; i < 32; i++) {
        dst[i] = bbx_gf2_mat_vec(src, src[i]);
    }
}

static void bbx_crc32c_build_shift_table(int log2_bits, uint32_t tbl[4][256]) {
    uint32_t odd[32], even[32];
    odd[0] = 0x82F63B78u;
    for (int i = 1; i < 32; i++) odd[i] = 1u << (i - 1);
    uint32_t* cur = odd;
    uint32_t* nxt = even;
    for (int step = 0; step < log2_bits; step++) {
        bbx_gf2_mat_sq(nxt, cur);
        uint32_t* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    for (int b = 0; b < 4; b++) {
        for (uint32_t v = 0; v < 256; v++) {
            tbl[b][v] = bbx_gf2_mat_vec(cur, v << (b * 8));
        }
    }
}

static void bbx_crc32c_init_shift_tables_once(void) {
    bbx_crc32c_build_shift_table(16, g_crc32c_shift_long);   // 2^16 bits = 8192 bytes
    bbx_crc32c_build_shift_table(11, g_crc32c_shift_short);  // 2^11 bits = 256 bytes
}

static void bbx_crc32c_init_shift_tables(void) {
    pthread_once(&g_crc32c_shift_once, bbx_crc32c_init_shift_tables_once);
}

static inline uint32_t bbx_crc32c_apply_shift(const uint32_t tbl[4][256], uint32_t crc) {
    return tbl[0][crc & 0xFFu] ^
           tbl[1][(crc >> 8) & 0xFFu] ^
           tbl[2][(crc >> 16) & 0xFFu] ^
           tbl[3][(crc >> 24) & 0xFFu];
}

__attribute__((target("sse4.2")))
static uint32_t bbx_crc32c_sse42(const uint8_t* data, size_t len) {
    bbx_crc32c_init_shift_tables();
    uint64_t crc = 0xFFFFFFFFULL;
    const uint8_t* p = data;

    // 3-way interleaved SSE4.2 pipeline saturates 3-cycle latency / 1-cycle throughput CRC unit
    while (len >= 3 * 8192) {
        uint64_t c0 = crc;
        uint64_t c1 = 0ULL;
        uint64_t c2 = 0ULL;
        const uint8_t* p0 = p;
        const uint8_t* p1 = p + 8192;
        const uint8_t* p2 = p + 16384;
        for (size_t k = 0; k < 8192; k += 8) {
            uint64_t v0, v1, v2;
            memcpy(&v0, p0 + k, 8);
            memcpy(&v1, p1 + k, 8);
            memcpy(&v2, p2 + k, 8);
            c0 = _mm_crc32_u64(c0, v0);
            c1 = _mm_crc32_u64(c1, v1);
            c2 = _mm_crc32_u64(c2, v2);
        }
        uint32_t c01 = (uint32_t)c1 ^ bbx_crc32c_apply_shift(g_crc32c_shift_long, (uint32_t)c0);
        crc = (uint64_t)((uint32_t)c2 ^ bbx_crc32c_apply_shift(g_crc32c_shift_long, c01));
        p += 3 * 8192;
        len -= 3 * 8192;
    }

    while (len >= 3 * 256) {
        uint64_t c0 = crc;
        uint64_t c1 = 0ULL;
        uint64_t c2 = 0ULL;
        const uint8_t* p0 = p;
        const uint8_t* p1 = p + 256;
        const uint8_t* p2 = p + 512;
        for (size_t k = 0; k < 256; k += 8) {
            uint64_t v0, v1, v2;
            memcpy(&v0, p0 + k, 8);
            memcpy(&v1, p1 + k, 8);
            memcpy(&v2, p2 + k, 8);
            c0 = _mm_crc32_u64(c0, v0);
            c1 = _mm_crc32_u64(c1, v1);
            c2 = _mm_crc32_u64(c2, v2);
        }
        uint32_t c01 = (uint32_t)c1 ^ bbx_crc32c_apply_shift(g_crc32c_shift_short, (uint32_t)c0);
        crc = (uint64_t)((uint32_t)c2 ^ bbx_crc32c_apply_shift(g_crc32c_shift_short, c01));
        p += 3 * 256;
        len -= 3 * 256;
    }

    while (len >= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        crc = _mm_crc32_u64(crc, v);
        p += 8;
        len -= 8;
    }
    uint32_t crc32 = (uint32_t)crc;
    while (len > 0) {
        crc32 = _mm_crc32_u8(crc32, *p++);
        len--;
    }
    return crc32 ^ 0xFFFFFFFFu;
}
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
static uint32_t bbx_crc32c_arm64(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    const uint8_t* p = data;
    while (len >= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        crc = __crc32cd(crc, v);
        p += 8;
        len -= 8;
    }
    while (len > 0) {
        crc = __crc32cb(crc, *p++);
        len--;
    }
    return crc ^ 0xFFFFFFFFu;
}
#endif

static uint32_t g_crc32c_sb8[8][256];
static pthread_once_t g_crc32c_sb8_once = PTHREAD_ONCE_INIT;

static void bbx_crc32c_init_tables_once(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int b = 0; b < 8; b++) {
            c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
        }
        g_crc32c_sb8[0][i] = c;
    }
    for (int t = 1; t < 8; t++) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = g_crc32c_sb8[t - 1][i];
            g_crc32c_sb8[t][i] = g_crc32c_sb8[0][c & 0xFFu] ^ (c >> 8);
        }
    }
}

static void bbx_crc32c_init_tables(void) {
    pthread_once(&g_crc32c_sb8_once, bbx_crc32c_init_tables_once);
}

static uint32_t bbx_crc32c_sw(const uint8_t* data, size_t len) {
    bbx_crc32c_init_tables();
    uint32_t crc = 0xFFFFFFFFu;
    const uint8_t* p = data;
    while (len >= 8) {
        uint32_t lo, hi;
        memcpy(&lo, p, 4);
        memcpy(&hi, p + 4, 4);
        crc ^= lo;
        crc = g_crc32c_sb8[7][crc & 0xFFu] ^
              g_crc32c_sb8[6][(crc >> 8) & 0xFFu] ^
              g_crc32c_sb8[5][(crc >> 16) & 0xFFu] ^
              g_crc32c_sb8[4][(crc >> 24) & 0xFFu] ^
              g_crc32c_sb8[3][hi & 0xFFu] ^
              g_crc32c_sb8[2][(hi >> 8) & 0xFFu] ^
              g_crc32c_sb8[1][(hi >> 16) & 0xFFu] ^
              g_crc32c_sb8[0][(hi >> 24) & 0xFFu];
        p += 8;
        len -= 8;
    }
    while (len > 0) {
        crc = g_crc32c_sb8[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
        len--;
    }
    return crc ^ 0xFFFFFFFFu;
}

#if BBX_HAVE_X86_SIMD
static int g_bbx_has_sse42 = 0;
static pthread_once_t g_bbx_sse42_once = PTHREAD_ONCE_INIT;
static void bbx_detect_sse42_once(void) {
    g_bbx_has_sse42 = __builtin_cpu_supports("sse4.2") ? 1 : 0;
    if (g_bbx_has_sse42) bbx_crc32c_init_shift_tables();
}
#endif

static uint32_t bbx_crc32c_compute(const uint8_t* data, size_t len) {
#if BBX_HAVE_X86_SIMD
    pthread_once(&g_bbx_sse42_once, bbx_detect_sse42_once);
    if (g_bbx_has_sse42) {
        return bbx_crc32c_sse42(data, len);
    }
#elif defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    return bbx_crc32c_arm64(data, len);
#endif
    return bbx_crc32c_sw(data, len);
}

static inline uint32_t bbx_masked_crc32c_compute(const uint8_t* data, size_t len) {
    uint32_t crc = bbx_crc32c_compute(data, len);
    return (uint32_t)(((crc >> 15) | (crc << 17)) + 0xA282EAD8u);
}

static PyObject* crc32c_bytes(PyObject* self, PyObject* args) {
    (void)self;
    Py_buffer view;
    if (!PyArg_ParseTuple(args, "y*", &view)) {
        return NULL;
    }
    uint32_t result;
    const uint8_t* ptr = (const uint8_t*)view.buf;
    const size_t len = (size_t)view.len;
    if (len >= 4096) {
        // Ensure tables/CPU feature probe are initialized under GIL before releasing it
        (void)bbx_crc32c_compute(ptr, 0);
        Py_BEGIN_ALLOW_THREADS
        result = bbx_crc32c_compute(ptr, len);
        Py_END_ALLOW_THREADS
    } else {
        result = bbx_crc32c_compute(ptr, len);
    }
    PyBuffer_Release(&view);
    return PyLong_FromUnsignedLong((unsigned long)result);
}

// ============================================================================
// Fast C Waymo Scenario Protobuf Wire Parser (lane connectivity)
// Exact parity with data_utils/womd/tfrecord_reader.py
// ============================================================================
typedef struct {
    int64_t lane_id;
    int32_t entry_off;
    int32_t entry_len;
    int32_t exit_off;
    int32_t exit_len;
} BbxLaneConn;

typedef struct {
    const uint8_t* sid_ptr;
    size_t sid_len;
    BbxLaneConn* lanes;
    size_t n_lanes;
    size_t cap_lanes;
    int64_t* id_pool;
    size_t n_pool;
    size_t cap_pool;
    int bad_wire_type;
} BbxScenarioConn;

static void bbx_sconn_init(BbxScenarioConn* sc) {
    memset(sc, 0, sizeof(*sc));
}

static void bbx_sconn_reset(BbxScenarioConn* sc) {
    sc->sid_ptr = NULL;
    sc->sid_len = 0;
    sc->n_lanes = 0;
    sc->n_pool = 0;
    sc->bad_wire_type = -1;
}

static void bbx_sconn_free(BbxScenarioConn* sc) {
    free(sc->lanes);
    free(sc->id_pool);
    memset(sc, 0, sizeof(*sc));
}

static int bbx_sconn_push_pool(BbxScenarioConn* sc, int64_t val) {
    if (sc->n_pool >= sc->cap_pool) {
        size_t ncap = (sc->cap_pool == 0) ? 256 : (sc->cap_pool * 2);
        int64_t* np = (int64_t*)realloc(sc->id_pool, ncap * sizeof(int64_t));
        if (!np) return -3;
        sc->id_pool = np;
        sc->cap_pool = ncap;
    }
    sc->id_pool[sc->n_pool++] = val;
    return 0;
}

static int bbx_sconn_push_lane(BbxScenarioConn* sc, BbxLaneConn lc) {
    if (sc->n_lanes >= sc->cap_lanes) {
        size_t ncap = (sc->cap_lanes == 0) ? 128 : (sc->cap_lanes * 2);
        BbxLaneConn* nl = (BbxLaneConn*)realloc(sc->lanes, ncap * sizeof(BbxLaneConn));
        if (!nl) return -3;
        sc->lanes = nl;
        sc->cap_lanes = ncap;
    }
    sc->lanes[sc->n_lanes++] = lc;
    return 0;
}

static inline int bbx_pb_read_varint(const uint8_t** pp, const uint8_t* end, uint64_t* out) {
    const uint8_t* p = *pp;
    if (p < end) {
        uint8_t b0 = *p;
        if (b0 < 0x80u) {
            *out = (uint64_t)b0;
            *pp = p + 1;
            return 0;
        }
    }
    uint64_t result = 0;
    for (int i = 0; i < 10 && p < end; i++) {
        uint8_t b = *p++;
        unsigned shift = (unsigned)(i * 7);
        if (i == 9 && (b & 0x80u)) {
            return -1; // 64-bit protobuf varint cannot exceed 10 bytes
        }
        result |= ((uint64_t)(b & 0x7Fu)) << shift;
        if (b < 0x80u) {
            *out = result;
            *pp = p;
            return 0;
        }
    }
    return -1;
}

static inline int bbx_pb_skip_field(
        const uint8_t** pp, const uint8_t* end, uint32_t wire_type, int* bad_wt) {
    const uint8_t* p = *pp;
    if (wire_type == 0u) {
        for (int i = 0; i < 10 && p < end; i++) {
            uint8_t b = *p++;
            if (b < 0x80u) {
                *pp = p;
                return 0;
            }
        }
        return -1;
    }
    if (wire_type == 1u) {
        if ((size_t)(end - p) < 8u) return -1;
        *pp = p + 8;
        return 0;
    }
    if (wire_type == 2u) {
        uint64_t flen = 0;
        if (bbx_pb_read_varint(&p, end, &flen) != 0) return -1;
        if (flen > (uint64_t)(end - p)) return -1;
        *pp = p + (size_t)flen;
        return 0;
    }
    if (wire_type == 5u) {
        if ((size_t)(end - p) < 4u) return -1;
        *pp = p + 4;
        return 0;
    }
    *bad_wt = (int)wire_type;
    return -2;
}

typedef struct {
    int64_t* data;
    size_t len;
    size_t cap;
    int64_t inline_buf[16];
} BbxSmallI64Vec;

static inline void bbx_si64_init(BbxSmallI64Vec* v) {
    v->data = v->inline_buf;
    v->len = 0;
    v->cap = 16;
}

static inline void bbx_si64_clear(BbxSmallI64Vec* v) {
    v->len = 0;
}

static inline void bbx_si64_free(BbxSmallI64Vec* v) {
    if (v->data != v->inline_buf) free(v->data);
}

static inline int bbx_si64_push(BbxSmallI64Vec* v, int64_t val) {
    if (v->len >= v->cap) {
        size_t ncap = v->cap * 2;
        int64_t* nd = (int64_t*)malloc(ncap * sizeof(int64_t));
        if (!nd) return -3;
        memcpy(nd, v->data, v->len * sizeof(int64_t));
        if (v->data != v->inline_buf) free(v->data);
        v->data = nd;
        v->cap = ncap;
    }
    v->data[v->len++] = val;
    return 0;
}

static int bbx_pb_parse_packed_i64(const uint8_t* p, const uint8_t* end, BbxSmallI64Vec* out) {
    while (p < end) {
        uint64_t v = 0;
        if (bbx_pb_read_varint(&p, end, &v) != 0) return -1;
        int rc = bbx_si64_push(out, (int64_t)v);
        if (rc != 0) return rc;
    }
    return 0;
}

static int bbx_pb_parse_lane_center(
        const uint8_t* p, const uint8_t* end,
        BbxSmallI64Vec* entry_v, BbxSmallI64Vec* exit_v, int* bad_wt) {
    while (p < end) {
        uint64_t tag = 0;
        if (bbx_pb_read_varint(&p, end, &tag) != 0) return -1;
        uint64_t fnum = tag >> 3;
        uint32_t wt = (uint32_t)(tag & 7u);
        if (fnum == 9u) {
            if (wt == 2u) {
                uint64_t flen = 0;
                if (bbx_pb_read_varint(&p, end, &flen) != 0) return -1;
                if (flen > (uint64_t)(end - p)) return -1;
                int rc = bbx_pb_parse_packed_i64(p, p + (size_t)flen, entry_v);
                if (rc != 0) return rc;
                p += (size_t)flen;
            } else if (wt == 0u) {
                uint64_t v = 0;
                if (bbx_pb_read_varint(&p, end, &v) != 0) return -1;
                int rc = bbx_si64_push(entry_v, (int64_t)v);
                if (rc != 0) return rc;
            } else {
                int rc = bbx_pb_skip_field(&p, end, wt, bad_wt);
                if (rc != 0) return rc;
            }
        } else if (fnum == 10u) {
            if (wt == 2u) {
                uint64_t flen = 0;
                if (bbx_pb_read_varint(&p, end, &flen) != 0) return -1;
                if (flen > (uint64_t)(end - p)) return -1;
                int rc = bbx_pb_parse_packed_i64(p, p + (size_t)flen, exit_v);
                if (rc != 0) return rc;
                p += (size_t)flen;
            } else if (wt == 0u) {
                uint64_t v = 0;
                if (bbx_pb_read_varint(&p, end, &v) != 0) return -1;
                int rc = bbx_si64_push(exit_v, (int64_t)v);
                if (rc != 0) return rc;
            } else {
                int rc = bbx_pb_skip_field(&p, end, wt, bad_wt);
                if (rc != 0) return rc;
            }
        } else {
            int rc = bbx_pb_skip_field(&p, end, wt, bad_wt);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

static int bbx_parse_scenario_connectivity_c(
        const uint8_t* buf, size_t len, BbxScenarioConn* sc) {
    bbx_sconn_reset(sc);
    const uint8_t* p = buf;
    const uint8_t* end = buf + len;

    BbxSmallI64Vec entry_v, exit_v;
    bbx_si64_init(&entry_v);
    bbx_si64_init(&exit_v);
    int rc = 0;

    while (p < end) {
        uint64_t tag = 0;
        if (bbx_pb_read_varint(&p, end, &tag) != 0) { rc = -1; break; }
        uint64_t fnum = tag >> 3;
        uint32_t wt = (uint32_t)(tag & 7u);
        if (fnum == 5u && wt == 2u) {
            uint64_t flen = 0;
            if (bbx_pb_read_varint(&p, end, &flen) != 0) { rc = -1; break; }
            if (flen > (uint64_t)(end - p)) { rc = -1; break; }
            sc->sid_ptr = p;
            sc->sid_len = (size_t)flen;
            p += (size_t)flen;
        } else if (fnum == 8u && wt == 2u) {
            uint64_t flen = 0;
            if (bbx_pb_read_varint(&p, end, &flen) != 0) { rc = -1; break; }
            if (flen > (uint64_t)(end - p)) { rc = -1; break; }
            const uint8_t* mp = p;
            const uint8_t* mend = p + (size_t)flen;
            p = mend;

            int has_id = 0;
            int has_lane = 0;
            int64_t fid = 0;
            bbx_si64_clear(&entry_v);
            bbx_si64_clear(&exit_v);
            while (mp < mend) {
                uint64_t mtag = 0;
                if (bbx_pb_read_varint(&mp, mend, &mtag) != 0) { rc = -1; break; }
                uint64_t mfnum = mtag >> 3;
                uint32_t mwt = (uint32_t)(mtag & 7u);
                if (mfnum == 1u && mwt == 0u) {
                    uint64_t v = 0;
                    if (bbx_pb_read_varint(&mp, mend, &v) != 0) { rc = -1; break; }
                    fid = (int64_t)v;
                    has_id = 1;
                } else if (mfnum == 3u && mwt == 2u) {
                    uint64_t llen = 0;
                    if (bbx_pb_read_varint(&mp, mend, &llen) != 0) { rc = -1; break; }
                    if (llen > (uint64_t)(mend - mp)) { rc = -1; break; }
                    rc = bbx_pb_parse_lane_center(mp, mp + (size_t)llen, &entry_v, &exit_v, &sc->bad_wire_type);
                    if (rc != 0) break;
                    mp += (size_t)llen;
                    has_lane = 1;
                } else {
                    rc = bbx_pb_skip_field(&mp, mend, mwt, &sc->bad_wire_type);
                    if (rc != 0) break;
                }
            }
            if (rc != 0) break;
            if (has_id && has_lane) {
                int32_t e_off = (int32_t)sc->n_pool;
                for (size_t i = 0; i < entry_v.len; i++) {
                    rc = bbx_sconn_push_pool(sc, entry_v.data[i]);
                    if (rc != 0) break;
                }
                if (rc != 0) break;
                int32_t x_off = (int32_t)sc->n_pool;
                for (size_t i = 0; i < exit_v.len; i++) {
                    rc = bbx_sconn_push_pool(sc, exit_v.data[i]);
                    if (rc != 0) break;
                }
                if (rc != 0) break;
                BbxLaneConn lc = {fid, e_off, (int32_t)entry_v.len, x_off, (int32_t)exit_v.len};
                rc = bbx_sconn_push_lane(sc, lc);
                if (rc != 0) break;
            }
        } else {
            rc = bbx_pb_skip_field(&p, end, wt, &sc->bad_wire_type);
            if (rc != 0) break;
        }
    }

    bbx_si64_free(&entry_v);
    bbx_si64_free(&exit_v);
    return rc;
}

static PyObject* bbx_sconn_to_py_dict(const BbxScenarioConn* sc) {
    static PyObject* k_entry = NULL;
    static PyObject* k_exit = NULL;
    if (!k_entry) {
        k_entry = PyUnicode_InternFromString("entry_lanes");
        k_exit = PyUnicode_InternFromString("exit_lanes");
        if (!k_entry || !k_exit) return NULL;
    }

    PyObject* conn = PyDict_New();
    if (!conn) return NULL;

    for (size_t i = 0; i < sc->n_lanes; i++) {
        const BbxLaneConn* lc = &sc->lanes[i];
        PyObject* py_fid = PyLong_FromLongLong((long long)lc->lane_id);
        PyObject* entry_list = PyList_New((Py_ssize_t)lc->entry_len);
        PyObject* exit_list = PyList_New((Py_ssize_t)lc->exit_len);
        PyObject* lane_dict = PyDict_New();
        if (!py_fid || !entry_list || !exit_list || !lane_dict) {
            Py_XDECREF(py_fid); Py_XDECREF(entry_list); Py_XDECREF(exit_list); Py_XDECREF(lane_dict);
            Py_DECREF(conn);
            return NULL;
        }
        for (int32_t j = 0; j < lc->entry_len; j++) {
            PyObject* v = PyLong_FromLongLong((long long)sc->id_pool[lc->entry_off + j]);
            if (!v) {
                Py_DECREF(py_fid); Py_DECREF(entry_list); Py_DECREF(exit_list); Py_DECREF(lane_dict);
                Py_DECREF(conn);
                return NULL;
            }
            PyList_SET_ITEM(entry_list, j, v);
        }
        for (int32_t j = 0; j < lc->exit_len; j++) {
            PyObject* v = PyLong_FromLongLong((long long)sc->id_pool[lc->exit_off + j]);
            if (!v) {
                Py_DECREF(py_fid); Py_DECREF(entry_list); Py_DECREF(exit_list); Py_DECREF(lane_dict);
                Py_DECREF(conn);
                return NULL;
            }
            PyList_SET_ITEM(exit_list, j, v);
        }
        if (PyDict_SetItem(lane_dict, k_entry, entry_list) < 0 ||
            PyDict_SetItem(lane_dict, k_exit, exit_list) < 0 ||
            PyDict_SetItem(conn, py_fid, lane_dict) < 0) {
            Py_DECREF(py_fid); Py_DECREF(entry_list); Py_DECREF(exit_list); Py_DECREF(lane_dict);
            Py_DECREF(conn);
            return NULL;
        }
        Py_DECREF(py_fid);
        Py_DECREF(entry_list);
        Py_DECREF(exit_list);
        Py_DECREF(lane_dict);
    }
    return conn;
}

static void bbx_set_pb_error(int rc, int bad_wt) {
    if (rc == -3) {
        PyErr_NoMemory();
    } else if (rc == -2) {
        PyErr_Format(PyExc_ValueError, "Unsupported protobuf wire type: %d", bad_wt);
    } else {
        PyErr_SetString(PyExc_ValueError, "Truncated or malformed protobuf payload");
    }
}

static PyObject* parse_scenario_connectivity_bytes(PyObject* self, PyObject* args) {
    (void)self;
    Py_buffer view;
    if (!PyArg_ParseTuple(args, "y*", &view)) {
        return NULL;
    }
    const uint8_t* ptr = (const uint8_t*)view.buf;
    const size_t len = (size_t)view.len;

    BbxScenarioConn sc;
    bbx_sconn_init(&sc);
    int rc;
    if (len >= 4096) {
        Py_BEGIN_ALLOW_THREADS
        rc = bbx_parse_scenario_connectivity_c(ptr, len, &sc);
        Py_END_ALLOW_THREADS
    } else {
        rc = bbx_parse_scenario_connectivity_c(ptr, len, &sc);
    }

    if (rc != 0) {
        int bwt = sc.bad_wire_type;
        bbx_sconn_free(&sc);
        PyBuffer_Release(&view);
        bbx_set_pb_error(rc, bwt);
        return NULL;
    }

    PyObject* py_sid = sc.sid_ptr
        ? PyUnicode_DecodeUTF8((const char*)sc.sid_ptr, (Py_ssize_t)sc.sid_len, NULL)
        : PyUnicode_FromStringAndSize("", 0);
    if (!py_sid) {
        bbx_sconn_free(&sc);
        PyBuffer_Release(&view);
        return NULL;
    }
    PyObject* py_conn = bbx_sconn_to_py_dict(&sc);
    bbx_sconn_free(&sc);
    PyBuffer_Release(&view);
    if (!py_conn) {
        Py_DECREF(py_sid);
        return NULL;
    }
    PyObject* ret = PyTuple_New(2);
    if (!ret) {
        Py_DECREF(py_sid);
        Py_DECREF(py_conn);
        return NULL;
    }
    PyTuple_SET_ITEM(ret, 0, py_sid);
    PyTuple_SET_ITEM(ret, 1, py_conn);
    return ret;
}

static PyObject* extract_tfrecord_connectivity_file(PyObject* self, PyObject* args) {
    (void)self;
    const char* path = NULL;
    int verify_crc = 1;
    if (!PyArg_ParseTuple(args, "s|p", &path, &verify_crc)) {
        return NULL;
    }

    // Ensure CRC tables/CPU probe are ready under GIL before releasing GIL
    if (verify_crc) {
        uint8_t dummy = 0;
        (void)bbx_crc32c_compute(&dummy, 0);
    }

    FILE* fp = fopen(path, "rb");
    if (!fp) {
        return PyErr_SetFromErrnoWithFilename(PyExc_OSError, path);
    }

    // Query total file size to reject absurd/corrupt length prefixes before malloc
    long long file_size = -1;
    if (fseek(fp, 0, SEEK_END) == 0) {
        long sz = ftell(fp);
        if (sz >= 0) file_size = (long long)sz;
        rewind(fp);
    }

    PyObject* result = PyDict_New();
    if (!result) {
        fclose(fp);
        return NULL;
    }

    uint8_t* buf = NULL;
    size_t buf_cap = 0;
    BbxScenarioConn sc;
    bbx_sconn_init(&sc);
    long long record_idx = 0;
    long long file_pos = 0;

    while (1) {
        uint8_t header[12];
        size_t n_hdr = 0;
        int err_kind = 0;  // 1=EOF_hdr, 2=len_crc, 3=EOF_pay, 4=EOF_ftr, 5=data_crc, 6=pb_err, 7=oom
        uint32_t got_crc = 0, exp_crc = 0;
        int pb_rc = 0, pb_wt = -1;

        Py_BEGIN_ALLOW_THREADS
        n_hdr = fread(header, 1, 12, fp);
        if (n_hdr == 0) {
            err_kind = -1;  // clean EOF
        } else if (n_hdr < 12) {
            err_kind = 1;
        } else {
            file_pos += 12;
            uint64_t length = 0;
            uint32_t len_crc = 0;
            memcpy(&length, header, 8);
            memcpy(&len_crc, header + 8, 4);
            if (verify_crc) {
                uint32_t expected_len_crc = bbx_masked_crc32c_compute(header, 8);
                if (len_crc != expected_len_crc) {
                    err_kind = 2;
                    got_crc = len_crc;
                    exp_crc = expected_len_crc;
                }
            }
            if (err_kind == 0) {
                if (file_size >= 0 && length > (uint64_t)(file_size - file_pos)) {
                    err_kind = 3;
                } else {
                    if (length > buf_cap) {
                        size_t ncap = (size_t)length;
                        if (ncap < 65536u) ncap = 65536u;
                        uint8_t* nb = (uint8_t*)realloc(buf, ncap);
                        if (!nb) {
                            err_kind = 7;
                        } else {
                            buf = nb;
                            buf_cap = ncap;
                        }
                    }
                    if (err_kind == 0) {
                        size_t n_pay = (length > 0) ? fread(buf, 1, (size_t)length, fp) : 0;
                        if (n_pay < (size_t)length) {
                            err_kind = 3;
                        } else {
                            file_pos += (long long)length;
                            uint8_t footer[4];
                            size_t n_ftr = fread(footer, 1, 4, fp);
                            if (n_ftr < 4) {
                                err_kind = 4;
                            } else {
                                file_pos += 4;
                                if (verify_crc) {
                                    uint32_t data_crc = 0;
                                    memcpy(&data_crc, footer, 4);
                                    uint32_t expected_data_crc = bbx_masked_crc32c_compute(buf, (size_t)length);
                                    if (data_crc != expected_data_crc) {
                                        err_kind = 5;
                                        got_crc = data_crc;
                                        exp_crc = expected_data_crc;
                                    }
                                }
                                if (err_kind == 0) {
                                    pb_rc = bbx_parse_scenario_connectivity_c(buf, (size_t)length, &sc);
                                    if (pb_rc != 0) {
                                        err_kind = 6;
                                        pb_wt = sc.bad_wire_type;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Py_END_ALLOW_THREADS

        if (err_kind == -1) break;
        if (err_kind != 0) {
            bbx_sconn_free(&sc);
            free(buf);
            fclose(fp);
            Py_DECREF(result);
            if (err_kind == 1) {
                PyErr_Format(PyExc_EOFError, "Truncated TFRecord header in %s", path);
            } else if (err_kind == 2) {
                PyErr_Format(PyExc_ValueError,
                    "TFRecord length CRC32C mismatch at record %lld in %s: got 0x%08x, expected 0x%08x",
                    record_idx, path, got_crc, exp_crc);
            } else if (err_kind == 3) {
                PyErr_Format(PyExc_EOFError, "Truncated TFRecord payload in %s", path);
            } else if (err_kind == 4) {
                PyErr_Format(PyExc_EOFError, "Truncated TFRecord footer in %s", path);
            } else if (err_kind == 5) {
                PyErr_Format(PyExc_ValueError,
                    "TFRecord payload CRC32C mismatch at record %lld in %s: got 0x%08x, expected 0x%08x",
                    record_idx, path, got_crc, exp_crc);
            } else if (err_kind == 6) {
                bbx_set_pb_error(pb_rc, pb_wt);
            } else {
                PyErr_NoMemory();
            }
            return NULL;
        }

        // Validate UTF-8 even when sc.n_lanes == 0 for exact parity with parse_scenario_connectivity
        PyObject* py_sid = sc.sid_ptr
            ? PyUnicode_DecodeUTF8((const char*)sc.sid_ptr, (Py_ssize_t)sc.sid_len, NULL)
            : PyUnicode_FromStringAndSize("", 0);
        if (!py_sid) {
            bbx_sconn_free(&sc);
            free(buf);
            fclose(fp);
            Py_DECREF(result);
            return NULL;
        }
        if (sc.n_lanes > 0) {
            PyObject* py_conn = bbx_sconn_to_py_dict(&sc);
            if (!py_conn || PyDict_SetItem(result, py_sid, py_conn) < 0) {
                Py_DECREF(py_sid);
                Py_XDECREF(py_conn);
                bbx_sconn_free(&sc);
                free(buf);
                fclose(fp);
                Py_DECREF(result);
                return NULL;
            }
            Py_DECREF(py_conn);
        }
        Py_DECREF(py_sid);
        record_idx++;
    }

    bbx_sconn_free(&sc);
    free(buf);
    fclose(fp);
    return result;
}

// ============================================================================
// Fast C Binary Scenario Reader (exact parity with prediction/binary_reader.py)
// ============================================================================
static PyObject* bbx_make_f32_row_view(PyObject* base_2d, int row, npy_intp cols) {
    PyArrayObject* base_arr = (PyArrayObject*)base_2d;
    float* row_ptr = ((float*)PyArray_DATA(base_arr)) + (size_t)row * (size_t)cols;
    npy_intp dim = cols;
    PyArray_Descr* descr = PyArray_DescrFromType(NPY_FLOAT32);
    if (!descr) return NULL;
    PyObject* view = PyArray_NewFromDescr(
        &PyArray_Type, descr, 1, &dim, NULL, row_ptr,
        NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_WRITEABLE, NULL);
    if (!view) return NULL;
    Py_INCREF(base_2d);
    if (PyArray_SetBaseObject((PyArrayObject*)view, base_2d) < 0) {
        Py_DECREF(view);
        return NULL;
    }
    return view;
}

static PyObject* read_binary_scenario_c(PyObject* self, PyObject* args) {
    (void)self;
    const char* filepath = NULL;
    if (!PyArg_ParseTuple(args, "s", &filepath)) {
        return NULL;
    }

    static struct {
        int ready;
        PyObject *sdc_track_index, *tracks_to_predict, *objects, *roads;
        PyObject *scenario_id, *type, *id;
        PyObject *traj_x, *traj_y, *traj_z, *traj_vx, *traj_vy, *traj_vz, *traj_heading, *traj_valid;
        PyObject *width, *length, *height, *goal_position, *mark_as_expert;
        PyObject *polyline_x, *polyline_y, *polyline_z, *exit_lanes;
    } K = {0};

    if (!K.ready) {
        K.sdc_track_index = PyUnicode_InternFromString("sdc_track_index");
        K.tracks_to_predict = PyUnicode_InternFromString("tracks_to_predict");
        K.objects = PyUnicode_InternFromString("objects");
        K.roads = PyUnicode_InternFromString("roads");
        K.scenario_id = PyUnicode_InternFromString("scenario_id");
        K.type = PyUnicode_InternFromString("type");
        K.id = PyUnicode_InternFromString("id");
        K.traj_x = PyUnicode_InternFromString("traj_x");
        K.traj_y = PyUnicode_InternFromString("traj_y");
        K.traj_z = PyUnicode_InternFromString("traj_z");
        K.traj_vx = PyUnicode_InternFromString("traj_vx");
        K.traj_vy = PyUnicode_InternFromString("traj_vy");
        K.traj_vz = PyUnicode_InternFromString("traj_vz");
        K.traj_heading = PyUnicode_InternFromString("traj_heading");
        K.traj_valid = PyUnicode_InternFromString("traj_valid");
        K.width = PyUnicode_InternFromString("width");
        K.length = PyUnicode_InternFromString("length");
        K.height = PyUnicode_InternFromString("height");
        K.goal_position = PyUnicode_InternFromString("goal_position");
        K.mark_as_expert = PyUnicode_InternFromString("mark_as_expert");
        K.polyline_x = PyUnicode_InternFromString("polyline_x");
        K.polyline_y = PyUnicode_InternFromString("polyline_y");
        K.polyline_z = PyUnicode_InternFromString("polyline_z");
        K.exit_lanes = PyUnicode_InternFromString("exit_lanes");
        if (!K.exit_lanes) return NULL;
        K.ready = 1;
    }

    FILE* fp = fopen(filepath, "rb");
    if (!fp) {
        return PyErr_SetFromErrnoWithFilename(PyExc_OSError, filepath);
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return PyErr_SetFromErrnoWithFilename(PyExc_OSError, filepath);
    }
    long fsize_l = ftell(fp);
    if (fsize_l < 16) {
        fclose(fp);
        PyErr_Format(PyExc_ValueError, "Truncated or empty binary scenario file: %s", filepath);
        return NULL;
    }
    rewind(fp);
    size_t fsize = (size_t)fsize_l;
    uint8_t* buf = (uint8_t*)malloc(fsize);
    if (!buf) {
        fclose(fp);
        return PyErr_NoMemory();
    }
    size_t nread;
    Py_BEGIN_ALLOW_THREADS
    nread = fread(buf, 1, fsize, fp);
    fclose(fp);
    Py_END_ALLOW_THREADS
    if (nread != fsize) {
        free(buf);
        PyErr_Format(PyExc_OSError, "Short read on binary scenario file: %s", filepath);
        return NULL;
    }

    const uint8_t* p = buf;
    const uint8_t* end = buf + fsize;
    PyObject *py_tracks = NULL, *py_objects = NULL, *py_roads = NULL, *ret = NULL;

    #define BBX_BIN_CHECK(n) do { \
        if ((size_t)(end - p) < (size_t)(n)) { \
            PyErr_Format(PyExc_ValueError, "Truncated binary scenario file: %s", filepath); \
            goto fail; \
        } \
    } while (0)

    int32_t hdr2[2];
    BBX_BIN_CHECK(8);
    memcpy(hdr2, p, 8);
    p += 8;
    int32_t sdc_track_index = hdr2[0];
    int32_t num_tracks = hdr2[1];
    if (num_tracks < 0) {
        PyErr_SetString(PyExc_ValueError, "Negative num_tracks in binary scenario");
        goto fail;
    }
    if ((size_t)num_tracks > (size_t)(end - p) / 4u) {
        PyErr_Format(PyExc_ValueError, "Truncated binary scenario file: %s", filepath);
        goto fail;
    }
    py_tracks = PyList_New((Py_ssize_t)num_tracks);
    if (!py_tracks) goto fail;
    for (int32_t i = 0; i < num_tracks; i++) {
        int32_t tid;
        memcpy(&tid, p + (size_t)i * 4u, 4);
        PyObject* v = PyLong_FromLong((long)tid);
        if (!v) goto fail;
        PyList_SET_ITEM(py_tracks, i, v);
    }
    p += (size_t)num_tracks * 4u;

    BBX_BIN_CHECK(8);
    memcpy(hdr2, p, 8);
    p += 8;
    int32_t num_objects = hdr2[0];
    int32_t num_roads = hdr2[1];
    if (num_objects < 0 || num_roads < 0) {
        PyErr_SetString(PyExc_ValueError, "Negative entity counts in binary scenario");
        goto fail;
    }
    {
        size_t max_entities = (size_t)(end - p) / 48u;
        if ((size_t)num_objects > max_entities ||
            (size_t)num_roads > max_entities ||
            (size_t)num_objects + (size_t)num_roads > max_entities) {
            PyErr_Format(PyExc_ValueError, "Truncated binary scenario file (entity count exceeds file size): %s", filepath);
            goto fail;
        }
    }

    py_objects = PyList_New((Py_ssize_t)num_objects);
    if (!py_objects) goto fail;
    for (int32_t i = 0; i < num_objects; i++) {
        int32_t ohdr[4];
        BBX_BIN_CHECK(16);
        memcpy(ohdr, p, 16);
        p += 16;
        int32_t scenario_id = ohdr[0], obj_type = ohdr[1], obj_id = ohdr[2], array_size = ohdr[3];
        if (array_size < 0) {
            PyErr_SetString(PyExc_ValueError, "Negative object array_size in binary scenario");
            goto fail;
        }
        if ((size_t)(end - p) < 32u || (size_t)array_size > ((size_t)(end - p) - 32u) / 32u) {
            PyErr_Format(PyExc_ValueError, "Truncated binary scenario file: %s", filepath);
            goto fail;
        }
        size_t nbytes = (size_t)array_size * 4u;

        npy_intp fdims[2] = {7, (npy_intp)array_size};
        PyObject* floats_2d = PyArray_SimpleNew(2, fdims, NPY_FLOAT32);
        if (!floats_2d) goto fail;
        if (nbytes > 0) memcpy(PyArray_DATA((PyArrayObject*)floats_2d), p, 7u * nbytes);
        p += 7u * nbytes;

        npy_intp vdim = (npy_intp)array_size;
        PyObject* traj_valid = PyArray_SimpleNew(1, &vdim, NPY_INT32);
        if (!traj_valid) { Py_DECREF(floats_2d); goto fail; }
        if (nbytes > 0) memcpy(PyArray_DATA((PyArrayObject*)traj_valid), p, nbytes);
        p += nbytes;

        float f6[6];
        int32_t i2[2];
        memcpy(f6, p, 24);
        memcpy(i2, p + 24, 8);
        p += 32;
        int32_t mark_as_expert = i2[0];
        int32_t num_exit_lanes = i2[1];
        if (num_exit_lanes < 0) {
            Py_DECREF(floats_2d); Py_DECREF(traj_valid);
            PyErr_SetString(PyExc_ValueError, "Negative num_exit_lanes in binary scenario");
            goto fail;
        }
        if ((size_t)num_exit_lanes > (size_t)(end - p) / 4u) {
            Py_DECREF(floats_2d); Py_DECREF(traj_valid);
            PyErr_Format(PyExc_ValueError, "Truncated binary scenario file: %s", filepath);
            goto fail;
        }
        p += (size_t)num_exit_lanes * 4u;

        npy_intp gdim = 3;
        PyObject* goal_pos = PyArray_SimpleNew(1, &gdim, NPY_FLOAT32);
        if (!goal_pos) { Py_DECREF(floats_2d); Py_DECREF(traj_valid); goto fail; }
        memcpy(PyArray_DATA((PyArrayObject*)goal_pos), f6 + 3, 12);

        PyObject* od = PyDict_New();
        PyObject* rows[7] = {0};
        int ok = (od != NULL);
        for (int r = 0; r < 7 && ok; r++) {
            rows[r] = bbx_make_f32_row_view(floats_2d, r, (npy_intp)array_size);
            if (!rows[r]) ok = 0;
        }
        Py_DECREF(floats_2d);

        PyObject *p_sid = NULL, *p_typ = NULL, *p_oid = NULL, *p_w = NULL, *p_l = NULL, *p_h = NULL, *p_mae = NULL;
        if (ok) {
            p_sid = PyLong_FromLong((long)scenario_id);
            p_typ = PyLong_FromLong((long)obj_type);
            p_oid = PyLong_FromLong((long)obj_id);
            p_w = PyFloat_FromDouble((double)f6[0]);
            p_l = PyFloat_FromDouble((double)f6[1]);
            p_h = PyFloat_FromDouble((double)f6[2]);
            p_mae = PyLong_FromLong((long)mark_as_expert);
            ok = (p_sid && p_typ && p_oid && p_w && p_l && p_h && p_mae);
        }
        if (ok) {
            ok = (PyDict_SetItem(od, K.scenario_id, p_sid) == 0 &&
                  PyDict_SetItem(od, K.type, p_typ) == 0 &&
                  PyDict_SetItem(od, K.id, p_oid) == 0 &&
                  PyDict_SetItem(od, K.traj_x, rows[0]) == 0 &&
                  PyDict_SetItem(od, K.traj_y, rows[1]) == 0 &&
                  PyDict_SetItem(od, K.traj_z, rows[2]) == 0 &&
                  PyDict_SetItem(od, K.traj_vx, rows[3]) == 0 &&
                  PyDict_SetItem(od, K.traj_vy, rows[4]) == 0 &&
                  PyDict_SetItem(od, K.traj_vz, rows[5]) == 0 &&
                  PyDict_SetItem(od, K.traj_heading, rows[6]) == 0 &&
                  PyDict_SetItem(od, K.traj_valid, traj_valid) == 0 &&
                  PyDict_SetItem(od, K.width, p_w) == 0 &&
                  PyDict_SetItem(od, K.length, p_l) == 0 &&
                  PyDict_SetItem(od, K.height, p_h) == 0 &&
                  PyDict_SetItem(od, K.goal_position, goal_pos) == 0 &&
                  PyDict_SetItem(od, K.mark_as_expert, p_mae) == 0);
        }
        for (int r = 0; r < 7; r++) Py_XDECREF(rows[r]);
        Py_DECREF(traj_valid);
        Py_DECREF(goal_pos);
        Py_XDECREF(p_sid); Py_XDECREF(p_typ); Py_XDECREF(p_oid);
        Py_XDECREF(p_w); Py_XDECREF(p_l); Py_XDECREF(p_h); Py_XDECREF(p_mae);
        if (!ok) { Py_XDECREF(od); goto fail; }
        PyList_SET_ITEM(py_objects, i, od);
    }

    if ((size_t)num_roads > (size_t)(end - p) / 48u) {
        PyErr_Format(PyExc_ValueError, "Truncated binary scenario file (road count exceeds remaining bytes): %s", filepath);
        goto fail;
    }
    py_roads = PyList_New((Py_ssize_t)num_roads);
    if (!py_roads) goto fail;
    for (int32_t i = 0; i < num_roads; i++) {
        int32_t rhdr[4];
        BBX_BIN_CHECK(16);
        memcpy(rhdr, p, 16);
        p += 16;
        int32_t scenario_id = rhdr[0], road_type = rhdr[1], road_id = rhdr[2], array_size = rhdr[3];
        if (array_size < 0) {
            PyErr_SetString(PyExc_ValueError, "Negative road array_size in binary scenario");
            goto fail;
        }
        if ((size_t)(end - p) < 32u || (size_t)array_size > ((size_t)(end - p) - 32u) / 12u) {
            PyErr_Format(PyExc_ValueError, "Truncated binary scenario file: %s", filepath);
            goto fail;
        }
        size_t nbytes = (size_t)array_size * 4u;

        PyObject *px = NULL, *py = NULL, *pz = NULL;
        if (array_size > 0) {
            npy_intp cdims[2] = {3, (npy_intp)array_size};
            PyObject* coords_2d = PyArray_SimpleNew(2, cdims, NPY_FLOAT32);
            if (!coords_2d) goto fail;
            memcpy(PyArray_DATA((PyArrayObject*)coords_2d), p, 3u * nbytes);
            p += 3u * nbytes;
            px = bbx_make_f32_row_view(coords_2d, 0, (npy_intp)array_size);
            py = bbx_make_f32_row_view(coords_2d, 1, (npy_intp)array_size);
            pz = bbx_make_f32_row_view(coords_2d, 2, (npy_intp)array_size);
            Py_DECREF(coords_2d);
        } else {
            npy_intp zdim = 0;
            px = PyArray_SimpleNew(1, &zdim, NPY_FLOAT32);
            py = PyArray_SimpleNew(1, &zdim, NPY_FLOAT32);
            pz = PyArray_SimpleNew(1, &zdim, NPY_FLOAT32);
        }
        if (!px || !py || !pz) { Py_XDECREF(px); Py_XDECREF(py); Py_XDECREF(pz); goto fail; }

        int32_t num_exit_lanes = 0;
        memcpy(&num_exit_lanes, p + 28, 4);
        p += 32;
        if (num_exit_lanes < 0 || (size_t)num_exit_lanes > (size_t)(end - p) / 4u) {
            Py_DECREF(px); Py_DECREF(py); Py_DECREF(pz);
            PyErr_Format(PyExc_ValueError, "Invalid or truncated road exit_lanes in: %s", filepath);
            goto fail;
        }
        PyObject* exit_list = PyList_New((Py_ssize_t)num_exit_lanes);
        if (!exit_list) { Py_DECREF(px); Py_DECREF(py); Py_DECREF(pz); goto fail; }
        for (int32_t j = 0; j < num_exit_lanes; j++) {
            int32_t el;
            memcpy(&el, p + (size_t)j * 4u, 4);
            PyObject* v = PyLong_FromLong((long)el);
            if (!v) { Py_DECREF(px); Py_DECREF(py); Py_DECREF(pz); Py_DECREF(exit_list); goto fail; }
            PyList_SET_ITEM(exit_list, j, v);
        }
        p += (size_t)num_exit_lanes * 4u;

        PyObject* rd = PyDict_New();
        PyObject* p_sid = PyLong_FromLong((long)scenario_id);
        PyObject* p_typ = PyLong_FromLong((long)road_type);
        PyObject* p_rid = PyLong_FromLong((long)road_id);
        int ok = (rd && p_sid && p_typ && p_rid &&
                  PyDict_SetItem(rd, K.scenario_id, p_sid) == 0 &&
                  PyDict_SetItem(rd, K.type, p_typ) == 0 &&
                  PyDict_SetItem(rd, K.id, p_rid) == 0 &&
                  PyDict_SetItem(rd, K.polyline_x, px) == 0 &&
                  PyDict_SetItem(rd, K.polyline_y, py) == 0 &&
                  PyDict_SetItem(rd, K.polyline_z, pz) == 0 &&
                  PyDict_SetItem(rd, K.exit_lanes, exit_list) == 0);
        Py_DECREF(px); Py_DECREF(py); Py_DECREF(pz); Py_DECREF(exit_list);
        Py_XDECREF(p_sid); Py_XDECREF(p_typ); Py_XDECREF(p_rid);
        if (!ok) { Py_XDECREF(rd); goto fail; }
        PyList_SET_ITEM(py_roads, i, rd);
    }

    #undef BBX_BIN_CHECK

    ret = PyDict_New();
    if (!ret) goto fail;
    {
        PyObject* p_sdc = PyLong_FromLong((long)sdc_track_index);
        if (!p_sdc ||
            PyDict_SetItem(ret, K.sdc_track_index, p_sdc) < 0 ||
            PyDict_SetItem(ret, K.tracks_to_predict, py_tracks) < 0 ||
            PyDict_SetItem(ret, K.objects, py_objects) < 0 ||
            PyDict_SetItem(ret, K.roads, py_roads) < 0) {
            Py_XDECREF(p_sdc);
            goto fail;
        }
        Py_DECREF(p_sdc);
    }
    Py_DECREF(py_tracks);
    Py_DECREF(py_objects);
    Py_DECREF(py_roads);
    free(buf);
    return ret;

fail:
    Py_XDECREF(py_tracks);
    Py_XDECREF(py_objects);
    Py_XDECREF(py_roads);
    Py_XDECREF(ret);
    free(buf);
    return NULL;
}

// ============================================================================
// CUSTOM-MODEL / WAVEFRONT MULTI-MAP EVALUATION & WOSAC FAST PATHS
// ============================================================================

static inline int bbx_drive_obs_dim(const Drive* env) {
    int ego_dim = (env->dynamics_model == JERK || env->emit_jerk_ego_obs)
        ? EGO_FEATURES_JERK : EGO_FEATURES_CLASSIC;
    int gs_extra = env->include_global_state ? GLOBAL_STATE_FEATURES : 0;
    int creward_dim = env->reward_conditioning ? CREWARD_FEATURES : 0;
    return ego_dim + PARTNER_FEATURES * env->max_obs_partners
        + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS + creward_dim + gs_extra;
}

// --- 1. Non-owning 1-env VecEnv subview handles ---

typedef struct BbxSubViewStorage {
    int num_envs;
    VecEnv* views;
    Env** env_ptrs;
} BbxSubViewStorage;

static void bbx_subview_storage_destructor(PyObject* cap) {
    BbxSubViewStorage* st = (BbxSubViewStorage*)PyCapsule_GetPointer(cap, "bbx.subview_storage");
    if (!st) {
        PyErr_Clear();
        return;
    }
    free(st->views);
    free(st->env_ptrs);
    free(st);
}

static PyObject* vec_create_subview_handles(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 1) {
        PyErr_SetString(PyExc_TypeError, "vec_create_subview_handles requires 1 argument: vec_handle");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    int n = vec->num_envs;
    BbxSubViewStorage* st = (BbxSubViewStorage*)calloc(1, sizeof(BbxSubViewStorage));
    if (!st) return PyErr_NoMemory();
    st->num_envs = n;
    st->views = (VecEnv*)calloc((size_t)n, sizeof(VecEnv));
    st->env_ptrs = (Env**)calloc((size_t)n, sizeof(Env*));
    if (!st->views || !st->env_ptrs) {
        free(st->views);
        free(st->env_ptrs);
        free(st);
        return PyErr_NoMemory();
    }

    for (int i = 0; i < n; i++) {
        st->env_ptrs[i] = vec->envs[i];
        st->views[i].envs = &st->env_ptrs[i];
        st->views[i].num_envs = 1;
        st->views[i].num_workers = 1;
    }

    PyObject* cap = PyCapsule_New(st, "bbx.subview_storage", bbx_subview_storage_destructor);
    if (!cap) {
        free(st->views);
        free(st->env_ptrs);
        free(st);
        return NULL;
    }

    PyObject* handles = PyList_New(n);
    if (!handles) {
        Py_DECREF(cap);
        return NULL;
    }
    for (int i = 0; i < n; i++) {
        PyObject* h = PyLong_FromVoidPtr(&st->views[i]);
        if (!h) {
            Py_DECREF(handles);
            Py_DECREF(cap);
            return NULL;
        }
        PyList_SET_ITEM(handles, i, h);
    }

    PyObject* ret = PyTuple_New(2);
    if (!ret) {
        Py_DECREF(handles);
        Py_DECREF(cap);
        return NULL;
    }
    PyTuple_SET_ITEM(ret, 0, handles);
    PyTuple_SET_ITEM(ret, 1, cap);
    return ret;
}

// --- 2. Per-env obs_ego_only_idx ---

static PyObject* vec_set_obs_ego_only_per_env(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(PyExc_TypeError, "vec_set_obs_ego_only_per_env requires (vec_handle, ego_action_indices)");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    PyObject* seq = bbx_sequence_fast(PyTuple_GetItem(args, 1), "ego_action_indices must be a sequence");
    if (!seq) return NULL;
    if ((int)PySequence_Fast_GET_SIZE(seq) != vec->num_envs) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "ego_action_indices length must match num_envs");
        return NULL;
    }
    PyObject** items = PySequence_Fast_ITEMS(seq);
    for (int i = 0; i < vec->num_envs; i++) {
        int ego_idx = (int)PyLong_AsLong(items[i]);
        if (PyErr_Occurred()) {
            Py_DECREF(seq);
            return NULL;
        }
        Drive* env = (Drive*)vec->envs[i];
        if (env) env->obs_ego_only_idx = ego_idx;
    }
    Py_DECREF(seq);
    Py_RETURN_NONE;
}

// --- 3. Parallel compute_observations ---

static void bbx_compute_obs_cb(int idx, void* ctx) {
    Drive** envs = (Drive**)ctx;
    Drive* env = envs[idx];
    if (env && !env->skip_observations && env->observations != NULL) {
        compute_observations(env);
    }
}

static PyObject* vec_compute_observations(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 1) {
        PyErr_SetString(PyExc_TypeError, "vec_compute_observations requires (vec_handle,)");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    Py_BEGIN_ALLOW_THREADS
    if (vec->num_workers > 1 && vec->num_envs >= 4) {
        bbx_drive_parallel_for(vec->num_envs, vec->num_workers, bbx_compute_obs_cb, vec->envs);
    } else {
        for (int i = 0; i < vec->num_envs; i++) {
            bbx_compute_obs_cb(i, vec->envs);
        }
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

// --- 4. Parallel IDM traffic configuration ---

typedef struct BbxIdmTrafficBatchCtx {
    Drive** envs;
    const int* ego_indices;
    float target_vel;
    float min_gap;
    float headway_time;
    float accel_max;
    float decel_max;
} BbxIdmTrafficBatchCtx;

static void bbx_configure_idm_traffic_cb(int i, void* ctx_v) {
    BbxIdmTrafficBatchCtx* c = (BbxIdmTrafficBatchCtx*)ctx_v;
    Drive* env = c->envs[i];
    if (!env) return;
    int ego_a = c->ego_indices[i];
    env->idm_min_gap = c->min_gap;
    env->idm_headway_time = c->headway_time;
    env->idm_accel_max = c->accel_max;
    env->idm_decel_max = c->decel_max;
    int na = env->active_agent_count;
    for (int a = 0; a < na; a++) {
        if (a == ego_a) continue;
        int ent_idx = env->active_agent_indices[a];
        Entity* ent = &env->entities[ent_idx];
        int prev_m = ent->movement_mode;
        ent->movement_mode = MOVEMENT_IDM;
        ent->idm_target_velocity = c->target_vel;
        if (prev_m != MOVEMENT_IDM || ent->route_size == 0) {
            build_route_for_agent(env, ent_idx);
        }
    }
    bbx_ensure_idm_routes(env);
}

static PyObject* vec_configure_idm_traffic_batch(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 7) {
        PyErr_SetString(
            PyExc_TypeError,
            "vec_configure_idm_traffic_batch requires (vec_handle, ego_action_indices, target_vel, min_gap, headway_time, accel_max, decel_max)"
        );
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    PyObject* seq = bbx_sequence_fast(PyTuple_GetItem(args, 1), "ego_action_indices must be a sequence");
    if (!seq) return NULL;
    int n = vec->num_envs;
    if ((int)PySequence_Fast_GET_SIZE(seq) != n) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "ego_action_indices length must match num_envs");
        return NULL;
    }

    float target_vel = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 2));
    float min_gap = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 3));
    float headway_time = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 4));
    float accel_max = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 5));
    float decel_max = (float)PyFloat_AsDouble(PyTuple_GetItem(args, 6));
    if (PyErr_Occurred()) {
        Py_DECREF(seq);
        return NULL;
    }

    int ego_stack[256];
    int* ego_buf = (n <= 256) ? ego_stack : (int*)malloc((size_t)n * sizeof(int));
    if (!ego_buf) {
        Py_DECREF(seq);
        return PyErr_NoMemory();
    }
    PyObject** items = PySequence_Fast_ITEMS(seq);
    for (int i = 0; i < n; i++) {
        ego_buf[i] = (int)PyLong_AsLong(items[i]);
        if (PyErr_Occurred()) {
            if (ego_buf != ego_stack) free(ego_buf);
            Py_DECREF(seq);
            return NULL;
        }
    }
    Py_DECREF(seq);

    BbxIdmTrafficBatchCtx ctx = {
        (Drive**)vec->envs, ego_buf, target_vel, min_gap, headway_time, accel_max, decel_max
    };
    Py_BEGIN_ALLOW_THREADS
    if (vec->num_workers > 1 && n >= 4) {
        bbx_drive_parallel_for(n, vec->num_workers, bbx_configure_idm_traffic_cb, &ctx);
    } else {
        for (int i = 0; i < n; i++) {
            bbx_configure_idm_traffic_cb(i, &ctx);
        }
    }
    Py_END_ALLOW_THREADS

    if (ego_buf != ego_stack) free(ego_buf);
    Py_RETURN_NONE;
}

static PyObject* vec_configure_expert_traffic_batch(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 2) {
        PyErr_SetString(
            PyExc_TypeError,
            "vec_configure_expert_traffic_batch requires (vec_handle, ego_action_indices)"
        );
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int n = vec->num_envs;

    PyObject* seq = bbx_sequence_fast(PyTuple_GetItem(args, 1), "ego_action_indices must be a sequence");
    if (!seq) return NULL;
    if ((int)PySequence_Fast_GET_SIZE(seq) != n) {
        Py_DECREF(seq);
        PyErr_SetString(PyExc_ValueError, "ego_action_indices length must match num_envs");
        return NULL;
    }
    int ego_stack[256];
    int* ego_buf = (n <= 256) ? ego_stack : (int*)malloc((size_t)n * sizeof(int));
    if (!ego_buf) {
        Py_DECREF(seq);
        return PyErr_NoMemory();
    }
    PyObject** items = PySequence_Fast_ITEMS(seq);
    for (int i = 0; i < n; i++) {
        ego_buf[i] = (int)PyLong_AsLong(items[i]);
        if (PyErr_Occurred()) {
            if (ego_buf != ego_stack) free(ego_buf);
            Py_DECREF(seq);
            return NULL;
        }
    }
    Py_DECREF(seq);

    Py_BEGIN_ALLOW_THREADS
    for (int i = 0; i < n; i++) {
        Drive* env = (Drive*)vec->envs[i];
        if (!env) continue;
        int ego_a = ego_buf[i];
        int na = env->active_agent_count;
        for (int a = 0; a < na; a++) {
            if (a == ego_a) continue;
            int ent_idx = env->active_agent_indices[a];
            env->entities[ent_idx].movement_mode = MOVEMENT_EXPERT;
        }
    }
    Py_END_ALLOW_THREADS

    if (ego_buf != ego_stack) free(ego_buf);
    Py_RETURN_NONE;
}

// --- 5. Parallel compact active-agent snapshot extraction ---

static inline void bbx_extract_env_agent_snapshot(
    const Drive* env,
    int ego_action_idx,
    float* out_agents_env,
    int max_agents,
    int32_t* out_count,
    double* out_ego_goal_2,
    double* out_world_mean_2) {
    if (!env) {
        if (out_count) *out_count = 0;
        if (out_ego_goal_2) { out_ego_goal_2[0] = NAN; out_ego_goal_2[1] = NAN; }
        if (out_world_mean_2) { out_world_mean_2[0] = 0.0; out_world_mean_2[1] = 0.0; }
        return;
    }
    int na = env->active_agent_count;
    int n_write = (na < max_agents) ? na : max_agents;
    if (n_write < 0) n_write = 0;
    if (out_count) *out_count = (int32_t)n_write;
    if (out_agents_env) {
        for (int a = 0; a < n_write; a++) {
            int ent_idx = env->active_agent_indices[a];
            const Entity* e = &env->entities[ent_idx];
            float* row = out_agents_env + (size_t)a * 8;
            row[0] = e->x;
            row[1] = e->y;
            row[2] = e->vx;
            row[3] = e->vy;
            row[4] = e->heading;
            row[5] = e->length;
            row[6] = e->width;
            row[7] = (float)e->type;
        }
    }
    if (out_ego_goal_2) {
        if (ego_action_idx >= 0 && ego_action_idx < na) {
            const Entity* ego = &env->entities[env->active_agent_indices[ego_action_idx]];
            out_ego_goal_2[0] = (double)ego->goal_position_x;
            out_ego_goal_2[1] = (double)ego->goal_position_y;
        } else {
            out_ego_goal_2[0] = NAN;
            out_ego_goal_2[1] = NAN;
        }
    }
    if (out_world_mean_2) {
        out_world_mean_2[0] = (double)env->world_mean_x;
        out_world_mean_2[1] = (double)env->world_mean_y;
    }
}

typedef struct BbxBatchSnapCtx {
    Drive** envs;
    const int32_t* ego_indices;
    float* out_agents;
    int max_agents;
    int32_t* out_counts;
    double* out_goals;
    double* out_world_means;
} BbxBatchSnapCtx;

static void bbx_batch_snap_cb(int i, void* ctx_v) {
    BbxBatchSnapCtx* c = (BbxBatchSnapCtx*)ctx_v;
    int ego_a = c->ego_indices ? (int)c->ego_indices[i] : 0;
    bbx_extract_env_agent_snapshot(
        c->envs[i],
        ego_a,
        c->out_agents ? (c->out_agents + (size_t)i * (size_t)c->max_agents * 8) : NULL,
        c->max_agents,
        c->out_counts ? &c->out_counts[i] : NULL,
        c->out_goals ? (c->out_goals + (size_t)i * 2) : NULL,
        c->out_world_means ? (c->out_world_means + (size_t)i * 2) : NULL
    );
}

static PyObject* vec_get_batch_agent_snapshots(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 6) {
        PyErr_SetString(
            PyExc_TypeError,
            "vec_get_batch_agent_snapshots requires 6 args: (vec_handle, ego_action_indices_i32_or_none, out_agents_f32, out_counts_i32, out_ego_goals_f64, out_world_means_f64_or_none)"
        );
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int B = vec->num_envs;

    PyObject* ego_obj = PyTuple_GetItem(args, 1);
    PyObject* agents_obj = PyTuple_GetItem(args, 2);
    PyObject* counts_obj = PyTuple_GetItem(args, 3);
    PyObject* goals_obj = PyTuple_GetItem(args, 4);
    PyObject* wm_obj = PyTuple_GetItem(args, 5);

    const int32_t* ego_ptr = NULL;
    if (ego_obj != Py_None) {
        if (!PyArray_Check(ego_obj)) {
            PyErr_SetString(PyExc_TypeError, "ego_action_indices must be int32 NumPy array or None");
            return NULL;
        }
        PyArrayObject* ea = (PyArrayObject*)ego_obj;
        if (PyArray_TYPE(ea) != NPY_INT32 || !PyArray_ISCONTIGUOUS(ea) ||
            PyArray_NDIM(ea) != 1 || PyArray_DIM(ea, 0) != B) {
            PyErr_SetString(PyExc_ValueError, "ego_action_indices must be contiguous int32[B]");
            return NULL;
        }
        ego_ptr = (const int32_t*)PyArray_DATA(ea);
    }

    if (!PyArray_Check(agents_obj) || !PyArray_Check(counts_obj) || !PyArray_Check(goals_obj)) {
        PyErr_SetString(PyExc_TypeError, "out_agents, out_counts, out_ego_goals must be NumPy arrays");
        return NULL;
    }
    PyArrayObject* agents_arr = (PyArrayObject*)agents_obj;
    PyArrayObject* counts_arr = (PyArrayObject*)counts_obj;
    PyArrayObject* goals_arr = (PyArrayObject*)goals_obj;
    if (PyArray_TYPE(agents_arr) != NPY_FLOAT32 || !PyArray_ISCONTIGUOUS(agents_arr) ||
        !PyArray_ISWRITEABLE(agents_arr) || PyArray_NDIM(agents_arr) != 3 ||
        PyArray_DIM(agents_arr, 0) != B || PyArray_DIM(agents_arr, 2) != 8) {
        PyErr_SetString(PyExc_ValueError, "out_agents must be writeable contiguous float32[B, max_agents, 8]");
        return NULL;
    }
    if (PyArray_TYPE(counts_arr) != NPY_INT32 || !PyArray_ISCONTIGUOUS(counts_arr) ||
        !PyArray_ISWRITEABLE(counts_arr) || PyArray_NDIM(counts_arr) != 1 ||
        PyArray_DIM(counts_arr, 0) != B) {
        PyErr_SetString(PyExc_ValueError, "out_counts must be writeable contiguous int32[B]");
        return NULL;
    }
    if (PyArray_TYPE(goals_arr) != NPY_FLOAT64 || !PyArray_ISCONTIGUOUS(goals_arr) ||
        !PyArray_ISWRITEABLE(goals_arr) || PyArray_NDIM(goals_arr) != 2 ||
        PyArray_DIM(goals_arr, 0) != B || PyArray_DIM(goals_arr, 1) != 2) {
        PyErr_SetString(PyExc_ValueError, "out_ego_goals must be writeable contiguous float64[B, 2]");
        return NULL;
    }

    double* wm_ptr = NULL;
    if (wm_obj != Py_None) {
        if (!PyArray_Check(wm_obj)) {
            PyErr_SetString(PyExc_TypeError, "out_world_means must be float64 NumPy array or None");
            return NULL;
        }
        PyArrayObject* wm_arr = (PyArrayObject*)wm_obj;
        if (PyArray_TYPE(wm_arr) != NPY_FLOAT64 || !PyArray_ISCONTIGUOUS(wm_arr) ||
            !PyArray_ISWRITEABLE(wm_arr) || PyArray_NDIM(wm_arr) != 2 ||
            PyArray_DIM(wm_arr, 0) != B || PyArray_DIM(wm_arr, 1) != 2) {
            PyErr_SetString(PyExc_ValueError, "out_world_means must be writeable contiguous float64[B, 2]");
            return NULL;
        }
        wm_ptr = (double*)PyArray_DATA(wm_arr);
    }

    BbxBatchSnapCtx ctx = {
        (Drive**)vec->envs,
        ego_ptr,
        (float*)PyArray_DATA(agents_arr),
        (int)PyArray_DIM(agents_arr, 1),
        (int32_t*)PyArray_DATA(counts_arr),
        (double*)PyArray_DATA(goals_arr),
        wm_ptr
    };

    Py_BEGIN_ALLOW_THREADS
    if (vec->num_workers > 1 && B >= 4) {
        bbx_drive_parallel_for(B, vec->num_workers, bbx_batch_snap_cb, &ctx);
    } else {
        for (int i = 0; i < B; i++) {
            bbx_batch_snap_cb(i, &ctx);
        }
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

// --- 6. Compact batch roadgraph extraction (mean-centered coords + world_means) ---

static PyObject* vec_get_batch_roadgraphs(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 1) {
        PyErr_SetString(PyExc_TypeError, "vec_get_batch_roadgraphs requires (vec_handle,)");
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int B = vec->num_envs;

    npy_intp off_dim = (npy_intp)(B + 1);
    npy_intp wm_dims[2] = {(npy_intp)B, 2};
    PyObject* poly_off_arr = PyArray_SimpleNew(1, &off_dim, NPY_INT32);
    PyObject* pt_off_arr = PyArray_SimpleNew(1, &off_dim, NPY_INT32);
    PyObject* wm_arr = PyArray_SimpleNew(2, wm_dims, NPY_FLOAT64);
    if (!poly_off_arr || !pt_off_arr || !wm_arr) {
        Py_XDECREF(poly_off_arr); Py_XDECREF(pt_off_arr); Py_XDECREF(wm_arr);
        return NULL;
    }
    int32_t* poly_off = (int32_t*)PyArray_DATA((PyArrayObject*)poly_off_arr);
    int32_t* pt_off = (int32_t*)PyArray_DATA((PyArrayObject*)pt_off_arr);
    double* wm_data = (double*)PyArray_DATA((PyArrayObject*)wm_arr);

    int32_t total_polys = 0;
    int32_t total_pts = 0;
    poly_off[0] = 0;
    pt_off[0] = 0;
    for (int i = 0; i < B; i++) {
        Drive* env = (Drive*)vec->envs[i];
        if (env) {
            wm_data[(size_t)i * 2] = (double)env->world_mean_x;
            wm_data[(size_t)i * 2 + 1] = (double)env->world_mean_y;
            for (int r = env->num_objects; r < env->num_entities; r++) {
                const Entity* e = &env->entities[r];
                if (e->array_size > 0) {
                    total_polys++;
                    total_pts += e->array_size;
                }
            }
        } else {
            wm_data[(size_t)i * 2] = 0.0;
            wm_data[(size_t)i * 2 + 1] = 0.0;
        }
        poly_off[i + 1] = total_polys;
        pt_off[i + 1] = total_pts;
    }

    npy_intp d_pts = (npy_intp)total_pts;
    npy_intp d_polys = (npy_intp)total_polys;
    PyObject* x_arr = PyArray_SimpleNew(1, &d_pts, NPY_FLOAT32);
    PyObject* y_arr = PyArray_SimpleNew(1, &d_pts, NPY_FLOAT32);
    PyObject* len_arr = PyArray_SimpleNew(1, &d_polys, NPY_INT32);
    PyObject* typ_arr = PyArray_SimpleNew(1, &d_polys, NPY_INT32);
    if (!x_arr || !y_arr || !len_arr || !typ_arr) {
        Py_DECREF(poly_off_arr); Py_DECREF(pt_off_arr); Py_DECREF(wm_arr);
        Py_XDECREF(x_arr); Py_XDECREF(y_arr); Py_XDECREF(len_arr); Py_XDECREF(typ_arr);
        return NULL;
    }

    float* x_data = (float*)PyArray_DATA((PyArrayObject*)x_arr);
    float* y_data = (float*)PyArray_DATA((PyArrayObject*)y_arr);
    int32_t* len_data = (int32_t*)PyArray_DATA((PyArrayObject*)len_arr);
    int32_t* typ_data = (int32_t*)PyArray_DATA((PyArrayObject*)typ_arr);

    Py_BEGIN_ALLOW_THREADS
    for (int i = 0; i < B; i++) {
        Drive* env = (Drive*)vec->envs[i];
        if (!env) continue;
        int32_t p_idx = poly_off[i];
        int32_t pt_idx = pt_off[i];
        for (int r = env->num_objects; r < env->num_entities; r++) {
            const Entity* e = &env->entities[r];
            int sz = e->array_size;
            if (sz <= 0) continue;
            len_data[p_idx] = sz;
            typ_data[p_idx] = e->type;
            p_idx++;
            memcpy(x_data + pt_idx, e->traj_x, (size_t)sz * sizeof(float));
            memcpy(y_data + pt_idx, e->traj_y, (size_t)sz * sizeof(float));
            pt_idx += sz;
        }
    }
    Py_END_ALLOW_THREADS

    PyObject* ret = PyDict_New();
    if (!ret) {
        Py_DECREF(poly_off_arr); Py_DECREF(pt_off_arr); Py_DECREF(wm_arr);
        Py_DECREF(x_arr); Py_DECREF(y_arr); Py_DECREF(len_arr); Py_DECREF(typ_arr);
        return NULL;
    }
    int ok = (
        PyDict_SetItemString(ret, "x", x_arr) == 0 &&
        PyDict_SetItemString(ret, "y", y_arr) == 0 &&
        PyDict_SetItemString(ret, "lengths", len_arr) == 0 &&
        PyDict_SetItemString(ret, "types", typ_arr) == 0 &&
        PyDict_SetItemString(ret, "env_poly_offsets", poly_off_arr) == 0 &&
        PyDict_SetItemString(ret, "env_point_offsets", pt_off_arr) == 0 &&
        PyDict_SetItemString(ret, "world_means", wm_arr) == 0
    );
    Py_DECREF(poly_off_arr); Py_DECREF(pt_off_arr); Py_DECREF(wm_arr);
    Py_DECREF(x_arr); Py_DECREF(y_arr); Py_DECREF(len_arr); Py_DECREF(typ_arr);
    if (!ok) {
        Py_DECREF(ret);
        return NULL;
    }
    return ret;
}

// --- 7. Direct parallel WOSAC trajectory step recorder ---

typedef struct BbxRecordGlobalStepCtx {
    Drive** envs;
    const int* offsets;
    int R;
    int T;
    int rollout_idx;
    int step_idx;
    float* out_x;
    float* out_y;
    float* out_z;
    float* out_heading;
    int32_t* out_id;
} BbxRecordGlobalStepCtx;

static void bbx_record_global_step_cb(int i, void* ctx_v) {
    BbxRecordGlobalStepCtx* c = (BbxRecordGlobalStepCtx*)ctx_v;
    Drive* env = c->envs[i];
    if (!env) return;
    int base = c->offsets[i];
    size_t rt_stride = (size_t)c->R * (size_t)c->T;
    size_t rt_off = (size_t)c->rollout_idx * (size_t)c->T + (size_t)c->step_idx;
    float wmx = env->world_mean_x;
    float wmy = env->world_mean_y;
    int na = env->active_agent_count;
    for (int a = 0; a < na; a++) {
        int agent_idx = env->active_agent_indices[a];
        const Entity* agent = &env->entities[agent_idx];
        int g = base + a;
        size_t dst = (size_t)g * rt_stride + rt_off;
        if (agent->removed) {
            c->out_x[dst] = -10000.0f;
            c->out_y[dst] = -10000.0f;
            c->out_z[dst] = 0.0f;
            c->out_heading[dst] = 0.0f;
        } else {
            c->out_x[dst] = agent->x + wmx;
            c->out_y[dst] = agent->y + wmy;
            c->out_z[dst] = agent->z;
            c->out_heading[dst] = agent->heading;
        }
        if (c->out_id) {
            c->out_id[g] = get_track_id_or_placeholder(env, agent_idx);
        }
    }
}

static PyObject* vec_record_global_agent_state_step(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 8) {
        PyErr_SetString(
            PyExc_TypeError,
            "vec_record_global_agent_state_step requires 8 args: (vec_handle, rollout_idx, step_idx, out_x, out_y, out_z, out_heading, out_id_or_none)"
        );
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;

    int rollout_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
    int step_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 2));
    if (PyErr_Occurred()) return NULL;

    PyObject* x_obj = PyTuple_GetItem(args, 3);
    PyObject* y_obj = PyTuple_GetItem(args, 4);
    PyObject* z_obj = PyTuple_GetItem(args, 5);
    PyObject* h_obj = PyTuple_GetItem(args, 6);
    PyObject* id_obj = PyTuple_GetItem(args, 7);

    if (!PyArray_Check(x_obj) || !PyArray_Check(y_obj) ||
        !PyArray_Check(z_obj) || !PyArray_Check(h_obj)) {
        PyErr_SetString(PyExc_TypeError, "out_x, out_y, out_z, out_heading must be NumPy arrays");
        return NULL;
    }
    PyArrayObject* arrs[4] = {
        (PyArrayObject*)x_obj, (PyArrayObject*)y_obj,
        (PyArrayObject*)z_obj, (PyArrayObject*)h_obj
    };
    npy_intp N = PyArray_DIM(arrs[0], 0);
    npy_intp R = (PyArray_NDIM(arrs[0]) == 3) ? PyArray_DIM(arrs[0], 1) : -1;
    npy_intp T = (PyArray_NDIM(arrs[0]) == 3) ? PyArray_DIM(arrs[0], 2) : -1;
    for (int k = 0; k < 4; k++) {
        if (PyArray_TYPE(arrs[k]) != NPY_FLOAT32 || !PyArray_ISCONTIGUOUS(arrs[k]) ||
            !PyArray_ISWRITEABLE(arrs[k]) || PyArray_NDIM(arrs[k]) != 3 ||
            PyArray_DIM(arrs[k], 0) != N || PyArray_DIM(arrs[k], 1) != R ||
            PyArray_DIM(arrs[k], 2) != T) {
            PyErr_SetString(PyExc_ValueError, "out_x/y/z/heading must be writeable contiguous float32[N, R, T] with matching shapes");
            return NULL;
        }
    }
    if (rollout_idx < 0 || rollout_idx >= R || step_idx < 0 || step_idx >= T) {
        PyErr_SetString(PyExc_IndexError, "rollout_idx or step_idx out of bounds");
        return NULL;
    }

    int32_t* id_ptr = NULL;
    if (id_obj != Py_None) {
        if (!PyArray_Check(id_obj)) {
            PyErr_SetString(PyExc_TypeError, "out_id must be int32 NumPy array or None");
            return NULL;
        }
        PyArrayObject* ida = (PyArrayObject*)id_obj;
        if (PyArray_TYPE(ida) != NPY_INT32 || !PyArray_ISCONTIGUOUS(ida) ||
            !PyArray_ISWRITEABLE(ida) || PyArray_NDIM(ida) != 1 || PyArray_DIM(ida, 0) != N) {
            PyErr_SetString(PyExc_ValueError, "out_id must be writeable contiguous int32[N]");
            return NULL;
        }
        id_ptr = (int32_t*)PyArray_DATA(ida);
    }

    int B = vec->num_envs;
    int off_stack[256];
    int* offsets = (B <= 256) ? off_stack : (int*)malloc((size_t)B * sizeof(int));
    if (!offsets) return PyErr_NoMemory();
    int total_agents = 0;
    for (int i = 0; i < B; i++) {
        offsets[i] = total_agents;
        Drive* env = (Drive*)vec->envs[i];
        if (env) total_agents += env->active_agent_count;
    }
    if (total_agents > N) {
        if (offsets != off_stack) free(offsets);
        PyErr_SetString(PyExc_ValueError, "Total active agents in VecEnv exceeds output array N");
        return NULL;
    }

    BbxRecordGlobalStepCtx ctx = {
        (Drive**)vec->envs, offsets, (int)R, (int)T, rollout_idx, step_idx,
        (float*)PyArray_DATA(arrs[0]), (float*)PyArray_DATA(arrs[1]),
        (float*)PyArray_DATA(arrs[2]), (float*)PyArray_DATA(arrs[3]),
        id_ptr
    };
    Py_BEGIN_ALLOW_THREADS
    if (vec->num_workers > 1 && B >= 4) {
        bbx_drive_parallel_for(B, vec->num_workers, bbx_record_global_step_cb, &ctx);
    } else {
        for (int i = 0; i < B; i++) {
            bbx_record_global_step_cb(i, &ctx);
        }
    }
    Py_END_ALLOW_THREADS

    if (offsets != off_stack) free(offsets);
    Py_RETURN_NONE;
}

// --- 7b. Fused single-barrier WOSAC contiguous stage recorder + step + commit ---

typedef struct BbxWosacStageStepCtx {
    Drive** envs;
    const int* offsets;
    const void* actions;
    int act_type;       // 0=record-only, 1=f32[N,2], 2=i32[N], 3=i64[N]
    int do_step;
    size_t row_off;     // step_idx * N
    float* stage_x;
    float* stage_y;
    float* stage_z;
    float* stage_h;
    int32_t* out_id;
} BbxWosacStageStepCtx;

static void bbx_wosac_stage_step_cb(int i, void* ctx_v) {
    BbxWosacStageStepCtx* c = (BbxWosacStageStepCtx*)ctx_v;
    Drive* env = c->envs[i];
    if (!env) return;
    int off = c->offsets[i];
    int na = env->active_agent_count;
    float wmx = env->world_mean_x;
    float wmy = env->world_mean_y;
    size_t base = c->row_off + (size_t)off;
    float* dx = c->stage_x + base;
    float* dy = c->stage_y + base;
    float* dz = c->stage_z + base;
    float* dh = c->stage_h + base;
    int32_t* did = c->out_id ? (c->out_id + off) : NULL;
    for (int a = 0; a < na; a++) {
        int agent_idx = env->active_agent_indices[a];
        const Entity* agent = &env->entities[agent_idx];
        if (agent->removed) {
            dx[a] = -10000.0f;
            dy[a] = -10000.0f;
            dz[a] = 0.0f;
            dh[a] = 0.0f;
        } else {
            dx[a] = agent->x + wmx;
            dy[a] = agent->y + wmy;
            dz[a] = agent->z;
            dh[a] = agent->heading;
        }
        if (did) {
            did[a] = get_track_id_or_placeholder(env, agent_idx);
        }
    }
    if (c->do_step) {
        if (c->actions && env->actions && na > 0) {
            if (c->act_type == 1 && env->action_type == 1) {
                memcpy(env->actions, (const float*)c->actions + (size_t)off * 2, (size_t)na * 2 * sizeof(float));
            } else if (c->act_type == 2 && env->action_type == 0) {
                memcpy(env->actions, (const int32_t*)c->actions + (size_t)off, (size_t)na * sizeof(int32_t));
            } else if (c->act_type == 3 && env->action_type == 0) {
                const int64_t* src = (const int64_t*)c->actions + (size_t)off;
                int* dst = (int*)env->actions;
                for (int a = 0; a < na; a++) dst[a] = (int)src[a];
            }
        }
        c_step(env);
    }
}

static PyObject* bbx_wosac_stage_impl(VecEnv* vec, PyObject* act_obj, int step_idx,
                                      PyObject* sx_obj, PyObject* sy_obj, PyObject* sz_obj, PyObject* sh_obj,
                                      PyObject* id_obj, int do_step) {
    if (!PyArray_Check(sx_obj) || !PyArray_Check(sy_obj) ||
        !PyArray_Check(sz_obj) || !PyArray_Check(sh_obj)) {
        PyErr_SetString(PyExc_TypeError, "stage_x, stage_y, stage_z, stage_h must be NumPy arrays");
        return NULL;
    }
    PyArrayObject* arrs[4] = {
        (PyArrayObject*)sx_obj, (PyArrayObject*)sy_obj,
        (PyArrayObject*)sz_obj, (PyArrayObject*)sh_obj
    };
    if (PyArray_NDIM(arrs[0]) != 2) {
        PyErr_SetString(PyExc_ValueError, "stage arrays must be 2D float32[T, N]");
        return NULL;
    }
    npy_intp T = PyArray_DIM(arrs[0], 0);
    npy_intp N = PyArray_DIM(arrs[0], 1);
    for (int k = 0; k < 4; k++) {
        if (PyArray_TYPE(arrs[k]) != NPY_FLOAT32 || !PyArray_ISCONTIGUOUS(arrs[k]) ||
            !PyArray_ISWRITEABLE(arrs[k]) || PyArray_NDIM(arrs[k]) != 2 ||
            PyArray_DIM(arrs[k], 0) != T || PyArray_DIM(arrs[k], 1) != N) {
            PyErr_SetString(PyExc_ValueError, "stage_x/y/z/h must be writeable contiguous float32[T, N] with matching shapes");
            return NULL;
        }
    }
    if (step_idx < 0 || step_idx >= T) {
        PyErr_SetString(PyExc_IndexError, "step_idx out of bounds");
        return NULL;
    }

    int32_t* id_ptr = NULL;
    if (id_obj != Py_None) {
        if (!PyArray_Check(id_obj)) {
            PyErr_SetString(PyExc_TypeError, "out_id must be int32 NumPy array or None");
            return NULL;
        }
        PyArrayObject* ida = (PyArrayObject*)id_obj;
        if (PyArray_TYPE(ida) != NPY_INT32 || !PyArray_ISCONTIGUOUS(ida) ||
            !PyArray_ISWRITEABLE(ida) || PyArray_NDIM(ida) != 1 || PyArray_DIM(ida, 0) != N) {
            PyErr_SetString(PyExc_ValueError, "out_id must be writeable contiguous int32[N]");
            return NULL;
        }
        id_ptr = (int32_t*)PyArray_DATA(ida);
    }

    const void* act_ptr = NULL;
    int act_type = 0;
    if (do_step && act_obj != Py_None) {
        if (!PyArray_Check(act_obj)) {
            PyErr_SetString(PyExc_TypeError, "actions must be a contiguous NumPy array or None");
            return NULL;
        }
        PyArrayObject* a = (PyArrayObject*)act_obj;
        if (!PyArray_ISCONTIGUOUS(a)) {
            PyErr_SetString(PyExc_ValueError, "actions must be C-contiguous");
            return NULL;
        }
        if (PyArray_TYPE(a) == NPY_FLOAT32 && PyArray_NDIM(a) == 2 &&
            PyArray_DIM(a, 0) >= N && PyArray_DIM(a, 1) == 2) {
            act_ptr = PyArray_DATA(a);
            act_type = 1;
        } else if (PyArray_TYPE(a) == NPY_INT32 && PyArray_SIZE(a) >= N) {
            act_ptr = PyArray_DATA(a);
            act_type = 2;
        } else if (PyArray_TYPE(a) == NPY_INT64 && PyArray_SIZE(a) >= N) {
            act_ptr = PyArray_DATA(a);
            act_type = 3;
        } else {
            PyErr_SetString(PyExc_ValueError, "actions must be contiguous float32[N, 2] or int32/int64[N]");
            return NULL;
        }
    }

    int B = vec->num_envs;
    int off_stack[1024];
    int* offsets = (B <= 1024) ? off_stack : (int*)malloc((size_t)B * sizeof(int));
    if (!offsets) return PyErr_NoMemory();
    int total_agents = 0;
    int all_rand_free = 1;
    for (int i = 0; i < B; i++) {
        offsets[i] = total_agents;
        Drive* env = (Drive*)vec->envs[i];
        if (!env) continue;
        total_agents += env->active_agent_count;
        if (do_step && !bbx_drive_is_rand_free(env)) {
            all_rand_free = 0;
        }
    }
    if (total_agents > N) {
        if (offsets != off_stack) free(offsets);
        PyErr_SetString(PyExc_ValueError, "Total active agents in VecEnv exceeds stage array N");
        return NULL;
    }

    // Validate action_type compatibility and discrete action bounds before entering C threads
    if (do_step && act_ptr) {
        for (int i = 0; i < B; i++) {
            Drive* env = (Drive*)vec->envs[i];
            if (!env || env->active_agent_count <= 0) continue;
            if (act_type == 1 && env->action_type != 1) {
                if (offsets != off_stack) free(offsets);
                PyErr_SetString(PyExc_ValueError, "Continuous float32[N, 2] actions passed to discrete Drive env");
                return NULL;
            }
            if ((act_type == 2 || act_type == 3) && env->action_type != 0) {
                if (offsets != off_stack) free(offsets);
                PyErr_SetString(PyExc_ValueError, "Discrete int32/int64[N] actions passed to continuous Drive env");
                return NULL;
            }
            if (act_type == 2 || act_type == 3) {
                int max_act = (env->dynamics_model == JERK) ? 12 : 91;
                int off = offsets[i];
                int na = env->active_agent_count;
                for (int a = 0; a < na; a++) {
                    int64_t av = (act_type == 2)
                        ? (int64_t)((const int32_t*)act_ptr)[off + a]
                        : ((const int64_t*)act_ptr)[off + a];
                    if (av < 0 || av >= max_act) {
                        if (offsets != off_stack) free(offsets);
                        PyErr_Format(PyExc_ValueError, "Discrete actions[%d]=%lld out of valid range [0, %d)",
                                     off + a, (long long)av, max_act);
                        return NULL;
                    }
                }
            }
        }
    }

    BbxWosacStageStepCtx ctx = {
        (Drive**)vec->envs, offsets, act_ptr, act_type, do_step,
        (size_t)step_idx * (size_t)N,
        (float*)PyArray_DATA(arrs[0]), (float*)PyArray_DATA(arrs[1]),
        (float*)PyArray_DATA(arrs[2]), (float*)PyArray_DATA(arrs[3]),
        id_ptr
    };
    if (!do_step || all_rand_free) {
        Py_BEGIN_ALLOW_THREADS
        if (vec->num_workers > 1 && B >= 4) {
            bbx_drive_parallel_for(B, vec->num_workers, bbx_wosac_stage_step_cb, &ctx);
        } else {
            for (int i = 0; i < B; i++) bbx_wosac_stage_step_cb(i, &ctx);
        }
        Py_END_ALLOW_THREADS
    } else {
        for (int i = 0; i < B; i++) bbx_wosac_stage_step_cb(i, &ctx);
    }

    if (offsets != off_stack) free(offsets);
    Py_RETURN_NONE;
}

static PyObject* vec_wosac_record_and_step(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 8) {
        PyErr_SetString(
            PyExc_TypeError,
            "vec_wosac_record_and_step requires 8 args: (vec_handle, actions, step_idx, stage_x, stage_y, stage_z, stage_h, out_id_or_none)"
        );
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    PyObject* act_obj = PyTuple_GetItem(args, 1);
    int step_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 2));
    if (PyErr_Occurred()) return NULL;
    return bbx_wosac_stage_impl(
        vec, act_obj, step_idx,
        PyTuple_GetItem(args, 3), PyTuple_GetItem(args, 4),
        PyTuple_GetItem(args, 5), PyTuple_GetItem(args, 6),
        PyTuple_GetItem(args, 7), 1
    );
}

static PyObject* vec_wosac_record_stage_step(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 7) {
        PyErr_SetString(
            PyExc_TypeError,
            "vec_wosac_record_stage_step requires 7 args: (vec_handle, step_idx, stage_x, stage_y, stage_z, stage_h, out_id_or_none)"
        );
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int step_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 1));
    if (PyErr_Occurred()) return NULL;
    return bbx_wosac_stage_impl(
        vec, Py_None, step_idx,
        PyTuple_GetItem(args, 2), PyTuple_GetItem(args, 3),
        PyTuple_GetItem(args, 4), PyTuple_GetItem(args, 5),
        PyTuple_GetItem(args, 6), 0
    );
}

typedef struct BbxWosacCommitCtx {
    int N;
    int R;
    int T;
    int rollout_idx;
    int blk_agents;
    int use_stream;
    const float* sx;
    const float* sy;
    const float* sz;
    const float* sh;
    float* ox;
    float* oy;
    float* oz;
    float* oh;
    uint8_t* ov;
} BbxWosacCommitCtx;

static inline void bbx_store_f32_row(float* dst, const float* src, int n, int use_stream) {
#if BBX_HAVE_X86_SIMD
    if (use_stream && n >= 16) {
        if (bbx_drive_has_avx512()) {
            bbx_drive_stream_obs_row_avx512(dst, (float*)src, n, n);
            return;
        }
        if (bbx_drive_has_avx2()) {
            bbx_drive_stream_obs_row_avx2(dst, (float*)src, n, n);
            return;
        }
    }
#endif
    (void)use_stream;
    memcpy(dst, src, (size_t)n * sizeof(float));
}

static void bbx_wosac_commit_cb(int blk_idx, void* ctx_v) {
    BbxWosacCommitCtx* c = (BbxWosacCommitCtx*)ctx_v;
    int g0 = blk_idx * c->blk_agents;
    int g1 = g0 + c->blk_agents;
    if (g1 > c->N) g1 = c->N;
    int N = c->N;
    int T = c->T;
    size_t rt_stride = (size_t)c->R * (size_t)T;
    size_t r_off = (size_t)c->rollout_idx * (size_t)T;
    int use_stream = c->use_stream;

    // 16-agent x 96-step L1-resident cache-tiled transpose (24 KB across 4 arrays):
    // reads coalesced 64B cache lines from (T, N) staging buffers and writes full
    // multi-cacheline contiguous rows (e.g. entire T=91 WOSAC row in one pass) so
    // aligned AVX-512/AVX2 non-temporal streaming stores execute cleanly on every row.
    enum { BBX_COMMIT_T_TILE = 96 };
    float tile_x[16][BBX_COMMIT_T_TILE] __attribute__((aligned(64)));
    float tile_y[16][BBX_COMMIT_T_TILE] __attribute__((aligned(64)));
    float tile_z[16][BBX_COMMIT_T_TILE] __attribute__((aligned(64)));
    float tile_h[16][BBX_COMMIT_T_TILE] __attribute__((aligned(64)));
    float x0_blk[16];
    uint8_t alive_blk[16];

    for (int gb = g0; gb < g1; gb += 16) {
        int gn = g1 - gb;
        if (gn > 16) gn = 16;
        if (c->ov) {
            for (int a = 0; a < gn; a++) {
                float x0 = c->sx[gb + a];
                x0_blk[a] = x0;
                alive_blk[a] = (!isfinite(x0) || x0 < -9000.0f) ? 0u : 1u;
            }
        }
        for (int t0 = 0; t0 < T; t0 += BBX_COMMIT_T_TILE) {
            int tn = T - t0;
            if (tn > BBX_COMMIT_T_TILE) tn = BBX_COMMIT_T_TILE;
            for (int dt = 0; dt < tn; dt++) {
                size_t srow = (size_t)(t0 + dt) * (size_t)N + (size_t)gb;
                const float* rx = c->sx + srow;
                const float* ry = c->sy + srow;
                const float* rz = c->sz + srow;
                const float* rh = c->sh + srow;
                for (int a = 0; a < gn; a++) {
                    tile_x[a][dt] = rx[a];
                    tile_y[a][dt] = ry[a];
                    tile_z[a][dt] = rz[a];
                    tile_h[a][dt] = rh[a];
                }
            }
            for (int a = 0; a < gn; a++) {
                size_t dst_off = (size_t)(gb + a) * rt_stride + r_off + (size_t)t0;
                bbx_store_f32_row(c->ox + dst_off, tile_x[a], tn, use_stream);
                bbx_store_f32_row(c->oy + dst_off, tile_y[a], tn, use_stream);
                bbx_store_f32_row(c->oz + dst_off, tile_z[a], tn, use_stream);
                bbx_store_f32_row(c->oh + dst_off, tile_h[a], tn, use_stream);
                if (c->ov) {
                    uint8_t* dv = c->ov + dst_off;
                    float x0 = x0_blk[a];
                    uint8_t alive = alive_blk[a];
                    for (int dt = 0; dt < tn; dt++) {
                        if (t0 == 0 && dt == 0) {
                            dv[0] = alive;
                        } else {
                            float xt = tile_x[a][dt];
                            if (alive && (!isfinite(xt) || xt < -9000.0f || fabsf(xt - x0) > 5000.0f)) {
                                alive = 0u;
                            }
                            dv[dt] = alive;
                        }
                    }
                    alive_blk[a] = alive;
                }
            }
        }
    }
#if BBX_HAVE_X86_SIMD
    if (use_stream) {
        _mm_sfence();
    }
#endif
}

static PyObject* vec_wosac_commit_rollout(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 11) {
        PyErr_SetString(
            PyExc_TypeError,
            "vec_wosac_commit_rollout requires 11 args: (stage_x, stage_y, stage_z, stage_h, rollout_idx, out_x, out_y, out_z, out_h, out_valid_or_none, num_workers)"
        );
        return NULL;
    }
    PyObject* st_objs[4] = {
        PyTuple_GetItem(args, 0), PyTuple_GetItem(args, 1),
        PyTuple_GetItem(args, 2), PyTuple_GetItem(args, 3)
    };
    int rollout_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 4));
    PyObject* out_objs[4] = {
        PyTuple_GetItem(args, 5), PyTuple_GetItem(args, 6),
        PyTuple_GetItem(args, 7), PyTuple_GetItem(args, 8)
    };
    PyObject* val_obj = PyTuple_GetItem(args, 9);
    int num_workers = (int)PyLong_AsLong(PyTuple_GetItem(args, 10));
    if (PyErr_Occurred()) return NULL;

    for (int k = 0; k < 4; k++) {
        if (!PyArray_Check(st_objs[k]) || !PyArray_Check(out_objs[k])) {
            PyErr_SetString(PyExc_TypeError, "stage and out arrays must be NumPy arrays");
            return NULL;
        }
    }
    PyArrayObject* sa[4] = {
        (PyArrayObject*)st_objs[0], (PyArrayObject*)st_objs[1],
        (PyArrayObject*)st_objs[2], (PyArrayObject*)st_objs[3]
    };
    PyArrayObject* oa[4] = {
        (PyArrayObject*)out_objs[0], (PyArrayObject*)out_objs[1],
        (PyArrayObject*)out_objs[2], (PyArrayObject*)out_objs[3]
    };
    if (PyArray_NDIM(sa[0]) != 2 || PyArray_NDIM(oa[0]) != 3) {
        PyErr_SetString(PyExc_ValueError, "stage must be 2D [T, N] and out must be 3D [N, R, T]");
        return NULL;
    }
    npy_intp T = PyArray_DIM(sa[0], 0);
    npy_intp N = PyArray_DIM(sa[0], 1);
    npy_intp R = PyArray_DIM(oa[0], 1);
    for (int k = 0; k < 4; k++) {
        if (PyArray_TYPE(sa[k]) != NPY_FLOAT32 || !PyArray_ISCONTIGUOUS(sa[k]) ||
            PyArray_NDIM(sa[k]) != 2 || PyArray_DIM(sa[k], 0) != T || PyArray_DIM(sa[k], 1) != N) {
            PyErr_SetString(PyExc_ValueError, "stage arrays must be contiguous float32[T, N]");
            return NULL;
        }
        if (PyArray_TYPE(oa[k]) != NPY_FLOAT32 || !PyArray_ISCONTIGUOUS(oa[k]) ||
            !PyArray_ISWRITEABLE(oa[k]) || PyArray_NDIM(oa[k]) != 3 ||
            PyArray_DIM(oa[k], 0) != N || PyArray_DIM(oa[k], 1) != R || PyArray_DIM(oa[k], 2) != T) {
            PyErr_SetString(PyExc_ValueError, "out arrays must be writeable contiguous float32[N, R, T]");
            return NULL;
        }
    }
    if (rollout_idx < 0 || rollout_idx >= R) {
        PyErr_SetString(PyExc_IndexError, "rollout_idx out of bounds");
        return NULL;
    }

    uint8_t* val_ptr = NULL;
    if (val_obj != Py_None) {
        if (!PyArray_Check(val_obj)) {
            PyErr_SetString(PyExc_TypeError, "out_valid must be bool/uint8[N, R, T] NumPy array or None");
            return NULL;
        }
        PyArrayObject* va = (PyArrayObject*)val_obj;
        if ((PyArray_TYPE(va) != NPY_BOOL && PyArray_TYPE(va) != NPY_UINT8) ||
            !PyArray_ISCONTIGUOUS(va) || !PyArray_ISWRITEABLE(va) ||
            PyArray_NDIM(va) != 3 || PyArray_DIM(va, 0) != N ||
            PyArray_DIM(va, 1) != R || PyArray_DIM(va, 2) != T) {
            PyErr_SetString(PyExc_ValueError, "out_valid must be writeable contiguous bool/uint8[N, R, T]");
            return NULL;
        }
        val_ptr = (uint8_t*)PyArray_DATA(va);
    }

    if (N == 0 || T == 0) Py_RETURN_NONE;
    if (num_workers < 1) num_workers = 1;
    int blk = 64;
    int n_blks = ((int)N + blk - 1) / blk;
    int use_stream = ((size_t)N * (size_t)R * (size_t)T * sizeof(float) >= (size_t)(32 * 1024 * 1024)) ? 1 : 0;
    BbxWosacCommitCtx ctx = {
        (int)N, (int)R, (int)T, rollout_idx, blk, use_stream,
        (const float*)PyArray_DATA(sa[0]), (const float*)PyArray_DATA(sa[1]),
        (const float*)PyArray_DATA(sa[2]), (const float*)PyArray_DATA(sa[3]),
        (float*)PyArray_DATA(oa[0]), (float*)PyArray_DATA(oa[1]),
        (float*)PyArray_DATA(oa[2]), (float*)PyArray_DATA(oa[3]),
        val_ptr
    };
    Py_BEGIN_ALLOW_THREADS
    if (num_workers > 1 && n_blks >= 2) {
        bbx_drive_parallel_for(n_blks, num_workers, bbx_wosac_commit_cb, &ctx);
    } else {
        for (int b = 0; b < n_blks; b++) bbx_wosac_commit_cb(b, &ctx);
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

#if BBX_HAVE_X86_SIMD
BBX_DRIVE_TARGET_AVX512 static void bbx_fill_i32_stream_avx512(int32_t* dst, int32_t val, size_t n) {
    uintptr_t addr = (uintptr_t)dst;
    size_t head = (size_t)(((64u - (addr & 63u)) & 63u) >> 2);
    if (head > n) head = n;
    for (size_t i = 0; i < head; i++) dst[i] = val;
    const __m512i v = _mm512_set1_epi32(val);
    size_t i = head;
    for (; i + 16 <= n; i += 16) {
        _mm512_stream_si512((__m512i*)(dst + i), v);
    }
    for (; i < n; i++) dst[i] = val;
}

BBX_DRIVE_TARGET_AVX2 static void bbx_fill_i32_stream_avx2(int32_t* dst, int32_t val, size_t n) {
    uintptr_t addr = (uintptr_t)dst;
    size_t head = (size_t)(((32u - (addr & 31u)) & 31u) >> 2);
    if (head > n) head = n;
    for (size_t i = 0; i < head; i++) dst[i] = val;
    const __m256i v = _mm256_set1_epi32(val);
    size_t i = head;
    for (; i + 8 <= n; i += 8) {
        _mm256_stream_si256((__m256i*)(dst + i), v);
    }
    for (; i < n; i++) dst[i] = val;
}
#endif

typedef struct BbxWosacFillIdCtx {
    int N;
    size_t rt;
    int blk;
    int use_stream;
    const int32_t* src;
    int32_t* dst;
} BbxWosacFillIdCtx;

static void bbx_wosac_fill_id_cb(int blk_idx, void* ctx_v) {
    BbxWosacFillIdCtx* c = (BbxWosacFillIdCtx*)ctx_v;
    int g0 = blk_idx * c->blk;
    int g1 = g0 + c->blk;
    if (g1 > c->N) g1 = c->N;
    size_t rt = c->rt;
#if BBX_HAVE_X86_SIMD
    int use_512 = c->use_stream && bbx_drive_has_avx512() && rt >= 16;
    int use_256 = c->use_stream && !use_512 && bbx_drive_has_avx2() && rt >= 8;
#endif
    for (int g = g0; g < g1; g++) {
        int32_t val = c->src[g];
        int32_t* row = c->dst + (size_t)g * rt;
#if BBX_HAVE_X86_SIMD
        if (use_512 && (((uintptr_t)row & 3u) == 0u)) {
            bbx_fill_i32_stream_avx512(row, val, rt);
            continue;
        }
        if (use_256 && (((uintptr_t)row & 3u) == 0u)) {
            bbx_fill_i32_stream_avx2(row, val, rt);
            continue;
        }
#endif
        for (size_t k = 0; k < rt; k++) row[k] = val;
    }
#if BBX_HAVE_X86_SIMD
    if (use_512 || use_256) {
        _mm_sfence();
    }
#endif
}

static PyObject* vec_wosac_fill_id(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 3) {
        PyErr_SetString(PyExc_TypeError, "vec_wosac_fill_id requires 3 args: (id_1d, out_id_3d, num_workers)");
        return NULL;
    }
    PyObject* src_obj = PyTuple_GetItem(args, 0);
    PyObject* dst_obj = PyTuple_GetItem(args, 1);
    int num_workers = (int)PyLong_AsLong(PyTuple_GetItem(args, 2));
    if (PyErr_Occurred()) return NULL;
    if (!PyArray_Check(src_obj) || !PyArray_Check(dst_obj)) {
        PyErr_SetString(PyExc_TypeError, "id_1d and out_id_3d must be NumPy arrays");
        return NULL;
    }
    PyArrayObject* sa = (PyArrayObject*)src_obj;
    PyArrayObject* da = (PyArrayObject*)dst_obj;
    if (PyArray_TYPE(sa) != NPY_INT32 || !PyArray_ISCONTIGUOUS(sa) ||
        (PyArray_NDIM(sa) != 1 && !(PyArray_NDIM(sa) == 2 && PyArray_DIM(sa, 1) == 1))) {
        PyErr_SetString(PyExc_ValueError, "id_1d must be contiguous int32[N] or int32[N, 1]");
        return NULL;
    }
    if (PyArray_TYPE(da) != NPY_INT32 || !PyArray_ISCONTIGUOUS(da) || !PyArray_ISWRITEABLE(da) ||
        PyArray_NDIM(da) != 3) {
        PyErr_SetString(PyExc_ValueError, "out_id_3d must be writeable contiguous int32[N, R, T]");
        return NULL;
    }
    npy_intp N = PyArray_DIM(da, 0);
    npy_intp R = PyArray_DIM(da, 1);
    npy_intp T = PyArray_DIM(da, 2);
    if (PyArray_DIM(sa, 0) != N) {
        PyErr_SetString(PyExc_ValueError, "id_1d length must match out_id_3d.shape[0]");
        return NULL;
    }
    if (N == 0 || R == 0 || T == 0) Py_RETURN_NONE;
    if (num_workers < 1) num_workers = 1;
    int blk = 64;
    int n_blks = ((int)N + blk - 1) / blk;
    size_t rt = (size_t)R * (size_t)T;
    int use_stream = ((size_t)N * rt * sizeof(int32_t) >= (size_t)(16 * 1024 * 1024)) ? 1 : 0;
    BbxWosacFillIdCtx ctx = {
        (int)N, rt, blk, use_stream,
        (const int32_t*)PyArray_DATA(sa),
        (int32_t*)PyArray_DATA(da)
    };
    Py_BEGIN_ALLOW_THREADS
    if (num_workers > 1 && n_blks >= 2) {
        bbx_drive_parallel_for(n_blks, num_workers, bbx_wosac_fill_id_cb, &ctx);
    } else {
        for (int b = 0; b < n_blks; b++) bbx_wosac_fill_id_cb(b, &ctx);
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

// --- 8..11. Wavefront Multi-Map Custom-Model Closed-Loop Eval Batch ---

typedef struct BbxEvalEnvSlot {
    int actual_map_id;
    int ego_action_idx;
    int active;
    int tick;
    int hist_count;
    double hist_x[4];
    double hist_y[4];
    float* pre_vxh_buf;
    int pre_obj_cap;
    double comp_totals[REWARD_COMPONENT_COUNT];
    double comp_totals_raw[REWARD_COMPONENT_COUNT];
    BbxEvalEpisodeResult ep;
    int has_ego_info;
    float log_completion_rate;
    float log_collision_rate;
    float log_offroad_rate;
    float log_episode_return;
    float log_score;
    float log_lane_alignment_rate;
    float log_lane_distance_count;
    float log_comfort_violations;
    float log_lane_aligned_steps;
    float log_lane_distance_avg;
    MapAsset* col_asset;
    double start_ms;
    double map_time_s;
    int finalized;
} BbxEvalEnvSlot;

typedef struct BbxEvalBatchState {
    VecEnv* vec;
    int num_envs;
    int episode_length;
    int should_end_on_done;
    int report_interval;
    int* agent_offsets;
    int total_agents;
    BbxEvalEnvSlot* slots;
} BbxEvalBatchState;

static void bbx_eval_batch_state_destructor(PyObject* cap) {
    BbxEvalBatchState* st = (BbxEvalBatchState*)PyCapsule_GetPointer(cap, "bbx.eval_batch_state");
    if (!st) {
        PyErr_Clear();
        return;
    }
    if (st->slots) {
        for (int i = 0; i < st->num_envs; i++) {
            free(st->slots[i].pre_vxh_buf);
            if (st->slots[i].col_asset) {
                map_asset_release(st->slots[i].col_asset);
            }
        }
        free(st->slots);
    }
    free(st->agent_offsets);
    free(st);
}

static void bbx_capture_eval_slot_final(Drive* env, BbxEvalEnvSlot* s) {
    if (s->finalized || !env) return;
    int ego_action_idx = s->ego_action_idx;
    if (ego_action_idx >= 0 && ego_action_idx < env->active_agent_count) {
        int vec_log_nonempty = (s->ep.has_vec_log && env->log.n >= (float)env->num_agents);
        if (vec_log_nonempty) {
            if (ego_action_idx == 0) {
                Log agg = env->log;
                int nkeys = (int)(sizeof(Log) / sizeof(float));
                float inv_n = agg.n;
                for (int k = 0; k < nkeys; k++) {
                    ((float*)&agg)[k] /= inv_n;
                }
                if (agg.goals_sampled_this_episode > 0.0f) {
                    agg.completion_rate = agg.goals_reached_this_episode / agg.goals_sampled_this_episode;
                }
                s->has_ego_info = 1;
                s->log_completion_rate = agg.completion_rate;
                s->log_collision_rate = agg.collision_rate;
                s->log_offroad_rate = agg.offroad_rate;
                s->log_episode_return = agg.episode_return;
                s->log_score = agg.score;
                s->log_lane_alignment_rate = agg.lane_alignment_rate;
                s->log_lane_distance_count = agg.lane_distance_count;
                s->log_comfort_violations = agg.comfort_violations;
                s->log_lane_aligned_steps = agg.lane_aligned_steps;
                s->log_lane_distance_avg = (agg.lane_distance_count > 0.0f)
                    ? (agg.lane_distance_avg / agg.lane_distance_count) : 0.0f;
            } else {
                s->has_ego_info = 0;
            }
        } else {
            const Log* alog = &env->logs[ego_action_idx];
            const Entity* ego = &env->entities[env->active_agent_indices[ego_action_idx]];
            s->has_ego_info = 1;
            s->log_completion_rate = (ego->goals_sampled_this_episode > 0.0f)
                ? (ego->goals_reached_this_episode / ego->goals_sampled_this_episode) : 0.0f;
            s->log_collision_rate = alog->collision_rate;
            s->log_offroad_rate = alog->offroad_rate;
            s->log_episode_return = alog->episode_return;
            s->log_score = -1.0f;
            s->log_lane_alignment_rate = alog->lane_alignment_rate;
            s->log_lane_distance_count = alog->lane_distance_count;
            s->log_comfort_violations = alog->comfort_violations;
            s->log_lane_aligned_steps = alog->lane_aligned_steps;
            s->log_lane_distance_avg = (alog->lane_distance_count > 0.0f)
                ? (alog->lane_distance_avg / alog->lane_distance_count) : 0.0f;
        }
    }
    if (s->ep.had_collision && s->ep.col_valid_rows && env->map_asset && !s->col_asset) {
        s->col_asset = map_asset_retain(env->map_asset);
    }
    s->map_time_s = (bbx_monotonic_ms() - s->start_ms) * 1e-3;
    s->finalized = 1;
}

static PyObject* vec_eval_batch_create(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 5) {
        PyErr_SetString(
            PyExc_TypeError,
            "vec_eval_batch_create requires 5 args: (vec_handle, ego_action_indices_i32, episode_length, should_end_on_done, report_interval)"
        );
        return NULL;
    }
    VecEnv* vec = unpack_vecenv(args);
    if (!vec) return NULL;
    int B = vec->num_envs;

    PyObject* ego_obj = PyTuple_GetItem(args, 1);
    if (!PyArray_Check(ego_obj)) {
        PyErr_SetString(PyExc_TypeError, "ego_action_indices must be contiguous int32[B] NumPy array");
        return NULL;
    }
    PyArrayObject* ego_arr = (PyArrayObject*)ego_obj;
    if (PyArray_TYPE(ego_arr) != NPY_INT32 || !PyArray_ISCONTIGUOUS(ego_arr) ||
        PyArray_NDIM(ego_arr) != 1 || PyArray_DIM(ego_arr, 0) != B) {
        PyErr_SetString(PyExc_ValueError, "ego_action_indices must be contiguous int32[B]");
        return NULL;
    }
    int episode_length = (int)PyLong_AsLong(PyTuple_GetItem(args, 2));
    int should_end_on_done = (int)PyLong_AsLong(PyTuple_GetItem(args, 3));
    int report_interval = (int)PyLong_AsLong(PyTuple_GetItem(args, 4));
    if (PyErr_Occurred()) return NULL;

    BbxEvalBatchState* st = (BbxEvalBatchState*)calloc(1, sizeof(BbxEvalBatchState));
    if (!st) return PyErr_NoMemory();
    st->vec = vec;
    st->num_envs = B;
    st->episode_length = episode_length;
    st->should_end_on_done = should_end_on_done ? 1 : 0;
    st->report_interval = report_interval;
    st->agent_offsets = (int*)calloc((size_t)B, sizeof(int));
    st->slots = (BbxEvalEnvSlot*)calloc((size_t)B, sizeof(BbxEvalEnvSlot));
    if (!st->agent_offsets || !st->slots) {
        free(st->agent_offsets);
        free(st->slots);
        free(st);
        return PyErr_NoMemory();
    }

    const int32_t* ego_idx = (const int32_t*)PyArray_DATA(ego_arr);
    double now_ms = bbx_monotonic_ms();
    int total_agents = 0;
    for (int i = 0; i < B; i++) {
        Drive* env = (Drive*)vec->envs[i];
        BbxEvalEnvSlot* s = &st->slots[i];
        st->agent_offsets[i] = total_agents;
        s->actual_map_id = env ? env->map_id : -1;
        s->ego_action_idx = (int)ego_idx[i];
        s->ep.final_goal_distance = INFINITY;
        s->ep.col_step = -1;
        s->ep.col_other_idx = -1;
        s->start_ms = now_ms;
        if (env) {
            total_agents += env->active_agent_count;
            if (env->num_objects > 0) {
                s->pre_vxh_buf = (float*)malloc((size_t)env->num_objects * 3 * sizeof(float));
                if (!s->pre_vxh_buf) {
                    for (int j = 0; j < i; j++) free(st->slots[j].pre_vxh_buf);
                    free(st->agent_offsets);
                    free(st->slots);
                    free(st);
                    return PyErr_NoMemory();
                }
                s->pre_obj_cap = env->num_objects;
            }
            s->active = (s->ego_action_idx >= 0 && s->ego_action_idx < env->active_agent_count && episode_length > 0) ? 1 : 0;
        }
    }
    st->total_agents = total_agents;

    PyObject* cap = PyCapsule_New(st, "bbx.eval_batch_state", bbx_eval_batch_state_destructor);
    if (!cap) {
        for (int i = 0; i < B; i++) free(st->slots[i].pre_vxh_buf);
        free(st->agent_offsets);
        free(st->slots);
        free(st);
        return NULL;
    }
    return cap;
}

typedef struct BbxEvalGatherCtx {
    BbxEvalBatchState* st;
    uint8_t* active_mask;
    float* out_ego_obs;
    int obs_dim;
    float* out_snap;
    int max_agents;
    int32_t* out_counts;
    double* out_goals;
} BbxEvalGatherCtx;

static void bbx_eval_gather_cb(int i, void* ctx_v) {
    BbxEvalGatherCtx* c = (BbxEvalGatherCtx*)ctx_v;
    BbxEvalEnvSlot* s = &c->st->slots[i];
    if (c->active_mask) c->active_mask[i] = (uint8_t)s->active;
    if (!s->active) return;
    Drive* env = (Drive*)c->st->vec->envs[i];
    if (!env) return;

    if (c->out_ego_obs && env->observations != NULL) {
        int odim = bbx_drive_obs_dim(env);
        if (odim == c->obs_dim) {
            const float* src = (const float*)env->observations + (size_t)s->ego_action_idx * (size_t)odim;
            memcpy(c->out_ego_obs + (size_t)i * (size_t)odim, src, (size_t)odim * sizeof(float));
        }
    }
    if (c->out_snap || c->out_counts || c->out_goals) {
        bbx_extract_env_agent_snapshot(
            env,
            s->ego_action_idx,
            c->out_snap ? (c->out_snap + (size_t)i * (size_t)c->max_agents * 8) : NULL,
            c->max_agents,
            c->out_counts ? &c->out_counts[i] : NULL,
            c->out_goals ? (c->out_goals + (size_t)i * 2) : NULL,
            NULL
        );
    }
}

static int bbx_parse_optional_eval_outputs(
    int B,
    PyObject* ego_obs_obj,
    PyObject* snap_obj,
    PyObject* counts_obj,
    PyObject* goals_obj,
    float** out_ego_obs,
    int* out_obs_dim,
    float** out_snap,
    int* out_max_agents,
    int32_t** out_counts,
    double** out_goals) {
    *out_ego_obs = NULL;
    *out_obs_dim = 0;
    *out_snap = NULL;
    *out_max_agents = 0;
    *out_counts = NULL;
    *out_goals = NULL;

    if (ego_obs_obj != Py_None) {
        if (!PyArray_Check(ego_obs_obj)) {
            PyErr_SetString(PyExc_TypeError, "out_ego_obs must be float32[B, obs_dim] or None");
            return -1;
        }
        PyArrayObject* a = (PyArrayObject*)ego_obs_obj;
        if (PyArray_TYPE(a) != NPY_FLOAT32 || !PyArray_ISCONTIGUOUS(a) || !PyArray_ISWRITEABLE(a) ||
            PyArray_NDIM(a) != 2 || PyArray_DIM(a, 0) != B) {
            PyErr_SetString(PyExc_ValueError, "out_ego_obs must be writeable contiguous float32[B, obs_dim]");
            return -1;
        }
        *out_ego_obs = (float*)PyArray_DATA(a);
        *out_obs_dim = (int)PyArray_DIM(a, 1);
    }
    if (snap_obj != Py_None) {
        if (!PyArray_Check(snap_obj)) {
            PyErr_SetString(PyExc_TypeError, "out_snap must be float32[B, max_agents, 8] or None");
            return -1;
        }
        PyArrayObject* a = (PyArrayObject*)snap_obj;
        if (PyArray_TYPE(a) != NPY_FLOAT32 || !PyArray_ISCONTIGUOUS(a) || !PyArray_ISWRITEABLE(a) ||
            PyArray_NDIM(a) != 3 || PyArray_DIM(a, 0) != B || PyArray_DIM(a, 2) != 8) {
            PyErr_SetString(PyExc_ValueError, "out_snap must be writeable contiguous float32[B, max_agents, 8]");
            return -1;
        }
        *out_snap = (float*)PyArray_DATA(a);
        *out_max_agents = (int)PyArray_DIM(a, 1);
    }
    if (counts_obj != Py_None) {
        if (!PyArray_Check(counts_obj)) {
            PyErr_SetString(PyExc_TypeError, "out_counts must be int32[B] or None");
            return -1;
        }
        PyArrayObject* a = (PyArrayObject*)counts_obj;
        if (PyArray_TYPE(a) != NPY_INT32 || !PyArray_ISCONTIGUOUS(a) || !PyArray_ISWRITEABLE(a) ||
            PyArray_NDIM(a) != 1 || PyArray_DIM(a, 0) != B) {
            PyErr_SetString(PyExc_ValueError, "out_counts must be writeable contiguous int32[B]");
            return -1;
        }
        *out_counts = (int32_t*)PyArray_DATA(a);
    }
    if (goals_obj != Py_None) {
        if (!PyArray_Check(goals_obj)) {
            PyErr_SetString(PyExc_TypeError, "out_goals must be float64[B, 2] or None");
            return -1;
        }
        PyArrayObject* a = (PyArrayObject*)goals_obj;
        if (PyArray_TYPE(a) != NPY_FLOAT64 || !PyArray_ISCONTIGUOUS(a) || !PyArray_ISWRITEABLE(a) ||
            PyArray_NDIM(a) != 2 || PyArray_DIM(a, 0) != B || PyArray_DIM(a, 1) != 2) {
            PyErr_SetString(PyExc_ValueError, "out_goals must be writeable contiguous float64[B, 2]");
            return -1;
        }
        *out_goals = (double*)PyArray_DATA(a);
    }
    return 0;
}

static PyObject* vec_eval_batch_gather_inputs(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 6) {
        PyErr_SetString(
            PyExc_TypeError,
            "vec_eval_batch_gather_inputs requires 6 args: (batch_state_cap, active_mask_u8_or_none, out_ego_obs, out_snap, out_counts, out_goals)"
        );
        return NULL;
    }
    BbxEvalBatchState* st = (BbxEvalBatchState*)PyCapsule_GetPointer(PyTuple_GetItem(args, 0), "bbx.eval_batch_state");
    if (!st) return NULL;
    int B = st->num_envs;

    uint8_t* active_mask = NULL;
    PyObject* mask_obj = PyTuple_GetItem(args, 1);
    if (mask_obj != Py_None) {
        if (!PyArray_Check(mask_obj)) {
            PyErr_SetString(PyExc_TypeError, "active_mask must be uint8[B] or None");
            return NULL;
        }
        PyArrayObject* ma = (PyArrayObject*)mask_obj;
        if ((PyArray_TYPE(ma) != NPY_UINT8 && PyArray_TYPE(ma) != NPY_BOOL) ||
            !PyArray_ISCONTIGUOUS(ma) || !PyArray_ISWRITEABLE(ma) ||
            PyArray_NDIM(ma) != 1 || PyArray_DIM(ma, 0) != B) {
            PyErr_SetString(PyExc_ValueError, "active_mask must be writeable contiguous uint8/bool[B]");
            return NULL;
        }
        active_mask = (uint8_t*)PyArray_DATA(ma);
    }

    BbxEvalGatherCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.st = st;
    ctx.active_mask = active_mask;
    if (bbx_parse_optional_eval_outputs(
            B,
            PyTuple_GetItem(args, 2),
            PyTuple_GetItem(args, 3),
            PyTuple_GetItem(args, 4),
            PyTuple_GetItem(args, 5),
            &ctx.out_ego_obs, &ctx.obs_dim,
            &ctx.out_snap, &ctx.max_agents,
            &ctx.out_counts, &ctx.out_goals) < 0) {
        return NULL;
    }

    int nw = st->vec->num_workers;
    Py_BEGIN_ALLOW_THREADS
    if (nw > 1 && B >= 4) {
        bbx_drive_parallel_for(B, nw, bbx_eval_gather_cb, &ctx);
    } else {
        for (int i = 0; i < B; i++) {
            bbx_eval_gather_cb(i, &ctx);
        }
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

typedef struct BbxEvalStepCtx {
    BbxEvalBatchState* st;
    const void* ego_actions;
    int ego_act_type;       // 0=none, 1=f32[B,2], 2=i32[B], 3=i64[B]
    const void* full_actions;
    int full_act_type;      // 0=none, 1=f32[N,2], 2=i32[N], 3=i64[N]
    uint8_t* active_mask;
    int step_idx;
    float* out_ego_obs;
    int obs_dim;
    float* out_snap;
    int max_agents;
    int32_t* out_counts;
    double* out_goals;
} BbxEvalStepCtx;

static void bbx_eval_batch_step_cb(int i, void* ctx_v) {
    BbxEvalStepCtx* c = (BbxEvalStepCtx*)ctx_v;
    BbxEvalBatchState* st = c->st;
    BbxEvalEnvSlot* s = &st->slots[i];
    if (!s->active) {
        if (c->active_mask) c->active_mask[i] = 0;
        return;
    }
    Drive* env = (Drive*)st->vec->envs[i];
    if (!env) {
        s->active = 0;
        if (c->active_mask) c->active_mask[i] = 0;
        return;
    }

    int na = env->active_agent_count;
    int off = st->agent_offsets[i];
    if (c->full_actions && env->actions && na > 0) {
        if (c->full_act_type == 1 && env->action_type == 1) {
            memcpy(env->actions, (const float*)c->full_actions + (size_t)off * 2, (size_t)na * 2 * sizeof(float));
        } else if (c->full_act_type == 2 && env->action_type == 0) {
            memcpy(env->actions, (const int32_t*)c->full_actions + (size_t)off, (size_t)na * sizeof(int32_t));
        } else if (c->full_act_type == 3 && env->action_type == 0) {
            const int64_t* src = (const int64_t*)c->full_actions + (size_t)off;
            int* dst = (int*)env->actions;
            for (int a = 0; a < na; a++) dst[a] = (int)src[a];
        }
    }
    if (c->ego_actions && env->actions && s->ego_action_idx >= 0 && s->ego_action_idx < na) {
        if (c->ego_act_type == 1 && env->action_type == 1) {
            const float* src = (const float*)c->ego_actions + (size_t)i * 2;
            float* dst = (float*)env->actions + (size_t)s->ego_action_idx * 2;
            dst[0] = src[0];
            dst[1] = src[1];
        } else if (c->ego_act_type == 2 && env->action_type == 0) {
            ((int*)env->actions)[s->ego_action_idx] = ((const int32_t*)c->ego_actions)[i];
        } else if (c->ego_act_type == 3 && env->action_type == 0) {
            ((int*)env->actions)[s->ego_action_idx] = (int)((const int64_t*)c->ego_actions)[i];
        }
    }

    int done = bbx_eval_step_advance(
        env, s->ego_action_idx, c->step_idx, st->episode_length, st->should_end_on_done,
        st->report_interval, &s->tick, s->pre_vxh_buf, s->pre_obj_cap,
        s->hist_x, s->hist_y, &s->hist_count, s->comp_totals, s->comp_totals_raw, &s->ep
    );
    if (done) {
        s->active = 0;
        bbx_capture_eval_slot_final(env, s);
        if (c->active_mask) c->active_mask[i] = 0;
        return;
    }

    if (c->active_mask) c->active_mask[i] = 1;
    if (c->out_ego_obs && env->observations != NULL) {
        int odim = bbx_drive_obs_dim(env);
        if (odim == c->obs_dim) {
            const float* src = (const float*)env->observations + (size_t)s->ego_action_idx * (size_t)odim;
            memcpy(c->out_ego_obs + (size_t)i * (size_t)odim, src, (size_t)odim * sizeof(float));
        }
    }
    if (c->out_snap || c->out_counts || c->out_goals) {
        bbx_extract_env_agent_snapshot(
            env,
            s->ego_action_idx,
            c->out_snap ? (c->out_snap + (size_t)i * (size_t)c->max_agents * 8) : NULL,
            c->max_agents,
            c->out_counts ? &c->out_counts[i] : NULL,
            c->out_goals ? (c->out_goals + (size_t)i * 2) : NULL,
            NULL
        );
    }
}

static PyObject* vec_eval_batch_step(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 10) {
        PyErr_SetString(
            PyExc_TypeError,
            "vec_eval_batch_step requires 10 args: (batch_state_cap, ego_actions, full_actions, active_mask_u8, step_idx, num_workers, out_ego_obs, out_snap, out_counts, out_goals)"
        );
        return NULL;
    }
    BbxEvalBatchState* st = (BbxEvalBatchState*)PyCapsule_GetPointer(PyTuple_GetItem(args, 0), "bbx.eval_batch_state");
    if (!st) return NULL;
    int B = st->num_envs;

    BbxEvalStepCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.st = st;

    PyObject* ego_act_obj = PyTuple_GetItem(args, 1);
    if (ego_act_obj != Py_None) {
        if (!PyArray_Check(ego_act_obj)) {
            PyErr_SetString(PyExc_TypeError, "ego_actions must be a contiguous NumPy array or None");
            return NULL;
        }
        PyArrayObject* a = (PyArrayObject*)ego_act_obj;
        if (!PyArray_ISCONTIGUOUS(a)) {
            PyErr_SetString(PyExc_ValueError, "ego_actions must be contiguous");
            return NULL;
        }
        if (PyArray_TYPE(a) == NPY_FLOAT32 && PyArray_NDIM(a) == 2 &&
            PyArray_DIM(a, 0) == B && PyArray_DIM(a, 1) == 2) {
            ctx.ego_actions = PyArray_DATA(a);
            ctx.ego_act_type = 1;
        } else if (PyArray_TYPE(a) == NPY_INT32 && PyArray_SIZE(a) == B) {
            ctx.ego_actions = PyArray_DATA(a);
            ctx.ego_act_type = 2;
        } else if (PyArray_TYPE(a) == NPY_INT64 && PyArray_SIZE(a) == B) {
            ctx.ego_actions = PyArray_DATA(a);
            ctx.ego_act_type = 3;
        } else {
            PyErr_SetString(PyExc_ValueError, "ego_actions must be float32[B, 2] or int32/int64[B]");
            return NULL;
        }
    }

    PyObject* full_act_obj = PyTuple_GetItem(args, 2);
    if (full_act_obj != Py_None) {
        if (!PyArray_Check(full_act_obj)) {
            PyErr_SetString(PyExc_TypeError, "full_actions must be a contiguous NumPy array or None");
            return NULL;
        }
        PyArrayObject* a = (PyArrayObject*)full_act_obj;
        if (!PyArray_ISCONTIGUOUS(a)) {
            PyErr_SetString(PyExc_ValueError, "full_actions must be contiguous");
            return NULL;
        }
        if (PyArray_TYPE(a) == NPY_FLOAT32 && PyArray_NDIM(a) == 2 &&
            PyArray_DIM(a, 0) == st->total_agents && PyArray_DIM(a, 1) == 2) {
            ctx.full_actions = PyArray_DATA(a);
            ctx.full_act_type = 1;
        } else if (PyArray_TYPE(a) == NPY_INT32 && PyArray_SIZE(a) == st->total_agents) {
            ctx.full_actions = PyArray_DATA(a);
            ctx.full_act_type = 2;
        } else if (PyArray_TYPE(a) == NPY_INT64 && PyArray_SIZE(a) == st->total_agents) {
            ctx.full_actions = PyArray_DATA(a);
            ctx.full_act_type = 3;
        } else {
            PyErr_SetString(PyExc_ValueError, "full_actions must be float32[total_agents, 2] or int32/int64[total_agents]");
            return NULL;
        }
    }

    PyObject* mask_obj = PyTuple_GetItem(args, 3);
    if (mask_obj != Py_None) {
        if (!PyArray_Check(mask_obj)) {
            PyErr_SetString(PyExc_TypeError, "active_mask must be uint8/bool[B] or None");
            return NULL;
        }
        PyArrayObject* ma = (PyArrayObject*)mask_obj;
        if ((PyArray_TYPE(ma) != NPY_UINT8 && PyArray_TYPE(ma) != NPY_BOOL) ||
            !PyArray_ISCONTIGUOUS(ma) || !PyArray_ISWRITEABLE(ma) ||
            PyArray_NDIM(ma) != 1 || PyArray_DIM(ma, 0) != B) {
            PyErr_SetString(PyExc_ValueError, "active_mask must be writeable contiguous uint8/bool[B]");
            return NULL;
        }
        ctx.active_mask = (uint8_t*)PyArray_DATA(ma);
    }

    ctx.step_idx = (int)PyLong_AsLong(PyTuple_GetItem(args, 4));
    int num_workers = (int)PyLong_AsLong(PyTuple_GetItem(args, 5));
    if (PyErr_Occurred()) return NULL;
    if (num_workers <= 0) num_workers = st->vec->num_workers;
    if (num_workers < 1) num_workers = 1;

    if (bbx_parse_optional_eval_outputs(
            B,
            PyTuple_GetItem(args, 6),
            PyTuple_GetItem(args, 7),
            PyTuple_GetItem(args, 8),
            PyTuple_GetItem(args, 9),
            &ctx.out_ego_obs, &ctx.obs_dim,
            &ctx.out_snap, &ctx.max_agents,
            &ctx.out_counts, &ctx.out_goals) < 0) {
        return NULL;
    }

    int all_rand_free = 1;
    for (int i = 0; i < B; i++) {
        Drive* env = (Drive*)st->vec->envs[i];
        if (!env) continue;
        if (!bbx_drive_is_rand_free(env)) {
            all_rand_free = 0;
        }
        // Validate discrete action indices before entering C threads to prevent OOB reads in move_dynamics
        if (st->slots[i].active && env->action_type == 0) {
            int max_act = (env->dynamics_model == JERK) ? 12 : 91;
            if (ctx.ego_actions && (ctx.ego_act_type == 2 || ctx.ego_act_type == 3)) {
                int64_t av = (ctx.ego_act_type == 2)
                    ? (int64_t)((const int32_t*)ctx.ego_actions)[i]
                    : ((const int64_t*)ctx.ego_actions)[i];
                if (av < 0 || av >= max_act) {
                    PyErr_Format(
                        PyExc_ValueError,
                        "Discrete ego_actions[%d]=%lld out of valid range [0, %d)",
                        i, (long long)av, max_act
                    );
                    return NULL;
                }
            }
            if (ctx.full_actions && (ctx.full_act_type == 2 || ctx.full_act_type == 3)) {
                int na = env->active_agent_count;
                int off = st->agent_offsets[i];
                for (int a = 0; a < na; a++) {
                    int64_t av = (ctx.full_act_type == 2)
                        ? (int64_t)((const int32_t*)ctx.full_actions)[off + a]
                        : ((const int64_t*)ctx.full_actions)[off + a];
                    if (av < 0 || av >= max_act) {
                        PyErr_Format(
                            PyExc_ValueError,
                            "Discrete full_actions[%d]=%lld out of valid range [0, %d)",
                            off + a, (long long)av, max_act
                        );
                        return NULL;
                    }
                }
            } else if (env->actions) {
                int na = env->active_agent_count;
                int ego_a = (ctx.ego_actions && (ctx.ego_act_type == 2 || ctx.ego_act_type == 3))
                    ? st->slots[i].ego_action_idx : -1;
                const int* acts = (const int*)env->actions;
                for (int a = 0; a < na; a++) {
                    if (a == ego_a) continue;
                    if (acts[a] < 0 || acts[a] >= max_act) {
                        PyErr_Format(
                            PyExc_ValueError,
                            "Discrete env[%d].actions[%d]=%d out of valid range [0, %d)",
                            i, a, acts[a], max_act
                        );
                        return NULL;
                    }
                }
            }
        }
    }

    if (all_rand_free) {
        Py_BEGIN_ALLOW_THREADS
        if (num_workers > 1 && B >= 4) {
            bbx_drive_parallel_for(B, num_workers, bbx_eval_batch_step_cb, &ctx);
        } else {
            for (int i = 0; i < B; i++) {
                bbx_eval_batch_step_cb(i, &ctx);
            }
        }
        Py_END_ALLOW_THREADS
    } else {
        for (int i = 0; i < B; i++) {
            bbx_eval_batch_step_cb(i, &ctx);
        }
    }

    int n_remaining = 0;
    for (int i = 0; i < B; i++) {
        if (st->slots[i].active) n_remaining++;
    }
    return PyLong_FromLong(n_remaining);
}

static PyObject* vec_eval_batch_finalize(PyObject* self, PyObject* args) {
    (void)self;
    if (PyTuple_Size(args) != 1) {
        PyErr_SetString(PyExc_TypeError, "vec_eval_batch_finalize requires 1 arg: batch_state_cap");
        return NULL;
    }
    BbxEvalBatchState* st = (BbxEvalBatchState*)PyCapsule_GetPointer(PyTuple_GetItem(args, 0), "bbx.eval_batch_state");
    if (!st) return NULL;
    int B = st->num_envs;

    PyObject* py_list = PyList_New(B);
    if (!py_list) return NULL;

    for (int i = 0; i < B; i++) {
        BbxEvalEnvSlot* s = &st->slots[i];
        Drive* env = (Drive*)st->vec->envs[i];
        if (!s->finalized) {
            s->active = 0;
            bbx_capture_eval_slot_final(env, s);
        }
        PyObject* ep_obj = bbx_build_eval_episode_return(&s->ep);
        PyObject* comp_list = PyList_New(REWARD_COMPONENT_COUNT);
        PyObject* comp_raw_list = PyList_New(REWARD_COMPONENT_COUNT);
        if (!ep_obj || !comp_list || !comp_raw_list) {
            Py_XDECREF(ep_obj); Py_XDECREF(comp_list); Py_XDECREF(comp_raw_list);
            Py_DECREF(py_list);
            return NULL;
        }
        for (int c = 0; c < REWARD_COMPONENT_COUNT; c++) {
            PyObject* v0 = PyFloat_FromDouble(s->comp_totals[c]);
            PyObject* v1 = PyFloat_FromDouble(s->comp_totals_raw[c]);
            if (!v0 || !v1) {
                Py_XDECREF(v0); Py_XDECREF(v1);
                Py_DECREF(ep_obj); Py_DECREF(comp_list); Py_DECREF(comp_raw_list);
                Py_DECREF(py_list);
                return NULL;
            }
            PyList_SET_ITEM(comp_list, c, v0);
            PyList_SET_ITEM(comp_raw_list, c, v1);
        }
        PyObject* log_obj;
        if (s->has_ego_info) {
            log_obj = Py_BuildValue(
                "(ffffffffff)",
                s->log_completion_rate, s->log_collision_rate, s->log_offroad_rate,
                s->log_episode_return, s->log_score, s->log_lane_alignment_rate,
                s->log_lane_distance_count, s->log_comfort_violations,
                s->log_lane_aligned_steps, s->log_lane_distance_avg);
        } else {
            Py_INCREF(Py_None);
            log_obj = Py_None;
        }
        PyObject* lanes_obj;
        if (s->col_asset) {
            lanes_obj = bbx_build_road_lanes_from_asset(s->col_asset);
        } else {
            Py_INCREF(Py_None);
            lanes_obj = Py_None;
        }
        if (!log_obj || !lanes_obj) {
            Py_DECREF(ep_obj); Py_DECREF(comp_list); Py_DECREF(comp_raw_list);
            Py_XDECREF(log_obj); Py_XDECREF(lanes_obj);
            Py_DECREF(py_list);
            return NULL;
        }
        PyObject* item = PyTuple_New(8);
        if (!item) {
            Py_DECREF(ep_obj); Py_DECREF(comp_list); Py_DECREF(comp_raw_list);
            Py_DECREF(log_obj); Py_DECREF(lanes_obj);
            Py_DECREF(py_list);
            return NULL;
        }
        PyObject* p_mid = PyLong_FromLong(s->actual_map_id);
        PyObject* p_ego = PyLong_FromLong(s->ego_action_idx);
        PyObject* p_tm = PyFloat_FromDouble(s->map_time_s);
        if (!p_mid || !p_ego || !p_tm) {
            Py_XDECREF(p_mid); Py_XDECREF(p_ego); Py_XDECREF(p_tm);
            Py_DECREF(item);
            Py_DECREF(ep_obj); Py_DECREF(comp_list); Py_DECREF(comp_raw_list);
            Py_DECREF(log_obj); Py_DECREF(lanes_obj);
            Py_DECREF(py_list);
            return NULL;
        }
        PyTuple_SET_ITEM(item, 0, p_mid);
        PyTuple_SET_ITEM(item, 1, p_ego);
        PyTuple_SET_ITEM(item, 2, p_tm);
        PyTuple_SET_ITEM(item, 3, ep_obj);
        PyTuple_SET_ITEM(item, 4, comp_list);
        PyTuple_SET_ITEM(item, 5, comp_raw_list);
        PyTuple_SET_ITEM(item, 6, log_obj);
        PyTuple_SET_ITEM(item, 7, lanes_obj);
        PyList_SET_ITEM(py_list, i, item);
    }
    return py_list;
}

// ============================================================================
