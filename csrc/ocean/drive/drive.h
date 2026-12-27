/*
 * Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
 * SPDX-License-Identifier: AGPL-3.0
 *
 * This source code is derived from PufferDrive V2.0
 * (https://github.com/Emerge-Lab/PufferDrive/)
 * Copyright (c) 2026 PufferDrive, licensed under the MIT license.
 */

#include <stdlib.h>
#include <stdio.h>
#include <stdint.h>
#include <stddef.h>
#include <unistd.h>
#include <math.h>
#include <assert.h>
#include <string.h>
#include <float.h>
#include <limits.h>
#include "raylib.h"
#include "raymath.h"
#include "rlgl.h"
#include <time.h>
#include <pthread.h>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "error.h"

#ifndef BBX_HAVE_X86_SIMD
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define BBX_HAVE_X86_SIMD 1
#else
#define BBX_HAVE_X86_SIMD 0
#endif
#endif

#if BBX_HAVE_X86_SIMD
#include <immintrin.h>
#if defined(__GNUC__) && !defined(__clang__)
#define BBX_DRIVE_TARGET_AVX2 __attribute__((target("avx2"), optimize("fp-contract=off")))
#define BBX_DRIVE_TARGET_AVX512 __attribute__((target("avx512f"), optimize("fp-contract=off")))
#else
#define BBX_DRIVE_TARGET_AVX2 __attribute__((target("avx2")))
#define BBX_DRIVE_TARGET_AVX512 __attribute__((target("avx512f")))
#endif
#endif

static inline int bbx_drive_has_avx2(void) {
#if BBX_HAVE_X86_SIMD
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (__builtin_expect(v < 0, 0)) {
        v = __builtin_cpu_supports("avx2") ? 1 : 0;
        __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    }
    return v;
#else
    return 0;
#endif
}

static inline int bbx_drive_has_avx512(void) {
#if BBX_HAVE_X86_SIMD
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (__builtin_expect(v < 0, 0)) {
        v = __builtin_cpu_supports("avx512f") ? 1 : 0;
        __atomic_store_n(&cached, v, __ATOMIC_RELAXED);
    }
    return v;
#else
    return 0;
#endif
}

#define STEP_LEAD_CACHE_CAP 16
typedef struct StepLeadCache {
    int rp[STEP_LEAD_CACHE_CAP];
    float dist[STEP_LEAD_CACHE_CAP];
    float speed[STEP_LEAD_CACHE_CAP];
    unsigned char has_leader[STEP_LEAD_CACHE_CAP];
    int count;
} StepLeadCache;

// Entity Types
#define NONE 0
#define VEHICLE 1
#define PEDESTRIAN 2
#define CYCLIST 3
#define ROAD_LANE 4
#define ROAD_LINE 5
#define ROAD_EDGE 6
#define STOP_SIGN 7
#define CROSSWALK 8
#define SPEED_BUMP 9
#define DRIVEWAY 10

// Movement modes for controlled agents
#define MOVEMENT_DYNAMICS 0
#define MOVEMENT_IDM 1
#define MOVEMENT_EXPERT 2

#define INVALID_POSITION -10000.0f

// Lane connectivity / route constants
#define MAX_EXIT_LANES 8
#define MAX_ROUTE_POINTS 500

// Trajectory Length
#define TRAJECTORY_LENGTH 91

// Initialization modes
#define INIT_ALL_VALID 0
#define INIT_ONLY_CONTROLLABLE_AGENTS 1

// Control modes
#define CONTROL_VEHICLES 0
#define CONTROL_AGENTS 1
#define CONTROL_WOSAC 2
#define CONTROL_SDC_ONLY 3
#define CONTROL_EVALUATION 4

// Minimum distance to goal position
#define MIN_DISTANCE_TO_GOAL 2.0f

// Actions
#define NOOP 0

// Dynamics Models
#define CLASSIC 0
#define JERK 1

// Collision state
#define NO_COLLISION 0
#define VEHICLE_COLLISION 1
#define OFFROAD 2

// Metrics array indices
#define COLLISION_IDX 0
#define OFFROAD_IDX 1
#define REACHED_GOAL_IDX 2
#define LANE_ALIGNED_IDX 3
#define LANE_DISTANCE_IDX 4

// Grid cell size
#define GRID_CELL_SIZE 5.0f
#define MAX_ENTITIES_PER_CELL                                                                                          \
    30 // Depends on resolution of data Formula: 3 * (2 + GRID_CELL_SIZE*sqrt(2)/resolution) => For each entity type in
       // gridmap, diagonal poly-lines -> sqrt(2), include diagonal ends -> 2

// Observation constants
#define MAX_ROAD_SEGMENT_OBSERVATIONS 128

// Maximum number of agents per scene
#ifndef MAX_AGENTS
#define MAX_AGENTS 128
#endif
#ifndef MAX_OBS_PARTNERS
#define MAX_OBS_PARTNERS 31
#endif
#define STOP_AGENT 1
#define REMOVE_AGENT 2

#define ROAD_FEATURES 7
#define ROAD_FEATURES_ONEHOT 13
#define PARTNER_FEATURES 8

// Ego features depend on dynamics model
#define EGO_FEATURES_CLASSIC 7
#define EGO_FEATURES_JERK 10

// Reward-conditioning features (Gigaflow paper S. 14). Appended when
// env->reward_conditioning = 1. 9 = δ_goal + 8 α-coefficients.
#define CREWARD_FEATURES 10

// Per-step reward breakdown written to env->reward_components when the
// buffer pointer is non-NULL. Index order must stay in sync with
// Drive.REWARD_COMPONENT_NAMES in drive.py.
#define REWARD_COMPONENT_COUNT 11
enum {
    RC_COLLISION = 0,
    RC_OFFROAD,
    RC_GOAL,
    RC_JERK_LEGACY,
    RC_VELOCITY,
    RC_COMFORT,
    RC_L_ALIGN,
    RC_L_CENTER,
    RC_TIMESTEP,
    RC_REVERSE,
    RC_SPEED_LIMIT,
};

// Global state features appended to observations when include_global_state=1
// x, y, heading_x, heading_y, vx, vy, map_id
#define GLOBAL_STATE_FEATURES 7

// Observation normalization constants
#define MAX_SPEED 100.0f
#define MAX_VEH_LEN 30.0f
#define MAX_VEH_WIDTH 15.0f
#define MAX_VEH_HEIGHT 10.0f
#define MIN_REL_GOAL_COORD -1000.0f
#define MAX_REL_GOAL_COORD 1000.0f
#define MIN_REL_AGENT_POS -1000.0f
#define MAX_REL_AGENT_POS 1000.0f
#define MAX_ORIENTATION_RAD 2 * PI
#define MIN_RG_COORD -1000.0f
#define MAX_RG_COORD 1000.0f
#define MAX_ROAD_SCALE 100.0f
#define MAX_ROAD_SEGMENT_LENGTH 100.0f

// Goal behavior
#define GOAL_RESPAWN 0
#define GOAL_GENERATE_NEW 1
#define GOAL_STOP 2
#define GOAL_REMOVE 3
#define GOAL_CONTINUE 4
#define GOAL_SAMPLE_LANE_AHEAD 5

// Jerk action space (for JERK dynamics model)
static const float JERK_LONG[4] = {-15.0f, -4.0f, 0.0f, 4.0f};
static const float JERK_LAT[3] = {-4.0f, 0.0f, 4.0f};

// Classic action space (for CLASSIC dynamics model)
static const float ACCELERATION_VALUES[7] = {-4.0000f, -2.6670f, -1.3330f, -0.0000f, 1.3330f, 2.6670f, 4.0000f};
static const float STEERING_VALUES[13] = {-1.000f, -0.833f, -0.667f, -0.500f, -0.333f, -0.167f, 0.000f,
                                          0.167f,  0.333f,  0.500f,  0.667f,  0.833f,  1.000f};

static const float offsets[4][2] = {
    {-1, 1}, // top-left
    {1, 1},  // top-right
    {1, -1}, // bottom-right
    {-1, -1} // bottom-left
};

static const int collision_offsets[25][2] = {
    {-2, -2}, {-1, -2}, {0, -2}, {1, -2}, {2, -2}, // Top row
    {-2, -1}, {-1, -1}, {0, -1}, {1, -1}, {2, -1}, // Second row
    {-2, 0},  {-1, 0},  {0, 0},  {1, 0},  {2, 0},  // Middle row (including center)
    {-2, 1},  {-1, 1},  {0, 1},  {1, 1},  {2, 1},  // Fourth row
    {-2, 2},  {-1, 2},  {0, 2},  {1, 2},  {2, 2}   // Bottom row
};

const Color STONE_GRAY = (Color){80, 80, 80, 255};
const Color PUFF_RED = (Color){187, 0, 0, 255};
const Color PUFF_CYAN = (Color){0, 187, 187, 255};
const Color PUFF_WHITE = (Color){241, 241, 241, 241};
const Color PUFF_BACKGROUND = (Color){6, 24, 24, 255};
const Color PUFF_BACKGROUND2 = (Color){18, 72, 72, 255};
const Color LIGHTGREEN = (Color){152, 255, 152, 255};
const Color LIGHTYELLOW = (Color){255, 255, 152, 255};
const Color SOFT_YELLOW = (Color){245, 245, 220, 255};

struct timespec ts;

typedef struct Drive Drive;
typedef struct Client Client;
typedef struct Log Log;

struct Log {
    float episode_return;
    float episode_length;
    float score;
    float goals_reached_this_episode;
    float goals_sampled_this_episode;
    float offroad_rate;
    float collision_rate;
    float completion_rate;
    float offroad_per_agent;
    float collisions_per_agent;
    float dnf_rate;
    float n;
    float lane_alignment_rate;
    float lane_aligned_steps;   // running count of steps with lane_aligned=1 (for score_l_align)
    float speed_limit_rate;
    float lane_distance_avg;
    float lane_distance_count;
    float velocity_reward_total;
    float comfort_violations;
    float speed_at_goal;
    float active_agent_count;
    float expert_static_agent_count;
    float static_agent_count;
};

typedef struct RouteData {
    int refcount;
    int size;
    int num_blks;
    float *x;
    float *y;
    float *heading;
    float *cos_h;
    float *sin_h;
    float *seg_len;
    float *curv;
    float *max_curv_30; // [size]: exact max(curv[s+1 .. min(s+30, size-1)-1])
    float *blk_aabb;    // [num_blks * 4]: minx, maxx, miny, maxy for 8-point blocks
    int *end_k_50m;     // [size]: exact 50m lookahead end index from each start
} RouteData;

static inline RouteData *route_data_retain(RouteData *rd) {
    if (rd) {
        __atomic_add_fetch(&rd->refcount, 1, __ATOMIC_RELAXED);
    }
    return rd;
}

static inline void route_data_release(RouteData *rd) {
    if (rd && __atomic_sub_fetch(&rd->refcount, 1, __ATOMIC_ACQ_REL) == 0) {
        free(rd);
    }
}

typedef struct Entity Entity;
struct Entity {
    int scenario_id;
    int type;
    int id;
    int array_size;
    float *traj_x;
    float *traj_y;
    float *traj_z;
    float *traj_vx;
    float *traj_vy;
    float *traj_vz;
    float *traj_heading;
    int *traj_valid;
    float width;
    float length;
    float height;
    float goal_position_x;
    float goal_position_y;
    float goal_position_z;
    float init_goal_x;
    float init_goal_y;
    int mark_as_expert;
    int collision_state;
    float metrics_array[5]; // metrics_array: [collision, offroad, reached_goal, lane_aligned
    float x;
    float y;
    float z;
    float vx;
    float vy;
    float vz;
    float heading;
    float heading_x;
    float heading_y;
    int current_lane_idx;
    float lane_heading_diff;   // theta_f: heading diff to nearest lane [-pi, pi]
    float lane_lateral_dist;   // x_f: lateral distance to nearest lane center (m)

    // Reward-conditioning (Creward) — sampled per-agent per-episode when
    // env->reward_conditioning is enabled. See sample_agent_creward().
    float creward_delta_goal;       // U(2, 12)
    float creward_alpha_collision;  // U(0, 3)
    float creward_alpha_boundary;   // U(0, 3)
    float creward_alpha_comfort;    // U(0, 0.1)
    float creward_alpha_l_align;    // U(2.5e-4, 2.5e-2)
    float creward_alpha_vel_align;  // U(0, 1)
    float creward_alpha_l_center;   // U(2.5e-4, 7.5e-3)
    float creward_alpha_center_bias;// U(-0.5, 0.5)
    float creward_alpha_reverse;    // U(2.5e-4, 7.5e-3)
    float creward_goal_speed;       // U(3, 30) m/s

    int valid;
    int respawn_timestep;
    int respawn_count;
    int collided_before_goal;
    float goals_reached_this_episode;
    float goals_sampled_this_episode;
    int current_goal_reached;
    int active_agent;
    int stopped;
    int removed;

    // Collision snapshot — saved at collision detection time, before position clearing
    int collided_with_index;          // entity index of collision partner (-1 = none)
    float collision_x, collision_y;   // ego position when AABB overlap detected
    float collision_other_x, collision_other_y; // other's position at collision time

    // Jerk dynamics
    float a_long;
    float a_lat;
    float jerk_long;
    float jerk_lat;
    float steering_angle;
    float wheelbase;

    // Movement mode: MOVEMENT_DYNAMICS (default) or MOVEMENT_IDM
    int movement_mode;

    // IDM (Waymax-style): target velocity from expert initial speed
    float idm_target_velocity;         // desired velocity [m/s], default 15.0
    float idm_lateral_offset;          // lateral offset from lane center [m], default 0.0

    // Lane connectivity (exit_lanes from enriched binary)
    int exit_lanes[MAX_EXIT_LANES];
    int exit_lane_count;

    // Lane route for IDM (built from lane-center polylines; ref-counted immutable payload)
    RouteData *route_data;
    float *route_x;
    float *route_y;
    float *route_heading;
    int route_size;
    int route_cap;       // kept for ABI/field compatibility; equals route_size when route_data != NULL
    int route_progress;  // current index on route (monotonically increasing)
    int owns_traj_xy;    // 1 if traj_x/traj_y are per-entity copies (not owned by MapAsset)
};

void free_entity_routes(Entity *entity) {
    if (entity->route_data) {
        route_data_release(entity->route_data);
        entity->route_data = NULL;
    } else {
        free(entity->route_x);
        free(entity->route_y);
        free(entity->route_heading);
    }
    entity->route_x = NULL;
    entity->route_y = NULL;
    entity->route_heading = NULL;
    entity->route_size = 0;
    entity->route_cap = 0;
}

void free_entity(Entity *entity) {
    // free trajectory arrays
    free(entity->traj_x);
    free(entity->traj_y);
    free(entity->traj_z);
    free(entity->traj_vx);
    free(entity->traj_vy);
    free(entity->traj_vz);
    free(entity->traj_heading);
    free(entity->traj_valid);
    free_entity_routes(entity);
}

// Utility functions
float relative_distance(float a, float b) {
    float distance = sqrtf(powf(a - b, 2));
    return distance;
}

float relative_distance_2d(float x1, float y1, float x2, float y2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float distance = sqrtf(dx * dx + dy * dy);
    return distance;
}

float clip(float value, float min, float max) {
    if (value < min)
        return min;
    if (value > max)
        return max;
    return value;
}

typedef struct GridMapEntity GridMapEntity;
struct GridMapEntity {
    int entity_idx;
    int geometry_idx;
};

typedef struct GridMap GridMap;
struct GridMap {
    float top_left_x;
    float top_left_y;
    float bottom_right_x;
    float bottom_right_y;
    int grid_cols;
    int grid_rows;
    int cell_size_x;
    int cell_size_y;
    int *cell_entities_count; // number of entities in each cell of the GridMap
    GridMapEntity **cells;    // list of gridEntities in each cell of the GridMap
    GridMapEntity *cells_pool; // contiguous backing storage when non-NULL
    // Extras/Optimizations
    int vision_range;
    int *neighbor_cache_count;               // number of entities in each cells neighbor cache
    GridMapEntity **neighbor_cache_entities; // preallocated array to hold neighbor entities
    GridMapEntity *neighbor_cache_pool;      // contiguous backing storage when non-NULL
};

typedef struct PrecompRoadSeg {
    float mid_x;
    float mid_y;
    float len_norm;      // relative_distance_2d(mid, end) / MAX_ROAD_SEGMENT_LENGTH
    float dx_norm;
    float dy_norm;
    float type_minus_4;  // (float)entity->type - 4.0f
} PrecompRoadSeg;

typedef struct CellGeomSeg {
    float sx, sy, ex, ey;
    int e_idx;
    int g_idx;
    int etype;
} CellGeomSeg;

typedef struct CellEdgeSeg {
    float sx, sy, ex, ey;
    float minx, maxx, miny, maxy;
    int e_idx;
} CellEdgeSeg;

typedef struct CellLaneSeg {
    float sx, sy, dx, dy;
    float minx, maxx, miny, maxy;
} CellLaneSeg;

typedef struct CellLaneMeta {
    float lane_h;        // atan2f(ey - sy, ex - sx)
    float lane_align_h;  // normalized (heading_1 + heading_2) / 2 matching check_lane_aligned
    int e_idx;
    int g_idx;
} CellLaneMeta;

typedef struct CellGeomBounds {
    float edge_min_x, edge_max_x, edge_min_y, edge_max_y;
    float lane_min_x, lane_max_x, lane_min_y, lane_max_y;
    int edge_off, edge_cnt;
    int lane_off, lane_cnt;
    int total_cnt;
} CellGeomBounds;

typedef struct Meta25LaneData {
    float minx[32];
    float maxx[32];
    float miny[32];
    float maxy[32];
    int lane_off[25];
    int lane_cnt[25];
    uint8_t off[25];
    uint8_t n_cells;
    uint8_t n_inner; // cells [0..n_inner-1] are center + 3x3 ring; [n_inner..n_cells-1] are outer 5x5
} Meta25LaneData;

typedef struct Meta25EdgeCell {
    float minx, maxx, miny, maxy;
    int edge_off;
    int edge_cnt;
} Meta25EdgeCell;

typedef struct Meta25EdgeData {
    Meta25EdgeCell cells[25];
    int n_cells;
} Meta25EdgeData;

typedef struct CellMeta25 {
    float edge_min_x, edge_max_x, edge_min_y, edge_max_y;
    Meta25LaneData *lane_data;
    Meta25EdgeData *edge_data;
    uint32_t edge_mask;
    uint32_t lane_mask;
    uint8_t total_ok;
    uint8_t ready;
} CellMeta25;

typedef struct LazyMeta25Slab {
    struct LazyMeta25Slab *next;
    unsigned char *data;
    size_t used;
    size_t capacity;
} LazyMeta25Slab;

typedef struct LazySegSlab {
    struct LazySegSlab *next;
    float *data;
    int used;
    int capacity;
} LazySegSlab;

typedef struct MapAsset {
    int refcount;
    uint64_t asset_uid;
    char *map_path;
    int sdc_track_index;
    int num_tracks_to_predict;
    int *tracks_to_predict_indices;
    int num_objects;
    int num_roads;
    int num_entities;
    float world_mean_x;
    float world_mean_y;
    float map_corners[4];
    void *tier0_slab;            // single aligned slab for Tier 0 arrays (tracks, entities, float/int arenas, lane tables)
    void *grid_slab;             // single aligned slab for Tier 1 per-cell geometry/bounds/edge/lane arrays
    void *obs_slab;              // single aligned slab for Tier 2 obs-only arrays (uniq_segs, cell_seg_*, lazy_cell_*)
    int grid_ready;              // atomic 0/1: Tier 1 spatial grid & cell arrays built
    int obs_ready;               // atomic 0/1: Tier 2 observation segment tables built
    float *float_arena;
    int *int_arena;
    Entity *template_entities;
    GridMap *grid_map;
    int *neighbor_offsets;
    PrecompRoadSeg *uniq_segs;   // 1 entry per unique road segment (~2k entries, ~50KB -> fits in L2!)
    int num_uniq_segs;
    CellGeomSeg *cell_geom_segs; // flat per-cell road geometry for exact cap/edge fallback
    int *cell_geom_offset;       // [cell_count + 1]
    CellGeomBounds *cell_bounds; // [cell_count]: per-cell edge/lane AABBs & slice offsets
    CellMeta25 *cell_meta25;     // [cell_count]: lazy 25-neighbor summary (edge AABB, masks, cap flag)
    LazyMeta25Slab *meta25_slabs;
    CellEdgeSeg *cell_edge_segs; // flat per-cell ROAD_EDGE segments
    CellLaneSeg *cell_lane_segs; // hot 32B flat per-cell ROAD_LANE segments (sx,sy,dx,dy,aabb)
    CellLaneMeta *cell_lane_meta; // cold 16B metadata read only on distance improvement
    int *cell_seg_ids;           // flat per-cell indices into uniq_segs
    int *cell_seg_offset;        // [cell_count + 1]
    int *lazy_cell_count_p1;     // [cell_count]: 0=uncomputed, >0 => count = val - 1
    float **lazy_cell_soa;       // [cell_count]: SoA [6 * count] = mid_x,mid_y,len_norm,dx_norm,dy_norm,type_m4
    LazySegSlab *lazy_slabs;
    pthread_mutex_t lazy_mutex;
    int lazy_mutex_init;
    int lane_ht_mask;
    int *lane_ht_keys;
    int *lane_ht_vals;
    int num_lanes;
    int all_lanes_ge2;           // 1 if every ROAD_LANE entity has array_size >= 2
    int *lane_ent_indices;       // ascending entity indices of ROAD_LANE with array_size >= 2
    float *lane_aabb;            // [num_lanes * 4]: minx, maxx, miny, maxy
    int *lane_seg_offset;        // [num_lanes + 1]: offset into lane_seg_h
    float *lane_seg_h;           // exact atan2f(dy, dx) for every segment of every valid lane
    float *lane_start_xyh;       // [num_lanes * 3]: traj_x[0], traj_y[0], lane_seg_h[off]
} MapAsset;

struct Drive {
    Client *client;
    float *observations;
    float *actions;
    float *rewards;
    // Decomposed rewards for CEM planning
    float *collision_rewards;
    float *offroad_rewards;
    float *goal_rewards;
    float *goal_distances;  // Current distance to goal for each agent
    float *jerk_rewards;    // Jerk penalty for each agent
    float *lane_distances;  // Distance to closest lane center for each agent
    float *lane_alignments; // |lane_heading_diff| in [0, π] for each agent
    float *reward_components;  // Optional: [num_active_agents][REWARD_COMPONENT_COUNT]
                               // per-step reward breakdown; NULL = no-op writes
    float *reward_components_raw;  // Optional: same shape; stores the pre-α
                                   // formula body so cross-policy behavior
                                   // can be compared independent of conditioning.
    unsigned char *terminals;
    unsigned char *truncations;
    Log log;
    Log *logs;
    int num_agents;
    int active_agent_count;
    int *active_agent_indices;
    int action_type;
    int human_agent_idx;
    Entity *entities;
    int num_entities;
    int num_actors;
    int num_objects;
    int num_roads;
    int static_agent_count;
    int *static_agent_indices;
    int expert_static_agent_count;
    int *expert_static_agent_indices;
    int timestep;
    int init_steps;
    int dynamics_model;
    GridMap *grid_map;
    int *neighbor_offsets;
    int episode_length;
    int termination_mode;
    float reward_vehicle_collision;
    float reward_offroad_collision;
    float reward_speed_limit;
    float reward_lane_alignment;
    float reward_lane_distance;
    float reward_velocity;
    float reward_comfort;
    float reward_l_align;
    float reward_l_align_vel;
    float reward_l_center;
    float reward_l_center_bias;
    float reward_reverse;
    float reward_jerk_legacy;
    float reward_timestep;
    int reward_conditioning;  // 0: use global env->reward_*, 1: use per-agent creward_* fields
    // Deterministic creward override (for eval): if 1, sample_agent_creward copies
    // creward_ego[] into the ego agent (active-index == human_agent_idx) and
    // cycles through creward_traffic[0..count-1] by agent_idx for every other
    // agent, instead of random sampling.
    // Field order: [delta_goal, alpha_collision, alpha_boundary, alpha_comfort,
    //               alpha_l_align, alpha_vel_align, alpha_l_center,
    //               alpha_center_bias, alpha_reverse].
    int creward_deterministic;
    int emit_jerk_ego_obs;
    // Entity index (not position) of the agent that should receive creward_ego
    // in deterministic mode. -1 = fall back to active_agent_indices[human_agent_idx]
    // (which works only when the evaluator passes a position, not an entity id).
    int ego_entity_idx;
    float creward_ego[CREWARD_FEATURES];
    #define MAX_TRAFFIC_PROFILES 16
    int creward_traffic_count;
    float creward_traffic[MAX_TRAFFIC_PROFILES][CREWARD_FEATURES];
    char *map_name;
    float world_mean_x;
    float world_mean_y;
    float dt;
    float reward_goal;
    float reward_goal_post_respawn;
    float goal_radius;
    float goal_speed;
    int max_controlled_agents;
    int logs_capacity;
    int use_goal_generation;
    int scenario_length;
    int control_non_vehicles;
    float *map_corners;
    int goal_behavior;
    float goal_target_distance;
    float goal_lane_change_prob;  // for GOAL_SAMPLE_LANE_AHEAD: p of parallel-lane jump
    char *ini_file;
    char *scenario_id;
    int collision_behavior;
    int offroad_behavior;
    int sdc_track_index;
    int num_tracks_to_predict;
    int *tracks_to_predict_indices;
    int init_mode;
    int control_mode;
    int idm_others;  // If 1, static agents use IDM instead of expert replay
    int include_global_state;  // If 1, append absolute (x, y, heading_x, heading_y, vx, vy, map_id) to observations
    int map_id;  // Map ID for this environment instance
    int placeholder_agents;  // Number of placeholder entities for user-added agents
    float collision_shrink;   // Bounding box shrink factor for collision detection (e.g. 0.7)
    float idm_min_gap;        // IDM: minimum gap to lead vehicle [m]
    float idm_headway_time;   // IDM: desired time headway [s]
    float idm_accel_max;      // IDM: maximum acceleration [m/s²]
    float idm_decel_max;      // IDM: maximum deceleration [m/s²]
    int max_obs_partners;     // Max partners in observation (default: MAX_OBS_PARTNERS)
    // Traffic mix: fraction of controlled agents assigned to each type (sum to 1.0; ppo=0 = disabled)
    float traffic_mix_ppo;       // e.g. 0.4
    float traffic_mix_idm;       // e.g. 0.4
    float traffic_mix_expert;    // e.g. 0.2
    int   idm_random_velocity;   // 1 = sample from {10,15,20,30}, 0 = use fixed
    float idm_default_velocity;  // fixed IDM velocity when not random (default 15.0)
    // BehaviorBenchX acceleration fields (algo_exact)
    MapAsset *map_asset;         // shared ref-counted immutable map asset (NULL if unshared/placeholders)
    int skip_observations;       // 1 during C-level PDM/WOSAC rollouts when obs buffer is unread
    int skip_metrics;            // 1 during WOSAC trajectories-only rollouts when collision/offroad/goal_continue are no-ops
    int pdm_ego_only_idx;        // >=0 during vec_rollout_pdm: non-ego agents skip unread lane/reward work
    int obs_ego_only_idx;        // >=0 during eval with C-native traffic: compute_observations only updates ego row
    int routes_dirty;            // 1 when lazy IDM route build is pending for active MOVEMENT_IDM agents
    int obs_stream_stores;       // 1 when multi-map vec obs buffer > L3 cache: use non-temporal streaming stores
    unsigned char entities_borrowed; // 1 when env->entities is borrowed from a worker arena (do not free in c_close)
};

// Forward declarations for functions defined later
void build_lane_routes(Drive* env);
static void map_asset_build_grid_locked(MapAsset *asset);
static void map_asset_build_obs_locked(MapAsset *asset);

static inline void map_asset_ensure_grid(Drive *env) {
    if (__builtin_expect(env->grid_map != NULL, 1)) return;
    MapAsset *asset = env->map_asset;
    if (!asset) return;
    if (__atomic_load_n(&asset->grid_ready, __ATOMIC_ACQUIRE)) {
        env->grid_map = asset->grid_map;
        return;
    }
    map_asset_build_grid_locked(asset);
    if (__atomic_load_n(&asset->grid_ready, __ATOMIC_ACQUIRE)) {
        env->grid_map = asset->grid_map;
    }
}

static inline void map_asset_ensure_obs(Drive *env) {
    MapAsset *asset = env->map_asset;
    if (!asset) return;
    if (__builtin_expect(__atomic_load_n(&asset->obs_ready, __ATOMIC_ACQUIRE) != 0, 1)) {
        if (__builtin_expect(env->grid_map == NULL, 0)) env->grid_map = asset->grid_map;
        if (__builtin_expect(env->neighbor_offsets == NULL, 0)) env->neighbor_offsets = asset->neighbor_offsets;
        return;
    }
    map_asset_ensure_grid(env);
    map_asset_build_obs_locked(asset);
    if (__atomic_load_n(&asset->obs_ready, __ATOMIC_ACQUIRE)) {
        env->grid_map = asset->grid_map;
        env->neighbor_offsets = asset->neighbor_offsets;
    }
}

void add_log(Drive *env) {
    for (int i = 0; i < env->active_agent_count; i++) {
        Entity *e = &env->entities[env->active_agent_indices[i]];

        env->log.goals_reached_this_episode += e->goals_reached_this_episode;
        env->log.goals_sampled_this_episode += e->goals_sampled_this_episode;

        int offroad = env->logs[i].offroad_rate;
        env->log.offroad_rate += offroad;
        int collided = env->logs[i].collision_rate;
        env->log.collision_rate += collided;
        float offroad_per_agent = env->logs[i].offroad_per_agent;
        env->log.offroad_per_agent += offroad_per_agent;
        float collisions_per_agent = env->logs[i].collisions_per_agent;
        env->log.collisions_per_agent += collisions_per_agent;

        float frac_goal_reached = e->goals_reached_this_episode / e->goals_sampled_this_episode;

        // Update score, which is an aggregate measure whether the agent fully solved its task
        // Note: When resampling goals, performance is relative to the number of goals sampled
        float threshold = 0.99f; // Default threshold for 1 goal
        if (e->goals_sampled_this_episode == 2.0f) {
            threshold = 0.5f; // Require ≥50% completion for 2 goals
        } else if (e->goals_sampled_this_episode < 5.0f) {
            threshold = 0.8f; // Require ≥80% completion for 3-4 goals
        } else {
            threshold = 0.9f; // Require ≥90% completion for 5+ goals
        }

        int collision_occurred =
            (env->goal_behavior == GOAL_RESPAWN) ? e->collided_before_goal : env->logs[i].collision_rate;
        if (frac_goal_reached > threshold && !collision_occurred) {
            env->log.score += 1.0f;
        }
        if (!offroad && !collided && frac_goal_reached < 1.0f) {
            env->log.dnf_rate += 1.0f;
        }
        int lane_aligned = env->logs[i].lane_alignment_rate;
        env->log.lane_alignment_rate += lane_aligned;
        env->log.lane_aligned_steps += env->logs[i].lane_aligned_steps;
        env->log.speed_limit_rate += env->logs[i].speed_limit_rate;
        env->log.lane_distance_avg += env->logs[i].lane_distance_avg;
        env->log.lane_distance_count += env->logs[i].lane_distance_count;
        env->log.velocity_reward_total += env->logs[i].velocity_reward_total;
        env->log.comfort_violations += env->logs[i].comfort_violations;
        env->log.speed_at_goal += env->logs[i].speed_at_goal;
        env->log.episode_length += env->logs[i].episode_length;
        env->log.episode_return += env->logs[i].episode_return;
        // Log composition counts per agent so vec_log averaging recovers the per-env value
        env->log.active_agent_count += env->active_agent_count;
        env->log.expert_static_agent_count += env->expert_static_agent_count;
        env->log.static_agent_count += env->static_agent_count;
        env->log.n += 1;
    }
}

static inline int _read_buf(const unsigned char **p, const unsigned char *end, void *dst, size_t nbytes) {
    if ((size_t)(end - *p) < nbytes) return 0;
    memcpy(dst, *p, nbytes);
    *p += nbytes;
    return 1;
}

static unsigned char *_slurp_file(const char *filename, size_t *out_size) {
    FILE *file = fopen(filename, "rb");
    if (!file) return NULL;
    if (fseek(file, 0, SEEK_END) != 0) { fclose(file); return NULL; }
    long sz = ftell(file);
    if (sz <= 0) { fclose(file); return NULL; }
    rewind(file);
    unsigned char *buf = (unsigned char *)malloc((size_t)sz);
    if (!buf) { fclose(file); return NULL; }
    size_t got = fread(buf, 1, (size_t)sz, file);
    fclose(file);
    if (got != (size_t)sz) { free(buf); return NULL; }
    *out_size = (size_t)sz;
    return buf;
}

Entity *load_map_binary(const char *filename, Drive *env) {
    size_t raw_size = 0;
    unsigned char *raw = _slurp_file(filename, &raw_size);
    if (!raw)
        return NULL;
    const unsigned char *p = raw;
    const unsigned char *end = raw + raw_size;
    Entity *entities = NULL;
    int allocated_entities = 0;
    env->tracks_to_predict_indices = NULL;
    env->num_tracks_to_predict = 0;
    env->num_objects = 0;
    env->num_roads = 0;
    env->num_entities = 0;

    // Read sdc_track_index
    if (!_read_buf(&p, end, &env->sdc_track_index, sizeof(int))) goto fail;

    // Read tracks_to_predict
    if (!_read_buf(&p, end, &env->num_tracks_to_predict, sizeof(int))) goto fail;
    if (env->num_tracks_to_predict < 0 ||
        (size_t)env->num_tracks_to_predict > (size_t)(end - p) / sizeof(int)) {
        goto fail;
    }
    if (env->num_tracks_to_predict > 0) {
        env->tracks_to_predict_indices = (int *)malloc((size_t)env->num_tracks_to_predict * sizeof(int));
        if (!env->tracks_to_predict_indices) goto fail;
        if (!_read_buf(&p, end, env->tracks_to_predict_indices, (size_t)env->num_tracks_to_predict * sizeof(int))) {
            goto fail;
        }
    }

    if (!_read_buf(&p, end, &env->num_objects, sizeof(int))) goto fail;
    if (!_read_buf(&p, end, &env->num_roads, sizeof(int))) goto fail;
    if (env->num_objects < 0 || env->num_roads < 0 ||
        env->num_objects > INT_MAX - env->num_roads) {
        goto fail;
    }
    env->num_entities = env->num_objects + env->num_roads;
    if (env->num_entities <= 0) goto fail;

    // Each entity needs at least 4 header ints + 6 floats + mark_as_expert + num_exit
    {
        size_t min_entity_bytes = 6 * sizeof(int) + 6 * sizeof(float);
        if ((size_t)env->num_entities > (size_t)(end - p) / min_entity_bytes) {
            goto fail;
        }
    }

    entities = (Entity *)calloc((size_t)env->num_entities, sizeof(Entity));
    if (!entities) goto fail;
    for (int i = 0; i < env->num_entities; i++) {
        allocated_entities = i + 1;
        if (!_read_buf(&p, end, &entities[i].scenario_id, sizeof(int))) goto fail;
        if (!_read_buf(&p, end, &entities[i].type, sizeof(int))) goto fail;
        if (!_read_buf(&p, end, &entities[i].id, sizeof(int))) goto fail;
        if (!_read_buf(&p, end, &entities[i].array_size, sizeof(int))) goto fail;
        int size = entities[i].array_size;
        int is_obj = (entities[i].type == VEHICLE || entities[i].type == PEDESTRIAN || entities[i].type == CYCLIST);
        size_t fixed_tail = 6 * sizeof(float) + 2 * sizeof(int);
        size_t per_elem = is_obj ? (7 * sizeof(float) + sizeof(int)) : (3 * sizeof(float));
        size_t rem = (size_t)(end - p);
        if (size < 0 || rem < fixed_tail || (size_t)size > (rem - fixed_tail) / per_elem) {
            goto fail;
        }
        size_t alloc_n = (size > 0) ? (size_t)size : 1;
        entities[i].traj_x = (float *)malloc(alloc_n * sizeof(float));
        entities[i].traj_y = (float *)malloc(alloc_n * sizeof(float));
        entities[i].traj_z = (float *)malloc(alloc_n * sizeof(float));
        if (!entities[i].traj_x || !entities[i].traj_y || !entities[i].traj_z) goto fail;
        if (is_obj) {
            entities[i].traj_vx = (float *)malloc(alloc_n * sizeof(float));
            entities[i].traj_vy = (float *)malloc(alloc_n * sizeof(float));
            entities[i].traj_vz = (float *)malloc(alloc_n * sizeof(float));
            entities[i].traj_heading = (float *)malloc(alloc_n * sizeof(float));
            entities[i].traj_valid = (int *)malloc(alloc_n * sizeof(int));
            if (!entities[i].traj_vx || !entities[i].traj_vy || !entities[i].traj_vz ||
                !entities[i].traj_heading || !entities[i].traj_valid) {
                goto fail;
            }
        }
        if (size > 0) {
            if (!_read_buf(&p, end, entities[i].traj_x, (size_t)size * sizeof(float))) goto fail;
            if (!_read_buf(&p, end, entities[i].traj_y, (size_t)size * sizeof(float))) goto fail;
            if (!_read_buf(&p, end, entities[i].traj_z, (size_t)size * sizeof(float))) goto fail;
            if (is_obj) {
                if (!_read_buf(&p, end, entities[i].traj_vx, (size_t)size * sizeof(float))) goto fail;
                if (!_read_buf(&p, end, entities[i].traj_vy, (size_t)size * sizeof(float))) goto fail;
                if (!_read_buf(&p, end, entities[i].traj_vz, (size_t)size * sizeof(float))) goto fail;
                if (!_read_buf(&p, end, entities[i].traj_heading, (size_t)size * sizeof(float))) goto fail;
                if (!_read_buf(&p, end, entities[i].traj_valid, (size_t)size * sizeof(int))) goto fail;
            }
        }
        if (!_read_buf(&p, end, &entities[i].width, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &entities[i].length, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &entities[i].height, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &entities[i].goal_position_x, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &entities[i].goal_position_y, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &entities[i].goal_position_z, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &entities[i].mark_as_expert, sizeof(int))) goto fail;

        int num_exit = 0;
        if (!_read_buf(&p, end, &num_exit, sizeof(int))) goto fail;
        if (num_exit < 0 || (size_t)num_exit > (size_t)(end - p) / sizeof(int)) {
            goto fail;
        }
        entities[i].exit_lane_count = (num_exit > MAX_EXIT_LANES) ? MAX_EXIT_LANES : num_exit;
        if (entities[i].exit_lane_count > 0) {
            if (!_read_buf(&p, end, entities[i].exit_lanes, (size_t)entities[i].exit_lane_count * sizeof(int))) {
                goto fail;
            }
        }
        if (num_exit > entities[i].exit_lane_count) {
            size_t skip = (size_t)(num_exit - entities[i].exit_lane_count) * sizeof(int);
            if ((size_t)(end - p) < skip) goto fail;
            p += skip;
        }

        entities[i].movement_mode = MOVEMENT_DYNAMICS;
        if (entities[i].traj_valid != NULL) {
            for (int t = 0; t < entities[i].array_size; t++) {
                if (entities[i].traj_x[t] == INVALID_POSITION ||
                    entities[i].traj_y[t] == INVALID_POSITION ||
                    entities[i].traj_vx[t] == INVALID_POSITION ||
                    entities[i].traj_vy[t] == INVALID_POSITION) {
                    entities[i].traj_valid[t] = 0;
                }
            }
        }
        entities[i].idm_target_velocity = 15.0f;
        entities[i].idm_lateral_offset = 0.0f;
    }

    free(raw);
    return entities;

fail:
    if (entities) {
        for (int i = 0; i < allocated_entities; i++) {
            free(entities[i].traj_x);
            free(entities[i].traj_y);
            free(entities[i].traj_z);
            free(entities[i].traj_vx);
            free(entities[i].traj_vy);
            free(entities[i].traj_vz);
            free(entities[i].traj_heading);
            free(entities[i].traj_valid);
        }
        free(entities);
    }
    free(env->tracks_to_predict_indices);
    env->tracks_to_predict_indices = NULL;
    env->num_tracks_to_predict = 0;
    env->num_objects = 0;
    env->num_roads = 0;
    env->num_entities = 0;
    free(raw);
    return NULL;
}

void add_placeholder_entities(Drive* env, int count) {
    if (count <= 0) return;

    int old_num_entities = env->num_entities;
    int new_num_entities = old_num_entities + count;
    int insert_at = env->num_objects;  // Insert before road entities

    // Reallocate entities array
    env->entities = (Entity *)realloc(env->entities, new_num_entities * sizeof(Entity));

    // Shift road entities (from insert_at..old_num_entities-1) to the right by count
    int num_road_entities = old_num_entities - insert_at;
    if (num_road_entities > 0) {
        memmove(&env->entities[insert_at + count], &env->entities[insert_at],
                num_road_entities * sizeof(Entity));
    }

    int array_size = env->episode_length + 1;

    for (int i = 0; i < count; i++) {
        int idx = insert_at + i;
        Entity* e = &env->entities[idx];
        memset(e, 0, sizeof(Entity));

        e->type = 1;  // VEHICLE
        e->id = 90000 + i;
        e->scenario_id = env->entities[0].scenario_id;
        e->length = 4.5f;
        e->width = 2.0f;
        e->height = 1.5f;
        e->mark_as_expert = 0;
        e->movement_mode = MOVEMENT_DYNAMICS;
        e->goal_position_x = -9000.0f;
        e->goal_position_y = -9000.0f;
        e->goal_position_z = 0.0f;
        e->init_goal_x = -9000.0f;
        e->init_goal_y = -9000.0f;
        e->idm_target_velocity = 15.0f;
        e->idm_lateral_offset = 0.0f;

        e->array_size = array_size;

        // Allocate trajectory arrays (position at INVALID_POSITION)
        e->traj_x = (float *)calloc(array_size, sizeof(float));
        e->traj_y = (float *)calloc(array_size, sizeof(float));
        e->traj_z = (float *)calloc(array_size, sizeof(float));
        e->traj_vx = (float *)calloc(array_size, sizeof(float));
        e->traj_vy = (float *)calloc(array_size, sizeof(float));
        e->traj_vz = (float *)calloc(array_size, sizeof(float));
        e->traj_heading = (float *)calloc(array_size, sizeof(float));
        e->traj_valid = (int *)calloc(array_size, sizeof(int));

        for (int t = 0; t < array_size; t++) {
            e->traj_x[t] = INVALID_POSITION;
            e->traj_y[t] = INVALID_POSITION;
            e->traj_valid[t] = 1;  // Valid so set_active_agents picks them up
        }

        // Route (initialized later in build_lane_routes)
        e->route_data = NULL;
        e->route_x = NULL;
        e->route_y = NULL;
        e->route_heading = NULL;
        e->route_size = 0;
        e->route_cap = 0;
        e->route_progress = 0;
    }

    env->num_objects += count;
    env->num_entities += count;
}

void set_start_position(Drive *env) {
    for (int i = 0; i < env->num_entities; i++) {
        int is_active = 0;
        for (int j = 0; j < env->active_agent_count; j++) {
            if (env->active_agent_indices[j] == i) {
                is_active = 1;
                break;
            }
        }
        Entity *e = &env->entities[i];

        // Clamp init_steps to ensure we don't go out of bounds
        int step = env->init_steps;
        if (step >= e->array_size)
            step = e->array_size - 1;
        if (step < 0)
            step = 0;

        e->x = e->traj_x[step];
        e->y = e->traj_y[step];
        e->z = e->traj_z[step];
        if (e->type > CYCLIST || e->type == 0) {
            continue;
        }
        e->valid = e->traj_valid[env->init_steps];

        // If initial position is invalid (agent not yet in scene), mark removed
        if (!e->valid || e->x == INVALID_POSITION || e->y == INVALID_POSITION) {
            e->x = INVALID_POSITION;
            e->y = INVALID_POSITION;
            e->valid = 0;
            e->vx = 0;
            e->vy = 0;
            e->vz = 0;
            if (is_active) {
                e->removed = 1;
            }
            e->collided_before_goal = 0;
            continue;
        }

        if (is_active == 0) {
            e->vx = 0;
            e->vy = 0;
            e->vz = 0;
            e->collided_before_goal = 0;
        } else {
            e->vx = e->traj_vx[env->init_steps];
            e->vy = e->traj_vy[env->init_steps];
            e->vz = e->traj_vz[env->init_steps];
        }
        e->heading = e->traj_heading[env->init_steps];
        e->heading_x = cosf(e->heading);
        e->heading_y = sinf(e->heading);
        e->collision_state = 0;
        e->collided_with_index = -1;
        e->metrics_array[COLLISION_IDX] = 0.0f;    // vehicle collision
        e->metrics_array[OFFROAD_IDX] = 0.0f;      // offroad
        e->metrics_array[REACHED_GOAL_IDX] = 0.0f; // reached goal
        e->metrics_array[LANE_ALIGNED_IDX] = 0.0f; // lane aligned
        e->metrics_array[LANE_DISTANCE_IDX] = 0.0f; // lane distance
        e->respawn_timestep = -1;
        e->stopped = 0;
        e->removed = 0;
        e->respawn_count = 0;

        // Dynamics
        e->a_long = 0.0f;
        e->a_lat = 0.0f;
        e->jerk_long = 0.0f;
        e->jerk_lat = 0.0f;
        e->steering_angle = 0.0f;
        e->wheelbase = 0.6f * e->length;

        // Reset IDM route progress so route following restarts from beginning
        e->route_progress = 0;
    }
}

int getGridIndex(Drive *env, float x1, float y1) {
    if (__builtin_expect(env->grid_map == NULL, 0)) {
        map_asset_ensure_grid(env);
        if (!env->grid_map) return -1;
    }
    if (env->grid_map->top_left_x >= env->grid_map->bottom_right_x ||
        env->grid_map->bottom_right_y >= env->grid_map->top_left_y) {
        return -1; // Invalid grid coordinates
    }

    float relativeX = x1 - env->grid_map->top_left_x;     // Distance from left
    float relativeY = y1 - env->grid_map->bottom_right_y; // Distance from bottom
    int gridX = (int)(relativeX / GRID_CELL_SIZE);        // Column index
    int gridY = (int)(relativeY / GRID_CELL_SIZE);        // Row index
    if (gridX < 0 || gridX >= env->grid_map->grid_cols || gridY < 0 || gridY >= env->grid_map->grid_rows) {
        return -1; // Return -1 for out of bounds
    }
    int index = (gridY * env->grid_map->grid_cols) + gridX;
    return index;
}

void add_entity_to_grid(Drive *env, int grid_index, int entity_idx, int geometry_idx, int *cell_entities_insert_index) {
    if (grid_index == -1) {
        return;
    }

    int count = cell_entities_insert_index[grid_index];
    if (count >= env->grid_map->cell_entities_count[grid_index]) {
        printf("Error: Exceeded precomputed entity count for grid cell %d. Current count: %d, Max count(Precomputed): "
               "%d\n",
               grid_index, count, env->grid_map->cell_entities_count[grid_index]);
        return;
    }

    env->grid_map->cells[grid_index][count].entity_idx = entity_idx;
    env->grid_map->cells[grid_index][count].geometry_idx = geometry_idx;
    cell_entities_insert_index[grid_index] = count + 1;
}

void init_grid_map(Drive *env) {
    // Allocate memory for the grid map structure
    env->grid_map = (GridMap *)calloc(1, sizeof(GridMap));

    // Find top left and bottom right points of the map
    float top_left_x = 0.0f;
    float top_left_y = 0.0f;
    float bottom_right_x = 0.0f;
    float bottom_right_y = 0.0f;
    int first_valid_point = 0;
    for (int i = 0; i < env->num_entities; i++) {
        if (env->entities[i].type > 3 && env->entities[i].type < 7) {
            Entity *e = &env->entities[i];
            for (int j = 0; j < e->array_size; j++) {
                if (e->traj_x[j] == INVALID_POSITION)
                    continue;
                if (e->traj_y[j] == INVALID_POSITION)
                    continue;
                if (!first_valid_point) {
                    top_left_x = bottom_right_x = e->traj_x[j];
                    top_left_y = bottom_right_y = e->traj_y[j];
                    first_valid_point = true;
                    continue;
                }
                if (e->traj_x[j] < top_left_x)
                    top_left_x = e->traj_x[j];
                if (e->traj_x[j] > bottom_right_x)
                    bottom_right_x = e->traj_x[j];
                if (e->traj_y[j] > top_left_y)
                    top_left_y = e->traj_y[j];
                if (e->traj_y[j] < bottom_right_y)
                    bottom_right_y = e->traj_y[j];
            }
        }
    }

    env->grid_map->top_left_x = top_left_x;
    env->grid_map->top_left_y = top_left_y;
    env->grid_map->bottom_right_x = bottom_right_x;
    env->grid_map->bottom_right_y = bottom_right_y;
    env->grid_map->cell_size_x = GRID_CELL_SIZE;
    env->grid_map->cell_size_y = GRID_CELL_SIZE;

    env->map_corners = (float*)calloc(4, sizeof(float));
    env->map_corners[0] = top_left_x;
    env->map_corners[1] = top_left_y;
    env->map_corners[2] = bottom_right_x;
    env->map_corners[3] = bottom_right_y;

    // Calculate grid dimensions
    float grid_width = bottom_right_x - top_left_x;
    float grid_height = top_left_y - bottom_right_y;
    env->grid_map->grid_cols = (int)ceilf(grid_width / GRID_CELL_SIZE);
    env->grid_map->grid_rows = (int)ceilf(grid_height / GRID_CELL_SIZE);
    if (env->grid_map->grid_cols < 1) env->grid_map->grid_cols = 1;
    if (env->grid_map->grid_rows < 1) env->grid_map->grid_rows = 1;
    int grid_cell_count = env->grid_map->grid_cols * env->grid_map->grid_rows;
    env->grid_map->cells = (GridMapEntity **)calloc(grid_cell_count, sizeof(GridMapEntity *));
    env->grid_map->cell_entities_count = (int *)calloc(grid_cell_count, sizeof(int));

    // Calculate number of entities in each grid cell
    size_t total_cell_entries = 0;
    for (int i = 0; i < env->num_entities; i++) {
        if (env->entities[i].type > 3 && env->entities[i].type < 7) {
            Entity *e = &env->entities[i];
            for (int j = 0; j < e->array_size - 1; j++) {
                float x_center = (e->traj_x[j] + e->traj_x[j + 1]) * 0.5f;
                float y_center = (e->traj_y[j] + e->traj_y[j + 1]) * 0.5f;
                int grid_index = getGridIndex(env, x_center, y_center);
                if (grid_index >= 0) {
                    env->grid_map->cell_entities_count[grid_index]++;
                    total_cell_entries++;
                }
            }
        }
    }
    int *cell_entities_insert_index = (int *)calloc(grid_cell_count, sizeof(int));

    // Single contiguous backing pool for all grid cells (zero per-cell mallocs)
    env->grid_map->cells_pool = (GridMapEntity *)malloc((total_cell_entries > 0 ? total_cell_entries : 1) * sizeof(GridMapEntity));
    size_t offset = 0;
    for (int grid_index = 0; grid_index < grid_cell_count; grid_index++) {
        int c = env->grid_map->cell_entities_count[grid_index];
        env->grid_map->cells[grid_index] = (c > 0) ? (env->grid_map->cells_pool + offset) : NULL;
        offset += (size_t)c;
    }

    // Populate grid cells
    for (int i = 0; i < env->num_entities; i++) {
        if (env->entities[i].type > 3 && env->entities[i].type < 7) {
            Entity *e = &env->entities[i];
            for (int j = 0; j < e->array_size - 1; j++) {
                float x_center = (e->traj_x[j] + e->traj_x[j + 1]) * 0.5f;
                float y_center = (e->traj_y[j] + e->traj_y[j + 1]) * 0.5f;
                int grid_index = getGridIndex(env, x_center, y_center);
                add_entity_to_grid(env, grid_index, i, j, cell_entities_insert_index);
            }
        }
    }
    free(cell_entities_insert_index);
}

void init_neighbor_offsets(Drive *env) {
    // Allocate memory for the offsets
    env->neighbor_offsets = (int *)calloc(env->grid_map->vision_range * env->grid_map->vision_range * 2, sizeof(int));
    // neighbor offsets in a spiral pattern
    int dx[] = {1, 0, -1, 0};
    int dy[] = {0, 1, 0, -1};
    int x = 0;                  // Current x offset
    int y = 0;                  // Current y offset
    int dir = 0;                // Current direction (0: right, 1: up, 2: left, 3: down)
    int steps_to_take = 1;      // Number of steps in current direction
    int steps_taken = 0;        // Steps taken in current direction
    int segments_completed = 0; // Count of direction segments completed
    int total = 0;              // Total offsets added
    int max_offsets = env->grid_map->vision_range * env->grid_map->vision_range;
    // Start at center (0,0)
    int curr_idx = 0;
    env->neighbor_offsets[curr_idx++] = 0; // x offset
    env->neighbor_offsets[curr_idx++] = 0; // y offset
    total++;
    // Generate spiral pattern
    while (total < max_offsets) {
        // Move in current direction
        x += dx[dir];
        y += dy[dir];
        // Only add if within vision range bounds
        if (abs(x) <= env->grid_map->vision_range / 2 && abs(y) <= env->grid_map->vision_range / 2) {
            env->neighbor_offsets[curr_idx++] = x;
            env->neighbor_offsets[curr_idx++] = y;
            total++;
        }
        steps_taken++;
        // Check if we need to change direction
        if (steps_taken != steps_to_take)
            continue;
        steps_taken = 0;     // Reset steps taken
        dir = (dir + 1) % 4; // Change direction (clockwise: right->up->left->down)
        segments_completed++;
        // Increase step length every two direction changes
        if (segments_completed % 2 == 0) {
            steps_to_take++;
        }
    }
}

void cache_neighbor_offsets(Drive *env) {
    // Cap per-cell neighbor cache at MAX_ROAD_SEGMENT_OBSERVATIONS (128), which is
    // the exact maximum ever read by compute_observations(), and back all cells with
    // one contiguous pool (eliminates thousands of small allocations and stops spiral early).
    GridMap *gm = env->grid_map;
    int cols = gm->grid_cols;
    int rows = gm->grid_rows;
    int cell_count = cols * rows;
    int num_offsets = gm->vision_range * gm->vision_range;
    const int *offsets_arr = env->neighbor_offsets;
    const int *cell_cnt = gm->cell_entities_count;

    gm->neighbor_cache_entities = (GridMapEntity **)calloc(cell_count, sizeof(GridMapEntity *));
    gm->neighbor_cache_count = (int *)calloc(cell_count + 1, sizeof(int));

    size_t total_count = 0;
    for (int i = 0; i < cell_count; i++) {
        int cell_x = i % cols;
        int cell_y = i / cols;
        int c = 0;
        for (int j = 0; j < num_offsets; j++) {
            int x = cell_x + offsets_arr[j * 2];
            int y = cell_y + offsets_arr[j * 2 + 1];
            if ((unsigned)x >= (unsigned)cols || (unsigned)y >= (unsigned)rows)
                continue;
            int gc = cell_cnt[cols * y + x];
            if (gc > 0) {
                c += gc;
                if (c >= MAX_ROAD_SEGMENT_OBSERVATIONS) {
                    c = MAX_ROAD_SEGMENT_OBSERVATIONS;
                    break;
                }
            }
        }
        gm->neighbor_cache_count[i] = c;
        total_count += (size_t)c;
    }

    gm->neighbor_cache_count[cell_count] = (int)total_count;
    gm->neighbor_cache_pool = (GridMapEntity *)malloc((total_count > 0 ? total_count : 1) * sizeof(GridMapEntity));

    size_t pool_off = 0;
    for (int i = 0; i < cell_count; i++) {
        int need = gm->neighbor_cache_count[i];
        if (need == 0) {
            gm->neighbor_cache_entities[i] = NULL;
            continue;
        }
        GridMapEntity *dst = gm->neighbor_cache_pool + pool_off;
        gm->neighbor_cache_entities[i] = dst;
        pool_off += (size_t)need;

        int cell_x = i % cols;
        int cell_y = i / cols;
        int filled = 0;
        for (int j = 0; j < num_offsets && filled < need; j++) {
            int x = cell_x + offsets_arr[j * 2];
            int y = cell_y + offsets_arr[j * 2 + 1];
            if ((unsigned)x >= (unsigned)cols || (unsigned)y >= (unsigned)rows)
                continue;
            int grid_index = cols * y + x;
            int gc = cell_cnt[grid_index];
            if (gc == 0 || gm->cells[grid_index] == NULL)
                continue;
            int take = need - filled;
            if (gc < take) take = gc;
            memcpy(dst + filled, gm->cells[grid_index], (size_t)take * sizeof(GridMapEntity));
            filled += take;
        }
    }
}

int get_neighbor_cache_entities(Drive *env, int cell_idx, GridMapEntity *entities, int max_entities) {
    map_asset_ensure_grid(env);
    GridMap *grid_map = env->grid_map;
    if (!grid_map || !grid_map->neighbor_cache_count ||
        cell_idx < 0 || cell_idx >= (grid_map->grid_cols * grid_map->grid_rows)) {
        return 0; // Invalid cell index
    }

    int count = grid_map->neighbor_cache_count[cell_idx];
    // Limit to available space
    if (count > max_entities) {
        count = max_entities;
    }
    memcpy(entities, grid_map->neighbor_cache_entities[cell_idx], count * sizeof(GridMapEntity));
    return count;
}

void set_means(Drive *env) {
    float mean_x = 0.0f;
    float mean_y = 0.0f;
    int64_t point_count = 0;

    // Compute single mean for all entities (vehicles and roads)
    for (int i = 0; i < env->num_entities; i++) {
        if (env->entities[i].type == VEHICLE || env->entities[i].type == PEDESTRIAN ||
            env->entities[i].type == CYCLIST) {
            for (int j = 0; j < env->entities[i].array_size; j++) {
                // Assume a validity flag exists (e.g., valid[j]); adjust if not available
                if (env->entities[i].traj_valid[j]) { // Add validity check if applicable
                    point_count++;
                    mean_x += (env->entities[i].traj_x[j] - mean_x) / point_count;
                    mean_y += (env->entities[i].traj_y[j] - mean_y) / point_count;
                }
            }
        } else if (env->entities[i].type >= 4) {
            for (int j = 0; j < env->entities[i].array_size; j++) {
                point_count++;
                mean_x += (env->entities[i].traj_x[j] - mean_x) / point_count;
                mean_y += (env->entities[i].traj_y[j] - mean_y) / point_count;
            }
        }
    }
    env->world_mean_x = mean_x;
    env->world_mean_y = mean_y;
    for (int i = 0; i < env->num_entities; i++) {
        if (env->entities[i].type == VEHICLE || env->entities[i].type == PEDESTRIAN ||
            env->entities[i].type == CYCLIST || env->entities[i].type >= 4) {
            for (int j = 0; j < env->entities[i].array_size; j++) {
                if (env->entities[i].traj_x[j] == INVALID_POSITION)
                    continue;
                env->entities[i].traj_x[j] -= mean_x;
                env->entities[i].traj_y[j] -= mean_y;
            }
            env->entities[i].goal_position_x -= mean_x;
            env->entities[i].goal_position_y -= mean_y;
        }
    }
}

void move_expert(Drive *env, float *actions, int agent_idx) {
    Entity *agent = &env->entities[agent_idx];
    int t = env->timestep;
    if (t < 0 || t >= agent->array_size) {
        agent->x = INVALID_POSITION;
        agent->y = INVALID_POSITION;
        agent->z = 0.0f;
        agent->heading = 0.0f;
        agent->heading_x = 1.0f;
        agent->heading_y = 0.0f;
        return;
    }
    if (agent->traj_valid && agent->traj_valid[t] == 0) {
        agent->x = INVALID_POSITION;
        agent->y = INVALID_POSITION;
        agent->z = 0.0f;
        agent->heading = 0.0f;
        agent->heading_x = 1.0f;
        agent->heading_y = 0.0f;
        return;
    }
    agent->x = agent->traj_x[t];
    agent->y = agent->traj_y[t];
    agent->z = agent->traj_z[t];
    agent->heading = agent->traj_heading[t];
    agent->heading_x = cosf(agent->heading);
    agent->heading_y = sinf(agent->heading);
}

static inline bool check_line_intersection(float p1[2], float p2[2], float q1[2], float q2[2]) {
    if (fmaxf(p1[0], p2[0]) < fminf(q1[0], q2[0]) || fminf(p1[0], p2[0]) > fmaxf(q1[0], q2[0]) ||
        fmaxf(p1[1], p2[1]) < fminf(q1[1], q2[1]) || fminf(p1[1], p2[1]) > fmaxf(q1[1], q2[1]))
        return false;

    float dx1 = p2[0] - p1[0];
    float dy1 = p2[1] - p1[1];
    float dx2 = q2[0] - q1[0];
    float dy2 = q2[1] - q1[1];

    float cross = dx1 * dy2 - dy1 * dx2;
    if (cross == 0.0f)
        return false;

    float dx3 = p1[0] - q1[0];
    float dy3 = p1[1] - q1[1];

    float s = (dx1 * dy3 - dy1 * dx3) / cross;
    if (s < 0.0f || s > 1.0f)
        return false;
    float t = (dx2 * dy3 - dy2 * dx3) / cross;
    return (t >= 0.0f && t <= 1.0f);
}

int checkNeighbors(Drive *env, float x, float y, GridMapEntity *entity_list, int max_size,
                   const int (*local_offsets)[2], int offset_size) {
    // Get the grid index for the given position (x, y)
    int index = getGridIndex(env, x, y);
    if (index == -1)
        return 0; // Return 0 size if position invalid
    // Calculate 2D grid coordinates
    int cellsX = env->grid_map->grid_cols;
    int gridX = index % cellsX;
    int gridY = index / cellsX;
    int entity_list_count = 0;
    // Fill the provided array
    for (int i = 0; i < offset_size; i++) {
        int nx = gridX + local_offsets[i][0];
        int ny = gridY + local_offsets[i][1];
        // Ensure the neighbor is within grid bounds
        if (nx < 0 || nx >= env->grid_map->grid_cols || ny < 0 || ny >= env->grid_map->grid_rows)
            continue;
        int neighborIndex = ny * env->grid_map->grid_cols + nx;
        int count = env->grid_map->cell_entities_count[neighborIndex];
        // Add entities from this cell to the list
        for (int j = 0; j < count && entity_list_count < max_size; j++) {
            int entityId = env->grid_map->cells[neighborIndex][j].entity_idx;
            int geometry_idx = env->grid_map->cells[neighborIndex][j].geometry_idx;
            entity_list[entity_list_count].entity_idx = entityId;
            entity_list[entity_list_count].geometry_idx = geometry_idx;
            entity_list_count += 1;
        }
    }
    return entity_list_count;
}

static inline int obb_overlap_cs(
    float x1, float y1, float hl1, float hw1, float c1, float s1,
    float x2, float y2, float hl2, float hw2, float c2, float s2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    // Shared relative orientation projections
    float c_rel = fabsf(c1 * c2 + s1 * s2);
    float s_rel = fabsf(c1 * s2 - s1 * c2);

    // Axis 0: car1 length (c1, s1)
    if (fabsf(dx * c1 + dy * s1) > hl1 + hl2 * c_rel + hw2 * s_rel) return 0;
    // Axis 1: car1 width (-s1, c1)
    if (fabsf(-dx * s1 + dy * c1) > hw1 + hl2 * s_rel + hw2 * c_rel) return 0;
    // Axis 2: car2 length (c2, s2)
    if (fabsf(dx * c2 + dy * s2) > hl2 + hl1 * c_rel + hw1 * s_rel) return 0;
    // Axis 3: car2 width (-s2, c2)
    if (fabsf(-dx * s2 + dy * c2) > hw2 + hl1 * s_rel + hw1 * c_rel) return 0;
    return 1;
}

int check_aabb_collision(Entity *car1, Entity *car2) {
    return obb_overlap_cs(
        car1->x, car1->y, car1->length * 0.5f, car1->width * 0.5f, car1->heading_x, car1->heading_y,
        car2->x, car2->y, car2->length * 0.5f, car2->width * 0.5f, car2->heading_x, car2->heading_y
    );
}

int collision_check(Drive *env, int agent_idx) {
    Entity *agent = &env->entities[agent_idx];

    if (agent->x == INVALID_POSITION)
        return -1;

    if (agent->respawn_timestep != -1)
        return -1; // Skip respawning entities

    float ax = agent->x;
    float ay = agent->y;
    float hl1 = agent->length * 0.5f;
    float hw1 = agent->width * 0.5f;
    float c1 = agent->heading_x;
    float s1 = agent->heading_y;
    float r1 = sqrtf(hl1 * hl1 + hw1 * hw1);

    int num_actors = env->num_actors;
    int active_count = env->active_agent_count;
    const int *active_idx = env->active_agent_indices;
    const int *static_idx = env->static_agent_indices;
    Entity *entities = env->entities;

    for (int i = 0; i < num_actors; i++) {
        int index = (i < active_count) ? active_idx[i] : static_idx[i - active_count];
        if (index == -1 || index == agent_idx)
            continue;
        Entity *entity = &entities[index];
        if (entity->respawn_timestep != -1)
            continue;
        float hl2 = entity->length * 0.5f;
        float hw2 = entity->width * 0.5f;
        float mr = r1 + sqrtf(hl2 * hl2 + hw2 * hw2) + 1e-3f;
        float dx = entity->x - ax;
        float dy = entity->y - ay;
        if (dx * dx + dy * dy > mr * mr)
            continue;
        if (obb_overlap_cs(ax, ay, hl1, hw1, c1, s1,
                           entity->x, entity->y, hl2, hw2,
                           entity->heading_x, entity->heading_y)) {
            return index;
        }
    }

    return -1;
}

int check_lane_aligned(Entity *car, Entity *lane, int geometry_idx) {
    // Validate lane geometry length
    if (!lane || lane->array_size < 2)
        return 0;

    // Clamp geometry index to valid segment range [0, array_size-2]
    if (geometry_idx < 0)
        geometry_idx = 0;
    if (geometry_idx >= lane->array_size - 1)
        geometry_idx = lane->array_size - 2;

    // Compute local lane segment heading
    float heading_x1, heading_y1;
    if (geometry_idx > 0) {
        heading_x1 = lane->traj_x[geometry_idx] - lane->traj_x[geometry_idx - 1];
        heading_y1 = lane->traj_y[geometry_idx] - lane->traj_y[geometry_idx - 1];
    } else {
        // For first segment, just use the forward direction
        heading_x1 = lane->traj_x[geometry_idx + 1] - lane->traj_x[geometry_idx];
        heading_y1 = lane->traj_y[geometry_idx + 1] - lane->traj_y[geometry_idx];
    }

    float heading_x2 = lane->traj_x[geometry_idx + 1] - lane->traj_x[geometry_idx];
    float heading_y2 = lane->traj_y[geometry_idx + 1] - lane->traj_y[geometry_idx];

    float heading_1 = atan2f(heading_y1, heading_x1);
    float heading_2 = atan2f(heading_y2, heading_x2);
    float heading = (heading_1 + heading_2) / 2.0f;

    // Normalize to [-pi, pi]
    if (heading > M_PI)
        heading -= 2.0f * M_PI;
    if (heading < -M_PI)
        heading += 2.0f * M_PI;

    // Compute heading difference
    float car_heading = car->heading; // radians
    float heading_diff = fabsf(car_heading - heading);

    if (heading_diff > M_PI)
        heading_diff = 2.0f * M_PI - heading_diff;

    // within 15 degrees
    return (heading_diff < (M_PI / 12.0f)) ? 1 : 0;
}

void reset_agent_metrics(Drive *env, int agent_idx) {
    Entity *agent = &env->entities[agent_idx];
    agent->metrics_array[COLLISION_IDX] = 0.0f;    // vehicle collision
    agent->metrics_array[OFFROAD_IDX] = 0.0f;      // offroad
    agent->metrics_array[LANE_ALIGNED_IDX] = 0.0f; // lane aligned
    agent->metrics_array[LANE_DISTANCE_IDX] = 0.0f; // lane distance
    agent->collision_state = 0;
    agent->collided_with_index = -1;
}

static inline float point_to_segment_dist_sq_2d(float px, float py, float x1, float y1, float x2, float y2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float len_sq = dx * dx + dy * dy;
    if (len_sq == 0.0f) {
        float ex = px - x1;
        float ey = py - y1;
        return ex * ex + ey * ey;
    }
    float t = ((px - x1) * dx + (py - y1) * dy) / len_sq;
    if (t < 0.0f)
        t = 0.0f;
    else if (t > 1.0f)
        t = 1.0f;
    float cx = px - (x1 + t * dx);
    float cy = py - (y1 + t * dy);
    return cx * cx + cy * cy;
}

static inline float point_to_segment_dist_sq_2d_dxdy(
    float px, float py, float x1, float y1, float dx, float dy) {
    float len_sq = dx * dx + dy * dy;
    if (len_sq == 0.0f) {
        float ex = px - x1;
        float ey = py - y1;
        return ex * ex + ey * ey;
    }
    float t = ((px - x1) * dx + (py - y1) * dy) / len_sq;
    if (t < 0.0f)
        t = 0.0f;
    else if (t > 1.0f)
        t = 1.0f;
    float cx = px - (x1 + t * dx);
    float cy = py - (y1 + t * dy);
    return cx * cx + cy * cy;
}

float point_to_segment_distance_2d(float px, float py, float x1, float y1, float x2, float y2) {
    return sqrtf(point_to_segment_dist_sq_2d(px, py, x1, y1, x2, y2));
}

typedef struct PackedCollActor {
    float x, y, hl, hw, hx, hy, r;
    int idx;
} PackedCollActor;

typedef struct PackedCollSoA {
    float x[MAX_AGENTS + 8];
    float y[MAX_AGENTS + 8];
    float r[MAX_AGENTS + 8];
    float hl[MAX_AGENTS];
    float hw[MAX_AGENTS];
    float hx[MAX_AGENTS];
    float hy[MAX_AGENTS];
    int idx[MAX_AGENTS];
    int count;
} PackedCollSoA;

#if BBX_HAVE_X86_SIMD
BBX_DRIVE_TARGET_AVX512 static int bbx_drive_coll_check_soa_avx512(
    const PackedCollSoA *soa, int agent_idx,
    float ax, float ay, float hl1, float hw1, float c1, float s1, float r1) {
    const int n = soa->count;
    const __m512 vax = _mm512_set1_ps(ax);
    const __m512 vay = _mm512_set1_ps(ay);
    const __m512 vr1 = _mm512_set1_ps(r1);
    const __m512 veps = _mm512_set1_ps(1e-3f);
    for (int i = 0; i < n; i += 16) {
        int rem = n - i;
        __mmask16 kload = (rem >= 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
        __m512 vdx = _mm512_sub_ps(_mm512_maskz_loadu_ps(kload, soa->x + i), vax);
        __m512 vdy = _mm512_sub_ps(_mm512_maskz_loadu_ps(kload, soa->y + i), vay);
        __m512 vr = _mm512_maskz_loadu_ps(kload, soa->r + i);
        __m512 vmr = _mm512_add_ps(_mm512_add_ps(vr1, vr), veps);
        __m512 vmr2 = _mm512_mul_ps(vmr, vmr);
        __m512 vd2 = _mm512_add_ps(_mm512_mul_ps(vdx, vdx), _mm512_mul_ps(vdy, vdy));
        uint32_t m = (uint32_t)_mm512_mask_cmp_ps_mask(kload, vd2, vmr2, _CMP_LE_OQ);
        while (m) {
            int bit = __builtin_ctz(m);
            m &= m - 1u;
            int k = i + bit;
            int idx = soa->idx[k];
            if (idx == agent_idx) continue;
            if (obb_overlap_cs(ax, ay, hl1, hw1, c1, s1,
                               soa->x[k], soa->y[k], soa->hl[k], soa->hw[k],
                               soa->hx[k], soa->hy[k])) {
                return idx;
            }
        }
    }
    return -1;
}

BBX_DRIVE_TARGET_AVX2 static int bbx_drive_coll_check_soa_avx2(
    const PackedCollSoA *soa, int agent_idx,
    float ax, float ay, float hl1, float hw1, float c1, float s1, float r1) {
    const int n = soa->count;
    const __m256 vax = _mm256_set1_ps(ax);
    const __m256 vay = _mm256_set1_ps(ay);
    const __m256 vr1 = _mm256_set1_ps(r1);
    const __m256 veps = _mm256_set1_ps(1e-3f);
    for (int i = 0; i < n; i += 8) {
        __m256 vdx = _mm256_sub_ps(_mm256_loadu_ps(soa->x + i), vax);
        __m256 vdy = _mm256_sub_ps(_mm256_loadu_ps(soa->y + i), vay);
        __m256 vr = _mm256_loadu_ps(soa->r + i);
        __m256 vmr = _mm256_add_ps(_mm256_add_ps(vr1, vr), veps);
        __m256 vmr2 = _mm256_mul_ps(vmr, vmr);
        __m256 vd2 = _mm256_add_ps(_mm256_mul_ps(vdx, vdx), _mm256_mul_ps(vdy, vdy));
        uint32_t m = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(vd2, vmr2, _CMP_LE_OQ));
        int rem = n - i;
        if (rem < 8) m &= (1u << rem) - 1u;
        while (m) {
            int bit = __builtin_ctz(m);
            m &= m - 1u;
            int k = i + bit;
            int idx = soa->idx[k];
            if (idx == agent_idx) continue;
            if (obb_overlap_cs(ax, ay, hl1, hw1, c1, s1,
                               soa->x[k], soa->y[k], soa->hl[k], soa->hw[k],
                               soa->hx[k], soa->hy[k])) {
                return idx;
            }
        }
    }
    return -1;
}
#endif

static inline int collision_check_soa(const PackedCollSoA *soa, Drive *env, int agent_idx) {
    Entity *agent = &env->entities[agent_idx];
    if (agent->x == INVALID_POSITION || agent->respawn_timestep != -1)
        return -1;

    float ax = agent->x;
    float ay = agent->y;
    float hl1 = agent->length * 0.5f;
    float hw1 = agent->width * 0.5f;
    float c1 = agent->heading_x;
    float s1 = agent->heading_y;
    float r1 = sqrtf(hl1 * hl1 + hw1 * hw1);
    int n = soa->count;
    int hit = -1;
#if BBX_HAVE_X86_SIMD
    if (bbx_drive_has_avx512() && n >= 16) {
        hit = bbx_drive_coll_check_soa_avx512(soa, agent_idx, ax, ay, hl1, hw1, c1, s1, r1);
    } else if (bbx_drive_has_avx2() && n >= 8) {
        hit = bbx_drive_coll_check_soa_avx2(soa, agent_idx, ax, ay, hl1, hw1, c1, s1, r1);
    } else
#endif
    {
        for (int i = 0; i < n; i++) {
            int index = soa->idx[i];
            if (index == agent_idx) continue;
            float dx = soa->x[i] - ax;
            float dy = soa->y[i] - ay;
            float mr = r1 + soa->r[i] + 1e-3f;
            float mr2 = mr * mr;
            if (dx * dx + dy * dy > mr2) continue;
            if (obb_overlap_cs(ax, ay, hl1, hw1, c1, s1,
                               soa->x[i], soa->y[i], soa->hl[i], soa->hw[i],
                               soa->hx[i], soa->hy[i])) {
                hit = index;
                break;
            }
        }
    }
    if (hit != -1) return hit;

    // Exact overflow fallback when scene has > MAX_AGENTS actors
    if (n >= MAX_AGENTS && env->num_actors > MAX_AGENTS) {
        int act_cnt = env->active_agent_count;
        for (int j = MAX_AGENTS; j < env->num_actors; j++) {
            int idx = (j < act_cnt) ? env->active_agent_indices[j] : env->static_agent_indices[j - act_cnt];
            if (idx == -1 || idx == agent_idx) continue;
            Entity *other = &env->entities[idx];
            if (other->respawn_timestep != -1) continue;
            float hl2 = other->length * 0.5f;
            float hw2 = other->width * 0.5f;
            float mr = r1 + sqrtf(hl2 * hl2 + hw2 * hw2) + 1e-3f;
            float dx = other->x - ax;
            float dy = other->y - ay;
            if (dx * dx + dy * dy > mr * mr) continue;
            if (obb_overlap_cs(ax, ay, hl1, hw1, c1, s1,
                               other->x, other->y, hl2, hw2,
                               other->heading_x, other->heading_y)) {
                return idx;
            }
        }
    }
    return -1;
}

static inline int collision_check_packed(
    const PackedCollActor *actors, int n_actors, Drive *env, int agent_idx) {
    Entity *agent = &env->entities[agent_idx];
    if (agent->x == INVALID_POSITION || agent->respawn_timestep != -1)
        return -1;

    float ax = agent->x;
    float ay = agent->y;
    float hl1 = agent->length * 0.5f;
    float hw1 = agent->width * 0.5f;
    float c1 = agent->heading_x;
    float s1 = agent->heading_y;
    float r1 = sqrtf(hl1 * hl1 + hw1 * hw1);

    for (int i = 0; i < n_actors; i++) {
        int index = actors[i].idx;
        if (index == agent_idx)
            continue;
        float dx = actors[i].x - ax;
        float dy = actors[i].y - ay;
        float mr = r1 + actors[i].r + 1e-3f;
        float mr2 = mr * mr;
        if (dx * dx + dy * dy > mr2)
            continue;
        if (obb_overlap_cs(ax, ay, hl1, hw1, c1, s1,
                           actors[i].x, actors[i].y, actors[i].hl, actors[i].hw,
                           actors[i].hx, actors[i].hy)) {
            return index;
        }
    }
    return -1;
}

static inline float _aabb_dist_sq_safe(float ax, float ay, float minx, float maxx, float miny, float maxy) {
    float dx = (ax < minx) ? (minx - ax) : ((ax > maxx) ? (ax - maxx) : 0.0f);
    float dy = (ay < miny) ? (miny - ay) : ((ay > maxy) ? (ay - maxy) : 0.0f);
    if (dx > 1e-4f) dx -= 1e-4f; else dx = 0.0f;
    if (dy > 1e-4f) dy -= 1e-4f; else dy = 0.0f;
    return dx * dx + dy * dy;
}

#if BBX_HAVE_X86_SIMD
BBX_DRIVE_TARGET_AVX512 static uint32_t bbx_drive_aabb_mask_avx512(
    float ax, float ay,
    const float *minx, const float *maxx, const float *miny, const float *maxy,
    int start_idx, int end_idx, float min_dist_sq) {
    __m512 vax = _mm512_set1_ps(ax);
    __m512 vay = _mm512_set1_ps(ay);
    __m512 vzero = _mm512_setzero_ps();
    __m512 veps = _mm512_set1_ps(1e-4f);
    __m512 vlim = _mm512_set1_ps(min_dist_sq);
    uint32_t mask = 0u;
    int i = start_idx;
    while (i < end_idx) {
        int rem = end_idx - i;
        __mmask16 kload = (rem >= 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
        __m512 vx0 = _mm512_maskz_loadu_ps(kload, minx + i);
        __m512 vx1 = _mm512_maskz_loadu_ps(kload, maxx + i);
        __m512 vy0 = _mm512_maskz_loadu_ps(kload, miny + i);
        __m512 vy1 = _mm512_maskz_loadu_ps(kload, maxy + i);
        __m512 dx = _mm512_max_ps(vzero, _mm512_max_ps(_mm512_sub_ps(vx0, vax), _mm512_sub_ps(vax, vx1)));
        __m512 dy = _mm512_max_ps(vzero, _mm512_max_ps(_mm512_sub_ps(vy0, vay), _mm512_sub_ps(vay, vy1)));
        dx = _mm512_max_ps(vzero, _mm512_sub_ps(dx, veps));
        dy = _mm512_max_ps(vzero, _mm512_sub_ps(dy, veps));
        __m512 d2 = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
        uint32_t m = (uint32_t)_mm512_mask_cmp_ps_mask(kload, d2, vlim, _CMP_LE_OQ);
        mask |= (m << (i - start_idx));
        i += 16;
    }
    return mask;
}

BBX_DRIVE_TARGET_AVX2 static uint32_t bbx_drive_aabb_mask_avx2(
    float ax, float ay,
    const float *minx, const float *maxx, const float *miny, const float *maxy,
    int start_idx, int end_idx, float min_dist_sq) {
    __m256 vax = _mm256_set1_ps(ax);
    __m256 vay = _mm256_set1_ps(ay);
    __m256 vzero = _mm256_setzero_ps();
    __m256 veps = _mm256_set1_ps(1e-4f);
    __m256 vlim = _mm256_set1_ps(min_dist_sq);
    uint32_t mask = 0u;
    int i = start_idx;
    while (i < end_idx) {
        __m256 vx0 = _mm256_loadu_ps(minx + i);
        __m256 vx1 = _mm256_loadu_ps(maxx + i);
        __m256 vy0 = _mm256_loadu_ps(miny + i);
        __m256 vy1 = _mm256_loadu_ps(maxy + i);
        __m256 dx = _mm256_max_ps(vzero, _mm256_max_ps(_mm256_sub_ps(vx0, vax), _mm256_sub_ps(vax, vx1)));
        __m256 dy = _mm256_max_ps(vzero, _mm256_max_ps(_mm256_sub_ps(vy0, vay), _mm256_sub_ps(vay, vy1)));
        dx = _mm256_max_ps(vzero, _mm256_sub_ps(dx, veps));
        dy = _mm256_max_ps(vzero, _mm256_sub_ps(dy, veps));
        __m256 d2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
        uint32_t m = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(d2, vlim, _CMP_LE_OQ));
        int rem = end_idx - i;
        if (rem < 8) m &= (1u << rem) - 1u;
        mask |= (m << (i - start_idx));
        i += 8;
    }
    return mask;
}
#endif

static void *_map_asset_alloc_meta25_slab(MapAsset *asset, size_t bytes) {
    bytes = (bytes + 15u) & ~(size_t)15u;
    LazyMeta25Slab *slab = asset->meta25_slabs;
    if (!slab || slab->capacity - slab->used < bytes) {
        size_t cap = 65536u;
        if (cap < bytes) cap = bytes;
        LazyMeta25Slab *ns = (LazyMeta25Slab *)malloc(sizeof(LazyMeta25Slab));
        if (!ns) return NULL;
        ns->data = (unsigned char *)malloc(cap);
        if (!ns->data) {
            free(ns);
            return NULL;
        }
        ns->used = 0;
        ns->capacity = cap;
        ns->next = asset->meta25_slabs;
        asset->meta25_slabs = ns;
        slab = ns;
    }
    void *ptr = slab->data + slab->used;
    slab->used += bytes;
    return ptr;
}

static const CellMeta25 *map_asset_populate_cell_meta25(MapAsset *asset, int center_index) {
    pthread_mutex_lock(&asset->lazy_mutex);
    CellMeta25 *meta = &asset->cell_meta25[center_index];
    if (__atomic_load_n(&meta->ready, __ATOMIC_RELAXED)) {
        pthread_mutex_unlock(&asset->lazy_mutex);
        return meta;
    }
    const GridMap *gm = asset->grid_map;
    const int cols = gm->grid_cols;
    const int rows = gm->grid_rows;
    const int gridX = center_index % cols;
    const int gridY = center_index / cols;
    const CellGeomBounds *bounds = asset->cell_bounds;
    float eminx = INFINITY, emaxx = -INFINITY, eminy = INFINITY, emaxy = -INFINITY;
    uint32_t emask = 0u, lmask = 0u;
    int total_seen = 0;
    int edge_offs[25];
    int n_edge = 0;
    for (int off = 0; off < 25; off++) {
        int nx = gridX + collision_offsets[off][0];
        int ny = gridY + collision_offsets[off][1];
        if ((unsigned)nx >= (unsigned)cols || (unsigned)ny >= (unsigned)rows) continue;
        const CellGeomBounds *cb = &bounds[ny * cols + nx];
        total_seen += cb->total_cnt;
        if (cb->edge_cnt > 0) {
            emask |= (1u << off);
            edge_offs[n_edge++] = off;
            if (cb->edge_min_x < eminx) eminx = cb->edge_min_x;
            if (cb->edge_max_x > emaxx) emaxx = cb->edge_max_x;
            if (cb->edge_min_y < eminy) eminy = cb->edge_min_y;
            if (cb->edge_max_y > emaxy) emaxy = cb->edge_max_y;
        }
        if (cb->lane_cnt > 0) {
            lmask |= (1u << off);
        }
    }
    meta->edge_min_x = eminx;
    meta->edge_max_x = emaxx;
    meta->edge_min_y = eminy;
    meta->edge_max_y = emaxy;
    meta->edge_mask = emask;
    meta->lane_mask = lmask;
    meta->total_ok = (total_seen <= MAX_ENTITIES_PER_CELL * 25) ? 1u : 0u;

    // Build contiguous L1-friendly lane-cell list ordered:
    // center (off=12), inner 3x3 ring (6,7,8,11,13,16,17,18), then outer 5x5 ring.
    if (lmask != 0u) {
        static const uint8_t k_lane_order[25] = {
            12,
            6, 7, 8, 11, 13, 16, 17, 18,
            0, 1, 2, 3, 4, 5, 9, 10, 14, 15, 19, 20, 21, 22, 23, 24
        };
        Meta25LaneData *ld = (Meta25LaneData *)_map_asset_alloc_meta25_slab(asset, sizeof(Meta25LaneData));
        if (ld) {
            int n_cells = 0;
            int n_inner = 0;
            for (int oi = 0; oi < 25; oi++) {
                int off = k_lane_order[oi];
                if (!(lmask & (1u << off))) continue;
                int ni = (gridY + collision_offsets[off][1]) * cols + (gridX + collision_offsets[off][0]);
                const CellGeomBounds *cb = &bounds[ni];
                ld->minx[n_cells] = cb->lane_min_x;
                ld->maxx[n_cells] = cb->lane_max_x;
                ld->miny[n_cells] = cb->lane_min_y;
                ld->maxy[n_cells] = cb->lane_max_y;
                ld->lane_off[n_cells] = cb->lane_off;
                ld->lane_cnt[n_cells] = cb->lane_cnt;
                ld->off[n_cells] = (uint8_t)off;
                n_cells++;
                if (oi < 9) n_inner = n_cells;
            }
            for (int k = n_cells; k < 32; k++) {
                ld->minx[k] = INFINITY;
                ld->maxx[k] = -INFINITY;
                ld->miny[k] = INFINITY;
                ld->maxy[k] = -INFINITY;
            }
            ld->n_cells = (uint8_t)n_cells;
            ld->n_inner = (uint8_t)n_inner;
            meta->lane_data = ld;
        }
    }

    if (n_edge > 0) {
        size_t ed_bytes = offsetof(Meta25EdgeData, cells) + (size_t)n_edge * sizeof(Meta25EdgeCell);
        // Allocate full Meta25EdgeData or tight struct; keep n_cells first? Place n_cells in header or alloc sizeof(Meta25EdgeData).
        (void)ed_bytes;
        Meta25EdgeData *ed = (Meta25EdgeData *)_map_asset_alloc_meta25_slab(asset, sizeof(Meta25EdgeData));
        if (ed) {
            ed->n_cells = n_edge;
            for (int ei = 0; ei < n_edge; ei++) {
                int off = edge_offs[ei];
                int ni = (gridY + collision_offsets[off][1]) * cols + (gridX + collision_offsets[off][0]);
                const CellGeomBounds *cb = &bounds[ni];
                ed->cells[ei].minx = cb->edge_min_x;
                ed->cells[ei].maxx = cb->edge_max_x;
                ed->cells[ei].miny = cb->edge_min_y;
                ed->cells[ei].maxy = cb->edge_max_y;
                ed->cells[ei].edge_off = cb->edge_off;
                ed->cells[ei].edge_cnt = cb->edge_cnt;
            }
            meta->edge_data = ed;
        }
    }

    __atomic_store_n(&meta->ready, 1u, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&asset->lazy_mutex);
    return meta;
}

static inline const CellMeta25 *map_asset_get_cell_meta25(MapAsset *asset, int center_index) {
    const CellMeta25 *meta = &asset->cell_meta25[center_index];
    if (__builtin_expect(__atomic_load_n(&meta->ready, __ATOMIC_ACQUIRE) != 0u, 1)) {
        return meta;
    }
    return map_asset_populate_cell_meta25(asset, center_index);
}

// Fast exact offroad-only check for non-ego active agents during vec_rollout_pdm
// when lane/reward fields are unread (only stopped/removed physics matter).
static int check_offroad_only_fast(Drive *env, int agent_idx) {
    Entity *agent = &env->entities[agent_idx];
    if (agent->x == INVALID_POSITION) return 0;

    float ax = agent->x;
    float ay = agent->y;
    int center_index = getGridIndex(env, ax, ay);
    if (center_index == -1) return 0;

    float half_length = agent->length * 0.5f;
    float half_width = agent->width * 0.5f;
    float cos_heading = agent->heading_x;
    float sin_heading = agent->heading_y;

    GridMap *gm = env->grid_map;
    int cols = gm->grid_cols;
    int rows = gm->grid_rows;
    int gridX = center_index % cols;
    int gridY = center_index / cols;
    const int max_seen = MAX_ENTITIES_PER_CELL * 25;
    MapAsset *asset = env->map_asset;

    if (asset != NULL && asset->cell_bounds != NULL && asset->cell_meta25 != NULL) {
        const CellMeta25 *meta = map_asset_get_cell_meta25(asset, center_index);
        if (meta->edge_mask == 0u) return 0;
        float ex_pad = half_length * fabsf(cos_heading) + half_width * fabsf(sin_heading) + 1e-4f;
        float ey_pad = half_length * fabsf(sin_heading) + half_width * fabsf(cos_heading) + 1e-4f;
        if (meta->edge_max_x < ax - ex_pad || meta->edge_min_x > ax + ex_pad ||
            meta->edge_max_y < ay - ey_pad || meta->edge_min_y > ay + ey_pad) {
            return 0;
        }

        float corners[4][2];
        float car_min_x = INFINITY, car_max_x = -INFINITY;
        float car_min_y = INFINITY, car_max_y = -INFINITY;
        for (int i = 0; i < 4; i++) {
            float cx = ax + (offsets[i][0] * half_length * cos_heading - offsets[i][1] * half_width * sin_heading);
            float cy = ay + (offsets[i][0] * half_length * sin_heading + offsets[i][1] * half_width * cos_heading);
            corners[i][0] = cx;
            corners[i][1] = cy;
            if (cx < car_min_x) car_min_x = cx;
            if (cx > car_max_x) car_max_x = cx;
            if (cy < car_min_y) car_min_y = cy;
            if (cy > car_max_y) car_max_y = cy;
        }

        const CellGeomBounds *bounds = asset->cell_bounds;
        if (meta->total_ok) {
            const CellEdgeSeg *epool = asset->cell_edge_segs;
            const Meta25EdgeData *ed = meta->edge_data;
            if (ed) {
                int nc = ed->n_cells;
                const Meta25EdgeCell *ecells = ed->cells;
                for (int ci = 0; ci < nc; ci++) {
                    if (ecells[ci].maxx < car_min_x || ecells[ci].minx > car_max_x ||
                        ecells[ci].maxy < car_min_y || ecells[ci].miny > car_max_y) {
                        continue;
                    }
                    const CellEdgeSeg *es = epool + ecells[ci].edge_off;
                    int ec = ecells[ci].edge_cnt;
                    for (int j = 0; j < ec; j++, es++) {
                        if (es->e_idx == agent_idx) continue;
                        if (es->maxx < car_min_x || es->minx > car_max_x ||
                            es->maxy < car_min_y || es->miny > car_max_y) {
                            continue;
                        }
                        float start[2] = {es->sx, es->sy};
                        float end[2] = {es->ex, es->ey};
                        for (int k = 0; k < 4; k++) {
                            int next = (k + 1) & 3;
                            if (check_line_intersection(corners[k], corners[next], start, end)) {
                                return 1;
                            }
                        }
                    }
                }
                return 0;
            }
            uint32_t em = meta->edge_mask;
            while (em) {
                int off = __builtin_ctz(em);
                em &= em - 1u;
                int ni = (gridY + collision_offsets[off][1]) * cols + (gridX + collision_offsets[off][0]);
                const CellGeomBounds *cb = &bounds[ni];
                if (cb->edge_max_x < car_min_x || cb->edge_min_x > car_max_x ||
                    cb->edge_max_y < car_min_y || cb->edge_min_y > car_max_y) {
                    continue;
                }
                const CellEdgeSeg *es = epool + cb->edge_off;
                int ec = cb->edge_cnt;
                for (int j = 0; j < ec; j++, es++) {
                    if (es->e_idx == agent_idx) continue;
                    if (es->maxx < car_min_x || es->minx > car_max_x ||
                        es->maxy < car_min_y || es->miny > car_max_y) {
                        continue;
                    }
                    float start[2] = {es->sx, es->sy};
                    float end[2] = {es->ex, es->ey};
                    for (int k = 0; k < 4; k++) {
                        int next = (k + 1) & 3;
                        if (check_line_intersection(corners[k], corners[next], start, end)) {
                            return 1;
                        }
                    }
                }
            }
            return 0;
        }
        // Rare fallback when total_seen > max_seen: preserve exact 750-segment cap
        const CellGeomSeg *geom_pool = asset->cell_geom_segs;
        const int *geom_off = asset->cell_geom_offset;
        int seen = 0;
        for (int off = 0; off < 25 && seen < max_seen; off++) {
            int nx = gridX + collision_offsets[off][0];
            int ny = gridY + collision_offsets[off][1];
            if ((unsigned)nx >= (unsigned)cols || (unsigned)ny >= (unsigned)rows) continue;
            int ni = ny * cols + nx;
            int s0 = geom_off[ni];
            int s1 = geom_off[ni + 1];
            int count = s1 - s0;
            const CellGeomSeg *seg = geom_pool + s0;
            for (int j = 0; j < count && seen < max_seen; j++, seen++, seg++) {
                if (seg->etype != ROAD_EDGE || seg->e_idx == -1 || seg->e_idx == agent_idx) continue;
                float sx = seg->sx, sy = seg->sy, ex = seg->ex, ey = seg->ey;
                if (fmaxf(sx, ex) < car_min_x || fminf(sx, ex) > car_max_x ||
                    fmaxf(sy, ey) < car_min_y || fminf(sy, ey) > car_max_y)
                    continue;
                float start[2] = {sx, sy};
                float end[2] = {ex, ey};
                for (int k = 0; k < 4; k++) {
                    int next = (k + 1) & 3;
                    if (check_line_intersection(corners[k], corners[next], start, end)) {
                        return 1;
                    }
                }
            }
        }
        return 0;
    }

    float corners[4][2];
    float car_min_x = INFINITY, car_max_x = -INFINITY;
    float car_min_y = INFINITY, car_max_y = -INFINITY;
    for (int i = 0; i < 4; i++) {
        float cx = ax + (offsets[i][0] * half_length * cos_heading - offsets[i][1] * half_width * sin_heading);
        float cy = ay + (offsets[i][0] * half_length * sin_heading + offsets[i][1] * half_width * cos_heading);
        corners[i][0] = cx;
        corners[i][1] = cy;
        if (cx < car_min_x) car_min_x = cx;
        if (cx > car_max_x) car_max_x = cx;
        if (cy < car_min_y) car_min_y = cy;
        if (cy > car_max_y) car_max_y = cy;
    }

    // Fallback when no MapAsset
    int seen = 0;
    Entity *entities = env->entities;
    for (int off = 0; off < 25 && seen < max_seen; off++) {
        int nx = gridX + collision_offsets[off][0];
        int ny = gridY + collision_offsets[off][1];
        if ((unsigned)nx >= (unsigned)cols || (unsigned)ny >= (unsigned)rows) continue;
        int ni = ny * cols + nx;
        int count = gm->cell_entities_count[ni];
        const GridMapEntity *cell = gm->cells[ni];
        for (int j = 0; j < count && seen < max_seen; j++, seen++) {
            int e_idx = cell[j].entity_idx;
            if (e_idx == -1 || e_idx == agent_idx) continue;
            Entity *entity = &entities[e_idx];
            if (entity->type != ROAD_EDGE) continue;
            int g_idx = cell[j].geometry_idx;
            float sx = entity->traj_x[g_idx];
            float sy = entity->traj_y[g_idx];
            float ex = entity->traj_x[g_idx + 1];
            float ey = entity->traj_y[g_idx + 1];
            if (fmaxf(sx, ex) < car_min_x || fminf(sx, ex) > car_max_x ||
                fmaxf(sy, ey) < car_min_y || fminf(sy, ey) > car_max_y)
                continue;
            float start[2] = {sx, sy};
            float end[2] = {ex, ey};
            for (int k = 0; k < 4; k++) {
                int next = (k + 1) & 3;
                if (check_line_intersection(corners[k], corners[next], start, end)) {
                    return 1;
                }
            }
        }
    }
    return 0;
}

static void compute_agent_metrics_ex(
    Drive *env, int agent_idx, int env_idx, const PackedCollSoA *coll_soa) {
    Entity *agent = &env->entities[agent_idx];

    reset_agent_metrics(env, agent_idx);

    if (agent->x == INVALID_POSITION)
        return; // invalid agent position (e.g. if removed before.)

    int collided = 0;
    float half_length = agent->length * 0.5f;
    float half_width = agent->width * 0.5f;
    float cos_heading = agent->heading_x;
    float sin_heading = agent->heading_y;
    float min_dist_sq = (float)INT16_MAX * (float)INT16_MAX;
    int best_cross_nonneg = 1;

    int closest_lane_entity_idx = -1;
    int closest_lane_geometry_idx = -1;
    int have_precomp_lane_h = 0;
    float best_lane_h = 0.0f;
    float best_lane_align_h = 0.0f;

    float ax = agent->x;
    float ay = agent->y;

    // Iterate the 25 neighbor grid cells directly (zero stack copy, exact same traversal order & 750-item cap)
    int center_index = getGridIndex(env, ax, ay);
    if (center_index != -1) {
        GridMap *gm = env->grid_map;
        int cols = gm->grid_cols;
        int rows = gm->grid_rows;
        int gridX = center_index % cols;
        int gridY = center_index / cols;
        int seen = 0;
        const int max_seen = MAX_ENTITIES_PER_CELL * 25;
        MapAsset *asset = env->map_asset;

        if (asset != NULL && asset->cell_bounds != NULL && asset->cell_meta25 != NULL) {
            const CellMeta25 *meta = map_asset_get_cell_meta25(asset, center_index);
            const CellGeomBounds *bounds = asset->cell_bounds;
            float corners[4][2];
            float car_min_x = 0.0f, car_max_x = 0.0f, car_min_y = 0.0f, car_max_y = 0.0f;
            int have_corners = 0;
            int any_edge_overlap = 0;

            if (meta->edge_mask != 0u) {
                float ex_pad = half_length * fabsf(cos_heading) + half_width * fabsf(sin_heading) + 1e-4f;
                float ey_pad = half_length * fabsf(sin_heading) + half_width * fabsf(cos_heading) + 1e-4f;
                if (!(meta->edge_max_x < ax - ex_pad || meta->edge_min_x > ax + ex_pad ||
                      meta->edge_max_y < ay - ey_pad || meta->edge_min_y > ay + ey_pad)) {
                    car_min_x = INFINITY; car_max_x = -INFINITY;
                    car_min_y = INFINITY; car_max_y = -INFINITY;
                    for (int i = 0; i < 4; i++) {
                        float cx = ax + (offsets[i][0] * half_length * cos_heading - offsets[i][1] * half_width * sin_heading);
                        float cy = ay + (offsets[i][0] * half_length * sin_heading + offsets[i][1] * half_width * cos_heading);
                        corners[i][0] = cx;
                        corners[i][1] = cy;
                        if (cx < car_min_x) car_min_x = cx;
                        if (cx > car_max_x) car_max_x = cx;
                        if (cy < car_min_y) car_min_y = cy;
                        if (cy > car_max_y) car_max_y = cy;
                    }
                    have_corners = 1;
                    const Meta25EdgeData *ed = meta->edge_data;
                    if (ed) {
                        int nc = ed->n_cells;
                        const Meta25EdgeCell *ecells = ed->cells;
                        for (int ci = 0; ci < nc; ci++) {
                            if (!(ecells[ci].maxx < car_min_x || ecells[ci].minx > car_max_x ||
                                  ecells[ci].maxy < car_min_y || ecells[ci].miny > car_max_y)) {
                                any_edge_overlap = 1;
                                break;
                            }
                        }
                    } else {
                        uint32_t em = meta->edge_mask;
                        while (em) {
                            int off = __builtin_ctz(em);
                            em &= em - 1u;
                            int ni = (gridY + collision_offsets[off][1]) * cols + (gridX + collision_offsets[off][0]);
                            const CellGeomBounds *cb = &bounds[ni];
                            if (!(cb->edge_max_x < car_min_x || cb->edge_min_x > car_max_x ||
                                  cb->edge_max_y < car_min_y || cb->edge_min_y > car_max_y)) {
                                any_edge_overlap = 1;
                                break;
                            }
                        }
                    }
                }
            }

            if (meta->total_ok && !any_edge_overlap) {
                // Fast bit-exact path (~99% of steps): no ROAD_EDGE overlaps car_aabb and all 25 cells
                // fit within max_seen. Visit center + 3x3 inner ring first to shrink min_dist_sq
                // before pruning outer 5x5 cells (SIMD when AVX2 available), breaking exact ties
                // with (off < best_off) to match original off=0..24 order bit-for-bit.
                const CellLaneSeg *lpool = asset->cell_lane_segs;
                const CellLaneMeta *lmeta = asset->cell_lane_meta;
                const int check_self = (agent_idx >= env->num_objects);
                int best_off = 25;
                int best_lidx = -1;
                const Meta25LaneData *ld = meta->lane_data;
                if (ld != NULL) {
                    const int n_inner = ld->n_inner;
                    const int n_cells = ld->n_cells;
                    for (int ci = 0; ci < n_inner; ci++) {
                        if (ci > 0 && _aabb_dist_sq_safe(ax, ay, ld->minx[ci], ld->maxx[ci], ld->miny[ci], ld->maxy[ci]) > min_dist_sq) {
                            continue;
                        }
                        int off = ld->off[ci];
                        int loff = ld->lane_off[ci];
                        int lc = ld->lane_cnt[ci];
                        const CellLaneSeg *ls = lpool + loff;
                        for (int j = 0; j < lc; j++, ls++) {
                            if (check_self && lmeta[loff + j].e_idx == agent_idx) continue;
                            if (_aabb_dist_sq_safe(ax, ay, ls->minx, ls->maxx, ls->miny, ls->maxy) > min_dist_sq) continue;
                            float d_sq = point_to_segment_dist_sq_2d_dxdy(ax, ay, ls->sx, ls->sy, ls->dx, ls->dy);
                            if (d_sq < min_dist_sq || (d_sq == min_dist_sq && off < best_off)) {
                                float cross = (ax - ls->sx) * ls->dy - (ay - ls->sy) * ls->dx;
                                min_dist_sq = d_sq;
                                best_off = off;
                                best_cross_nonneg = (cross >= 0.0f);
                                best_lidx = loff + j;
                            }
                        }
                    }
                    if (n_inner < n_cells) {
                        uint32_t outer_mask = 0u;
#if BBX_HAVE_X86_SIMD
                        if (bbx_drive_has_avx512() && (n_cells - n_inner) >= 9) {
                            outer_mask = bbx_drive_aabb_mask_avx512(
                                ax, ay, ld->minx, ld->maxx, ld->miny, ld->maxy,
                                n_inner, n_cells, min_dist_sq);
                        } else if (bbx_drive_has_avx2()) {
                            outer_mask = bbx_drive_aabb_mask_avx2(
                                ax, ay, ld->minx, ld->maxx, ld->miny, ld->maxy,
                                n_inner, n_cells, min_dist_sq);
                        } else
#endif
                        {
                            for (int ci = n_inner; ci < n_cells; ci++) {
                                if (_aabb_dist_sq_safe(ax, ay, ld->minx[ci], ld->maxx[ci], ld->miny[ci], ld->maxy[ci]) <= min_dist_sq) {
                                    outer_mask |= (1u << (ci - n_inner));
                                }
                            }
                        }
                        while (outer_mask) {
                            int bit = __builtin_ctz(outer_mask);
                            outer_mask &= outer_mask - 1u;
                            int ci = n_inner + bit;
                            // Re-check against tightened min_dist_sq if an earlier outer cell improved it
                            if (_aabb_dist_sq_safe(ax, ay, ld->minx[ci], ld->maxx[ci], ld->miny[ci], ld->maxy[ci]) > min_dist_sq) {
                                continue;
                            }
                            int off = ld->off[ci];
                            int loff = ld->lane_off[ci];
                            int lc = ld->lane_cnt[ci];
                            const CellLaneSeg *ls = lpool + loff;
                            for (int j = 0; j < lc; j++, ls++) {
                                if (check_self && lmeta[loff + j].e_idx == agent_idx) continue;
                                if (_aabb_dist_sq_safe(ax, ay, ls->minx, ls->maxx, ls->miny, ls->maxy) > min_dist_sq) continue;
                                float d_sq = point_to_segment_dist_sq_2d_dxdy(ax, ay, ls->sx, ls->sy, ls->dx, ls->dy);
                                if (d_sq < min_dist_sq || (d_sq == min_dist_sq && off < best_off)) {
                                    float cross = (ax - ls->sx) * ls->dy - (ay - ls->sy) * ls->dx;
                                    min_dist_sq = d_sq;
                                    best_off = off;
                                    best_cross_nonneg = (cross >= 0.0f);
                                    best_lidx = loff + j;
                                }
                            }
                        }
                    }
                } else {
                    uint32_t lmask = meta->lane_mask;
                    while (lmask) {
                        int off = __builtin_ctz(lmask);
                        lmask &= lmask - 1u;
                        int ni = (gridY + collision_offsets[off][1]) * cols + (gridX + collision_offsets[off][0]);
                        const CellGeomBounds *cb = &bounds[ni];
                        if (_aabb_dist_sq_safe(ax, ay, cb->lane_min_x, cb->lane_max_x, cb->lane_min_y, cb->lane_max_y) > min_dist_sq) {
                            continue;
                        }
                        int loff = cb->lane_off;
                        const CellLaneSeg *ls = lpool + loff;
                        int lc = cb->lane_cnt;
                        for (int j = 0; j < lc; j++, ls++) {
                            if (check_self && lmeta[loff + j].e_idx == agent_idx) continue;
                            if (_aabb_dist_sq_safe(ax, ay, ls->minx, ls->maxx, ls->miny, ls->maxy) > min_dist_sq) continue;
                            float d_sq = point_to_segment_dist_sq_2d_dxdy(ax, ay, ls->sx, ls->sy, ls->dx, ls->dy);
                            if (d_sq < min_dist_sq || (d_sq == min_dist_sq && off < best_off)) {
                                float cross = (ax - ls->sx) * ls->dy - (ay - ls->sy) * ls->dx;
                                min_dist_sq = d_sq;
                                best_off = off;
                                best_cross_nonneg = (cross >= 0.0f);
                                best_lidx = loff + j;
                            }
                        }
                    }
                }
                if (best_lidx >= 0) {
                    const CellLaneMeta *bm = &lmeta[best_lidx];
                    closest_lane_entity_idx = bm->e_idx;
                    closest_lane_geometry_idx = bm->g_idx;
                    best_lane_h = bm->lane_h;
                    best_lane_align_h = bm->lane_align_h;
                    have_precomp_lane_h = 1;
                }
            } else {
                // Exact fallback when a ROAD_EDGE AABB overlaps car or total_seen > max_seen:
                // preserves exact offroad early-break and 750-segment cap semantics.
                if (!have_corners) {
                    car_min_x = INFINITY; car_max_x = -INFINITY;
                    car_min_y = INFINITY; car_max_y = -INFINITY;
                    for (int i = 0; i < 4; i++) {
                        float cx = ax + (offsets[i][0] * half_length * cos_heading - offsets[i][1] * half_width * sin_heading);
                        float cy = ay + (offsets[i][0] * half_length * sin_heading + offsets[i][1] * half_width * cos_heading);
                        corners[i][0] = cx;
                        corners[i][1] = cy;
                        if (cx < car_min_x) car_min_x = cx;
                        if (cx > car_max_x) car_max_x = cx;
                        if (cy < car_min_y) car_min_y = cy;
                        if (cy > car_max_y) car_max_y = cy;
                    }
                }
                const CellGeomSeg *geom_pool = asset->cell_geom_segs;
                const int *geom_off = asset->cell_geom_offset;
                for (int off = 0; off < 25 && seen < max_seen && collided != OFFROAD; off++) {
                    int nx = gridX + collision_offsets[off][0];
                    int ny = gridY + collision_offsets[off][1];
                    if ((unsigned)nx >= (unsigned)cols || (unsigned)ny >= (unsigned)rows) continue;
                    int neighborIndex = ny * cols + nx;
                    int s0 = geom_off[neighborIndex];
                    int s1 = geom_off[neighborIndex + 1];
                    int count = s1 - s0;
                    const CellGeomSeg *seg = geom_pool + s0;
                    for (int j = 0; j < count && seen < max_seen; j++, seen++, seg++) {
                        int e_idx = seg->e_idx;
                        if (e_idx == -1 || e_idx == agent_idx)
                            continue;
                        int etype = seg->etype;
                        if (etype == ROAD_EDGE) {
                            float sx = seg->sx, sy = seg->sy, ex = seg->ex, ey = seg->ey;
                            if (fmaxf(sx, ex) < car_min_x || fminf(sx, ex) > car_max_x ||
                                fmaxf(sy, ey) < car_min_y || fminf(sy, ey) > car_max_y)
                                continue;
                            float start[2] = {sx, sy};
                            float end[2] = {ex, ey};
                            for (int k = 0; k < 4; k++) {
                                int next = (k + 1) & 3;
                                if (check_line_intersection(corners[k], corners[next], start, end)) {
                                    collided = OFFROAD;
                                    break;
                                }
                            }
                            if (collided == OFFROAD)
                                break;
                        } else if (etype == ROAD_LANE) {
                            float sx = seg->sx, sy = seg->sy, ex = seg->ex, ey = seg->ey;
                            float d_sq = point_to_segment_dist_sq_2d(ax, ay, sx, sy, ex, ey);
                            if (d_sq < min_dist_sq) {
                                float lx = ex - sx;
                                float ly = ey - sy;
                                float cross = (ax - sx) * ly - (ay - sy) * lx;
                                min_dist_sq = d_sq;
                                best_cross_nonneg = (cross >= 0.0f);
                                closest_lane_entity_idx = e_idx;
                                closest_lane_geometry_idx = seg->g_idx;
                            }
                        }
                    }
                }
            }
        } else {
            float corners[4][2];
            float car_min_x = INFINITY, car_max_x = -INFINITY;
            float car_min_y = INFINITY, car_max_y = -INFINITY;
            for (int i = 0; i < 4; i++) {
                float cx = ax + (offsets[i][0] * half_length * cos_heading - offsets[i][1] * half_width * sin_heading);
                float cy = ay + (offsets[i][0] * half_length * sin_heading + offsets[i][1] * half_width * cos_heading);
                corners[i][0] = cx;
                corners[i][1] = cy;
                if (cx < car_min_x) car_min_x = cx;
                if (cx > car_max_x) car_max_x = cx;
                if (cy < car_min_y) car_min_y = cy;
                if (cy > car_max_y) car_max_y = cy;
            }
            Entity *entities = env->entities;
            for (int off = 0; off < 25 && seen < max_seen && collided != OFFROAD; off++) {
                int nx = gridX + collision_offsets[off][0];
                int ny = gridY + collision_offsets[off][1];
                if ((unsigned)nx >= (unsigned)cols || (unsigned)ny >= (unsigned)rows)
                    continue;
                int neighborIndex = ny * cols + nx;
                int count = gm->cell_entities_count[neighborIndex];
                const GridMapEntity *cell = gm->cells[neighborIndex];
                for (int j = 0; j < count && seen < max_seen; j++, seen++) {
                    int e_idx = cell[j].entity_idx;
                    if (e_idx == -1 || e_idx == agent_idx)
                        continue;
                    Entity *entity = &entities[e_idx];
                    int etype = entity->type;

                    if (etype == ROAD_EDGE) {
                        int g_idx = cell[j].geometry_idx;
                        float sx = entity->traj_x[g_idx];
                        float sy = entity->traj_y[g_idx];
                        float ex = entity->traj_x[g_idx + 1];
                        float ey = entity->traj_y[g_idx + 1];
                        if (fmaxf(sx, ex) < car_min_x || fminf(sx, ex) > car_max_x ||
                            fmaxf(sy, ey) < car_min_y || fminf(sy, ey) > car_max_y)
                            continue;
                        float start[2] = {sx, sy};
                        float end[2] = {ex, ey};
                        for (int k = 0; k < 4; k++) {
                            int next = (k + 1) & 3;
                            if (check_line_intersection(corners[k], corners[next], start, end)) {
                                collided = OFFROAD;
                                break;
                            }
                        }
                        if (collided == OFFROAD)
                            break;
                    } else if (etype == ROAD_LANE) {
                        int g_idx = cell[j].geometry_idx;
                        float sx = entity->traj_x[g_idx];
                        float sy = entity->traj_y[g_idx];
                        float ex = entity->traj_x[g_idx + 1];
                        float ey = entity->traj_y[g_idx + 1];

                        float d_sq = point_to_segment_dist_sq_2d(ax, ay, sx, sy, ex, ey);
                        if (d_sq < min_dist_sq) {
                            float lx = ex - sx;
                            float ly = ey - sy;
                            float cross = (ax - sx) * ly - (ay - sy) * lx;
                            min_dist_sq = d_sq;
                            best_cross_nonneg = (cross >= 0.0f);
                            closest_lane_entity_idx = e_idx;
                            closest_lane_geometry_idx = g_idx;
                        }
                    }
                }
            }
        }
    }

    float min_distance = (closest_lane_entity_idx != -1) ? sqrtf(min_dist_sq) : (float)INT16_MAX;
    float best_signed_lateral = (closest_lane_entity_idx != -1) ? (best_cross_nonneg ? min_distance : -min_distance) : 0.0f;

    // check if aligned with closest lane and set current lane
    // 4.0m threshold: agents more than 4 meters from any lane are considered off-road
    if (min_distance > 4.0f || closest_lane_entity_idx == -1) {
        agent->metrics_array[LANE_ALIGNED_IDX] = 0.0f;
        agent->current_lane_idx = -1;
        agent->lane_heading_diff = M_PI;  // max misalignment
        agent->lane_lateral_dist = (min_distance < (float)INT16_MAX) ? min_distance : 10.0f;
    } else {
        agent->current_lane_idx = closest_lane_entity_idx;
        if (have_precomp_lane_h) {
            float heading_diff = fabsf(agent->heading - best_lane_align_h);
            if (heading_diff > M_PI)
                heading_diff = 2.0f * M_PI - heading_diff;
            agent->metrics_array[LANE_ALIGNED_IDX] = (heading_diff < (M_PI / 12.0f)) ? 1 : 0;

            float theta_f = agent->heading - best_lane_h;
            if (theta_f > M_PI) theta_f -= 2.0f * M_PI;
            if (theta_f < -M_PI) theta_f += 2.0f * M_PI;
            agent->lane_heading_diff = theta_f;
            agent->lane_lateral_dist = best_signed_lateral;
        } else {
            int lane_aligned =
                check_lane_aligned(agent, &env->entities[closest_lane_entity_idx], closest_lane_geometry_idx);
            agent->metrics_array[LANE_ALIGNED_IDX] = lane_aligned;

            // Compute theta_f: heading difference to lane segment
            Entity *lane = &env->entities[closest_lane_entity_idx];
            int g = closest_lane_geometry_idx;
            if (g >= lane->array_size - 1) g = lane->array_size - 2;
            if (g < 0) g = 0;
            float lx = lane->traj_x[g + 1] - lane->traj_x[g];
            float ly = lane->traj_y[g + 1] - lane->traj_y[g];
            float lane_h = atan2f(ly, lx);
            float theta_f = agent->heading - lane_h;
            if (theta_f > M_PI) theta_f -= 2.0f * M_PI;
            if (theta_f < -M_PI) theta_f += 2.0f * M_PI;
            agent->lane_heading_diff = theta_f;
            agent->lane_lateral_dist = best_signed_lateral;
        }
    }

    // Store lane distance in metrics_array for reward computation
    agent->metrics_array[LANE_DISTANCE_IDX] = (min_distance < (float)INT16_MAX) ? min_distance : 10.0f;

    // Store lane distance for CEM (if allocated)
    if (env->lane_distances) {
        env->lane_distances[env_idx] = agent->metrics_array[LANE_DISTANCE_IDX];
    }

    // Store lane alignment (|heading_diff| in [0, π]) for CEM (if allocated)
    if (env->lane_alignments) {
        env->lane_alignments[env_idx] = fabsf(agent->lane_heading_diff);
    }

    // Check for vehicle collisions
    int car_collided_with_index = (coll_soa != NULL)
        ? collision_check_soa(coll_soa, env, agent_idx)
        : collision_check(env, agent_idx);
    if (car_collided_with_index != -1)
        collided = VEHICLE_COLLISION;

    agent->collision_state = collided;
    agent->collided_with_index = -1;

    if (collided == VEHICLE_COLLISION && car_collided_with_index != -1) {
        Entity *other_ent = &env->entities[car_collided_with_index];
        agent->collided_with_index = car_collided_with_index;
        agent->collision_x = agent->x;
        agent->collision_y = agent->y;
        agent->collision_other_x = other_ent->x;
        agent->collision_other_y = other_ent->y;
    }

    if (collided == VEHICLE_COLLISION) {
        if (env->collision_behavior == STOP_AGENT && !agent->stopped) {
            // printf("Agent %d collided with agent %d\n", agent_idx, car_collided_with_index);
            agent->stopped = 1;
            // env->terminals[env_idx] = 1;
            // agent->vx = agent->vy = 0.0f;
        } else if (env->collision_behavior == REMOVE_AGENT && !agent->removed) {
            // printf("Agent %d collided with agent %d and is being removed\n", agent_idx, car_collided_with_index);
            // Entity *agent_collided = &env->entities[car_collided_with_index];
            agent->removed = 1;
            // env->terminals[env_idx] = 1;
            // agent_collided->removed = 1; -> should get removed/collided information itself later!
            // agent->x = agent->y = -10000.0f;
            // agent_collided->x = agent_collided->y = -10000.0f;
        } else if (env->collision_behavior > REMOVE_AGENT) {
            printf("Unknown setting for collision_behavior!");
        }
    }
    if (collided == OFFROAD) {
        agent->metrics_array[OFFROAD_IDX] = 1.0f;
        if (env->offroad_behavior == STOP_AGENT && !agent->stopped) {
            // printf("Agent %d went offroad\n", agent_idx);
            agent->stopped = 1;
            // env->terminals[env_idx] = 1;
            // agent->vx = agent->vy = 0.0f;
        } else if (env->offroad_behavior == REMOVE_AGENT && !agent->removed) {
            // printf("Agent %d went offroad and is being removed\n", agent_idx);
            agent->removed = 1;
            // env->terminals[env_idx] = 1;
            // agent->x = agent->y = -10000.0f;
        } else if (env->offroad_behavior > REMOVE_AGENT) {
            printf("Unknown setting for offroad_behavior!");
        }
    }

    return;
}

void compute_agent_metrics(Drive *env, int agent_idx, int env_idx) {
    compute_agent_metrics_ex(env, agent_idx, env_idx, NULL);
}

bool should_control_agent(Drive *env, int agent_idx, bool skip_capacity_check) {

    // Check if we have room for more agents or are already at capacity
    if (!skip_capacity_check && env->active_agent_count >= env->num_agents) {
        return false;
    }
    // Respect max_controlled_agents limit (e.g., 1 for ego-only PPO training)
    if (!skip_capacity_check && env->max_controlled_agents > 0 && env->active_agent_count >= env->max_controlled_agents) {
        return false;
    }

    Entity *entity = &env->entities[agent_idx];

    // Shrink bounding box for collision detection
    if (env->collision_shrink > 0.0f && env->collision_shrink < 1.0f) {
        entity->width *= env->collision_shrink;
        entity->length *= env->collision_shrink;
    }

    if (env->control_mode == CONTROL_SDC_ONLY) {
        return agent_idx == env->sdc_track_index;
    }

    bool is_vehicle = (entity->type == VEHICLE);
    bool is_ped_or_bike = (entity->type == PEDESTRIAN || entity->type == CYCLIST);
    bool type_is_valid = false;

    switch (env->control_mode) {
    case CONTROL_WOSAC:
    case CONTROL_EVALUATION:
        // Valid types only, ignore expert flag and goal distance
        return is_vehicle;

    case CONTROL_VEHICLES:
        type_is_valid = is_vehicle;
        break;

    default:
        type_is_valid = is_vehicle;
        break;
    }

    // Filter invalid types (experts are now controllable too)
    if (!type_is_valid) {
        return false;
    }

    // Check distance to goal in agent's local frame
    float cos_heading = cosf(entity->traj_heading[0]);
    float sin_heading = sinf(entity->traj_heading[0]);
    float goal_dx = entity->goal_position_x - entity->traj_x[0];
    float goal_dy = entity->goal_position_y - entity->traj_y[0];

    // Transform to agent's local frame
    float local_goal_x = goal_dx * cos_heading + goal_dy * sin_heading;
    float local_goal_y = -goal_dx * sin_heading + goal_dy * cos_heading;
    float distance_to_goal = relative_distance_2d(0, 0, local_goal_x, local_goal_y);

    return distance_to_goal >= MIN_DISTANCE_TO_GOAL;
}

void set_active_agents(Drive *env) {

    // Initialize
    env->active_agent_count = 0;        // Policy-controlled agents
    env->static_agent_count = 0;        // Non-moving background agents
    env->expert_static_agent_count = 0; // Expert replay agents (non-controlled)
    env->num_actors = 0;                // Total agents created

    int active_agent_indices[MAX_AGENTS];
    int static_agent_indices[MAX_AGENTS];
    int expert_static_agent_indices[MAX_AGENTS];

    // Traffic mix counters
    int ppo_count = 0, idm_count = 0, expert_count = 0;
    bool has_traffic_mix = (env->traffic_mix_idm > 0.0f || env->traffic_mix_expert > 0.0f);

    if (env->num_agents == 0) {
        env->num_agents = MAX_AGENTS;
    }

    // Mark all entities as having no agent slot (inactive)
    for (int i = 0; i < env->num_objects; i++) {
        env->entities[i].active_agent = -1;
    }

    // Iterate through entities to find agents to create and/or control
    for (int i = 0; i < env->num_objects && env->num_actors < MAX_AGENTS; i++) {

        Entity *entity = &env->entities[i];

        // Skip if not valid at initialization
        if (entity->traj_valid[env->init_steps] != 1) {
            continue;
        }

        // Determine if entity should be created
        bool should_create = false;
        if (env->init_mode == INIT_ALL_VALID) {
            should_create = true; // All valid entities
        } else if (env->control_mode == CONTROL_VEHICLES) {
            should_create = (entity->type >= VEHICLE && entity->type <= CYCLIST);
        } else { // Control all agents
            should_create = (entity->type >= VEHICLE && entity->type <= CYCLIST);
        }

        if (!should_create) {
            continue;
        }

        // Determine if this agent should be policy-controlled.
        // When traffic mix is active, skip the capacity check so all eligible
        // vehicles enter the sampling block. PPO count is capped there instead.
        bool is_controlled = should_control_agent(env, i, has_traffic_mix);

        if (has_traffic_mix && is_controlled) {
            // Deficit-based interleaving: assign agent to the type with the
            // largest deficit relative to its target fraction, guaranteeing
            // an even mix on every map regardless of agent count.
            int total = ppo_count + idm_count + expert_count + 1;
            float deficit_ppo    = env->traffic_mix_ppo    * total - (float)ppo_count;
            float deficit_idm    = env->traffic_mix_idm    * total - (float)idm_count;
            float deficit_expert = env->traffic_mix_expert * total - (float)expert_count;

            if ((ppo_count == 0 || (deficit_ppo >= deficit_idm && deficit_ppo >= deficit_expert))
                    && ppo_count < env->num_agents) {
                // → PPO (cap at num_agents to not overflow observation buffer)
                ppo_count++;
            } else if (deficit_idm >= deficit_expert) {
                // → IDM
                is_controlled = false;
                entity->movement_mode = MOVEMENT_IDM;
                if (env->idm_random_velocity) {
                    float grid[] = {10.0f, 15.0f, 20.0f, 30.0f};
                    entity->idm_target_velocity = grid[((unsigned int)(entity->id * 7 + entity->scenario_id * 13)) % 4];
                } else {
                    entity->idm_target_velocity = env->idm_default_velocity;
                }
                idm_count++;
            } else {
                // → Expert replay
                is_controlled = false;
                entity->movement_mode = MOVEMENT_EXPERT;
                expert_count++;
            }
        }

        if (is_controlled) {
            env->num_actors++;
            active_agent_indices[env->active_agent_count] = i;
            env->active_agent_count++;
            entity->active_agent = 1;
        } else if (env->control_mode == CONTROL_EVALUATION) {
            // Evaluation: VRUs follow expert trajectories, other non-controlled agents are ignored
            if (entity->type == PEDESTRIAN || entity->type == CYCLIST) {
                env->num_actors++;
                static_agent_indices[env->static_agent_count] = i;
                env->static_agent_count++;
                entity->active_agent = 0;
                expert_static_agent_indices[env->expert_static_agent_count] = i;
                env->expert_static_agent_count++;
                entity->mark_as_expert = 1;
            }
            continue;
        } else if (env->init_mode != INIT_ONLY_CONTROLLABLE_AGENTS) {
            // Non-controlled vehicles follow expert trajectories
            env->num_actors++;
            static_agent_indices[env->static_agent_count] = i;
            env->static_agent_count++;
            entity->active_agent = 0;
            expert_static_agent_indices[env->expert_static_agent_count] = i;
            env->expert_static_agent_count++;
            entity->mark_as_expert = 1;
        } else {
            continue;
        }
    }

    // Set up initial active agents
    env->active_agent_indices = (int *)malloc(env->active_agent_count * sizeof(int));
    env->static_agent_indices = (int *)malloc(env->static_agent_count * sizeof(int));
    env->expert_static_agent_indices = (int *)malloc(env->expert_static_agent_count * sizeof(int));
    for (int i = 0; i < env->active_agent_count; i++) {
        env->active_agent_indices[i] = active_agent_indices[i];
    };
    for (int i = 0; i < env->static_agent_count; i++) {
        env->static_agent_indices[i] = static_agent_indices[i];
    }
    for (int i = 0; i < env->expert_static_agent_count; i++) {
        env->expert_static_agent_indices[i] = expert_static_agent_indices[i];
    }

    return;
}

void remove_bad_trajectories(Drive *env) {

    if (env->control_mode != CONTROL_WOSAC) {
        return; // Leave all trajectories in WOSAC control mode
    }

    set_start_position(env);
    int collided_agents[env->active_agent_count];
    int collided_with_indices[env->active_agent_count];
    memset(collided_agents, 0, env->active_agent_count * sizeof(int));
    for (int i = 0; i < env->active_agent_count; ++i) {
        collided_with_indices[i] = -1;
    }
    // move experts through trajectories to check for collisions and remove as illegal agents
    for (int t = 0; t < env->episode_length; t++) {
        for (int i = 0; i < env->active_agent_count; i++) {
            int agent_idx = env->active_agent_indices[i];
            move_expert(env, env->actions, agent_idx);
        }
        for (int i = 0; i < env->expert_static_agent_count; i++) {
            int expert_idx = env->expert_static_agent_indices[i];
            if (env->entities[expert_idx].x == INVALID_POSITION)
                continue;
            move_expert(env, env->actions, expert_idx);
        }
        // check collisions
        for (int i = 0; i < env->active_agent_count; i++) {
            int agent_idx = env->active_agent_indices[i];
            env->entities[agent_idx].collision_state = 0;
            int collided_with_index = collision_check(env, agent_idx);
            if ((collided_with_index >= 0) && collided_agents[i] == 0) {
                collided_agents[i] = 1;
                collided_with_indices[i] = collided_with_index;
            }
        }
        env->timestep++;
    }

    for (int i = 0; i < env->active_agent_count; i++) {
        if (collided_with_indices[i] == -1)
            continue;
        for (int j = 0; j < env->static_agent_count; j++) {
            int static_agent_idx = env->static_agent_indices[j];
            if (static_agent_idx != collided_with_indices[i])
                continue;
            if (env->map_asset != NULL && !env->entities[static_agent_idx].owns_traj_xy) {
                int sz = env->entities[static_agent_idx].array_size;
                float *tx = (float *)malloc((size_t)sz * sizeof(float));
                float *ty = (float *)malloc((size_t)sz * sizeof(float));
                memcpy(tx, env->entities[static_agent_idx].traj_x, (size_t)sz * sizeof(float));
                memcpy(ty, env->entities[static_agent_idx].traj_y, (size_t)sz * sizeof(float));
                env->entities[static_agent_idx].traj_x = tx;
                env->entities[static_agent_idx].traj_y = ty;
                env->entities[static_agent_idx].owns_traj_xy = 1;
            }
            env->entities[static_agent_idx].traj_x[0] = INVALID_POSITION;
            env->entities[static_agent_idx].traj_y[0] = INVALID_POSITION;
        }
    }
    env->timestep = 0;
}

void init_goal_positions(Drive *env) {
    for (int x = 0; x < env->active_agent_count; x++) {
        int agent_idx = env->active_agent_indices[x];
        env->entities[agent_idx].init_goal_x = env->entities[agent_idx].goal_position_x;
        env->entities[agent_idx].init_goal_y = env->entities[agent_idx].goal_position_y;
    }
}

// ============================================================================
// Shared Ref-Counted MapAsset + In-Process LRU Cache (BehaviorBenchX algo_exact)
// ============================================================================

static void _free_grid_map(GridMap *gm) {
    if (!gm) return;
    int cell_count = gm->grid_cols * gm->grid_rows;
    if (gm->cells_pool) {
        free(gm->cells_pool);
    } else if (gm->cells) {
        for (int i = 0; i < cell_count; i++) free(gm->cells[i]);
    }
    free(gm->cells);
    free(gm->cell_entities_count);
    if (gm->neighbor_cache_pool) {
        free(gm->neighbor_cache_pool);
    } else if (gm->neighbor_cache_entities) {
        for (int i = 0; i < cell_count; i++) free(gm->neighbor_cache_entities[i]);
    }
    free(gm->neighbor_cache_entities);
    free(gm->neighbor_cache_count);
    free(gm);
}

static void _map_asset_destroy(MapAsset *asset) {
    if (!asset) return;
    free(asset->map_path);
    free(asset->tier0_slab);
    _free_grid_map(asset->grid_map);
    free(asset->neighbor_offsets);
    free(asset->grid_slab);
    free(asset->cell_meta25);
    LazyMeta25Slab *mslab = asset->meta25_slabs;
    while (mslab) {
        LazyMeta25Slab *next = mslab->next;
        free(mslab->data);
        free(mslab);
        mslab = next;
    }
    free(asset->obs_slab);
    LazySegSlab *slab = asset->lazy_slabs;
    while (slab) {
        LazySegSlab *next = slab->next;
        free(slab->data);
        free(slab);
        slab = next;
    }
    if (asset->lazy_mutex_init) {
        pthread_mutex_destroy(&asset->lazy_mutex);
    }
    free(asset);
}

static inline MapAsset *map_asset_retain(MapAsset *asset) {
    if (asset) {
        __atomic_add_fetch(&asset->refcount, 1, __ATOMIC_RELAXED);
    }
    return asset;
}

static inline void map_asset_release(MapAsset *asset) {
    if (asset && __atomic_sub_fetch(&asset->refcount, 1, __ATOMIC_ACQ_REL) == 0) {
        _map_asset_destroy(asset);
    }
}

static inline long _stat_mtime_nsec(const struct stat *st) {
#if defined(__APPLE__)
    return (long)st->st_mtimespec.tv_nsec;
#elif defined(__USE_XOPEN2K8) || (defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200809L) || defined(_GNU_SOURCE) || defined(_DEFAULT_SOURCE)
    return (long)st->st_mtim.tv_nsec;
#else
    (void)st;
    return 0L;
#endif
}

static inline long _stat_ctime_nsec(const struct stat *st) {
#if defined(__APPLE__)
    return (long)st->st_ctimespec.tv_nsec;
#elif defined(__USE_XOPEN2K8) || (defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200809L) || defined(_GNU_SOURCE) || defined(_DEFAULT_SOURCE)
    return (long)st->st_ctim.tv_nsec;
#else
    (void)st;
    return 0L;
#endif
}

static inline uint64_t _fnv1a_64(const unsigned char *data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int _hash_file_fnv1a(const char *filename, size_t expected_size, uint64_t *out_hash) {
    FILE *file = fopen(filename, "rb");
    if (!file) return 0;
    unsigned char buf[16384];
    uint64_t h = 14695981039346656037ULL;
    size_t total = 0;
    for (;;) {
        size_t got = fread(buf, 1, sizeof(buf), file);
        if (got == 0) break;
        total += got;
        for (size_t i = 0; i < got; i++) {
            h ^= (uint64_t)buf[i];
            h *= 1099511628211ULL;
        }
    }
    int err = ferror(file);
    fclose(file);
    if (err || total != expected_size) return 0;
    *out_hash = h;
    return 1;
}

static inline size_t _bbx_align64(size_t n) {
    return (n + 63u) & ~(size_t)63u;
}

static void map_asset_build_grid_locked(MapAsset *asset) {
    pthread_mutex_lock(&asset->lazy_mutex);
    if (__atomic_load_n(&asset->grid_ready, __ATOMIC_RELAXED)) {
        pthread_mutex_unlock(&asset->lazy_mutex);
        return;
    }

    Drive tmp;
    memset(&tmp, 0, sizeof(Drive));
    tmp.entities = asset->template_entities;
    tmp.num_objects = asset->num_objects;
    tmp.num_roads = asset->num_roads;
    tmp.num_entities = asset->num_entities;
    tmp.world_mean_x = asset->world_mean_x;
    tmp.world_mean_y = asset->world_mean_y;

    init_grid_map(&tmp);
    tmp.grid_map->vision_range = 21;
    if (tmp.map_corners) {
        free(tmp.map_corners);
    }

    GridMap *gm = tmp.grid_map;
    int cell_count = gm->grid_cols * gm->grid_rows;

    size_t total_cell_segs = 0;
    size_t total_edge_segs = 0;
    size_t total_lane_segs = 0;
    for (int c = 0; c < cell_count; c++) {
        int cnt = gm->cell_entities_count[c];
        total_cell_segs += (size_t)cnt;
        const GridMapEntity *ents = gm->cells[c];
        for (int k = 0; k < cnt; k++) {
            int eidx = ents[k].entity_idx;
            int gidx = ents[k].geometry_idx;
            if (eidx >= 0 && eidx < asset->num_entities) {
                Entity *ent = &asset->template_entities[eidx];
                if (gidx >= 0 && gidx + 1 < ent->array_size) {
                    if (ent->type == ROAD_EDGE) total_edge_segs++;
                    else if (ent->type == ROAD_LANE) total_lane_segs++;
                }
            }
        }
    }

    // Build O(1) entity_idx -> lane_seg_offset lookup (reuses Tier 0 atan2f lane_seg_h!)
    int *ent_lane_off = (int *)malloc((size_t)(asset->num_entities > 0 ? asset->num_entities : 1) * sizeof(int));
    if (!ent_lane_off) {
        _free_grid_map(gm);
        pthread_mutex_unlock(&asset->lazy_mutex);
        return;
    }
    for (int i = 0; i < asset->num_entities; i++) ent_lane_off[i] = -1;
    for (int li = 0; li < asset->num_lanes; li++) {
        ent_lane_off[asset->lane_ent_indices[li]] = asset->lane_seg_offset[li];
    }

    size_t sz_geom_off = _bbx_align64((size_t)(cell_count + 1) * sizeof(int));
    size_t sz_geom_segs = _bbx_align64((total_cell_segs > 0 ? total_cell_segs : 1) * sizeof(CellGeomSeg));
    size_t sz_bounds = _bbx_align64((size_t)(cell_count > 0 ? cell_count : 1) * sizeof(CellGeomBounds));
    size_t sz_edge = _bbx_align64((total_edge_segs > 0 ? total_edge_segs : 1) * sizeof(CellEdgeSeg));
    size_t sz_lane = _bbx_align64((total_lane_segs > 0 ? total_lane_segs : 1) * sizeof(CellLaneSeg));
    size_t sz_lmeta = _bbx_align64((total_lane_segs > 0 ? total_lane_segs : 1) * sizeof(CellLaneMeta));
    size_t total_grid_slab = sz_geom_off + sz_geom_segs + sz_bounds + sz_edge + sz_lane + sz_lmeta;

    unsigned char *gslab = (unsigned char *)malloc(total_grid_slab);
    CellMeta25 *meta25 = (CellMeta25 *)calloc((size_t)(cell_count > 0 ? cell_count : 1), sizeof(CellMeta25));
    if (!gslab || !meta25) {
        free(gslab);
        free(meta25);
        free(ent_lane_off);
        _free_grid_map(gm);
        pthread_mutex_unlock(&asset->lazy_mutex);
        return;
    }

    size_t off = 0;
    int *cell_geom_offset = (int *)(gslab + off); off += sz_geom_off;
    CellGeomSeg *cell_geom_segs = (CellGeomSeg *)(gslab + off); off += sz_geom_segs;
    CellGeomBounds *cell_bounds = (CellGeomBounds *)(gslab + off); off += sz_bounds;
    CellEdgeSeg *cell_edge_segs = (CellEdgeSeg *)(gslab + off); off += sz_edge;
    CellLaneSeg *cell_lane_segs = (CellLaneSeg *)(gslab + off); off += sz_lane;
    CellLaneMeta *cell_lane_meta = (CellLaneMeta *)(gslab + off);

    const float *lane_seg_h = asset->lane_seg_h;
    int gpos = 0;
    int epos = 0;
    int lpos = 0;
    for (int c = 0; c < cell_count; c++) {
        cell_geom_offset[c] = gpos;
        CellGeomBounds *cb = &cell_bounds[c];
        cb->edge_min_x = INFINITY; cb->edge_max_x = -INFINITY;
        cb->edge_min_y = INFINITY; cb->edge_max_y = -INFINITY;
        cb->lane_min_x = INFINITY; cb->lane_max_x = -INFINITY;
        cb->lane_min_y = INFINITY; cb->lane_max_y = -INFINITY;
        cb->edge_off = epos;
        cb->lane_off = lpos;
        int cnt = gm->cell_entities_count[c];
        cb->total_cnt = cnt;
        const GridMapEntity *ents = gm->cells[c];
        for (int k = 0; k < cnt; k++) {
            int eidx = ents[k].entity_idx;
            int gidx = ents[k].geometry_idx;
            CellGeomSeg *cg = &cell_geom_segs[gpos++];
            cg->e_idx = eidx;
            cg->g_idx = gidx;
            if (eidx >= 0 && eidx < asset->num_entities) {
                Entity *ent = &asset->template_entities[eidx];
                cg->etype = ent->type;
                if (gidx >= 0 && gidx + 1 < ent->array_size) {
                    float sx = ent->traj_x[gidx];
                    float sy = ent->traj_y[gidx];
                    float ex = ent->traj_x[gidx + 1];
                    float ey = ent->traj_y[gidx + 1];
                    cg->sx = sx;
                    cg->sy = sy;
                    cg->ex = ex;
                    cg->ey = ey;
                    if (ent->type == ROAD_EDGE) {
                        float minx = fminf(sx, ex), maxx = fmaxf(sx, ex);
                        float miny = fminf(sy, ey), maxy = fmaxf(sy, ey);
                        CellEdgeSeg *es = &cell_edge_segs[epos++];
                        es->sx = sx; es->sy = sy; es->ex = ex; es->ey = ey;
                        es->minx = minx; es->maxx = maxx; es->miny = miny; es->maxy = maxy;
                        es->e_idx = eidx;
                        if (minx < cb->edge_min_x) cb->edge_min_x = minx;
                        if (maxx > cb->edge_max_x) cb->edge_max_x = maxx;
                        if (miny < cb->edge_min_y) cb->edge_min_y = miny;
                        if (maxy > cb->edge_max_y) cb->edge_max_y = maxy;
                    } else if (ent->type == ROAD_LANE) {
                        float minx = fminf(sx, ex), maxx = fmaxf(sx, ex);
                        float miny = fminf(sy, ey), maxy = fmaxf(sy, ey);
                        CellLaneSeg *ls = &cell_lane_segs[lpos];
                        CellLaneMeta *lm = &cell_lane_meta[lpos];
                        lpos++;
                        ls->sx = sx; ls->sy = sy; ls->dx = ex - sx; ls->dy = ey - sy;
                        ls->minx = minx; ls->maxx = maxx; ls->miny = miny; ls->maxy = maxy;
                        int loff = ent_lane_off[eidx];
                        float h2 = (loff >= 0) ? lane_seg_h[loff + gidx] : atan2f(ey - sy, ex - sx);
                        float h1 = (gidx > 0 && loff >= 0) ? lane_seg_h[loff + gidx - 1]
                                   : ((gidx > 0) ? atan2f(ent->traj_y[gidx] - ent->traj_y[gidx - 1],
                                                          ent->traj_x[gidx] - ent->traj_x[gidx - 1])
                                                 : h2);
                        float ah = (h1 + h2) / 2.0f;
                        if (ah > M_PI) ah -= 2.0f * M_PI;
                        if (ah < -M_PI) ah += 2.0f * M_PI;
                        lm->lane_h = h2;
                        lm->lane_align_h = ah;
                        lm->e_idx = eidx;
                        lm->g_idx = gidx;
                        if (minx < cb->lane_min_x) cb->lane_min_x = minx;
                        if (maxx > cb->lane_max_x) cb->lane_max_x = maxx;
                        if (miny < cb->lane_min_y) cb->lane_min_y = miny;
                        if (maxy > cb->lane_max_y) cb->lane_max_y = maxy;
                    }
                } else {
                    cg->sx = cg->sy = cg->ex = cg->ey = 0.0f;
                    cg->etype = -1;
                }
            } else {
                cg->sx = cg->sy = cg->ex = cg->ey = 0.0f;
                cg->etype = -1;
            }
        }
        cb->edge_cnt = epos - cb->edge_off;
        cb->lane_cnt = lpos - cb->lane_off;
    }
    cell_geom_offset[cell_count] = gpos;
    free(ent_lane_off);

    asset->grid_map = gm;
    asset->grid_slab = gslab;
    asset->cell_geom_offset = cell_geom_offset;
    asset->cell_geom_segs = cell_geom_segs;
    asset->cell_bounds = cell_bounds;
    asset->cell_edge_segs = cell_edge_segs;
    asset->cell_lane_segs = cell_lane_segs;
    asset->cell_lane_meta = cell_lane_meta;
    asset->cell_meta25 = meta25;
    __atomic_store_n(&asset->grid_ready, 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&asset->lazy_mutex);
}

static void map_asset_build_obs_locked(MapAsset *asset) {
    pthread_mutex_lock(&asset->lazy_mutex);
    if (__atomic_load_n(&asset->obs_ready, __ATOMIC_RELAXED)) {
        pthread_mutex_unlock(&asset->lazy_mutex);
        return;
    }
    GridMap *gm = asset->grid_map;
    if (!gm) {
        pthread_mutex_unlock(&asset->lazy_mutex);
        return;
    }

    Drive tmp;
    memset(&tmp, 0, sizeof(Drive));
    tmp.grid_map = gm;
    init_neighbor_offsets(&tmp);
    int *neighbor_offsets = tmp.neighbor_offsets;

    int cell_count = gm->grid_cols * gm->grid_rows;
    int *ent_seg_base = (int *)malloc((size_t)(asset->num_entities + 1) * sizeof(int));
    if (!ent_seg_base || !neighbor_offsets) {
        free(ent_seg_base);
        free(neighbor_offsets);
        pthread_mutex_unlock(&asset->lazy_mutex);
        return;
    }
    int unique_segs = 0;
    for (int i = 0; i < asset->num_entities; i++) {
        ent_seg_base[i] = unique_segs;
        if (asset->template_entities[i].type > 3 && asset->template_entities[i].type < 7 &&
            asset->template_entities[i].array_size > 1) {
            unique_segs += asset->template_entities[i].array_size - 1;
        }
    }
    ent_seg_base[asset->num_entities] = unique_segs;

    size_t total_cell_segs = (size_t)asset->cell_geom_offset[cell_count];
    size_t sz_uniq = _bbx_align64((size_t)(unique_segs > 0 ? unique_segs : 1) * sizeof(PrecompRoadSeg));
    size_t sz_soff = _bbx_align64((size_t)(cell_count + 1) * sizeof(int));
    size_t sz_sids = _bbx_align64((total_cell_segs > 0 ? total_cell_segs : 1) * sizeof(int));
    size_t sz_lcnt = _bbx_align64((size_t)(cell_count > 0 ? cell_count : 1) * sizeof(int));
    size_t sz_lsoa = _bbx_align64((size_t)(cell_count > 0 ? cell_count : 1) * sizeof(float *));
    unsigned char *oslab = (unsigned char *)malloc(sz_uniq + sz_soff + sz_sids + sz_lcnt + sz_lsoa);
    if (!oslab) {
        free(ent_seg_base);
        free(neighbor_offsets);
        pthread_mutex_unlock(&asset->lazy_mutex);
        return;
    }

    size_t off = 0;
    PrecompRoadSeg *uniq_segs = (PrecompRoadSeg *)(oslab + off); off += sz_uniq;
    int *cell_seg_offset = (int *)(oslab + off); off += sz_soff;
    int *cell_seg_ids = (int *)(oslab + off); off += sz_sids;
    int *lazy_cell_count_p1 = (int *)(oslab + off); off += sz_lcnt;
    float **lazy_cell_soa = (float **)(oslab + off);
    memset(lazy_cell_count_p1, 0, (size_t)cell_count * sizeof(int));
    memset(lazy_cell_soa, 0, (size_t)cell_count * sizeof(float *));

    for (int i = 0; i < asset->num_entities; i++) {
        Entity *ent = &asset->template_entities[i];
        if (!(ent->type > 3 && ent->type < 7) || ent->array_size <= 1) continue;
        int base = ent_seg_base[i];
        float type_m4 = ent->type - 4.0f;
        for (int g = 0; g < ent->array_size - 1; g++) {
            float start_x = ent->traj_x[g];
            float start_y = ent->traj_y[g];
            float end_x = ent->traj_x[g + 1];
            float end_y = ent->traj_y[g + 1];
            float mid_x = (start_x + end_x) / 2.0f;
            float mid_y = (start_y + end_y) / 2.0f;
            float dx = end_x - mid_x;
            float dy = end_y - mid_y;
            float hypot_val = sqrtf(dx * dx + dy * dy);
            float dx_norm = dx;
            float dy_norm = dy;
            if (hypot_val > 0.0f) {
                dx_norm /= hypot_val;
                dy_norm /= hypot_val;
            }
            PrecompRoadSeg *seg = &uniq_segs[base + g];
            seg->mid_x = mid_x;
            seg->mid_y = mid_y;
            seg->len_norm = hypot_val / MAX_ROAD_SEGMENT_LENGTH;
            seg->dx_norm = dx_norm;
            seg->dy_norm = dy_norm;
            seg->type_minus_4 = type_m4;
        }
    }

    int spos = 0;
    for (int c = 0; c < cell_count; c++) {
        cell_seg_offset[c] = spos;
        int cnt = gm->cell_entities_count[c];
        const GridMapEntity *ents = gm->cells[c];
        for (int k = 0; k < cnt; k++) {
            int eidx = ents[k].entity_idx;
            int gidx = ents[k].geometry_idx;
            if (eidx >= 0 && eidx < asset->num_entities) {
                Entity *ent = &asset->template_entities[eidx];
                if (gidx >= 0 && gidx + 1 < ent->array_size) {
                    cell_seg_ids[spos++] = ent_seg_base[eidx] + gidx;
                }
            }
        }
    }
    cell_seg_offset[cell_count] = spos;
    free(ent_seg_base);

    asset->neighbor_offsets = neighbor_offsets;
    asset->obs_slab = oslab;
    asset->uniq_segs = uniq_segs;
    asset->num_uniq_segs = unique_segs;
    asset->cell_seg_offset = cell_seg_offset;
    asset->cell_seg_ids = cell_seg_ids;
    asset->lazy_cell_count_p1 = lazy_cell_count_p1;
    asset->lazy_cell_soa = lazy_cell_soa;
    __atomic_store_n(&asset->obs_ready, 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&asset->lazy_mutex);
}

static uint64_t g_map_asset_uid_seq = 0;

static MapAsset *_map_asset_build_ex(const char *filename, uint64_t *out_hash) {
    size_t raw_size = 0;
    unsigned char *raw = _slurp_file(filename, &raw_size);
    if (!raw) return NULL;
    if (out_hash) {
        *out_hash = _fnv1a_64(raw, raw_size);
    }
    const unsigned char *p = raw;
    const unsigned char *end = raw + raw_size;

    MapAsset *asset = (MapAsset *)calloc(1, sizeof(MapAsset));
    if (!asset) { free(raw); return NULL; }
    asset->refcount = 1;
    asset->asset_uid = __atomic_add_fetch(&g_map_asset_uid_seq, 1, __ATOMIC_RELAXED);
    asset->map_path = strdup(filename);
    if (!asset->map_path) goto fail;

    if (!_read_buf(&p, end, &asset->sdc_track_index, sizeof(int))) goto fail;
    if (!_read_buf(&p, end, &asset->num_tracks_to_predict, sizeof(int))) goto fail;
    if (asset->num_tracks_to_predict < 0 ||
        (size_t)asset->num_tracks_to_predict > (size_t)(end - p) / sizeof(int)) {
        goto fail;
    }
    const unsigned char *tracks_src = p;
    p += (size_t)asset->num_tracks_to_predict * sizeof(int);

    if (!_read_buf(&p, end, &asset->num_objects, sizeof(int))) goto fail;
    if (!_read_buf(&p, end, &asset->num_roads, sizeof(int))) goto fail;
    if (asset->num_objects < 0 || asset->num_roads < 0 ||
        asset->num_objects > INT_MAX - asset->num_roads) {
        goto fail;
    }
    asset->num_entities = asset->num_objects + asset->num_roads;
    if (asset->num_entities <= 0) goto fail;
    {
        size_t min_entity_bytes = 6 * sizeof(int) + 6 * sizeof(float);
        if ((size_t)asset->num_entities > (size_t)(end - p) / min_entity_bytes) {
            goto fail;
        }
    }

    // Pass 1: validate framing and count arenas + lane tables for single-slab Tier 0 allocation
    const unsigned char *ent_start = p;
    size_t total_floats = 0;
    size_t total_ints = 0;
    int n_lanes = 0;
    int n_valid_lanes = 0;
    size_t n_valid_lane_segs = 0;
    for (int i = 0; i < asset->num_entities; i++) {
        int hdr[4] = {0, 0, 0, 0};
        if (!_read_buf(&p, end, hdr, sizeof(hdr))) goto fail;
        int etype = hdr[1];
        int sz = hdr[3];
        int is_obj = (etype == VEHICLE || etype == PEDESTRIAN || etype == CYCLIST);
        size_t fixed_tail = 6 * sizeof(float) + 2 * sizeof(int);
        size_t per_elem = is_obj ? (7 * sizeof(float) + sizeof(int)) : (3 * sizeof(float));
        size_t rem = (size_t)(end - p);
        if (sz < 0 || rem < fixed_tail || (size_t)sz > (rem - fixed_tail) / per_elem) {
            goto fail;
        }
        if (is_obj) {
            total_floats += (size_t)sz * 7;
            total_ints += (size_t)sz;
            size_t skip = (size_t)sz * (7 * sizeof(float) + sizeof(int)) + 6 * sizeof(float) + sizeof(int);
            p += skip;
        } else {
            total_floats += (size_t)sz * 3;
            size_t skip = (size_t)sz * (3 * sizeof(float)) + 6 * sizeof(float) + sizeof(int);
            p += skip;
            if (i >= asset->num_objects && etype == ROAD_LANE) {
                n_lanes++;
                if (sz >= 2) {
                    n_valid_lanes++;
                    n_valid_lane_segs += (size_t)(sz - 1);
                }
            }
        }
        int num_exit = 0;
        if (!_read_buf(&p, end, &num_exit, sizeof(int))) goto fail;
        if (num_exit < 0 || (size_t)num_exit > (size_t)(end - p) / sizeof(int)) {
            goto fail;
        }
        p += (size_t)num_exit * sizeof(int);
    }

    int ht_cap = 16;
    while (ht_cap < n_lanes * 2 + 8) ht_cap <<= 1;

    size_t sz_tracks = _bbx_align64((size_t)(asset->num_tracks_to_predict > 0 ? asset->num_tracks_to_predict : 0) * sizeof(int));
    size_t sz_ents = _bbx_align64((size_t)asset->num_entities * sizeof(Entity));
    size_t sz_floats = _bbx_align64((total_floats > 0 ? total_floats : 1) * sizeof(float));
    size_t sz_ints = _bbx_align64((total_ints > 0 ? total_ints : 1) * sizeof(int));
    size_t sz_htk = _bbx_align64((size_t)ht_cap * sizeof(int));
    size_t sz_htv = _bbx_align64((size_t)ht_cap * sizeof(int));
    size_t sz_le = _bbx_align64((size_t)(n_valid_lanes > 0 ? n_valid_lanes : 1) * sizeof(int));
    size_t sz_laabb = _bbx_align64((size_t)(n_valid_lanes > 0 ? n_valid_lanes : 1) * 4 * sizeof(float));
    size_t sz_lsoff = _bbx_align64((size_t)(n_valid_lanes + 1) * sizeof(int));
    size_t sz_lsh = _bbx_align64((n_valid_lane_segs > 0 ? n_valid_lane_segs : 1) * sizeof(float));
    size_t sz_lsxyh = _bbx_align64((size_t)(n_valid_lanes > 0 ? n_valid_lanes : 1) * 3 * sizeof(float));
    size_t total_t0 = sz_tracks + sz_ents + sz_floats + sz_ints + sz_htk + sz_htv + sz_le + sz_laabb + sz_lsoff + sz_lsh + sz_lsxyh;

    unsigned char *t0 = (unsigned char *)malloc(total_t0);
    if (!t0) goto fail;
    asset->tier0_slab = t0;

    size_t off = 0;
    if (asset->num_tracks_to_predict > 0) {
        asset->tracks_to_predict_indices = (int *)(t0 + off);
        memcpy(asset->tracks_to_predict_indices, tracks_src, (size_t)asset->num_tracks_to_predict * sizeof(int));
        off += sz_tracks;
    }
    asset->template_entities = (Entity *)(t0 + off); off += sz_ents;
    memset(asset->template_entities, 0, (size_t)asset->num_entities * sizeof(Entity));
    asset->float_arena = (float *)(t0 + off); off += sz_floats;
    asset->int_arena = (int *)(t0 + off); off += sz_ints;
    asset->lane_ht_mask = ht_cap - 1;
    asset->lane_ht_keys = (int *)(t0 + off); off += sz_htk;
    asset->lane_ht_vals = (int *)(t0 + off); off += sz_htv;
    asset->num_lanes = n_valid_lanes;
    asset->all_lanes_ge2 = (n_lanes == n_valid_lanes) ? 1 : 0;
    asset->lane_ent_indices = (int *)(t0 + off); off += sz_le;
    asset->lane_aabb = (float *)(t0 + off); off += sz_laabb;
    asset->lane_seg_offset = (int *)(t0 + off); off += sz_lsoff;
    asset->lane_seg_h = (float *)(t0 + off); off += sz_lsh;
    asset->lane_start_xyh = (float *)(t0 + off);

    p = ent_start;
    float *fp = asset->float_arena;
    int *ip = asset->int_arena;
    for (int i = 0; i < asset->num_entities; i++) {
        Entity *e = &asset->template_entities[i];
        if (!_read_buf(&p, end, &e->scenario_id, sizeof(int))) goto fail;
        if (!_read_buf(&p, end, &e->type, sizeof(int))) goto fail;
        if (!_read_buf(&p, end, &e->id, sizeof(int))) goto fail;
        if (!_read_buf(&p, end, &e->array_size, sizeof(int))) goto fail;
        int sz = e->array_size;
        int is_obj = (e->type == VEHICLE || e->type == PEDESTRIAN || e->type == CYCLIST);

        e->traj_x = fp; fp += sz;
        e->traj_y = fp; fp += sz;
        e->traj_z = fp; fp += sz;
        if (sz > 0) {
            if (!_read_buf(&p, end, e->traj_x, (size_t)sz * sizeof(float))) goto fail;
            if (!_read_buf(&p, end, e->traj_y, (size_t)sz * sizeof(float))) goto fail;
            if (!_read_buf(&p, end, e->traj_z, (size_t)sz * sizeof(float))) goto fail;
        }

        if (is_obj) {
            e->traj_vx = fp; fp += sz;
            e->traj_vy = fp; fp += sz;
            e->traj_vz = fp; fp += sz;
            e->traj_heading = fp; fp += sz;
            e->traj_valid = ip; ip += sz;
            if (sz > 0) {
                if (!_read_buf(&p, end, e->traj_vx, (size_t)sz * sizeof(float))) goto fail;
                if (!_read_buf(&p, end, e->traj_vy, (size_t)sz * sizeof(float))) goto fail;
                if (!_read_buf(&p, end, e->traj_vz, (size_t)sz * sizeof(float))) goto fail;
                if (!_read_buf(&p, end, e->traj_heading, (size_t)sz * sizeof(float))) goto fail;
                if (!_read_buf(&p, end, e->traj_valid, (size_t)sz * sizeof(int))) goto fail;
            }
        }

        if (!_read_buf(&p, end, &e->width, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &e->length, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &e->height, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &e->goal_position_x, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &e->goal_position_y, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &e->goal_position_z, sizeof(float))) goto fail;
        if (!_read_buf(&p, end, &e->mark_as_expert, sizeof(int))) goto fail;

        int num_exit = 0;
        if (!_read_buf(&p, end, &num_exit, sizeof(int))) goto fail;
        if (num_exit < 0 || (size_t)num_exit > (size_t)(end - p) / sizeof(int)) {
            goto fail;
        }
        e->exit_lane_count = (num_exit > MAX_EXIT_LANES) ? MAX_EXIT_LANES : num_exit;
        if (e->exit_lane_count > 0) {
            if (!_read_buf(&p, end, e->exit_lanes, (size_t)e->exit_lane_count * sizeof(int))) goto fail;
        }
        if (num_exit > e->exit_lane_count) {
            size_t eskip = (size_t)(num_exit - e->exit_lane_count) * sizeof(int);
            if ((size_t)(end - p) < eskip) goto fail;
            p += eskip;
        }

        e->movement_mode = MOVEMENT_DYNAMICS;
        if (e->traj_valid != NULL) {
            for (int t = 0; t < sz; t++) {
                if (e->traj_x[t] == INVALID_POSITION ||
                    e->traj_y[t] == INVALID_POSITION ||
                    e->traj_vx[t] == INVALID_POSITION ||
                    e->traj_vy[t] == INVALID_POSITION) {
                    e->traj_valid[t] = 0;
                }
            }
        }
        e->idm_target_velocity = 15.0f;
        e->idm_lateral_offset = 0.0f;
    }
    free(raw);
    raw = NULL;

    // Run set_means once on template; Tier 1 (GridMap + cell_*) and Tier 2 (obs uniq_segs + neighbor_offsets)
    // are built lazily on first access so WOSAC trajectories-only rollouts pay zero grid/obs build cost.
    Drive tmp;
    memset(&tmp, 0, sizeof(Drive));
    tmp.entities = asset->template_entities;
    tmp.num_objects = asset->num_objects;
    tmp.num_roads = asset->num_roads;
    tmp.num_entities = asset->num_entities;
    set_means(&tmp);
    asset->world_mean_x = tmp.world_mean_x;
    asset->world_mean_y = tmp.world_mean_y;

    // Compute map_corners bounding box (matches init_grid_map)
    float top_left_x = 0.0f, top_left_y = 0.0f, bottom_right_x = 0.0f, bottom_right_y = 0.0f;
    int first_valid_pt = 0;
    for (int i = 0; i < asset->num_entities; i++) {
        Entity *e = &asset->template_entities[i];
        if (e->type > 3 && e->type < 7) {
            for (int j = 0; j < e->array_size; j++) {
                float px = e->traj_x[j], py = e->traj_y[j];
                if (px == INVALID_POSITION || py == INVALID_POSITION) continue;
                if (!first_valid_pt) {
                    top_left_x = bottom_right_x = px;
                    top_left_y = bottom_right_y = py;
                    first_valid_pt = 1;
                } else {
                    if (px < top_left_x) top_left_x = px;
                    if (px > bottom_right_x) bottom_right_x = px;
                    if (py > top_left_y) top_left_y = py;
                    if (py < bottom_right_y) bottom_right_y = py;
                }
            }
        }
    }
    asset->map_corners[0] = top_left_x;
    asset->map_corners[1] = top_left_y;
    asset->map_corners[2] = bottom_right_x;
    asset->map_corners[3] = bottom_right_y;

    pthread_mutex_init(&asset->lazy_mutex, NULL);
    asset->lazy_mutex_init = 1;

    // Build O(1) lane ID -> entity_idx open-addressing hash table (first-match order)
    // and compact per-lane AABB + precomputed segment heading tables for fast build_route_for_agent.
    for (int i = 0; i < ht_cap; i++) asset->lane_ht_vals[i] = -1;
    int l_idx = 0;
    int l_seg_pos = 0;
    for (int i = asset->num_objects; i < asset->num_entities; i++) {
        Entity *le = &asset->template_entities[i];
        if (le->type != ROAD_LANE) continue;
        int key = le->id;
        unsigned int h = ((unsigned int)key * 2654435761u) & (unsigned int)asset->lane_ht_mask;
        while (asset->lane_ht_vals[h] != -1) {
            if (asset->lane_ht_keys[h] == key) break; // keep first match
            h = (h + 1u) & (unsigned int)asset->lane_ht_mask;
        }
        if (asset->lane_ht_vals[h] == -1) {
            asset->lane_ht_keys[h] = key;
            asset->lane_ht_vals[h] = i;
        }
        if (le->array_size >= 2) {
            asset->lane_ent_indices[l_idx] = i;
            asset->lane_seg_offset[l_idx] = l_seg_pos;
            int nseg = le->array_size - 1;
            for (int seg_i = 0; seg_i < nseg; seg_i++) {
                asset->lane_seg_h[l_seg_pos + seg_i] = atan2f(
                    le->traj_y[seg_i + 1] - le->traj_y[seg_i],
                    le->traj_x[seg_i + 1] - le->traj_x[seg_i]);
            }
            float *sxyh = &asset->lane_start_xyh[l_idx * 3];
            sxyh[0] = le->traj_x[0];
            sxyh[1] = le->traj_y[0];
            sxyh[2] = asset->lane_seg_h[l_seg_pos];
            l_seg_pos += nseg;

            float minx = le->traj_x[0], maxx = le->traj_x[0];
            float miny = le->traj_y[0], maxy = le->traj_y[0];
            for (int pt_i = 1; pt_i < le->array_size; pt_i++) {
                float px = le->traj_x[pt_i], py = le->traj_y[pt_i];
                if (px < minx) minx = px;
                if (px > maxx) maxx = px;
                if (py < miny) miny = py;
                if (py > maxy) maxy = py;
            }
            float *bb = &asset->lane_aabb[l_idx * 4];
            bb[0] = minx; bb[1] = maxx; bb[2] = miny; bb[3] = maxy;
            l_idx++;
        }
    }
    asset->lane_seg_offset[l_idx] = l_seg_pos;

    return asset;

fail:
    free(raw);
    _map_asset_destroy(asset);
    return NULL;
}

static MapAsset *_map_asset_build(const char *filename) {
    return _map_asset_build_ex(filename, NULL);
}

#define MAP_CACHE_SHARDS 32
#define MAP_CACHE_SHARD_SIZE 64
#define MAP_CACHE_SHARD_BUCKETS 128
typedef struct MapCacheSlot {
    char *path;
    uint64_t path_hash;
    dev_t dev;
    ino_t ino;
    off_t fsize;
    time_t mtime;
    long mtime_nsec;
    time_t ctime;
    long ctime_nsec;
    uint64_t content_hash;
    int racy_mtime;
    uint64_t lru_tick;
    MapAsset *asset;
    int hash_next;
} MapCacheSlot;

typedef struct MapCacheShard {
    pthread_mutex_t mutex;
    MapCacheSlot slots[MAP_CACHE_SHARD_SIZE];
    int head[MAP_CACHE_SHARD_BUCKETS];
    int inited;
    int used;
    uint64_t clock;
} MapCacheShard;

static MapCacheShard g_map_cache_shards[MAP_CACHE_SHARDS];
static pthread_once_t g_map_cache_once = PTHREAD_ONCE_INIT;

static void _map_cache_atfork_prepare(void) {
    for (int s = 0; s < MAP_CACHE_SHARDS; s++) {
        if (g_map_cache_shards[s].inited) pthread_mutex_lock(&g_map_cache_shards[s].mutex);
    }
}

static void _map_cache_atfork_parent(void) {
    for (int s = MAP_CACHE_SHARDS - 1; s >= 0; s--) {
        if (g_map_cache_shards[s].inited) pthread_mutex_unlock(&g_map_cache_shards[s].mutex);
    }
}

static void _map_cache_atfork_child(void) {
    for (int s = 0; s < MAP_CACHE_SHARDS; s++) {
        if (g_map_cache_shards[s].inited) pthread_mutex_init(&g_map_cache_shards[s].mutex, NULL);
    }
}

static void _map_cache_init_all(void) {
    for (int s = 0; s < MAP_CACHE_SHARDS; s++) {
        pthread_mutex_init(&g_map_cache_shards[s].mutex, NULL);
        for (int b = 0; b < MAP_CACHE_SHARD_BUCKETS; b++) g_map_cache_shards[s].head[b] = -1;
        for (int i = 0; i < MAP_CACHE_SHARD_SIZE; i++) g_map_cache_shards[s].slots[i].hash_next = -1;
        g_map_cache_shards[s].inited = 1;
        g_map_cache_shards[s].used = 0;
        g_map_cache_shards[s].clock = 0;
    }
    pthread_atfork(_map_cache_atfork_prepare, _map_cache_atfork_parent, _map_cache_atfork_child);
}

static inline void _map_cache_unlink_locked(MapCacheShard *sh, int slot) {
    uint32_t b = (uint32_t)(sh->slots[slot].path_hash & (MAP_CACHE_SHARD_BUCKETS - 1));
    int *pp = &sh->head[b];
    while (*pp != -1) {
        if (*pp == slot) {
            *pp = sh->slots[slot].hash_next;
            sh->slots[slot].hash_next = -1;
            return;
        }
        pp = &sh->slots[*pp].hash_next;
    }
}

static inline void _map_cache_link_locked(MapCacheShard *sh, int slot) {
    uint32_t b = (uint32_t)(sh->slots[slot].path_hash & (MAP_CACHE_SHARD_BUCKETS - 1));
    sh->slots[slot].hash_next = sh->head[b];
    sh->head[b] = slot;
}

static MapAsset *map_asset_get_or_load(const char *filename) {
    if (!filename) return NULL;
    struct stat st;
    if (stat(filename, &st) != 0) return NULL;
    long mtime_nsec = _stat_mtime_nsec(&st);
    long ctime_nsec = _stat_ctime_nsec(&st);
    uint64_t p_hash = _fnv1a_64((const unsigned char *)filename, strlen(filename));
    uint32_t shard_idx = (uint32_t)((p_hash >> 16) & (MAP_CACHE_SHARDS - 1));
    uint32_t bucket = (uint32_t)(p_hash & (MAP_CACHE_SHARD_BUCKETS - 1));

    pthread_once(&g_map_cache_once, _map_cache_init_all);
    MapCacheShard *sh = &g_map_cache_shards[shard_idx];

    int racy_cand = -1;
    uint64_t racy_hash = 0;

    pthread_mutex_lock(&sh->mutex);
    for (int i = sh->head[bucket]; i != -1; i = sh->slots[i].hash_next) {
        if (sh->slots[i].asset &&
            sh->slots[i].path_hash == p_hash &&
            sh->slots[i].dev == st.st_dev &&
            sh->slots[i].ino == st.st_ino &&
            sh->slots[i].fsize == st.st_size &&
            sh->slots[i].mtime == st.st_mtime &&
            sh->slots[i].mtime_nsec == mtime_nsec &&
            sh->slots[i].ctime == st.st_ctime &&
            sh->slots[i].ctime_nsec == ctime_nsec &&
            strcmp(sh->slots[i].path, filename) == 0) {
            if (!sh->slots[i].racy_mtime) {
                sh->slots[i].lru_tick = ++sh->clock;
                MapAsset *hit = map_asset_retain(sh->slots[i].asset);
                pthread_mutex_unlock(&sh->mutex);
                return hit;
            }
            racy_cand = i;
            racy_hash = sh->slots[i].content_hash;
            break;
        }
    }
    pthread_mutex_unlock(&sh->mutex);

    if (racy_cand >= 0 && st.st_size > 0) {
        uint64_t cur_hash = 0;
        if (_hash_file_fnv1a(filename, (size_t)st.st_size, &cur_hash) && cur_hash == racy_hash) {
            time_t now_sec = time(NULL);
            pthread_mutex_lock(&sh->mutex);
            if (sh->slots[racy_cand].asset &&
                sh->slots[racy_cand].path_hash == p_hash &&
                sh->slots[racy_cand].dev == st.st_dev &&
                sh->slots[racy_cand].ino == st.st_ino &&
                sh->slots[racy_cand].fsize == st.st_size &&
                sh->slots[racy_cand].mtime == st.st_mtime &&
                sh->slots[racy_cand].mtime_nsec == mtime_nsec &&
                sh->slots[racy_cand].ctime == st.st_ctime &&
                sh->slots[racy_cand].ctime_nsec == ctime_nsec &&
                sh->slots[racy_cand].content_hash == cur_hash &&
                strcmp(sh->slots[racy_cand].path, filename) == 0) {
                if ((long long)now_sec - (long long)st.st_mtime > 1 &&
                    (long long)now_sec - (long long)st.st_ctime > 1) {
                    sh->slots[racy_cand].racy_mtime = 0;
                }
                sh->slots[racy_cand].lru_tick = ++sh->clock;
                MapAsset *hit = map_asset_retain(sh->slots[racy_cand].asset);
                pthread_mutex_unlock(&sh->mutex);
                return hit;
            }
            pthread_mutex_unlock(&sh->mutex);
        }
    }

    struct stat built_st = st;
    if (stat(filename, &built_st) != 0) {
        built_st = st;
    }
    long built_mtime_nsec = _stat_mtime_nsec(&built_st);
    long built_ctime_nsec = _stat_ctime_nsec(&built_st);
    time_t pre_sec = time(NULL);
    long long pre_dt = (long long)pre_sec - (long long)built_st.st_mtime;
    long long pre_cdt = (long long)pre_sec - (long long)built_st.st_ctime;
    int need_hash = ((pre_dt >= -2 && pre_dt <= 2) || (pre_cdt >= -2 && pre_cdt <= 2)) ? 1 : 0;
    uint64_t built_hash = 0;
    MapAsset *built = _map_asset_build_ex(filename, need_hash ? &built_hash : NULL);
    if (!built) return NULL;

    time_t now_sec = time(NULL);
    long long dt_sec = (long long)now_sec - (long long)built_st.st_mtime;
    long long cdt_sec = (long long)now_sec - (long long)built_st.st_ctime;
    int built_racy = (need_hash && ((dt_sec >= -1 && dt_sec <= 1) || (cdt_sec >= -1 && cdt_sec <= 1))) ? 1 : 0;

    char *path_copy = strdup(filename);
    MapAsset *evicted_asset = NULL;
    char *evicted_path = NULL;

    pthread_mutex_lock(&sh->mutex);
    int same_path_victim = -1;
    for (int i = sh->head[bucket]; i != -1; i = sh->slots[i].hash_next) {
        if (sh->slots[i].asset && sh->slots[i].path_hash == p_hash && strcmp(sh->slots[i].path, filename) == 0) {
            int hash_ok = (!built_racy && !sh->slots[i].racy_mtime) ||
                          (sh->slots[i].content_hash == built_hash);
            if (sh->slots[i].dev == built_st.st_dev &&
                sh->slots[i].ino == built_st.st_ino &&
                sh->slots[i].fsize == built_st.st_size &&
                sh->slots[i].mtime == built_st.st_mtime &&
                sh->slots[i].mtime_nsec == built_mtime_nsec &&
                sh->slots[i].ctime == built_st.st_ctime &&
                sh->slots[i].ctime_nsec == built_ctime_nsec &&
                hash_ok) {
                sh->slots[i].lru_tick = ++sh->clock;
                MapAsset *hit = map_asset_retain(sh->slots[i].asset);
                pthread_mutex_unlock(&sh->mutex);
                free(path_copy);
                map_asset_release(built);
                return hit;
            }
            if (same_path_victim < 0) same_path_victim = i;
        }
    }
    if (path_copy) {
        int victim = same_path_victim;
        if (victim < 0) {
            if (sh->used < MAP_CACHE_SHARD_SIZE) {
                victim = sh->used++;
            } else {
                int lru_victim = 0;
                uint64_t oldest = UINT64_MAX;
                for (int i = 0; i < MAP_CACHE_SHARD_SIZE; i++) {
                    if (sh->slots[i].lru_tick < oldest) {
                        oldest = sh->slots[i].lru_tick;
                        lru_victim = i;
                    }
                }
                victim = lru_victim;
            }
        }
        if (sh->slots[victim].asset) {
            _map_cache_unlink_locked(sh, victim);
            evicted_asset = sh->slots[victim].asset;
            evicted_path = sh->slots[victim].path;
        }
        sh->slots[victim].path = path_copy;
        sh->slots[victim].path_hash = p_hash;
        sh->slots[victim].dev = built_st.st_dev;
        sh->slots[victim].ino = built_st.st_ino;
        sh->slots[victim].fsize = built_st.st_size;
        sh->slots[victim].mtime = built_st.st_mtime;
        sh->slots[victim].mtime_nsec = built_mtime_nsec;
        sh->slots[victim].ctime = built_st.st_ctime;
        sh->slots[victim].ctime_nsec = built_ctime_nsec;
        sh->slots[victim].content_hash = built_hash;
        sh->slots[victim].racy_mtime = built_racy;
        sh->slots[victim].lru_tick = ++sh->clock;
        sh->slots[victim].asset = map_asset_retain(built);
        _map_cache_link_locked(sh, victim);
    }
    pthread_mutex_unlock(&sh->mutex);
    if (evicted_asset) {
        map_asset_release(evicted_asset);
        free(evicted_path);
    }
    return built;
}

// Fork-safe persistent spin+condvar dynamic work-stealing thread pool over [0, n).
// Avoids per-step pthread_create/pthread_join syscall overhead (~1ms/step) during
// multi-map wavefront evaluation and WOSAC stepping while consuming 0% idle CPU.
typedef void (*bbx_pfor_fn)(int idx, void *ctx);
typedef void (*bbx_pfor_tid_fn)(int idx, int worker_id, void *ctx);

#define BBX_POOL_MAX_BG 127

static inline void bbx_cpu_pause(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ __volatile__("pause" ::: "memory");
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    __asm__ __volatile__("" ::: "memory");
#endif
}

typedef struct __attribute__((aligned(64))) BbxPoolWorker {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    pthread_t thread;
    uint64_t target_gen;
    int sleeping;
    int shutdown;
    int wid;
} BbxPoolWorker;

typedef struct __attribute__((aligned(64))) BbxPoolSlice {
    int cur;
    int end;
} BbxPoolSlice;

typedef struct BbxThreadPool {
    pthread_mutex_t dispatch_mutex;
    pthread_mutex_t done_mutex;
    pthread_cond_t done_cond;
    int num_spawned;
    int shutdown;
    int n;
    int active_nt;
    bbx_pfor_fn fn;
    bbx_pfor_tid_fn tid_fn;
    void *ctx;
    int next_idx;
    int remaining;
    BbxPoolSlice slices[BBX_POOL_MAX_BG + 1];
    BbxPoolWorker workers[BBX_POOL_MAX_BG];
} BbxThreadPool;

static BbxThreadPool g_bbx_pool = {
    .dispatch_mutex = PTHREAD_MUTEX_INITIALIZER,
    .done_mutex = PTHREAD_MUTEX_INITIALIZER,
    .done_cond = PTHREAD_COND_INITIALIZER,
    .num_spawned = 0,
    .shutdown = 0,
    .n = 0,
    .active_nt = 0,
    .fn = NULL,
    .tid_fn = NULL,
    .ctx = NULL,
    .next_idx = 0,
    .remaining = 0,
};

static pthread_once_t g_bbx_pool_once = PTHREAD_ONCE_INIT;
static __thread int g_bbx_in_pool_worker = 0;

static void _bbx_pool_atfork_prepare(void) {
    pthread_mutex_lock(&g_bbx_pool.dispatch_mutex);
    pthread_mutex_lock(&g_bbx_pool.done_mutex);
    for (int k = 0; k < g_bbx_pool.num_spawned; k++) {
        pthread_mutex_lock(&g_bbx_pool.workers[k].mutex);
    }
}

static void _bbx_pool_atfork_parent(void) {
    for (int k = g_bbx_pool.num_spawned - 1; k >= 0; k--) {
        pthread_mutex_unlock(&g_bbx_pool.workers[k].mutex);
    }
    pthread_mutex_unlock(&g_bbx_pool.done_mutex);
    pthread_mutex_unlock(&g_bbx_pool.dispatch_mutex);
}

static void _bbx_pool_atfork_child(void) {
    pthread_mutex_init(&g_bbx_pool.dispatch_mutex, NULL);
    pthread_mutex_init(&g_bbx_pool.done_mutex, NULL);
    pthread_cond_init(&g_bbx_pool.done_cond, NULL);
    int prev = g_bbx_pool.num_spawned;
    for (int k = 0; k < prev; k++) {
        pthread_mutex_init(&g_bbx_pool.workers[k].mutex, NULL);
        pthread_cond_init(&g_bbx_pool.workers[k].cond, NULL);
        g_bbx_pool.workers[k].target_gen = 0;
        g_bbx_pool.workers[k].sleeping = 0;
        g_bbx_pool.workers[k].shutdown = 0;
    }
    g_bbx_pool.num_spawned = 0;
    g_bbx_pool.shutdown = 0;
    g_bbx_pool.next_idx = 0;
    g_bbx_pool.remaining = 0;
    g_bbx_in_pool_worker = 0;
}

static void _bbx_pool_shutdown_atexit(void) {
    pthread_mutex_lock(&g_bbx_pool.dispatch_mutex);
    __atomic_store_n(&g_bbx_pool.shutdown, 1, __ATOMIC_RELEASE);
    int spawned = g_bbx_pool.num_spawned;
    for (int k = 0; k < spawned; k++) {
        BbxPoolWorker *w = &g_bbx_pool.workers[k];
        pthread_mutex_lock(&w->mutex);
        __atomic_store_n(&w->shutdown, 1, __ATOMIC_SEQ_CST);
        pthread_cond_signal(&w->cond);
        pthread_mutex_unlock(&w->mutex);
    }
    for (int k = 0; k < spawned; k++) {
        pthread_join(g_bbx_pool.workers[k].thread, NULL);
    }
    g_bbx_pool.num_spawned = 0;
    pthread_mutex_unlock(&g_bbx_pool.dispatch_mutex);
}

static void _bbx_pool_init_once(void) {
    pthread_atfork(_bbx_pool_atfork_prepare, _bbx_pool_atfork_parent, _bbx_pool_atfork_child);
    atexit(_bbx_pool_shutdown_atexit);
}

static inline void _bbx_pool_run_worker(int wid) {
    int nt_eff = g_bbx_pool.active_nt;
    bbx_pfor_fn fn = g_bbx_pool.fn;
    bbx_pfor_tid_fn tid_fn = g_bbx_pool.tid_fn;
    void *ctx = g_bbx_pool.ctx;

    // Phase 1: process worker's own NUMA-affine contiguous slice [cur, end)
    int own_end = g_bbx_pool.slices[wid].end;
    for (;;) {
        int i = __atomic_fetch_add(&g_bbx_pool.slices[wid].cur, 1, __ATOMIC_RELAXED);
        if (i >= own_end) break;
        if (fn) fn(i, ctx);
        else tid_fn(i, wid, ctx);
    }

    // Phase 2: lock-free work-stealing from peers to balance uneven maps
    for (int off = 1; off < nt_eff; off++) {
        int v = wid + off;
        if (v >= nt_eff) v -= nt_eff;
        int vend = g_bbx_pool.slices[v].end;
        while (__atomic_load_n(&g_bbx_pool.slices[v].cur, __ATOMIC_RELAXED) < vend) {
            int i = __atomic_fetch_add(&g_bbx_pool.slices[v].cur, 1, __ATOMIC_RELAXED);
            if (i >= vend) break;
            if (fn) fn(i, ctx);
            else tid_fn(i, wid, ctx);
        }
    }
}

static void *_bbx_pool_worker_main(void *arg) {
    BbxPoolWorker *w = (BbxPoolWorker *)arg;
    int wid = w->wid;
    uint64_t seen_gen = 0;
    g_bbx_in_pool_worker = 1;

    for (;;) {
        uint64_t gen = __atomic_load_n(&w->target_gen, __ATOMIC_ACQUIRE);
        if (gen == seen_gen && !__atomic_load_n(&w->shutdown, __ATOMIC_ACQUIRE)) {
            for (int spin = 0; spin < 4000; spin++) {
                bbx_cpu_pause();
                gen = __atomic_load_n(&w->target_gen, __ATOMIC_ACQUIRE);
                if (gen != seen_gen || __atomic_load_n(&w->shutdown, __ATOMIC_ACQUIRE)) {
                    break;
                }
            }
        }
        if (gen == seen_gen && !__atomic_load_n(&w->shutdown, __ATOMIC_ACQUIRE)) {
            pthread_mutex_lock(&w->mutex);
            __atomic_store_n(&w->sleeping, 1, __ATOMIC_SEQ_CST);
            while ((gen = __atomic_load_n(&w->target_gen, __ATOMIC_SEQ_CST)) == seen_gen &&
                   !__atomic_load_n(&w->shutdown, __ATOMIC_SEQ_CST)) {
                pthread_cond_wait(&w->cond, &w->mutex);
            }
            __atomic_store_n(&w->sleeping, 0, __ATOMIC_RELAXED);
            pthread_mutex_unlock(&w->mutex);
        }
        if (__atomic_load_n(&w->shutdown, __ATOMIC_ACQUIRE)) {
            break;
        }
        seen_gen = gen;

        _bbx_pool_run_worker(wid);
        if (__atomic_sub_fetch(&g_bbx_pool.remaining, 1, __ATOMIC_ACQ_REL) == 0) {
            pthread_mutex_lock(&g_bbx_pool.done_mutex);
            pthread_cond_signal(&g_bbx_pool.done_cond);
            pthread_mutex_unlock(&g_bbx_pool.done_mutex);
        }
    }
    return NULL;
}

static void _bbx_pool_dispatch(int n, int num_workers, bbx_pfor_fn fn, bbx_pfor_tid_fn tid_fn, void *ctx) {
    if (n <= 0) return;
    int nt = num_workers;
    if (nt > n) nt = n;
    if (nt > BBX_POOL_MAX_BG + 1) nt = BBX_POOL_MAX_BG + 1;
    if (nt <= 1 || g_bbx_in_pool_worker) {
        for (int i = 0; i < n; i++) {
            if (fn) fn(i, ctx);
            else tid_fn(i, 0, ctx);
        }
        return;
    }

    pthread_once(&g_bbx_pool_once, _bbx_pool_init_once);
    pthread_mutex_lock(&g_bbx_pool.dispatch_mutex);

    if (__atomic_load_n(&g_bbx_pool.shutdown, __ATOMIC_ACQUIRE)) {
        pthread_mutex_unlock(&g_bbx_pool.dispatch_mutex);
        for (int i = 0; i < n; i++) {
            if (fn) fn(i, ctx);
            else tid_fn(i, 0, ctx);
        }
        return;
    }

    int want_bg = nt - 1;
    while (g_bbx_pool.num_spawned < want_bg) {
        int k = g_bbx_pool.num_spawned;
        BbxPoolWorker *w = &g_bbx_pool.workers[k];
        pthread_mutex_init(&w->mutex, NULL);
        pthread_cond_init(&w->cond, NULL);
        w->target_gen = 0;
        w->sleeping = 0;
        w->shutdown = 0;
        w->wid = k + 1;
        if (pthread_create(&w->thread, NULL, _bbx_pool_worker_main, w) == 0) {
            g_bbx_pool.num_spawned++;
        } else {
            pthread_cond_destroy(&w->cond);
            pthread_mutex_destroy(&w->mutex);
            break;
        }
    }
    int active_bg = (want_bg < g_bbx_pool.num_spawned) ? want_bg : g_bbx_pool.num_spawned;
    if (active_bg <= 0) {
        pthread_mutex_unlock(&g_bbx_pool.dispatch_mutex);
        for (int i = 0; i < n; i++) {
            if (fn) fn(i, ctx);
            else tid_fn(i, 0, ctx);
        }
        return;
    }

    // Publish job descriptors & NUMA-affine static slices before waking ONLY workers [0, active_bg).
    // Because every woken worker must decrement `remaining` before dispatch returns,
    // no thread can ever observe a stale or overwritten job descriptor.
    int nt_eff = active_bg + 1;
    g_bbx_pool.n = n;
    g_bbx_pool.active_nt = nt_eff;
    g_bbx_pool.fn = fn;
    g_bbx_pool.tid_fn = tid_fn;
    g_bbx_pool.ctx = ctx;
    for (int t = 0; t < nt_eff; t++) {
        g_bbx_pool.slices[t].cur = (int)(((int64_t)t * (int64_t)n) / (int64_t)nt_eff);
        g_bbx_pool.slices[t].end = (int)(((int64_t)(t + 1) * (int64_t)n) / (int64_t)nt_eff);
    }
    __atomic_store_n(&g_bbx_pool.next_idx, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&g_bbx_pool.remaining, active_bg, __ATOMIC_RELEASE);

    for (int k = 0; k < active_bg; k++) {
        BbxPoolWorker *w = &g_bbx_pool.workers[k];
        __atomic_fetch_add(&w->target_gen, 1, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&w->sleeping, __ATOMIC_SEQ_CST)) {
            pthread_mutex_lock(&w->mutex);
            pthread_cond_signal(&w->cond);
            pthread_mutex_unlock(&w->mutex);
        }
    }

    // Main thread acts as worker_id = 0; mark thread-local flag to prevent nested pool self-deadlock
    g_bbx_in_pool_worker = 1;
    _bbx_pool_run_worker(0);
    g_bbx_in_pool_worker = 0;

    // Brief spin wait before condvar sleep for microsecond-scale completion
    if (__atomic_load_n(&g_bbx_pool.remaining, __ATOMIC_ACQUIRE) > 0) {
        for (int spin = 0; spin < 4000; spin++) {
            bbx_cpu_pause();
            if (__atomic_load_n(&g_bbx_pool.remaining, __ATOMIC_ACQUIRE) == 0) break;
        }
    }
    if (__atomic_load_n(&g_bbx_pool.remaining, __ATOMIC_ACQUIRE) > 0) {
        pthread_mutex_lock(&g_bbx_pool.done_mutex);
        while (__atomic_load_n(&g_bbx_pool.remaining, __ATOMIC_ACQUIRE) > 0) {
            pthread_cond_wait(&g_bbx_pool.done_cond, &g_bbx_pool.done_mutex);
        }
        pthread_mutex_unlock(&g_bbx_pool.done_mutex);
    }

    pthread_mutex_unlock(&g_bbx_pool.dispatch_mutex);
}

static void bbx_drive_parallel_for(int n, int num_workers, bbx_pfor_fn fn, void *ctx) {
    _bbx_pool_dispatch(n, num_workers, fn, NULL, ctx);
}

static void bbx_drive_parallel_for_tid(int n, int num_workers, bbx_pfor_tid_fn fn, void *ctx) {
    _bbx_pool_dispatch(n, num_workers, NULL, fn, ctx);
}

static void attach_map_asset_to_env(Drive *env, MapAsset *asset) {
    env->map_asset = asset; // takes ownership of caller's ref
    env->sdc_track_index = asset->sdc_track_index;
    env->num_tracks_to_predict = asset->num_tracks_to_predict;
    env->tracks_to_predict_indices = asset->tracks_to_predict_indices;
    env->num_objects = asset->num_objects;
    env->num_roads = asset->num_roads;
    env->num_entities = asset->num_entities;
    env->world_mean_x = asset->world_mean_x;
    env->world_mean_y = asset->world_mean_y;
    env->grid_map = __atomic_load_n(&asset->grid_ready, __ATOMIC_ACQUIRE) ? asset->grid_map : NULL;
    env->neighbor_offsets = __atomic_load_n(&asset->obs_ready, __ATOMIC_ACQUIRE) ? asset->neighbor_offsets : NULL;
    env->map_corners = asset->map_corners;
    if (!env->entities) {
        env->entities = (Entity *)malloc((size_t)asset->num_entities * sizeof(Entity));
        env->entities_borrowed = 0;
    }
    memcpy(env->entities, asset->template_entities, (size_t)asset->num_entities * sizeof(Entity));
}

void init(Drive *env) {
    env->human_agent_idx = 0;
    env->timestep = 0;
    if (env->max_obs_partners <= 0) env->max_obs_partners = MAX_OBS_PARTNERS;
    env->idm_min_gap = 1.0f;
    env->idm_headway_time = 1.5f;
    env->idm_accel_max = 1.0f;
    env->idm_decel_max = 2.0f;
    env->skip_observations = 0;
    env->skip_metrics = 0;
    env->pdm_ego_only_idx = -1;
    env->obs_ego_only_idx = -1;
    env->routes_dirty = 0;
    env->obs_stream_stores = 0;

    if (env->placeholder_agents == 0) {
        if (env->map_asset != NULL) {
            // Preloaded MapAsset passed from binding.shared_with_assets -> my_init
            MapAsset *pre = env->map_asset;
            env->map_asset = NULL;
            attach_map_asset_to_env(env, pre);
        } else {
            MapAsset *asset = map_asset_get_or_load(env->map_name);
            if (asset) {
                attach_map_asset_to_env(env, asset);
            }
        }
    } else if (env->map_asset != NULL) {
        map_asset_release(env->map_asset);
        env->map_asset = NULL;
    }
    if (!env->map_asset) {
        env->entities = load_map_binary(env->map_name, env);
        if (!env->entities) {
            return;
        }
        if (env->placeholder_agents > 0) {
            add_placeholder_entities(env, env->placeholder_agents);
        }
        set_means(env);
        init_grid_map(env);
        env->grid_map->vision_range = 21;
        init_neighbor_offsets(env);
        cache_neighbor_offsets(env);
    }

    env->logs_capacity = 0;
    set_active_agents(env);
    env->logs_capacity = env->active_agent_count;
    remove_bad_trajectories(env);
    set_start_position(env);
    if (env->idm_others || env->traffic_mix_idm > 0.0f) {
        build_lane_routes(env);
    }
    init_goal_positions(env);
    env->logs = (Log *)calloc(env->active_agent_count, sizeof(Log));
}

// Fast zero-I/O clone sharing src->map_asset (used by vec_clone_from_env)
static int init_clone_from_env(Drive *env, Drive *src) {
    if (!src->map_asset) {
        init(env);
        return 0;
    }
    env->skip_observations = 0;
    env->skip_metrics = 0;
    env->pdm_ego_only_idx = -1;
    env->obs_ego_only_idx = -1;
    env->routes_dirty = 0;
    env->obs_stream_stores = 0;
    MapAsset *asset = map_asset_retain(src->map_asset);
    attach_map_asset_to_env(env, asset);
    // Copy post-init entity header state (width/length shrink, init_goal, active_agent, etc.)
    // without sharing route pointers (routes are restored by restore_snapshot).
    for (int i = 0; i < src->num_objects; i++) {
        Entity *dst_e = &env->entities[i];
        const Entity *src_e = &src->entities[i];
        dst_e->width = src_e->width;
        dst_e->length = src_e->length;
        dst_e->height = src_e->height;
        dst_e->init_goal_x = src_e->init_goal_x;
        dst_e->init_goal_y = src_e->init_goal_y;
        dst_e->active_agent = src_e->active_agent;
        dst_e->wheelbase = src_e->wheelbase;
        if (src_e->owns_traj_xy) {
            int sz = src_e->array_size;
            dst_e->traj_x = (float *)malloc((size_t)sz * sizeof(float));
            dst_e->traj_y = (float *)malloc((size_t)sz * sizeof(float));
            memcpy(dst_e->traj_x, src_e->traj_x, (size_t)sz * sizeof(float));
            memcpy(dst_e->traj_y, src_e->traj_y, (size_t)sz * sizeof(float));
            dst_e->owns_traj_xy = 1;
        }
    }
    return 1;
}

void c_close(Drive *env) {
    if (env->map_asset) {
        for (int i = 0; i < env->num_objects; i++) {
            Entity *e = &env->entities[i];
            free_entity_routes(e);
            if (e->owns_traj_xy) {
                free(e->traj_x);
                free(e->traj_y);
            }
        }
        if (!env->entities_borrowed) {
            free(env->entities);
        }
        env->entities = NULL;
        env->entities_borrowed = 0;
        map_asset_release(env->map_asset);
        env->map_asset = NULL;
    } else {
        for (int i = 0; i < env->num_entities; i++) {
            free_entity(&env->entities[i]);
        }
        free(env->entities);
        _free_grid_map(env->grid_map);
        free(env->neighbor_offsets);
        free(env->map_corners);
        free(env->tracks_to_predict_indices);
    }
    free(env->active_agent_indices);
    free(env->logs);
    free(env->static_agent_indices);
    free(env->expert_static_agent_indices);
    free(env->ini_file);
    env->ini_file = NULL;
    free(env->map_name);
    env->map_name = NULL;
}

void allocate(Drive *env) {
    init(env);
    int ego_dim = (env->dynamics_model == JERK || env->emit_jerk_ego_obs) ? EGO_FEATURES_JERK : EGO_FEATURES_CLASSIC;
    int extra = env->include_global_state ? GLOBAL_STATE_FEATURES : 0;
    int creward_dim = env->reward_conditioning ? CREWARD_FEATURES : 0;
    int max_obs = ego_dim + PARTNER_FEATURES * env->max_obs_partners + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS + creward_dim + extra;
    env->observations = (float *)calloc(env->active_agent_count * max_obs, sizeof(float));
    env->actions = (float *)calloc(env->active_agent_count * 2, sizeof(float));
    env->rewards = (float *)calloc(env->active_agent_count, sizeof(float));
    env->terminals = (unsigned char *)calloc(env->active_agent_count, sizeof(unsigned char));
    env->truncations = (unsigned char *)calloc(env->active_agent_count, sizeof(unsigned char));
}

void free_allocated(Drive *env) {
    free(env->observations);
    free(env->actions);
    free(env->rewards);
    free(env->terminals);
    free(env->truncations);
    c_close(env);
}

float clipSpeed(float speed) {
    const float maxSpeed = MAX_SPEED;
    if (speed > maxSpeed)
        return maxSpeed;
    if (speed < -maxSpeed)
        return -maxSpeed;
    return speed;
}

float normalize_heading(float heading) {
    if (heading > M_PI)
        heading -= 2 * M_PI;
    if (heading < -M_PI)
        heading += 2 * M_PI;
    return heading;
}

float normalize_value(float value, float min, float max) { return (value - min) / (max - min); }

void move_dynamics(Drive *env, int action_idx, int agent_idx) {
    Entity *agent = &env->entities[agent_idx];
    if (agent->removed)
        return;

    if (agent->stopped) {
        agent->vx = 0.0f;
        agent->vy = 0.0f;
        return;
    }

    if (env->dynamics_model == CLASSIC) {
        // Classic dynamics model
        float acceleration = 0.0f;
        float steering = 0.0f;

        if (env->action_type == 1) { // continuous
            float (*action_array_f)[2] = (float (*)[2])env->actions;
            acceleration = action_array_f[action_idx][0];
            steering = action_array_f[action_idx][1];

            acceleration *= ACCELERATION_VALUES[6];
            steering *= STEERING_VALUES[12];
        } else { // discrete
            // Interpret action as a single integer: a = accel_idx * num_steer + steer_idx
            int *action_array = (int *)env->actions;
            int num_accel = (int)(sizeof(ACCELERATION_VALUES) / sizeof(ACCELERATION_VALUES[0]));
            int num_steer = (int)(sizeof(STEERING_VALUES) / sizeof(STEERING_VALUES[0]));
            int max_action = num_accel * num_steer - 1;
            int action_val = action_array[action_idx];
            if (action_val < 0) action_val = 0;
            else if (action_val > max_action) action_val = max_action;
            int acceleration_index = action_val / num_steer;
            int steering_index = action_val % num_steer;
            acceleration = ACCELERATION_VALUES[acceleration_index];
            steering = STEERING_VALUES[steering_index];
        }

        // Current state
        float x = agent->x;
        float y = agent->y;
        float heading = agent->heading;
        float vx = agent->vx;
        float vy = agent->vy;

        // Calculate current speed (signed based on direction relative to heading)
        float speed_magnitude = sqrtf(vx * vx + vy * vy);
        float v_dot_heading = vx * agent->heading_x + vy * agent->heading_y;
        float signed_speed = copysignf(speed_magnitude, v_dot_heading);

        // Update speed with acceleration
        signed_speed = signed_speed + acceleration * env->dt;
        signed_speed = clipSpeed(signed_speed);
        if (steering == 0.0f && isfinite(signed_speed) && agent->length > 0.0f &&
            !(heading == 0.0f && signbit(heading))) {
            // Exact zero-steering fast path: beta == 0, yaw_rate == 0, heading unchanged.
            // (Degenerate heading == -0.0f falls through to preserve IEEE-754 signed-zero bits.)
            float new_vx = signed_speed * agent->heading_x;
            float new_vy = signed_speed * agent->heading_y;
            agent->x = x + (new_vx * env->dt);
            agent->y = y + (new_vy * env->dt);
            agent->vx = new_vx;
            agent->vy = new_vy;
            agent->steering_angle = steering;
        } else {
            // Compute yaw rate
            float beta = tanh(.5 * tanf(steering));

            // New heading
            float eff_len = (agent->length > 1e-3f) ? agent->length : 1.0f;
            float yaw_rate = (signed_speed * cosf(beta) * tanf(steering)) / eff_len;

            // New velocity
            float new_vx = signed_speed * cosf(heading + beta);
            float new_vy = signed_speed * sinf(heading + beta);

            // Update position
            x = x + (new_vx * env->dt);
            y = y + (new_vy * env->dt);
            heading = heading + yaw_rate * env->dt;

            // Apply updates to the agent's state
            agent->x = x;
            agent->y = y;
            agent->heading = heading;
            agent->heading_x = cosf(heading);
            agent->heading_y = sinf(heading);
            agent->vx = new_vx;
            agent->vy = new_vy;
            agent->steering_angle = steering;
        }
    } else {
        // JERK dynamics model
        // Extract action components
        float a_long, a_lat;
        if (env->action_type == 1) { // continuous
            float (*action_array_f)[2] = (float (*)[2])env->actions;

            // Asymmetric scaling for longitudinal jerk to match discrete action space
            // Discrete: JERK_LONG = [-15, -4, 0, 4] (more braking than acceleration)
            float a_long_action = action_array_f[action_idx][0]; // [-1, 1]
            if (a_long_action < 0) {
                a_long = a_long_action * (-JERK_LONG[0]); // Negative: [-1, 0] → [-15, 0] (braking)
            } else {
                a_long = a_long_action * JERK_LONG[3]; // Positive: [0, 1] → [0, 4] (acceleration)
            }

            // Symmetric scaling for lateral jerk
            a_lat = action_array_f[action_idx][1] * JERK_LAT[2];
        } else { // discrete
            // Interpret action as a single integer: a = long_idx * num_lat + lat_idx
            int *action_array = (int *)env->actions;
            int num_long = (int)(sizeof(JERK_LONG) / sizeof(JERK_LONG[0]));
            int num_lat = (int)(sizeof(JERK_LAT) / sizeof(JERK_LAT[0]));
            int max_action = num_long * num_lat - 1;
            int action_val = action_array[action_idx];
            if (action_val < 0) action_val = 0;
            else if (action_val > max_action) action_val = max_action;
            int a_long_idx = action_val / num_lat;
            int a_lat_idx = action_val % num_lat;
            a_long = JERK_LONG[a_long_idx];
            a_lat = JERK_LAT[a_lat_idx];
        }

        // Calculate new acceleration
        float a_long_new = agent->a_long + a_long * env->dt;
        float a_lat_new = agent->a_lat + a_lat * env->dt;

        // Make it easy to stop with 0 accel
        if (agent->a_long * a_long_new < 0) {
            a_long_new = 0.0f;
        } else {
            a_long_new = clip(a_long_new, -5.0f, 2.5f);
        }

        if (agent->a_lat * a_lat_new < 0) {
            a_lat_new = 0.0f;
        } else {
            a_lat_new = clip(a_lat_new, -4.0f, 4.0f);
        }

        // Calculate new velocity
        float v_dot_heading = agent->vx * agent->heading_x + agent->vy * agent->heading_y;
        float signed_v = copysignf(sqrtf(agent->vx * agent->vx + agent->vy * agent->vy), v_dot_heading);
        float v_new = signed_v + 0.5f * (a_long_new + agent->a_long) * env->dt;

        // Make it easy to stop with 0 vel
        if (signed_v * v_new < 0) {
            v_new = 0.0f;
        } else {
            v_new = clip(v_new, -2.0f, 20.0f);
        }

        // Calculate new steering angle
        float wb = (agent->wheelbase > 1e-3f) ? agent->wheelbase : 2.5f;
        float signed_curvature = a_lat_new / fmaxf(v_new * v_new, 1e-5f);
        signed_curvature = copysignf(fmaxf(fabsf(signed_curvature), 1e-5f), signed_curvature);
        float steering_angle = atanf(signed_curvature * wb);
        float delta_steer = clip(steering_angle - agent->steering_angle, -0.6f * env->dt, 0.6f * env->dt);
        float new_steering_angle = clip(agent->steering_angle + delta_steer, -0.55f, 0.55f);

        // Update curvature and accel to account for limited steering
        signed_curvature = tanf(new_steering_angle) / wb;
        a_lat_new = v_new * v_new * signed_curvature;

        // Calculate resulting movement using bicycle dynamics
        float d = 0.5f * (v_new + signed_v) * env->dt;
        float theta = d * signed_curvature;
        float dx_local, dy_local;

        if (fabsf(signed_curvature) < 1e-5f || fabsf(theta) < 1e-5f) {
            dx_local = d;
            dy_local = 0.0f;
        } else {
            dx_local = sinf(theta) / signed_curvature;
            dy_local = (1.0f - cosf(theta)) / signed_curvature;
        }

        float dx = dx_local * agent->heading_x - dy_local * agent->heading_y;
        float dy = dx_local * agent->heading_y + dy_local * agent->heading_x;

        // Update everything
        agent->x += dx;
        agent->y += dy;
        agent->jerk_long = (a_long_new - agent->a_long) / env->dt;
        agent->jerk_lat = (a_lat_new - agent->a_lat) / env->dt;
        agent->a_long = a_long_new;
        agent->a_lat = a_lat_new;
        agent->heading = normalize_heading(agent->heading + theta);
        agent->heading_x = cosf(agent->heading);
        agent->heading_y = sinf(agent->heading);
        agent->vx = v_new * agent->heading_x;
        agent->vy = v_new * agent->heading_y;
        agent->steering_angle = new_steering_angle;
    }

    return;
}

static inline int get_track_id_or_placeholder(Drive *env, int agent_idx) {
    if (env->tracks_to_predict_indices == NULL || env->num_tracks_to_predict == 0) {
        return -1;
    }
    for (int k = 0; k < env->num_tracks_to_predict; k++) {
        if (env->tracks_to_predict_indices[k] == agent_idx) {
            return env->tracks_to_predict_indices[k];
        }
    }
    return -1;
}

void c_get_global_agent_state(Drive *env, float *x_out, float *y_out, float *z_out, float *heading_out, int *id_out,
                              float *length_out, float *width_out, int *type_out) {
    for (int i = 0; i < env->active_agent_count; i++) {
        int agent_idx = env->active_agent_indices[i];
        Entity *agent = &env->entities[agent_idx];

        if (agent->removed) {
            x_out[i] = -10000.0f;
            y_out[i] = -10000.0f;
            z_out[i] = 0.0f;
            heading_out[i] = 0.0f;
            id_out[i] = get_track_id_or_placeholder(env, agent_idx);
            length_out[i] = 0.0f;
            width_out[i] = 0.0f;
            type_out[i] = 0;
            continue;
        }

        // For WOSAC, we need the original world coordinates, so we add the world means back
        x_out[i] = agent->x + env->world_mean_x;
        y_out[i] = agent->y + env->world_mean_y;
        z_out[i] = agent->z;
        heading_out[i] = agent->heading;
        id_out[i] = get_track_id_or_placeholder(env, agent_idx);
        length_out[i] = agent->length;
        width_out[i] = agent->width;
        type_out[i] = agent->type;
    }
}

void c_get_global_ground_truth_trajectories_bounded(
        Drive *env, float *x_out, float *y_out, float *z_out, float *heading_out,
        int *valid_out, int *id_out, int *scenario_id_out, int *is_vehicle_out,
        int max_agents, int num_timesteps) {
    int n = env->active_agent_count;
    if (max_agents >= 0 && n > max_agents) {
        n = max_agents;
    }
    for (int i = 0; i < n; i++) {
        int agent_idx = env->active_agent_indices[i];
        Entity *agent = &env->entities[agent_idx];
        id_out[i] = get_track_id_or_placeholder(env, agent_idx);
        scenario_id_out[i] = agent->scenario_id;
        is_vehicle_out[i] = (agent->type == VEHICLE) ? 1 : 0;

        int avail = agent->array_size - env->init_steps;
        if (avail < 0) {
            avail = 0;
        }
        int stride = (num_timesteps >= 0) ? num_timesteps : avail;
        int copy_steps = (avail < stride) ? avail : stride;
        for (int s = 0; s < copy_steps; s++) {
            int t = env->init_steps + s;
            size_t out_idx = (size_t)i * (size_t)stride + (size_t)s;
            // Add world means back to get original world coordinates
            x_out[out_idx] = agent->traj_x[t] + env->world_mean_x;
            y_out[out_idx] = agent->traj_y[t] + env->world_mean_y;
            z_out[out_idx] = agent->traj_z[t];
            heading_out[out_idx] = agent->traj_heading[t];
            valid_out[out_idx] = agent->traj_valid[t];
        }
    }
}

void c_get_global_ground_truth_trajectories(Drive *env, float *x_out, float *y_out, float *z_out, float *heading_out,
                                            int *valid_out, int *id_out, int *scenario_id_out, int *is_vehicle_out) {
    c_get_global_ground_truth_trajectories_bounded(
        env, x_out, y_out, z_out, heading_out, valid_out, id_out, scenario_id_out, is_vehicle_out, -1, -1);
}

void c_get_road_edge_counts(Drive *env, int *num_polylines_out, int *total_points_out) {
    int count = 0, points = 0;
    for (int i = env->num_objects; i < env->num_entities; i++) {
        if (env->entities[i].type == ROAD_EDGE) {
            count++;
            points += env->entities[i].array_size;
        }
    }
    *num_polylines_out = count;
    *total_points_out = points;
}

void c_get_road_edge_polylines(Drive *env, float *x_out, float *y_out, int *lengths_out, int *scenario_ids_out) {
    int poly_idx = 0, pt_idx = 0;
    for (int i = env->num_objects; i < env->num_entities; i++) {
        Entity *e = &env->entities[i];
        if (e->type == ROAD_EDGE) {
            lengths_out[poly_idx] = e->array_size;
            scenario_ids_out[poly_idx] = e->scenario_id;
            for (int j = 0; j < e->array_size; j++) {
                x_out[pt_idx] = e->traj_x[j] + env->world_mean_x;
                y_out[pt_idx] = e->traj_y[j] + env->world_mean_y;
                pt_idx++;
            }
            poly_idx++;
        }
    }
}

// Returns counts for ALL road entities (lanes, lines, edges, driveways, etc.)
void c_get_all_road_counts(Drive *env, int *num_polylines_out, int *total_points_out) {
    int count = 0, points = 0;
    for (int i = env->num_objects; i < env->num_entities; i++) {
        int t = env->entities[i].type;
        if (t >= ROAD_LANE && t <= ROAD_EDGE) {  // types 4, 5, 6
            count++;
            points += env->entities[i].array_size;
        }
    }
    *num_polylines_out = count;
    *total_points_out = points;
}

// Returns polyline data for ALL road entities with type info
void c_get_all_road_polylines(Drive *env, float *x_out, float *y_out,
                              int *lengths_out, int *types_out, int *scenario_ids_out) {
    int poly_idx = 0, pt_idx = 0;
    for (int i = env->num_objects; i < env->num_entities; i++) {
        Entity *e = &env->entities[i];
        int t = e->type;
        if (t >= ROAD_LANE && t <= ROAD_EDGE) {
            lengths_out[poly_idx] = e->array_size;
            types_out[poly_idx] = t;  // ROAD_LANE=4, ROAD_LINE=5, ROAD_EDGE=6
            scenario_ids_out[poly_idx] = e->scenario_id;
            for (int j = 0; j < e->array_size; j++) {
                x_out[pt_idx] = e->traj_x[j] + env->world_mean_x;
                y_out[pt_idx] = e->traj_y[j] + env->world_mean_y;
                pt_idx++;
            }
            poly_idx++;
        }
    }
}

static const float *map_asset_populate_cell_segs_soa(MapAsset *asset, int grid_idx, int *out_count) {
    pthread_mutex_lock(&asset->lazy_mutex);
    int cnt_p1 = __atomic_load_n(&asset->lazy_cell_count_p1[grid_idx], __ATOMIC_RELAXED);
    if (cnt_p1 > 0) {
        const float *existing = asset->lazy_cell_soa[grid_idx];
        pthread_mutex_unlock(&asset->lazy_mutex);
        *out_count = cnt_p1 - 1;
        return existing;
    }

    const GridMap *gm = asset->grid_map;
    int cols = gm->grid_cols;
    int rows = gm->grid_rows;
    int num_offsets = gm->vision_range * gm->vision_range;
    const int *offsets_arr = asset->neighbor_offsets;
    const int *cell_seg_off = asset->cell_seg_offset;
    const int *cell_seg_ids = asset->cell_seg_ids;
    const PrecompRoadSeg *uniq = asset->uniq_segs;

    int cell_x = grid_idx % cols;
    int cell_y = grid_idx / cols;
    PrecompRoadSeg tmp_segs[MAX_ROAD_SEGMENT_OBSERVATIONS];
    int filled = 0;

    for (int j = 0; j < num_offsets && filled < MAX_ROAD_SEGMENT_OBSERVATIONS; j++) {
        int x = cell_x + offsets_arr[j * 2];
        int y = cell_y + offsets_arr[j * 2 + 1];
        if ((unsigned)x >= (unsigned)cols || (unsigned)y >= (unsigned)rows)
            continue;
        int ni = cols * y + x;
        int s0 = cell_seg_off[ni];
        int s1 = cell_seg_off[ni + 1];
        int gc = s1 - s0;
        if (gc <= 0)
            continue;
        int take = MAX_ROAD_SEGMENT_OBSERVATIONS - filled;
        if (gc < take) take = gc;
        for (int k = 0; k < take; k++) {
            tmp_segs[filled++] = uniq[cell_seg_ids[s0 + k]];
        }
    }

    float *dst = NULL;
    if (filled > 0) {
        int need_floats = filled * 6;
        LazySegSlab *slab = asset->lazy_slabs;
        if (!slab || slab->capacity - slab->used < need_floats) {
            int cap = 32768;
            if (cap < need_floats) cap = need_floats;
            LazySegSlab *ns = (LazySegSlab *)malloc(sizeof(LazySegSlab));
            ns->data = (float *)malloc((size_t)cap * sizeof(float));
            ns->used = 0;
            ns->capacity = cap;
            ns->next = asset->lazy_slabs;
            asset->lazy_slabs = ns;
            slab = ns;
        }
        dst = slab->data + slab->used;
        slab->used += need_floats;
        float *mx = dst;
        float *my = dst + filled;
        float *ln = dst + 2 * filled;
        float *dxn = dst + 3 * filled;
        float *dyn = dst + 4 * filled;
        float *tm4 = dst + 5 * filled;
        for (int k = 0; k < filled; k++) {
            mx[k] = tmp_segs[k].mid_x;
            my[k] = tmp_segs[k].mid_y;
            ln[k] = tmp_segs[k].len_norm;
            dxn[k] = tmp_segs[k].dx_norm;
            dyn[k] = tmp_segs[k].dy_norm;
            tm4[k] = tmp_segs[k].type_minus_4;
        }
    }
    asset->lazy_cell_soa[grid_idx] = dst;
    __atomic_store_n(&asset->lazy_cell_count_p1[grid_idx], filled + 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&asset->lazy_mutex);
    *out_count = filled;
    return dst;
}

static inline const float *map_asset_get_cell_segs_soa(MapAsset *asset, int grid_idx, int *out_count) {
    int cnt_p1 = __atomic_load_n(&asset->lazy_cell_count_p1[grid_idx], __ATOMIC_ACQUIRE);
    if (__builtin_expect(cnt_p1 > 0, 1)) {
        *out_count = cnt_p1 - 1;
        return asset->lazy_cell_soa[grid_idx];
    }
    return map_asset_populate_cell_segs_soa(asset, grid_idx, out_count);
}

#if BBX_HAVE_X86_SIMD
BBX_DRIVE_TARGET_AVX512 static void bbx_drive_write_road_obs_avx512(
    float *dst,
    const float *soa,
    int list_size,
    float ex0,
    float ey0,
    float cos_heading,
    float sin_heading,
    float width_norm) {
    const float *mx = soa;
    const float *my = soa + list_size;
    const float *ln = soa + 2 * list_size;
    const float *dxn = soa + 3 * list_size;
    const float *dyn = soa + 4 * list_size;
    const float *tm4 = soa + 5 * list_size;

    const __m512 vex = _mm512_set1_ps(ex0);
    const __m512 vey = _mm512_set1_ps(ey0);
    const __m512 vc = _mm512_set1_ps(cos_heading);
    const __m512 vs = _mm512_set1_ps(sin_heading);
    const __m512 v002 = _mm512_set1_ps(0.02f);
    const __m512 vw = _mm512_set1_ps(width_norm);
    const __m512i vsign_i = _mm512_set1_epi32((int)0x80000000u);
    const __m512 vzero = _mm512_setzero_ps();

    int k = 0;
    for (; k + 16 <= list_size; k += 16, dst += 112) {
        __m512 vrx = _mm512_sub_ps(_mm512_loadu_ps(mx + k), vex);
        __m512 vry = _mm512_sub_ps(_mm512_loadu_ps(my + k), vey);
        __m512 v0 = _mm512_mul_ps(_mm512_add_ps(_mm512_mul_ps(vrx, vc), _mm512_mul_ps(vry, vs)), v002);
        __m512 vneg_rx = _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(vrx), vsign_i));
        __m512 v1 = _mm512_mul_ps(_mm512_add_ps(_mm512_mul_ps(vneg_rx, vs), _mm512_mul_ps(vry, vc)), v002);
        __m512 v2 = _mm512_loadu_ps(ln + k);
        __m512 vdx = _mm512_loadu_ps(dxn + k);
        __m512 vdy = _mm512_loadu_ps(dyn + k);
        __m512 v4 = _mm512_add_ps(_mm512_mul_ps(vdx, vc), _mm512_mul_ps(vdy, vs));
        __m512 vneg_dx = _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(vdx), vsign_i));
        __m512 v5 = _mm512_add_ps(_mm512_mul_ps(vneg_dx, vs), _mm512_mul_ps(vdy, vc));
        __m512 v6 = _mm512_loadu_ps(tm4 + k);

        __m512 t0 = _mm512_unpacklo_ps(v0, v1);
        __m512 t1 = _mm512_unpackhi_ps(v0, v1);
        __m512 t2 = _mm512_unpacklo_ps(v2, vw);
        __m512 t3 = _mm512_unpackhi_ps(v2, vw);
        __m512 t4 = _mm512_unpacklo_ps(v4, v5);
        __m512 t5 = _mm512_unpackhi_ps(v4, v5);
        __m512 t6 = _mm512_unpacklo_ps(v6, vzero);
        __m512 t7 = _mm512_unpackhi_ps(v6, vzero);

        __m512 s0 = _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
        __m512 s1 = _mm512_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
        __m512 s2 = _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
        __m512 s3 = _mm512_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
        __m512 s4 = _mm512_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
        __m512 s5 = _mm512_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
        __m512 s6 = _mm512_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
        __m512 s7 = _mm512_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

        __m256 a0 = _mm512_castps512_ps256(s0), b0 = _mm512_castps512_ps256(s4);
        __m256 a1 = _mm512_castps512_ps256(s1), b1 = _mm512_castps512_ps256(s5);
        __m256 a2 = _mm512_castps512_ps256(s2), b2 = _mm512_castps512_ps256(s6);
        __m256 a3 = _mm512_castps512_ps256(s3), b3 = _mm512_castps512_ps256(s7);

        // Emit segments 0..7 in strictly ascending order so each 8-float store overwrites the previous trailing 0
        _mm256_storeu_ps(dst + 0,  _mm256_permute2f128_ps(a0, b0, 0x20));
        _mm256_storeu_ps(dst + 7,  _mm256_permute2f128_ps(a1, b1, 0x20));
        _mm256_storeu_ps(dst + 14, _mm256_permute2f128_ps(a2, b2, 0x20));
        _mm256_storeu_ps(dst + 21, _mm256_permute2f128_ps(a3, b3, 0x20));
        _mm256_storeu_ps(dst + 28, _mm256_permute2f128_ps(a0, b0, 0x31));
        _mm256_storeu_ps(dst + 35, _mm256_permute2f128_ps(a1, b1, 0x31));
        _mm256_storeu_ps(dst + 42, _mm256_permute2f128_ps(a2, b2, 0x31));
        _mm256_storeu_ps(dst + 49, _mm256_permute2f128_ps(a3, b3, 0x31));

        __m256 c0 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s0), 1));
        __m256 d0 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s4), 1));
        __m256 c1 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s1), 1));
        __m256 d1 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s5), 1));
        __m256 c2 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s2), 1));
        __m256 d2 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s6), 1));
        __m256 c3 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s3), 1));
        __m256 d3 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(s7), 1));

        _mm256_storeu_ps(dst + 56,  _mm256_permute2f128_ps(c0, d0, 0x20));
        _mm256_storeu_ps(dst + 63,  _mm256_permute2f128_ps(c1, d1, 0x20));
        _mm256_storeu_ps(dst + 70,  _mm256_permute2f128_ps(c2, d2, 0x20));
        _mm256_storeu_ps(dst + 77,  _mm256_permute2f128_ps(c3, d3, 0x20));
        _mm256_storeu_ps(dst + 84,  _mm256_permute2f128_ps(c0, d0, 0x31));
        _mm256_storeu_ps(dst + 91,  _mm256_permute2f128_ps(c1, d1, 0x31));
        _mm256_storeu_ps(dst + 98,  _mm256_permute2f128_ps(c2, d2, 0x31));
        __m256 r15 = _mm256_permute2f128_ps(c3, d3, 0x31);
        __m128 r15_lo = _mm256_castps256_ps128(r15);
        __m128 r15_hi = _mm256_extractf128_ps(r15, 1);
        _mm_storeu_ps(dst + 105, r15_lo);
        _mm_storel_pi((__m64 *)(dst + 109), r15_hi);
        dst[111] = _mm_cvtss_f32(_mm_movehl_ps(r15_hi, r15_hi));
    }
    if (k + 8 <= list_size) {
        const __m256 vex2 = _mm256_set1_ps(ex0);
        const __m256 vey2 = _mm256_set1_ps(ey0);
        const __m256 vc2 = _mm256_set1_ps(cos_heading);
        const __m256 vs2 = _mm256_set1_ps(sin_heading);
        const __m256 v002_2 = _mm256_set1_ps(0.02f);
        const __m256 vw2 = _mm256_set1_ps(width_norm);
        const __m256 vsign2 = _mm256_set1_ps(-0.0f);
        const __m256 vzero2 = _mm256_setzero_ps();
        __m256 vrx = _mm256_sub_ps(_mm256_loadu_ps(mx + k), vex2);
        __m256 vry = _mm256_sub_ps(_mm256_loadu_ps(my + k), vey2);
        __m256 v0 = _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(vrx, vc2), _mm256_mul_ps(vry, vs2)), v002_2);
        __m256 vneg_rx = _mm256_xor_ps(vrx, vsign2);
        __m256 v1 = _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(vneg_rx, vs2), _mm256_mul_ps(vry, vc2)), v002_2);
        __m256 v2 = _mm256_loadu_ps(ln + k);
        __m256 vdx = _mm256_loadu_ps(dxn + k);
        __m256 vdy = _mm256_loadu_ps(dyn + k);
        __m256 v4 = _mm256_add_ps(_mm256_mul_ps(vdx, vc2), _mm256_mul_ps(vdy, vs2));
        __m256 vneg_dx = _mm256_xor_ps(vdx, vsign2);
        __m256 v5 = _mm256_add_ps(_mm256_mul_ps(vneg_dx, vs2), _mm256_mul_ps(vdy, vc2));
        __m256 v6 = _mm256_loadu_ps(tm4 + k);
        __m256 t0 = _mm256_unpacklo_ps(v0, v1), t1 = _mm256_unpackhi_ps(v0, v1);
        __m256 t2 = _mm256_unpacklo_ps(v2, vw2), t3 = _mm256_unpackhi_ps(v2, vw2);
        __m256 t4 = _mm256_unpacklo_ps(v4, v5), t5 = _mm256_unpackhi_ps(v4, v5);
        __m256 t6 = _mm256_unpacklo_ps(v6, vzero2), t7 = _mm256_unpackhi_ps(v6, vzero2);
        __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
        __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
        __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
        __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));
        _mm256_storeu_ps(dst + 0,  _mm256_permute2f128_ps(s0, s4, 0x20));
        _mm256_storeu_ps(dst + 7,  _mm256_permute2f128_ps(s1, s5, 0x20));
        _mm256_storeu_ps(dst + 14, _mm256_permute2f128_ps(s2, s6, 0x20));
        _mm256_storeu_ps(dst + 21, _mm256_permute2f128_ps(s3, s7, 0x20));
        _mm256_storeu_ps(dst + 28, _mm256_permute2f128_ps(s0, s4, 0x31));
        _mm256_storeu_ps(dst + 35, _mm256_permute2f128_ps(s1, s5, 0x31));
        _mm256_storeu_ps(dst + 42, _mm256_permute2f128_ps(s2, s6, 0x31));
        __m256 r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
        __m128 r7_lo = _mm256_castps256_ps128(r7);
        __m128 r7_hi = _mm256_extractf128_ps(r7, 1);
        _mm_storeu_ps(dst + 49, r7_lo);
        _mm_storel_pi((__m64 *)(dst + 53), r7_hi);
        dst[55] = _mm_cvtss_f32(_mm_movehl_ps(r7_hi, r7_hi));
        k += 8;
        dst += 56;
    }
    for (; k < list_size; k++, dst += 7) {
        float rel_x = mx[k] - ex0;
        float rel_y = my[k] - ey0;
        dst[0] = (rel_x * cos_heading + rel_y * sin_heading) * 0.02f;
        dst[1] = (-rel_x * sin_heading + rel_y * cos_heading) * 0.02f;
        dst[2] = ln[k];
        dst[3] = width_norm;
        dst[4] = dxn[k] * cos_heading + dyn[k] * sin_heading;
        dst[5] = -dxn[k] * sin_heading + dyn[k] * cos_heading;
        dst[6] = tm4[k];
    }
}

BBX_DRIVE_TARGET_AVX512 static void bbx_drive_stream_obs_row_avx512(
    float *dst,
    float *src,
    int n,
    int zero_from) {
    if (zero_from > n) zero_from = n;
    uintptr_t addr = (uintptr_t)dst;
    if ((addr & 3u) != 0u) {
        if (zero_from > 0) memcpy(dst, src, (size_t)zero_from * sizeof(float));
        if (zero_from < n) memset(dst + zero_from, 0, (size_t)(n - zero_from) * sizeof(float));
        return;
    }
    if (zero_from < n) {
        int z_end = zero_from + 16;
        if (z_end > n) z_end = n;
        for (int z = zero_from; z < z_end; z++) src[z] = 0.0f;
    }
    int head = (int)(((64u - (addr & 63u)) & 63u) >> 2);
    if (head > n) head = n;
    for (int i = 0; i < head; i++) {
        dst[i] = (i < zero_from) ? src[i] : 0.0f;
    }
    int i = head;
    for (; i < zero_from && i + 16 <= n; i += 16) {
        _mm512_stream_ps(dst + i, _mm512_loadu_ps(src + i));
    }
    const __m512 vzero = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        _mm512_stream_ps(dst + i, vzero);
    }
    for (; i < n; i++) {
        dst[i] = (i < zero_from) ? src[i] : 0.0f;
    }
}

BBX_DRIVE_TARGET_AVX2 static void bbx_drive_stream_obs_row_avx2(
    float *dst,
    float *src,
    int n,
    int zero_from) {
    if (zero_from > n) zero_from = n;
    uintptr_t addr = (uintptr_t)dst;
    if ((addr & 3u) != 0u) {
        if (zero_from > 0) memcpy(dst, src, (size_t)zero_from * sizeof(float));
        if (zero_from < n) memset(dst + zero_from, 0, (size_t)(n - zero_from) * sizeof(float));
        return;
    }
    if (zero_from < n) {
        int z_end = zero_from + 8;
        if (z_end > n) z_end = n;
        for (int z = zero_from; z < z_end; z++) src[z] = 0.0f;
    }
    int head = (int)(((32u - (addr & 31u)) & 31u) >> 2);
    if (head > n) head = n;
    for (int i = 0; i < head; i++) {
        dst[i] = (i < zero_from) ? src[i] : 0.0f;
    }
    int i = head;
    for (; i < zero_from && i + 8 <= n; i += 8) {
        _mm256_stream_ps(dst + i, _mm256_loadu_ps(src + i));
    }
    const __m256 vzero = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        _mm256_stream_ps(dst + i, vzero);
    }
    for (; i < n; i++) {
        dst[i] = (i < zero_from) ? src[i] : 0.0f;
    }
}

BBX_DRIVE_TARGET_AVX2 static void bbx_drive_write_road_obs_avx2(
    float *dst,
    const float *soa,
    int list_size,
    float ex0,
    float ey0,
    float cos_heading,
    float sin_heading,
    float width_norm) {
    const float *mx = soa;
    const float *my = soa + list_size;
    const float *ln = soa + 2 * list_size;
    const float *dxn = soa + 3 * list_size;
    const float *dyn = soa + 4 * list_size;
    const float *tm4 = soa + 5 * list_size;

    const __m256 vex = _mm256_set1_ps(ex0);
    const __m256 vey = _mm256_set1_ps(ey0);
    const __m256 vc = _mm256_set1_ps(cos_heading);
    const __m256 vs = _mm256_set1_ps(sin_heading);
    const __m256 v002 = _mm256_set1_ps(0.02f);
    const __m256 vw = _mm256_set1_ps(width_norm);
    const __m256 vsign = _mm256_set1_ps(-0.0f);
    const __m256 vzero = _mm256_setzero_ps();

    int k = 0;
    for (; k + 8 <= list_size; k += 8, dst += 56) {
        __m256 vrx = _mm256_sub_ps(_mm256_loadu_ps(mx + k), vex);
        __m256 vry = _mm256_sub_ps(_mm256_loadu_ps(my + k), vey);
        __m256 v0 = _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(vrx, vc), _mm256_mul_ps(vry, vs)), v002);
        __m256 vneg_rx = _mm256_xor_ps(vrx, vsign);
        __m256 v1 = _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(vneg_rx, vs), _mm256_mul_ps(vry, vc)), v002);
        __m256 v2 = _mm256_loadu_ps(ln + k);
        __m256 vdx = _mm256_loadu_ps(dxn + k);
        __m256 vdy = _mm256_loadu_ps(dyn + k);
        __m256 v4 = _mm256_add_ps(_mm256_mul_ps(vdx, vc), _mm256_mul_ps(vdy, vs));
        __m256 vneg_dx = _mm256_xor_ps(vdx, vsign);
        __m256 v5 = _mm256_add_ps(_mm256_mul_ps(vneg_dx, vs), _mm256_mul_ps(vdy, vc));
        __m256 v6 = _mm256_loadu_ps(tm4 + k);

        __m256 t0 = _mm256_unpacklo_ps(v0, v1);
        __m256 t1 = _mm256_unpackhi_ps(v0, v1);
        __m256 t2 = _mm256_unpacklo_ps(v2, vw);
        __m256 t3 = _mm256_unpackhi_ps(v2, vw);
        __m256 t4 = _mm256_unpacklo_ps(v4, v5);
        __m256 t5 = _mm256_unpackhi_ps(v4, v5);
        __m256 t6 = _mm256_unpacklo_ps(v6, vzero);
        __m256 t7 = _mm256_unpackhi_ps(v6, vzero);

        __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
        __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
        __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
        __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

        __m256 r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
        __m256 r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
        __m256 r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
        __m256 r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
        __m256 r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
        __m256 r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
        __m256 r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
        __m256 r7 = _mm256_permute2f128_ps(s3, s7, 0x31);

        _mm256_storeu_ps(dst + 0,  r0);
        _mm256_storeu_ps(dst + 7,  r1);
        _mm256_storeu_ps(dst + 14, r2);
        _mm256_storeu_ps(dst + 21, r3);
        _mm256_storeu_ps(dst + 28, r4);
        _mm256_storeu_ps(dst + 35, r5);
        _mm256_storeu_ps(dst + 42, r6);
        __m128 r7_lo = _mm256_castps256_ps128(r7);
        __m128 r7_hi = _mm256_extractf128_ps(r7, 1);
        _mm_storeu_ps(dst + 49, r7_lo);
        _mm_storel_pi((__m64 *)(dst + 53), r7_hi);
        dst[55] = _mm_cvtss_f32(_mm_movehl_ps(r7_hi, r7_hi));
    }
    for (; k < list_size; k++, dst += 7) {
        float rel_x = mx[k] - ex0;
        float rel_y = my[k] - ey0;
        dst[0] = (rel_x * cos_heading + rel_y * sin_heading) * 0.02f;
        dst[1] = (-rel_x * sin_heading + rel_y * cos_heading) * 0.02f;
        dst[2] = ln[k];
        dst[3] = width_norm;
        dst[4] = dxn[k] * cos_heading + dyn[k] * sin_heading;
        dst[5] = -dxn[k] * sin_heading + dyn[k] * cos_heading;
        dst[6] = tm4[k];
    }
}

BBX_DRIVE_TARGET_AVX2 static int bbx_drive_collect_partners_avx2(
    const float *actor_x,
    const float *actor_y,
    const int *actor_indices,
    int valid_actor_count,
    int ego_ent_idx,
    float ex0,
    float ey0,
    int *out_slots,
    float *out_dists) {
    const __m256 vex = _mm256_set1_ps(ex0);
    const __m256 vey = _mm256_set1_ps(ey0);
    const __m256 vlim = _mm256_set1_ps(2500.0f);
    int num_candidates = 0;
    int a = 0;
    for (; a + 8 <= valid_actor_count; a += 8) {
        __m256 vdx = _mm256_sub_ps(_mm256_loadu_ps(actor_x + a), vex);
        __m256 vdy = _mm256_sub_ps(_mm256_loadu_ps(actor_y + a), vey);
        __m256 vd2 = _mm256_add_ps(_mm256_mul_ps(vdx, vdx), _mm256_mul_ps(vdy, vdy));
        uint32_t m = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(vd2, vlim, _CMP_LE_OQ));
        if (m) {
            float d2_buf[8];
            _mm256_storeu_ps(d2_buf, vd2);
            while (m) {
                int bit = __builtin_ctz(m);
                m &= m - 1u;
                int slot = a + bit;
                if (actor_indices[slot] == ego_ent_idx) continue;
                out_slots[num_candidates] = slot;
                out_dists[num_candidates] = d2_buf[bit];
                num_candidates++;
            }
        }
    }
    for (; a < valid_actor_count; a++) {
        if (actor_indices[a] == ego_ent_idx) continue;
        float dx = actor_x[a] - ex0;
        float dy = actor_y[a] - ey0;
        float dist_sq = dx * dx + dy * dy;
        if (!(dist_sq <= 2500.0f)) continue;
        out_slots[num_candidates] = a;
        out_dists[num_candidates] = dist_sq;
        num_candidates++;
    }
    return num_candidates;
}

BBX_DRIVE_TARGET_AVX512 static int bbx_drive_collect_partners_avx512(
    const float *actor_x,
    const float *actor_y,
    const int *actor_indices,
    int valid_actor_count,
    int ego_ent_idx,
    float ex0,
    float ey0,
    int *out_slots,
    float *out_dists) {
    const __m512 vex = _mm512_set1_ps(ex0);
    const __m512 vey = _mm512_set1_ps(ey0);
    const __m512 vlim = _mm512_set1_ps(2500.0f);
    int num_candidates = 0;
    int a = 0;
    for (; a + 16 <= valid_actor_count; a += 16) {
        __m512 vdx = _mm512_sub_ps(_mm512_loadu_ps(actor_x + a), vex);
        __m512 vdy = _mm512_sub_ps(_mm512_loadu_ps(actor_y + a), vey);
        __m512 vd2 = _mm512_add_ps(_mm512_mul_ps(vdx, vdx), _mm512_mul_ps(vdy, vdy));
        uint32_t m = (uint32_t)_mm512_cmp_ps_mask(vd2, vlim, _CMP_LE_OQ);
        if (m) {
            float d2_buf[16];
            _mm512_storeu_ps(d2_buf, vd2);
            while (m) {
                int bit = __builtin_ctz(m);
                m &= m - 1u;
                int slot = a + bit;
                if (actor_indices[slot] == ego_ent_idx) continue;
                out_slots[num_candidates] = slot;
                out_dists[num_candidates] = d2_buf[bit];
                num_candidates++;
            }
        }
    }
    for (; a < valid_actor_count; a++) {
        if (actor_indices[a] == ego_ent_idx) continue;
        float dx = actor_x[a] - ex0;
        float dy = actor_y[a] - ey0;
        float dist_sq = dx * dx + dy * dy;
        if (!(dist_sq <= 2500.0f)) continue;
        out_slots[num_candidates] = a;
        out_dists[num_candidates] = dist_sq;
        num_candidates++;
    }
    return num_candidates;
}
#endif

void compute_observations(Drive *env) {
    if (!env->observations) return;
    map_asset_ensure_obs(env);
    int ego_dim = (env->dynamics_model == JERK || env->emit_jerk_ego_obs) ? EGO_FEATURES_JERK : EGO_FEATURES_CLASSIC;
    int extra = env->include_global_state ? GLOBAL_STATE_FEATURES : 0;
    int creward_dim = env->reward_conditioning ? CREWARD_FEATURES : 0;
    int max_obs = ego_dim + PARTNER_FEATURES * env->max_obs_partners + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS + creward_dim + extra;
    float (*observations)[max_obs] = (float (*)[max_obs])env->observations;
    const float width_norm = 0.1f / MAX_ROAD_SCALE;
    MapAsset *asset = env->map_asset;
    const int num_cells = env->grid_map->grid_cols * env->grid_map->grid_rows;
    const int use_avx512 = bbx_drive_has_avx512();
    const int use_avx2 = bbx_drive_has_avx2();
    (void)use_avx512;
    (void)use_avx2;

    // Pack valid actor state once in O(num_actors) into L1-resident contiguous arrays
    // (stack fast-path for <= MAX_AGENTS, exact heap fallback when num_actors > MAX_AGENTS).
    float actor_x_stk[MAX_AGENTS];
    float actor_y_stk[MAX_AGENTS];
    float actor_hx_stk[MAX_AGENTS];
    float actor_hy_stk[MAX_AGENTS];
    float actor_w_norm_stk[MAX_AGENTS];
    float actor_l_norm_stk[MAX_AGENTS];
    float actor_speed_norm_stk[MAX_AGENTS];
    float actor_type_f_stk[MAX_AGENTS];
    int actor_indices_stk[MAX_AGENTS];
    int active_actor_slot_stk[MAX_AGENTS];
    int cand_slot_stk[MAX_AGENTS];
    float cand_dist_stk[MAX_AGENTS];

    const int act_cnt = env->active_agent_count;
    const int cap_actors = (env->num_actors > MAX_AGENTS) ? env->num_actors : MAX_AGENTS;
    void *actor_heap = NULL;
    float *actor_x = actor_x_stk;
    float *actor_y = actor_y_stk;
    float *actor_hx = actor_hx_stk;
    float *actor_hy = actor_hy_stk;
    float *actor_w_norm = actor_w_norm_stk;
    float *actor_l_norm = actor_l_norm_stk;
    float *actor_speed_norm = actor_speed_norm_stk;
    float *actor_type_f = actor_type_f_stk;
    int *actor_indices = actor_indices_stk;
    int *active_actor_slot = active_actor_slot_stk;
    int *cand_slot = cand_slot_stk;
    float *cand_dist = cand_dist_stk;
    int actor_cap_eff = MAX_AGENTS;
    if (env->num_actors > MAX_AGENTS) {
        size_t ncap = (size_t)cap_actors;
        size_t bytes = ncap * (9 * sizeof(float) + 3 * sizeof(int));
        actor_heap = malloc(bytes);
        if (actor_heap) {
            float *fp = (float *)actor_heap;
            actor_x = fp; fp += ncap;
            actor_y = fp; fp += ncap;
            actor_hx = fp; fp += ncap;
            actor_hy = fp; fp += ncap;
            actor_w_norm = fp; fp += ncap;
            actor_l_norm = fp; fp += ncap;
            actor_speed_norm = fp; fp += ncap;
            actor_type_f = fp; fp += ncap;
            cand_dist = fp; fp += ncap;
            int *ip = (int *)fp;
            actor_indices = ip; ip += ncap;
            active_actor_slot = ip; ip += ncap;
            cand_slot = ip;
            actor_cap_eff = cap_actors;
        }
    }

    int valid_actor_count = 0;
    float actor_min_x = INFINITY, actor_max_x = -INFINITY;
    float actor_min_y = INFINITY, actor_max_y = -INFINITY;
    for (int j = 0; j < env->num_actors && j < actor_cap_eff; j++) {
        if (j < act_cnt) active_actor_slot[j] = -1;
        int index = (j < act_cnt)
                        ? env->active_agent_indices[j]
                        : env->static_agent_indices[j - act_cnt];
        if (index == -1) continue;
        Entity *e = &env->entities[index];
        if (e->type > 3) {
            for (int r = j + 1; r < act_cnt && r < actor_cap_eff; r++) active_actor_slot[r] = -1;
            break;
        }
        if (e->x == INVALID_POSITION || e->removed || e->respawn_timestep != -1) continue;
        float smag = sqrtf(e->vx * e->vx + e->vy * e->vy);
        float vdot = e->vx * e->heading_x + e->vy * e->heading_y;
        if (j < act_cnt) active_actor_slot[j] = valid_actor_count;
        float axj = e->x;
        float ayj = e->y;
        if (axj < actor_min_x) actor_min_x = axj;
        if (axj > actor_max_x) actor_max_x = axj;
        if (ayj < actor_min_y) actor_min_y = ayj;
        if (ayj > actor_max_y) actor_max_y = ayj;
        actor_indices[valid_actor_count] = index;
        actor_x[valid_actor_count] = axj;
        actor_y[valid_actor_count] = ayj;
        actor_hx[valid_actor_count] = e->heading_x;
        actor_hy[valid_actor_count] = e->heading_y;
        actor_w_norm[valid_actor_count] = e->width / MAX_VEH_WIDTH;
        actor_l_norm[valid_actor_count] = e->length / MAX_VEH_LEN;
        actor_speed_norm[valid_actor_count] = copysignf(smag, vdot) / MAX_SPEED;
        actor_type_f[valid_actor_count] = (float)e->type;
        valid_actor_count++;
    }

    int i_start = 0;
    int i_end = act_cnt;
    if (env->obs_ego_only_idx >= 0 && env->obs_ego_only_idx < act_cnt) {
        int target_i = env->obs_ego_only_idx;
        int early_zero = 0;
        for (int p = 0; p < target_i; p++) {
            if (env->entities[env->active_agent_indices[p]].type > 3) {
                early_zero = 1;
                break;
            }
        }
        if (early_zero) {
            memset(&observations[target_i][0], 0, (size_t)max_obs * sizeof(float));
            if (actor_heap) free(actor_heap);
            return;
        }
        i_start = target_i;
        i_end = target_i + 1;
    }

#if BBX_HAVE_X86_SIMD
    const int use_stream = (env->obs_stream_stores && max_obs <= 1216 && (use_avx512 || use_avx2));
    float row_buf[1216] __attribute__((aligned(64)));
    int did_stream = 0;
#else
    const int use_stream = 0;
#endif

    for (int i = i_start; i < i_end; i++) {
        float *obs_dst = &observations[i][0];
        int ego_ent_idx = env->active_agent_indices[i];
        Entity *ego_entity = &env->entities[ego_ent_idx];
        if (ego_entity->type > 3) {
#if BBX_HAVE_X86_SIMD
            if (use_stream) {
                for (int r = i; r < i_end; r++) {
                    if (use_avx512) bbx_drive_stream_obs_row_avx512(&observations[r][0], row_buf, max_obs, 0);
                    else bbx_drive_stream_obs_row_avx2(&observations[r][0], row_buf, max_obs, 0);
                }
                did_stream = 1;
            } else
#endif
            {
                memset(&observations[i][0], 0, (size_t)(i_end - i) * max_obs * sizeof(float));
            }
            break;
        }
#if BBX_HAVE_X86_SIMD
        float *obs = use_stream ? row_buf : obs_dst;
#else
        float *obs = obs_dst;
#endif

        float cos_heading = ego_entity->heading_x;
        float sin_heading = ego_entity->heading_y;
        float ego_speed_norm;
        if (i < actor_cap_eff && active_actor_slot[i] >= 0) {
            ego_speed_norm = actor_speed_norm[active_actor_slot[i]];
        } else {
            float speed_magnitude = sqrtf(ego_entity->vx * ego_entity->vx + ego_entity->vy * ego_entity->vy);
            float v_dot_heading = ego_entity->vx * cos_heading + ego_entity->vy * sin_heading;
            ego_speed_norm = copysignf(speed_magnitude, v_dot_heading) / MAX_SPEED;
        }

        // Set goal distances
        float ex0 = ego_entity->x;
        float ey0 = ego_entity->y;
        float goal_x = ego_entity->goal_position_x - ex0;
        float goal_y = ego_entity->goal_position_y - ey0;

        // Rotate to ego vehicle's frame
        float rel_goal_x = goal_x * cos_heading + goal_y * sin_heading;
        float rel_goal_y = -goal_x * sin_heading + goal_y * cos_heading;

        obs[0] = rel_goal_x * 0.005f;
        obs[1] = rel_goal_y * 0.005f;
        obs[2] = ego_speed_norm;
        obs[3] = ego_entity->width / MAX_VEH_WIDTH;
        obs[4] = ego_entity->length / MAX_VEH_LEN;
        obs[5] = (ego_entity->collision_state > 0) ? 1.0f : 0.0f;

        if (env->dynamics_model == JERK || env->emit_jerk_ego_obs) {
            obs[6] = ego_entity->steering_angle / M_PI;
            // Asymmetric normalization for a_long to match action space
            obs[7] =
                (ego_entity->a_long < 0) ? ego_entity->a_long / (-JERK_LONG[0]) : ego_entity->a_long / JERK_LONG[3];
            obs[8] = ego_entity->a_lat / JERK_LAT[2];
            obs[9] = (ego_entity->respawn_timestep != -1) ? 1 : 0;
        } else {
            obs[6] = (ego_entity->respawn_timestep != -1) ? 1 : 0;
        }

        // Collect candidate partners with distances, then sort top max_obs_partners by distance
        int obs_idx = ego_dim;
        int num_candidates = 0;

        if (ego_entity->respawn_timestep == -1 && valid_actor_count > 0 &&
            !(ex0 < actor_min_x - 50.01f || ex0 > actor_max_x + 50.01f ||
              ey0 < actor_min_y - 50.01f || ey0 > actor_max_y + 50.01f)) {
#if BBX_HAVE_X86_SIMD
            if (use_avx512 && valid_actor_count >= 16) {
                num_candidates = bbx_drive_collect_partners_avx512(
                    actor_x, actor_y, actor_indices, valid_actor_count,
                    ego_ent_idx, ex0, ey0, cand_slot, cand_dist);
            } else if (use_avx2 && valid_actor_count >= 8) {
                num_candidates = bbx_drive_collect_partners_avx2(
                    actor_x, actor_y, actor_indices, valid_actor_count,
                    ego_ent_idx, ex0, ey0, cand_slot, cand_dist);
            } else
#endif
            {
                for (int a_slot = 0; a_slot < valid_actor_count; a_slot++) {
                    if (actor_indices[a_slot] == ego_ent_idx) continue;
                    float dx = actor_x[a_slot] - ex0;
                    float dy = actor_y[a_slot] - ey0;
                    float dist_sq = dx * dx + dy * dy;
                    if (!(dist_sq <= 2500.0f)) continue;
                    cand_slot[num_candidates] = a_slot;
                    cand_dist[num_candidates] = dist_sq;
                    num_candidates++;
                }
            }
        }

        // Stable top-K insertion sort by distance (exact tie order preserved)
        const int max_p = env->max_obs_partners;
        int limit = 0;
        for (int a = 0; a < num_candidates; a++) {
            int tmp_slot = cand_slot[a];
            float tmp_dist = cand_dist[a];
            if (limit < max_p) {
                int b = limit - 1;
                while (b >= 0 && cand_dist[b] > tmp_dist) {
                    cand_slot[b + 1] = cand_slot[b];
                    cand_dist[b + 1] = cand_dist[b];
                    b--;
                }
                cand_slot[b + 1] = tmp_slot;
                cand_dist[b + 1] = tmp_dist;
                limit++;
            } else if (max_p > 0 && tmp_dist < cand_dist[max_p - 1]) {
                int b = max_p - 2;
                while (b >= 0 && cand_dist[b] > tmp_dist) {
                    cand_slot[b + 1] = cand_slot[b];
                    cand_dist[b + 1] = cand_dist[b];
                    b--;
                }
                cand_slot[b + 1] = tmp_slot;
                cand_dist[b + 1] = tmp_dist;
            }
        }

        // Write the closest max_obs_partners into observation
        for (int c = 0; c < limit; c++) {
            int slot = cand_slot[c];
            float dx = actor_x[slot] - ex0;
            float dy = actor_y[slot] - ey0;
            float rel_x = dx * cos_heading + dy * sin_heading;
            float rel_y = -dx * sin_heading + dy * cos_heading;
            obs[obs_idx] = rel_x * 0.02f;
            obs[obs_idx + 1] = rel_y * 0.02f;
            obs[obs_idx + 2] = actor_w_norm[slot];
            obs[obs_idx + 3] = actor_l_norm[slot];
            float ohx = actor_hx[slot];
            float ohy = actor_hy[slot];
            obs[obs_idx + 4] = ohx * cos_heading + ohy * sin_heading;
            obs[obs_idx + 5] = ohy * cos_heading - ohx * sin_heading;
            obs[obs_idx + 6] = actor_speed_norm[slot];
            obs[obs_idx + 7] = actor_type_f[slot];
            obs_idx += PARTNER_FEATURES;
        }
        int partner_filled_end = obs_idx;
        int remaining_partner_obs = (max_p - limit) * PARTNER_FEATURES;
        // Map observations
        int grid_idx = getGridIndex(env, ex0, ey0);
        int list_size = 0;
        const float *soa = NULL;
        if (asset != NULL && grid_idx >= 0 && grid_idx < num_cells) {
            soa = map_asset_get_cell_segs_soa(asset, grid_idx, &list_size);
        }

        const int has_trailing_fields = (env->reward_conditioning || env->include_global_state);
        if (use_stream && !has_trailing_fields && asset != NULL && list_size == 0) {
            // Fast path: no roads and no trailing fields -> stream directly from row_buf[0..partner_filled_end) + vzero
#if BBX_HAVE_X86_SIMD
            if (use_avx512) bbx_drive_stream_obs_row_avx512(obs_dst, row_buf, max_obs, partner_filled_end);
            else bbx_drive_stream_obs_row_avx2(obs_dst, row_buf, max_obs, partner_filled_end);
            did_stream = 1;
#endif
            continue;
        }

        if (remaining_partner_obs > 0) {
            memset(&obs[obs_idx], 0, (size_t)remaining_partner_obs * sizeof(float));
        }
        obs_idx += remaining_partner_obs;

        if (asset != NULL && grid_idx >= 0 && grid_idx < num_cells) {
            if (list_size > 0) {
#if BBX_HAVE_X86_SIMD
                if (use_avx512 && list_size >= 16) {
                    bbx_drive_write_road_obs_avx512(
                        &obs[obs_idx], soa, list_size, ex0, ey0, cos_heading, sin_heading, width_norm);
                    obs_idx += list_size * 7;
                } else if (use_avx2 && list_size >= 8) {
                    bbx_drive_write_road_obs_avx2(
                        &obs[obs_idx], soa, list_size, ex0, ey0, cos_heading, sin_heading, width_norm);
                    obs_idx += list_size * 7;
                } else
#endif
                {
                    const float *mx = soa;
                    const float *my = soa + list_size;
                    const float *ln = soa + 2 * list_size;
                    const float *dxn = soa + 3 * list_size;
                    const float *dyn = soa + 4 * list_size;
                    const float *tm4 = soa + 5 * list_size;
                    for (int k = 0; k < list_size; k++) {
                        float rel_x = mx[k] - ex0;
                        float rel_y = my[k] - ey0;
                        obs[obs_idx]     = (rel_x * cos_heading + rel_y * sin_heading) * 0.02f;
                        obs[obs_idx + 1] = (-rel_x * sin_heading + rel_y * cos_heading) * 0.02f;
                        obs[obs_idx + 2] = ln[k];
                        obs[obs_idx + 3] = width_norm;
                        obs[obs_idx + 4] = dxn[k] * cos_heading + dyn[k] * sin_heading;
                        obs[obs_idx + 5] = -dxn[k] * sin_heading + dyn[k] * cos_heading;
                        obs[obs_idx + 6] = tm4[k];
                        obs_idx += 7;
                    }
                }
            }
        } else {
            GridMapEntity entity_list[MAX_ROAD_SEGMENT_OBSERVATIONS];
            list_size = get_neighbor_cache_entities(env, grid_idx, entity_list, MAX_ROAD_SEGMENT_OBSERVATIONS);
            for (int k = 0; k < list_size; k++) {
                int entity_idx = entity_list[k].entity_idx;
                int geometry_idx = entity_list[k].geometry_idx;
                if (entity_idx < 0 || entity_idx >= env->num_entities) continue;
                Entity *entity = &env->entities[entity_idx];
                if (geometry_idx < 0 || geometry_idx + 1 >= entity->array_size) continue;
                float start_x = entity->traj_x[geometry_idx];
                float start_y = entity->traj_y[geometry_idx];
                float end_x = entity->traj_x[geometry_idx + 1];
                float end_y = entity->traj_y[geometry_idx + 1];
                float mid_x = (start_x + end_x) / 2.0f;
                float mid_y = (start_y + end_y) / 2.0f;
                float rel_x = mid_x - ego_entity->x;
                float rel_y = mid_y - ego_entity->y;
                float length = relative_distance_2d(mid_x, mid_y, end_x, end_y);
                float dx = end_x - mid_x;
                float dy = end_y - mid_y;
                float dx_norm = dx;
                float dy_norm = dy;
                float hypot_val = sqrtf(dx * dx + dy * dy);
                if (hypot_val > 0.0f) {
                    dx_norm /= hypot_val;
                    dy_norm /= hypot_val;
                }
                obs[obs_idx] = (rel_x * cos_heading + rel_y * sin_heading) * 0.02f;
                obs[obs_idx + 1] = (-rel_x * sin_heading + rel_y * cos_heading) * 0.02f;
                obs[obs_idx + 2] = length / MAX_ROAD_SEGMENT_LENGTH;
                obs[obs_idx + 3] = width_norm;
                obs[obs_idx + 4] = dx_norm * cos_heading + dy_norm * sin_heading;
                obs[obs_idx + 5] = -dx_norm * sin_heading + dy_norm * cos_heading;
                obs[obs_idx + 6] = entity->type - 4.0f;
                obs_idx += 7;
            }
        }
        int road_filled_end = obs_idx;
        if (use_stream && !has_trailing_fields) {
#if BBX_HAVE_X86_SIMD
            if (use_avx512) bbx_drive_stream_obs_row_avx512(obs_dst, row_buf, max_obs, road_filled_end);
            else bbx_drive_stream_obs_row_avx2(obs_dst, row_buf, max_obs, road_filled_end);
            did_stream = 1;
#endif
            continue;
        }
        int remaining_obs = (MAX_ROAD_SEGMENT_OBSERVATIONS - list_size) * 7;
        if (remaining_obs > 0) {
            memset(&obs[obs_idx], 0, (size_t)remaining_obs * sizeof(float));
        }
        obs_idx += remaining_obs;

        // Creward conditioning features (Gigaflow paper S. 14), normalized to [-1, 1].
        if (env->reward_conditioning) {
            obs[obs_idx++] = 2.0f * (ego_entity->creward_delta_goal        -  2.0f)   / (12.0f    -  2.0f)    - 1.0f;
            obs[obs_idx++] = 2.0f *  ego_entity->creward_alpha_collision   /  3.0f                           - 1.0f;
            obs[obs_idx++] = 2.0f *  ego_entity->creward_alpha_boundary    /  3.0f                           - 1.0f;
            obs[obs_idx++] = 2.0f *  ego_entity->creward_alpha_comfort     /  0.1f                           - 1.0f;
            obs[obs_idx++] = 2.0f * (ego_entity->creward_alpha_l_align     -  2.5e-4f) / (2.5e-2f - 2.5e-4f) - 1.0f;
            obs[obs_idx++] = 2.0f *  ego_entity->creward_alpha_vel_align   /  1.0f                           - 1.0f;
            obs[obs_idx++] = 2.0f * (ego_entity->creward_alpha_l_center    -  2.5e-4f) / (7.5e-3f - 2.5e-4f) - 1.0f;
            obs[obs_idx++] = 2.0f *  ego_entity->creward_alpha_center_bias;                                    // [-0.5,0.5] -> [-1,1]
            obs[obs_idx++] = 2.0f * (ego_entity->creward_alpha_reverse     -  2.5e-4f) / (7.5e-3f - 2.5e-4f) - 1.0f;
            obs[obs_idx++] = 2.0f * (ego_entity->creward_goal_speed        -  3.0f)    / (30.0f   -  3.0f)   - 1.0f;
        }

        // Append absolute global state for SMART reference model (SPACeR KL)
        if (env->include_global_state) {
            obs[obs_idx]     = ego_entity->x;
            obs[obs_idx + 1] = ego_entity->y;
            obs[obs_idx + 2] = ego_entity->heading_x;
            obs[obs_idx + 3] = ego_entity->heading_y;
            obs[obs_idx + 4] = ego_entity->vx;
            obs[obs_idx + 5] = ego_entity->vy;
            obs[obs_idx + 6] = (float)env->map_id;
        }
#if BBX_HAVE_X86_SIMD
        if (use_stream) {
            if (use_avx512) bbx_drive_stream_obs_row_avx512(obs_dst, row_buf, max_obs, max_obs);
            else bbx_drive_stream_obs_row_avx2(obs_dst, row_buf, max_obs, max_obs);
            did_stream = 1;
        }
#endif
    }
#if BBX_HAVE_X86_SIMD
    if (did_stream) {
        _mm_sfence();
    }
#endif
    if (actor_heap) {
        free(actor_heap);
    }
}

void sample_new_goal(Drive *env, int agent_idx) {
    // Samples a new goal position based on the existing road lane points (exact)
    Entity *agent = &env->entities[agent_idx];
    float ax = agent->x;
    float ay = agent->y;
    float hx = agent->heading_x;
    float hy = agent->heading_y;
    float target = env->goal_target_distance;
    float best_x = ax;
    float best_y = ay;
    float best_distance_error = 1e30f;
    float min_d2_ok = 0.0f;
    float max_d2_ok = INFINITY;

    const MapAsset *asset = env->map_asset;
    if (asset != NULL && asset->all_lanes_ge2 && asset->lane_ent_indices != NULL) {
        const int n_lanes = asset->num_lanes;
        const int *l_idx = asset->lane_ent_indices;
        const float *l_bb = asset->lane_aabb;
        for (int li = 0; li < n_lanes; li++) {
            if (best_distance_error < 1e29f) {
                const float *bb = l_bb + li * 4;
                // Quick reject if entire lane AABB is behind agent or outside distance annulus
                float cx_max = (hx >= 0.0f) ? (bb[1] - ax) : (bb[0] - ax);
                float cy_max = (hy >= 0.0f) ? (bb[3] - ay) : (bb[2] - ay);
                if (cx_max * hx + cy_max * hy <= 0.0f) continue;
                float dmin_x = (ax < bb[0]) ? (bb[0] - ax) : ((ax > bb[1]) ? (ax - bb[1]) : 0.0f);
                float dmin_y = (ay < bb[2]) ? (bb[2] - ay) : ((ay > bb[3]) ? (ay - bb[3]) : 0.0f);
                if (dmin_x * dmin_x + dmin_y * dmin_y > max_d2_ok) continue;
                float dmax_x = fmaxf(fabsf(bb[0] - ax), fabsf(bb[1] - ax));
                float dmax_y = fmaxf(fabsf(bb[2] - ay), fabsf(bb[3] - ay));
                if (dmax_x * dmax_x + dmax_y * dmax_y < min_d2_ok) continue;
            }
            Entity *lane = &env->entities[l_idx[li]];
            const float *tx = lane->traj_x;
            const float *ty = lane->traj_y;
            const int asz = lane->array_size;
            for (int j = 0; j < asz; j++) {
                float to_point_x = tx[j] - ax;
                float to_point_y = ty[j] - ay;
                float dot = to_point_x * hx + to_point_y * hy;
                if (dot <= 0.0f) continue;
                float d2 = to_point_x * to_point_x + to_point_y * to_point_y;
                if (d2 < min_d2_ok || d2 > max_d2_ok) continue;
                float distance = sqrtf(d2);
                float distance_error = fabsf(distance - target);
                if (distance_error < best_distance_error) {
                    best_distance_error = distance_error;
                    best_x = tx[j];
                    best_y = ty[j];
                    float d_lo = target - best_distance_error - 1e-3f;
                    float d_hi = target + best_distance_error + 1e-3f;
                    min_d2_ok = (d_lo > 0.0f) ? (d_lo * d_lo) : 0.0f;
                    max_d2_ok = (d_hi > 0.0f) ? (d_hi * d_hi) : 0.0f;
                }
            }
        }
    } else {
        for (int i = env->num_objects; i < env->num_entities; i++) {
            if (env->entities[i].type != ROAD_LANE) continue;
            Entity *lane = &env->entities[i];
            for (int j = 0; j < lane->array_size; j++) {
                float point_x = lane->traj_x[j];
                float point_y = lane->traj_y[j];
                float to_point_x = point_x - ax;
                float to_point_y = point_y - ay;
                float dot = to_point_x * hx + to_point_y * hy;
                if (dot <= 0.0f) continue;
                float d2 = to_point_x * to_point_x + to_point_y * to_point_y;
                if (d2 < min_d2_ok || d2 > max_d2_ok) continue;
                float distance = sqrtf(d2);
                float distance_error = fabsf(distance - target);
                if (distance_error < best_distance_error) {
                    best_distance_error = distance_error;
                    best_x = point_x;
                    best_y = point_y;
                    float d_lo = target - best_distance_error - 1e-3f;
                    float d_hi = target + best_distance_error + 1e-3f;
                    min_d2_ok = (d_lo > 0.0f) ? (d_lo * d_lo) : 0.0f;
                    max_d2_ok = (d_hi > 0.0f) ? (d_hi * d_hi) : 0.0f;
                }
            }
        }
    }

    // If no valid goal found, use another agent's initial goal
    if (best_distance_error >= 1e30f && env->active_agent_count > 1) {
        int other_idx = env->active_agent_indices[(agent_idx + 1) % env->active_agent_count];
        best_x = env->entities[other_idx].init_goal_x;
        best_y = env->entities[other_idx].init_goal_y;
    }

    agent->goal_position_x = best_x;
    agent->goal_position_y = best_y;
    agent->goals_sampled_this_episode += 1;
}

static inline float frand01(void);  // forward decl (defined later)

// Walk `lane` from its closest point to the agent in the direction of the
// agent's heading, accumulate arc-length up to env->goal_target_distance.
// Guarantees the returned (gx, gy) is strictly ahead of the agent
// (dot with heading > 0); returns 0 if the lane has no such forward point.
static int walk_lane_ahead(Drive *env, Entity *agent, Entity *lane,
                           float *gx, float *gy) {
    if (lane->array_size < 2) return 0;

    int j0 = 0;
    float best_d2 = 1e30f;
    for (int j = 0; j < lane->array_size; j++) {
        float dx = lane->traj_x[j] - agent->x;
        float dy = lane->traj_y[j] - agent->y;
        float d2 = dx * dx + dy * dy;
        if (d2 < best_d2) { best_d2 = d2; j0 = j; }
    }

    // Direction along the polyline that moves us forward (ahead of agent).
    // Try both neighbors of j0; pick whichever is more forward.
    float ahead_plus = -1e30f, ahead_minus = -1e30f;
    if (j0 + 1 < lane->array_size) {
        float dx = lane->traj_x[j0 + 1] - agent->x;
        float dy = lane->traj_y[j0 + 1] - agent->y;
        ahead_plus = dx * agent->heading_x + dy * agent->heading_y;
    }
    if (j0 - 1 >= 0) {
        float dx = lane->traj_x[j0 - 1] - agent->x;
        float dy = lane->traj_y[j0 - 1] - agent->y;
        ahead_minus = dx * agent->heading_x + dy * agent->heading_y;
    }
    if (ahead_plus <= 0.0f && ahead_minus <= 0.0f) return 0;  // nothing forward
    int step = (ahead_plus >= ahead_minus) ? +1 : -1;

    float target = env->goal_target_distance;
    float cum = 0.0f;
    float x = lane->traj_x[j0], y = lane->traj_y[j0];
    int found_forward = 0;
    int j = j0;
    while (1) {
        int jn = j + step;
        if (jn < 0 || jn >= lane->array_size) break;
        float dx = lane->traj_x[jn] - lane->traj_x[j];
        float dy = lane->traj_y[jn] - lane->traj_y[j];
        cum += sqrtf(dx * dx + dy * dy);
        float cand_x = lane->traj_x[jn], cand_y = lane->traj_y[jn];
        // Only accept candidates that are strictly ahead of agent.
        float fdx = cand_x - agent->x, fdy = cand_y - agent->y;
        if (fdx * agent->heading_x + fdy * agent->heading_y > 0.0f) {
            x = cand_x; y = cand_y;
            found_forward = 1;
            if (cum >= target) break;
        }
        j = jn;
    }
    if (!found_forward) return 0;
    *gx = x; *gy = y;
    return 1;
}

// Sample new goal on the current lane, or — with probability
// env->goal_lane_change_prob — on a parallel lane (same heading, ~lane-width
// offset). Falls back to sample_new_goal when nothing suitable is found.
void sample_new_goal_on_lane(Drive *env, int agent_idx) {
    Entity *agent = &env->entities[agent_idx];
    int cur_idx = agent->current_lane_idx;

    int want_change = (env->goal_lane_change_prob > 0.0f
                       && frand01() < env->goal_lane_change_prob);

    if (want_change && cur_idx >= 0) {
        // One-lane hop only: typical lane width ~3.5 m, so a lane 2 over
        // sits ~7 m away.  MAX=4.5 m admits exactly the adjacent lane.
        const float LANE_CHANGE_MIN_M       = 2.0f;
        const float LANE_CHANGE_MAX_M       = 4.5f;
        const float LANE_CHANGE_HEADING_DOT = 0.8f;
        const int   MAX_CANDIDATES          = 8;
        int candidates[MAX_CANDIDATES];
        int n_cand = 0;

        for (int li = env->num_objects; li < env->num_entities; li++) {
            if (li == cur_idx) continue;
            if (env->entities[li].type != ROAD_LANE) continue;
            Entity *lane = &env->entities[li];
            if (lane->array_size < 2) continue;

            int j0 = 0;
            float best_d2 = 1e30f;
            for (int j = 0; j < lane->array_size; j++) {
                float dx = lane->traj_x[j] - agent->x;
                float dy = lane->traj_y[j] - agent->y;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; j0 = j; }
            }
            float d = sqrtf(best_d2);
            if (d < LANE_CHANGE_MIN_M || d > LANE_CHANGE_MAX_M) continue;

            int jn = (j0 + 1 < lane->array_size) ? j0 + 1 : j0;
            int jp = (j0 - 1 >= 0) ? j0 - 1 : j0;
            float sx = lane->traj_x[jn] - lane->traj_x[jp];
            float sy = lane->traj_y[jn] - lane->traj_y[jp];
            float slen = sqrtf(sx * sx + sy * sy);
            if (slen < 1e-4f) continue;
            float heading_dot = (sx * agent->heading_x + sy * agent->heading_y) / slen;
            if (heading_dot < LANE_CHANGE_HEADING_DOT) continue;  // same-direction only

            float fdx = lane->traj_x[j0] - agent->x;
            float fdy = lane->traj_y[j0] - agent->y;
            if (fdx * agent->heading_x + fdy * agent->heading_y < -LANE_CHANGE_MIN_M) continue;

            candidates[n_cand++] = li;
            if (n_cand == MAX_CANDIDATES) break;
        }
        if (n_cand > 0) {
            int pick = candidates[(int)(frand01() * n_cand) % n_cand];
            float gx, gy;
            if (walk_lane_ahead(env, agent, &env->entities[pick], &gx, &gy)) {
                agent->goal_position_x = gx;
                agent->goal_position_y = gy;
                agent->goals_sampled_this_episode += 1;
                return;
            }
        }
    }

    if (cur_idx >= 0 && cur_idx < env->num_entities
            && env->entities[cur_idx].type == ROAD_LANE) {
        float gx, gy;
        if (walk_lane_ahead(env, agent, &env->entities[cur_idx], &gx, &gy)) {
            agent->goal_position_x = gx;
            agent->goal_position_y = gy;
            agent->goals_sampled_this_episode += 1;
            return;
        }
    }

    // Fallback: project straight ahead of the agent by goal_target_distance.
    // This keeps the goal in front (never multi-lane-jumping) when no valid
    // lane-following continuation exists.
    agent->goal_position_x = agent->x + agent->heading_x * env->goal_target_distance;
    agent->goal_position_y = agent->y + agent->heading_y * env->goal_target_distance;
    agent->goals_sampled_this_episode += 1;
}

// ============================================================================
// SNAPSHOT FUNCTIONALITY - Save and restore simulator state
// ============================================================================

typedef struct EntitySnapshot EntitySnapshot;
struct EntitySnapshot {
    float x, y, z;
    float vx, vy, vz;
    float heading, heading_x, heading_y;
    int collision_state;
    int collided_with_index;
    float collision_x, collision_y;
    float collision_other_x, collision_other_y;
    int active_agent;
    int valid;
    int respawn_timestep;
    int respawn_count;
    int collided_before_goal;
    float goals_reached_this_episode;
    float goals_sampled_this_episode;
    int current_goal_reached;
    int stopped;
    int removed;
    float a_long;
    float a_lat;
    float jerk_long;
    float jerk_lat;
    float steering_angle;
    float metrics_array[5];
    float goal_position_x;
    float goal_position_y;
    float goal_position_z;
    int movement_mode;
    int current_lane_idx;

    float idm_target_velocity;
    float idm_lateral_offset;

    // Route snapshot (ref-counted immutable payload; zero-copy)
    RouteData *route_data;
    int route_size;
    int route_progress;

    // Creward (per-agent reward conditioning) — only populated if reward_conditioning enabled
    float creward_delta_goal;
    float creward_alpha_collision;
    float creward_alpha_boundary;
    float creward_alpha_comfort;
    float creward_alpha_l_align;
    float creward_alpha_vel_align;
    float creward_alpha_l_center;
    float creward_alpha_center_bias;
    float creward_alpha_reverse;
    float creward_goal_speed;
};

typedef struct DriveSnapshot DriveSnapshot;
struct DriveSnapshot {
    int timestep;
    int routes_dirty;
    int num_entities;
    int active_agent_count;
    EntitySnapshot* entity_snapshots;
    Log* logs;
    float* observations;
    float* rewards;
    unsigned char* terminals;
    int obs_size;
    int num_agents;
};

static DriveSnapshot* create_snapshot_ex(Drive* env, int save_obs) {
    DriveSnapshot* snapshot = (DriveSnapshot*)calloc(1, sizeof(DriveSnapshot));
    if (!snapshot) return NULL;

    snapshot->timestep = env->timestep;
    snapshot->routes_dirty = env->routes_dirty;
    // Only snapshot mutable object entities (0..num_objects-1); road entities are immutable.
    int n_snap = env->num_objects;
    if (n_snap > env->num_entities) n_snap = env->num_entities;
    snapshot->num_entities = n_snap;
    snapshot->active_agent_count = env->active_agent_count;
    snapshot->num_agents = env->num_agents;

    snapshot->entity_snapshots = (EntitySnapshot*)calloc((size_t)(n_snap > 0 ? n_snap : 1), sizeof(EntitySnapshot));
    if (!snapshot->entity_snapshots) {
        free(snapshot);
        return NULL;
    }

    for (int i = 0; i < n_snap; i++) {
        Entity* e = &env->entities[i];
        EntitySnapshot* es = &snapshot->entity_snapshots[i];

        es->x = e->x;
        es->y = e->y;
        es->z = e->z;
        es->vx = e->vx;
        es->vy = e->vy;
        es->vz = e->vz;
        es->heading = e->heading;
        es->heading_x = e->heading_x;
        es->heading_y = e->heading_y;
        es->collision_state = e->collision_state;
        es->collided_with_index = e->collided_with_index;
        es->collision_x = e->collision_x;
        es->collision_y = e->collision_y;
        es->collision_other_x = e->collision_other_x;
        es->collision_other_y = e->collision_other_y;
        es->active_agent = e->active_agent;
        es->valid = e->valid;
        es->respawn_timestep = e->respawn_timestep;
        es->respawn_count = e->respawn_count;
        es->collided_before_goal = e->collided_before_goal;
        es->goals_reached_this_episode = e->goals_reached_this_episode;
        es->goals_sampled_this_episode = e->goals_sampled_this_episode;
        es->current_goal_reached = e->current_goal_reached;
        es->stopped = e->stopped;
        es->removed = e->removed;
        es->a_long = e->a_long;
        es->a_lat = e->a_lat;
        es->jerk_long = e->jerk_long;
        es->jerk_lat = e->jerk_lat;
        es->steering_angle = e->steering_angle;
        es->creward_delta_goal         = e->creward_delta_goal;
        es->creward_alpha_collision    = e->creward_alpha_collision;
        es->creward_alpha_boundary     = e->creward_alpha_boundary;
        es->creward_alpha_comfort      = e->creward_alpha_comfort;
        es->creward_alpha_l_align      = e->creward_alpha_l_align;
        es->creward_alpha_vel_align    = e->creward_alpha_vel_align;
        es->creward_alpha_l_center     = e->creward_alpha_l_center;
        es->creward_alpha_center_bias  = e->creward_alpha_center_bias;
        es->creward_alpha_reverse      = e->creward_alpha_reverse;
        es->creward_goal_speed         = e->creward_goal_speed;
        es->goal_position_x = e->goal_position_x;
        es->goal_position_y = e->goal_position_y;
        es->goal_position_z = e->goal_position_z;
        es->movement_mode = e->movement_mode;
        es->current_lane_idx = e->current_lane_idx;
        es->idm_target_velocity = e->idm_target_velocity;
        es->idm_lateral_offset = e->idm_lateral_offset;

        // Ref-counted zero-copy route snapshot (routes are immutable once built)
        es->route_size = e->route_size;
        es->route_progress = e->route_progress;
        es->route_data = route_data_retain(e->route_data);

        memcpy(es->metrics_array, e->metrics_array, 5 * sizeof(float));
    }

    // Snapshot logs
    snapshot->logs = (Log*)malloc((size_t)(env->active_agent_count > 0 ? env->active_agent_count : 1) * sizeof(Log));
    if (snapshot->logs && env->active_agent_count > 0) {
        memcpy(snapshot->logs, env->logs, (size_t)env->active_agent_count * sizeof(Log));
    }

    // Snapshot observations (skipped when save_obs == 0, e.g. PDM C-rollout snapshots)
    if (save_obs) {
        int ego_dim = (env->dynamics_model == JERK || env->emit_jerk_ego_obs) ? EGO_FEATURES_JERK : EGO_FEATURES_CLASSIC;
        int gs_extra = env->include_global_state ? GLOBAL_STATE_FEATURES : 0;
        int creward_dim = env->reward_conditioning ? CREWARD_FEATURES : 0;
        int obs_per_agent = ego_dim + PARTNER_FEATURES * env->max_obs_partners
            + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS + creward_dim + gs_extra;
        snapshot->obs_size = env->active_agent_count * obs_per_agent;
        snapshot->observations = (float*)malloc((size_t)(snapshot->obs_size > 0 ? snapshot->obs_size : 1) * sizeof(float));
        if (snapshot->observations && snapshot->obs_size > 0) {
            memcpy(snapshot->observations, env->observations, (size_t)snapshot->obs_size * sizeof(float));
        }
    } else {
        snapshot->obs_size = 0;
        snapshot->observations = NULL;
    }

    // Snapshot rewards and terminals
    snapshot->rewards = (float*)malloc((size_t)(env->active_agent_count > 0 ? env->active_agent_count : 1) * sizeof(float));
    if (snapshot->rewards && env->active_agent_count > 0) {
        memcpy(snapshot->rewards, env->rewards, (size_t)env->active_agent_count * sizeof(float));
    }

    snapshot->terminals = (unsigned char*)malloc((size_t)(env->active_agent_count > 0 ? env->active_agent_count : 1) * sizeof(unsigned char));
    if (snapshot->terminals && env->active_agent_count > 0) {
        memcpy(snapshot->terminals, env->terminals, (size_t)env->active_agent_count * sizeof(unsigned char));
    }

    return snapshot;
}

static inline int bbx_drive_is_rand_free(const Drive *env) {
    if (!env) return 1;
    if (env->goal_behavior == GOAL_SAMPLE_LANE_AHEAD) return 0;
    if (env->reward_conditioning && !env->creward_deterministic) return 0;
    return 1;
}

static void snapshot_refresh_no_obs(DriveSnapshot* snapshot, Drive* env) {
    if (!snapshot || !env) return;
    snapshot->timestep = env->timestep;
    snapshot->routes_dirty = env->routes_dirty;
    int n_snap = snapshot->num_entities;
    if (n_snap > env->num_objects) n_snap = env->num_objects;
    if (n_snap > env->num_entities) n_snap = env->num_entities;

    for (int i = 0; i < n_snap; i++) {
        Entity* e = &env->entities[i];
        EntitySnapshot* es = &snapshot->entity_snapshots[i];
        es->x = e->x;
        es->y = e->y;
        es->z = e->z;
        es->vx = e->vx;
        es->vy = e->vy;
        es->vz = e->vz;
        es->heading = e->heading;
        es->heading_x = e->heading_x;
        es->heading_y = e->heading_y;
        es->collision_state = e->collision_state;
        es->collided_with_index = e->collided_with_index;
        es->collision_x = e->collision_x;
        es->collision_y = e->collision_y;
        es->collision_other_x = e->collision_other_x;
        es->collision_other_y = e->collision_other_y;
        es->active_agent = e->active_agent;
        es->valid = e->valid;
        es->respawn_timestep = e->respawn_timestep;
        es->respawn_count = e->respawn_count;
        es->collided_before_goal = e->collided_before_goal;
        es->goals_reached_this_episode = e->goals_reached_this_episode;
        es->goals_sampled_this_episode = e->goals_sampled_this_episode;
        es->current_goal_reached = e->current_goal_reached;
        es->stopped = e->stopped;
        es->removed = e->removed;
        es->a_long = e->a_long;
        es->a_lat = e->a_lat;
        es->jerk_long = e->jerk_long;
        es->jerk_lat = e->jerk_lat;
        es->steering_angle = e->steering_angle;
        es->creward_delta_goal         = e->creward_delta_goal;
        es->creward_alpha_collision    = e->creward_alpha_collision;
        es->creward_alpha_boundary     = e->creward_alpha_boundary;
        es->creward_alpha_comfort      = e->creward_alpha_comfort;
        es->creward_alpha_l_align      = e->creward_alpha_l_align;
        es->creward_alpha_vel_align    = e->creward_alpha_vel_align;
        es->creward_alpha_l_center     = e->creward_alpha_l_center;
        es->creward_alpha_center_bias  = e->creward_alpha_center_bias;
        es->creward_alpha_reverse      = e->creward_alpha_reverse;
        es->creward_goal_speed         = e->creward_goal_speed;
        es->goal_position_x = e->goal_position_x;
        es->goal_position_y = e->goal_position_y;
        es->goal_position_z = e->goal_position_z;
        es->movement_mode = e->movement_mode;
        es->current_lane_idx = e->current_lane_idx;
        es->idm_target_velocity = e->idm_target_velocity;
        es->idm_lateral_offset = e->idm_lateral_offset;
        es->route_size = e->route_size;
        es->route_progress = e->route_progress;
        if (es->route_data != e->route_data) {
            route_data_release(es->route_data);
            es->route_data = route_data_retain(e->route_data);
        }
        memcpy(es->metrics_array, e->metrics_array, 5 * sizeof(float));
    }

    int act_cnt = env->active_agent_count;
    if (act_cnt > snapshot->active_agent_count) act_cnt = snapshot->active_agent_count;
    if (act_cnt > 0) {
        if (snapshot->logs && env->logs) {
            memcpy(snapshot->logs, env->logs, (size_t)act_cnt * sizeof(Log));
        }
        if (snapshot->rewards && env->rewards) {
            memcpy(snapshot->rewards, env->rewards, (size_t)act_cnt * sizeof(float));
        }
        if (snapshot->terminals && env->terminals) {
            memcpy(snapshot->terminals, env->terminals, (size_t)act_cnt * sizeof(unsigned char));
        }
    }
}

DriveSnapshot* create_snapshot(Drive* env) {
    return create_snapshot_ex(env, 1);
}

static void restore_snapshot_ex(Drive* env, DriveSnapshot* snapshot, int restore_obs) {
    if (!snapshot) return;

    env->timestep = snapshot->timestep;
    env->routes_dirty = snapshot->routes_dirty;

    int n_restore = snapshot->num_entities;
    if (n_restore > env->num_objects) n_restore = env->num_objects;
    if (n_restore > env->num_entities) n_restore = env->num_entities;

    for (int i = 0; i < n_restore; i++) {
        Entity* e = &env->entities[i];
        EntitySnapshot* es = &snapshot->entity_snapshots[i];

        e->x = es->x;
        e->y = es->y;
        e->z = es->z;
        e->vx = es->vx;
        e->vy = es->vy;
        e->vz = es->vz;
        e->heading = es->heading;
        e->heading_x = es->heading_x;
        e->heading_y = es->heading_y;
        e->collision_state = es->collision_state;
        e->collided_with_index = es->collided_with_index;
        e->collision_x = es->collision_x;
        e->collision_y = es->collision_y;
        e->collision_other_x = es->collision_other_x;
        e->collision_other_y = es->collision_other_y;
        e->active_agent = es->active_agent;
        e->valid = es->valid;
        e->respawn_timestep = es->respawn_timestep;
        e->respawn_count = es->respawn_count;
        e->collided_before_goal = es->collided_before_goal;
        e->goals_reached_this_episode = es->goals_reached_this_episode;
        e->goals_sampled_this_episode = es->goals_sampled_this_episode;
        e->current_goal_reached = es->current_goal_reached;
        e->stopped = es->stopped;
        e->removed = es->removed;
        e->a_long = es->a_long;
        e->a_lat = es->a_lat;
        e->jerk_long = es->jerk_long;
        e->jerk_lat = es->jerk_lat;
        e->steering_angle = es->steering_angle;
        e->creward_delta_goal         = es->creward_delta_goal;
        e->creward_alpha_collision    = es->creward_alpha_collision;
        e->creward_alpha_boundary     = es->creward_alpha_boundary;
        e->creward_alpha_comfort      = es->creward_alpha_comfort;
        e->creward_alpha_l_align      = es->creward_alpha_l_align;
        e->creward_alpha_vel_align    = es->creward_alpha_vel_align;
        e->creward_alpha_l_center     = es->creward_alpha_l_center;
        e->creward_alpha_center_bias  = es->creward_alpha_center_bias;
        e->creward_alpha_reverse      = es->creward_alpha_reverse;
        e->creward_goal_speed         = es->creward_goal_speed;
        e->goal_position_x = es->goal_position_x;
        e->goal_position_y = es->goal_position_y;
        e->goal_position_z = es->goal_position_z;
        e->movement_mode = es->movement_mode;
        e->current_lane_idx = es->current_lane_idx;
        e->idm_target_velocity = es->idm_target_velocity;
        e->idm_lateral_offset = es->idm_lateral_offset;

        // Restore ref-counted route pointer (zero malloc/memcpy; single pointer check on steady-state PDM)
        e->route_progress = es->route_progress;
        if (e->route_data != es->route_data) {
            free_entity_routes(e);
            if (es->route_data) {
                e->route_data = route_data_retain(es->route_data);
                e->route_x = e->route_data->x;
                e->route_y = e->route_data->y;
                e->route_heading = e->route_data->heading;
                e->route_size = e->route_data->size;
                e->route_cap = e->route_data->size;
            }
        } else {
            e->route_size = es->route_size;
        }

        memcpy(e->metrics_array, es->metrics_array, 5 * sizeof(float));
    }

    int act_restore = env->active_agent_count;
    if (act_restore > snapshot->active_agent_count) act_restore = snapshot->active_agent_count;

    // Restore logs
    if (snapshot->logs && env->logs && act_restore > 0) {
        memcpy(env->logs, snapshot->logs, (size_t)act_restore * sizeof(Log));
    }

    // Restore observations
    if (restore_obs && snapshot->observations && env->observations && snapshot->obs_size > 0) {
        int ego_dim = (env->dynamics_model == JERK || env->emit_jerk_ego_obs) ? EGO_FEATURES_JERK : EGO_FEATURES_CLASSIC;
        int gs_extra = env->include_global_state ? GLOBAL_STATE_FEATURES : 0;
        int creward_dim = env->reward_conditioning ? CREWARD_FEATURES : 0;
        int obs_per_agent = ego_dim + PARTNER_FEATURES * env->max_obs_partners
            + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS + creward_dim + gs_extra;
        int env_obs_size = env->active_agent_count * obs_per_agent;
        int copy_obs = (snapshot->obs_size < env_obs_size) ? snapshot->obs_size : env_obs_size;
        if (copy_obs > 0) {
            memcpy(env->observations, snapshot->observations, (size_t)copy_obs * sizeof(float));
        }
    }

    // Restore rewards
    if (snapshot->rewards && env->rewards && act_restore > 0) {
        memcpy(env->rewards, snapshot->rewards, (size_t)act_restore * sizeof(float));
    }

    // Restore terminals
    if (snapshot->terminals && env->terminals && act_restore > 0) {
        memcpy(env->terminals, snapshot->terminals, (size_t)act_restore * sizeof(unsigned char));
    }
}

void restore_snapshot(Drive* env, DriveSnapshot* snapshot) {
    restore_snapshot_ex(env, snapshot, 1);
}

void free_snapshot(DriveSnapshot* snapshot) {
    if (!snapshot) return;

    // Release ref-counted route snapshots
    if (snapshot->entity_snapshots) {
        for (int i = 0; i < snapshot->num_entities; i++) {
            EntitySnapshot* es = &snapshot->entity_snapshots[i];
            if (es->route_data) {
                route_data_release(es->route_data);
                es->route_data = NULL;
            }
        }
        free(snapshot->entity_snapshots);
    }
    if (snapshot->logs) free(snapshot->logs);
    if (snapshot->observations) free(snapshot->observations);
    if (snapshot->rewards) free(snapshot->rewards);
    if (snapshot->terminals) free(snapshot->terminals);
    free(snapshot);
}

// ============================================================================

static inline float frand01(void) {
    return (float)rand() / (float)RAND_MAX;
}

// Sample per-agent reward-conditioning α values from the paper-specified U(a,b)
// ranges (Gigaflow Table A2). Called at c_reset and respawn_agent when
// env->reward_conditioning is enabled. If env->creward_deterministic is set,
// copies the fixed ego/traffic profiles from env->creward_ego / creward_traffic
// instead of random sampling.
static inline void sample_agent_creward(Drive *env, int agent_idx) {
    Entity *agent = &env->entities[agent_idx];
    if (env->creward_deterministic) {
        // Prefer explicit ego_entity_idx when set (direct entity index, no
        // interpretation ambiguity). Otherwise fall back to treating
        // human_agent_idx as a position in active_agent_indices.
        int ego_entity_idx = env->ego_entity_idx;
        if (ego_entity_idx < 0) {
            ego_entity_idx = (env->active_agent_indices && env->active_agent_count > 0)
                ? env->active_agent_indices[env->human_agent_idx]
                : -1;
        }
        const float *src;
        if (agent_idx == ego_entity_idx) {
            src = env->creward_ego;
        } else {
            int count = env->creward_traffic_count > 0 ? env->creward_traffic_count : 1;
            if (count > MAX_TRAFFIC_PROFILES) count = MAX_TRAFFIC_PROFILES;
            // Deterministic per-entity dispatch so the same agent always gets
            // the same profile across resets/respawns within a scene.
            int p = ((agent_idx % count) + count) % count;
            src = env->creward_traffic[p];
        }
        // delta_goal defaults to env->goal_radius so the conditioning signal
        // naturally matches the actual goal in the scene. A user who passes
        // creward_ego_delta_goal > 0 (sweep experiments, extrapolation) gets
        // their value instead. Training (creward_deterministic=0) unaffected.
        agent->creward_delta_goal        = (src[0] > 0.0f) ? src[0] : env->goal_radius;
        agent->creward_alpha_collision   = src[1];
        agent->creward_alpha_boundary    = src[2];
        agent->creward_alpha_comfort     = src[3];
        agent->creward_alpha_l_align     = src[4];
        agent->creward_alpha_vel_align   = src[5];
        agent->creward_alpha_l_center    = src[6];
        agent->creward_alpha_center_bias = src[7];
        agent->creward_alpha_reverse     = src[8];
        agent->creward_goal_speed        = src[9];
        return;
    }
    agent->creward_delta_goal        =  2.0f    + frand01() * (12.0f    -  2.0f);
    agent->creward_alpha_collision   =           frand01() *  3.0f;
    agent->creward_alpha_boundary    =           frand01() *  3.0f;
    agent->creward_alpha_comfort     =           frand01() *  0.1f;
    agent->creward_alpha_l_align     =  2.5e-4f + frand01() * (2.5e-2f - 2.5e-4f);
    agent->creward_alpha_vel_align   =           frand01() *  1.0f;
    agent->creward_alpha_l_center    =  2.5e-4f + frand01() * (7.5e-3f - 2.5e-4f);
    agent->creward_alpha_center_bias = -0.5f    + frand01() *  1.0f;
    agent->creward_alpha_reverse     =  2.5e-4f + frand01() * (7.5e-3f - 2.5e-4f);
    agent->creward_goal_speed        =  3.0f    + frand01() * (30.0f   -  3.0f);
}

void c_reset(Drive *env) {
    env->timestep = env->init_steps;
    env->routes_dirty = 0;
    // TODO: check if this is correct here
    // memset(env->terminals, 0, env->active_agent_count * sizeof(unsigned char));

    set_start_position(env);
    if (env->idm_others || env->traffic_mix_idm > 0.0f) {
        build_lane_routes(env);
    }
    for (int x = 0; x < env->active_agent_count; x++) {
        env->logs[x] = (Log){0};
        int agent_idx = env->active_agent_indices[x];
        env->entities[agent_idx].respawn_timestep = -1;
        env->entities[agent_idx].respawn_count = 0;
        env->entities[agent_idx].collided_before_goal = 0;
        env->entities[agent_idx].goals_reached_this_episode = 0.0f;
        // Initialize to 1 because there is one goal in the data file
        env->entities[agent_idx].goals_sampled_this_episode = 1.0f;
        env->entities[agent_idx].current_goal_reached = 0;
        env->entities[agent_idx].metrics_array[COLLISION_IDX] = 0.0f;
        env->entities[agent_idx].metrics_array[OFFROAD_IDX] = 0.0f;
        env->entities[agent_idx].metrics_array[REACHED_GOAL_IDX] = 0.0f;
        env->entities[agent_idx].metrics_array[LANE_ALIGNED_IDX] = 0.0f;
        env->entities[agent_idx].stopped = 0;
        env->entities[agent_idx].removed = 0;

        if (env->goal_behavior == GOAL_GENERATE_NEW || env->goal_behavior == GOAL_SAMPLE_LANE_AHEAD) {
            env->entities[agent_idx].goal_position_x = env->entities[agent_idx].init_goal_x;
            env->entities[agent_idx].goal_position_y = env->entities[agent_idx].init_goal_y;
        }

        // For GOAL_SAMPLE_LANE_AHEAD: agents whose initial goal is within 2 m
        // of their start position are "parked" scenarios; leave them stopped
        // instead of chasing a meaningless goal or immediately respawning.
        if (env->goal_behavior == GOAL_SAMPLE_LANE_AHEAD) {
            Entity *e = &env->entities[agent_idx];
            float dgx = e->init_goal_x - e->x;
            float dgy = e->init_goal_y - e->y;
            if (dgx * dgx + dgy * dgy < 4.0f) {  // 2 m radius
                e->stopped = 1;
                e->vx = 0.0f;
                e->vy = 0.0f;
            }
        }

        if (env->reward_conditioning) {
            sample_agent_creward(env, agent_idx);
        }
    }
    int can_skip_reset_metrics = (
        env->skip_metrics &&
        !env->reward_conditioning &&
        ((env->collision_behavior == 0 && env->offroad_behavior == 0) ||
         (env->skip_metrics == 2 &&
          (env->collision_behavior == 0 || env->collision_behavior == STOP_AGENT || env->collision_behavior == REMOVE_AGENT) &&
          (env->offroad_behavior == 0 || env->offroad_behavior == STOP_AGENT || env->offroad_behavior == REMOVE_AGENT)))
    );
    int reset_need_offr = (
        !env->skip_observations ||
        env->offroad_behavior == STOP_AGENT ||
        env->offroad_behavior == REMOVE_AGENT
    );
    // In compute_agent_metrics_ex, VEHICLE_COLLISION always overwrites OFFROAD.
    // Whenever offroad is evaluated, vehicle collision must also be checked first so
    // simultaneous vehicle+road_edge contact is never misclassified as OFFROAD.
    int reset_need_coll = (
        !env->skip_observations ||
        env->collision_behavior == STOP_AGENT ||
        env->collision_behavior == REMOVE_AGENT ||
        reset_need_offr
    );
    if (!can_skip_reset_metrics || reset_need_coll || reset_need_offr) {
        // Pack collision actors once for reset metrics (same exact order as c_step)
        PackedCollSoA reset_coll_soa;
        reset_coll_soa.count = 0;
        if (!can_skip_reset_metrics || reset_need_coll) {
            int n_act = env->num_actors;
            int act_cnt = env->active_agent_count;
            const int *act_idx = env->active_agent_indices;
            const int *sta_idx = env->static_agent_indices;
            Entity *ents = env->entities;
            int cnt = 0;
            for (int j = 0; j < n_act && cnt < MAX_AGENTS; j++) {
                int idx = (j < act_cnt) ? act_idx[j] : sta_idx[j - act_cnt];
                if (idx == -1) continue;
                Entity *e = &ents[idx];
                if (e->respawn_timestep != -1) continue;
                float hl = e->length * 0.5f;
                float hw = e->width * 0.5f;
                reset_coll_soa.x[cnt] = e->x;
                reset_coll_soa.y[cnt] = e->y;
                reset_coll_soa.hl[cnt] = hl;
                reset_coll_soa.hw[cnt] = hw;
                reset_coll_soa.hx[cnt] = e->heading_x;
                reset_coll_soa.hy[cnt] = e->heading_y;
                reset_coll_soa.r[cnt] = sqrtf(hl * hl + hw * hw);
                reset_coll_soa.idx[cnt] = idx;
                cnt++;
            }
            reset_coll_soa.count = cnt;
            for (int p = 0; p < 8; p++) {
                reset_coll_soa.x[cnt + p] = NAN;
                reset_coll_soa.y[cnt + p] = NAN;
                reset_coll_soa.r[cnt + p] = 0.0f;
            }
        }
        if (can_skip_reset_metrics) {
            // WOSAC physics-only fast path: compute exact collision_state / stopped / removed
            // while skipping unread 25-cell lane distance/alignment searches.
            if (reset_need_offr) map_asset_ensure_grid(env);
            for (int x = 0; x < env->active_agent_count; x++) {
                int agent_idx = env->active_agent_indices[x];
                Entity *cur = &env->entities[agent_idx];
                cur->collision_state = 0;
                if (cur->x == INVALID_POSITION) continue;
                int collided = 0;
                if (reset_need_coll && collision_check_soa(&reset_coll_soa, env, agent_idx) != -1) {
                    collided = VEHICLE_COLLISION;
                } else if (reset_need_offr && check_offroad_only_fast(env, agent_idx)) {
                    collided = OFFROAD;
                }
                cur->collision_state = collided;
                if (collided == VEHICLE_COLLISION) {
                    if (env->collision_behavior == STOP_AGENT && !cur->stopped) cur->stopped = 1;
                    else if (env->collision_behavior == REMOVE_AGENT && !cur->removed) cur->removed = 1;
                } else if (collided == OFFROAD) {
                    if (env->offroad_behavior == STOP_AGENT && !cur->stopped) cur->stopped = 1;
                    else if (env->offroad_behavior == REMOVE_AGENT && !cur->removed) cur->removed = 1;
                }
            }
        } else {
            for (int x = 0; x < env->active_agent_count; x++) {
                int agent_idx = env->active_agent_indices[x];
                compute_agent_metrics_ex(env, agent_idx, x, &reset_coll_soa);
            }
        }
    }
    if (!env->skip_observations) {
        compute_observations(env);
    }
}

void respawn_agent(Drive *env, int agent_idx) {
    env->entities[agent_idx].x = env->entities[agent_idx].traj_x[0];
    env->entities[agent_idx].y = env->entities[agent_idx].traj_y[0];
    env->entities[agent_idx].heading = env->entities[agent_idx].traj_heading[0];
    env->entities[agent_idx].heading_x = cosf(env->entities[agent_idx].heading);
    env->entities[agent_idx].heading_y = sinf(env->entities[agent_idx].heading);
    env->entities[agent_idx].vx = env->entities[agent_idx].traj_vx[0];
    env->entities[agent_idx].vy = env->entities[agent_idx].traj_vy[0];
    env->entities[agent_idx].metrics_array[COLLISION_IDX] = 0.0f;
    env->entities[agent_idx].metrics_array[OFFROAD_IDX] = 0.0f;
    env->entities[agent_idx].metrics_array[REACHED_GOAL_IDX] = 0.0f;
    env->entities[agent_idx].metrics_array[LANE_ALIGNED_IDX] = 0.0f;

    env->entities[agent_idx].respawn_timestep = env->timestep;
    env->entities[agent_idx].collided_before_goal = 0;
    env->entities[agent_idx].stopped = 0;
    env->entities[agent_idx].removed = 0;
    env->entities[agent_idx].a_long = 0.0f;
    env->entities[agent_idx].a_lat = 0.0f;
    env->entities[agent_idx].jerk_long = 0.0f;
    env->entities[agent_idx].jerk_lat = 0.0f;
    env->entities[agent_idx].steering_angle = 0.0f;
    if (env->reward_conditioning) {
        sample_agent_creward(env, agent_idx);
    }
}

// ============================================================================
// IDM (Intelligent Driver Model) functions — V-Max style
// Lane-center route + Bezier blending + Bicycle dynamics
// ============================================================================

static float wrap_angle(float a) {
    while (a > M_PI) a -= 2.0f * M_PI;
    while (a < -M_PI) a += 2.0f * M_PI;
    return a;
}

// --- Phase 2: Lane Route Builder ---

// Find the entity index of a lane with the given id (O(1) hash lookup via MapAsset)
static int find_lane_entity_by_id(Drive* env, int lane_id) {
    if (env->map_asset && env->map_asset->lane_ht_vals) {
        const MapAsset *a = env->map_asset;
        unsigned int mask = (unsigned int)a->lane_ht_mask;
        unsigned int h = ((unsigned int)lane_id * 2654435761u) & mask;
        while (a->lane_ht_vals[h] != -1) {
            if (a->lane_ht_keys[h] == lane_id) return a->lane_ht_vals[h];
            h = (h + 1u) & mask;
        }
        return -1;
    }
    for (int i = env->num_objects; i < env->num_entities; i++) {
        if (env->entities[i].type == ROAD_LANE && env->entities[i].id == lane_id) {
            return i;
        }
    }
    return -1;
}

// Build lane route for a single agent (V-Max get_sdc_lane + lane chaining)
// Resample a polyline to uniform spacing (returns new count, modifies arrays in-place)
static int resample_route_uniform(float* x, float* y, int count, float spacing, int max_pts) {
    if (count < 2 || spacing <= 0.0f) return count;

    float arc_stack[MAX_ROUTE_POINTS];
    float ox_stack[MAX_ROUTE_POINTS];
    float oy_stack[MAX_ROUTE_POINTS];
    float *arc = (count <= MAX_ROUTE_POINTS) ? arc_stack : (float*)malloc(count * sizeof(float));

    arc[0] = 0.0f;
    for (int i = 1; i < count; i++) {
        float dx = x[i] - x[i-1];
        float dy = y[i] - y[i-1];
        arc[i] = arc[i-1] + sqrtf(dx * dx + dy * dy);
    }
    float total_len = arc[count - 1];
    if (total_len < spacing) {
        if (arc != arc_stack) free(arc);
        return count;
    }

    int n_out = (int)(total_len / spacing) + 1;
    if (n_out > max_pts) n_out = max_pts;
    if (n_out < 2) {
        if (arc != arc_stack) free(arc);
        return count;
    }

    float *ox = (n_out <= MAX_ROUTE_POINTS) ? ox_stack : (float*)malloc(n_out * sizeof(float));
    float *oy = (n_out <= MAX_ROUTE_POINTS) ? oy_stack : (float*)malloc(n_out * sizeof(float));

    int seg = 0;
    for (int i = 0; i < n_out; i++) {
        float target = i * spacing;
        if (target >= total_len) target = total_len - 0.001f;
        while (seg < count - 2 && arc[seg + 1] < target) seg++;
        float seg_len = arc[seg + 1] - arc[seg];
        float t = (seg_len > 0.001f) ? (target - arc[seg]) / seg_len : 0.0f;
        ox[i] = x[seg] + t * (x[seg + 1] - x[seg]);
        oy[i] = y[seg] + t * (y[seg + 1] - y[seg]);
    }

    memcpy(x, ox, (size_t)n_out * sizeof(float));
    memcpy(y, oy, (size_t)n_out * sizeof(float));

    if (arc != arc_stack) free(arc);
    if (ox != ox_stack) free(ox);
    if (oy != oy_stack) free(oy);
    return n_out;
}

static void build_route_for_agent(Drive* env, int agent_idx) {
    Entity* agent = &env->entities[agent_idx];

    // Skip invalid agents
    if (agent->removed || agent->x == INVALID_POSITION) return;

    // Free any existing route
    free_entity_routes(agent);

    float ax = agent->x;
    float ay = agent->y;
    float ah = agent->heading;

    // --- a) Find the closest lane matching agent heading ---
    // Use combined score: distance + heading penalty (Bezier blend handles misalignment)
    int best_lane_idx = -1;
    int best_point_idx = -1;
    float best_score = INFINITY;
    const float heading_threshold = 1.0f;   // hard cutoff at ~57° (reject opposite lanes)
    const float heading_weight = 5.0f;      // 1 rad heading error = 5m distance penalty
    const float max_lane_dist_sq = 25.0f;   // 5m max perpendicular distance to lane

    const MapAsset *asset = env->map_asset;
    if (asset != NULL && asset->lane_ent_indices != NULL) {
        int n_lanes = asset->num_lanes;
        const int *lane_ids = asset->lane_ent_indices;
        const float *lane_aabb = asset->lane_aabb;
        const int *lane_seg_off = asset->lane_seg_offset;
        const float *lane_seg_h = asset->lane_seg_h;
        for (int li = 0; li < n_lanes; li++) {
            const float *bb = &lane_aabb[li * 4];
            if (ax < bb[0] - 5.01f || ax > bb[1] + 5.01f ||
                ay < bb[2] - 5.01f || ay > bb[3] + 5.01f) {
                continue;
            }
            int i = lane_ids[li];
            Entity* lane = &env->entities[i];
            const float *tx = lane->traj_x;
            const float *ty = lane->traj_y;
            int nseg = lane->array_size - 1;
            const float *lsh = (lane_seg_off && lane_seg_h) ? (lane_seg_h + lane_seg_off[li]) : NULL;
            for (int p = 0; p < nseg; p++) {
                float x0 = tx[p], y0 = ty[p], x1 = tx[p + 1], y1 = ty[p + 1];
                if (ax < fminf(x0, x1) - 5.01f || ax > fmaxf(x0, x1) + 5.01f ||
                    ay < fminf(y0, y1) - 5.01f || ay > fmaxf(y0, y1) + 5.01f) {
                    continue;
                }
                float seg_dx = x1 - x0;
                float seg_dy = y1 - y0;
                float seg_len_sq = seg_dx * seg_dx + seg_dy * seg_dy;
                if (seg_len_sq < 0.0001f) continue;
                float lane_heading = lsh ? lsh[p] : atan2f(seg_dy, seg_dx);

                float hdiff = fabsf(wrap_angle(lane_heading - ah));
                if (hdiff > heading_threshold) continue;

                float rel_x = ax - x0;
                float rel_y = ay - y0;
                float t = (rel_x * seg_dx + rel_y * seg_dy) / seg_len_sq;
                t = fmaxf(0.0f, fminf(1.0f, t));
                float proj_x = x0 + t * seg_dx;
                float proj_y = y0 + t * seg_dy;
                float dx = ax - proj_x;
                float dy = ay - proj_y;
                float d2 = dx * dx + dy * dy;

                if (d2 > max_lane_dist_sq) continue;

                float score = d2 + heading_weight * heading_weight * hdiff * hdiff;
                if (score < best_score) {
                    best_score = score;
                    best_lane_idx = i;
                    best_point_idx = (t < 0.5f) ? p : p + 1;
                }
            }
        }
    } else {
        for (int i = env->num_objects; i < env->num_entities; i++) {
            Entity* lane = &env->entities[i];
            if (lane->type != ROAD_LANE) continue;
            if (lane->array_size < 2) continue;

            for (int p = 0; p < lane->array_size - 1; p++) {
                float x0 = lane->traj_x[p], y0 = lane->traj_y[p];
                float x1 = lane->traj_x[p + 1], y1 = lane->traj_y[p + 1];
                if (ax < fminf(x0, x1) - 5.01f || ax > fmaxf(x0, x1) + 5.01f ||
                    ay < fminf(y0, y1) - 5.01f || ay > fmaxf(y0, y1) + 5.01f) {
                    continue;
                }
                // Compute lane segment direction
                float seg_dx = x1 - x0;
                float seg_dy = y1 - y0;
                float seg_len_sq = seg_dx * seg_dx + seg_dy * seg_dy;
                if (seg_len_sq < 0.0001f) continue;
                float lane_heading = atan2f(seg_dy, seg_dx);

                // Heading filter (hard cutoff to reject opposite-direction lanes)
                float hdiff = fabsf(wrap_angle(lane_heading - ah));
                if (hdiff > heading_threshold) continue;

                // Perpendicular distance from agent to lane segment
                float rel_x = ax - x0;
                float rel_y = ay - y0;
                float t = (rel_x * seg_dx + rel_y * seg_dy) / seg_len_sq;
                t = fmaxf(0.0f, fminf(1.0f, t));
                float proj_x = x0 + t * seg_dx;
                float proj_y = y0 + t * seg_dy;
                float dx = ax - proj_x;
                float dy = ay - proj_y;
                float d2 = dx * dx + dy * dy;

                // Skip lanes too far from agent (prevents matching parallel roads)
                if (d2 > max_lane_dist_sq) continue;

                // Combined score: spatial distance + heading penalty
                float score = d2 + heading_weight * heading_weight * hdiff * hdiff;
                if (score < best_score) {
                    best_score = score;
                    best_lane_idx = i;
                    // Use the point index at the projection (start of segment or next)
                    best_point_idx = (t < 0.5f) ? p : p + 1;
                }
            }
        }
    }

    // No matching lane found — agent will use expert-trajectory fallback in move_idm
    if (best_lane_idx < 0) return;

    // --- b) Copy lane points from start_point onward into stack buffer ---
    float tmp_x[MAX_ROUTE_POINTS];
    float tmp_y[MAX_ROUTE_POINTS];
    int count = 0;

    Entity* lane = &env->entities[best_lane_idx];
    for (int p = best_point_idx; p < lane->array_size && count < MAX_ROUTE_POINTS; p++) {
        tmp_x[count] = lane->traj_x[p];
        tmp_y[count] = lane->traj_y[p];
        count++;
    }

    // --- c) Chain lanes via exit_lanes (stop after 120m or 20 iterations) ---
    const float max_route_length = 120.0f;  // ~12s at 10 m/s
    float route_length = 0.0f;
    // Compute initial route length from first lane segment
    for (int p = 1; p < count; p++) {
        float dx = tmp_x[p] - tmp_x[p-1];
        float dy = tmp_y[p] - tmp_y[p-1];
        route_length += sqrtf(dx * dx + dy * dy);
    }
    int current_lane_idx = best_lane_idx;
    for (int chain = 0; chain < 20 && count < MAX_ROUTE_POINTS && route_length < max_route_length; chain++) {
        Entity* cur = &env->entities[current_lane_idx];

        if (cur->exit_lane_count == 0) {
            // Spatial fallback: find lane whose first point is ≤5m from last route point
            // and heading within ±60°
            float end_x = tmp_x[count - 1];
            float end_y = tmp_y[count - 1];
            // Compute heading from second-to-last to last route point
            float end_heading = ah;  // fallback to agent heading when count < 2
            if (count >= 2) {
                end_heading = atan2f(tmp_y[count-1] - tmp_y[count-2],
                                     tmp_x[count-1] - tmp_x[count-2]);
            }

            int fallback_idx = -1;
            float fallback_dist = INFINITY;
            if (asset != NULL && asset->lane_ent_indices != NULL) {
                int n_lanes = asset->num_lanes;
                const int *lane_ids = asset->lane_ent_indices;
                const float *start_xyh = asset->lane_start_xyh;
                for (int li = 0; li < n_lanes; li++) {
                    int i = lane_ids[li];
                    if (i == current_lane_idx) continue;
                    float sx, sy, cand_heading;
                    if (start_xyh) {
                        sx = start_xyh[li * 3 + 0];
                        sy = start_xyh[li * 3 + 1];
                        float dx = sx - end_x;
                        float dy = sy - end_y;
                        float d2 = dx * dx + dy * dy;
                        if (d2 > 25.0f) continue;
                        cand_heading = start_xyh[li * 3 + 2];
                        if (fabsf(wrap_angle(cand_heading - end_heading)) > 0.5f) continue;
                        if (d2 < fallback_dist) {
                            fallback_dist = d2;
                            fallback_idx = i;
                        }
                    } else {
                        Entity* cand = &env->entities[i];
                        float dx = cand->traj_x[0] - end_x;
                        float dy = cand->traj_y[0] - end_y;
                        float d2 = dx * dx + dy * dy;
                        if (d2 > 25.0f) continue;
                        cand_heading = atan2f(cand->traj_y[1] - cand->traj_y[0],
                                              cand->traj_x[1] - cand->traj_x[0]);
                        if (fabsf(wrap_angle(cand_heading - end_heading)) > 0.5f) continue;
                        if (d2 < fallback_dist) {
                            fallback_dist = d2;
                            fallback_idx = i;
                        }
                    }
                }
            } else {
                for (int i = env->num_objects; i < env->num_entities; i++) {
                    if (i == current_lane_idx) continue;
                    Entity* cand = &env->entities[i];
                    if (cand->type != ROAD_LANE || cand->array_size < 2) continue;
                    float dx = cand->traj_x[0] - end_x;
                    float dy = cand->traj_y[0] - end_y;
                    float d2 = dx * dx + dy * dy;
                    if (d2 > 25.0f) continue;  // > 5m
                    float cand_heading = atan2f(cand->traj_y[1] - cand->traj_y[0],
                                                cand->traj_x[1] - cand->traj_x[0]);
                    if (fabsf(wrap_angle(cand_heading - end_heading)) > 0.5f) continue;  // > ~30°
                    if (d2 < fallback_dist) {
                        fallback_dist = d2;
                        fallback_idx = i;
                    }
                }
            }

            if (fallback_idx < 0) break;  // No continuation found — end route
            current_lane_idx = fallback_idx;
        } else if (cur->exit_lane_count == 1) {
            // Single exit lane — take it directly
            int next_idx = find_lane_entity_by_id(env, cur->exit_lanes[0]);
            if (next_idx < 0) break;
            current_lane_idx = next_idx;
        } else {
            // Multiple exit lanes — pick the one whose start is closest to
            // the current route end (lateral continuity, no lane jumps)
            float end_x = tmp_x[count - 1];
            float end_y = tmp_y[count - 1];
            float end_heading = ah;  // fallback to agent heading when count < 2
            if (count >= 2) {
                end_heading = atan2f(tmp_y[count-1] - tmp_y[count-2],
                                     tmp_x[count-1] - tmp_x[count-2]);
            }
            int best_exit_idx = -1;
            float best_exit_dist = INFINITY;
            for (int e = 0; e < cur->exit_lane_count; e++) {
                int cand_idx = find_lane_entity_by_id(env, cur->exit_lanes[e]);
                if (cand_idx < 0) continue;
                Entity* cand = &env->entities[cand_idx];
                if (cand->array_size < 2) continue;
                // Heading continuity check
                float cand_heading = atan2f(cand->traj_y[1] - cand->traj_y[0],
                                            cand->traj_x[1] - cand->traj_x[0]);
                if (fabsf(wrap_angle(cand_heading - end_heading)) > 0.5f) continue;  // > ~30°
                // Distance from route end to candidate start
                float dx = cand->traj_x[0] - end_x;
                float dy = cand->traj_y[0] - end_y;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_exit_dist) {
                    best_exit_dist = d2;
                    best_exit_idx = cand_idx;
                }
            }
            if (best_exit_idx < 0) break;
            current_lane_idx = best_exit_idx;
        }

        // Append points from the next lane (track cumulative length)
        Entity* next_lane = &env->entities[current_lane_idx];
        for (int p = 0; p < next_lane->array_size && count < MAX_ROUTE_POINTS && route_length < max_route_length; p++) {
            tmp_x[count] = next_lane->traj_x[p];
            tmp_y[count] = next_lane->traj_y[p];
            if (count > 0) {
                float dx = tmp_x[count] - tmp_x[count-1];
                float dy = tmp_y[count] - tmp_y[count-1];
                route_length += sqrtf(dx * dx + dy * dy);
            }
            count++;
        }
    }

    // Extend route linearly past last lane point to ensure it reaches the goal
    if (count >= 2) {
        float dx = tmp_x[count-1] - tmp_x[count-2];
        float dy = tmp_y[count-1] - tmp_y[count-2];
        float seg_len = sqrtf(dx * dx + dy * dy);
        if (seg_len > 0.001f) {
            float ux = dx / seg_len;
            float uy = dy / seg_len;
            int extend_limit = count + 30;  // add up to 30m extra
            if (extend_limit > MAX_ROUTE_POINTS) extend_limit = MAX_ROUTE_POINTS;
            while (count < extend_limit) {
                tmp_x[count] = tmp_x[count-1] + ux * 1.0f;
                tmp_y[count] = tmp_y[count-1] + uy * 1.0f;
                count++;
            }
        }
    }

    if (count < 2) {
        return;
    }

    // --- d) Resample to uniform 1m spacing ---
    count = resample_route_uniform(tmp_x, tmp_y, count, 1.0f, MAX_ROUTE_POINTS);

    if (count < 2) {
        return;
    }

    // --- e) Allocate single ref-counted RouteData with precomputed heading/trig/seg_len/curv/block-AABBs ---
    int num_blks = (count + 7) >> 3;
    size_t rbytes = (size_t)count * sizeof(float);
    size_t rpad_bytes = (size_t)(count + 8) * sizeof(float);
    size_t bbytes = (size_t)num_blks * 4 * sizeof(float);
    size_t ibytes = (size_t)count * sizeof(int);
    RouteData *rd = (RouteData *)malloc(sizeof(RouteData) + 2 * rpad_bytes + 6 * rbytes + bbytes + ibytes);
    if (!rd) {
        return;
    }
    rd->refcount = 1;
    rd->size = count;
    rd->num_blks = num_blks;
    float *base = (float *)(rd + 1);
    rd->x           = base;
    rd->y           = base + (count + 8);
    rd->heading     = rd->y + (count + 8);
    rd->cos_h       = rd->heading + count;
    rd->sin_h       = rd->cos_h + count;
    rd->seg_len     = rd->sin_h + count;
    rd->curv        = rd->seg_len + count;
    rd->max_curv_30 = rd->curv + count;
    rd->blk_aabb    = rd->max_curv_30 + count;
    rd->end_k_50m   = (int *)(rd->blk_aabb + (size_t)num_blks * 4);
    memcpy(rd->x, tmp_x, rbytes);
    memcpy(rd->y, tmp_y, rbytes);
    for (int p = 0; p < 8; p++) {
        rd->x[count + p] = NAN;
        rd->y[count + p] = NAN;
    }

    rd->seg_len[0] = 0.0f;
    rd->curv[0] = 0.0f;
    for (int k = 0; k < count - 1; k++) {
        float dx = rd->x[k + 1] - rd->x[k];
        float dy = rd->y[k + 1] - rd->y[k];
        float h = atan2f(dy, dx);
        rd->heading[k] = h;
        rd->cos_h[k] = cosf(h);
        rd->sin_h[k] = sinf(h);
        rd->seg_len[k + 1] = sqrtf(dx * dx + dy * dy);
    }
    rd->heading[count - 1] = rd->heading[count - 2];
    rd->cos_h[count - 1] = rd->cos_h[count - 2];
    rd->sin_h[count - 1] = rd->sin_h[count - 2];
    for (int k = 1; k < count - 1; k++) {
        float sl = rd->seg_len[k];
        rd->curv[k] = (sl >= 0.01f) ? (fabsf(wrap_angle(rd->heading[k] - rd->heading[k - 1])) / sl) : 0.0f;
    }
    rd->curv[count - 1] = 0.0f;
    // O(count) monotonic deque for exact 30-point sliding window max curvature
    {
        int dq[MAX_ROUTE_POINTS + 2];
        int head = 0, tail = 0;
        int lim_all = count - 1;
        int win_r = 1;
        for (int s = 0; s < count; s++) {
            int target_r = (s + 30 < lim_all) ? (s + 30) : lim_all;
            while (win_r < target_r) {
                float v = rd->curv[win_r];
                while (tail > head && rd->curv[dq[tail - 1]] <= v) tail--;
                dq[tail++] = win_r;
                win_r++;
            }
            while (head < tail && dq[head] <= s) head++;
            rd->max_curv_30[s] = (head < tail) ? rd->curv[dq[head]] : 0.0f;
        }
    }

    // Precompute 8-point block AABBs & exact 50m lookahead end indices
    for (int b = 0; b < num_blks; b++) {
        int k0 = b << 3;
        int k1 = k0 + 8;
        if (k1 > count) k1 = count;
        float minx = rd->x[k0], maxx = minx;
        float miny = rd->y[k0], maxy = miny;
        for (int k = k0 + 1; k < k1; k++) {
            float px = rd->x[k], py = rd->y[k];
            if (px < minx) minx = px;
            if (px > maxx) maxx = px;
            if (py < miny) miny = py;
            if (py > maxy) maxy = py;
        }
        float *bb = rd->blk_aabb + (size_t)b * 4;
        bb[0] = minx; bb[1] = maxx; bb[2] = miny; bb[3] = maxy;
    }
    {
        // O(count) two-pointer upper bound for 50m lookahead (+1e-3m margin; exact float32 cum_dist checked on hit)
        double acc = 0.0;
        int ek = 0;
        for (int s = 0; s < count; s++) {
            if (s > 0) acc -= (double)rd->seg_len[s];
            if (ek < s) {
                ek = s;
                acc = 0.0;
            }
            while (ek + 1 < count && acc + (double)rd->seg_len[ek + 1] <= 50.001) {
                ek++;
                acc += (double)rd->seg_len[ek];
            }
            rd->end_k_50m[s] = ek;
        }
    }

    agent->route_data = rd;
    agent->route_x = rd->x;
    agent->route_y = rd->y;
    agent->route_heading = rd->heading;
    agent->route_size = count;
    agent->route_cap = count;
    agent->route_progress = 0;
}

// Build lane routes for all active agents — called after set_start_position in c_reset
void build_lane_routes(Drive* env) {
    for (int i = 0; i < env->active_agent_count; i++) {
        build_route_for_agent(env, env->active_agent_indices[i]);
    }
    // Also build for static agents that might use IDM
    for (int i = 0; i < env->num_objects; i++) {
        if (env->entities[i].route_size == 0) {
            build_route_for_agent(env, i);
        }
    }
}

static inline void bbx_ensure_idm_routes(Drive* env) {
    if (__builtin_expect(!env->routes_dirty, 1)) return;
    env->routes_dirty = 0;
    for (int i = 0; i < env->active_agent_count; i++) {
        int agent_idx = env->active_agent_indices[i];
        Entity* e = &env->entities[agent_idx];
        if (e->movement_mode == MOVEMENT_IDM && e->route_size == 0) {
            build_route_for_agent(env, agent_idx);
        }
    }
}

// --- Phase 3: Bezier Trajectory Generation (V-Max) ---

// Find the closest point on the route to position (px, py), starting from start_idx
static int find_closest_route_point(Entity* agent, float px, float py, int start_idx) {
    int best = start_idx;
    float best_d2 = INFINITY;
    const int rsize = agent->route_size;
    const float *rx = agent->route_x;
    const float *ry = agent->route_y;
    const RouteData *rd = agent->route_data;
    if (rd != NULL && rd->blk_aabb != NULL && start_idx < rsize) {
        int b0 = start_idx >> 3;
        int k_end0 = (b0 + 1) << 3;
        if (k_end0 > rsize) k_end0 = rsize;
        for (int k = start_idx; k < k_end0; k++) {
            float dx = rx[k] - px;
            float dy = ry[k] - py;
            float d2 = dx * dx + dy * dy;
            if (d2 < best_d2) {
                best_d2 = d2;
                best = k;
            }
        }
        const int nblks = rd->num_blks;
        const float *baa = rd->blk_aabb;
        for (int b = b0 + 1; b < nblks; b++) {
            const float *bb = baa + (size_t)b * 4;
            if (_aabb_dist_sq_safe(px, py, bb[0], bb[1], bb[2], bb[3]) > best_d2) continue;
            int k0 = b << 3;
            int k1 = k0 + 8;
            if (k1 > rsize) k1 = rsize;
            for (int k = k0; k < k1; k++) {
                float dx = rx[k] - px;
                float dy = ry[k] - py;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best = k;
                }
            }
        }
        return best;
    }
    for (int k = start_idx; k < rsize; k++) {
        float dx = rx[k] - px;
        float dy = ry[k] - py;
        float d2 = dx * dx + dy * dy;
        if (d2 < best_d2) {
            best_d2 = d2;
            best = k;
        }
    }
    return best;
}

// Find route point at arc-length distance d from route_start_idx
static int find_route_point_at_distance(Entity* agent, int route_start_idx, float d) {
    float cumulative = 0.0f;
    const RouteData *rd = agent->route_data;
    if (rd != NULL) {
        const float *sl = rd->seg_len;
        int lim = agent->route_size - 1;
        for (int k = route_start_idx; k < lim; k++) {
            cumulative += sl[k + 1];
            if (cumulative >= d) return k + 1;
        }
        return lim;
    }
    for (int k = route_start_idx; k < agent->route_size - 1; k++) {
        float dx = agent->route_x[k+1] - agent->route_x[k];
        float dy = agent->route_y[k+1] - agent->route_y[k];
        cumulative += sqrtf(dx * dx + dy * dy);
        if (cumulative >= d) return k + 1;
    }
    return agent->route_size - 1;
}

// Compute max curvature in a window of route points
static float compute_max_curvature(Entity* agent, int start_idx, int end_idx) {
    float max_curv = 0.0f;
    const RouteData *rd = agent->route_data;
    int lim = (end_idx < agent->route_size - 1) ? end_idx : (agent->route_size - 1);
    if (rd != NULL) {
        if (rd->max_curv_30 != NULL && start_idx >= 0 && start_idx < rd->size &&
            lim == ((start_idx + 30 < agent->route_size - 1) ? (start_idx + 30) : (agent->route_size - 1))) {
            return rd->max_curv_30[start_idx];
        }
        const float *cv = rd->curv;
        for (int k = start_idx + 1; k < lim; k++) {
            float curv = cv[k];
            if (curv > max_curv) max_curv = curv;
        }
        return max_curv;
    }
    for (int k = start_idx + 1; k < lim; k++) {
        float h0 = agent->route_heading[k - 1];
        float h1 = agent->route_heading[k];
        float dx = agent->route_x[k] - agent->route_x[k - 1];
        float dy = agent->route_y[k] - agent->route_y[k - 1];
        float seg_len = sqrtf(dx * dx + dy * dy);
        if (seg_len < 0.01f) continue;
        float curv = fabsf(wrap_angle(h1 - h0)) / seg_len;
        if (curv > max_curv) max_curv = curv;
    }
    return max_curv;
}

// ============================================================================
// V-Max style IDM implementation
// ============================================================================

// --- OBB overlap check using Separating Axis Theorem (2D) ---
static inline int obb_overlap(float x1, float y1, float len1, float wid1, float yaw1,
                              float x2, float y2, float len2, float wid2, float yaw2) {
    return obb_overlap_cs(
        x1, y1, len1 * 0.5f, wid1 * 0.5f, cosf(yaw1), sinf(yaw1),
        x2, y2, len2 * 0.5f, wid2 * 0.5f, cosf(yaw2), sinf(yaw2));
}

typedef struct PackedIdmActor {
    float x, y, hl, hw, c, s, vx, vy, r;
    int ent_idx;
    int valid;
} PackedIdmActor;

typedef struct PackedIdmSoA {
    float x[MAX_AGENTS + 8];
    float y[MAX_AGENTS + 8];
    float r[MAX_AGENTS + 8];
    float hl[MAX_AGENTS];
    float hw[MAX_AGENTS];
    float c[MAX_AGENTS];
    float s[MAX_AGENTS];
    float vx[MAX_AGENTS];
    float vy[MAX_AGENTS];
    int ent_idx[MAX_AGENTS];
    int count;
} PackedIdmSoA;

#if BBX_HAVE_X86_SIMD
BBX_DRIVE_TARGET_AVX512 static int bbx_drive_idm_filter_soa_avx512(
    const PackedIdmSoA *soa,
    int agent_idx,
    float r1,
    float rmin_x, float rmax_x, float rmin_y, float rmax_y,
    int *out_slots, float *out_mr, float *out_mr2) {
    const int n = soa->count;
    const __m512 vr1 = _mm512_set1_ps(r1);
    const __m512 veps = _mm512_set1_ps(1e-3f);
    const __m512 v20 = _mm512_set1_ps(20.0f);
    const __m512 vxmin = _mm512_set1_ps(rmin_x);
    const __m512 vxmax = _mm512_set1_ps(rmax_x);
    const __m512 vymin = _mm512_set1_ps(rmin_y);
    const __m512 vymax = _mm512_set1_ps(rmax_y);
    int n_out = 0;
    for (int i = 0; i < n; i += 16) {
        int rem = n - i;
        __mmask16 kload = (rem >= 16) ? (__mmask16)0xFFFFu : (__mmask16)((1u << rem) - 1u);
        __m512 vx = _mm512_maskz_loadu_ps(kload, soa->x + i);
        __m512 vy = _mm512_maskz_loadu_ps(kload, soa->y + i);
        __m512 vr = _mm512_maskz_loadu_ps(kload, soa->r + i);
        __m512 vmr = _mm512_min_ps(v20, _mm512_add_ps(_mm512_add_ps(vr1, vr), veps));
        __mmask16 m0 = _mm512_mask_cmp_ps_mask(kload, vx, _mm512_sub_ps(vxmin, vmr), _CMP_GE_OQ);
        __mmask16 m1 = _mm512_mask_cmp_ps_mask(m0, vx, _mm512_add_ps(vxmax, vmr), _CMP_LE_OQ);
        __mmask16 m2 = _mm512_mask_cmp_ps_mask(m1, vy, _mm512_sub_ps(vymin, vmr), _CMP_GE_OQ);
        uint32_t m = (uint32_t)_mm512_mask_cmp_ps_mask(m2, vy, _mm512_add_ps(vymax, vmr), _CMP_LE_OQ);
        while (m) {
            int bit = __builtin_ctz(m);
            m &= m - 1u;
            int slot = i + bit;
            if (soa->ent_idx[slot] == agent_idx) continue;
            float mr = r1 + soa->r[slot] + 1e-3f;
            if (mr > 20.0f) mr = 20.0f;
            float mr2 = mr * mr;
            if (mr2 > 400.0f) mr2 = 400.0f;
            out_slots[n_out] = slot;
            out_mr[n_out] = mr;
            out_mr2[n_out] = mr2;
            n_out++;
        }
    }
    return n_out;
}

BBX_DRIVE_TARGET_AVX2 static int bbx_drive_idm_filter_soa_avx2(
    const PackedIdmSoA *soa,
    int agent_idx,
    float r1,
    float rmin_x, float rmax_x, float rmin_y, float rmax_y,
    int *out_slots, float *out_mr, float *out_mr2) {
    const int n = soa->count;
    const __m256 vr1 = _mm256_set1_ps(r1);
    const __m256 veps = _mm256_set1_ps(1e-3f);
    const __m256 v20 = _mm256_set1_ps(20.0f);
    const __m256 vxmin = _mm256_set1_ps(rmin_x);
    const __m256 vxmax = _mm256_set1_ps(rmax_x);
    const __m256 vymin = _mm256_set1_ps(rmin_y);
    const __m256 vymax = _mm256_set1_ps(rmax_y);
    int n_out = 0;
    for (int i = 0; i < n; i += 8) {
        __m256 vx = _mm256_loadu_ps(soa->x + i);
        __m256 vy = _mm256_loadu_ps(soa->y + i);
        __m256 vr = _mm256_loadu_ps(soa->r + i);
        __m256 vmr = _mm256_min_ps(v20, _mm256_add_ps(_mm256_add_ps(vr1, vr), veps));
        __m256 c0 = _mm256_cmp_ps(vx, _mm256_sub_ps(vxmin, vmr), _CMP_GE_OQ);
        __m256 c1 = _mm256_cmp_ps(vx, _mm256_add_ps(vxmax, vmr), _CMP_LE_OQ);
        __m256 c2 = _mm256_cmp_ps(vy, _mm256_sub_ps(vymin, vmr), _CMP_GE_OQ);
        __m256 c3 = _mm256_cmp_ps(vy, _mm256_add_ps(vymax, vmr), _CMP_LE_OQ);
        uint32_t m = (uint32_t)_mm256_movemask_ps(_mm256_and_ps(_mm256_and_ps(c0, c1), _mm256_and_ps(c2, c3)));
        int rem = n - i;
        if (rem < 8) m &= (1u << rem) - 1u;
        while (m) {
            int bit = __builtin_ctz(m);
            m &= m - 1u;
            int slot = i + bit;
            if (soa->ent_idx[slot] == agent_idx) continue;
            float mr = r1 + soa->r[slot] + 1e-3f;
            if (mr > 20.0f) mr = 20.0f;
            float mr2 = mr * mr;
            if (mr2 > 400.0f) mr2 = 400.0f;
            out_slots[n_out] = slot;
            out_mr[n_out] = mr;
            out_mr2[n_out] = mr2;
            n_out++;
        }
    }
    return n_out;
}

BBX_DRIVE_TARGET_AVX2 static uint32_t bbx_drive_idm_blk_kmask_avx2(
    const float *rx, const float *ry, int k0, int k_cnt, float ax, float ay, float mr2) {
    __m256 vdx = _mm256_sub_ps(_mm256_set1_ps(ax), _mm256_loadu_ps(rx + k0));
    __m256 vdy = _mm256_sub_ps(_mm256_set1_ps(ay), _mm256_loadu_ps(ry + k0));
    __m256 vd2 = _mm256_add_ps(_mm256_mul_ps(vdx, vdx), _mm256_mul_ps(vdy, vdy));
    uint32_t m = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(vd2, _mm256_set1_ps(mr2), _CMP_LE_OQ));
    if (k_cnt < 8) m &= (1u << k_cnt) - 1u;
    return m;
}
#endif

static float find_lead_on_route_soa(Drive* env, int agent_idx,
                                    const PackedIdmSoA* soa,
                                    float* out_lead_speed, int* out_has_leader) {
    Entity* agent = &env->entities[agent_idx];
    *out_has_leader = 0;
    *out_lead_speed = 0.0f;
    if (agent->route_size < 2) return 0.0f;

    int start = agent->route_progress;
    int rsize = agent->route_size;
    if (start >= rsize) return 0.0f;

    const RouteData *rd = agent->route_data;
    const float *rx = agent->route_x;
    const float *ry = agent->route_y;
    const float *rh = agent->route_heading;
    const float *r_cos = rd ? rd->cos_h : NULL;
    const float *r_sin = rd ? rd->sin_h : NULL;
    const float *r_slen = rd ? rd->seg_len : NULL;

    float rmin_x, rmax_x, rmin_y, rmax_y;
    int end_k = start;
    int use_blks = (rd != NULL && rd->blk_aabb != NULL && rd->end_k_50m != NULL);
    int b_lo = start >> 3;
    int b_hi = b_lo;
    if (use_blks) {
        end_k = rd->end_k_50m[start];
        b_hi = end_k >> 3;
        const float *bb0 = rd->blk_aabb + (size_t)b_lo * 4;
        rmin_x = bb0[0]; rmax_x = bb0[1]; rmin_y = bb0[2]; rmax_y = bb0[3];
        for (int b = b_lo + 1; b <= b_hi; b++) {
            const float *bb = rd->blk_aabb + (size_t)b * 4;
            if (bb[0] < rmin_x) rmin_x = bb[0];
            if (bb[1] > rmax_x) rmax_x = bb[1];
            if (bb[2] < rmin_y) rmin_y = bb[2];
            if (bb[3] > rmax_y) rmax_y = bb[3];
        }
    } else {
        rmin_x = rmax_x = rx[start];
        rmin_y = rmax_y = ry[start];
        float cum_scan = 0.0f;
        for (int k = start + 1; k < rsize; k++) {
            float sl = r_slen ? r_slen[k] : sqrtf((rx[k] - rx[k - 1]) * (rx[k] - rx[k - 1]) +
                                                  (ry[k] - ry[k - 1]) * (ry[k] - ry[k - 1]));
            cum_scan += sl;
            if (cum_scan > 50.0f) break;
            end_k = k;
            float px = rx[k], py = ry[k];
            if (px < rmin_x) rmin_x = px;
            if (px > rmax_x) rmax_x = px;
            if (py < rmin_y) rmin_y = py;
            if (py > rmax_y) rmax_y = py;
        }
    }

    float hl1 = agent->length * 0.5f;
    float hw1 = agent->width * 0.5f;
    float r1 = sqrtf(hl1 * hl1 + hw1 * hw1);

    int near_slots[MAX_AGENTS];
    float near_mr[MAX_AGENTS];
    float near_mr2[MAX_AGENTS];
    int n_nearby = 0;
    const int use_avx2 = bbx_drive_has_avx2();
    const int use_avx512 = bbx_drive_has_avx512();
    (void)use_avx2;
    (void)use_avx512;
#if BBX_HAVE_X86_SIMD
    if (use_avx512 && soa->count >= 16) {
        n_nearby = bbx_drive_idm_filter_soa_avx512(
            soa, agent_idx, r1, rmin_x, rmax_x, rmin_y, rmax_y,
            near_slots, near_mr, near_mr2);
    } else if (use_avx2 && soa->count >= 8) {
        n_nearby = bbx_drive_idm_filter_soa_avx2(
            soa, agent_idx, r1, rmin_x, rmax_x, rmin_y, rmax_y,
            near_slots, near_mr, near_mr2);
    } else
#endif
    {
        for (int i = 0; i < soa->count; i++) {
            if (soa->ent_idx[i] == agent_idx) continue;
            float ax2 = soa->x[i], ay2 = soa->y[i];
            if (isnan(ax2)) continue;
            float mr = r1 + soa->r[i] + 1e-3f;
            if (mr > 20.0f) mr = 20.0f;
            if (ax2 < rmin_x - mr || ax2 > rmax_x + mr ||
                ay2 < rmin_y - mr || ay2 > rmax_y + mr) {
                continue;
            }
            float mr2 = mr * mr;
            if (mr2 > 400.0f) mr2 = 400.0f;
            near_slots[n_nearby] = i;
            near_mr[n_nearby] = mr;
            near_mr2[n_nearby] = mr2;
            n_nearby++;
        }
    }
    if (n_nearby == 0) return 0.0f;

    if (use_blks) {
        int blk_slots[MAX_AGENTS];
        float blk_mr2[MAX_AGENTS];
        const float *baa = rd->blk_aabb;
        for (int b = b_lo; b <= b_hi; b++) {
            const float *bb = baa + (size_t)b * 4;
            float bminx = bb[0], bmaxx = bb[1], bminy = bb[2], bmaxy = bb[3];
            int blk_n = 0;
            for (int n = 0; n < n_nearby; n++) {
                int s = near_slots[n];
                float pad = near_mr[n] + 1e-4f;
                float ax2 = soa->x[s], ay2 = soa->y[s];
                if (ax2 < bminx - pad || ax2 > bmaxx + pad ||
                    ay2 < bminy - pad || ay2 > bmaxy + pad) {
                    continue;
                }
                blk_slots[blk_n] = s;
                blk_mr2[blk_n] = near_mr2[n];
                blk_n++;
            }
            if (blk_n == 0) continue;
            int k0 = (b == b_lo) ? start : (b << 3);
            int k1 = (b == b_hi) ? end_k : ((b << 3) + 7);
            int k_cnt = k1 - k0 + 1;
            (void)k_cnt;
            if (blk_n == 1) {
                int s = blk_slots[0];
                float ax2 = soa->x[s], ay2 = soa->y[s], mr2 = blk_mr2[0];
#if BBX_HAVE_X86_SIMD
                if (use_avx2) {
                    uint32_t km = bbx_drive_idm_blk_kmask_avx2(rx, ry, k0, k_cnt, ax2, ay2, mr2);
                    while (km) {
                        int bit = __builtin_ctz(km);
                        km &= km - 1u;
                        int k = k0 + bit;
                        if (obb_overlap_cs(rx[k], ry[k], hl1, hw1, r_cos[k], r_sin[k],
                                           ax2, ay2, soa->hl[s], soa->hw[s], soa->c[s], soa->s[s])) {
                            float cum_dist = 0.0f;
                            for (int j = start + 1; j <= k; j++) cum_dist += r_slen[j];
                            if (cum_dist > 50.0f) return 0.0f;
                            *out_has_leader = 1;
                            *out_lead_speed = sqrtf(soa->vx[s] * soa->vx[s] + soa->vy[s] * soa->vy[s]);
                            return cum_dist;
                        }
                    }
                    continue;
                }
#endif
                for (int k = k0; k <= k1; k++) {
                    float odx = ax2 - rx[k];
                    float ody = ay2 - ry[k];
                    if (odx * odx + ody * ody > mr2) continue;
                    if (obb_overlap_cs(rx[k], ry[k], hl1, hw1, r_cos[k], r_sin[k],
                                       ax2, ay2, soa->hl[s], soa->hw[s], soa->c[s], soa->s[s])) {
                        float cum_dist = 0.0f;
                        for (int j = start + 1; j <= k; j++) cum_dist += r_slen[j];
                        if (cum_dist > 50.0f) return 0.0f;
                        *out_has_leader = 1;
                        *out_lead_speed = sqrtf(soa->vx[s] * soa->vx[s] + soa->vy[s] * soa->vy[s]);
                        return cum_dist;
                    }
                }
            } else {
#if BBX_HAVE_X86_SIMD
                if (use_avx2) {
                    uint8_t kmasks[MAX_AGENTS];
                    uint32_t any_km = 0u;
                    for (int m = 0; m < blk_n; m++) {
                        int s = blk_slots[m];
                        uint32_t km = bbx_drive_idm_blk_kmask_avx2(rx, ry, k0, k_cnt, soa->x[s], soa->y[s], blk_mr2[m]);
                        kmasks[m] = (uint8_t)km;
                        any_km |= km;
                    }
                    while (any_km) {
                        int bit = __builtin_ctz(any_km);
                        any_km &= any_km - 1u;
                        uint8_t bmask = (uint8_t)(1u << bit);
                        int k = k0 + bit;
                        float px = rx[k], py = ry[k], ck = r_cos[k], sk = r_sin[k];
                        for (int m = 0; m < blk_n; m++) {
                            if (!(kmasks[m] & bmask)) continue;
                            int s = blk_slots[m];
                            if (obb_overlap_cs(px, py, hl1, hw1, ck, sk,
                                               soa->x[s], soa->y[s], soa->hl[s], soa->hw[s], soa->c[s], soa->s[s])) {
                                float cum_dist = 0.0f;
                                for (int j = start + 1; j <= k; j++) cum_dist += r_slen[j];
                                if (cum_dist > 50.0f) return 0.0f;
                                *out_has_leader = 1;
                                *out_lead_speed = sqrtf(soa->vx[s] * soa->vx[s] + soa->vy[s] * soa->vy[s]);
                                return cum_dist;
                            }
                        }
                    }
                    continue;
                }
#endif
                for (int k = k0; k <= k1; k++) {
                    float px = rx[k], py = ry[k];
                    for (int m = 0; m < blk_n; m++) {
                        int s = blk_slots[m];
                        float odx = soa->x[s] - px;
                        float ody = soa->y[s] - py;
                        if (odx * odx + ody * ody > blk_mr2[m]) continue;
                        if (obb_overlap_cs(px, py, hl1, hw1, r_cos[k], r_sin[k],
                                           soa->x[s], soa->y[s], soa->hl[s], soa->hw[s], soa->c[s], soa->s[s])) {
                            float cum_dist = 0.0f;
                            for (int j = start + 1; j <= k; j++) cum_dist += r_slen[j];
                            if (cum_dist > 50.0f) return 0.0f;
                            *out_has_leader = 1;
                            *out_lead_speed = sqrtf(soa->vx[s] * soa->vx[s] + soa->vy[s] * soa->vy[s]);
                            return cum_dist;
                        }
                    }
                }
            }
        }
        return 0.0f;
    }

    float cum_dist = 0.0f;
    for (int k = start; k <= end_k; k++) {
        if (k > start) {
            cum_dist += r_slen ? r_slen[k] : sqrtf((rx[k] - rx[k - 1]) * (rx[k] - rx[k - 1]) +
                                                   (ry[k] - ry[k - 1]) * (ry[k] - ry[k - 1]));
        }
        float px = rx[k], py = ry[k];
        int have_cs = (r_cos != NULL);
        float c1 = have_cs ? r_cos[k] : 1.0f;
        float s1 = have_cs ? r_sin[k] : 0.0f;
        for (int n = 0; n < n_nearby; n++) {
            int s = near_slots[n];
            float odx = soa->x[s] - px;
            float ody = soa->y[s] - py;
            if (odx * odx + ody * ody > near_mr2[n]) continue;
            if (!have_cs) {
                float yaw = rh[k];
                c1 = cosf(yaw);
                s1 = sinf(yaw);
                have_cs = 1;
            }
            if (obb_overlap_cs(px, py, hl1, hw1, c1, s1,
                               soa->x[s], soa->y[s], soa->hl[s], soa->hw[s], soa->c[s], soa->s[s])) {
                *out_has_leader = 1;
                *out_lead_speed = sqrtf(soa->vx[s] * soa->vx[s] + soa->vy[s] * soa->vy[s]);
                return cum_dist;
            }
        }
    }
    return 0.0f;
}

static void find_leading_vehicle_soa(
    Drive* env, int agent_idx,
    const PackedIdmSoA* soa,
    int* out_has_leader, float* out_lead_dist, float* out_lead_speed) {
    Entity* agent = &env->entities[agent_idx];
    *out_has_leader = 0;
    *out_lead_dist = 0.0f;
    *out_lead_speed = 0.0f;
    float min_distance = 100.0f;
    int best = -1;
    for (int i = 0; i < soa->count; i++) {
        if (soa->ent_idx[i] == agent_idx) continue;
        float ax2 = soa->x[i], ay2 = soa->y[i];
        if (isnan(ax2)) continue;
        float dx = ax2 - agent->x;
        float dy = ay2 - agent->y;
        if (dx * dx + dy * dy > 900.0f) continue;
        float dot = dx * agent->heading_x + dy * agent->heading_y;
        if (dot <= 0.0f) continue;
        float lat = fabsf(dx * agent->heading_y - dy * agent->heading_x);
        if (lat < 1.5f && dot < min_distance) {
            min_distance = dot;
            best = i;
        }
    }
    if (best >= 0) {
        *out_has_leader = 1;
        float dx = soa->x[best] - agent->x;
        float dy = soa->y[best] - agent->y;
        float ld = sqrtf(dx * dx + dy * dy) - agent->length * 0.5f - soa->hl[best];
        if (ld < 0.1f) ld = 0.1f;
        *out_lead_dist = ld;
        *out_lead_speed = sqrtf(soa->vx[best] * soa->vx[best] + soa->vy[best] * soa->vy[best]);
    }
}

// --- Find leading vehicle via OBB overlap along route (V-Max style) ---
// Uses exact 50m route corridor AABB + tight (r1+r2)^2 circumcircle pruning + precomputed route trig/seg_len.
static float find_lead_on_route_ex(Drive* env, int agent_idx,
                                   const PackedIdmActor* packed_actors, int n_packed,
                                   float* out_lead_speed, int* out_has_leader) {
    Entity* agent = &env->entities[agent_idx];
    *out_has_leader = 0;
    *out_lead_speed = 0.0f;
    if (agent->route_size < 2) return 0.0f;

    int start = agent->route_progress;
    int rsize = agent->route_size;
    if (start >= rsize) return 0.0f;

    const RouteData *rd = agent->route_data;
    const float *rx = agent->route_x;
    const float *ry = agent->route_y;
    const float *rh = agent->route_heading;
    const float *r_cos = rd ? rd->cos_h : NULL;
    const float *r_sin = rd ? rd->sin_h : NULL;
    const float *r_slen = rd ? rd->seg_len : NULL;

    // 1. Compute exact [start..end_k] 50m route slice & tight route AABB (L1-resident)
    float rmin_x, rmax_x, rmin_y, rmax_y;
    int end_k = start;
    int use_blks = (rd != NULL && rd->blk_aabb != NULL && rd->end_k_50m != NULL);
    int b_lo = start >> 3;
    int b_hi = b_lo;
    if (use_blks) {
        end_k = rd->end_k_50m[start];
        b_hi = end_k >> 3;
        const float *bb0 = rd->blk_aabb + (size_t)b_lo * 4;
        rmin_x = bb0[0]; rmax_x = bb0[1]; rmin_y = bb0[2]; rmax_y = bb0[3];
        for (int b = b_lo + 1; b <= b_hi; b++) {
            const float *bb = rd->blk_aabb + (size_t)b * 4;
            if (bb[0] < rmin_x) rmin_x = bb[0];
            if (bb[1] > rmax_x) rmax_x = bb[1];
            if (bb[2] < rmin_y) rmin_y = bb[2];
            if (bb[3] > rmax_y) rmax_y = bb[3];
        }
    } else {
        rmin_x = rmax_x = rx[start];
        rmin_y = rmax_y = ry[start];
        float cum_scan = 0.0f;
        for (int k = start + 1; k < rsize; k++) {
            float sl = r_slen ? r_slen[k] : sqrtf((rx[k] - rx[k - 1]) * (rx[k] - rx[k - 1]) +
                                                  (ry[k] - ry[k - 1]) * (ry[k] - ry[k - 1]));
            cum_scan += sl;
            if (cum_scan > 50.0f) break;
            end_k = k;
            float px = rx[k], py = ry[k];
            if (px < rmin_x) rmin_x = px;
            if (px > rmax_x) rmax_x = px;
            if (py < rmin_y) rmin_y = py;
            if (py > rmax_y) rmax_y = py;
        }
    }

    float hl1 = agent->length * 0.5f;
    float hw1 = agent->width * 0.5f;
    float r1 = sqrtf(hl1 * hl1 + hw1 * hw1);

    typedef struct NearbyActor {
        float x, y, hl, hw, c, s, vx, vy, mr, mr2;
    } NearbyActor;
    NearbyActor nearby[MAX_AGENTS];
    int n_nearby = 0;

    if (packed_actors != NULL) {
        for (int ii = 0; ii < n_packed; ii++) {
            const PackedIdmActor *pa = &packed_actors[ii];
            if (!pa->valid || pa->ent_idx == agent_idx) continue;
            float mr = r1 + pa->r + 1e-3f;
            if (mr > 20.0f) mr = 20.0f;
            if (pa->x < rmin_x - mr || pa->x > rmax_x + mr ||
                pa->y < rmin_y - mr || pa->y > rmax_y + mr) {
                continue;
            }
            NearbyActor *na = &nearby[n_nearby++];
            na->x = pa->x;
            na->y = pa->y;
            na->hl = pa->hl;
            na->hw = pa->hw;
            na->c = pa->c;
            na->s = pa->s;
            na->vx = pa->vx;
            na->vy = pa->vy;
            na->mr = mr;
            float mr2 = mr * mr;
            na->mr2 = (mr2 > 400.0f) ? 400.0f : mr2;
        }
    } else {
        int num_actors = env->num_actors;
        int active_count = env->active_agent_count;
        const int *active_idx = env->active_agent_indices;
        const int *static_idx = env->static_agent_indices;
        Entity *entities = env->entities;
        for (int ii = 0; ii < num_actors; ii++) {
            int i = (ii < active_count) ? active_idx[ii] : static_idx[ii - active_count];
            if (i == -1 || i == agent_idx) continue;
            Entity* o = &entities[i];
            if (o->type < VEHICLE || o->type > CYCLIST) continue;
            if (o->x == INVALID_POSITION || o->removed) continue;
            float o_hl = o->length * 0.5f;
            float o_hw = o->width * 0.5f;
            float o_r = sqrtf(o_hl * o_hl + o_hw * o_hw);
            float mr = r1 + o_r + 1e-3f;
            if (mr > 20.0f) mr = 20.0f;
            if (o->x < rmin_x - mr || o->x > rmax_x + mr ||
                o->y < rmin_y - mr || o->y > rmax_y + mr) {
                continue;
            }
            NearbyActor *na = &nearby[n_nearby++];
            na->x = o->x;
            na->y = o->y;
            na->hl = o_hl;
            na->hw = o_hw;
            na->c = o->heading_x;
            na->s = o->heading_y;
            na->vx = o->vx;
            na->vy = o->vy;
            na->mr = mr;
            float mr2 = mr * mr;
            na->mr2 = (mr2 > 400.0f) ? 400.0f : mr2;
        }
    }
    if (n_nearby == 0) return 0.0f;

    if (use_blks) {
        // Block-level AABB pruning in ascending block & (k, n) order: skips 8-point blocks
        // with zero overlapping actors while preserving bit-exact first-hit leader & distance.
        int blk_idx[MAX_AGENTS];
        const float *baa = rd->blk_aabb;
        for (int b = b_lo; b <= b_hi; b++) {
            const float *bb = baa + (size_t)b * 4;
            float bminx = bb[0], bmaxx = bb[1], bminy = bb[2], bmaxy = bb[3];
            int blk_n = 0;
            for (int n = 0; n < n_nearby; n++) {
                float pad = nearby[n].mr + 1e-4f;
                if (nearby[n].x < bminx - pad || nearby[n].x > bmaxx + pad ||
                    nearby[n].y < bminy - pad || nearby[n].y > bmaxy + pad) {
                    continue;
                }
                blk_idx[blk_n++] = n;
            }
            if (blk_n == 0) continue;
            int k0 = (b == b_lo) ? start : (b << 3);
            int k1 = (b == b_hi) ? end_k : ((b << 3) + 7);
            if (blk_n == 1) {
                const NearbyActor *na = &nearby[blk_idx[0]];
                float ax2 = na->x, ay2 = na->y, mr2 = na->mr2;
                for (int k = k0; k <= k1; k++) {
                    float odx = ax2 - rx[k];
                    float ody = ay2 - ry[k];
                    if (odx * odx + ody * ody > mr2) continue;
                    if (obb_overlap_cs(rx[k], ry[k], hl1, hw1, r_cos[k], r_sin[k],
                                       ax2, ay2, na->hl, na->hw, na->c, na->s)) {
                        float cum_dist = 0.0f;
                        for (int j = start + 1; j <= k; j++) cum_dist += r_slen[j];
                        if (cum_dist > 50.0f) return 0.0f;
                        *out_has_leader = 1;
                        *out_lead_speed = sqrtf(na->vx * na->vx + na->vy * na->vy);
                        return cum_dist;
                    }
                }
            } else {
                for (int k = k0; k <= k1; k++) {
                    float px = rx[k];
                    float py = ry[k];
                    for (int m = 0; m < blk_n; m++) {
                        const NearbyActor *na = &nearby[blk_idx[m]];
                        float odx = na->x - px;
                        float ody = na->y - py;
                        if (odx * odx + ody * ody > na->mr2) continue;
                        if (obb_overlap_cs(px, py, hl1, hw1, r_cos[k], r_sin[k],
                                           na->x, na->y, na->hl, na->hw, na->c, na->s)) {
                            float cum_dist = 0.0f;
                            for (int j = start + 1; j <= k; j++) cum_dist += r_slen[j];
                            if (cum_dist > 50.0f) return 0.0f;
                            *out_has_leader = 1;
                            *out_lead_speed = sqrtf(na->vx * na->vx + na->vy * na->vy);
                            return cum_dist;
                        }
                    }
                }
            }
        }
        return 0.0f;
    }

    float cum_dist = 0.0f;
    for (int k = start; k <= end_k; k++) {
        if (k > start) {
            cum_dist += r_slen ? r_slen[k] : sqrtf((rx[k] - rx[k - 1]) * (rx[k] - rx[k - 1]) +
                                                   (ry[k] - ry[k - 1]) * (ry[k] - ry[k - 1]));
        }

        float px = rx[k];
        float py = ry[k];
        int have_cs = (r_cos != NULL);
        float c1 = have_cs ? r_cos[k] : 1.0f;
        float s1 = have_cs ? r_sin[k] : 0.0f;

        for (int n = 0; n < n_nearby; n++) {
            float odx = nearby[n].x - px;
            float ody = nearby[n].y - py;
            if (odx * odx + ody * ody > nearby[n].mr2) continue;
            if (!have_cs) {
                float yaw = rh[k];
                c1 = cosf(yaw);
                s1 = sinf(yaw);
                have_cs = 1;
            }
            if (obb_overlap_cs(px, py, hl1, hw1, c1, s1,
                               nearby[n].x, nearby[n].y, nearby[n].hl, nearby[n].hw,
                               nearby[n].c, nearby[n].s)) {
                *out_has_leader = 1;
                *out_lead_speed = sqrtf(nearby[n].vx * nearby[n].vx + nearby[n].vy * nearby[n].vy);
                return cum_dist;
            }
        }
    }
    return 0.0f;
}

static float find_lead_on_route(Drive* env, int agent_idx,
                                float* out_lead_speed, int* out_has_leader) {
    return find_lead_on_route_ex(env, agent_idx, NULL, 0, out_lead_speed, out_has_leader);
}

// --- V-Max Bezier trajectory + arc-length interpolation ---
// Lazy evaluation stops as soon as cumulative arc length reaches target_dist = new_speed * dt
// (typically after 2-5 Bezier points instead of computing 200 points with trig).
static void generate_vmax_trajectory(Entity* agent, float new_speed, float dt,
                                     float* out_x, float* out_y) {
    int cp = agent->route_progress;
    if (cp >= agent->route_size - 1) cp = agent->route_size - 2;
    if (cp < 0) cp = 0;

    float target_dist = new_speed * dt;
    if (target_dist <= 0.0f) { *out_x = agent->x; *out_y = agent->y; return; }

    // Velocity (use heading as fallback when nearly stationary)
    float spd = sqrtf(agent->vx * agent->vx + agent->vy * agent->vy);
    float vx = (spd > 0.01f) ? agent->vx : agent->heading_x * 0.01f;
    float vy = (spd > 0.01f) ? agent->vy : agent->heading_y * 0.01f;
    float vel_norm = sqrtf(vx * vx + vy * vy);
    float vel_dir_x = vx / fmaxf(vel_norm, 0.001f);
    float vel_dir_y = vy / fmaxf(vel_norm, 0.001f);

    // Route direction at closest point (use precomputed cos/sin when available)
    const RouteData *rd = agent->route_data;
    float route_dir_x = rd ? rd->cos_h[cp] : cosf(agent->route_heading[cp]);
    float route_dir_y = rd ? rd->sin_h[cp] : sinf(agent->route_heading[cp]);

    // Alignment & curvature (V-Max formulas)
    float alignment = vel_dir_x * route_dir_x + vel_dir_y * route_dir_y;
    float alignment_scaling = 1.0f - 0.5f * alignment;

    int window_end = (cp + 30 < agent->route_size) ? cp + 30 : agent->route_size;
    float max_curvature = compute_max_curvature(agent, cp, window_end);

    float d_merge = (5.0f + 0.5f * new_speed - 0.5f * max_curvature) * alignment_scaling;
    float h_merge = (new_speed > 0.1f) ? d_merge / new_speed : 1.0f;
    if (h_merge < 0.3f) h_merge = 0.3f;
    if (h_merge > 4.0f) h_merge = 4.0f;
    d_merge = h_merge * new_speed;

    // Find blending point on route at distance d_merge
    int blend_idx = find_route_point_at_distance(agent, cp, d_merge);
    float lat_off = agent->idm_lateral_offset;

    float b_cos = rd ? rd->cos_h[blend_idx] : cosf(agent->route_heading[blend_idx]);
    float b_sin = rd ? rd->sin_h[blend_idx] : sinf(agent->route_heading[blend_idx]);
    float blend_x = agent->route_x[blend_idx] + lat_off * (-b_sin);
    float blend_y = agent->route_y[blend_idx] + lat_off * b_cos;

    // Cubic Bezier control points
    float P0x = agent->x,                          P0y = agent->y;
    float P1x = P0x + vx * h_merge / 3.0f,         P1y = P0y + vy * h_merge / 3.0f;
    float P3x = blend_x,                            P3y = blend_y;
    float P2x = (2.0f * P3x + P1x) / 3.0f,         P2y = (2.0f * P3y + P1y) / 3.0f;

    #define VMAX_BEZ_SAMPLES 20
    #define VMAX_MAX_PATH 200
    // Compile-time exact IEEE-754 float32 Bernstein cubic weights for i = 0..19 (t = i / 19).
    static const float s_bez_w[VMAX_BEZ_SAMPLES][4] = {
        {1.0f, 0.0f, 0.0f, 0.0f},
        {0x1.b3568ep-1f, 0x1.2239b4p-3f, 0x1.01fa68p-7f, 0x1.31c07cp-13f},
        {0x1.6ebcecp-1f, 0x1.02dfb8p-2f, 0x1.e74ac4p-6f, 0x1.31c07cp-10f},
        {0x1.31c07cp-1f, 0x1.57f888p-2f, 0x1.01fa64p-4f, 0x1.01fa64p-8f},
        {0x1.f7dd0ep-2f, 0x1.93174p-2f, 0x1.adf6acp-4f, 0x1.31c07cp-7f},
        {0x1.99a8e2p-2f, 0x1.b6ebcep-2f, 0x1.3983dcp-3f, 0x1.2a95f8p-6f},
        {0x1.47ff1cp-2f, 0x1.c62624p-2f, 0x1.a336e6p-3f, 0x1.01fa64p-5f},
        {0x1.01fa64p-2f, 0x1.c3763p-2f, 0x1.075a48p-2f, 0x1.99a8e2p-5f},
        {0x1.8d6aeep-3f, 0x1.b18becp-2f, 0x1.3b4e7ep-2f, 0x1.31c07cp-4f},
        {0x1.2a95f8p-3f, 0x1.931744p-2f, 0x1.6ac822p-2f, 0x1.b3568ep-4f},
        {0x1.b3568ap-4f, 0x1.6ac82p-2f, 0x1.93174p-2f, 0x1.2a95f8p-3f},
        {0x1.31c07cp-4f, 0x1.3b4e7cp-2f, 0x1.b18becp-2f, 0x1.8d6aeep-3f},
        {0x1.99a8eap-5f, 0x1.075a4ap-2f, 0x1.c37634p-2f, 0x1.01fa64p-2f},
        {0x1.01fa64p-5f, 0x1.a336e4p-3f, 0x1.c62626p-2f, 0x1.47ff1cp-2f},
        {0x1.2a95f8p-6f, 0x1.3983dep-3f, 0x1.b6ebdp-2f, 0x1.99a8e2p-2f},
        {0x1.31c072p-7f, 0x1.adf6a6p-4f, 0x1.93173ep-2f, 0x1.f7dd14p-2f},
        {0x1.01fa64p-8f, 0x1.01fa66p-4f, 0x1.57f888p-2f, 0x1.31c07cp-1f},
        {0x1.31c082p-10f, 0x1.e74accp-6f, 0x1.02dfbap-2f, 0x1.6ebcecp-1f},
        {0x1.31c06p-13f, 0x1.01fa5ap-7f, 0x1.2239acp-3f, 0x1.b3568ep-1f},
        {0x0p+0f, 0x0p+0f, 0x0p+0f, 0x1p+0f}
    };
    float prev_x = P0x, prev_y = P0y;
    float cum = 0.0f;
    int n_pts = 1;

    // Lazy Bezier sampling (i = 1..19)
    for (int i = 1; i < VMAX_BEZ_SAMPLES; i++) {
        float w0 = s_bez_w[i][0], w1 = s_bez_w[i][1], w2 = s_bez_w[i][2], w3 = s_bez_w[i][3];
        float cx = w0 * P0x + w1 * P1x + w2 * P2x + w3 * P3x;
        float cy = w0 * P0y + w1 * P1y + w2 * P2y + w3 * P3y;
        float dx = cx - prev_x;
        float dy = cy - prev_y;
        float seg = sqrtf(dx * dx + dy * dy);
        if (cum + seg >= target_dist) {
            float frac = (seg > 0.0001f) ? (target_dist - cum) / seg : 0.0f;
            *out_x = prev_x + frac * dx;
            *out_y = prev_y + frac * dy;
            return;
        }
        cum += seg;
        prev_x = cx;
        prev_y = cy;
        n_pts++;
    }

    // Only walk remaining route points if target_dist wasn't reached on the Bezier curve
    for (int k = blend_idx; k < agent->route_size && n_pts < VMAX_MAX_PATH; k++, n_pts++) {
        float cx, cy;
        if (lat_off != 0.0f) {
            float r_cos = rd ? rd->cos_h[k] : cosf(agent->route_heading[k]);
            float r_sin = rd ? rd->sin_h[k] : sinf(agent->route_heading[k]);
            cx = agent->route_x[k] + lat_off * (-r_sin);
            cy = agent->route_y[k] + lat_off * r_cos;
        } else {
            cx = agent->route_x[k];
            cy = agent->route_y[k];
        }
        float dx = cx - prev_x;
        float dy = cy - prev_y;
        float seg = sqrtf(dx * dx + dy * dy);
        if (cum + seg >= target_dist) {
            float frac = (seg > 0.0001f) ? (target_dist - cum) / seg : 0.0f;
            *out_x = prev_x + frac * dx;
            *out_y = prev_y + frac * dy;
            return;
        }
        cum += seg;
        prev_x = cx;
        prev_y = cy;
    }

    *out_x = prev_x;
    *out_y = prev_y;
}

// --- Heading-based leader detection (fallback when no route) ---
static void find_leading_vehicle_ex(
    Drive* env, int agent_idx,
    const PackedIdmActor* packed_actors, int n_packed,
    int* out_has_leader, float* out_lead_dist, float* out_lead_speed) {
    Entity* agent = &env->entities[agent_idx];
    *out_has_leader = 0;
    *out_lead_dist = 0.0f;
    *out_lead_speed = 0.0f;
    float min_distance = 100.0f;

    if (packed_actors != NULL) {
        int best = -1;
        for (int ii = 0; ii < n_packed; ii++) {
            const PackedIdmActor* pa = &packed_actors[ii];
            if (!pa->valid || pa->ent_idx == agent_idx) continue;
            float dx = pa->x - agent->x;
            float dy = pa->y - agent->y;
            if (dx * dx + dy * dy > 900.0f) continue;  // > 30m
            float dot = dx * agent->heading_x + dy * agent->heading_y;
            if (dot <= 0.0f) continue;
            float lat = fabsf(dx * agent->heading_y - dy * agent->heading_x);
            if (lat < 1.5f && dot < min_distance) {
                min_distance = dot;
                best = ii;
            }
        }
        if (best >= 0) {
            const PackedIdmActor* pa = &packed_actors[best];
            *out_has_leader = 1;
            float dx = pa->x - agent->x;
            float dy = pa->y - agent->y;
            float ld = sqrtf(dx * dx + dy * dy) - agent->length * 0.5f - pa->hl;
            if (ld < 0.1f) ld = 0.1f;
            *out_lead_dist = ld;
            *out_lead_speed = sqrtf(pa->vx * pa->vx + pa->vy * pa->vy);
        }
        return;
    }

    Entity* closest_leader = NULL;
    int num_actors = env->num_actors;
    int active_count = env->active_agent_count;
    for (int ii = 0; ii < num_actors; ii++) {
        int i = (ii < active_count) ? env->active_agent_indices[ii] : env->static_agent_indices[ii - active_count];
        if (i == -1 || i == agent_idx) continue;
        Entity* other = &env->entities[i];
        if (other->type < VEHICLE || other->type > CYCLIST) continue;
        if (other->x == INVALID_POSITION) continue;

        float dx = other->x - agent->x;
        float dy = other->y - agent->y;
        if (dx * dx + dy * dy > 900.0f) continue;  // > 30m

        float dot = dx * agent->heading_x + dy * agent->heading_y;
        if (dot <= 0.0f) continue;

        float lat = fabsf(dx * agent->heading_y - dy * agent->heading_x);
        if (lat < 1.5f && dot < min_distance) {
            min_distance = dot;
            closest_leader = other;
        }
    }
    if (closest_leader) {
        *out_has_leader = 1;
        float dx = closest_leader->x - agent->x;
        float dy = closest_leader->y - agent->y;
        float ld = sqrtf(dx * dx + dy * dy) - agent->length * 0.5f - closest_leader->length * 0.5f;
        if (ld < 0.1f) ld = 0.1f;
        *out_lead_dist = ld;
        *out_lead_speed = sqrtf(closest_leader->vx * closest_leader->vx + closest_leader->vy * closest_leader->vy);
    }
}

Entity* find_leading_vehicle(Drive* env, int agent_idx) {
    Entity* agent = &env->entities[agent_idx];
    Entity* closest_leader = NULL;
    float min_distance = 100.0f;

    int num_actors = env->num_actors;
    int active_count = env->active_agent_count;
    for (int ii = 0; ii < num_actors; ii++) {
        int i = (ii < active_count) ? env->active_agent_indices[ii] : env->static_agent_indices[ii - active_count];
        if (i == -1 || i == agent_idx) continue;
        Entity* other = &env->entities[i];
        if (other->type < VEHICLE || other->type > CYCLIST) continue;
        if (other->x == INVALID_POSITION) continue;

        float dx = other->x - agent->x;
        float dy = other->y - agent->y;
        if (dx * dx + dy * dy > 900.0f) continue;  // > 30m

        float dot = dx * agent->heading_x + dy * agent->heading_y;
        if (dot <= 0.0f) continue;

        float lat = fabsf(dx * agent->heading_y - dy * agent->heading_x);
        if (lat < 1.5f && dot < min_distance) {
            min_distance = dot;
            closest_leader = other;
        }
    }
    return closest_leader;
}

// ============================================================================
// move_idm — V-Max faithful IDM with nuPlan parameters
//
// Flow:
//   1. Prevent reverse driving
//   2. Find leading vehicle via OBB overlap along route
//   3. IDM unified acceleration formula (nuPlan parameters)
//   4. Speed update with backward-prevention trick
//   5. V-Max Bezier trajectory + arc-length interpolation → next position
//   6. Update position & heading from displacement (smooth via Bezier)
// ============================================================================
static void move_idm_ex_cached(Drive* env, int agent_idx, const PackedIdmSoA* idm_soa, StepLeadCache* lead_cache) {
    Entity* agent = &env->entities[agent_idx];
    if (agent->removed) return;
    if (agent->stopped) { agent->vx = 0; agent->vy = 0; return; }

    // === 1) Current speed — prevent reverse (V-Max) ===
    float speed = sqrtf(agent->vx * agent->vx + agent->vy * agent->vy);
    float speed_along_heading = agent->vx * agent->heading_x + agent->vy * agent->heading_y;
    if (speed_along_heading < 0.0f) speed = 0.0f;

    // === 2) Find leading vehicle ===
    float lead_speed = 0.0f;
    int has_leader = 0;
    float lead_dist = 0.0f;

    if (agent->route_size >= 2) {
        if (idm_soa != NULL) {
            if (lead_cache != NULL) {
                int rp = agent->route_progress;
                int hit = -1;
                int cnt = lead_cache->count;
                for (int ci = 0; ci < cnt; ci++) {
                    if (lead_cache->rp[ci] == rp) {
                        hit = ci;
                        break;
                    }
                }
                if (hit >= 0) {
                    lead_dist = lead_cache->dist[hit];
                    lead_speed = lead_cache->speed[hit];
                    has_leader = (int)lead_cache->has_leader[hit];
                } else {
                    lead_dist = find_lead_on_route_soa(env, agent_idx, idm_soa, &lead_speed, &has_leader);
                    if (cnt < STEP_LEAD_CACHE_CAP) {
                        lead_cache->rp[cnt] = rp;
                        lead_cache->dist[cnt] = lead_dist;
                        lead_cache->speed[cnt] = lead_speed;
                        lead_cache->has_leader[cnt] = (unsigned char)has_leader;
                        lead_cache->count = cnt + 1;
                    }
                }
            } else {
                lead_dist = find_lead_on_route_soa(env, agent_idx, idm_soa, &lead_speed, &has_leader);
            }
        } else {
            lead_dist = find_lead_on_route_ex(env, agent_idx, NULL, 0, &lead_speed, &has_leader);
        }
    } else {
        // Fallback: heading-based detection
        if (idm_soa != NULL) {
            find_leading_vehicle_soa(env, agent_idx, idm_soa, &has_leader, &lead_dist, &lead_speed);
        } else {
            find_leading_vehicle_ex(env, agent_idx, NULL, 0, &has_leader, &lead_dist, &lead_speed);
        }
    }

    // === 3) IDM acceleration — unified formula, nuPlan parameters ===
    float desired_velocity = agent->idm_target_velocity;
    const float min_spacing      = env->idm_min_gap;
    const float time_headway     = env->idm_headway_time;
    const float max_accel        = env->idm_accel_max;
    const float max_decel        = env->idm_decel_max;
    const float accel_clip       = 6.0f;   // V-Max: MAX_ACCEL_BICYCLE
    const float min_lead_dist    = 0.1f;   // V-Max: _MINIMUM_LEAD_DISTANCE

    float s_star = min_spacing + fmaxf(0.0f,
        speed * time_headway
        + speed * (speed - lead_speed) / (2.0f * sqrtf(max_accel * max_decel)));
    s_star *= (float)has_leader;  // 0 when no leader

    float eff_lead_dist = lead_dist * (float)has_leader;
    if (eff_lead_dist == 0.0f) eff_lead_dist = min_lead_dist;

    float v_ratio = speed / fmaxf(desired_velocity, 0.01f);
    float v2 = v_ratio * v_ratio;
    float v4 = v2 * v2;
    float s_ratio = s_star / eff_lead_dist;
    float s2 = s_ratio * s_ratio;
    float acceleration = max_accel * (1.0f - v4 - s2);

    if (acceleration >  accel_clip) acceleration =  accel_clip;
    if (acceleration < -accel_clip) acceleration = -accel_clip;

    // Emergency stop: if a leader was detected but we can't brake in time
    // at comfortable decel_max, bypass the IDM formula and snap speed to 0
    // this step. d_stop = v_rel^2 / (2*decel_max) is the minimum distance
    // required to close the relative speed; if (lead_dist - min_gap) < d_stop
    // we've already passed the point of no return.
    // if (has_leader && speed > 0.1f) {
    //     float v_rel = speed - lead_speed;
    //     if (v_rel > 0.0f) {
    //         float d_stop = (v_rel * v_rel) / (2.0f * max_decel);
    //         float d_avail = lead_dist - min_spacing;
    //         if (d_avail < d_stop) {
    //             acceleration = -speed / env->dt;  // overrides accel_clip intentionally
    //         }
    //     }
    // }

    // === 4) Speed update + backward-prevention trick (V-Max) ===
    float new_speed = speed + acceleration * env->dt;
    if (new_speed < 0.0f) new_speed = 0.0f;
    new_speed = clipSpeed(new_speed);
    acceleration = (new_speed - speed) / env->dt;  // recompute after clamp

    // === 5) Trajectory → next position ===
    if (agent->route_size < 2) {
        // No-route fallback: expert trajectory projection
        float dist_travel = (new_speed + speed) * 0.5f * env->dt;
        float nx = agent->x + dist_travel * agent->heading_x;
        float ny = agent->y + dist_travel * agent->heading_y;

        int ci = -1;
        float md2 = INFINITY;
        for (int t = env->init_steps; t < agent->array_size; t++) {
            if (!agent->traj_valid[t]) continue;
            float dx = agent->traj_x[t] - nx, dy = agent->traj_y[t] - ny;
            float d2 = dx * dx + dy * dy;
            if (d2 < md2) { md2 = d2; ci = t; }
        }
        if (ci < 0 || md2 > 100.0f) { agent->vx = 0; agent->vy = 0; return; }

        int lv = env->init_steps;
        for (int t = agent->array_size - 1; t >= env->init_steps; t--) {
            if (agent->traj_valid[t]) { lv = t; break; }
        }
        if (lv <= env->init_steps + 1) { agent->vx = 0; agent->vy = 0; return; }

        float dxe = agent->traj_x[lv] - nx, dye = agent->traj_y[lv] - ny;
        if (ci >= lv || dxe * dxe + dye * dye < 4.0f) {
            agent->vx = 0; agent->vy = 0; return;
        }
        float h = agent->traj_heading[ci];
        float cx = cosf(h), cy = sinf(h);
        float rx = nx - agent->traj_x[ci], ry = ny - agent->traj_y[ci];
        float p = rx * cx + ry * cy;
        agent->x = agent->traj_x[ci] + p * cx;
        agent->y = agent->traj_y[ci] + p * cy;
        agent->heading = h; agent->heading_x = cx; agent->heading_y = cy;
        agent->vx = new_speed * cx; agent->vy = new_speed * cy;
        return;
    }

    // Update route progress
    int cp = find_closest_route_point(agent, agent->x, agent->y, agent->route_progress);
    if (cp > agent->route_progress) agent->route_progress = cp;

    // End-of-route → stop
    float dx_re = agent->route_x[agent->route_size - 1] - agent->x;
    float dy_re = agent->route_y[agent->route_size - 1] - agent->y;
    if (dx_re * dx_re + dy_re * dy_re < 4.0f) {
        agent->vx = 0; agent->vy = 0; return;
    }

    // Too far from route → freeze
    float dx_cp = agent->route_x[cp] - agent->x;
    float dy_cp = agent->route_y[cp] - agent->y;
    if (dx_cp * dx_cp + dy_cp * dy_cp > 100.0f) {
        agent->vx = 0; agent->vy = 0; return;
    }

    // V-Max Bezier + arc-length interpolation
    float next_x, next_y;
    generate_vmax_trajectory(agent, new_speed, env->dt, &next_x, &next_y);

    // === 6) Update position & heading from displacement (smooth via Bezier) ===
    float dx_mv = next_x - agent->x;
    float dy_mv = next_y - agent->y;
    float mv_dist = sqrtf(dx_mv * dx_mv + dy_mv * dy_mv);

    // NaN guard: if Bezier produced invalid position, freeze agent
    if (isnan(next_x) || isnan(next_y)) {
        agent->vx = 0; agent->vy = 0; return;
    }

    agent->x = next_x;
    agent->y = next_y;

    if (mv_dist > 0.001f) {
        // Heading from trajectory displacement (smooth because Bezier is smooth)
        agent->heading = atan2f(dy_mv, dx_mv);
        agent->heading_x = cosf(agent->heading);
        agent->heading_y = sinf(agent->heading);
    } else {
        // Nearly stationary — use route heading to prevent jitter
        int hi = find_closest_route_point(agent, next_x, next_y, agent->route_progress);
        agent->heading = agent->route_heading[hi];
        if (agent->route_data != NULL) {
            agent->heading_x = agent->route_data->cos_h[hi];
            agent->heading_y = agent->route_data->sin_h[hi];
        } else {
            agent->heading_x = cosf(agent->heading);
            agent->heading_y = sinf(agent->heading);
        }
    }
    agent->vx = new_speed * agent->heading_x;
    agent->vy = new_speed * agent->heading_y;
}

static void move_idm_ex(Drive* env, int agent_idx, const PackedIdmSoA* idm_soa) {
    move_idm_ex_cached(env, agent_idx, idm_soa, NULL);
}

void move_idm(Drive* env, int agent_idx) {
    move_idm_ex_cached(env, agent_idx, NULL, NULL);
}

// ============================================================================

void c_step(Drive *env) {
    /*
    This function generally consists of 5 components:
    1. reset environment, if episode length is reached or termination_mode is set to 1 and all agents got already either respawned, stopped or removed
    2. move expert and active cars + jerk reward
    3. compute rewards for each agent -> does not reset individual agents to not disturb reward calculation for the following agents in the iteration
    4. reset individual agents, if reset behavior is set for collision, offroad or goal behavior.
    5. calculate observation (watch out, if there was termination of the agents, they got reset!)
    */
    memset(env->rewards, 0, env->active_agent_count * sizeof(float));
    memset(env->terminals, 0, env->active_agent_count * sizeof(unsigned char));
    memset(env->truncations, 0, env->active_agent_count * sizeof(unsigned char));
    // Reset decomposed rewards if allocated (only for cloned CEM envs)
    if (env->collision_rewards) memset(env->collision_rewards, 0, env->active_agent_count * sizeof(float));
    if (env->offroad_rewards) memset(env->offroad_rewards, 0, env->active_agent_count * sizeof(float));
    if (env->goal_rewards) memset(env->goal_rewards, 0, env->active_agent_count * sizeof(float));
    if (env->goal_distances) memset(env->goal_distances, 0, env->active_agent_count * sizeof(float));
    if (env->jerk_rewards) memset(env->jerk_rewards, 0, env->active_agent_count * sizeof(float));
    if (env->lane_distances) memset(env->lane_distances, 0, env->active_agent_count * sizeof(float));
    if (env->lane_alignments) memset(env->lane_alignments, 0, env->active_agent_count * sizeof(float));
    const int fast_skip_metrics = (
        env->skip_metrics &&
        !env->reward_conditioning &&
        (((env->collision_behavior == 0 && env->offroad_behavior == 0) &&
          (env->skip_observations ||
           (env->skip_metrics == 2 &&
            (env->goal_behavior == GOAL_REMOVE ||
             env->goal_behavior == GOAL_STOP ||
             env->goal_behavior == GOAL_CONTINUE)))) ||
         (env->skip_metrics == 2 &&
          (env->collision_behavior == 0 || env->collision_behavior == STOP_AGENT || env->collision_behavior == REMOVE_AGENT) &&
          (env->offroad_behavior == 0 || env->offroad_behavior == STOP_AGENT || env->offroad_behavior == REMOVE_AGENT) &&
          (env->goal_behavior == GOAL_REMOVE ||
           env->goal_behavior == GOAL_STOP ||
           env->goal_behavior == GOAL_CONTINUE))));
    if (!fast_skip_metrics) {
        if (env->reward_components) memset(env->reward_components, 0,
            env->active_agent_count * REWARD_COMPONENT_COUNT * sizeof(float));
        if (env->reward_components_raw) memset(env->reward_components_raw, 0,
            env->active_agent_count * REWARD_COMPONENT_COUNT * sizeof(float));
    }
    env->timestep++;

    int originals_remaining = 0;
    for (int i = 0; i < env->active_agent_count; i++) {
        int agent_idx = env->active_agent_indices[i];
        // Keep flag true if there is at least one agent that has not been respawned yet
        if ((env->entities[agent_idx].respawn_count + env->entities[agent_idx].stopped + env->entities[agent_idx].removed)  == 0) {
            originals_remaining = 1;
            break;
        }
    }

    if (env->timestep == env->episode_length || (!originals_remaining && env->termination_mode == 1)) {
        add_log(env);
        c_reset(env);
        return;
    }

    bbx_ensure_idm_routes(env);

    // Pack L1-resident actor kinematics once when any static or active agent uses IDM,
    // updating only each moved agent's slot in O(1) so find_lead_on_route avoids 2KB Entity strides.
    int any_idm = (env->idm_others && env->expert_static_agent_count > 0);
    if (!any_idm) {
        for (int i = 0; i < env->expert_static_agent_count; i++) {
            if (env->entities[env->expert_static_agent_indices[i]].movement_mode == MOVEMENT_IDM) {
                any_idm = 1;
                break;
            }
        }
    }
    if (!any_idm) {
        for (int i = 0; i < env->active_agent_count; i++) {
            if (env->entities[env->active_agent_indices[i]].movement_mode == MOVEMENT_IDM) {
                any_idm = 1;
                break;
            }
        }
    }
    int use_idm_soa = (any_idm && env->num_actors <= MAX_AGENTS &&
                       env->active_agent_count <= MAX_AGENTS &&
                       env->static_agent_count <= MAX_AGENTS);
    PackedIdmSoA idm_soa;
    int active_idm_slot[MAX_AGENTS];
    int static_idm_slot[MAX_AGENTS];
    idm_soa.count = 0;
    if (use_idm_soa) {
        int n_act = env->num_actors;
        int act_cnt = env->active_agent_count;
        const int *act_idx = env->active_agent_indices;
        const int *sta_idx = env->static_agent_indices;
        Entity *ents = env->entities;
        int cnt = 0;
        for (int ii = 0; ii < n_act && cnt < MAX_AGENTS; ii++) {
            int idx = (ii < act_cnt) ? act_idx[ii] : sta_idx[ii - act_cnt];
            if (ii < act_cnt) active_idm_slot[ii] = -1;
            else static_idm_slot[ii - act_cnt] = -1;
            if (idx == -1) continue;
            Entity *o = &ents[idx];
            if (o->type < VEHICLE || o->type > CYCLIST) continue;
            int slot = cnt++;
            if (ii < act_cnt) active_idm_slot[ii] = slot;
            else static_idm_slot[ii - act_cnt] = slot;
            int valid = (o->x != INVALID_POSITION && !o->removed);
            idm_soa.ent_idx[slot] = idx;
            idm_soa.x[slot] = valid ? o->x : NAN;
            idm_soa.y[slot] = valid ? o->y : NAN;
            float hl = o->length * 0.5f;
            float hw = o->width * 0.5f;
            idm_soa.hl[slot] = hl;
            idm_soa.hw[slot] = hw;
            idm_soa.c[slot] = o->heading_x;
            idm_soa.s[slot] = o->heading_y;
            idm_soa.vx[slot] = o->vx;
            idm_soa.vy[slot] = o->vy;
            idm_soa.r[slot] = sqrtf(hl * hl + hw * hw);
        }
        idm_soa.count = cnt;
        for (int p = 0; p < 8; p++) {
            idm_soa.x[cnt + p] = NAN;
            idm_soa.y[cnt + p] = NAN;
            idm_soa.r[cnt + p] = 0.0f;
        }
    }

    // Move static agents (expert replay or IDM, based on per-entity movement_mode or idm_others flag)
    for (int i = 0; i < env->expert_static_agent_count; i++) {
        int expert_idx = env->expert_static_agent_indices[i];
        if (env->entities[expert_idx].x == INVALID_POSITION)
            continue;
        if (env->entities[expert_idx].movement_mode == MOVEMENT_IDM || env->idm_others) {
            move_idm_ex(env, expert_idx, use_idm_soa ? &idm_soa : NULL);
        } else {
            move_expert(env, env->actions, expert_idx);
        }
        if (use_idm_soa) {
            int slot = -1;
            if (i < env->static_agent_count && env->static_agent_indices[i] == expert_idx) {
                slot = static_idm_slot[i];
            } else {
                for (int k = 0; k < idm_soa.count; k++) {
                    if (idm_soa.ent_idx[k] == expert_idx) { slot = k; break; }
                }
            }
            if (slot >= 0) {
                Entity *o = &env->entities[expert_idx];
                int valid = (o->x != INVALID_POSITION && !o->removed);
                idm_soa.x[slot] = valid ? o->x : NAN;
                idm_soa.y[slot] = valid ? o->y : NAN;
                idm_soa.c[slot] = o->heading_x;
                idm_soa.s[slot] = o->heading_y;
                idm_soa.vx[slot] = o->vx;
                idm_soa.vy[slot] = o->vy;
            }
        }
    }

    // Process actions for all active agents
    for (int i = 0; i < env->active_agent_count; i++) {
        // this only handles truncations at the end of the episode length and not if truncations are caused when all agents are dead.
        if (env->timestep == (env->episode_length - 1)) {
            // this is the last step, afterwards the above if clausal will be triggered
            env->truncations[i] = 1;
        }
        env->logs[i].score = 0.0f;
        env->logs[i].episode_length += 1;
        int agent_idx = env->active_agent_indices[i];
        env->entities[agent_idx].collision_state = 0;
        float prev_vx = env->entities[agent_idx].vx;
        float prev_vy = env->entities[agent_idx].vy;

        if (env->entities[agent_idx].movement_mode == MOVEMENT_IDM) {
            move_idm_ex(env, agent_idx, use_idm_soa ? &idm_soa : NULL);
        } else if (env->entities[agent_idx].movement_mode == MOVEMENT_EXPERT) {
            move_expert(env, env->actions, agent_idx);
        } else {
            move_dynamics(env, i, agent_idx);
        }

        if (use_idm_soa && active_idm_slot[i] >= 0) {
            Entity *o = &env->entities[agent_idx];
            int slot = active_idm_slot[i];
            int valid = (o->x != INVALID_POSITION && !o->removed);
            idm_soa.x[slot] = valid ? o->x : NAN;
            idm_soa.y[slot] = valid ? o->y : NAN;
            idm_soa.c[slot] = o->heading_x;
            idm_soa.s[slot] = o->heading_y;
            idm_soa.vx[slot] = o->vx;
            idm_soa.vy[slot] = o->vy;
        }

        // Compute acceleration and jerk for classic dynamics (needed for comfort reward / jerk obs)
        if (env->dynamics_model == CLASSIC &&
            (!fast_skip_metrics || env->emit_jerk_ego_obs || env->reward_jerk_legacy != 0.0f)) {
            float delta_vx = env->entities[agent_idx].vx - prev_vx;
            float delta_vy = env->entities[agent_idx].vy - prev_vy;

            // Decompose into longitudinal/lateral using heading
            float hx = env->entities[agent_idx].heading_x;
            float hy = env->entities[agent_idx].heading_y;
            float prev_a_long = env->entities[agent_idx].a_long;
            float prev_a_lat = env->entities[agent_idx].a_lat;
            float new_a_long = (delta_vx * hx + delta_vy * hy) / env->dt;
            float new_a_lat = (-delta_vx * hy + delta_vy * hx) / env->dt;
            env->entities[agent_idx].jerk_long = (new_a_long - prev_a_long) / env->dt;
            env->entities[agent_idx].jerk_lat = (new_a_lat - prev_a_lat) / env->dt;
            env->entities[agent_idx].a_long = new_a_long;
            env->entities[agent_idx].a_lat = new_a_lat;

            // Tiny jerk penalty for smoothness (legacy). Gate on config flag.
            if (env->reward_jerk_legacy != 0.0f) {
                float jerk_penalty = env->reward_jerk_legacy * sqrtf(delta_vx * delta_vx + delta_vy * delta_vy) / env->dt;
                env->rewards[i] += jerk_penalty;
                env->logs[i].episode_return += jerk_penalty;
                // Decomposed reward for CEM
                if (env->jerk_rewards) env->jerk_rewards[i] = jerk_penalty;
                if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_JERK_LEGACY] += jerk_penalty;
                if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_JERK_LEGACY] += sqrtf(delta_vx * delta_vx + delta_vy * delta_vy) / env->dt;
            }
        }
    }

    if (fast_skip_metrics) {
        const int need_offr = (
            !env->skip_observations ||
            env->offroad_behavior == STOP_AGENT ||
            env->offroad_behavior == REMOVE_AGENT
        );
        // In compute_agent_metrics_ex, VEHICLE_COLLISION always overwrites OFFROAD.
        // Whenever offroad is evaluated, vehicle collision must also be checked first so
        // simultaneous vehicle+road_edge contact is never misclassified as OFFROAD.
        const int need_coll = (
            !env->skip_observations ||
            env->collision_behavior == STOP_AGENT ||
            env->collision_behavior == REMOVE_AGENT ||
            need_offr
        );
        PackedCollSoA fast_coll_soa;
        fast_coll_soa.count = 0;
        if (need_coll) {
            int n_act = env->num_actors;
            int act_cnt = env->active_agent_count;
            const int *act_idx = env->active_agent_indices;
            const int *sta_idx = env->static_agent_indices;
            Entity *ents = env->entities;
            int cnt = 0;
            for (int j = 0; j < n_act && cnt < MAX_AGENTS; j++) {
                int idx = (j < act_cnt) ? act_idx[j] : sta_idx[j - act_cnt];
                if (idx == -1) continue;
                Entity *e = &ents[idx];
                if (e->respawn_timestep != -1) continue;
                float hl = e->length * 0.5f;
                float hw = e->width * 0.5f;
                fast_coll_soa.x[cnt] = e->x;
                fast_coll_soa.y[cnt] = e->y;
                fast_coll_soa.hl[cnt] = hl;
                fast_coll_soa.hw[cnt] = hw;
                fast_coll_soa.hx[cnt] = e->heading_x;
                fast_coll_soa.hy[cnt] = e->heading_y;
                fast_coll_soa.r[cnt] = sqrtf(hl * hl + hw * hw);
                fast_coll_soa.idx[cnt] = idx;
                cnt++;
            }
            fast_coll_soa.count = cnt;
            for (int p = 0; p < 8; p++) {
                fast_coll_soa.x[cnt + p] = NAN;
                fast_coll_soa.y[cnt + p] = NAN;
                fast_coll_soa.r[cnt + p] = 0.0f;
            }
        }
        if (need_offr) {
            map_asset_ensure_grid(env);
        }
        if (env->skip_metrics == 2 &&
            (env->goal_behavior == GOAL_REMOVE ||
             env->goal_behavior == GOAL_STOP ||
             env->goal_behavior == GOAL_CONTINUE)) {
            const float eff_gr = env->goal_radius;
            const float eff_gs = env->goal_speed;
            for (int i = 0; i < env->active_agent_count; i++) {
                int agent_idx = env->active_agent_indices[i];
                Entity *cur = &env->entities[agent_idx];
                cur->collision_state = 0;
                cur->metrics_array[REACHED_GOAL_IDX] = 0.0f;
                if (cur->removed == 1 || cur->stopped == 1) {
                    env->terminals[i] = 1;
                    continue;
                }
                if ((need_coll || need_offr) && cur->x != INVALID_POSITION) {
                    int collided = 0;
                    if (need_coll && collision_check_soa(&fast_coll_soa, env, agent_idx) != -1) {
                        collided = VEHICLE_COLLISION;
                    } else if (need_offr && check_offroad_only_fast(env, agent_idx)) {
                        collided = OFFROAD;
                    }
                    cur->collision_state = collided;
                    if (collided == VEHICLE_COLLISION) {
                        if (env->collision_behavior == STOP_AGENT && !cur->stopped) cur->stopped = 1;
                        else if (env->collision_behavior == REMOVE_AGENT && !cur->removed) cur->removed = 1;
                    } else if (collided == OFFROAD) {
                        if (env->offroad_behavior == STOP_AGENT && !cur->stopped) cur->stopped = 1;
                        else if (env->offroad_behavior == REMOVE_AGENT && !cur->removed) cur->removed = 1;
                    }
                }
                if (!cur->current_goal_reached) {
                    float dist_g = relative_distance_2d(cur->x, cur->y, cur->goal_position_x, cur->goal_position_y);
                    if (dist_g < eff_gr) {
                        float spd = sqrtf(cur->vx * cur->vx + cur->vy * cur->vy);
                        if (spd <= eff_gs) {
                            if (env->goal_behavior == GOAL_REMOVE) {
                                if (cur->removed != 1) {
                                    cur->removed = 1;
                                    cur->goals_reached_this_episode += 1.0f;
                                }
                            } else if (env->goal_behavior == GOAL_STOP) {
                                if (cur->stopped != 1) {
                                    cur->stopped = 1;
                                    cur->goals_reached_this_episode += 1.0f;
                                }
                            } else {
                                cur->current_goal_reached = 1;
                                cur->goals_reached_this_episode += 1.0f;
                            }
                            cur->metrics_array[REACHED_GOAL_IDX] = 1.0f;
                        }
                    }
                }
            }
        }
        for (int i = 0; i < env->active_agent_count; i++) {
            int agent_idx = env->active_agent_indices[i];
            if (env->entities[agent_idx].stopped == 1) {
                env->terminals[i] = 1;
                env->entities[agent_idx].vx = env->entities[agent_idx].vy = 0.0f;
            } else if (env->entities[agent_idx].removed == 1) {
                env->terminals[i] = 1;
                env->entities[agent_idx].x = env->entities[agent_idx].y = -10000.0f;
            }
        }
        if (env->skip_metrics == 2 && env->termination_mode == 1) {
            int all_done = 1;
            for (int i = 0; i < env->active_agent_count; i++) {
                int agent_idx = env->active_agent_indices[i];
                if ((env->entities[agent_idx].respawn_count + env->entities[agent_idx].stopped +
                     env->entities[agent_idx].removed) == 0) {
                    all_done = 0;
                    break;
                }
            }
            if (all_done) {
                for (int i = 0; i < env->active_agent_count; i++) {
                    env->truncations[i] = 1;
                }
            }
        }
        if (!env->skip_observations) {
            compute_observations(env);
        }
        return;
    }

    // Pack active + static collision candidates once in O(num_actors) before reward loop
    PackedCollSoA coll_soa;
    coll_soa.count = 0;
    {
        int n_act = env->num_actors;
        int act_cnt = env->active_agent_count;
        const int *act_idx = env->active_agent_indices;
        const int *sta_idx = env->static_agent_indices;
        Entity *ents = env->entities;
        int cnt = 0;
        for (int j = 0; j < n_act && cnt < MAX_AGENTS; j++) {
            int idx = (j < act_cnt) ? act_idx[j] : sta_idx[j - act_cnt];
            if (idx == -1) continue;
            Entity *e = &ents[idx];
            if (e->respawn_timestep != -1) continue;
            float hl = e->length * 0.5f;
            float hw = e->width * 0.5f;
            coll_soa.x[cnt] = e->x;
            coll_soa.y[cnt] = e->y;
            coll_soa.hl[cnt] = hl;
            coll_soa.hw[cnt] = hw;
            coll_soa.hx[cnt] = e->heading_x;
            coll_soa.hy[cnt] = e->heading_y;
            coll_soa.r[cnt] = sqrtf(hl * hl + hw * hw);
            coll_soa.idx[cnt] = idx;
            cnt++;
        }
        coll_soa.count = cnt;
        for (int p = 0; p < 8; p++) {
            coll_soa.x[cnt + p] = NAN;
            coll_soa.y[cnt + p] = NAN;
            coll_soa.r[cnt + p] = 0.0f;
        }
    }

    // Compute rewards and only rewards!! Do not replace agents here, to not break the correct reward calculation for the following agents in the iteration.
    int pdm_ego = env->pdm_ego_only_idx;
    int pdm_fast_non_ego = (pdm_ego >= 0 &&
                            env->goal_behavior != GOAL_SAMPLE_LANE_AHEAD &&
                            env->goal_behavior != GOAL_GENERATE_NEW);
    for (int i = 0; i < env->active_agent_count; i++) {
        int agent_idx = env->active_agent_indices[i];
        env->entities[agent_idx].collision_state = 0;
        if (env->entities[agent_idx].removed == 1 || env->entities[agent_idx].stopped == 1) { // if the agents got removed/stopped in a step before, they should not get any reward in the upfollowing step, continue here.
            env->terminals[i] = 1;
            continue;
        }

        // Fast bit-exact physics-only update for non-ego active agents during vec_rollout_pdm:
        // preserves exact stopped/removed/respawn_count transitions while skipping unread lane search & rewards.
        if (pdm_fast_non_ego && i != pdm_ego) {
            Entity *cur = &env->entities[agent_idx];
            cur->metrics_array[REACHED_GOAL_IDX] = 0.0f;
            int need_coll = (env->collision_behavior == STOP_AGENT || env->collision_behavior == REMOVE_AGENT);
            int need_offr = (env->offroad_behavior == STOP_AGENT || env->offroad_behavior == REMOVE_AGENT);
            if (need_offr) {
                map_asset_ensure_grid(env);
            }
            int collided = 0;
            if (need_coll || need_offr) {
                if (collision_check_soa(&coll_soa, env, agent_idx) != -1) {
                    collided = VEHICLE_COLLISION;
                } else if (need_offr && check_offroad_only_fast(env, agent_idx)) {
                    collided = OFFROAD;
                }
            }
            cur->collision_state = collided;
            if (collided == VEHICLE_COLLISION) {
                if (env->collision_behavior == STOP_AGENT && !cur->stopped) cur->stopped = 1;
                else if (env->collision_behavior == REMOVE_AGENT && !cur->removed) cur->removed = 1;
            } else if (collided == OFFROAD) {
                if (env->offroad_behavior == STOP_AGENT && !cur->stopped) cur->stopped = 1;
                else if (env->offroad_behavior == REMOVE_AGENT && !cur->removed) cur->removed = 1;
            }
            if ((env->goal_behavior == GOAL_RESPAWN ||
                 env->goal_behavior == GOAL_REMOVE ||
                 env->goal_behavior == GOAL_STOP) &&
                !cur->current_goal_reached) {
                float dist_g = relative_distance_2d(cur->x, cur->y, cur->goal_position_x, cur->goal_position_y);
                float eff_gr = (env->reward_conditioning && !env->creward_deterministic)
                    ? cur->creward_delta_goal : env->goal_radius;
                if (dist_g < eff_gr) {
                    float spd = sqrtf(cur->vx * cur->vx + cur->vy * cur->vy);
                    float eff_gs = (env->reward_conditioning && !env->creward_deterministic)
                        ? cur->creward_goal_speed : env->goal_speed;
                    if (spd <= eff_gs) {
                        if (env->goal_behavior == GOAL_RESPAWN) {
                            if (cur->respawn_timestep != -1) cur->current_goal_reached = 1;
                            cur->goals_reached_this_episode += 1.0f;
                        } else if (env->goal_behavior == GOAL_REMOVE) {
                            if (cur->removed != 1) {
                                cur->removed = 1;
                                cur->goals_reached_this_episode += 1.0f;
                            }
                        } else if (env->goal_behavior == GOAL_STOP) {
                            if (cur->stopped != 1) {
                                cur->stopped = 1;
                                cur->goals_reached_this_episode += 1.0f;
                            }
                        }
                        cur->metrics_array[REACHED_GOAL_IDX] = 1.0f;
                    }
                }
            }
            continue;
        }

        compute_agent_metrics_ex(env, agent_idx, i, &coll_soa); // sets collision_state/stopped/removed flags for current agent for collision and offroad, not for goal_behavior!
        int collision_state = env->entities[agent_idx].collision_state;

        float current_speed = sqrtf(env->entities[agent_idx].vx * env->entities[agent_idx].vx +
                                    env->entities[agent_idx].vy * env->entities[agent_idx].vy);

        // Resolve reward coefficients — per-agent when reward_conditioning is on, else global.
        // Stored positive; applied with sign at the reward formula.
        Entity *cur_agent = &env->entities[agent_idx];
        float alpha_collision = env->reward_conditioning ? cur_agent->creward_alpha_collision
                                                         : -env->reward_vehicle_collision;
        float alpha_boundary  = env->reward_conditioning ? cur_agent->creward_alpha_boundary
                                                         : -env->reward_offroad_collision;

        // is this fair, if the agents get stopped at vehicle collision or going offroad? Do they get negative reward for each timestep afterwards??
        if (collision_state > 0) {
            if (collision_state == VEHICLE_COLLISION) {
                // Paper: R_collision = -(alpha_collision + 0.1*|v|) * 1_collision
                float crash_penalty = -alpha_collision - 0.1f * current_speed;
                env->rewards[i] += crash_penalty;
                env->logs[i].episode_return += crash_penalty;
                env->logs[i].collision_rate = 1.0f;
                env->logs[i].collisions_per_agent += 1.0f;
                if (env->collision_rewards) env->collision_rewards[i] = crash_penalty;
                if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_COLLISION] += crash_penalty;
                if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_COLLISION] += 1.0f;
            } else if (collision_state == OFFROAD) {
                float offroad_penalty = -alpha_boundary;
                env->rewards[i] += offroad_penalty;
                env->logs[i].episode_return += offroad_penalty;
                env->logs[i].offroad_rate = 1.0f;
                env->logs[i].offroad_per_agent += 1.0f;
                // Decomposed reward for CEM
                if (env->offroad_rewards) env->offroad_rewards[i] = offroad_penalty;
                if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_OFFROAD] += offroad_penalty;
                if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_OFFROAD] += 1.0f;
            }

            env->entities[agent_idx].collided_before_goal = 1;
        }

        float distance_to_goal =
            relative_distance_2d(env->entities[agent_idx].x, env->entities[agent_idx].y,
                                 env->entities[agent_idx].goal_position_x, env->entities[agent_idx].goal_position_y);

        // Store goal distance for CEM (if allocated)
        if (env->goal_distances) env->goal_distances[i] = distance_to_goal;

        // Speed limit penalty (hardcoded 15 m/s)
        if (current_speed > 15.0f) {
            env->logs[i].speed_limit_rate = 1.0f;
            // Raw counts speeding steps regardless of whether reward_speed_limit
            // is set, so behavior is always observable.
            if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_SPEED_LIMIT] += 1.0f;
            if (env->reward_speed_limit != 0.0f) {
                env->rewards[i] += env->reward_speed_limit;
                env->logs[i].episode_return += env->reward_speed_limit;
                if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_SPEED_LIMIT] += env->reward_speed_limit;
            }
        }

        // Reward agent if it is within X meters of goal and speed is below threshold
        // Goal-reach threshold. In training (creward_deterministic=0) it
        // tracks the per-agent sampled creward_delta_goal so the policy is
        // supervised consistently with its conditioning. In deterministic
        // eval (=1) we decouple: creward_delta_goal still drives the
        // conditioning obs, but the actual reach check uses env->goal_radius
        // so sweeping the conditioning doesn't change scenario difficulty.
        float eff_goal_radius = (env->reward_conditioning && !env->creward_deterministic)
            ? cur_agent->creward_delta_goal
            : env->goal_radius;
        bool within_distance = distance_to_goal < eff_goal_radius;
        // During training (creward_deterministic=0) the per-agent sampled
        // creward_goal_speed drives the goal-reach speed cap so the policy is
        // supervised consistently with its conditioning. In deterministic eval
        // (=1) we decouple: creward_goal_speed still feeds the conditioning
        // obs (line 2403) but the actual reach check uses env->goal_speed so
        // scenario difficulty stays the same across agents/conditionings.
        // Mirrors the eff_goal_radius logic above.
        float eff_goal_speed = (env->reward_conditioning && !env->creward_deterministic)
            ? cur_agent->creward_goal_speed
            : env->goal_speed;
        bool within_speed = current_speed <= eff_goal_speed;

        if (within_distance && within_speed && !env->entities[agent_idx].current_goal_reached) {
            if (env->goal_behavior == GOAL_RESPAWN){
                if (env->entities[agent_idx].respawn_timestep != -1) {
                    // if there already was a respawn, there is a discounted goal reward
                    env->rewards[i] += env->reward_goal_post_respawn;
                    env->logs[i].episode_return += env->reward_goal_post_respawn;
                    if (env->goal_rewards) env->goal_rewards[i] = env->reward_goal_post_respawn;
                    if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_GOAL] += env->reward_goal_post_respawn;
                    if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_GOAL] += 1.0f;
                    env->entities[agent_idx].current_goal_reached = 1; // does this mean, this can only happen once?
                    env->entities[agent_idx].goals_reached_this_episode += 1.0f;
                } else {
                    // general respawn reward
                    env->rewards[i] += env->reward_goal;
                    env->logs[i].episode_return += env->reward_goal;
                    if (env->goal_rewards) env->goal_rewards[i] = env->reward_goal;
                    if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_GOAL] += env->reward_goal;
                    if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_GOAL] += 1.0f;
                    env->entities[agent_idx].goals_reached_this_episode += 1.0f;
                }
            // if (env->goal_behavior == GOAL_RESPAWN && env->entities[agent_idx].respawn_timestep != -1) {
            //     env->rewards[i] += env->reward_goal_post_respawn;
            //     env->logs[i].episode_return += env->reward_goal_post_respawn;
            //     env->entities[agent_idx].current_goal_reached = 1;
            } else if (env->goal_behavior == GOAL_GENERATE_NEW) { // always same reward for each reached goal -> is this intended? rather also the discounted reward?
                env->rewards[i] += env->reward_goal;
                env->logs[i].episode_return += env->reward_goal;
                if (env->goal_rewards) env->goal_rewards[i] = env->reward_goal;
                if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_GOAL] += env->reward_goal;
                if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_GOAL] += 1.0f;
                sample_new_goal(env, agent_idx);
                env->entities[agent_idx].current_goal_reached = 0;
                env->entities[agent_idx].goals_reached_this_episode += 1.0f;
            } else if (env->goal_behavior == GOAL_SAMPLE_LANE_AHEAD) {
                float r_goal = (env->entities[agent_idx].goals_reached_this_episode > 0.0f)
                    ? env->reward_goal_post_respawn
                    : env->reward_goal;
                env->rewards[i] += r_goal;
                env->logs[i].episode_return += r_goal;
                if (env->goal_rewards) env->goal_rewards[i] = r_goal;
                if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_GOAL] += r_goal;
                if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_GOAL] += 1.0f;
                sample_new_goal_on_lane(env, agent_idx);
                env->entities[agent_idx].current_goal_reached = 0;
                env->entities[agent_idx].goals_reached_this_episode += 1.0f;
            } else if (env->goal_behavior == GOAL_REMOVE) {
                if (env->entities[agent_idx].removed != 1) { // if removed through collision or offroad just before.
                    // printf("Agent %d reached goal and will be removed from the environment.\n", agent_idx);
                    env->rewards[i] += env->reward_goal;
                    env->logs[i].episode_return += env->reward_goal;
                    if (env->goal_rewards) env->goal_rewards[i] = env->reward_goal;
                    if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_GOAL] += env->reward_goal;
                    if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_GOAL] += 1.0f;
                    env->entities[agent_idx].removed = 1;
                    // env->terminals[i] = 1;
                    // env->entities[agent_idx].x = env->entities[agent_idx].y = -10000.0f;
                    env->entities[agent_idx].goals_reached_this_episode += 1.0f;
                }
            } else if (env->goal_behavior == GOAL_STOP) {
                if (env->entities[agent_idx].stopped != 1) {
                    // printf("Agent %d reached goal and will stop moving.\n", agent_idx);
                    env->rewards[i] = env->reward_goal;
                    env->logs[i].episode_return = env->reward_goal;
                    if (env->goal_rewards) env->goal_rewards[i] = env->reward_goal;
                    // GOAL_STOP uses `=` (overwrite); mirror by clearing this
                    // agent's row then setting RC_GOAL, so sum(components) still
                    // equals env->rewards[i] for this step.
                    if (env->reward_components) {
                        memset(&env->reward_components[i * REWARD_COMPONENT_COUNT], 0,
                               REWARD_COMPONENT_COUNT * sizeof(float));
                        env->reward_components[i * REWARD_COMPONENT_COUNT + RC_GOAL] = env->reward_goal;
                    }
                    // Raw: GOAL_STOP overwrites reward; raw is a pure behavior
                    // count so it just increments (no reset).
                    if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_GOAL] += 1.0f;
                    env->entities[agent_idx].stopped = 1;
                    // env->terminals[i] = 1;
                    // env->entities[agent_idx].vx = env->entities[agent_idx].vy = 0.0f;
                    env->entities[agent_idx].goals_reached_this_episode += 1.0f;
                }

            } else if (env->goal_behavior == GOAL_CONTINUE) {
                // Reward for reaching goal but keep driving (no stop/remove/respawn)
                env->rewards[i] += env->reward_goal;
                env->logs[i].episode_return += env->reward_goal;
                if (env->goal_rewards) env->goal_rewards[i] = env->reward_goal;
                if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_GOAL] += env->reward_goal;
                if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_GOAL] += 1.0f;
                env->entities[agent_idx].current_goal_reached = 1;
                env->entities[agent_idx].goals_reached_this_episode += 1.0f;
            } else {
                printf("Unknown goal behavior.\n");
                // printf("Something really goes wrong here, goal behavior of agent %d is %d.\n", agent_idx, env->goal_behavior);
                // env->rewards[i] = env->reward_goal;
                // env->logs[i].episode_return = env->reward_goal;
                // env->entities[agent_idx].stopped = 1;
                // env->entities[agent_idx].vx = env->entities[agent_idx].vy = 0.0f;
                // env->entities[agent_idx].goals_reached_this_episode += 1.0f;
            }

            // stopped nur, wenn wirklich stopped
            // respawn_timestep == -1 -> nochmal anderes if drumrum

            env->entities[agent_idx].metrics_array[REACHED_GOAL_IDX] = 1.0f;
            env->logs[i].speed_at_goal = current_speed;
        }

        int lane_aligned = env->entities[agent_idx].metrics_array[LANE_ALIGNED_IDX];
        env->logs[i].lane_alignment_rate = lane_aligned;
        env->logs[i].lane_aligned_steps += (float)lane_aligned;

        // Lane alignment reward (per-step bonus when aligned with lane heading)
        if (env->reward_lane_alignment != 0.0f && lane_aligned) {
            env->rewards[i] += env->reward_lane_alignment;
            env->logs[i].episode_return += env->reward_lane_alignment;
            // Legacy term — bucket under RC_L_ALIGN alongside the paper's R_l-align.
            if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_L_ALIGN] += env->reward_lane_alignment;
            // Raw: 1 per aligned step, only when the legacy term is enabled
            // (keeps the standard eval path where reward_lane_alignment=0 undisturbed).
            if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_L_ALIGN] += 1.0f;
        }

        // Lane distance: always track metric, optionally apply reward
        float lane_dist = env->entities[agent_idx].metrics_array[LANE_DISTANCE_IDX];
        env->logs[i].lane_distance_avg += lane_dist;
        env->logs[i].lane_distance_count += 1.0f;

        if (env->reward_lane_distance != 0.0f) {
            float lane_dist_penalty = env->reward_lane_distance * lane_dist;
            env->rewards[i] += lane_dist_penalty;
            env->logs[i].episode_return += lane_dist_penalty;
            // Legacy term — bucket under RC_L_CENTER alongside the paper's R_l-center.
            if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_L_CENTER] += lane_dist_penalty;
            // Raw: bare lane_dist (meters) per step, only when legacy term is enabled.
            if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_L_CENTER] += lane_dist;
        }

        // Velocity reward: α_velocity * Δt * max(cos(θ_f), 0) * 1_{|v|>2.5}
        // θ_f = angle between agent heading and closest lane direction
        if (env->reward_velocity != 0.0f && current_speed > 2.5f) {
            int lane_idx = env->entities[agent_idx].current_lane_idx;
            if (lane_idx >= 0) {
                Entity *lane = &env->entities[lane_idx];
                // Find closest geometry segment for heading
                float best_d = FLT_MAX;
                int best_g = 0;
                for (int g = 0; g < lane->array_size - 1; g++) {
                    float dx = env->entities[agent_idx].x - lane->traj_x[g];
                    float dy = env->entities[agent_idx].y - lane->traj_y[g];
                    float d = dx*dx + dy*dy;
                    if (d < best_d) { best_d = d; best_g = g; }
                }
                float lx = lane->traj_x[best_g + 1] - lane->traj_x[best_g];
                float ly = lane->traj_y[best_g + 1] - lane->traj_y[best_g];
                float lane_heading = atan2f(ly, lx);
                float theta_f = env->entities[agent_idx].heading - lane_heading;
                // Normalize to [-pi, pi]
                if (theta_f > M_PI) theta_f -= 2.0f * M_PI;
                if (theta_f < -M_PI) theta_f += 2.0f * M_PI;
                float cos_theta = cosf(theta_f);
                if (cos_theta < 0.0f) cos_theta = 0.0f;
                float vel_reward = env->reward_velocity * env->dt * cos_theta;
                env->rewards[i] += vel_reward;
                env->logs[i].episode_return += vel_reward;
                env->logs[i].velocity_reward_total += vel_reward;
                if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_VELOCITY] += vel_reward;
                if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_VELOCITY] += env->dt * cos_theta;
            }
        }

        // Resolve the remaining per-agent α coefficients (conditioning or global).
        float alpha_comfort     = env->reward_conditioning ? cur_agent->creward_alpha_comfort
                                                           : env->reward_comfort;
        float alpha_l_align     = env->reward_conditioning ? cur_agent->creward_alpha_l_align
                                                           : env->reward_l_align;
        float alpha_vel_align   = env->reward_conditioning ? cur_agent->creward_alpha_vel_align
                                                           : env->reward_l_align_vel;
        float alpha_l_center    = env->reward_conditioning ? cur_agent->creward_alpha_l_center
                                                           : env->reward_l_center;
        float alpha_center_bias = env->reward_conditioning ? cur_agent->creward_alpha_center_bias
                                                           : env->reward_l_center_bias;
        float alpha_reverse     = env->reward_conditioning ? cur_agent->creward_alpha_reverse
                                                           : env->reward_reverse;

        // R_comfort = -alpha * (1_{|a_long|>3} + 1_{|a_lat|>3} + 1_{|jerk_long|>5 or |jerk_lat|>5})
        {
            float violations = 0.0f;
            if (fabsf(env->entities[agent_idx].a_long) > 3.0f) violations += 1.0f;
            if (fabsf(env->entities[agent_idx].a_lat) > 3.0f) violations += 1.0f;
            if (fabsf(env->entities[agent_idx].jerk_long) > 5.0f || fabsf(env->entities[agent_idx].jerk_lat) > 5.0f)
                violations += 1.0f;
            env->logs[i].comfort_violations += violations;
            // Raw: violation count regardless of α, so behavior is always visible.
            if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_COMFORT] += violations;
            if (alpha_comfort != 0.0f && violations > 0.0f) {
                float comfort_penalty = -alpha_comfort * violations;
                env->rewards[i] += comfort_penalty;
                env->logs[i].episode_return += comfort_penalty;
                if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_COMFORT] += comfort_penalty;
            }
        }

        if (env->reward_components_raw != NULL || alpha_l_align != 0.0f || alpha_l_center != 0.0f) {
            float theta_f = env->entities[agent_idx].lane_heading_diff;
            float cos_tf = cosf(theta_f);
            float x_f = env->entities[agent_idx].lane_lateral_dist;

            // R_l-align = alpha * dt * (min(cos(theta_f),0) + alpha_vel*min(cos(theta_f)*v,0) + 0.0025*(1-|theta_f|/(pi/2)))
            // Raw: drop BOTH α_l_align and α_vel_align so the metric is purely
            // behavior-driven (signed lane-alignment integral over time).
            if (env->reward_components_raw != NULL || alpha_l_align != 0.0f) {
                float term1 = cos_tf < 0.0f ? cos_tf : 0.0f;
                float term2_raw = (cos_tf * current_speed) < 0.0f ? (cos_tf * current_speed) : 0.0f;
                float term3 = 0.0025f * (1.0f - fabsf(theta_f) / (M_PI / 2.0f));
                if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_L_ALIGN] += env->dt * (term1 + term2_raw + term3);
                if (alpha_l_align != 0.0f) {
                    float term2 = alpha_vel_align * term2_raw;
                    float align_reward = alpha_l_align * env->dt * (term1 + term2 + term3);
                    env->rewards[i] += align_reward;
                    env->logs[i].episode_return += align_reward;
                    if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_L_ALIGN] += align_reward;
                }
            }

            // R_l-center = -alpha * dt * (1_{cos(theta_f)>0.5} * |x_f - bias| - 0.05/exp(|x_f - bias|-0.5))
            if ((env->reward_components_raw != NULL || alpha_l_center != 0.0f) &&
                env->entities[agent_idx].current_lane_idx >= 0) {
                float dx = fabsf(x_f - alpha_center_bias);
                float center_term = (cos_tf > 0.5f) ? dx : 0.0f;
                float attract = 0.05f / expf(dx - 0.5f);
                // Raw: α-less formula body, always written (behavior visible even when α=0).
                if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_L_CENTER] += env->dt * (center_term - attract);
                if (alpha_l_center != 0.0f) {
                    float center_penalty = -alpha_l_center * env->dt * (center_term - attract);
                    env->rewards[i] += center_penalty;
                    env->logs[i].episode_return += center_penalty;
                    if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_L_CENTER] += center_penalty;
                }
            }
        }

        // R_timestep = -(alpha * dt) * 1_{|v|>0 or |a|>0}
        {
            float a_mag = fabsf(env->entities[agent_idx].a_long) + fabsf(env->entities[agent_idx].a_lat);
            int active = (current_speed > 0.0f || a_mag > 0.0f);
            if (active && env->reward_components_raw) {
                env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_TIMESTEP] += env->dt;
            }
            if (env->reward_timestep != 0.0f && active) {
                float ts_penalty = -(env->reward_timestep * env->dt);
                env->rewards[i] += ts_penalty;
                env->logs[i].episode_return += ts_penalty;
                if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_TIMESTEP] += ts_penalty;
            }
        }

        // R_reverse = -alpha * dt * 1_{v_long<0}
        {
            float v_long = env->entities[agent_idx].vx * env->entities[agent_idx].heading_x
                         + env->entities[agent_idx].vy * env->entities[agent_idx].heading_y;
            if (v_long < 0.0f) {
                if (env->reward_components_raw) env->reward_components_raw[i * REWARD_COMPONENT_COUNT + RC_REVERSE] += env->dt;
                if (alpha_reverse != 0.0f) {
                    float rev_penalty = -alpha_reverse * env->dt;
                    env->rewards[i] += rev_penalty;
                    env->logs[i].episode_return += rev_penalty;
                    if (env->reward_components) env->reward_components[i * REWARD_COMPONENT_COUNT + RC_REVERSE] += rev_penalty;
                }
            }
        }
    }

    // reset agents if respawned, reset velocity or position if stopped/removed.
    if (env->goal_behavior == GOAL_RESPAWN) {
        for (int i = 0; i < env->active_agent_count; i++) {
            int agent_idx = env->active_agent_indices[i];
            int reached_goal = env->entities[agent_idx].metrics_array[REACHED_GOAL_IDX];
            if (reached_goal) {
                respawn_agent(env, agent_idx);
                env->entities[agent_idx].respawn_count++;
                env->terminals[i] = 1; // terminated in this context, since it got respawned afterwards and values are not connected anymore!
            }
        }


    }
    for (int i = 0; i < env->active_agent_count; i++) {
        int agent_idx = env->active_agent_indices[i];
        if (env->entities[agent_idx].stopped == 1){
            env->terminals[i] = 1;
            env->entities[agent_idx].vx = env->entities[agent_idx].vy = 0.0f;
        } else if (env->entities[agent_idx].removed == 1){
            env->terminals[i] = 1;
            env->entities[agent_idx].x = env->entities[agent_idx].y = -10000.0f;
        }
    }
    // termination_mode==1: truncate scene in the step afterwards, if all agents either got respawned, removed or stopped
    if (env->termination_mode == 1){
        int all_agents_respawned_stopped_removed = 1;
        for (int i = 0; i < env->active_agent_count; i++) {
            int agent_idx = env->active_agent_indices[i];
            if ((env->entities[agent_idx].respawn_count + env->entities[agent_idx].stopped + env->entities[agent_idx].removed) == 0) {
                all_agents_respawned_stopped_removed = 0;
                break;
            }
        }
        for (int i = 0; i < env->active_agent_count; i++) {
            if (all_agents_respawned_stopped_removed == 1) {
                env->truncations[i] = 1;
            }
        }
    }


    if (!env->skip_observations) {
        compute_observations(env);
    }
}

typedef struct Client Client;
struct Client {
    float width;
    float height;
    Texture2D puffers;
    Vector3 camera_target;
    float camera_zoom;
    Camera3D camera;
    Model cars[6];
    Model cyclist;
    Model pedestrian;
    ModelAnimation *cycle_anim;
    int cycle_anim_count;
    int car_assignments[MAX_AGENTS]; // To keep car model assignments consistent per vehicle
    Vector3 default_camera_position;
    Vector3 default_camera_target;
};

static const char *bbx_resolve_resource(char *buf, size_t sz, const char *rel) {
    const char *env_dir = getenv("PUFFERLIB_RESOURCES_DIR");
    const char *prefixes[4] = {"resources", env_dir, "src/pufferlib/resources", "pufferlib/resources"};
    for (int i = 0; i < 4; i++) {
        if (prefixes[i] == NULL || prefixes[i][0] == '\0') {
            continue;
        }
        int n = snprintf(buf, sz, "%s/%s", prefixes[i], rel);
        if (n > 0 && (size_t)n < sz) {
            FILE *fp = fopen(buf, "rb");
            if (fp != NULL) {
                fclose(fp);
                return buf;
            }
        }
    }
    snprintf(buf, sz, "resources/%s", rel);
    return buf;
}

Client *make_client(Drive *env) {
    Client *client = (Client *)calloc(1, sizeof(Client));
    client->width = 1280;
    client->height = 704;
    SetConfigFlags(FLAG_MSAA_4X_HINT);
    InitWindow(client->width, client->height, "PufferDrive");
    SetTargetFPS(30);
    char res_path[1024];
    client->puffers = LoadTexture(bbx_resolve_resource(res_path, sizeof(res_path), "puffers_128.png"));
    client->cars[0] = LoadModel(bbx_resolve_resource(res_path, sizeof(res_path), "drive/RedCar.glb"));
    client->cars[1] = LoadModel(bbx_resolve_resource(res_path, sizeof(res_path), "drive/WhiteCar.glb"));
    client->cars[2] = LoadModel(bbx_resolve_resource(res_path, sizeof(res_path), "drive/BlueCar.glb"));
    client->cars[3] = LoadModel(bbx_resolve_resource(res_path, sizeof(res_path), "drive/YellowCar.glb"));
    client->cars[4] = LoadModel(bbx_resolve_resource(res_path, sizeof(res_path), "drive/GreenCar.glb"));
    client->cars[5] = LoadModel(bbx_resolve_resource(res_path, sizeof(res_path), "drive/GreyCar.glb"));
    client->cyclist = LoadModel(bbx_resolve_resource(res_path, sizeof(res_path), "drive/cyclist.glb"));
    client->pedestrian = LoadModel(bbx_resolve_resource(res_path, sizeof(res_path), "drive/pedestrian.glb"));
    client->cycle_anim_count = 0;
    client->cycle_anim = LoadModelAnimations(
        bbx_resolve_resource(res_path, sizeof(res_path), "drive/cyclist.glb"), &client->cycle_anim_count);
    for (int i = 0; i < MAX_AGENTS; i++) {
        client->car_assignments[i] = (rand() % 4) + 1;
    }
    // Get initial target position from first active agent
    Vector3 target_pos = {
        0,
        0, // Y is up
        1  // Z is depth
    };

    // Set up camera to look at target from above and behind
    client->default_camera_position = (Vector3){
        0,      // Same X as target
        120.0f, // 20 units above target
        175.0f  // 20 units behind target
    };
    client->default_camera_target = target_pos;
    client->camera.position = client->default_camera_position;
    client->camera.target = client->default_camera_target;
    client->camera.up = (Vector3){0.0f, -1.0f, 0.0f}; // Y is up
    client->camera.fovy = 45.0f;
    client->camera.projection = CAMERA_PERSPECTIVE;
    client->camera_zoom = 1.0f;
    return client;
}

// Camera control functions
void handle_camera_controls(Client *client) {
    static Vector2 prev_mouse_pos = {0};
    static bool is_dragging = false;
    float camera_move_speed = 0.5f;

    // Handle mouse drag for camera movement
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
        prev_mouse_pos = GetMousePosition();
        is_dragging = true;
    }

    if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) {
        is_dragging = false;
    }

    if (is_dragging) {
        Vector2 current_mouse_pos = GetMousePosition();
        Vector2 delta = {(current_mouse_pos.x - prev_mouse_pos.x) * camera_move_speed,
                         -(current_mouse_pos.y - prev_mouse_pos.y) * camera_move_speed};

        // Update camera position (only X and Y)
        client->camera.position.x += delta.x;
        client->camera.position.y += delta.y;

        // Update camera target (only X and Y)
        client->camera.target.x += delta.x;
        client->camera.target.y += delta.y;

        prev_mouse_pos = current_mouse_pos;
    }

    // Handle mouse wheel for zoom
    float wheel = GetMouseWheelMove();
    if (wheel != 0) {
        float zoom_factor = 1.0f - (wheel * 0.1f);
        // Calculate the current direction vector from target to position
        Vector3 direction = {client->camera.position.x - client->camera.target.x,
                             client->camera.position.y - client->camera.target.y,
                             client->camera.position.z - client->camera.target.z};

        // Scale the direction vector by the zoom factor
        direction.x *= zoom_factor;
        direction.y *= zoom_factor;
        direction.z *= zoom_factor;

        // Update the camera position based on the scaled direction
        client->camera.position.x = client->camera.target.x + direction.x;
        client->camera.position.y = client->camera.target.y + direction.y;
        client->camera.position.z = client->camera.target.z + direction.z;
    }
}

void draw_agent_obs(Drive *env, int agent_index, int mode, int obs_only, int lasers) {
    // Diamond dimensions
    float diamond_height = 3.0f; // Total height of diamond
    float diamond_width = 1.5f;  // Width of diamond
    float diamond_z = 8.0f;      // Base Z position

    // Define diamond points
    Vector3 top_point = (Vector3){0.0f, 0.0f, diamond_z + diamond_height / 2};    // Top point
    Vector3 bottom_point = (Vector3){0.0f, 0.0f, diamond_z - diamond_height / 2}; // Bottom point
    Vector3 front_point = (Vector3){0.0f, diamond_width / 2, diamond_z};          // Front point
    Vector3 back_point = (Vector3){0.0f, -diamond_width / 2, diamond_z};          // Back point
    Vector3 left_point = (Vector3){-diamond_width / 2, 0.0f, diamond_z};          // Left point
    Vector3 right_point = (Vector3){diamond_width / 2, 0.0f, diamond_z};          // Right point

    // Draw the diamond faces
    // Top pyramid
    if (mode == 0) {
        DrawTriangle3D(top_point, front_point, right_point, PUFF_CYAN); // Front-right face
        DrawTriangle3D(top_point, right_point, back_point, PUFF_CYAN);  // Back-right face
        DrawTriangle3D(top_point, back_point, left_point, PUFF_CYAN);   // Back-left face
        DrawTriangle3D(top_point, left_point, front_point, PUFF_CYAN);  // Front-left face

        // Bottom pyramid
        DrawTriangle3D(bottom_point, right_point, front_point, PUFF_CYAN); // Front-right face
        DrawTriangle3D(bottom_point, back_point, right_point, PUFF_CYAN);  // Back-right face
        DrawTriangle3D(bottom_point, left_point, back_point, PUFF_CYAN);   // Back-left face
        DrawTriangle3D(bottom_point, front_point, left_point, PUFF_CYAN);  // Front-left face
    }
    if (!IsKeyDown(KEY_LEFT_CONTROL) && obs_only == 0) {
        return;
    }

    int ego_dim = (env->dynamics_model == JERK || env->emit_jerk_ego_obs) ? EGO_FEATURES_JERK : EGO_FEATURES_CLASSIC;
    int extra = env->include_global_state ? GLOBAL_STATE_FEATURES : 0;
    int creward_dim = env->reward_conditioning ? CREWARD_FEATURES : 0;
    int max_obs = ego_dim + PARTNER_FEATURES * env->max_obs_partners + ROAD_FEATURES * MAX_ROAD_SEGMENT_OBSERVATIONS + creward_dim + extra;
    float (*observations)[max_obs] = (float (*)[max_obs])env->observations;
    float *agent_obs = &observations[agent_index][0];
    // self
    int active_idx = env->active_agent_indices[agent_index];
    float heading_self_x = env->entities[active_idx].heading_x;
    float heading_self_y = env->entities[active_idx].heading_y;
    float px = env->entities[active_idx].x;
    float py = env->entities[active_idx].y;
    // draw goal
    float goal_x = agent_obs[0] * 200;
    float goal_y = agent_obs[1] * 200;
    if (mode == 0) {
        DrawSphere((Vector3){goal_x, goal_y, 1}, 0.5f, LIGHTGREEN);
        DrawCircle3D((Vector3){goal_x, goal_y, 0.1f}, env->goal_radius, (Vector3){0, 0, 1}, 90.0f,
                     Fade(LIGHTGREEN, 0.3f));
    }

    if (mode == 1) {
        float goal_x_world = px + (goal_x * heading_self_x - goal_y * heading_self_y);
        float goal_y_world = py + (goal_x * heading_self_y + goal_y * heading_self_x);
        DrawSphere((Vector3){goal_x_world, goal_y_world, 1}, 0.5f, LIGHTGREEN);
        DrawCircle3D((Vector3){goal_x_world, goal_y_world, 0.1f}, env->goal_radius, (Vector3){0, 0, 1}, 90.0f,
                     Fade(LIGHTGREEN, 0.3f));
    }
    // First draw other agent observations
    int obs_idx = ego_dim; // Start after ego obs
    for (int j = 0; j < env->max_obs_partners; j++) {
        if (agent_obs[obs_idx] == 0 || agent_obs[obs_idx + 1] == 0) {
            obs_idx += PARTNER_FEATURES; // Move to next agent observation
            continue;
        }
        // Draw position of other agents
        float x = agent_obs[obs_idx] * 50;
        float y = agent_obs[obs_idx + 1] * 50;
        if (lasers && mode == 0) {
            DrawLine3D((Vector3){0, 0, 0}, (Vector3){x, y, 1}, ORANGE);
        }

        float partner_x = px + (x * heading_self_x - y * heading_self_y);
        float partner_y = py + (x * heading_self_y + y * heading_self_x);
        if (lasers && mode == 1) {
            DrawLine3D((Vector3){px, py, 1}, (Vector3){partner_x, partner_y, 1}, ORANGE);
        }

        float half_width = 0.5 * agent_obs[obs_idx + 2] * MAX_VEH_WIDTH;
        float half_len = 0.5 * agent_obs[obs_idx + 3] * MAX_VEH_LEN;
        float theta_x = agent_obs[obs_idx + 4];
        float theta_y = agent_obs[obs_idx + 5];
        float partner_angle = atan2f(theta_y, theta_x);
        float cos_heading = cosf(partner_angle);
        float sin_heading = sinf(partner_angle);
        Vector3 corners[4] = {
            (Vector3){x + (half_len * cos_heading - half_width * sin_heading),
                      y + (half_len * sin_heading + half_width * cos_heading), 1},
            (Vector3){x + (half_len * cos_heading + half_width * sin_heading),
                      y + (half_len * sin_heading - half_width * cos_heading), 1},
            (Vector3){x + (-half_len * cos_heading + half_width * sin_heading),
                      y + (-half_len * sin_heading - half_width * cos_heading), 1},
            (Vector3){x + (-half_len * cos_heading - half_width * sin_heading),
                      y + (-half_len * sin_heading + half_width * cos_heading), 1},
        };

        if (mode == 0) {
            for (int j = 0; j < 4; j++) {
                DrawLine3D(corners[j], corners[(j + 1) % 4], ORANGE);
            }
        }

        if (mode == 1) {
            Vector3 world_corners[4];
            for (int j = 0; j < 4; j++) {
                float lx = corners[j].x;
                float ly = corners[j].y;

                world_corners[j].x = px + (lx * heading_self_x - ly * heading_self_y);
                world_corners[j].y = py + (lx * heading_self_y + ly * heading_self_x);
                world_corners[j].z = 1;
            }
            for (int j = 0; j < 4; j++) {
                DrawLine3D(world_corners[j], world_corners[(j + 1) % 4], ORANGE);
            }
        }

        // draw an arrow above the car pointing in the direction that the partner is going
        float arrow_length = 2.5f;
        float arrow_x = x + arrow_length * cosf(partner_angle);
        float arrow_y = y + arrow_length * sinf(partner_angle);
        float arrow_x_world;
        float arrow_y_world;
        if (mode == 0) {
            DrawLine3D((Vector3){x, y, 0.0}, (Vector3){arrow_x, arrow_y, 0.0}, PUFF_WHITE);
        }
        if (mode == 1) {
            arrow_x_world = px + (arrow_x * heading_self_x - arrow_y * heading_self_y);
            arrow_y_world = py + (arrow_x * heading_self_y + arrow_y * heading_self_x);
            DrawLine3D((Vector3){partner_x, partner_y, 1}, (Vector3){arrow_x_world, arrow_y_world, 1}, PUFF_WHITE);
        }
        // Calculate perpendicular offsets for arrow head
        float arrow_size = 0.3f; // Size of the arrow head
        float dx = arrow_x - x;
        float dy = arrow_y - y;
        float length = sqrtf(dx * dx + dy * dy);
        if (length > 0) {
            // Normalize direction vector
            dx /= length;
            dy /= length;

            // Calculate perpendicular vector
            float perp_x = -dy * arrow_size;
            float perp_y = dx * arrow_size;

            float arrow_x_end1 = arrow_x - dx * arrow_size + perp_x;
            float arrow_y_end1 = arrow_y - dy * arrow_size + perp_y;
            float arrow_x_end2 = arrow_x - dx * arrow_size - perp_x;
            float arrow_y_end2 = arrow_y - dy * arrow_size - perp_y;

            // Draw the two lines forming the arrow head
            if (mode == 0) {
                DrawLine3D((Vector3){arrow_x, arrow_y, 0.0}, (Vector3){arrow_x_end1, arrow_y_end1, 0.0}, PUFF_WHITE);
                DrawLine3D((Vector3){arrow_x, arrow_y, 0.0}, (Vector3){arrow_x_end2, arrow_y_end2, 0.0}, PUFF_WHITE);
            }

            if (mode == 1) {
                float arrow_x_end1_world = px + (arrow_x_end1 * heading_self_x - arrow_y_end1 * heading_self_y);
                float arrow_y_end1_world = py + (arrow_x_end1 * heading_self_y + arrow_y_end1 * heading_self_x);
                float arrow_x_end2_world = px + (arrow_x_end2 * heading_self_x - arrow_y_end2 * heading_self_y);
                float arrow_y_end2_world = py + (arrow_x_end2 * heading_self_y + arrow_y_end2 * heading_self_x);
                DrawLine3D((Vector3){arrow_x_world, arrow_y_world, 0.0},
                           (Vector3){arrow_x_end1_world, arrow_y_end1_world, 0.0}, PUFF_WHITE);
                DrawLine3D((Vector3){arrow_x_world, arrow_y_world, 0.0},
                           (Vector3){arrow_x_end2_world, arrow_y_end2_world, 0.0}, PUFF_WHITE);
            }
        }

        obs_idx += PARTNER_FEATURES; // Move to next agent observation
    }
    // Then draw map observations
    int map_start_idx = ego_dim + PARTNER_FEATURES * env->max_obs_partners; // Start after agent observations
    for (int k = 0; k < MAX_ROAD_SEGMENT_OBSERVATIONS; k++) {          // Loop through potential map entities
        int entity_idx = map_start_idx + k * 7;
        if (agent_obs[entity_idx] == 0 && agent_obs[entity_idx + 1] == 0) {
            continue;
        }
        Color lineColor = BLUE; // Default color
        int entity_type = (int)agent_obs[entity_idx + 6];
        // Choose color based on entity type
        if (entity_type + 4 != ROAD_EDGE) {
            continue;
        }
        lineColor = PUFF_CYAN;
        // For road segments, draw line between start and end points
        float x_middle = agent_obs[entity_idx] * 50;
        float y_middle = agent_obs[entity_idx + 1] * 50;
        float rel_angle_x = (agent_obs[entity_idx + 4]);
        float rel_angle_y = (agent_obs[entity_idx + 5]);
        float rel_angle = atan2f(rel_angle_y, rel_angle_x);
        float segment_length = agent_obs[entity_idx + 2] * MAX_ROAD_SEGMENT_LENGTH;
        // Calculate endpoint using the relative angle directly
        // Calculate endpoint directly
        float x_start = x_middle - segment_length * cosf(rel_angle);
        float y_start = y_middle - segment_length * sinf(rel_angle);
        float x_end = x_middle + segment_length * cosf(rel_angle);
        float y_end = y_middle + segment_length * sinf(rel_angle);

        if (lasers && mode == 0) {
            DrawLine3D((Vector3){0, 0, 0}, (Vector3){x_middle, y_middle, 1}, lineColor);
        }

        if (mode == 1) {
            float x_middle_world = px + (x_middle * heading_self_x - y_middle * heading_self_y);
            float y_middle_world = py + (x_middle * heading_self_y + y_middle * heading_self_x);
            float x_start_world = px + (x_start * heading_self_x - y_start * heading_self_y);
            float y_start_world = py + (x_start * heading_self_y + y_start * heading_self_x);
            float x_end_world = px + (x_end * heading_self_x - y_end * heading_self_y);
            float y_end_world = py + (x_end * heading_self_y + y_end * heading_self_x);
            DrawCube((Vector3){x_middle_world, y_middle_world, 1}, 0.5f, 0.5f, 0.5f, lineColor);
            DrawLine3D((Vector3){x_start_world, y_start_world, 1}, (Vector3){x_end_world, y_end_world, 1}, BLUE);
            if (lasers)
                DrawLine3D((Vector3){px, py, 1}, (Vector3){x_middle_world, y_middle_world, 1}, lineColor);
        }
        if (mode == 0) {
            DrawCube((Vector3){x_middle, y_middle, 1}, 0.5f, 0.5f, 0.5f, lineColor);
            DrawLine3D((Vector3){x_start, y_start, 1}, (Vector3){x_end, y_end, 1}, BLUE);
        }
    }
}

void draw_road_edge(Drive *env, float start_x, float start_y, float end_x, float end_y) {
    Color CURB_TOP = (Color){220, 220, 220, 255};  // Top surface - lightest
    Color CURB_SIDE = (Color){180, 180, 180, 255}; // Side faces - medium
    Color CURB_BOTTOM = (Color){160, 160, 160, 255};
    // Calculate curb dimensions
    float curb_height = 0.5f; // Height of the curb
    float curb_width = 0.3f;  // Width/thickness of the curb
    float road_z = 0.0f;      // Ensure z-level for roads is below agents

    // Calculate direction vector between start and end
    Vector3 direction = {end_x - start_x, end_y - start_y, 0.0f};

    // Calculate length of the segment
    float length = sqrtf(direction.x * direction.x + direction.y * direction.y);

    // Normalize direction vector
    Vector3 normalized_dir = {direction.x / length, direction.y / length, 0.0f};

    // Calculate perpendicular vector for width
    Vector3 perpendicular = {-normalized_dir.y, normalized_dir.x, 0.0f};

    // Calculate the four bottom corners of the curb
    Vector3 b1 = {start_x - perpendicular.x * curb_width / 2, start_y - perpendicular.y * curb_width / 2, road_z};
    Vector3 b2 = {start_x + perpendicular.x * curb_width / 2, start_y + perpendicular.y * curb_width / 2, road_z};
    Vector3 b3 = {end_x + perpendicular.x * curb_width / 2, end_y + perpendicular.y * curb_width / 2, road_z};
    Vector3 b4 = {end_x - perpendicular.x * curb_width / 2, end_y - perpendicular.y * curb_width / 2, road_z};

    // Draw the curb faces
    // Bottom face
    DrawTriangle3D(b1, b2, b3, CURB_BOTTOM);
    DrawTriangle3D(b1, b3, b4, CURB_BOTTOM);

    // Top face (raised by curb_height)
    Vector3 t1 = {b1.x, b1.y, b1.z + curb_height};
    Vector3 t2 = {b2.x, b2.y, b2.z + curb_height};
    Vector3 t3 = {b3.x, b3.y, b3.z + curb_height};
    Vector3 t4 = {b4.x, b4.y, b4.z + curb_height};
    DrawTriangle3D(t1, t3, t2, CURB_TOP);
    DrawTriangle3D(t1, t4, t3, CURB_TOP);

    // Side faces
    DrawTriangle3D(b1, t1, b2, CURB_SIDE);
    DrawTriangle3D(t1, t2, b2, CURB_SIDE);
    DrawTriangle3D(b2, t2, b3, CURB_SIDE);
    DrawTriangle3D(t2, t3, b3, CURB_SIDE);
    DrawTriangle3D(b3, t3, b4, CURB_SIDE);
    DrawTriangle3D(t3, t4, b4, CURB_SIDE);
    DrawTriangle3D(b4, t4, b1, CURB_SIDE);
    DrawTriangle3D(t4, t1, b1, CURB_SIDE);
}

void draw_scene(Drive *env, Client *client, int mode, int obs_only, int lasers, int show_grid) {
    map_asset_ensure_grid(env);

    if (show_grid) {
        float grid_start_x = env->grid_map->top_left_x;
        float grid_start_y = env->grid_map->bottom_right_y;
        for (int i = 0; i < env->grid_map->grid_cols; i++) {
            for (int j = 0; j < env->grid_map->grid_rows; j++) {
                float x = grid_start_x + i * GRID_CELL_SIZE;
                float y = grid_start_y + j * GRID_CELL_SIZE;
                DrawCubeWires((Vector3){x + GRID_CELL_SIZE / 2, y + GRID_CELL_SIZE / 2, 0.0f}, GRID_CELL_SIZE,
                              GRID_CELL_SIZE, 0.1f, Fade(PUFF_BACKGROUND2, 0.3f));
            }
        }
    }

    // Draw a grid to help with orientation
    for (int i = 0; i < env->num_entities; i++) {
        // Draw objects
        if (env->entities[i].type == VEHICLE || env->entities[i].type == PEDESTRIAN ||
            env->entities[i].type == CYCLIST) {
            // Check if this vehicle is an active agent
            bool is_active_agent = false;
            bool is_static_agent = false;
            int agent_index = -1;
            for (int j = 0; j < env->active_agent_count; j++) {
                if (env->active_agent_indices[j] == i) {
                    is_active_agent = true;
                    agent_index = j;
                    break;
                }
            }
            for (int j = 0; j < env->static_agent_count; j++) {
                if (env->static_agent_indices[j] == i) {
                    is_static_agent = true;
                    break;
                }
            }
            // HIDE CARS ON RESPAWN - IMPORTANT TO KNOW VISUAL SETTING
            if ((!is_active_agent && !is_static_agent) || env->entities[i].respawn_timestep != -1) {
                continue;
            }
            Vector3 position;
            float heading;
            position = (Vector3){env->entities[i].x, env->entities[i].y, 1.1};
            heading = env->entities[i].heading;
            // Create size vector
            Vector3 size = {env->entities[i].length, env->entities[i].width, env->entities[i].height};

            bool is_expert = (!is_active_agent) && (env->entities[i].mark_as_expert == 1);

            // Save current transform
            if (mode == 1) {
                float cos_heading = env->entities[i].heading_x;
                float sin_heading = env->entities[i].heading_y;

                // Calculate half dimensions
                float half_len = env->entities[i].length * 0.5f;
                float half_width = env->entities[i].width * 0.5f;

                // Calculate the four corners of the collision box
                Vector3 corners[4] = {
                    (Vector3){position.x + (half_len * cos_heading - half_width * sin_heading),
                              position.y + (half_len * sin_heading + half_width * cos_heading), position.z},
                    (Vector3){position.x + (half_len * cos_heading + half_width * sin_heading),
                              position.y + (half_len * sin_heading - half_width * cos_heading), position.z},
                    (Vector3){position.x + (-half_len * cos_heading + half_width * sin_heading),
                              position.y + (-half_len * sin_heading - half_width * cos_heading), position.z},
                    (Vector3){position.x + (-half_len * cos_heading - half_width * sin_heading),
                              position.y + (-half_len * sin_heading + half_width * cos_heading), position.z},

                };

                if (agent_index == env->human_agent_idx &&
                    !env->entities[agent_index].metrics_array[REACHED_GOAL_IDX]) {
                    draw_agent_obs(env, agent_index, mode, obs_only, lasers);
                }

                if ((obs_only || IsKeyDown(KEY_LEFT_CONTROL)) && agent_index != env->human_agent_idx) {
                    continue;
                }

                // --- Draw the car  ---
                Color car_color = GRAY; // default for static
                if (is_expert)
                    car_color = GOLD; // expert replay
                if (is_active_agent)
                    car_color = BLUE; // policy-controlled
                if (is_active_agent && env->entities[i].collision_state > 0)
                    car_color = RED;
                rlSetLineWidth(3.0f);
                for (int j = 0; j < 4; j++) {
                    DrawLine3D(corners[j], corners[(j + 1) % 4], car_color);
                }
                // --- Draw a heading arrow pointing forward ---
                Vector3 arrowStart = position;
                Vector3 arrowEnd = {position.x + cos_heading * half_len * 1.5f, // extend arrow beyond car
                                    position.y + sin_heading * half_len * 1.5f, position.z};

                DrawLine3D(arrowStart, arrowEnd, car_color);
                DrawSphere(arrowEnd, 0.2f, car_color); // arrow tip

            } else { // Agent view
                rlPushMatrix();
                // Translate to position, rotate around Y axis, then draw
                rlTranslatef(position.x, position.y, position.z);
                rlRotatef(heading * RAD2DEG, 0.0f, 0.0f, 1.0f); // Convert radians to degrees

                // Select car model (skip index 0)
                Model car_model = client->cars[(i % 5) + 1]; // Cycles through indices 1-5

                if (agent_index == env->human_agent_idx) {
                    car_model = client->cars[0]; // Ego agent always uses red car
                } else if (is_active_agent) {

                    car_model = client->cars[(i % 5) + 1];

                    if (env->entities[i].collision_state > 0) {
                        car_model = client->cars[0]; // Collided agents use red
                    }
                }
                // Draw obs for selected agent index
                if (agent_index == env->human_agent_idx &&
                    (!env->entities[agent_index].metrics_array[REACHED_GOAL_IDX] ||
                     env->goal_behavior == GOAL_GENERATE_NEW || env->goal_behavior == GOAL_STOP ||
                     env->goal_behavior == GOAL_SAMPLE_LANE_AHEAD)) {
                    draw_agent_obs(env, agent_index, mode, obs_only, lasers);
                }

                // Draw cube for cars static and active
                // Calculate scale factors based on desired size and model dimensions
                BoundingBox bounds = GetModelBoundingBox(car_model);
                Vector3 model_size = {bounds.max.x - bounds.min.x, bounds.max.y - bounds.min.y,
                                      bounds.max.z - bounds.min.z};
                Vector3 scale = {size.x / model_size.x, size.y / model_size.y, size.z / model_size.z};
                // if((obs_only ||  IsKeyDown(KEY_LEFT_CONTROL)) && agent_index != env->human_agent_idx){
                //     rlPopMatrix();
                //     continue;
                // }
                if (env->entities[i].type == CYCLIST) {
                    scale = (Vector3){0.01, 0.01, 0.01};
                    car_model = client->cyclist;
                }
                if (env->entities[i].type == PEDESTRIAN) {
                    scale = (Vector3){2, 2, 2};
                    car_model = client->pedestrian;
                }
                DrawModelEx(car_model, (Vector3){0, 0, 0}, (Vector3){1, 0, 0}, 90.0f, scale, WHITE);
                {
                    float half_len = env->entities[i].length * 0.5f;
                    float half_width = env->entities[i].width * 0.5f;
                    Vector3 corners[4] = {
                        (Vector3){half_len, -half_width, 0},  // Front-left
                        (Vector3){half_len, half_width, 0},   // Front-right
                        (Vector3){-half_len, half_width, 0},  // Back-right
                        (Vector3){-half_len, -half_width, 0}, // Back-left
                    };
                    Color wire_color = GRAY; // static
                    if (!is_active_agent && env->entities[i].mark_as_expert == 1)
                        wire_color = GOLD; // expert replay
                    if (is_active_agent)
                        wire_color = BLUE; // policy
                    if (is_active_agent && env->entities[i].collision_state > 0)
                        wire_color = RED;
                    rlSetLineWidth(2.0f);
                    for (int j = 0; j < 4; j++) {
                        DrawLine3D(corners[j], corners[(j + 1) % 4], wire_color);
                    }
                }
                rlPopMatrix();
            }

            // FPV Camera Control
            if (IsKeyDown(KEY_SPACE) && env->human_agent_idx == agent_index) {
                Vector3 camera_position = (Vector3){position.x - (25.0f * cosf(heading)),
                                                    position.y - (25.0f * sinf(heading)), position.z + 15};

                Vector3 camera_target = (Vector3){position.x + 40.0f * cosf(heading),
                                                  position.y + 40.0f * sinf(heading), position.z - 5.0f};
                client->camera.position = camera_position;
                client->camera.target = camera_target;
                client->camera.up = (Vector3){0, 0, 1};
            }
            if (IsKeyReleased(KEY_SPACE)) {
                client->camera.position = client->default_camera_position;
                client->camera.target = client->default_camera_target;
                client->camera.up = (Vector3){0, 0, 1};
            }
            // Draw route polyline for all agents that have one (IDM agents)
            if (env->entities[i].route_size >= 2 && !IsKeyDown(KEY_LEFT_CONTROL) && obs_only == 0) {
                rlSetLineWidth(3.0f);
                Color route_color = (i == env->active_agent_indices[env->human_agent_idx])
                    ? (Color){0, 255, 0, 230}   // bright green for ego
                    : (Color){0, 200, 255, 180}; // cyan for others
                for (int r = 0; r < env->entities[i].route_size - 1; r++) {
                    Vector3 rstart = {env->entities[i].route_x[r], env->entities[i].route_y[r], 2.0f};
                    Vector3 rend = {env->entities[i].route_x[r+1], env->entities[i].route_y[r+1], 2.0f};
                    DrawLine3D(rstart, rend, route_color);
                }
            }
            // Draw goal position for active agents
            if (!is_active_agent || env->entities[i].valid == 0) {
                continue;
            }
            if (!IsKeyDown(KEY_LEFT_CONTROL) && obs_only == 0) {
                DrawSphere((Vector3){env->entities[i].goal_position_x, env->entities[i].goal_position_y, 1}, 0.5f,
                           DARKGREEN);

                DrawCircle3D((Vector3){env->entities[i].goal_position_x, env->entities[i].goal_position_y, 0.1f},
                             env->goal_radius, (Vector3){0, 0, 1}, 90.0f, Fade(LIGHTGREEN, 0.9f));
            }
        }
        // Draw road elements
        if (env->entities[i].type <= 3 && env->entities[i].type >= 7) {
            continue;
        }
        for (int j = 0; j < env->entities[i].array_size - 1; j++) {
            Vector3 start = {env->entities[i].traj_x[j], env->entities[i].traj_y[j], 1};
            Vector3 end = {env->entities[i].traj_x[j + 1], env->entities[i].traj_y[j + 1], 1};
            Color lineColor = GRAY;
            if (env->entities[i].type == ROAD_LANE)
                lineColor = Fade(SOFT_YELLOW, 0.25f);
            else if (env->entities[i].type == ROAD_LINE)
                lineColor = WHITE;
            else if (env->entities[i].type == ROAD_EDGE)
                lineColor = WHITE;
            else if (env->entities[i].type == DRIVEWAY)
                lineColor = RED;

            if (!IsKeyDown(KEY_LEFT_CONTROL) && obs_only == 0) {
                if (env->entities[i].type == ROAD_EDGE) {
                    draw_road_edge(env, start.x, start.y, end.x, end.y);
                } else if (env->entities[i].type == ROAD_LANE || env->entities[i].type == ROAD_LINE) {
                    // Draw road lanes and lines as purple lines
                    rlSetLineWidth(2.0f);
                    DrawLine3D(start, end, lineColor);
                }
            }
        }
    }

    EndMode3D();

    // Draw track indices for the tracks to predict
    if (mode == 1 && env->control_mode == CONTROL_WOSAC) {
        float map_height = env->grid_map->top_left_y - env->grid_map->bottom_right_y;
        float pixels_per_world_unit = client->height / map_height;

        for (int i = 0; i < env->active_agent_count; i++) {
            // Ignore respawned agents
            if (env->entities[i].respawn_timestep != -1) {
                continue;
            }
            int agent_idx = env->active_agent_indices[i];
            int womd_track_idx = env->tracks_to_predict_indices[i];

            float raw_x = -env->entities[agent_idx].x * pixels_per_world_unit;
            float raw_y = env->entities[agent_idx].y * pixels_per_world_unit;

            int screen_x = (int)raw_x + client->width / 2 + 20;
            int screen_y = (int)raw_y + client->height / 2 - 25;

            if (screen_x >= 0 && screen_x <= client->width && screen_y >= 0 && screen_y <= client->height) {
                char text[32];
                snprintf(text, sizeof(text), "%d", womd_track_idx);
                int text_width = MeasureText(text, 20);
                DrawText(text, screen_x - text_width / 2, screen_y, 20, PUFF_WHITE);
            }
        }
    }
}

void c_render(Drive *env) {
    map_asset_ensure_grid(env);
    if (env->client == NULL) {
        env->client = make_client(env);
    }
    Client *client = env->client;
    BeginDrawing();
    Color road = (Color){35, 35, 37, 255};
    ClearBackground(road);
    BeginMode3D(client->camera);
    handle_camera_controls(env->client);
    draw_scene(env, client, 0, 0, 0, 0);

    if (IsKeyPressed(KEY_TAB)) {
        env->human_agent_idx = (env->human_agent_idx + 1) % env->active_agent_count;
    }

    // Draw debug info
    DrawText(TextFormat("Camera Position: (%.2f, %.2f, %.2f)", client->camera.position.x, client->camera.position.y,
                        client->camera.position.z),
             10, 10, 20, PUFF_WHITE);
    DrawText(TextFormat("Camera Target: (%.2f, %.2f, %.2f)", client->camera.target.x, client->camera.target.y,
                        client->camera.target.z),
             10, 30, 20, PUFF_WHITE);
    DrawText(TextFormat("Timestep: %d", env->timestep), 10, 50, 20, PUFF_WHITE);

    int human_idx = env->active_agent_indices[env->human_agent_idx];
    DrawText(TextFormat("Controlling Agent: %d", env->human_agent_idx), 10, 70, 20, PUFF_WHITE);
    DrawText(TextFormat("Agent Index: %d", human_idx), 10, 90, 20, PUFF_WHITE);

    // Display current action values - yellow when controlling, white otherwise
    Color action_color = IsKeyDown(KEY_LEFT_SHIFT) ? YELLOW : PUFF_WHITE;

    if (env->action_type == 0) { // discrete
        int *action_array = (int *)env->actions;
        int action_val = action_array[env->human_agent_idx];

        if (env->dynamics_model == CLASSIC) {
            int num_steer = 13;
            int accel_idx = action_val / num_steer;
            int steer_idx = action_val % num_steer;
            float accel_value = ACCELERATION_VALUES[accel_idx];
            float steer_value = STEERING_VALUES[steer_idx];

            DrawText(TextFormat("Acceleration: %.2f m/s^2", accel_value), 10, 110, 20, action_color);
            DrawText(TextFormat("Steering: %.3f", steer_value), 10, 130, 20, action_color);
        } else if (env->dynamics_model == JERK) {
            int num_lat = 3;
            int jerk_long_idx = action_val / num_lat;
            int jerk_lat_idx = action_val % num_lat;
            float jerk_long_value = JERK_LONG[jerk_long_idx];
            float jerk_lat_value = JERK_LAT[jerk_lat_idx];

            DrawText(TextFormat("Longitudinal Jerk: %.2f m/s^3", jerk_long_value), 10, 110, 20, action_color);
            DrawText(TextFormat("Lateral Jerk: %.2f m/s^3", jerk_lat_value), 10, 130, 20, action_color);
        }
    } else { // continuous
        float (*action_array_f)[2] = (float (*)[2])env->actions;
        DrawText(TextFormat("Acceleration: %.2f", action_array_f[env->human_agent_idx][0]), 10, 110, 20, action_color);
        DrawText(TextFormat("Steering: %.2f", action_array_f[env->human_agent_idx][1]), 10, 130, 20, action_color);
    }

    // Show key press status
    int status_y = 150;
    if (IsKeyDown(KEY_LEFT_SHIFT)) {
        DrawText("[shift pressed]", 10, status_y, 20, YELLOW);
        status_y += 20;
    }
    if (IsKeyDown(KEY_SPACE)) {
        DrawText("[space pressed]", 10, status_y, 20, YELLOW);
        status_y += 20;
    }
    if (IsKeyDown(KEY_LEFT_CONTROL)) {
        DrawText("[ctrl pressed]", 10, status_y, 20, YELLOW);
        status_y += 20;
    }

    // Controls help
    DrawText("Controls: SHIFT + W/S - Accelerate/Brake, SHIFT + A/D - Steer, TAB - Switch Agent", 10,
             client->height - 30, 20, PUFF_WHITE);

    DrawText(TextFormat("Grid Rows: %d", env->grid_map->grid_rows), 10, status_y, 20, PUFF_WHITE);
    DrawText(TextFormat("Grid Cols: %d", env->grid_map->grid_cols), 10, status_y + 20, 20, PUFF_WHITE);
    EndDrawing();
}

void close_client(Client *client) {
    if (client->cycle_anim != NULL) {
        UnloadModelAnimations(client->cycle_anim, client->cycle_anim_count);
        client->cycle_anim = NULL;
    }
    for (int i = 0; i < 6; i++) {
        UnloadModel(client->cars[i]);
    }
    UnloadModel(client->cyclist);
    UnloadModel(client->pedestrian);
    UnloadTexture(client->puffers);
    CloseWindow();
    free(client);
}
