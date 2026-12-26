# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Live-verified GPU and low-level native property-based regression tests for behavior-benchX.

Covers 100% of the 23 GPU/native-fault-injection/build bugs excluded from CPU-only CI:
BUG-07, BUG-08, BUG-22, BUG-69, BUG-77, BUG-83, BUG-86, BUG-95, BUG-100, BUG-114,
BUG-115, BUG-118, BUG-120, BUG-121, BUG-122, BUG-129, BUG-133, BUG-134, BUG-135,
BUG-136, BUG-137, BUG-138, and BUG-168.

Guarded with ``_HAS_CUDA_GPU`` + ``pytest.mark.skipif`` so CPU-only CI skips cleanly
with 0 failures while live RTX 4090 runs execute and verify 100% of all 23 properties.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import pufferlib._C  # noqa: F401
from pufferlib.ocean.benchmark import estimators, metrics
from pufferlib.ocean.drive.drive import save_map_binary
from pufferlib.prediction.smart.attention_layer import AttentionLayer
from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding
from pufferlib.prediction.smart.graph_data import Batch, HeteroData
from tests._prop_testing import assume, booleans, floats, forall, integers, lists, sampled_from, text


REPO_ROOT = Path(__file__).resolve().parents[1]
_HAS_CUDA_GPU = bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)

pytestmark = pytest.mark.skipif(not _HAS_CUDA_GPU, reason="requires CUDA GPU")


# ---------------------------------------------------------------------------
# Shared GPU & native test helpers
# ---------------------------------------------------------------------------


def _misalign(t: torch.Tensor, offset_elems: int = 1) -> torch.Tensor:
    """Return a contiguous view shifted by ``offset_elems`` elements so data_ptr & 15 != 0."""
    flat = t.contiguous().view(-1)
    buf = torch.empty(flat.numel() + offset_elems, dtype=t.dtype, device=t.device)
    buf[offset_elems:].copy_(flat)
    view = buf[offset_elems:].view(t.shape)
    assert view.is_contiguous()
    if flat.numel() > 0 and t.element_size() == 4 and (offset_elems % 4) != 0:
        assert (view.data_ptr() & 15) != 0
    return view


def _pack_fourier_11(fe: FourierEmbedding) -> tuple[list[torch.Tensor], list[float]]:
    args = list(fe.pack_eval_cuda_args())
    weights = [args[0], args[1], args[2], args[3], args[4], args[6], args[7], args[8], args[9], args[11], args[12]]
    eps = [float(args[5]), float(args[10])]
    return weights, eps


def _make_decoder_weights(
    num_layers: int,
    hidden: int,
    num_heads: int,
    head_dim: int,
    *,
    seed: int,
    device: str = "cuda",
) -> tuple[list[torch.Tensor], list[AttentionLayer]]:
    """Build flat packed weights (3 * num_layers * 27 tensors) plus temporal AttentionLayers."""
    torch.manual_seed(seed)
    hd = num_heads * head_dim
    z_hd = torch.zeros(hd, device=device)
    all_w: list[torch.Tensor] = []
    t_layers: list[AttentionLayer] = []
    for _ in range(num_layers):
        attn_t = AttentionLayer(hidden, num_heads, head_dim, dropout=0.0, bipartite=False, has_pos_emb=True).to(device).eval()
        attn_p = AttentionLayer(hidden, num_heads, head_dim, dropout=0.0, bipartite=True, has_pos_emb=True).to(device).eval()
        attn_a = AttentionLayer(hidden, num_heads, head_dim, dropout=0.0, bipartite=False, has_pos_emb=True).to(device).eval()
        t_layers.append(attn_t)
        all_w.extend(attn_t.pack_eval_weights(mode="temporal", zeros_hd=z_hd))
        all_w.extend(attn_p.pack_eval_weights(mode="cross", zeros_hd=z_hd))
        all_w.extend(attn_a.pack_eval_weights(mode="self", zeros_hd=z_hd))
    return all_w, t_layers


def _make_simple_map_dict(map_idx: int, *, num_moving: int = 3, traj_len: int = 21) -> dict:
    """Create a small deterministic Waymo-style binary scenario dict."""
    objs = []
    for k in range(num_moving):
        x0 = -10.0 + k * 8.0
        y0 = 0.0 if (k % 2 == 0) else 3.5
        vx = 3.0 + 0.5 * k
        objs.append(
            {
                "id": k + 1,
                "type": "vehicle",
                "position": [{"x": x0 + vx * 0.1 * t, "y": y0, "z": 0.0} for t in range(traj_len)],
                "velocity": [{"x": vx, "y": 0.0, "z": 0.0} for _ in range(traj_len)],
                "heading": [0.0 for _ in range(traj_len)],
                "valid": [1 for _ in range(traj_len)],
                "width": 2.0,
                "length": 4.5,
                "height": 1.6,
                "goalPosition": {"x": x0 + vx * 0.1 * (traj_len - 1), "y": y0, "z": 0.0},
                "mark_as_expert": 0,
            }
        )
    roads = [
        {
            "id": 100,
            "type": "lane",
            "map_element_id": 2,
            "geometry": [{"x": -20.0 + 2.0 * i, "y": 0.0, "z": 0.0} for i in range(40)],
            "exit_lanes": [],
        },
        {
            "id": 200,
            "type": "road_edge",
            "map_element_id": 15,
            "geometry": [{"x": -20.0 + 2.0 * i, "y": -3.2, "z": 0.0} for i in range(40)],
            "exit_lanes": [],
        },
        {
            "id": 201,
            "type": "road_edge",
            "map_element_id": 15,
            "geometry": [{"x": -20.0 + 2.0 * i, "y": 6.7, "z": 0.0} for i in range(40)],
            "exit_lanes": [],
        },
    ]
    return {
        "name": f"gpu_prop_map_{map_idx}",
        "scenario_id": f"gpu_prop_map_{map_idx}",
        "sdc_track_index": 0,
        "objects": objs,
        "roads": roads,
        "tl_states": {},
        "metadata": {
            "sdc_track_index": 0,
            "objects_of_interest": [1],
            "tracks_to_predict": [{"track_index": 0}],
        },
    }


def _make_valid_t0_edges_inputs(
    n_agents: int,
    h_tok: int,
    n_pl: int,
    n_graphs: int,
    pos_dim: int,
    seed: int,
) -> tuple[torch.Tensor, ...]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    mask_h = torch.rand((n_agents, h_tok), generator=g, device="cuda") > 0.2
    pos_h = torch.randn((n_agents, h_tok, pos_dim), generator=g, device="cuda") * 8.0
    head_h = torch.rand((n_agents, h_tok), generator=g, device="cuda") * 6.283185 - 3.141592
    head_vec_h = torch.stack((head_h.cos(), head_h.sin()), dim=-1).contiguous()
    pos_pl = torch.randn((n_pl, pos_dim), generator=g, device="cuda") * 8.0
    orient_pl = torch.rand((n_pl,), generator=g, device="cuda") * 6.283185 - 3.141592
    a_splits = [0] + sorted(int(k * n_agents // n_graphs) for k in range(1, n_graphs)) + [n_agents]
    p_splits = [0] + sorted(int(k * n_pl // n_graphs) for k in range(1, n_graphs)) + [n_pl]
    ptr_a = torch.tensor(a_splits, dtype=torch.int64, device="cuda")
    ptr_p = torch.tensor(p_splits, dtype=torch.int64, device="cuda")
    return mask_h, pos_h, head_h, head_vec_h, pos_pl, orient_pl, ptr_a, ptr_p


def _make_valid_wosac_interaction_inputs(
    n_agents: int,
    r_full: int,
    t_steps: int,
    e_cnt: int,
    seed: int,
    *,
    rh_mode: str = "full",
    with_valid: bool = True,
) -> list[torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    cx = torch.randn((n_agents, r_full, t_steps), generator=g, device="cuda") * 10.0
    cy = torch.randn((n_agents, r_full, t_steps), generator=g, device="cuda") * 10.0
    r_h = 1 if rh_mode == "one" else r_full
    ch = torch.rand((n_agents, r_h, t_steps), generator=g, device="cuda") * 6.283185 - 3.141592
    valid = (
        (torch.rand((n_agents, r_full, t_steps), generator=g, device="cuda") > 0.1)
        if with_valid
        else torch.empty((0,), dtype=torch.bool, device="cuda")
    )
    length = torch.full((n_agents,), 4.5, dtype=torch.float32, device="cuda")
    width = torch.full((n_agents,), 2.0, dtype=torch.float32, device="cuda")
    ag_ord = torch.arange(n_agents, dtype=torch.int64, device="cuda")
    sag_s = torch.tensor([0], dtype=torch.int64, device="cuda")
    sag_e = torch.tensor([n_agents], dtype=torch.int64, device="cuda")
    ev2res = torch.full((n_agents,), -1, dtype=torch.int64, device="cuda")
    if e_cnt > 0:
        ev2res[:e_cnt] = torch.arange(e_cnt, dtype=torch.int64, device="cuda")
    rv = torch.ones((n_agents, t_steps), dtype=torch.bool, device="cuda")
    return [cx, cy, ch, valid, length, width, ag_ord, sag_s, sag_e, ev2res, rv]


def _make_valid_wosac_map_inputs(
    n_agents: int,
    r_full: int,
    t_steps: int,
    e_cnt: int,
    n_segs: int,
    seed: int,
) -> list[torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    sx = torch.randn((n_agents, r_full, t_steps), generator=g, device="cuda") * 10.0
    sy = torch.randn((n_agents, r_full, t_steps), generator=g, device="cuda") * 10.0
    sh = torch.rand((n_agents, r_full, t_steps), generator=g, device="cuda") * 6.283185 - 3.141592
    rx = torch.randn((n_agents, 1, t_steps), generator=g, device="cuda") * 10.0
    ry = torch.randn((n_agents, 1, t_steps), generator=g, device="cuda") * 10.0
    rh = torch.rand((n_agents, 1, t_steps), generator=g, device="cuda") * 6.283185 - 3.141592
    rv = torch.ones((n_agents, 1, t_steps), dtype=torch.bool, device="cuda")
    length = torch.full((n_agents,), 4.5, dtype=torch.float32, device="cuda")
    width = torch.full((n_agents,), 2.0, dtype=torch.float32, device="cuda")
    ev_idx = torch.arange(e_cnt, dtype=torch.int64, device="cuda")
    ev_scen = torch.zeros((e_cnt,), dtype=torch.int32, device="cuda")
    n_chks = (n_segs + 31) // 32 if n_segs > 0 else 0
    ss_s = torch.tensor([0], dtype=torch.int32, device="cuda")
    ss_e = torch.tensor([n_segs], dtype=torch.int32, device="cuda")
    sc_s = torch.tensor([0], dtype=torch.int32, device="cuda")
    sc_e = torch.tensor([n_chks], dtype=torch.int32, device="cuda")
    st_x = torch.arange(n_segs, dtype=torch.float32, device="cuda")
    st_y = torch.zeros((n_segs,), dtype=torch.float32, device="cuda")
    ste_x = torch.ones((n_segs,), dtype=torch.float32, device="cuda")
    ste_y = torch.zeros((n_segs,), dtype=torch.float32, device="cuda")
    invd = torch.ones((n_segs,), dtype=torch.float32, device="cuda")
    pidx = torch.zeros((n_segs,), dtype=torch.int32, device="cuda")
    nidx = torch.zeros((n_segs,), dtype=torch.int32, device="cuda")
    flags = torch.zeros((n_segs,), dtype=torch.uint8, device="cuda")
    chk_aabb = torch.zeros((n_chks, 4), dtype=torch.float32, device="cuda")
    if n_chks > 0:
        chk_aabb[:, 0] = -100.0
        chk_aabb[:, 1] = 100.0
        chk_aabb[:, 2] = -100.0
        chk_aabb[:, 3] = 100.0
    return [
        sx, sy, sh, rx, ry, rh, rv, length, width,
        ev_idx, ev_scen, ss_s, ss_e, sc_s, sc_e,
        st_x, st_y, ste_x, ste_y, invd, pidx, nidx, flags, chk_aabb,
    ]


def _make_valid_wosac_reduce_inputs(
    n_agents: int,
    e_cnt: int,
    r_full: int,
    r_use: int,
    t_steps: int,
    seed: int,
) -> list[torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    sx = torch.randn((n_agents, r_full, t_steps), generator=g, device="cuda") * 10.0
    sy = torch.randn((n_agents, r_full, t_steps), generator=g, device="cuda") * 10.0
    sh = torch.rand((n_agents, r_full, t_steps), generator=g, device="cuda") * 6.283185 - 3.141592
    rx = torch.randn((n_agents, 1, t_steps), generator=g, device="cuda") * 10.0
    ry = torch.randn((n_agents, 1, t_steps), generator=g, device="cuda") * 10.0
    rh = torch.rand((n_agents, 1, t_steps), generator=g, device="cuda") * 6.283185 - 3.141592
    rv = torch.ones((n_agents, 1, t_steps), dtype=torch.bool, device="cuda")
    ev_idx = torch.arange(e_cnt, dtype=torch.int64, device="cuda")
    is_veh = torch.ones((e_cnt,), dtype=torch.bool, device="cuda")
    sim_sd = torch.zeros((e_cnt, r_use, t_steps), dtype=torch.float32, device="cuda")
    ref_sd = torch.zeros((e_cnt, 1, t_steps), dtype=torch.float32, device="cuda")
    sim_ttc = torch.zeros((e_cnt, r_use, t_steps), dtype=torch.float32, device="cuda")
    ref_ttc = torch.zeros((e_cnt, 1, t_steps), dtype=torch.float32, device="cuda")
    sim_re = torch.zeros((e_cnt, r_use, t_steps), dtype=torch.float32, device="cuda")
    ref_re = torch.zeros((e_cnt, 1, t_steps), dtype=torch.float32, device="cuda")
    sim_coll = torch.zeros((e_cnt, r_use), dtype=torch.bool, device="cuda")
    ref_coll = torch.zeros((e_cnt, 1), dtype=torch.bool, device="cuda")
    sim_off = torch.zeros((e_cnt, r_use), dtype=torch.bool, device="cuda")
    ref_off = torch.zeros((e_cnt, 1), dtype=torch.bool, device="cuda")
    return [
        sx, sy, sh, rx, ry, rh, rv, ev_idx, is_veh,
        sim_sd, ref_sd, sim_ttc, ref_ttc, sim_re, ref_re,
        sim_coll, ref_coll, sim_off, ref_off,
    ]


# ---------------------------------------------------------------------------
# Module-scoped compiled C / C++ / LD_PRELOAD fixtures (strictly in tmp_path)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _visualize_binaries(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Compile standalone visualize binary + wrapped OpenVideo/WriteFrame/HiDPI harness from visualize.c."""
    bdir = tmp_path_factory.mktemp("bug07_visualize")
    ini_cfg = bdir / "bbx_ini_config.h"
    ini_cfg.write_text(
        '#define INI_START_COMMENT_PREFIXES "#"\n#define INI_INLINE_COMMENT_PREFIXES "#"\n',
        encoding="utf-8",
    )
    rl_dir = REPO_ROOT / "raylib-6.2_linux_amd64"
    inih_dir = REPO_ROOT / "inih-r63"
    common_flags = [
        "-O0",
        "-DPLATFORM_DESKTOP",
        "-Wno-implicit-function-declaration",
        "-include", str(ini_cfg),
        f"-I{rl_dir / 'include'}",
        f"-I{inih_dir}",
        f"-I{REPO_ROOT / 'csrc' / 'extensions'}",
        f"-I{REPO_ROOT / 'csrc' / 'ocean'}",
        f"-I{REPO_ROOT / 'csrc' / 'ocean' / 'drive'}",
    ]
    lib_flags = [str(rl_dir / "lib" / "libraylib.a"), "-lm", "-lpthread", "-ldl"]
    for x11_cand in ("/usr/lib/x86_64-linux-gnu/libX11.so.6", "/usr/lib64/libX11.so.6"):
        if Path(x11_cand).exists():
            lib_flags.append(x11_cand)
            break

    # 1. Exact standalone visualize CLI binary compiled directly from csrc/ocean/drive/visualize.c
    cli_bin = bdir / "visualize_cli"
    res = subprocess.run(
        [
            "gcc",
            *common_flags,
            str(REPO_ROOT / "csrc" / "ocean" / "drive" / "visualize.c"),
            str(inih_dir / "ini.c"),
            "-o", str(cli_bin),
            *lib_flags,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"visualize.c standalone compile failed:\n{res.stderr}"

    # 2. Live harness linking real visualize.o with --wrap on rlReadScreenPixels/write/SetConfigFlags/InitWindow/IsWindowReady
    vis_obj = bdir / "visualize_wrapped.o"
    ini_obj = bdir / "ini.o"
    res = subprocess.run(
        [
            "gcc", "-c", *common_flags, "-Dmain=visualize_main",
            str(REPO_ROOT / "csrc" / "ocean" / "drive" / "visualize.c"),
            "-o", str(vis_obj),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"visualize_wrapped.o compile failed:\n{res.stderr}"
    res = subprocess.run(
        ["gcc", "-c", *common_flags, str(inih_dir / "ini.c"), "-o", str(ini_obj)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"ini.o compile failed:\n{res.stderr}"

    harness_c = bdir / "harness.c"
    harness_c.write_text(
        r"""
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct {
    int pipefd[2];
    pid_t pid;
} VideoRecorder;

extern bool OpenVideo(VideoRecorder *recorder, const char *output_filename, int width, int height);
extern void WriteFrame(VideoRecorder *recorder, int width, int height);
extern int eval_gif(const char *map_name, const char *policy_name, int show_grid, int obs_only, int lasers,
                    int show_human_logs, int frame_skip, const char *view_mode, const char *output_topdown,
                    const char *output_agent, int num_maps, int zoom_in);

extern ssize_t __real_write(int fd, const void *buf, size_t count);

static int g_return_null_pixels = 0;
static int g_target_write_fd = -1;
static size_t g_max_chunk = 0;
static int g_write_calls = 0;
static uint32_t g_seed = 1;
static int g_last_read_w = 0;
static int g_last_read_h = 0;

static unsigned int g_cfg_flags_seen = 0;
static int g_cfg_before_init = 0;
static int g_init_called = 0;
static int g_init_w = 0;
static int g_init_h = 0;

void __wrap_SetConfigFlags(unsigned int flags) {
    g_cfg_flags_seen = flags;
    if (!g_init_called) g_cfg_before_init = 1;
}

void __wrap_InitWindow(int width, int height, const char *title) {
    (void)title;
    g_init_called = 1;
    g_init_w = width;
    g_init_h = height;
}

bool __wrap_IsWindowReady(void) {
    return false;
}

unsigned char *__wrap_rlReadScreenPixels(int width, int height) {
    g_last_read_w = width;
    g_last_read_h = height;
    if (g_return_null_pixels) return NULL;
    size_t total = (size_t)width * (size_t)height * 4u;
    unsigned char *buf = (unsigned char *)malloc(total);
    if (!buf) return NULL;
    for (size_t i = 0; i < total; ++i) {
        buf[i] = (unsigned char)((i * 131u + g_seed * 17u) & 0xffu);
    }
    return buf;
}

ssize_t __wrap_write(int fd, const void *buf, size_t count) {
    if (fd == g_target_write_fd && g_max_chunk > 0) {
        g_write_calls++;
        size_t lim = count > g_max_chunk ? g_max_chunk : count;
        return __real_write(fd, buf, lim);
    }
    return __real_write(fd, buf, count);
}

int main(int argc, char **argv) {
    if (argc < 2) return 2;
    const char *mode = argv[1];

    if (strcmp(mode, "write_null") == 0) {
        int w = atoi(argv[2]), h = atoi(argv[3]);
        int pfd[2];
        if (pipe(pfd) != 0) return 3;
        VideoRecorder rec = {{pfd[0], pfd[1]}, -1};
        g_return_null_pixels = 1;
        g_target_write_fd = pfd[1];
        g_max_chunk = 17;
        WriteFrame(&rec, w, h);
        close(pfd[1]);
        char tmp[16];
        ssize_t got = read(pfd[0], tmp, sizeof(tmp));
        close(pfd[0]);
        printf("NULL_OK got=%zd calls=%d\n", got, g_write_calls);
        return (got == 0 && g_write_calls == 0) ? 0 : 4;
    }

    if (strcmp(mode, "write_short") == 0) {
        int w = atoi(argv[2]), h = atoi(argv[3]);
        size_t chunk = (size_t)atoi(argv[4]);
        g_seed = (uint32_t)atoi(argv[5]);
        size_t expected = (size_t)w * (size_t)h * 4u;
        int pfd[2];
        if (pipe(pfd) != 0) return 3;
        pid_t reader = fork();
        if (reader == 0) {
            close(pfd[1]);
            unsigned char *dst = (unsigned char *)malloc(expected + 16u);
            size_t got = 0;
            while (got < expected + 16u) {
                ssize_t n = read(pfd[0], dst + got, (expected + 16u) - got);
                if (n <= 0) break;
                got += (size_t)n;
            }
            close(pfd[0]);
            if (got != expected) { free(dst); _exit(10); }
            for (size_t i = 0; i < expected; ++i) {
                unsigned char want = (unsigned char)((i * 131u + g_seed * 17u) & 0xffu);
                if (dst[i] != want) { free(dst); _exit(11); }
            }
            free(dst);
            _exit(0);
        }
        close(pfd[0]);
        VideoRecorder rec = {{-1, pfd[1]}, -1};
        g_return_null_pixels = 0;
        g_target_write_fd = pfd[1];
        g_max_chunk = chunk;
        WriteFrame(&rec, w, h);
        close(pfd[1]);
        int status = 0;
        waitpid(reader, &status, 0);
        int ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
        printf("SHORT_OK expected=%zu calls=%d reader_ok=%d\n", expected, g_write_calls, ok);
        return (ok && g_write_calls >= 2) ? 0 : 5;
    }

    if (strcmp(mode, "open_missing_ffmpeg") == 0) {
        const char *canary_path = argv[2];
        int w = atoi(argv[3]), h = atoi(argv[4]);
        setenv("PATH", "", 1);
        VideoRecorder rec = {{-1, -1}, -1};
        bool ok = OpenVideo(&rec, "/dev/null", w, h);
        // Append one byte to canary; buggy child returning false instead of _exit(1) would write a 2nd byte!
        FILE *fp = fopen(canary_path, "a");
        if (fp) { fputc('P', fp); fclose(fp); }
        if (!ok) return 6;
        close(rec.pipefd[1]);
        int status = 0;
        waitpid(rec.pid, &status, 0);
        int exited = WIFEXITED(status) ? 1 : 0;
        int code = exited ? WEXITSTATUS(status) : -1;
        printf("OPEN_CHILD exited=%d code=%d\n", exited, code);
        return (exited == 1 && code == 1) ? 0 : 7;
    }

    if (strcmp(mode, "eval_flags_order") == 0) {
        const char *map_path = argv[2];
        const char *policy_path = argv[3];
        unsetenv("DRIVE_BINARIES_DATA_ROOT");
        int rc = eval_gif(map_path, policy_path, 0, 0, 0, 0, 1, "topdown", NULL, NULL, 1, 0);
        printf("FLAGS_ORDER rc=%d cfg_before_init=%d flags=0x%x init_w=%d init_h=%d\n",
               rc, g_cfg_before_init, g_cfg_flags_seen, g_init_w, g_init_h);
        // FLAG_WINDOW_HIDDEN (0x80) | FLAG_MSAA_4X_HINT (0x20)
        return (rc == -1 && g_cfg_before_init == 1 && ((g_cfg_flags_seen & 0xa0u) == 0xa0u) && g_init_w > 0 && g_init_h > 0) ? 0 : 8;
    }

    return 9;
}
""",
        encoding="utf-8",
    )

    harness_bin = bdir / "visualize_harness"
    res = subprocess.run(
        [
            "gcc", "-O2",
            str(harness_c),
            str(vis_obj),
            str(ini_obj),
            "-Wl,--wrap=rlReadScreenPixels",
            "-Wl,--wrap=write",
            "-Wl,--wrap=SetConfigFlags",
            "-Wl,--wrap=InitWindow",
            "-Wl,--wrap=IsWindowReady",
            "-o", str(harness_bin),
            *lib_flags,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"visualize_harness compile failed:\n{res.stderr}"
    return cli_bin, harness_bin


@pytest.fixture(scope="module")
def _calloc_fault_injector(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[subprocess.Popen[str], int, int]]:
    """Compile a real LD_PRELOAD calloc/free fault-injection .so and query exact sizeof(Drive)/sizeof(VecEnv)."""
    bdir = tmp_path_factory.mktemp("bug69_calloc")
    rl_dir = REPO_ROOT / "raylib-6.2_linux_amd64"

    # 1. Query exact sizeof(Drive) from real csrc/ocean/drive/drive.h
    sz_c = bdir / "query_sizes.c"
    sz_c.write_text(
        '#include <stdio.h>\n#include "drive.h"\n'
        'int main(void) { printf("%zu\\n", sizeof(Drive)); return 0; }\n',
        encoding="utf-8",
    )
    sz_bin = bdir / "query_sizes"
    res = subprocess.run(
        [
            "gcc", "-O0", "-ffunction-sections", "-fdata-sections", "-DPLATFORM_DESKTOP",
            f"-I{rl_dir / 'include'}",
            f"-I{REPO_ROOT / 'csrc' / 'ocean' / 'drive'}",
            str(sz_c), "-Wl,--gc-sections", "-o", str(sz_bin), "-lm",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"query_sizes compile failed:\n{res.stderr}"
    drive_sz = int(subprocess.check_output([str(sz_bin)], text=True).strip())
    assert drive_sz >= 128

    # VecEnv in csrc/ocean/env_binding.h is { Env** envs; int num_envs; } -> 16 bytes on x86_64
    vecenv_sz = 16

    # 2. Compile LD_PRELOAD interposer tracking Drive, VecEnv, and Env** allocations + frees
    interposer_c = bdir / "calloc_inject.c"
    interposer_c.write_text(
        r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void *(*real_calloc)(size_t, size_t) = NULL;
static void (*real_free)(void *) = NULL;
static char g_boot[8192];
static size_t g_boot_off = 0;
static __thread int t_in_resolve = 0;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_armed = 0;
static size_t g_drive_sz = 0;
static size_t g_vec_sz = 0;
static size_t g_num_envs = 0;
static int g_fail_at = -1;
static int g_drive_calls = 0;
static int g_drive_injected = 0;

#define MAX_TRACK 128
static void *g_drive_ptrs[MAX_TRACK];
static int g_drive_freed[MAX_TRACK];
static int g_drive_cnt = 0;
static void *g_vec_ptr = NULL;
static int g_vec_freed = 0;
static void *g_envs_arr_ptr = NULL;
static int g_envs_arr_freed = 0;

static void ensure_real(void) {
    if (!real_calloc) {
        t_in_resolve = 1;
        real_calloc = (void *(*)(size_t, size_t))dlsym(RTLD_NEXT, "calloc");
        real_free = (void (*)(void *))dlsym(RTLD_NEXT, "free");
        t_in_resolve = 0;
    }
}

void bbx_inject_arm(size_t drive_sz, size_t vec_sz, size_t num_envs, int fail_at) {
    ensure_real();
    pthread_mutex_lock(&g_mu);
    g_drive_sz = drive_sz;
    g_vec_sz = vec_sz;
    g_num_envs = num_envs;
    g_fail_at = fail_at;
    g_drive_calls = 0;
    g_drive_injected = 0;
    g_drive_cnt = 0;
    g_vec_ptr = NULL;
    g_vec_freed = 0;
    g_envs_arr_ptr = NULL;
    g_envs_arr_freed = 0;
    g_armed = 1;
    pthread_mutex_unlock(&g_mu);
}

void bbx_inject_disarm_and_report(
    int *out_calls, int *out_injected, int *out_drive_alloc, int *out_drive_freed,
    int *out_vec_freed, int *out_arr_freed
) {
    pthread_mutex_lock(&g_mu);
    g_armed = 0;
    *out_calls = g_drive_calls;
    *out_injected = g_drive_injected;
    *out_drive_alloc = g_drive_cnt;
    int df = 0;
    for (int i = 0; i < g_drive_cnt; ++i) df += g_drive_freed[i];
    *out_drive_freed = df;
    *out_vec_freed = (g_vec_ptr != NULL && g_vec_freed) ? 1 : 0;
    *out_arr_freed = (g_envs_arr_ptr != NULL && g_envs_arr_freed) ? 1 : 0;
    pthread_mutex_unlock(&g_mu);
}

void *calloc(size_t nmemb, size_t size) {
    if (t_in_resolve) {
        size_t n = nmemb * size;
        size_t off = (g_boot_off + 15u) & ~15u;
        if (off + n <= sizeof(g_boot)) {
            g_boot_off = off + n;
            memset(g_boot + off, 0, n);
            return g_boot + off;
        }
        return NULL;
    }
    ensure_real();
    int do_fail = 0;
    int kind = 0; // 1=Drive, 2=VecEnv, 3=envs_arr
    if (g_armed) {
        pthread_mutex_lock(&g_mu);
        if (g_armed) {
            if (nmemb == 1 && size == g_drive_sz) {
                int idx = g_drive_calls++;
                if (idx == g_fail_at) {
                    g_drive_injected = 1;
                    do_fail = 1;
                } else {
                    kind = 1;
                }
            } else if (nmemb == 1 && size == g_vec_sz && g_vec_ptr == NULL) {
                kind = 2;
            } else if (nmemb == g_num_envs && size == sizeof(void *) && g_envs_arr_ptr == NULL) {
                kind = 3;
            }
        }
        pthread_mutex_unlock(&g_mu);
    }
    if (do_fail) return NULL;
    void *p = real_calloc(nmemb, size);
    if (kind != 0 && p != NULL) {
        pthread_mutex_lock(&g_mu);
        if (kind == 1 && g_drive_cnt < MAX_TRACK) {
            g_drive_ptrs[g_drive_cnt] = p;
            g_drive_freed[g_drive_cnt] = 0;
            g_drive_cnt++;
        } else if (kind == 2) {
            g_vec_ptr = p;
        } else if (kind == 3) {
            g_envs_arr_ptr = p;
        }
        pthread_mutex_unlock(&g_mu);
    }
    return p;
}

void free(void *ptr) {
    if (!ptr) return;
    if ((char *)ptr >= g_boot && (char *)ptr < g_boot + sizeof(g_boot)) return;
    ensure_real();
    if (g_armed) {
        pthread_mutex_lock(&g_mu);
        if (ptr == g_vec_ptr) g_vec_freed = 1;
        else if (ptr == g_envs_arr_ptr) g_envs_arr_freed = 1;
        else {
            for (int i = 0; i < g_drive_cnt; ++i) {
                if (g_drive_ptrs[i] == ptr) {
                    g_drive_freed[i] = 1;
                    break;
                }
            }
        }
        pthread_mutex_unlock(&g_mu);
    }
    real_free(ptr);
}
""",
        encoding="utf-8",
    )
    so_path = bdir / "libcalloc_inject.so"
    res = subprocess.run(
        ["gcc", "-O2", "-shared", "-fPIC", str(interposer_c), "-o", str(so_path), "-ldl", "-lpthread"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"libcalloc_inject.so compile failed:\n{res.stderr}"

    worker_py = bdir / "calloc_worker.py"
    worker_py.write_text(
        """
import ctypes, json, sys
import numpy as np
from pufferlib.ocean.drive import binding
from pufferlib.ocean.drive.drive import Drive

lib = ctypes.CDLL(None)
lib.bbx_inject_arm.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int]
lib.bbx_inject_disarm_and_report.argtypes = [
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]

for line in sys.stdin:
    req = json.loads(line)
    env = Drive(
        num_maps=1, num_agents=req["num_moving"], split="validation",
        data_root=req["data_root"],
        control_mode="control_vehicles", init_mode="create_all_valid",
        episode_length=21, action_type="continuous", use_all_maps=True, num_workers=1,
    )
    try:
        env.reset()
        na = env.num_agents
        obs_dim = env.observations.shape[1]
        act_dim = env.actions.shape[1] if env.actions.ndim == 2 else 1
        num_envs = req["num_envs"]
        total = num_envs * na
        obs = np.zeros((total, obs_dim), dtype=np.float32)
        act = np.zeros((total, act_dim), dtype=np.float32) if env.actions.ndim == 2 else np.zeros((total,), dtype=np.int32)
        rew = np.zeros((total,), dtype=np.float32)
        term = np.zeros((total,), dtype=bool)
        trunc = np.zeros((total,), dtype=bool)
        z = [np.zeros((total,), dtype=np.float32) for _ in range(7)]

        lib.bbx_inject_arm(req["drive_sz"], req["vecenv_sz"], num_envs, req["fail_idx"])
        raised_mem_err = False
        try:
            binding.vec_clone_from_env(
                env.c_envs, obs, act, rew, term, trunc,
                z[0], z[1], z[2], z[3], z[4], z[5], z[6],
                num_envs, na,
            )
        except MemoryError:
            raised_mem_err = True

        c_calls, c_inj, c_alloc, c_freed, c_vec_f, c_arr_f = [ctypes.c_int(0) for _ in range(6)]
        lib.bbx_inject_disarm_and_report(
            ctypes.byref(c_calls), ctypes.byref(c_inj), ctypes.byref(c_alloc),
            ctypes.byref(c_freed), ctypes.byref(c_vec_f), ctypes.byref(c_arr_f),
        )
        env.step(np.zeros_like(env.actions))
        print(json.dumps({
            "raised": raised_mem_err,
            "drive_calls": c_calls.value,
            "injected": c_inj.value,
            "drive_alloc": c_alloc.value,
            "drive_freed": c_freed.value,
            "vec_freed": c_vec_f.value,
            "arr_freed": c_arr_f.value,
        }), flush=True)
    finally:
        env.close()
""",
        encoding="utf-8",
    )
    env_sub = dict(os.environ)
    env_sub["LD_PRELOAD"] = str(so_path)
    env_sub["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.Popen(
        [sys.executable, str(worker_py)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env_sub,
        text=True,
    )
    try:
        yield proc, drive_sz, vecenv_sz
    finally:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait()


@pytest.fixture(scope="module")
def _pthread_eagain_binaries(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[Path, Path, subprocess.Popen[str]]]:
    """Compile an LD_PRELOAD pthread_create EAGAIN interposer + C++20 ThreadJoinGuard harness."""
    bdir = tmp_path_factory.mktemp("bug77_pthread")

    # 1. LD_PRELOAD pthread_create EAGAIN injector
    interposer_c = bdir / "pthread_inject.c"
    interposer_c.write_text(
        r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>

static int (*real_pthread_create)(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *) = NULL;
static atomic_int g_armed = 0;
static atomic_int g_fail_at = -1;
static atomic_int g_calls = 0;
static atomic_int g_injected = 0;

void bbx_pt_arm(int fail_at) {
    if (!real_pthread_create) {
        real_pthread_create = dlsym(RTLD_NEXT, "pthread_create");
    }
    atomic_store(&g_calls, 0);
    atomic_store(&g_injected, 0);
    atomic_store(&g_fail_at, fail_at);
    atomic_store(&g_armed, 1);
}

int bbx_pt_injected_count(void) {
    atomic_store(&g_armed, 0);
    return atomic_load(&g_injected);
}

int pthread_create(pthread_t *thread, const pthread_attr_t *attr, void *(*start_routine)(void *), void *arg) {
    if (!real_pthread_create) {
        real_pthread_create = dlsym(RTLD_NEXT, "pthread_create");
    }
    if (atomic_load(&g_armed)) {
        int c = atomic_fetch_add(&g_calls, 1);
        int fail_at = atomic_load(&g_fail_at);
        if (fail_at >= 0 && c >= fail_at) {
            atomic_fetch_add(&g_injected, 1);
            return EAGAIN;
        }
    }
    return real_pthread_create(thread, attr, start_routine, arg);
}
""",
        encoding="utf-8",
    )
    so_path = bdir / "libpthread_inject.so"
    res = subprocess.run(
        ["gcc", "-O2", "-shared", "-fPIC", str(interposer_c), "-o", str(so_path), "-ldl", "-lpthread"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"libpthread_inject.so compile failed:\n{res.stderr}"

    # 2. C++20 harness compiling the exact non-POSIX ThreadJoinGuard bbx_parallel_for_workers snippet from pufferlib.cpp
    cpp_src = (REPO_ROOT / "csrc" / "extensions" / "pufferlib.cpp").read_text(encoding="utf-8")
    start_tok = "static void bbx_parallel_for_workers(int64_t n, int64_t num_workers, Fn&& fn) {\n    if (n <= 0) return;\n    const int64_t n_threads ="
    pos = cpp_src.find(start_tok)
    assert pos != -1, "Could not locate ThreadJoinGuard bbx_parallel_for_workers in pufferlib.cpp"
    # Walk backwards to include `template <typename Fn>`
    tmpl_pos = cpp_src.rfind("template <typename Fn>", 0, pos)
    assert tmpl_pos != -1
    # Find matching closing brace of bbx_parallel_for_workers
    brace_depth = 0
    end_pos = pos
    seen_open = False
    for idx in range(pos, len(cpp_src)):
        ch = cpp_src[idx]
        if ch == "{":
            brace_depth += 1
            seen_open = True
        elif ch == "}":
            brace_depth -= 1
            if seen_open and brace_depth == 0:
                end_pos = idx + 1
                break
    extracted_fn = cpp_src[tmpl_pos:end_pos]
    assert "ThreadJoinGuard" in extracted_fn

    harness_cpp = bdir / "thread_guard_harness.cpp"
    harness_cpp.write_text(
        f"""
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

{extracted_fn}

int main(int argc, char** argv) {{
    if (argc < 4) return 2;
    int64_t n = std::atoll(argv[1]);
    int64_t num_workers = std::atoll(argv[2]);
    int fail_at = std::atoi(argv[3]);

    auto arm_fn = reinterpret_cast<void(*)(int)>(dlsym(RTLD_DEFAULT, "bbx_pt_arm"));
    auto cnt_fn = reinterpret_cast<int(*)()>(dlsym(RTLD_DEFAULT, "bbx_pt_injected_count"));
    if (!arm_fn || !cnt_fn) return 3;

    std::atomic<int64_t> active_workers{{0}};
    std::atomic<int64_t> finished_items{{0}};
    bool caught_sys_err = false;
    int64_t active_after_unwind = -1;

    arm_fn(fail_at);
    try {{
        bbx_parallel_for_workers(n, num_workers, [&](int64_t idx, int64_t) {{
            (void)idx;
            active_workers.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::microseconds(200));
            finished_items.fetch_add(1, std::memory_order_relaxed);
            active_workers.fetch_sub(1, std::memory_order_relaxed);
        }});
    }} catch (const std::system_error&) {{
        caught_sys_err = true;
        active_after_unwind = active_workers.load(std::memory_order_seq_cst);
    }}
    int injected = cnt_fn();
    std::printf("GUARD caught=%d injected=%d active_after=%lld finished=%lld\\n",
                caught_sys_err ? 1 : 0, injected,
                static_cast<long long>(active_after_unwind),
                static_cast<long long>(finished_items.load()));
    // ThreadJoinGuard must join all started threads before catch runs (active_after == 0, no std::terminate!)
    return (caught_sys_err && injected >= 1 && active_after_unwind == 0) ? 0 : 4;
}}
""",
        encoding="utf-8",
    )
    guard_bin = bdir / "thread_guard_harness"
    res = subprocess.run(
        ["g++", "-O2", "-std=c++20", "-pthread", str(harness_cpp), "-o", str(guard_bin), "-ldl"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"thread_guard_harness compile failed:\n{res.stderr}"

    # 3. Persistent LD_PRELOAD worker that forks a fresh child per trial so g_bbx_cpp_pool resets via pthread_atfork
    #    without paying repeated multi-second PyTorch import overhead!
    pool_worker_py = bdir / "pool_eagain_worker.py"
    pool_worker_py.write_text(
        """
import ctypes, json, os, sys
import torch
import pufferlib._C  # noqa: F401

lib = ctypes.CDLL(None)
lib.bbx_pt_arm.argtypes = [ctypes.c_int]
lib.bbx_pt_injected_count.restype = ctypes.c_int

for line in sys.stdin:
    req = json.loads(line)
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(r_fd)
        try:
            g = torch.Generator().manual_seed(req["seed"])
            N, R, T = req["n_agents"], 2, 8
            sx = torch.randn((N, R, T), generator=g)
            sy = torch.randn((N, R, T), generator=g)
            rx = torch.randn((N, 1, T), generator=g)
            ry = torch.randn((N, 1, T), generator=g)
            rv = torch.ones((N, 1, T), dtype=torch.bool)
            ev = torch.arange(N, dtype=torch.int64)
            ref_ade, ref_min = torch.ops.pufferlib.wosac_displacement_error_mt_cpu(sx, sy, rx, ry, rv, ev, R, 1)
            lib.bbx_pt_arm(req["pool_fail_at"])
            got_ade, got_min = torch.ops.pufferlib.wosac_displacement_error_mt_cpu(
                sx, sy, rx, ry, rv, ev, R, req["num_workers"]
            )
            inj = lib.bbx_pt_injected_count()
            out = json.dumps({
                "injected": inj,
                "ade_eq": bool(torch.equal(got_ade, ref_ade)),
                "min_eq": bool(torch.equal(got_min, ref_min)),
            }).encode("utf-8")
            os.write(w_fd, out)
            os.close(w_fd)
            os._exit(0)
        except BaseException as exc:
            os.write(w_fd, json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode("utf-8"))
            os.close(w_fd)
            os._exit(1)
    os.close(w_fd)
    chunks = []
    while True:
        b = os.read(r_fd, 4096)
        if not b:
            break
        chunks.append(b)
    os.close(r_fd)
    _, status = os.waitpid(pid, 0)
    rc = os.waitstatus_to_exitcode(status)
    payload = json.loads(b"".join(chunks).decode("utf-8")) if chunks else {"error": f"child_rc={rc}"}
    payload["rc"] = rc
    print(json.dumps(payload), flush=True)
""",
        encoding="utf-8",
    )
    env_sub = dict(os.environ)
    env_sub["LD_PRELOAD"] = str(so_path)
    env_sub["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.Popen(
        [sys.executable, str(pool_worker_py)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env_sub,
        text=True,
    )
    try:
        yield so_path, guard_bin, proc
    finally:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
            proc.wait()


# ---------------------------------------------------------------------------
# 1. [BEHAVIOR_BENCHX-BUG-07] C visualizer child _exit(1), WriteFrame NULL/short-write,
#    HiDPI/MSAA flag ordering, --map-name without env var, and CLI non-zero exit code
# ---------------------------------------------------------------------------


@forall(
    trials=8,
    width=integers(4, 32),
    height=integers(4, 24),
    max_chunk=integers(1, 61),
    rng_seed=integers(1, 10_000),
    bad_view=text(alphabet="abcdefghij", min_size=1, max_size=8).filter(
        lambda s: s not in ("both", "topdown", "agent")
    ),
)
def test_prop_bug07_visualize_c_exit_writeframe_hidpi_and_cli_exit_code(
    _visualize_binaries: tuple[Path, Path],
    tmp_path: Path,
    width: int,
    height: int,
    max_chunk: int,
    rng_seed: int,
    bad_view: str,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-07] Live-verify compiled visualize.c OpenVideo _exit(1), WriteFrame NULL/short-write, MSAA flag order, --map-name, and exit codes."""
    seed = rng_seed
    cli_bin, harness_bin = _visualize_binaries

    # Ensure short-write test actually forces >= 2 write() calls
    total_bytes = width * height * 4
    eff_chunk = min(max_chunk, max(1, total_bytes // 3))

    # 1. WriteFrame with rlReadScreenPixels returning NULL must not crash and must write 0 bytes
    r_null = subprocess.run(
        [str(harness_bin), "write_null", str(width), str(height)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_null.returncode == 0, f"WriteFrame NULL failed: {r_null.stdout} {r_null.stderr}"

    # 2. WriteFrame with randomized short-write caps must write ALL size_t(w)*h*4 bytes bit-for-bit
    r_short = subprocess.run(
        [str(harness_bin), "write_short", str(width), str(height), str(eff_chunk), str(seed)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_short.returncode == 0, f"WriteFrame short-write failed: {r_short.stdout} {r_short.stderr}"

    # 3. OpenVideo with missing ffmpeg (PATH="") must call _exit(1) in child (canary written ONCE by parent only!)
    canary = tmp_path / f"canary_{seed}_{width}_{height}.txt"
    if canary.exists():
        canary.unlink()
    r_open = subprocess.run(
        [str(harness_bin), "open_missing_ffmpeg", str(canary), str(width), str(height)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_open.returncode == 0, f"OpenVideo missing-ffmpeg child did not _exit(1): {r_open.stdout} {r_open.stderr}"
    assert canary.read_text(encoding="utf-8") == "P", "Forked child returned from OpenVideo instead of calling _exit(1)!"

    # 4. eval_gif honors --map-name without DRIVE_BINARIES_DATA_ROOT, sets FLAG_WINDOW_HIDDEN|FLAG_MSAA_4X_HINT before InitWindow
    map_bin = tmp_path / f"vis_map_{seed}.bin"
    save_map_binary(_make_simple_map_dict(seed, num_moving=2, traj_len=21), str(map_bin), unique_map_id=seed, trajectory_length=21)
    dummy_policy = tmp_path / f"vis_policy_{seed}.bin"
    dummy_policy.write_bytes(b"\x00" * 16)
    r_flags = subprocess.run(
        [str(harness_bin), "eval_flags_order", str(map_bin), str(dummy_policy)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_flags.returncode == 0, f"eval_gif flag order / --map-name check failed: {r_flags.stdout} {r_flags.stderr}"

    # 5. Standalone CLI binary: invalid --view, missing env var, and explicit --map-name without env var return non-zero
    env_clean = {k: v for k, v in os.environ.items() if k != "DRIVE_BINARIES_DATA_ROOT"}
    r_bad_view = subprocess.run(
        [str(cli_bin), "--view", bad_view],
        cwd=str(REPO_ROOT),
        env=env_clean,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_bad_view.returncode != 0

    r_no_env = subprocess.run(
        [str(cli_bin), "--view", "topdown"],
        cwd=str(REPO_ROOT),
        env=env_clean,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_no_env.returncode != 0
    assert "DRIVE_BINARIES_DATA_ROOT" in r_no_env.stderr

    missing_map = tmp_path / f"nonexistent_{seed}.bin"
    r_explicit_map = subprocess.run(
        [str(cli_bin), "--map-name", str(missing_map), "--policy-name", str(dummy_policy)],
        cwd=str(REPO_ROOT),
        env=env_clean,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_explicit_map.returncode != 0
    assert "DRIVE_BINARIES_DATA_ROOT" not in r_explicit_map.stderr


# ---------------------------------------------------------------------------
# 2. [BEHAVIOR_BENCHX-BUG-08] compute_puff_advantage_cuda empty grid guard
# ---------------------------------------------------------------------------


@forall(
    trials=16,
    mode=sampled_from(("empty_steps", "empty_horizon", "both_empty", "non_empty")),
    n_raw=integers(1, 96),
    h_raw=integers(1, 48),
    gamma=floats(0.5, 0.999, allow_neg_zero=False),
    lam=floats(0.1, 0.99, allow_neg_zero=False),
    rho_clip=floats(0.5, 4.0, allow_neg_zero=False),
    c_clip=floats(0.5, 4.0, allow_neg_zero=False),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug08_compute_puff_advantage_cuda_empty_and_parity(
    mode: str,
    n_raw: int,
    h_raw: int,
    gamma: float,
    lam: float,
    rho_clip: float,
    c_clip: float,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-08] compute_puff_advantage on CUDA handles num_steps==0 or horizon==0 cleanly and matches CPU otherwise."""
    seed = rng_seed
    num_steps = 0 if mode in ("empty_steps", "both_empty") else n_raw
    horizon = 0 if mode in ("empty_horizon", "both_empty") else h_raw

    g = torch.Generator().manual_seed(seed)
    values = torch.randn((num_steps, horizon + 1), generator=g, dtype=torch.float32)
    rewards = torch.randn((num_steps, horizon + 1), generator=g, dtype=torch.float32)
    terminations = (torch.rand((num_steps, horizon + 1), generator=g) > 0.85).to(torch.float32)
    truncations = (torch.rand((num_steps, horizon), generator=g) > 0.9).to(torch.float32)
    importance = torch.rand((num_steps, horizon), generator=g, dtype=torch.float32) * 3.0
    adv_gpu = torch.full((num_steps, horizon), 123.456, dtype=torch.float32, device="cuda")

    torch.ops.pufferlib.compute_puff_advantage(
        values.cuda(),
        rewards.cuda(),
        terminations.cuda(),
        truncations.cuda(),
        importance.cuda(),
        adv_gpu,
        gamma,
        lam,
        rho_clip,
        c_clip,
    )
    torch.cuda.synchronize()

    if num_steps == 0 or horizon == 0:
        assert adv_gpu.shape == (num_steps, horizon)
        # Confirm CUDA context remains clean with a follow-up op
        assert float(torch.ones((4,), device="cuda").sum().item()) == 4.0
    else:
        adv_cpu = torch.zeros((num_steps, horizon), dtype=torch.float32)
        torch.ops.pufferlib.compute_puff_advantage(
            values, rewards, terminations, truncations, importance, adv_cpu, gamma, lam, rho_clip, c_clip
        )
        assert torch.allclose(adv_gpu.cpu(), adv_cpu, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. [BEHAVIOR_BENCHX-BUG-22] SMART CUDA n_dst==0 guards and win_len==0 kv_t_caches write
# ---------------------------------------------------------------------------


@forall(
    trials=12,
    hidden=sampled_from((32, 64)),
    num_layers=integers(1, 2),
    n_agents=integers(1, 16),
    t_cap=integers(2, 7),
    q_rel=integers(0, 6),
    n_src=integers(0, 8),
    return_kv=booleans(),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug22_smart_cuda_empty_dst_and_winlen0_kv_cache_write(
    hidden: int,
    num_layers: int,
    n_agents: int,
    t_cap: int,
    q_rel: int,
    n_src: int,
    return_kv: bool,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-22] SMART CUDA ops handle n_dst==0/empty edges safely, and smart_decoder_step_eval writes exact KV into NaN-initialized kv_t_caches when win_len==0."""
    seed = rng_seed
    num_heads, head_dim = 4, 8
    hd = num_heads * head_dim
    hd2 = 2 * hd
    scale = head_dim**-0.5
    q = q_rel % t_cap

    all_w, t_layers = _make_decoder_weights(num_layers, hidden, num_heads, head_dim, seed=seed)

    # Part A: Empty n_dst == 0 and empty edge_index checks across all 4 ops
    empty_ei = torch.empty((2, 0), dtype=torch.int64, device="cuda")
    dp0, ss0, perm0 = torch.ops.pufferlib.build_csr_cuda(empty_ei, 0)
    assert dp0.shape == (1,) and int(dp0[0].item()) == 0 and ss0.numel() == 0 and perm0.numel() == 0
    dp_n, ss_n, perm_n = torch.ops.pufferlib.build_csr_cuda(empty_ei, n_agents)
    assert dp_n.shape == (n_agents + 1,) and torch.all(dp_n == 0) and ss_n.numel() == 0 and perm_n.numel() == 0

    w_one = all_w[:27]
    x_empty = torch.empty((0, hidden), dtype=torch.float32, device="cuda")
    x_src = torch.randn((n_src, hidden), dtype=torch.float32, device="cuda")
    out_l, kv_l = torch.ops.pufferlib.smart_attn_layer_eval(
        x_empty, x_src, None, torch.empty((0, hidden), device="cuda"),
        torch.zeros((1,), dtype=torch.int32, device="cuda"),
        torch.empty((0,), dtype=torch.int32, device="cuda"),
        w_one, num_heads, head_dim, scale, False, True, return_kv,
    )
    assert out_l.shape == (0, hidden)
    if return_kv and n_src > 0:
        assert kv_l.shape == (n_src, hd2) and torch.isfinite(kv_l).all()

    empty_kvt = [torch.empty((0, t_cap, hd2), device="cuda") for _ in range(num_layers)]
    pt2a_kv = [torch.randn((max(1, n_src), hd2), device="cuda") for _ in range(num_layers)]
    e0_r = torch.empty((0, hidden), device="cuda")
    e0_dp = torch.zeros((1,), dtype=torch.int32, device="cuda")
    e0_ss = torch.empty((0,), dtype=torch.int32, device="cuda")
    out_step_empty = torch.ops.pufferlib.smart_decoder_step_eval(
        x_empty, empty_kvt, pt2a_kv, 0, 0, True,
        e0_r, e0_dp, e0_ss, e0_r, e0_dp, e0_ss, e0_r, e0_dp, e0_ss,
        all_w, num_layers, num_heads, head_dim, scale,
    )
    assert out_step_empty.shape == (0, hidden)

    for fa_shape in ((0, 2, hidden), (n_agents, 0, hidden)):
        out_full_empty = torch.ops.pufferlib.smart_decoder_full_eval(
            torch.empty(fa_shape, device="cuda"), pt2a_kv, [],
            e0_r, e0_dp, e0_ss, e0_r, e0_dp, e0_ss, e0_r, e0_dp, e0_ss,
            all_w, num_layers, num_heads, head_dim, scale,
        )
        assert out_full_empty.shape == fa_shape

    # Part B: win_len == 0 (r_start == q) with write_cache=True and NaN-initialized kv_t_caches
    g = torch.Generator(device="cuda").manual_seed(seed + 101)
    h_q = torch.randn((n_agents, hidden), generator=g, device="cuda")
    kv_t_caches = [torch.full((n_agents, t_cap, hd2), float("nan"), device="cuda") for _ in range(num_layers)]
    dp_zero = torch.zeros((n_agents + 1,), dtype=torch.int32, device="cuda")

    out_step = torch.ops.pufferlib.smart_decoder_step_eval(
        h_q, kv_t_caches, pt2a_kv, q, q, True,
        e0_r, dp_zero, e0_ss, e0_r, dp_zero, e0_ss, e0_r, dp_zero, e0_ss,
        all_w, num_layers, num_heads, head_dim, scale,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out_step).all()

    # Layer 0's written KV at slot q must be exact LayerNorm(h_q) @ w_kv^T + b_kv (ZERO NaNs!), other slots stay NaN
    with torch.no_grad():
        h_ln0 = t_layers[0].attn_prenorm_x_dst(h_q)
        expected_kv0 = torch.nn.functional.linear(h_ln0, all_w[8], all_w[9])
    assert torch.isfinite(kv_t_caches[0][:, q, :]).all()
    assert torch.allclose(kv_t_caches[0][:, q, :], expected_kv0, atol=2e-5, rtol=1e-4)
    for lay in range(num_layers):
        assert torch.isfinite(kv_t_caches[lay][:, q, :]).all()
        for t_other in range(t_cap):
            if t_other != q:
                assert torch.isnan(kv_t_caches[lay][:, t_other, :]).all()

    # Subsequent autoregressive step attending to slot q (win_len=1, r_start=q, q_next=q+1) must stay finite!
    if q + 1 < t_cap:
        dp_t1 = torch.arange(n_agents + 1, dtype=torch.int32, device="cuda")
        ss_t1 = torch.arange(n_agents, dtype=torch.int32, device="cuda")
        r_t1 = torch.randn((n_agents, hidden), generator=g, device="cuda")
        out_next = torch.ops.pufferlib.smart_decoder_step_eval(
            out_step, kv_t_caches, pt2a_kv, q, q + 1, True,
            r_t1, dp_t1, ss_t1, e0_r, dp_zero, e0_ss, e0_r, dp_zero, e0_ss,
            all_w, num_layers, num_heads, head_dim, scale,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out_next).all()
        for lay in range(num_layers):
            assert torch.isfinite(kv_t_caches[lay][:, q + 1, :]).all()


# ---------------------------------------------------------------------------
# 4. [BEHAVIOR_BENCHX-BUG-69] vec_clone_from_env partial calloc failure cleanup
# ---------------------------------------------------------------------------


@forall(
    trials=8,
    num_envs=integers(2, 7),
    fail_rel=integers(1, 6),
    num_moving=integers(2, 4),
    rng_seed=integers(1, 10_000),
)
def test_prop_bug69_vec_clone_from_env_partial_calloc_failure_no_leak(
    _calloc_fault_injector: tuple[subprocess.Popen[str], int, int],
    tmp_path: Path,
    num_envs: int,
    fail_rel: int,
    num_moving: int,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-69] Partial calloc(1, sizeof(Drive)) failure at i > 0 inside vec_clone_from_env frees all envs[0..i-1], vec->envs, and vec before raising MemoryError."""
    seed = rng_seed
    proc, drive_sz, vecenv_sz = _calloc_fault_injector
    fail_idx = 1 + ((fail_rel - 1) % (num_envs - 1))  # strictly in [1, num_envs - 1]

    split_dir = tmp_path / f"b69_{seed}_{num_envs}_{fail_idx}" / "validation"
    split_dir.mkdir(parents=True, exist_ok=True)
    save_map_binary(
        _make_simple_map_dict(seed, num_moving=num_moving, traj_len=21),
        str(split_dir / "map_000000.bin"),
        unique_map_id=0,
        trajectory_length=21,
    )

    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(
        json.dumps(
            {
                "data_root": str(split_dir.parent),
                "num_moving": num_moving,
                "num_envs": num_envs,
                "drive_sz": drive_sz,
                "vecenv_sz": vecenv_sz,
                "fail_idx": fail_idx,
            }
        )
        + "\n"
    )
    proc.stdin.flush()
    line = proc.stdout.readline()
    assert line, f"BUG-69 worker exited unexpectedly: {proc.stderr.read() if proc.stderr else ''}"
    payload = json.loads(line)
    assert payload["raised"] is True
    assert payload["injected"] == 1
    assert payload["drive_calls"] == fail_idx + 1
    assert payload["drive_alloc"] == fail_idx
    assert payload["drive_freed"] == fail_idx, f"Leaked Drive structs: {payload}"
    assert payload["vec_freed"] == 1, f"Leaked VecEnv: {payload}"
    assert payload["arr_freed"] == 1, f"Leaked vec->envs: {payload}"


# ---------------------------------------------------------------------------
# 5. [BEHAVIOR_BENCHX-BUG-77] bbx_parallel_for_workers pthread_create EAGAIN safety
# ---------------------------------------------------------------------------


@forall(
    trials=8,
    num_workers=integers(3, 8),
    fail_rel=integers(0, 6),
    n_items=integers(12, 40),
    rng_seed=integers(1, 10_000),
)
def test_prop_bug77_bbx_parallel_for_workers_pthread_eagain_safety(
    _pthread_eagain_binaries: tuple[Path, Path, subprocess.Popen[str]],
    num_workers: int,
    fail_rel: int,
    n_items: int,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-77] Under OS pthread_create EAGAIN injection mid-spawn, both the ThreadJoinGuard fallback and live _C bbx_cpp_pool_dispatch unwind/recover without std::terminate()."""
    seed = rng_seed
    so_path, guard_bin, pool_proc = _pthread_eagain_binaries
    env_sub = dict(os.environ)
    env_sub["LD_PRELOAD"] = str(so_path)

    # 1. Non-POSIX ThreadJoinGuard bbx_parallel_for_workers extracted directly from pufferlib.cpp:
    #    fail after 1..(num_workers-2) threads have ALREADY started -> ThreadJoinGuard MUST join all started threads!
    guard_fail_at = 1 + (fail_rel % max(1, num_workers - 2))
    r_guard = subprocess.run(
        [str(guard_bin), str(n_items), str(num_workers), str(guard_fail_at)],
        env=env_sub,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_guard.returncode == 0, f"ThreadJoinGuard failed/terminated ({r_guard.returncode}): {r_guard.stdout} {r_guard.stderr}"

    # 2. Live compiled _C.so POSIX pool (bbx_cpp_pool_dispatch) under pthread_create EAGAIN at call k in [0, num_workers-2].
    #    wosac_displacement_error_mt_cpu uses min_grain=32 in bbx_parallel_for_chunks, so ensure N >= 32 * num_workers!
    pool_fail_at = fail_rel % (num_workers - 1)
    n_pool_agents = 32 * num_workers + n_items
    assert pool_proc.stdin is not None and pool_proc.stdout is not None
    pool_proc.stdin.write(
        json.dumps(
            {
                "seed": seed,
                "n_agents": n_pool_agents,
                "num_workers": num_workers,
                "pool_fail_at": pool_fail_at,
            }
        )
        + "\n"
    )
    pool_proc.stdin.flush()
    line = pool_proc.stdout.readline()
    assert line, f"BUG-77 worker exited unexpectedly: {pool_proc.stderr.read() if pool_proc.stderr else ''}"
    payload = json.loads(line)
    assert payload.get("rc") == 0, f"_C pool EAGAIN child failed: {payload}"
    assert payload["injected"] >= 1
    assert payload["ade_eq"] and payload["min_eq"]


# ---------------------------------------------------------------------------
# 6. [BEHAVIOR_BENCHX-BUG-83] fourier_embed_eval_cuda device/D/F/H/dim/shape validation
# ---------------------------------------------------------------------------


@forall(
    trials=20,
    d_dim=integers(1, 4),
    f_dim=sampled_from((4, 8, 64)),
    h_dim=sampled_from((16, 32, 64)),
    n_rows=integers(0, 12),
    violation=sampled_from((
        "cpu_tensor",
        "zero_D",
        "zero_F",
        "zero_H",
        "bad_c_in_dim",
        "bad_freq_dim",
        "bad_out_w_dim",
        "bad_w0_dim",
        "bad_w0_stride_short",
        "bad_w1_shape",
        "bad_b0_numel",
        "bad_ln_w_numel",
        "bad_ln_b_numel",
        "bad_b1_sum_numel",
        "bad_out_ln_w_numel",
        "bad_out_ln_b_numel",
        "bad_out_b_numel",
        "bad_out_w_cols",
    )),
    cpu_slot=integers(0, 11),
)
def test_prop_bug83_fourier_embed_eval_cuda_device_dim_shape_checks(
    d_dim: int,
    f_dim: int,
    h_dim: int,
    n_rows: int,
    violation: str,
    cpu_slot: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-83] fourier_embed_eval_cuda validates CUDA device on all 12 tensors, D/F/H>0, and exact dims/shapes/numels before launch."""
    feat_dim = 2 * f_dim + 1
    tensors = [
        torch.randn((n_rows, d_dim), device="cuda"),              # 0: c_in
        torch.randn((d_dim, f_dim), device="cuda"),               # 1: freq_2pi
        torch.randn((d_dim, feat_dim, h_dim), device="cuda"),     # 2: w0
        torch.randn((d_dim, h_dim), device="cuda"),               # 3: b0
        torch.ones((d_dim, h_dim), device="cuda"),                # 4: ln_w
        torch.zeros((d_dim, h_dim), device="cuda"),               # 5: ln_b
        torch.randn((d_dim, h_dim, h_dim), device="cuda"),        # 6: w1
        torch.zeros((h_dim,), device="cuda"),                     # 7: b1_sum
        torch.ones((h_dim,), device="cuda"),                      # 8: out_ln_w
        torch.zeros((h_dim,), device="cuda"),                     # 9: out_ln_b
        torch.randn((h_dim, h_dim), device="cuda"),               # 10: out_w
        torch.zeros((h_dim,), device="cuda"),                     # 11: out_b
    ]

    if violation == "cpu_tensor":
        tensors[cpu_slot] = tensors[cpu_slot].cpu()
    elif violation == "zero_D":
        tensors[0] = torch.empty((n_rows, 0), device="cuda")
        tensors[1] = torch.empty((0, f_dim), device="cuda")
        tensors[2] = torch.empty((0, feat_dim, h_dim), device="cuda")
        tensors[3] = torch.empty((0, h_dim), device="cuda")
        tensors[4] = torch.empty((0, h_dim), device="cuda")
        tensors[5] = torch.empty((0, h_dim), device="cuda")
        tensors[6] = torch.empty((0, h_dim, h_dim), device="cuda")
    elif violation == "zero_F":
        tensors[1] = torch.empty((d_dim, 0), device="cuda")
    elif violation == "zero_H":
        tensors[10] = torch.empty((0, 0), device="cuda")
    elif violation == "bad_c_in_dim":
        tensors[0] = tensors[0].unsqueeze(-1)
    elif violation == "bad_freq_dim":
        tensors[1] = tensors[1].unsqueeze(0)
    elif violation == "bad_out_w_dim":
        tensors[10] = tensors[10].reshape(-1)
    elif violation == "bad_w0_dim":
        tensors[2] = tensors[2].reshape(d_dim, -1)
    elif violation == "bad_w0_stride_short":
        tensors[2] = torch.randn((d_dim, feat_dim - 1, h_dim), device="cuda")
    elif violation == "bad_w1_shape":
        tensors[6] = torch.randn((d_dim, h_dim, h_dim + 1), device="cuda")
    elif violation == "bad_b0_numel":
        tensors[3] = torch.randn((d_dim * h_dim + 1,), device="cuda")
    elif violation == "bad_ln_w_numel":
        tensors[4] = torch.ones((d_dim * h_dim - 1,), device="cuda")
    elif violation == "bad_ln_b_numel":
        tensors[5] = torch.zeros((d_dim * h_dim + 2,), device="cuda")
    elif violation == "bad_b1_sum_numel":
        tensors[7] = torch.zeros((h_dim + 1,), device="cuda")
    elif violation == "bad_out_ln_w_numel":
        tensors[8] = torch.ones((h_dim - 1,), device="cuda")
    elif violation == "bad_out_ln_b_numel":
        tensors[9] = torch.zeros((h_dim + 3,), device="cuda")
    elif violation == "bad_out_b_numel":
        tensors[11] = torch.zeros((h_dim + 1,), device="cuda")
    elif violation == "bad_out_w_cols":
        tensors[10] = torch.randn((h_dim, h_dim + 1), device="cuda")

    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.fourier_embed_eval_cuda(
            tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5],
            1e-5, tensors[6], tensors[7], tensors[8], tensors[9], 1e-5, tensors[10], tensors[11],
        )
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 7. [BEHAVIOR_BENCHX-BUG-86] smart_decoder_step_eval r_start >= 0 & T_cap bounds
# ---------------------------------------------------------------------------


@forall(
    trials=16,
    n_agents=integers(1, 8),
    t_cap=integers(1, 10),
    num_layers=integers(1, 2),
    case=sampled_from((
        "neg_r_start",
        "q_lt_r_start",
        "q_gt_tcap_read",
        "q_gt_tcap_write",
        "q_eq_tcap_write",
        "layer1_tcap_oob",
        "valid_q_eq_tcap_readonly",
    )),
    delta=integers(1, 5),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug86_smart_decoder_step_eval_rstart_and_tcap_bounds(
    n_agents: int,
    t_cap: int,
    num_layers: int,
    case: str,
    delta: int,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-86] smart_decoder_step_eval enforces r_start >= 0, q >= r_start, q <= T_cap, and q < T_cap when write_cache=True."""
    seed = rng_seed
    hidden, num_heads, head_dim = 64, 4, 8
    hd2 = 2 * num_heads * head_dim
    scale = head_dim**-0.5

    all_w, _ = _make_decoder_weights(num_layers, hidden, num_heads, head_dim, seed=seed)
    h_q = torch.randn((n_agents, hidden), device="cuda")
    kv_t = [torch.randn((n_agents, t_cap, hd2), device="cuda") for _ in range(num_layers)]
    pt2a_kv = [torch.randn((4, hd2), device="cuda") for _ in range(num_layers)]
    e0_r = torch.empty((0, hidden), device="cuda")
    e0_dp = torch.zeros((n_agents + 1,), dtype=torch.int32, device="cuda")
    e0_ss = torch.empty((0,), dtype=torch.int32, device="cuda")

    if case == "neg_r_start":
        r_start, q, write_cache = -delta, 0, False
        expect_error = True
    elif case == "q_lt_r_start":
        r_start = min(t_cap, max(1, delta))
        q, write_cache = r_start - 1, False
        expect_error = True
    elif case == "q_gt_tcap_read":
        r_start, q, write_cache = 0, t_cap + delta, False
        expect_error = True
    elif case == "q_gt_tcap_write":
        r_start, q, write_cache = 0, t_cap + delta, True
        expect_error = True
    elif case == "q_eq_tcap_write":
        r_start, q, write_cache = 0, t_cap, True
        expect_error = True
    elif case == "layer1_tcap_oob":
        assume(num_layers >= 2)
        kv_t[0] = torch.randn((n_agents, t_cap + 2, hd2), device="cuda")
        kv_t[1] = torch.randn((n_agents, t_cap, hd2), device="cuda")
        r_start, q, write_cache = 0, t_cap, True
        expect_error = True
    else:  # valid_q_eq_tcap_readonly
        r_start, q, write_cache = max(0, t_cap - 1), t_cap, False
        expect_error = False

    if expect_error:
        with pytest.raises(RuntimeError):
            torch.ops.pufferlib.smart_decoder_step_eval(
                h_q, kv_t, pt2a_kv, r_start, q, write_cache,
                e0_r, e0_dp, e0_ss, e0_r, e0_dp, e0_ss, e0_r, e0_dp, e0_ss,
                all_w, num_layers, num_heads, head_dim, scale,
            )
    else:
        out = torch.ops.pufferlib.smart_decoder_step_eval(
            h_q, kv_t, pt2a_kv, r_start, q, write_cache,
            e0_r, e0_dp, e0_ss, e0_r, e0_dp, e0_ss, e0_r, e0_dp, e0_ss,
            all_w, num_layers, num_heads, head_dim, scale,
        )
        assert out.shape == (n_agents, hidden) and torch.isfinite(out).all()
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 8. [BEHAVIOR_BENCHX-BUG-95] fourier_feat_2d_kernel strided padding zero-fill
# ---------------------------------------------------------------------------


@forall(
    trials=14,
    d_dim=integers(1, 4),
    f_dim=sampled_from((4, 8, 16, 32)),
    h_dim=sampled_from((16, 32, 48, 64, 128)),
    pad_cols=integers(33, 96),
    n_rows=integers(1, 65),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug95_fourier_feat_2d_strided_padding_zero_fill(
    d_dim: int,
    f_dim: int,
    h_dim: int,
    pad_cols: int,
    n_rows: int,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-95] fourier_feat_2d_kernel zeroes all padding columns past 2*F+1+blockDim.x via strided loop even over dirty NaN/poisoned GPU workspace."""
    seed = rng_seed
    torch.manual_seed(seed)
    fe = FourierEmbedding(input_dim=d_dim, hidden_dim=h_dim, num_freq_bands=f_dim).cuda().eval()
    c_in = torch.randn((n_rows, d_dim), device="cuda")

    raw_args = list(fe.pack_eval_cuda_args())
    feat_dim = 2 * f_dim + 1
    w0_unpadded = raw_args[1][:, :feat_dim, :].contiguous()
    feat_stride = feat_dim + pad_cols

    # Poison trailing weights past 2*F+1 with large non-zero values so any non-zero padding destroys GEMM1
    w0_padded = torch.full((d_dim, feat_stride, h_dim), 1e4, dtype=torch.float32, device="cuda")
    w0_padded[:, :feat_dim, :].copy_(w0_unpadded)

    # Dirty caching-allocator VRAM with NaN/huge values right before launching fourier_embed_eval_cuda
    dirty = torch.full((d_dim * n_rows * feat_stride * 4 + 4096,), float("nan"), device="cuda")
    del dirty

    args_unpadded = list(raw_args)
    args_unpadded[1] = w0_unpadded
    args_padded = list(raw_args)
    args_padded[1] = w0_padded

    out_ref = torch.ops.pufferlib.fourier_embed_eval_cuda(c_in, *args_unpadded)
    out_pad = torch.ops.pufferlib.fourier_embed_eval_cuda(c_in, *args_padded)
    torch.cuda.synchronize()

    assert torch.isfinite(out_pad).all(), "Uninitialized padding cols leaked NaNs into GEMM1!"
    assert torch.allclose(out_pad, out_ref, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 9. [BEHAVIOR_BENCHX-BUG-100] PufferPrediction CUDA FDE same-device indexing
# ---------------------------------------------------------------------------


@forall(
    trials=12,
    n_agents=integers(1, 32),
    t_steps=integers(2, 24),
    n_batches=integers(1, 3),
    max_k=integers(2, 5),
    all_invalid_first=booleans(),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug100_puffer_prediction_cuda_fde_same_device_indexing(
    n_agents: int,
    t_steps: int,
    n_batches: int,
    max_k: int,
    all_invalid_first: bool,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-100] PufferPrediction.compute_trajectory_metrics indexes CUDA disps with same-device torch.arange and matches FP64 CPU reference."""
    seed = rng_seed
    from pufferlib.prediction.puffer_prediction import PufferPrediction

    rng = np.random.default_rng(seed)
    ks = (1, max_k) if max_k > 1 else (1,)

    # Pre-generate per-batch CUDA trajectories and exact independent CPU FP64 ground truth
    batches = []
    ref_ade_sums = {k: 0.0 for k in ks}
    ref_fde_sums = {k: 0.0 for k in ks}
    ref_total_agents = 0

    for _ in range(n_batches):
        gt_np = rng.normal(0.0, 10.0, size=(n_agents, t_steps, 2)).astype(np.float32)
        valid_np = rng.random(size=(n_agents, t_steps)) > 0.25
        if all_invalid_first and n_agents > 1:
            valid_np[0, :] = False
        # Ensure at least one valid timestep in last agent if any exist
        if not valid_np.any():
            valid_np[-1, t_steps // 2] = True
        preds_np = [rng.normal(0.0, 10.0, size=(n_agents, t_steps, 2)).astype(np.float32) for _ in range(max_k)]
        batches.append((gt_np, valid_np, preds_np))

        has_valid = valid_np.any(axis=1)
        for a in range(n_agents):
            if not has_valid[a]:
                continue
            valid_ts = np.flatnonzero(valid_np[a])
            last_t = int(valid_ts[-1])
            ades = []
            fdes = []
            for s in range(max_k):
                d = np.linalg.norm(preds_np[s][a].astype(np.float64) - gt_np[a].astype(np.float64), axis=-1)
                ades.append(float(d[valid_ts].mean()))
                fdes.append(float(d[last_t]))
            for k in ks:
                ref_ade_sums[k] += min(ades[:k])
                ref_fde_sums[k] += min(fdes[:k])
            ref_total_agents += 1

    class _DummyEvalModel:
        def __init__(self) -> None:
            self._call_idx = 0

        def eval(self) -> None:
            pass

        def inference(self, batch: dict, greedy: bool = False) -> dict:
            _ = greedy
            idx = self._call_idx
            self._call_idx += 1
            return {
                "pred_traj": batch["preds"][idx % max_k],
                "gt": batch["gt"],
                "valid_mask": batch["valid"],
            }

    class _DummyAccel:
        def autocast(self):
            from contextlib import nullcontext

            return nullcontext()

    dummy_model = _DummyEvalModel()
    trainer = SimpleNamespace(
        device=torch.device("cuda"),
        accelerator=_DummyAccel(),
        _get_eval_model=lambda: dummy_model,
        _move_batch_to_device=lambda b: b,
    )

    cuda_loader = [
        {
            "gt": torch.from_numpy(gt_np).cuda(),
            "valid": torch.from_numpy(valid_np).cuda(),
            "preds": [torch.from_numpy(p).cuda() for p in preds_np],
        }
        for gt_np, valid_np, preds_np in batches
    ]

    got = PufferPrediction.compute_trajectory_metrics(trainer, cuda_loader, ks=ks)
    torch.cuda.synchronize()

    n_denom = max(ref_total_agents, 1)
    for k in ks:
        assert math.isclose(got[f"minADE_{k}"], ref_ade_sums[k] / n_denom, rel_tol=1e-4, abs_tol=1e-4)
        assert math.isclose(got[f"minFDE_{k}"], ref_fde_sums[k] / n_denom, rel_tol=1e-4, abs_tol=1e-4)


# ---------------------------------------------------------------------------
# 10. [BEHAVIOR_BENCHX-BUG-114] CMakeLists.txt real CMake execution for macOS @loader_path RPATH
# ---------------------------------------------------------------------------


@forall(
    trials=8,
    target_os=sampled_from(("Darwin", "Linux")),
    build_tag=text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=3, max_size=10),
    build_type=sampled_from(("Release", "RelWithDebInfo")),
)
def test_prop_bug114_cmake_macos_loader_path_and_linux_origin_rpath(
    tmp_path: Path,
    target_os: str,
    build_tag: str,
    build_type: str,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-114] Execute real CMake directly against CMakeLists.txt for Darwin (APPLE) and Linux, plus readelf on installed _C.so."""
    venv_cmake = REPO_ROOT / ".venv" / "bin" / "cmake"
    cmake_exe = str(venv_cmake) if venv_cmake.exists() else (shutil.which("cmake") or "cmake")
    probe_dir = tmp_path / f"cmake_{target_os}_{build_tag}"
    stubs_dir = probe_dir / "stubs"
    stubs_dir.mkdir(parents=True, exist_ok=True)
    build_dir = probe_dir / "build"

    fake_torch_dir = probe_dir / "fake_torch"
    (fake_torch_dir / "lib").mkdir(parents=True, exist_ok=True)
    (fake_torch_dir / "include").mkdir(parents=True, exist_ok=True)
    fake_lib = fake_torch_dir / "lib" / ("libtorch_python.dylib" if target_os == "Darwin" else "libtorch_python.so")
    fake_lib.write_bytes(b"")
    fake_py = probe_dir / "fake_python.sh"
    fake_py.write_text(f"#!/bin/sh\necho \"{fake_torch_dir}\"\n", encoding="utf-8")
    fake_py.chmod(0o755)

    # Stub Python / Torch / OpenMP find modules so CMake executes the REAL repo CMakeLists.txt cleanly under Darwin cross-config
    (stubs_dir / "FindPython.cmake").write_text(
        f"""
set(Python_FOUND TRUE)
set(Python_EXECUTABLE "{fake_py}")
set(Python_INCLUDE_DIRS "{fake_torch_dir / 'include'}")
set(Python_NumPy_INCLUDE_DIRS "{fake_torch_dir / 'include'}")
function(Python_add_library target)
    cmake_parse_arguments(ARG "MODULE;WITH_SOABI" "" "" ${{ARGN}})
    add_library(${{target}} MODULE ${{ARG_UNPARSED_ARGUMENTS}})
endfunction()
""",
        encoding="utf-8",
    )
    (stubs_dir / "FindTorch.cmake").write_text(
        f"""
set(Torch_FOUND TRUE)
set(TORCH_INSTALL_PREFIX "{fake_torch_dir}")
set(TORCH_INCLUDE_DIRS "{fake_torch_dir / 'include'}")
set(TORCH_LIBRARIES "")
""",
        encoding="utf-8",
    )
    (stubs_dir / "FindOpenMP.cmake").write_text("set(OpenMP_FOUND FALSE)\nset(OpenMP_CXX_FOUND FALSE)\n", encoding="utf-8")

    # Wrapper project that invokes the REAL unmodified REPO_ROOT/CMakeLists.txt and queries _C target properties
    (probe_dir / "CMakeLists.txt").write_text(
        f"""
cmake_minimum_required(VERSION 3.24)
project(rpath_probe LANGUAGES C CXX)
list(PREPEND CMAKE_MODULE_PATH "{stubs_dir}")
set(BBX_BUILD_OCEAN OFF CACHE BOOL "" FORCE)
set(BBX_BUILD_TORCH ON CACHE BOOL "" FORCE)
set(TORCH_PYTHON_LIBRARY "{fake_lib}" CACHE FILEPATH "" FORCE)
add_subdirectory("{REPO_ROOT}" bbx_sub)
get_target_property(_br _C BUILD_RPATH)
get_target_property(_ir _C INSTALL_RPATH)
file(WRITE "${{CMAKE_BINARY_DIR}}/rpath_result.txt" "BUILD_RPATH=${{_br}}\\nINSTALL_RPATH=${{_ir}}\\n")
""",
        encoding="utf-8",
    )

    cmd = [
        cmake_exe,
        "-S", str(probe_dir),
        "-B", str(build_dir),
        f"-DCMAKE_SYSTEM_NAME={target_os}",
        f"-DCMAKE_BUILD_TYPE={build_type}",
        "-DCMAKE_C_COMPILER_WORKS=TRUE",
        "-DCMAKE_CXX_COMPILER_WORKS=TRUE",
        "-DCMAKE_CUDA_COMPILER=CMAKE_CUDA_COMPILER-NOTFOUND",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Real CMake configure failed for {target_os}:\n{res.stdout}\n{res.stderr}"

    kv: dict[str, str] = {}
    for line in (build_dir / "rpath_result.txt").read_text(encoding="utf-8").splitlines():
        k, v = line.split("=", 1)
        kv[k] = v

    if target_os == "Darwin":
        assert kv["BUILD_RPATH"] == "@loader_path/../torch/lib"
        assert kv["INSTALL_RPATH"] == "@loader_path/../torch/lib"
    else:
        assert kv["BUILD_RPATH"] == "$ORIGIN/../torch/lib;$ORIGIN/../nvidia/cu13/lib"
        assert kv["INSTALL_RPATH"] == "$ORIGIN/../torch/lib;$ORIGIN/../nvidia/cu13/lib"
        # Also verify the live compiled Linux _C extension ELF RUNPATH matches
        readelf = shutil.which("readelf")
        if readelf:
            dyn = subprocess.check_output([readelf, "-d", pufferlib._C.__file__], text=True)
            assert "$ORIGIN/../torch/lib:$ORIGIN/../nvidia/cu13/lib" in dyn


# ---------------------------------------------------------------------------
# 11. [BEHAVIOR_BENCHX-BUG-115] Subwarp16 / subwarp8 masked reductions on tail rows
# ---------------------------------------------------------------------------


@forall(
    trials=14,
    n_rows=sampled_from((1, 3, 5, 7, 9, 15, 17, 31, 33, 63, 65, 137)),
    head_dim=sampled_from((4, 6, 8)),
    has_pos_emb=booleans(),
    f_bands=sampled_from((16, 32, 64)),
    d_dim=sampled_from((2, 3, 4)),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug115_smart_h64_subwarp16_subwarp8_tail_rows_masked(
    n_rows: int,
    head_dim: int,
    has_pos_emb: bool,
    f_bands: int,
    d_dim: int,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-115] H=64 LayerNorm/Fourier/CSR-attention subwarp16 and subwarp8 kernels execute safely on odd/tail row counts and match eager PyTorch."""
    seed = rng_seed
    torch.manual_seed(seed)

    # 1. FourierEmbedding H=64: f_bands==64 hits fused_fourier_all_f64_h64_kernel (subwarp16);
    #    f_bands!=64 hits fourier_bias_ln_relu_transpose_2d_h64_f4_kernel & fourier_mid_ln_relu_inplace_h64_f4_kernel (subwarp16)!
    fe = FourierEmbedding(input_dim=d_dim, hidden_dim=64, num_freq_bands=f_bands).cuda().eval()
    c = torch.randn((n_rows, d_dim), device="cuda")
    with torch.enable_grad():
        ref_fe = fe(continuous_inputs=c).detach()
    with torch.no_grad():
        fast_fe = fe(continuous_inputs=c)
    torch.cuda.synchronize()
    assert torch.isfinite(fast_fe).all()
    assert torch.allclose(fast_fe, ref_fe, atol=2e-5, rtol=1e-4)

    # 2. AttentionLayer H=64, num_heads=4, head_dim<=8 across varied degrees {0, 1, 7, 8, 9, 25}
    #    Exercises layernorm_h64_f4, fused_res_bias_ln_ln_h64_f4, fused_res_bias_ln_h64_f4 (subwarp16)
    #    AND csr_graph_attn_subwarp8_kernel / csr_graph_attn_subwarp8_fused_krvr_k64_kernel (subwarp8)!
    layer = AttentionLayer(
        hidden_dim=64, num_heads=4, head_dim=head_dim, dropout=0.0, bipartite=False, has_pos_emb=has_pos_emb
    ).cuda().eval()
    deg_cycle = (0, 1, 7, 8, 9, 25)
    src_list, dst_list = [], []
    for d_i in range(n_rows):
        deg = deg_cycle[d_i % len(deg_cycle)]
        if deg > 0:
            src_list.append(torch.randint(0, n_rows, (deg,), device="cuda", dtype=torch.int64))
            dst_list.append(torch.full((deg,), d_i, device="cuda", dtype=torch.int64))
    if src_list:
        edge_index = torch.stack((torch.cat(src_list), torch.cat(dst_list)), dim=0)
    else:
        edge_index = torch.empty((2, 0), device="cuda", dtype=torch.int64)

    x = torch.randn((n_rows, 64), device="cuda")
    r = torch.randn((edge_index.size(1), 64), device="cuda") if has_pos_emb else None
    with torch.enable_grad():
        ref_attn = layer(x.detach().clone(), r.detach().clone() if r is not None else None, edge_index).detach()
    with torch.no_grad():
        dst_ptr, src_s, perm = torch.ops.pufferlib.build_csr_cuda(edge_index, n_rows)
        r_s = r.index_select(0, perm) if (r is not None and edge_index.size(1) > 0) else r
        w = layer.pack_eval_weights(mode="self", zeros_hd=torch.zeros(4 * head_dim, device="cuda"))
        fast_attn, _ = torch.ops.pufferlib.smart_attn_layer_eval(
            x, None, None, r_s, dst_ptr, src_s, w, 4, head_dim, head_dim**-0.5, True, has_pos_emb, False
        )
    torch.cuda.synchronize()
    assert torch.isfinite(fast_attn).all()
    assert torch.allclose(fast_attn, ref_attn, atol=2e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 12. [BEHAVIOR_BENCHX-BUG-118] run_attn_layer_fast checks head_dim<=32 & kv_data_ptr!=null BEFORE KRVR
# ---------------------------------------------------------------------------


@forall(
    trials=12,
    case=sampled_from(("head_dim_gt_32", "null_kv_winlen0", "null_kv_empty_pt2a")),
    bad_head_dim=integers(33, 64),
    n_agents=integers(1, 8),
    n_edges=integers(1, 16),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug118_run_attn_layer_fast_checks_before_krvr_launch(
    case: str,
    bad_head_dim: int,
    n_agents: int,
    n_edges: int,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-118] run_attn_layer_fast rejects head_dim > 32 and null kv_data_ptr via TORCH_CHECK before launching any KRVR LN/GEMM kernels."""
    seed = rng_seed
    torch.manual_seed(seed)

    if case == "head_dim_gt_32":
        hidden, num_heads = 64, 2
        layer = AttentionLayer(hidden, num_heads, bad_head_dim, dropout=0.0, bipartite=False, has_pos_emb=True).cuda().eval()
        w = layer.pack_eval_weights(mode="self", zeros_hd=torch.zeros(num_heads * bad_head_dim, device="cuda"))
        # Poison w[10] (w_krvr) to an invalid 1-element tensor: if KRVR GEMM ran BEFORE the head_dim<=32 check,
        # cuBLAS would read out-of-bounds / corrupt GPU memory instead of throwing the head_dim TORCH_CHECK!
        w[10] = torch.empty((1, 1), device="cuda")
        x = torch.randn((n_agents, hidden), device="cuda")
        r_sorted = torch.randn((n_edges, hidden), device="cuda")
        dst_ptr = torch.zeros((n_agents + 1,), dtype=torch.int32, device="cuda")
        dst_ptr[1:] = n_edges
        src_sorted = torch.zeros((n_edges,), dtype=torch.int32, device="cuda")
        with pytest.raises(RuntimeError, match="head_dim <= 32"):
            torch.ops.pufferlib.smart_attn_layer_eval(
                x, None, None, r_sorted, dst_ptr, src_sorted,
                w, num_heads, bad_head_dim, bad_head_dim**-0.5, True, True, False,
            )
    else:
        hidden, num_heads, head_dim = 64, 4, 8
        hd2 = 2 * num_heads * head_dim
        all_w, _ = _make_decoder_weights(1, hidden, num_heads, head_dim, seed=seed)
        h_q = torch.randn((n_agents, hidden), device="cuda")
        kv_t = [torch.randn((n_agents, 4, hd2), device="cuda")]
        dp_nonempty = torch.zeros((n_agents + 1,), dtype=torch.int32, device="cuda")
        dp_nonempty[1:] = n_edges
        ss_nonempty = torch.zeros((n_edges,), dtype=torch.int32, device="cuda")
        r_nonempty = torch.randn((n_edges, hidden), device="cuda")
        dp_empty = torch.zeros((n_agents + 1,), dtype=torch.int32, device="cuda")
        ss_empty = torch.empty((0,), dtype=torch.int32, device="cuda")
        r_empty = torch.empty((0, hidden), device="cuda")

        if case == "null_kv_winlen0":
            # win_len == 0 (r_start == q == 0) sets kv_pre_ptr = nullptr, while e_t = n_edges > 0!
            pt2a_kv = [torch.randn((4, hd2), device="cuda")]
            with pytest.raises(RuntimeError, match="non-null KV buffer"):
                torch.ops.pufferlib.smart_decoder_step_eval(
                    h_q, kv_t, pt2a_kv, 0, 0, False,
                    r_nonempty, dp_nonempty, ss_nonempty,
                    r_empty, dp_empty, ss_empty,
                    r_empty, dp_empty, ss_empty,
                    all_w, 1, num_heads, head_dim, head_dim**-0.5,
                )
        else:
            # Empty pt2a_kv (size(0) == 0 -> kv_pre_ptr = nullptr) while e_p = n_edges > 0!
            pt2a_kv = [torch.empty((0, hd2), device="cuda")]
            with pytest.raises(RuntimeError, match="non-null KV buffer"):
                torch.ops.pufferlib.smart_decoder_step_eval(
                    h_q, kv_t, pt2a_kv, 0, 1, False,
                    r_empty, dp_empty, ss_empty,
                    r_nonempty, dp_nonempty, ss_nonempty,
                    r_empty, dp_empty, ss_empty,
                    all_w, 1, num_heads, head_dim, head_dim**-0.5,
                )
    torch.cuda.synchronize()
    assert float(torch.ones((4,), device="cuda").sum().item()) == 4.0


# ---------------------------------------------------------------------------
# 13. [BEHAVIOR_BENCHX-BUG-120] wosac_map_warp_kernel exact road-edge parity vs CPU
# ---------------------------------------------------------------------------


@forall(
    trials=16,
    n_agents=integers(2, 10),
    r_sim=integers(1, 6),
    t_steps=sampled_from((5, 17, 32, 41, 67)),
    axis_aligned_0ulp=booleans(),
    rh_one=booleans(),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug120_wosac_map_warp_kernel_exact_cpu_parity(
    n_agents: int,
    r_sim: int,
    t_steps: int,
    axis_aligned_0ulp: bool,
    rh_one: bool,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-120] CUDA wosac_map_warp_kernel matches CPU road-edge signed distance (0.0 ULP on exact corners) across open, cyclic, degenerate, near-tied, and rel_t~0/1 polylines."""
    seed = rng_seed
    rng = np.random.default_rng(seed)

    # Build rich road-edge polylines (>32 segments total to exercise multi-chunk warp-AABB pruning):
    # 1. Open polyline with sharp convex & concave corners
    p1_x = np.linspace(-25.0, 25.0, 22, dtype=np.float32)
    p1_y = (np.sin(np.linspace(0.0, 4.0, 22)) * 4.0 - 5.0).astype(np.float32)
    # 2. Cyclic closed polygon (start == end)
    angles = np.linspace(0.0, 2.0 * np.pi, 18, dtype=np.float32)
    p2_x = (8.0 * np.cos(angles) + 5.0).astype(np.float32)
    p2_y = (8.0 * np.sin(angles) + 4.0).astype(np.float32)
    p2_x[-1], p2_y[-1] = p2_x[0], p2_y[0]
    # 3. Near-tied parallel/equidistant segments + degenerate duplicate vertex + tiny segment
    p3_x = np.array([0.0, 3.0, 3.0, 3.0 + 1e-4, 6.0, 6.0, 0.0], dtype=np.float32)
    p3_y = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 1e-3, 1e-3], dtype=np.float32)
    # 4. Random jagged polyline
    n4 = 16
    p4_x = (rng.uniform(-20.0, 20.0, size=n4)).astype(np.float32)
    p4_y = (rng.uniform(-20.0, 20.0, size=n4)).astype(np.float32)

    poly_x = torch.from_numpy(np.concatenate([p1_x, p2_x, p3_x, p4_x]))
    poly_y = torch.from_numpy(np.concatenate([p1_y, p2_y, p3_y, p4_y]))
    poly_lengths = torch.tensor([len(p1_x), len(p2_x), len(p3_x), len(p4_x)], dtype=torch.int64)
    poly_offsets = torch.tensor([0, len(p1_x), len(p1_x) + len(p2_x), len(p1_x) + len(p2_x) + len(p3_x)], dtype=torch.int64)
    poly_order = torch.arange(4, dtype=torch.int64)
    scen_pl_s = torch.tensor([0], dtype=torch.int64)
    scen_pl_e = torch.tensor([4], dtype=torch.int64)

    sim_x = torch.from_numpy(rng.uniform(-15.0, 15.0, size=(n_agents, r_sim, t_steps)).astype(np.float32))
    sim_y = torch.from_numpy(rng.uniform(-15.0, 15.0, size=(n_agents, r_sim, t_steps)).astype(np.float32))
    # Place some agents directly near segment endpoints (rel_t near 0 or 1) and near-tied segments!
    sim_x[0, 0, 0] = 3.0
    sim_y[0, 0, 0] = 5e-4
    if t_steps >= 3:
        sim_x[0, 0, 1] = 0.0 + 1e-6
        sim_y[0, 0, 1] = 0.0
        sim_x[0, 0, 2] = 6.0 - 1e-6
        sim_y[0, 0, 2] = 5e-4

    r_h = 1 if rh_one else r_sim
    if axis_aligned_0ulp:
        # Heading 0.0 -> cosf(0)==1, sinf(0)==0 identically on CPU & GPU -> tests pure segment distance 0.0 ULP!
        sim_h = torch.zeros((n_agents, r_h, t_steps), dtype=torch.float32)
        ref_h = torch.zeros((n_agents, 1, t_steps), dtype=torch.float32)
    else:
        sim_h = torch.from_numpy(rng.uniform(-np.pi, np.pi, size=(n_agents, r_h, t_steps)).astype(np.float32))
        ref_h = torch.from_numpy(rng.uniform(-np.pi, np.pi, size=(n_agents, 1, t_steps)).astype(np.float32))

    ref_x = torch.from_numpy(rng.uniform(-15.0, 15.0, size=(n_agents, 1, t_steps)).astype(np.float32))
    ref_y = torch.from_numpy(rng.uniform(-15.0, 15.0, size=(n_agents, 1, t_steps)).astype(np.float32))
    ref_v = torch.from_numpy(rng.random(size=(n_agents, 1, t_steps)) > 0.15)
    # Inject a NaN coordinate to verify NaN propagation matches CPU
    sim_x[-1, -1, -1] = float("nan")
    length = torch.full((n_agents,), 4.5, dtype=torch.float32)
    width = torch.full((n_agents,), 2.0, dtype=torch.float32)
    ev_idx = torch.arange(n_agents, dtype=torch.int64)
    ev_ord = torch.arange(n_agents, dtype=torch.int64)
    sev_s = torch.tensor([0], dtype=torch.int64)
    sev_e = torch.tensor([n_agents], dtype=torch.int64)

    sd_c, so_c, rd_c, ro_c = torch.ops.pufferlib.wosac_map_batch_cpu(
        sim_x, sim_y, sim_h, ref_x, ref_y, ref_h, ref_v, length, width,
        ev_idx, ev_ord, sev_s, sev_e, poly_x, poly_y, poly_lengths, poly_offsets,
        poly_order, scen_pl_s, scen_pl_e, r_sim, 1e-3, 0.0, 2,
    )
    packed = torch.ops.pufferlib.wosac_pack_road_segments_cpu(
        poly_x, poly_y, poly_lengths, poly_offsets, poly_order, scen_pl_s, scen_pl_e, 1e-3
    )
    packed_g = [t.cuda() for t in packed]
    ev_scen_g = torch.zeros((n_agents,), dtype=torch.int32, device="cuda")
    sd_g, so_g, rd_g, ro_g = torch.ops.pufferlib.wosac_map_batch_cuda(
        sim_x.cuda(), sim_y.cuda(), sim_h.cuda(),
        ref_x.cuda(), ref_y.cuda(), ref_h.cuda(), ref_v.cuda(),
        length.cuda(), width.cuda(), ev_idx.cuda(), ev_scen_g,
        *packed_g, r_sim, 0.0,
    )
    torch.cuda.synchronize()

    sd_g_np, sd_c_np = sd_g.cpu().numpy(), sd_c.numpy()
    rd_g_np, rd_c_np = rd_g.cpu().numpy(), rd_c.numpy()
    if axis_aligned_0ulp:
        # Strict 0.0 ULP bit-for-bit equality (matching NaNs as well)
        assert np.array_equal(sd_g_np, sd_c_np, equal_nan=True), (
            f"Non-zero ULP drift in sim_dist: max_abs={np.nanmax(np.abs(sd_g_np - sd_c_np)):.3e}"
        )
        assert np.array_equal(rd_g_np, rd_c_np, equal_nan=True), (
            f"Non-zero ULP drift in ref_dist: max_abs={np.nanmax(np.abs(rd_g_np - rd_c_np)):.3e}"
        )
        assert torch.equal(so_g.cpu(), so_c)
        assert torch.equal(ro_g.cpu(), ro_c)
    else:
        assert np.allclose(sd_g_np, sd_c_np, atol=1e-5, rtol=1e-5, equal_nan=True)
        assert np.allclose(rd_g_np, rd_c_np, atol=1e-5, rtol=1e-5, equal_nan=True)
        assert torch.equal(so_g.cpu(), so_c)
        assert torch.equal(ro_g.cpu(), ro_c)


# ---------------------------------------------------------------------------
# 14. [BEHAVIOR_BENCHX-BUG-121] wosac_kin_disp_hist_reduce_cuda FP64 pairwise parity
# ---------------------------------------------------------------------------


@forall(
    trials=14,
    t_steps=sampled_from((1, 5, 17, 81, 160, 256, 289)),
    r_use=sampled_from((1, 4, 16, 32, 65, 128)),
    n_eval=integers(2, 6),
    indep_flip=booleans(),
    rh_one=booleans(),
    inject_nan=booleans(),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug121_wosac_kin_disp_hist_reduce_cuda_pairwise_f64_parity(
    t_steps: int,
    r_use: int,
    n_eval: int,
    indep_flip: bool,
    rh_one: bool,
    inject_nan: bool,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-121] CUDA ADE/minADE and histogram LL means match CPU pairwise FP64 summation (<=1e-14 for T<=256, R<=128) across mixed/all-invalid masks, NaNs, and indep True/False."""
    seed = rng_seed
    rng = np.random.default_rng(seed)
    n_tot = n_eval + 2
    ev_idx = torch.arange(n_eval, dtype=torch.int64)
    r_eff = 8 if r_use == 1 else r_use
    r_h = 1 if rh_one else r_use

    sim_x = torch.from_numpy((rng.normal(0.0, 12.0, size=(n_tot, r_use, t_steps))).astype(np.float32))
    sim_y = torch.from_numpy((rng.normal(0.0, 12.0, size=(n_tot, r_use, t_steps))).astype(np.float32))
    sim_h = torch.from_numpy((rng.uniform(-np.pi, np.pi, size=(n_tot, r_h, t_steps))).astype(np.float32))
    ref_x = torch.from_numpy((rng.normal(0.0, 12.0, size=(n_tot, 1, t_steps))).astype(np.float32))
    ref_y = torch.from_numpy((rng.normal(0.0, 12.0, size=(n_tot, 1, t_steps))).astype(np.float32))
    ref_h = torch.from_numpy((rng.uniform(-np.pi, np.pi, size=(n_tot, 1, t_steps))).astype(np.float32))
    ref_v = torch.from_numpy(rng.random(size=(n_tot, 1, t_steps)) > 0.15)
    # Force agent 0 to be all-invalid (-> NaN histogram LL)
    ref_v[0, 0, :] = False
    is_veh = torch.from_numpy(rng.random(size=(n_eval,)) > 0.3)
    is_veh[-1] = False

    sim_sd = torch.from_numpy((rng.normal(2.0, 5.0, size=(n_eval, r_use, t_steps))).astype(np.float32))
    ref_sd = torch.from_numpy((rng.normal(2.0, 5.0, size=(n_eval, 1, t_steps))).astype(np.float32))
    sim_ttc = torch.from_numpy((rng.uniform(0.0, 5.0, size=(n_eval, r_use, t_steps))).astype(np.float32))
    ref_ttc = torch.from_numpy((rng.uniform(0.0, 5.0, size=(n_eval, 1, t_steps))).astype(np.float32))
    sim_re = torch.from_numpy((rng.normal(0.0, 3.0, size=(n_eval, r_use, t_steps))).astype(np.float32))
    ref_re = torch.from_numpy((rng.normal(0.0, 3.0, size=(n_eval, 1, t_steps))).astype(np.float32))
    if inject_nan and n_eval > 1:
        sim_ttc[1, 0, 0] = float("nan")
        sim_sd[1, 0, -1] = float("nan")

    sim_coll = torch.from_numpy(rng.random(size=(n_eval, r_use)) > 0.7)
    ref_coll = torch.from_numpy(rng.random(size=(n_eval, 1)) > 0.7)
    sim_off = torch.from_numpy(rng.random(size=(n_eval, r_use)) > 0.8)
    ref_off = torch.from_numpy(rng.random(size=(n_eval, 1)) > 0.8)

    h_min = [0.0, -10.0, -2.0, -5.0, -5.0, 0.0, -5.0]
    h_max = [30.0, 10.0, 2.0, 5.0, 20.0, 5.0, 10.0]
    h_bins = [30, 40, 20, 25, 30, 20, 25]
    h_smooth = [0.1] * 7
    h_indep = [0, 0, 1, 0, 1, 0, 1] if indep_flip else [1, 1, 1, 1, 0, 1, 0]

    out_g = torch.ops.pufferlib.wosac_kin_disp_hist_reduce_cuda(
        sim_x.cuda(), sim_y.cuda(), sim_h.cuda(),
        ref_x.cuda(), ref_y.cuda(), ref_h.cuda(), ref_v.cuda(),
        ev_idx.cuda(), is_veh.cuda(),
        sim_sd.cuda(), ref_sd.cuda(), sim_ttc.cuda(), ref_ttc.cuda(), sim_re.cuda(), ref_re.cuda(),
        sim_coll.cuda(), ref_coll.cuda(), sim_off.cuda(), ref_off.cuda(),
        r_use, r_eff, 0.1, h_min, h_max, h_bins, h_smooth, h_indep,
    ).cpu().numpy()
    torch.cuda.synchronize()

    ade_c, min_ade_c = torch.ops.pufferlib.wosac_displacement_error_mt_cpu(
        sim_x, sim_y, ref_x, ref_y, ref_v, ev_idx, r_use, 2
    )
    sim_ls, sim_la, sim_as, sim_aa = torch.ops.pufferlib.wosac_kinematic_features_mt_cpu(
        sim_x, sim_y, sim_h, ev_idx, r_use, 0.1, 2
    )
    ref_ls, ref_la, ref_as, ref_aa = torch.ops.pufferlib.wosac_kinematic_features_mt_cpu(
        ref_x, ref_y, ref_h, ev_idx, 1, 0.1, 2
    )
    ev_rv = ref_v.numpy()[ev_idx.numpy()]
    spd_v, acc_v = metrics.compute_kinematic_validity(ev_rv)
    ttc_v = ev_rv & is_veh.numpy().reshape(-1, 1, 1)

    tol = 1e-14 if (t_steps <= 256 and r_use <= 128) else 1e-12
    assert np.allclose(out_g[0], ade_c.numpy(), atol=tol, rtol=tol, equal_nan=True)
    assert np.allclose(out_g[1], min_ade_c.numpy(), atol=tol, rtol=tol, equal_nan=True)

    pairs = [
        (ref_ls, sim_ls, spd_v[:, 0, :]),
        (ref_la, sim_la, acc_v[:, 0, :]),
        (ref_as, sim_as, spd_v[:, 0, :]),
        (ref_aa, sim_aa, acc_v[:, 0, :]),
        (ref_sd, sim_sd, ev_rv[:, 0, :]),
        (ref_ttc, sim_ttc, ttc_v[:, 0, :]),
        (ref_re, sim_re, ev_rv[:, 0, :]),
    ]
    for idx, (rt, st, vm) in enumerate(pairs):
        ref_ll = torch.ops.pufferlib.wosac_histogram_ll_reduce_mt_cpu(
            rt, st, torch.from_numpy(vm), r_eff,
            h_min[idx], h_max[idx], h_bins[idx], h_smooth[idx], bool(h_indep[idx]), 2,
        ).numpy()
        assert np.allclose(out_g[2 + idx], ref_ll, atol=tol, rtol=tol, equal_nan=True), (
            f"Histogram LL metric {idx} drifted (T={t_steps}, R={r_use}, indep={h_indep[idx]}): "
            f"max_diff={np.nanmax(np.abs(out_g[2 + idx] - ref_ll)):.3e}"
        )

    assert np.isnan(out_g[6, 0]) and np.isnan(out_g[7, -1])
    # Bernoulli scenario-level collision & offroad LL parity
    sim_coll_eff = np.repeat(sim_coll.numpy(), r_eff, axis=1) if (r_use == 1 and r_eff > 1) else sim_coll.numpy()
    sim_off_eff = np.repeat(sim_off.numpy(), r_eff, axis=1) if (r_use == 1 and r_eff > 1) else sim_off.numpy()
    ref_coll_ll = estimators.log_likelihood_estimate_scenario_level(
        ref_coll.numpy()[:, 0], sim_coll_eff, 0.0, 1.0, 2, use_bernoulli=True
    )
    ref_off_ll = estimators.log_likelihood_estimate_scenario_level(
        ref_off.numpy()[:, 0], sim_off_eff, 0.0, 1.0, 2, use_bernoulli=True
    )
    assert np.allclose(out_g[11], ref_coll_ll, atol=1e-13, rtol=1e-13)
    assert np.allclose(out_g[14], ref_off_ll, atol=1e-13, rtol=1e-13)


# ---------------------------------------------------------------------------
# 15. [BEHAVIOR_BENCHX-BUG-122] fourier_embed_eval_cuda 0-ULP batch-size invariance
# ---------------------------------------------------------------------------


@forall(
    trials=12,
    d_dim=sampled_from((2, 3, 4)),
    n_big=sampled_from((128, 517, 4096, 32768 + 642)),
    slice_len=sampled_from((1, 4, 17, 64, 128, 300)),
    start_frac=floats(0.0, 0.99, allow_neg_zero=False),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug122_fourier_embed_eval_cuda_batch_size_invariance(
    d_dim: int,
    n_big: int,
    slice_len: int,
    start_frac: float,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-122] FourierEmbedding(D in {2,3,4}, H=64, F=64) is bit-exact (0-ULP torch.equal) across arbitrary batch sizes and sub-slices including >32768 tails."""
    seed = rng_seed
    torch.manual_seed(seed)
    fe = FourierEmbedding(input_dim=d_dim, hidden_dim=64, num_freq_bands=64).cuda().eval()
    c_big = torch.randn((n_big, d_dim), device="cuda")

    eff_len = min(slice_len, n_big)
    a = min(int(start_frac * (n_big - eff_len)), n_big - eff_len)
    b = a + eff_len

    with torch.no_grad():
        out_big = fe(continuous_inputs=c_big)
        out_sub = fe(continuous_inputs=c_big[a:b].contiguous())
        out_tail = fe(continuous_inputs=c_big[32768:].contiguous()) if n_big > 32768 else None
    torch.cuda.synchronize()

    assert torch.equal(out_big[a:b], out_sub), (
        f"Batch-size drift at D={d_dim}, N={n_big}, slice=[{a}:{b}]: max_diff={(out_big[a:b] - out_sub).abs().max().item():.3e}"
    )
    if out_tail is not None:
        assert torch.equal(out_big[32768:], out_tail)

    with torch.enable_grad():
        ref_sub = fe(continuous_inputs=c_big[a:b].detach().clone()).detach()
    assert torch.allclose(out_sub, ref_sub, atol=2e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 16. [BEHAVIOR_BENCHX-BUG-129] Batch.to('cuda') >=4 MiB slabs preserve autograd
# ---------------------------------------------------------------------------


@forall(
    trials=10,
    n_elems=integers(1_050_000, 1_350_000),  # 4.005 MiB .. 5.15 MiB in float32 (>= 4 MiB H2D threshold)
    use_direct_slab=booleans(),
    use_copy_to=booleans(),
    weight_scale=floats(-3.0, 3.0, allow_neg_zero=False).filter(lambda x: abs(x) > 0.1),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug129_batch_to_cuda_large_slab_preserves_autograd(
    n_elems: int,
    use_direct_slab: bool,
    use_copy_to: bool,
    weight_scale: float,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-129] Batch.to('cuda') / copy_to('cuda') bypasses non-differentiable wosac_h2d_copy_cuda whenever requires_grad=True on >=4 MiB slabs, preserving exact gradients."""
    seed = rng_seed
    torch.manual_seed(seed)
    scale_f = float(np.float32(weight_scale))

    if use_direct_slab:
        s_grad = torch.randn((n_elems,), dtype=torch.float32, requires_grad=True)
        assert s_grad.nbytes >= 4 * 1024 * 1024 and not s_grad.is_pinned()
        batch = Batch(
            stores={"agent": {"x": s_grad}},
            num_graphs=2,
            slice_dict={"agent": {}},
            max_graph_nodes={"agent": n_elems // 2},
            slabs=(s_grad, torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.bool)),
        )
        moved = batch.copy_to("cuda") if use_copy_to else batch.to("cuda")
        gpu_x = moved["agent"]["x"]
        assert gpu_x.is_cuda and gpu_x.requires_grad
        (gpu_x * scale_f).sum().backward()
        torch.cuda.synchronize()
        assert s_grad.grad is not None
        assert torch.allclose(s_grad.grad, torch.full_like(s_grad, scale_f), atol=1e-6, rtol=1e-6)
    else:
        half = n_elems // 2
        x0 = torch.randn((half, 2), dtype=torch.float32, requires_grad=True)
        x1 = torch.randn((n_elems - half, 2), dtype=torch.float32, requires_grad=True)
        # Include a non-grad >=4 MiB slab sibling to verify fast H2D still succeeds bit-exactly alongside grad tensors!
        ng0 = torch.randn((half, 2), dtype=torch.float32)
        ng1 = torch.randn((n_elems - half, 2), dtype=torch.float32)
        d0, d1 = HeteroData(), HeteroData()
        d0["agent"] = {"x": x0, "feat": ng0, "num_nodes": half}
        d1["agent"] = {"x": x1, "feat": ng1, "num_nodes": n_elems - half}
        batch = Batch.from_data_list([d0, d1])
        moved = batch.copy_to("cuda") if use_copy_to else batch.to("cuda")
        gpu_x = moved["agent"]["x"]
        gpu_feat = moved["agent"]["feat"]
        assert gpu_x.is_cuda and gpu_x.requires_grad
        assert gpu_feat.is_cuda and not gpu_feat.requires_grad
        assert torch.equal(gpu_feat.cpu(), torch.cat((ng0, ng1), dim=0))
        (gpu_x * scale_f).sum().backward()
        torch.cuda.synchronize()
        assert x0.grad is not None and x1.grad is not None
        assert torch.allclose(x0.grad, torch.full_like(x0, scale_f), atol=1e-6, rtol=1e-6)
        assert torch.allclose(x1.grad, torch.full_like(x1, scale_f), atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------------------
# 17. [BEHAVIOR_BENCHX-BUG-133] fourier_embed_eval_cuda 16B alignment check on all 11 buffers
# ---------------------------------------------------------------------------


@forall(
    trials=16,
    d_dim=sampled_from((2, 3, 4)),
    n_rows=integers(1, 137),
    offset_elems=sampled_from((1, 2, 3)),
    misalign_indices=lists(
        sampled_from((1, 2, 3, 4, 6, 7, 8, 9, 11, 12)),
        min_size=1,
        max_size=5,
        unique=True,
    ),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug133_fourier_embed_eval_cuda_all_11_ptrs_16b_alignment(
    d_dim: int,
    n_rows: int,
    offset_elems: int,
    misalign_indices: list[int],
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-133] fourier_embed_eval_cuda safely falls back when any subset of its float4-accessed buffers (w0, b0, ln_w, ln_b, w1, b1_sum, out_ln_w, out_ln_b, out_w, out_b) is 4B/8B/12B misaligned."""
    seed = rng_seed
    torch.manual_seed(seed)
    fe = FourierEmbedding(input_dim=d_dim, hidden_dim=64, num_freq_bands=64).cuda().eval()
    c_in = torch.randn((n_rows, d_dim), device="cuda")
    aligned_args = list(fe.pack_eval_cuda_args())
    ref_out = torch.ops.pufferlib.fourier_embed_eval_cuda(c_in, *aligned_args)

    bad_args = list(aligned_args)
    for idx in misalign_indices:
        bad_args[idx] = _misalign(aligned_args[idx], offset_elems=offset_elems)

    mis_out = torch.ops.pufferlib.fourier_embed_eval_cuda(c_in, *bad_args)
    torch.cuda.synchronize()

    assert torch.isfinite(mis_out).all()
    assert torch.allclose(mis_out, ref_out, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 18. [BEHAVIOR_BENCHX-BUG-134] smart_decoder_rollout_cuda 16B alignment enforcement
# ---------------------------------------------------------------------------


@forall(
    trials=10,
    n_agents=integers(1, 17),
    h_tok=integers(2, 4),
    num_rec=integers(1, 3),
    m_pl=integers(4, 14),
    n_layers=integers(1, 2),
    offset_elems=sampled_from((1, 2, 3)),
    misalign_hq0=booleans(),
    misalign_cat=booleans(),
    misalign_fourier=booleans(),
    misalign_hfw=booleans(),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug134_smart_decoder_rollout_cuda_16b_alignment_bitexact(
    n_agents: int,
    h_tok: int,
    num_rec: int,
    m_pl: int,
    n_layers: int,
    offset_elems: int,
    misalign_hq0: bool,
    misalign_cat: bool,
    misalign_fourier: bool,
    misalign_hfw: bool,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-134] smart_decoder_rollout_cuda aligns all float4-accessed inputs/weights via ensure_f32_contig_aligned16 and matches aligned outputs bit-for-bit."""
    seed = rng_seed
    if not (misalign_hq0 or misalign_cat or misalign_fourier or misalign_hfw):
        misalign_fourier = True

    torch.manual_seed(seed)
    shift, v_tok = 5, 16
    t_total = h_tok + num_rec

    hq0 = torch.randn((n_agents, 64), device="cuda")
    kv_t = [torch.randn((n_agents, t_total, 64), device="cuda") * 0.2 for _ in range(n_layers)]
    pt2a_kv = [torch.randn((m_pl, 64), device="cuda") * 0.2 for _ in range(n_layers)]
    traj_buf = torch.randn((3, v_tok, shift + 1, 4, 2), device="cuda") * 0.1
    all_tok_embs = torch.randn((3, v_tok, 64), device="cuda") * 0.2
    ag_types = torch.randint(0, 3, (n_agents,), dtype=torch.int64, device="cuda")
    cat_sum = torch.randn((n_agents, 64), device="cuda") * 0.2
    mask_r = torch.ones((n_agents, t_total), dtype=torch.bool, device="cuda")
    pos_a = torch.randn((n_agents, t_total, 2), device="cuda") * 4.0
    head_a = torch.rand((n_agents, t_total), device="cuda") * 6.283185 - 3.141592
    hvec_a = torch.stack((head_a.cos(), head_a.sin()), dim=-1).contiguous()
    pos_pl = torch.randn((m_pl, 2), device="cuda") * 4.0
    orient_pl = torch.rand((m_pl,), device="cuda") * 6.283185 - 3.141592
    ptr_a = torch.tensor([0, n_agents], dtype=torch.int64, device="cuda")
    ptr_p = torch.tensor([0, m_pl], dtype=torch.int64, device="cuda")

    all_w, _ = _make_decoder_weights(n_layers, 64, 4, 8, seed=seed + 7)
    rt_w, rt_e = _pack_fourier_11(FourierEmbedding(4, 64, 64).cuda().eval())
    ra_w, ra_e = _pack_fourier_11(FourierEmbedding(3, 64, 64).cuda().eval())
    rp_w, rp_e = _pack_fourier_11(FourierEmbedding(3, 64, 64).cuda().eval())
    xa_w, xa_e = _pack_fourier_11(FourierEmbedding(2, 64, 64).cuda().eval())
    f_eps = rt_e + ra_e + rp_e + xa_e

    hfw = [
        torch.randn((64, 64), device="cuda") * 0.1, torch.zeros((64,), device="cuda"),
        torch.ones((64,), device="cuda"), torch.zeros((64,), device="cuda"),
        torch.randn((v_tok, 64), device="cuda") * 0.1, torch.zeros((v_tok,), device="cuda"),
        torch.randn((128, 128), device="cuda") * 0.1, torch.zeros((128,), device="cuda"),
        torch.ones((128,), device="cuda"), torch.zeros((128,), device="cuda"),
        torch.randn((64, 128), device="cuda") * 0.1, torch.zeros((64,), device="cuda"),
        torch.ones((64,), device="cuda"), torch.zeros((64,), device="cuda"),
        torch.randn((64, 64), device="cuda") * 0.1, torch.zeros((64,), device="cuda"),
    ]

    def _run(hq_in, cat_in, rt_in, ra_in, rp_in, xa_in, hfw_in):
        pa = pos_a.clone()
        ha = head_a.clone()
        hva = hvec_a.clone()
        kvt = [k.clone() for k in kv_t]
        ptraj = torch.empty((n_agents, num_rec * shift, 2), device="cuda")
        phead = torch.empty((n_agents, num_rec * shift), device="cuda")
        ntok = torch.empty((n_agents, num_rec), dtype=torch.int64, device="cuda")
        torch.ops.pufferlib.smart_decoder_rollout_cuda(
            hq_in, kvt, pt2a_kv, traj_buf, all_tok_embs, ag_types, cat_in, mask_r,
            pa, ha, hva, pos_pl, orient_pl, ptr_a, ptr_p, ptraj, phead, ntok,
            all_w, rt_in, ra_in, rp_in, xa_in, f_eps, hfw_in, [1e-5, 1e-5, 1e-5],
            h_tok, num_rec, shift, 3, n_layers, 4, 8, 8**-0.5, 25.0, 16, 25.0, 16,
        )
        torch.cuda.synchronize()
        return ptraj, phead, ntok, pa, ha

    ref = _run(hq0, cat_sum, rt_w, ra_w, rp_w, xa_w, hfw)

    hq_bad = _misalign(hq0, offset_elems) if misalign_hq0 else hq0
    cat_bad = _misalign(cat_sum, offset_elems) if misalign_cat else cat_sum
    if misalign_fourier:
        rt_bad = [_misalign(t, offset_elems) if (i % 2 == 0) else t for i, t in enumerate(rt_w)]
        ra_bad = [_misalign(t, offset_elems) if (i % 2 == 1) else t for i, t in enumerate(ra_w)]
        rp_bad = [_misalign(t, offset_elems) if (i in (1, 2, 5, 9, 10)) else t for i, t in enumerate(rp_w)]
        xa_bad = [_misalign(t, offset_elems) for t in xa_w]
    else:
        rt_bad, ra_bad, rp_bad, xa_bad = rt_w, ra_w, rp_w, xa_w
    hfw_bad = [_misalign(t, offset_elems) for t in hfw] if misalign_hfw else hfw

    got = _run(hq_bad, cat_bad, rt_bad, ra_bad, rp_bad, xa_bad, hfw_bad)
    for g_t, r_t in zip(got, ref):
        assert torch.equal(g_t, r_t), "Misaligned smart_decoder_rollout_cuda output differed from aligned reference!"


# ---------------------------------------------------------------------------
# 19. [BEHAVIOR_BENCHX-BUG-135] smart_t0_edges_cuda device/shape/scalar TORCH_CHECKs
# ---------------------------------------------------------------------------


@forall(
    trials=18,
    n_agents=integers(2, 12),
    h_tok=integers(2, 4),
    n_pl=integers(2, 12),
    n_graphs=integers(1, 3),
    pos_dim=sampled_from((2, 3)),
    violation=sampled_from((
        "cpu_tensor",
        "bad_pos_h_rank",
        "bad_pos_h_dim2",
        "bad_mask_h_shape",
        "bad_head_h_shape",
        "bad_head_vec_h_shape",
        "bad_pos_pl_dim1",
        "bad_orient_pl_shape",
        "empty_ptr_agent",
        "mismatch_ptr_pl",
        "neg_t_window",
        "neg_a2a_radius",
        "neg_a2a_max",
        "neg_pl2a_radius",
        "neg_pl2a_max",
        "valid_check",
    )),
    cpu_slot=integers(0, 7),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug135_smart_t0_edges_cuda_device_shape_scalar_checks(
    n_agents: int,
    h_tok: int,
    n_pl: int,
    n_graphs: int,
    pos_dim: int,
    violation: str,
    cpu_slot: int,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-135] smart_t0_edges_cuda rejects device, rank/shape, empty ptr, and negative scalar violations via TORCH_CHECK before launch."""
    seed = rng_seed
    tensors = list(_make_valid_t0_edges_inputs(n_agents, h_tok, n_pl, n_graphs, pos_dim, seed))
    scalars: list = [3, 25.0, 16, 25.0, 16]

    if violation == "valid_check":
        outs = torch.ops.pufferlib.smart_t0_edges_cuda(*tensors, *scalars)
        torch.cuda.synchronize()
        assert len(outs) == 9
        n_flat = n_agents * h_tok
        assert outs[0].shape == (n_flat + 1,) and outs[3].shape == (n_flat + 1,) and outs[6].shape == (n_flat + 1,)
        assert int(outs[0][-1].item()) == outs[1].size(0) == outs[2].size(0)
        assert int(outs[3][-1].item()) == outs[4].size(0) == outs[5].size(0)
        assert int(outs[6][-1].item()) == outs[7].size(0) == outs[8].size(0)
        return

    if violation == "cpu_tensor":
        tensors[cpu_slot] = tensors[cpu_slot].cpu()
    elif violation == "bad_pos_h_rank":
        tensors[1] = tensors[1].reshape(n_agents * h_tok, pos_dim)
    elif violation == "bad_pos_h_dim2":
        tensors[1] = tensors[1][..., :1].contiguous()
    elif violation == "bad_mask_h_shape":
        tensors[0] = tensors[0][:-1].contiguous()
    elif violation == "bad_head_h_shape":
        tensors[2] = tensors[2][:, :-1].contiguous()
    elif violation == "bad_head_vec_h_shape":
        tensors[3] = tensors[3][..., :1].contiguous()
    elif violation == "bad_pos_pl_dim1":
        tensors[4] = tensors[4][:, :1].contiguous()
    elif violation == "bad_orient_pl_shape":
        tensors[5] = tensors[5][:-1].contiguous()
    elif violation == "empty_ptr_agent":
        tensors[6] = torch.empty((0,), dtype=torch.int64, device="cuda")
        tensors[7] = torch.empty((0,), dtype=torch.int64, device="cuda")
    elif violation == "mismatch_ptr_pl":
        tensors[7] = tensors[7][:-1].contiguous()
    elif violation == "neg_t_window":
        scalars[0] = -1
    elif violation == "neg_a2a_radius":
        scalars[1] = -0.5
    elif violation == "neg_a2a_max":
        scalars[2] = -2
    elif violation == "neg_pl2a_radius":
        scalars[3] = -1.0
    elif violation == "neg_pl2a_max":
        scalars[4] = -3

    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.smart_t0_edges_cuda(*tensors, *scalars)
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 20. [BEHAVIOR_BENCHX-BUG-136] wosac_interaction_batch_cuda TORCH_CHECKs
# ---------------------------------------------------------------------------


@forall(
    trials=18,
    n_agents=integers(3, 10),
    r_full=integers(3, 8),
    t_steps=integers(3, 12),
    violation=sampled_from((
        "cpu_tensor",
        "bad_heading_rh",
        "bad_cy_shape",
        "bad_valid_shape",
        "bad_length_shape",
        "bad_width_shape",
        "bad_ag_ord_rank",
        "bad_sag_len_mismatch",
        "bad_ev2res_shape",
        "bad_ref_valid_shape",
        "neg_E",
        "neg_R_use",
        "R_use_gt_R_full",
        "nonpos_dt",
        "valid_rh1_vs_cpu",
    )),
    cpu_slot=integers(0, 10),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug136_wosac_interaction_batch_cuda_device_shape_bounds(
    n_agents: int,
    r_full: int,
    t_steps: int,
    violation: str,
    cpu_slot: int,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-136] wosac_interaction_batch_cuda validates CUDA device across all tensors, heading R_h_full in {R_full,1}, exact shapes, E>=0, 0<=R_use<=R_full, and seconds_per_step>0."""
    seed = rng_seed
    e_cnt = n_agents
    r_use = r_full
    dt = 0.1
    tensors = _make_valid_wosac_interaction_inputs(
        n_agents, r_full, t_steps, e_cnt, seed,
        rh_mode="one" if violation == "valid_rh1_vs_cpu" else "full",
        with_valid=True,
    )

    if violation == "valid_rh1_vs_cpu":
        d_g, c_g, t_g = torch.ops.pufferlib.wosac_interaction_batch_cuda(*tensors, e_cnt, r_use, 0.7, dt, False)
        d_c, c_c, t_c = torch.ops.pufferlib.wosac_interaction_batch_cpu(
            *[t.cpu() for t in tensors], e_cnt, r_use, 0.7, dt, 2
        )
        torch.cuda.synchronize()
        assert torch.allclose(d_g.cpu(), d_c, atol=1e-5, rtol=1e-5, equal_nan=True)
        assert torch.equal(c_g.cpu(), c_c)
        assert torch.allclose(t_g.cpu(), t_c, atol=1e-5, rtol=1e-5, equal_nan=True)
        return

    if violation == "cpu_tensor":
        tensors[cpu_slot] = tensors[cpu_slot].cpu()
    elif violation == "bad_heading_rh":
        tensors[2] = torch.randn((n_agents, 2, t_steps), device="cuda")
    elif violation == "bad_cy_shape":
        tensors[1] = tensors[1][:-1].contiguous()
    elif violation == "bad_valid_shape":
        tensors[3] = tensors[3][:, :-1, :].contiguous()
    elif violation == "bad_length_shape":
        tensors[4] = torch.full((n_agents + 1,), 4.5, device="cuda")
    elif violation == "bad_width_shape":
        tensors[5] = torch.full((n_agents, 2), 2.0, device="cuda")
    elif violation == "bad_ag_ord_rank":
        tensors[6] = tensors[6].unsqueeze(0)
    elif violation == "bad_sag_len_mismatch":
        tensors[8] = torch.tensor([n_agents, n_agents], dtype=torch.int64, device="cuda")
    elif violation == "bad_ev2res_shape":
        tensors[9] = tensors[9][:-1].contiguous()
    elif violation == "bad_ref_valid_shape":
        tensors[10] = tensors[10][:, :-1].contiguous()
    elif violation == "neg_E":
        e_cnt = -1
    elif violation == "neg_R_use":
        r_use = -1
    elif violation == "R_use_gt_R_full":
        r_use = r_full + 1
    elif violation == "nonpos_dt":
        dt = 0.0

    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_interaction_batch_cuda(*tensors, e_cnt, r_use, 0.7, dt, False)
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 21. [BEHAVIOR_BENCHX-BUG-137] wosac_map_batch_cuda checks & R_sim_use==0 guard
# ---------------------------------------------------------------------------


@forall(
    trials=18,
    n_agents=integers(2, 8),
    r_full=integers(3, 8),
    t_steps=integers(2, 12),
    n_segs=integers(2, 12),
    violation=sampled_from((
        "cpu_tensor",
        "bad_heading_rh",
        "bad_sim_y_shape",
        "bad_ref_x_shape",
        "bad_ev_scen_shape",
        "bad_scen_chk_mismatch",
        "bad_seg_len_mismatch",
        "bad_chk_aabb_cols",
        "neg_R_sim_use",
        "R_sim_use_gt_R_full",
        "edge_R_sim_use_zero",
    )),
    cpu_slot=integers(0, 23),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug137_wosac_map_batch_cuda_checks_and_rsimuse0_guard(
    n_agents: int,
    r_full: int,
    t_steps: int,
    n_segs: int,
    violation: str,
    cpu_slot: int,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-137] wosac_map_batch_cuda rejects device/shape/R_h_full/R_sim_use violations and cleanly returns on R_sim_use==0 with E>0, T>0."""
    seed = rng_seed
    e_cnt = n_agents
    r_sim_use = r_full
    tensors = _make_valid_wosac_map_inputs(n_agents, r_full, t_steps, e_cnt, n_segs, seed)

    if violation == "edge_R_sim_use_zero":
        # E > 0, T > 0, R_sim_use == 0 must return cleanly without launching kernels!
        sd, so, rd, ro = torch.ops.pufferlib.wosac_map_batch_cuda(*tensors, 0, 0.0)
        torch.cuda.synchronize()
        assert sd.shape == (e_cnt, 0, t_steps)
        assert so.shape == (e_cnt, 0)
        assert rd.shape == (e_cnt, 1, t_steps)
        assert ro.shape == (e_cnt, 1)
        assert float(torch.ones((4,), device="cuda").sum().item()) == 4.0
        return

    if violation == "cpu_tensor":
        tensors[cpu_slot] = tensors[cpu_slot].cpu()
    elif violation == "bad_heading_rh":
        tensors[2] = torch.randn((n_agents, 2, t_steps), device="cuda")
    elif violation == "bad_sim_y_shape":
        tensors[1] = tensors[1][:-1].contiguous()
    elif violation == "bad_ref_x_shape":
        tensors[3] = tensors[3][:, :, :-1].contiguous()
    elif violation == "bad_ev_scen_shape":
        tensors[10] = tensors[10][:-1].contiguous()
    elif violation == "bad_scen_chk_mismatch":
        tensors[14] = torch.zeros((2,), dtype=torch.int32, device="cuda")
    elif violation == "bad_seg_len_mismatch":
        tensors[16] = tensors[16][:-1].contiguous()  # st_y mismatch vs st_x
    elif violation == "bad_chk_aabb_cols":
        tensors[23] = torch.zeros((1, 3), dtype=torch.float32, device="cuda")
    elif violation == "neg_R_sim_use":
        r_sim_use = -1
    elif violation == "R_sim_use_gt_R_full":
        r_sim_use = r_full + 1

    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_map_batch_cuda(*tensors, r_sim_use, 0.0)
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 22. [BEHAVIOR_BENCHX-BUG-138] wosac_kin_disp_hist_reduce_cuda TORCH_CHECKs
# ---------------------------------------------------------------------------


@forall(
    trials=18,
    n_agents=integers(2, 8),
    r_full=integers(3, 8),
    t_steps=integers(2, 12),
    violation=sampled_from((
        "cpu_tensor",
        "bad_heading_rh",
        "bad_sim_y_shape",
        "bad_ref_v_shape",
        "bad_is_veh_shape",
        "bad_sim_sd_shape",
        "bad_ref_re_shape",
        "bad_sim_coll_shape",
        "bad_ref_off_shape",
        "zero_R_use",
        "R_use_gt_R_full",
        "zero_R_eff",
        "nonpos_dt",
        "bad_hist_len",
    )),
    cpu_slot=integers(0, 18),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug138_wosac_kin_disp_hist_reduce_cuda_checks(
    n_agents: int,
    r_full: int,
    t_steps: int,
    violation: str,
    cpu_slot: int,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-138] wosac_kin_disp_hist_reduce_cuda validates CUDA device across all 19 tensors, shapes, R_h_full, R_use, R_effective, and seconds_per_step."""
    seed = rng_seed
    e_cnt = n_agents
    r_use = r_full
    r_eff = r_full
    dt = 0.1
    hist_min = [0.0] * 7
    hist_max = [10.0] * 7
    hist_bins = [10] * 7
    hist_smooth = [0.1] * 7
    hist_indep = [1] * 7

    tensors = _make_valid_wosac_reduce_inputs(n_agents, e_cnt, r_full, r_use, t_steps, seed)

    if violation == "cpu_tensor":
        tensors[cpu_slot] = tensors[cpu_slot].cpu()
    elif violation == "bad_heading_rh":
        tensors[2] = torch.randn((n_agents, 2, t_steps), device="cuda")
    elif violation == "bad_sim_y_shape":
        tensors[1] = tensors[1][:-1].contiguous()
    elif violation == "bad_ref_v_shape":
        tensors[6] = tensors[6][:, :, :-1].contiguous()
    elif violation == "bad_is_veh_shape":
        tensors[8] = torch.ones((e_cnt + 1,), dtype=torch.bool, device="cuda")
    elif violation == "bad_sim_sd_shape":
        tensors[9] = tensors[9][:, :-1, :].contiguous()
    elif violation == "bad_ref_re_shape":
        tensors[14] = tensors[14][:-1].contiguous()
    elif violation == "bad_sim_coll_shape":
        tensors[15] = tensors[15][:, :-1].contiguous()
    elif violation == "bad_ref_off_shape":
        tensors[18] = torch.zeros((e_cnt + 1, 1), dtype=torch.bool, device="cuda")
    elif violation == "zero_R_use":
        r_use = 0
    elif violation == "R_use_gt_R_full":
        r_use = r_full + 1
    elif violation == "zero_R_eff":
        r_eff = 0
    elif violation == "nonpos_dt":
        dt = -0.1
    elif violation == "bad_hist_len":
        hist_min = [0.0] * 6

    with pytest.raises(RuntimeError):
        torch.ops.pufferlib.wosac_kin_disp_hist_reduce_cuda(
            *tensors, r_use, r_eff, dt, hist_min, hist_max, hist_bins, hist_smooth, hist_indep
        )
    torch.cuda.synchronize()


# ---------------------------------------------------------------------------
# 23. [BEHAVIOR_BENCHX-BUG-168] wosac_disp_error_cuda_kernel FP64 __dsub_rn & ::hypot
# ---------------------------------------------------------------------------


@forall(
    trials=16,
    regime=sampled_from((
        "large_base_small_diff",
        "fp32_sub_overflow_hypot",
        "nan_propagation",
        "mixed_valid_zero_valid",
    )),
    t_steps=sampled_from((8, 81, 256, 289)),
    r_use=sampled_from((2, 16, 128, 134)),
    n_eval=integers(2, 5),
    rng_seed=integers(1, 50_000),
)
def test_prop_bug168_wosac_disp_error_cuda_fp64_hypot_no_truncation(
    regime: str,
    t_steps: int,
    r_use: int,
    n_eval: int,
    rng_seed: int,
) -> None:
    """[BEHAVIOR_BENCHX-BUG-168] CUDA wosac_disp_error_cuda_kernel uses FP64 __dsub_rn and ::hypot without FP32 subtraction or sqrt-to-float truncation across T<=256, T>256, R<=128, R>128, overflow magnitudes, and NaNs."""
    seed = rng_seed
    rng = np.random.default_rng(seed)
    n_tot = n_eval

    if regime == "large_base_small_diff":
        # Base around +-1e6 with tiny non-dyadic deltas -> FP32 sqrt truncation loses ~7 digits vs FP64 hypot!
        base_x = rng.choice([-1e6, 1e6], size=(n_tot, 1, t_steps)).astype(np.float32)
        base_y = rng.choice([-1e6, 1e6], size=(n_tot, 1, t_steps)).astype(np.float32)
        dx = rng.uniform(-0.75, 0.75, size=(n_tot, r_use, t_steps)).astype(np.float32)
        dy = rng.uniform(-0.75, 0.75, size=(n_tot, r_use, t_steps)).astype(np.float32)
        ref_x = torch.from_numpy(base_x)
        ref_y = torch.from_numpy(base_y)
        sim_x = torch.from_numpy((base_x + dx).astype(np.float32))
        sim_y = torch.from_numpy((base_y + dy).astype(np.float32))
        ref_v = torch.ones((n_tot, 1, t_steps), dtype=torch.bool)
    elif regime == "fp32_sub_overflow_hypot":
        # Opposite-signed ~3e38 floats: FP32 (sx - rx) overflows FLT_MAX to +inf AND dx^2+dy^2 overflows float,
        # whereas FP64 __dsub_rn + ::hypot remains exact and finite!
        mag = np.float32(2.5e38)
        ref_x = torch.full((n_tot, 1, t_steps), -mag, dtype=torch.float32)
        ref_y = torch.full((n_tot, 1, t_steps), -mag, dtype=torch.float32)
        sim_x = torch.full((n_tot, r_use, t_steps), mag, dtype=torch.float32)
        sim_y = torch.full((n_tot, r_use, t_steps), mag, dtype=torch.float32)
        ref_v = torch.ones((n_tot, 1, t_steps), dtype=torch.bool)
    elif regime == "nan_propagation":
        ref_x = torch.from_numpy(rng.normal(0.0, 50.0, size=(n_tot, 1, t_steps)).astype(np.float32))
        ref_y = torch.from_numpy(rng.normal(0.0, 50.0, size=(n_tot, 1, t_steps)).astype(np.float32))
        sim_x = torch.from_numpy(rng.normal(0.0, 50.0, size=(n_tot, r_use, t_steps)).astype(np.float32))
        sim_y = torch.from_numpy(rng.normal(0.0, 50.0, size=(n_tot, r_use, t_steps)).astype(np.float32))
        ref_v = torch.ones((n_tot, 1, t_steps), dtype=torch.bool)
        # Agent 0 has NaN at a VALID step -> both ADE and minADE must be NaN
        sim_x[0, r_use // 2, t_steps // 2] = float("nan")
        # Agent 1 has NaN ONLY at an INVALID step -> must be ignored (finite ADE and minADE)!
        ref_v[1, 0, 0] = False
        sim_x[1, 0, 0] = float("nan")
    else:
        ref_x = torch.from_numpy(rng.normal(0.0, 1e4, size=(n_tot, 1, t_steps)).astype(np.float32))
        ref_y = torch.from_numpy(rng.normal(0.0, 1e4, size=(n_tot, 1, t_steps)).astype(np.float32))
        sim_x = torch.from_numpy(rng.normal(0.0, 1e4, size=(n_tot, r_use, t_steps)).astype(np.float32))
        sim_y = torch.from_numpy(rng.normal(0.0, 1e4, size=(n_tot, r_use, t_steps)).astype(np.float32))
        ref_v = torch.from_numpy(rng.random(size=(n_tot, 1, t_steps)) > 0.3)
        ref_v[0, 0, :] = False  # all-invalid -> denom=1, ADE=0.0, minADE=0.0

    ev_idx = torch.arange(n_eval, dtype=torch.int64)
    ade_c, min_ade_c = torch.ops.pufferlib.wosac_displacement_error_mt_cpu(
        sim_x, sim_y, ref_x, ref_y, ref_v, ev_idx, r_use, 2
    )

    sh = torch.zeros((n_tot, 1, t_steps), dtype=torch.float32, device="cuda")
    z_ert = torch.zeros((n_eval, r_use, t_steps), dtype=torch.float32, device="cuda")
    z_e1t = torch.zeros((n_eval, 1, t_steps), dtype=torch.float32, device="cuda")
    z_er = torch.zeros((n_eval, r_use), dtype=torch.bool, device="cuda")
    z_e1 = torch.zeros((n_eval, 1), dtype=torch.bool, device="cuda")

    out_g = torch.ops.pufferlib.wosac_kin_disp_hist_reduce_cuda(
        sim_x.cuda(), sim_y.cuda(), sh,
        ref_x.cuda(), ref_y.cuda(), sh, ref_v.cuda(),
        ev_idx.cuda(), torch.ones((n_eval,), dtype=torch.bool, device="cuda"),
        z_ert, z_e1t, z_ert, z_e1t, z_ert, z_e1t,
        z_er, z_e1, z_er, z_e1,
        r_use, r_use, 0.1,
        [0.0] * 7, [10.0] * 7, [10] * 7, [0.1] * 7, [1] * 7,
    ).cpu()
    torch.cuda.synchronize()

    ade_g, min_ade_g = out_g[0], out_g[1]
    if regime == "fp32_sub_overflow_hypot":
        assert torch.isfinite(ade_g).all() and torch.isfinite(min_ade_g).all()
    elif regime == "nan_propagation":
        assert torch.isnan(ade_g[0]) and torch.isnan(min_ade_g[0])
        assert torch.isfinite(ade_g[1]) and torch.isfinite(min_ade_g[1])

    # Tight FP64 tolerance: old FP32 sqrt-to-float truncation failed by ~1e-7 relative error (or overflowed to +inf)!
    rtol = 1e-14 if (t_steps <= 256 and r_use <= 128) else 1e-12
    atol = 1e-14 if (t_steps <= 256 and r_use <= 128) else 1e-12
    assert torch.allclose(ade_g, ade_c, atol=atol, rtol=rtol, equal_nan=True), (
        f"ADE mismatch ({regime}, T={t_steps}, R={r_use}): gpu={ade_g} cpu={ade_c}"
    )
    assert torch.allclose(min_ade_g, min_ade_c, atol=atol, rtol=rtol, equal_nan=True), (
        f"minADE mismatch ({regime}, T={t_steps}, R={r_use}): gpu={min_ade_g} cpu={min_ade_c}"
    )
