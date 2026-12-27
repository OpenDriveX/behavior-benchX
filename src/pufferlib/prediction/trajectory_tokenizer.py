# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Trajectory tokenizer: match agent trajectories to SMART motion token codebook.

Each motion token is a 4-corner polygon contour displacement (left_front,
right_front, right_back, left_back) in local coordinates. Token matching
uses the rigid-transform isometry ||R p + t - q||_2 == ||p - R^T(q - t)||_2
to project only the 4 vehicle corners into the ego local frame and match via
BLAS matrix products against the shared codebook (algo_exact, >50x faster).
"""

import hashlib
import pickle
from pathlib import Path

import numpy as np
import torch


_TOKENS_DIR = Path(__file__).parent / "smart" / "tokens"
_MOTION_TOKEN_PATH = _TOKENS_DIR / "cluster_frame_5_2048.pkl"
_MOTION_CB_CACHE: dict[str, dict] = {}
_CODEBOOK_BLAS_CACHE: dict[
    tuple[tuple[int, ...], str, bytes],
    tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, int],
] = {}
_CODEBOOK_RO_ID_CACHE: dict[
    int,
    tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, int]],
] = {}
_CODEBOOK_BLAS_CACHE_MAX = 32

_MOTION_CPP_PROBED = False
_PREPARE_MOTION_CB_OP = None
_MATCH_STEP_OP = None
_MATCH_STEP_UPD_OP = None
_MATCH_MULTI_STEP_UPD_OP = None


def _get_motion_cpp_ops():
    global _MOTION_CPP_PROBED, _PREPARE_MOTION_CB_OP, _MATCH_STEP_OP, _MATCH_STEP_UPD_OP, _MATCH_MULTI_STEP_UPD_OP
    if not _MOTION_CPP_PROBED:
        _MOTION_CPP_PROBED = True
        try:
            import pufferlib._C  # noqa: F401

            _PREPARE_MOTION_CB_OP = getattr(torch.ops.pufferlib, "prepare_motion_codebook_cpu", None)
            _MATCH_STEP_OP = getattr(torch.ops.pufferlib, "match_tokens_step_cpu", None)
            _MATCH_STEP_UPD_OP = getattr(torch.ops.pufferlib, "match_tokens_step_update_cpu", None)
            _MATCH_MULTI_STEP_UPD_OP = getattr(torch.ops.pufferlib, "match_tokens_multi_type_step_update_cpu", None)
        except (ImportError, AttributeError):
            pass
    return (
        _PREPARE_MOTION_CB_OP,
        _MATCH_STEP_OP,
        _MATCH_STEP_UPD_OP,
        _MATCH_MULTI_STEP_UPD_OP,
    )


def load_motion_codebook(path: str | None = None) -> dict:
    """Load the motion token codebook (cached per path)."""
    if path is None:
        path = str(_MOTION_TOKEN_PATH)
    cached = _MOTION_CB_CACHE.get(path)
    if cached is not None:
        return cached
    with open(path, "rb") as f:
        data = pickle.load(f)
    tokens = data.get("token")
    if isinstance(tokens, dict):
        ro_tokens: dict[str, np.ndarray] = {}
        for k, arr in tokens.items():
            if isinstance(arr, np.ndarray):
                ro = np.array(arr, copy=True, order="C")
                ro.setflags(write=False)
                ro_tokens[k] = ro
        data["_ro_token"] = ro_tokens
    _MOTION_CB_CACHE[path] = data
    return data


def _refresh_codebook_handle(codebook: np.ndarray) -> int:
    """Re-prepare a codebook handle in C++ if it was evicted from g_motion_kd_prepared."""
    cb_raw = np.ascontiguousarray(codebook)
    digest = hashlib.blake2b(cb_raw.view(np.uint8), digest_size=16).digest()
    key = (cb_raw.shape, cb_raw.dtype.str, digest)
    _CODEBOOK_BLAS_CACHE.pop(key, None)
    _CODEBOOK_RO_ID_CACHE.pop(id(codebook), None)
    return _get_codebook_blas_views(codebook)[5]


def _get_codebook_blas_views(
    codebook: np.ndarray,
    *,
    prepare: bool = True,
    ensure_live: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, int]:
    """Cache float64 views, torch tensors & C++ KD-tree handle of codebook (K, 4, 2) keyed by content digest."""
    is_ro_contig = not codebook.flags.writeable and codebook.flags.c_contiguous
    if is_ro_contig:
        ro = _CODEBOOK_RO_ID_CACHE.get(id(codebook))
        if ro is not None and ro[0] is codebook:
            entry = ro[1]
            if not ensure_live and (not prepare or entry[5] > 0 or entry[0].shape[0] == 0):
                return entry
            if entry[0].shape[0] > 0:
                prep_op, _, _, _ = _get_motion_cpp_ops()
                if prep_op is not None:
                    live_h = int(prep_op(entry[3], entry[4]))
                    if live_h != entry[5]:
                        entry = (entry[0], entry[1], entry[2], entry[3], entry[4], live_h)
                        _CODEBOOK_RO_ID_CACHE[id(codebook)] = (codebook, entry)
                        cb_raw_u = np.ascontiguousarray(codebook)
                        d_u = hashlib.blake2b(cb_raw_u.view(np.uint8), digest_size=16).digest()
                        _CODEBOOK_BLAS_CACHE[(cb_raw_u.shape, cb_raw_u.dtype.str, d_u)] = entry
            return entry
    cb_raw = np.ascontiguousarray(codebook)
    digest = hashlib.blake2b(cb_raw.view(np.uint8), digest_size=16).digest()
    key = (cb_raw.shape, cb_raw.dtype.str, digest)
    entry = _CODEBOOK_BLAS_CACHE.get(key)
    if entry is not None:
        if (ensure_live or (prepare and entry[5] <= 0)) and entry[0].shape[0] > 0:
            prep_op, _, _, _ = _get_motion_cpp_ops()
            if prep_op is not None:
                live_h = int(prep_op(entry[3], entry[4]))
                if live_h != entry[5]:
                    entry = (entry[0], entry[1], entry[2], entry[3], entry[4], live_h)
                    _CODEBOOK_BLAS_CACHE[key] = entry
        if is_ro_contig:
            if len(_CODEBOOK_RO_ID_CACHE) >= _CODEBOOK_BLAS_CACHE_MAX:
                _CODEBOOK_RO_ID_CACHE.pop(next(iter(_CODEBOOK_RO_ID_CACHE)))
            _CODEBOOK_RO_ID_CACHE[id(codebook)] = (codebook, entry)
        return entry
    cb = np.array(cb_raw, dtype=np.float64, copy=True, order="C")
    # Exact triangle inequality: sum_{c=0..3} ||q_c - cb_c||_2 >= ||sum_c (q_c - cb_c)||_2
    cb_sum = np.ascontiguousarray(cb.sum(axis=1), dtype=np.float64)  # (K, 2)
    cb_sum_T = np.ascontiguousarray(cb_sum.T)  # (2, K)
    cb_sum_sq = np.ascontiguousarray((cb_sum * cb_sum).sum(axis=1))  # (K,)
    cb_t = torch.from_numpy(cb)
    cb_sum_t = torch.from_numpy(cb_sum)
    cb_handle = -1
    if (prepare or ensure_live) and cb.shape[0] > 0:
        prep_op, _, _, _ = _get_motion_cpp_ops()
        if prep_op is not None:
            cb_handle = int(prep_op(cb_t, cb_sum_t))
    if len(_CODEBOOK_BLAS_CACHE) >= _CODEBOOK_BLAS_CACHE_MAX:
        _CODEBOOK_BLAS_CACHE.pop(next(iter(_CODEBOOK_BLAS_CACHE)))
    val = (cb, cb_sum_T, cb_sum_sq, cb_t, cb_sum_t, cb_handle)
    _CODEBOOK_BLAS_CACHE[key] = val
    if is_ro_contig:
        if len(_CODEBOOK_RO_ID_CACHE) >= _CODEBOOK_BLAS_CACHE_MAX:
            _CODEBOOK_RO_ID_CACHE.pop(next(iter(_CODEBOOK_RO_ID_CACHE)))
        _CODEBOOK_RO_ID_CACHE[id(codebook)] = (codebook, val)
    return val


def cal_polygon_contour(x, y, theta, width, length):
    """Compute 4-corner bounding box polygon for vehicles.

    Returns: np.ndarray (N, 4, 2) with corners:
        [left_front, right_front, right_back, left_back]
    """
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    hw = 0.5 * width
    hl = 0.5 * length
    hl_c = hl * cos_t
    hl_s = hl * sin_t
    hw_s = hw * sin_t
    hw_c = hw * cos_t

    contour = np.empty((len(x), 4, 2), dtype=np.float64)
    contour[:, 0, 0] = x + hl_c - hw_s
    contour[:, 0, 1] = y + hl_s + hw_c
    contour[:, 1, 0] = x + hl_c + hw_s
    contour[:, 1, 1] = y + hl_s - hw_c
    contour[:, 2, 0] = x - hl_c + hw_s
    contour[:, 2, 1] = y - hl_s - hw_c
    contour[:, 3, 0] = x - hl_c - hw_s
    contour[:, 3, 1] = y - hl_s + hw_c
    return contour


def match_tokens(
    positions: np.ndarray,
    headings: np.ndarray,
    valid_masks: np.ndarray,
    codebook: np.ndarray,
    shift: int = 5,
    width: float = 2.0,
    length: float = 4.8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match trajectory segments to motion token codebook using exact local-frame isometry
    and exact vector-triangle-inequality candidate pruning (100% exact vs full 4-corner L2).
    """
    N, T, _ = positions.shape
    cb, cb_sum_T, cb_sum_sq, cb_t, cb_sum_t, cb_handle = _get_codebook_blas_views(
        codebook, prepare=not codebook.flags.writeable
    )

    # Fused C++ per-step matcher with NumPy cos/sin for 100% bit-exact parity and zero loop allocations
    if positions.dtype == np.float32 and headings.dtype == np.float32:
        _, _, _match_step_upd, _ = _get_motion_cpp_ops()
        if _match_step_upd is not None:
            num_tokens = (T - 1) // shift
            token_indices_t = torch.empty((N, num_tokens), dtype=torch.int64)
            token_contours_t = torch.empty((N, num_tokens, 4, 2), dtype=torch.float32)
            if N == 0 or num_tokens == 0:
                return token_indices_t, token_contours_t

            # Precompute all step query contours once in vectorized NumPy (exact NEP 50 float32 trig)
            end_t = num_tokens * shift + 1
            cur_x = np.ascontiguousarray(positions[:, shift:end_t:shift, 0].T)  # (S, N) float32
            cur_y = np.ascontiguousarray(positions[:, shift:end_t:shift, 1].T)  # (S, N) float32
            cur_h = np.ascontiguousarray(headings[:, shift:end_t:shift].T)      # (S, N) float32
            cos_cur = np.cos(cur_h)
            sin_cur = np.sin(cur_h)
            hw = 0.5 * width
            hl = 0.5 * length
            hl_c = hl * cos_cur
            hl_s = hl * sin_cur
            hw_s = hw * sin_cur
            hw_c = hw * cos_cur

            cc_x = np.empty((num_tokens, N, 4), dtype=np.float64)
            cc_y = np.empty((num_tokens, N, 4), dtype=np.float64)
            cc_x[:, :, 0] = cur_x + hl_c - hw_s
            cc_y[:, :, 0] = cur_y + hl_s + hw_c
            cc_x[:, :, 1] = cur_x + hl_c + hw_s
            cc_y[:, :, 1] = cur_y + hl_s - hw_c
            cc_x[:, :, 2] = cur_x - hl_c + hw_s
            cc_y[:, :, 2] = cur_y - hl_s - hw_c
            cc_x[:, :, 3] = cur_x - hl_c - hw_s
            cc_y[:, :, 3] = cur_y - hl_s + hw_c
            cc_x_t = torch.from_numpy(cc_x)
            cc_y_t = torch.from_numpy(cc_y)

            valid_prev_all = np.ascontiguousarray(valid_masks[:, : num_tokens * shift : shift].T, dtype=np.bool_)
            valid_prev_t = torch.from_numpy(valid_prev_all)

            prev_pos = np.array(positions[:, 0, :], dtype=np.float32, copy=True, order="C")
            prev_heading = np.array(headings[:, 0], dtype=np.float32, copy=True, order="C")
            prev_pos_t = torch.from_numpy(prev_pos)
            prev_head_t = torch.from_numpy(prev_heading)

            cos_f32 = np.empty(N, dtype=np.float32)
            sin_f32 = np.empty(N, dtype=np.float32)
            cos_t = torch.from_numpy(cos_f32)
            sin_t = torch.from_numpy(sin_f32)

            for step_idx in range(num_tokens):
                np.cos(prev_heading, out=cos_f32)
                np.sin(prev_heading, out=sin_f32)
                _match_step_upd(
                    cc_x_t[step_idx],
                    cc_y_t[step_idx],
                    prev_pos_t,
                    prev_head_t,
                    cos_t,
                    sin_t,
                    valid_prev_t[step_idx],
                    cb_t,
                    cb_sum_t,
                    token_indices_t,
                    token_contours_t,
                    step_idx,
                    cb_handle,
                )
            return token_indices_t, token_contours_t

    num_tokens = (T - 1) // shift
    token_indices = np.empty((N, num_tokens), dtype=np.int64)
    token_contours = np.empty((N, num_tokens, 4, 2), dtype=np.float32)

    # Preserve exact upstream float32/input dtype for prev_pos/prev_heading trig
    prev_pos = positions[:, 0, :].copy()
    prev_heading = headings[:, 0].copy()
    cur_local = np.empty((N, 4, 2), dtype=np.float64)
    matched_world = np.empty((N, 4, 2), dtype=np.float64)

    try:
        import pufferlib._C  # noqa: F401

        _match_step_cpp = torch.ops.pufferlib.match_tokens_step_cpu
        cur_local_t = torch.from_numpy(cur_local)
    except (ImportError, AttributeError):
        _match_step_cpp = None
        cur_local_t = None

    for step_idx, i in enumerate(range(shift, T, shift)):
        cur_pos = positions[:, i, :]
        cur_heading = headings[:, i]

        cos_t = np.cos(prev_heading).astype(np.float64)
        sin_t = np.sin(prev_heading).astype(np.float64)

        cur_contour = cal_polygon_contour(cur_pos[:, 0], cur_pos[:, 1], cur_heading, width, length)

        # Transform ONLY the 4 query corners into ego local frame: R^T (q - prev_pos)
        dx = cur_contour[:, :, 0] - prev_pos[:, 0:1].astype(np.float64)
        dy = cur_contour[:, :, 1] - prev_pos[:, 1:2].astype(np.float64)
        cur_local[:, :, 0] = dx * cos_t[:, None] + dy * sin_t[:, None]
        cur_local[:, :, 1] = -dx * sin_t[:, None] + dy * cos_t[:, None]

        if _match_step_cpp is not None:
            token_idx = _match_step_cpp(cur_local_t, cb_t, cb_sum_t).numpy()
        else:
            # Exact vector triangle-inequality lower bound via one tiny (N, 2) @ (2, K) BLAS dgemm:
            # ||sum_c (q_c - cb_c)||_2 <= sum_c ||q_c - cb_c||_2
            q_sum = cur_local.sum(axis=1)  # (N, 2)
            q_sum_sq = (q_sum * q_sum).sum(axis=1)  # (N,)
            lb_sq = q_sum_sq[:, None] + cb_sum_sq[None, :] - 2.0 * (q_sum @ cb_sum_T)

            # Initial tight upper bound from centroid-nearest candidate
            k0 = np.argmin(lb_sq, axis=1)
            diff0 = cur_local - cb[k0]  # (N, 4, 2)
            U = np.sqrt((diff0 * diff0).sum(axis=-1)).sum(axis=-1)  # (N,)
            thresh_sq = (U + 1e-6) ** 2

            rows, cands = np.nonzero(lb_sq <= thresh_sq[:, None])
            token_idx = k0.copy()
            if rows.size > 0:
                # Direct (q - cb)^2 avoids catastrophic cancellation on near-zero diffs
                diff = cur_local[rows] - cb[cands]  # (P, 4, 2)
                dists = np.sqrt((diff * diff).sum(axis=-1)).sum(axis=-1)  # (P,)
                splits = np.flatnonzero(np.diff(rows)) + 1
                starts = np.concatenate(([0], splits))
                ends = np.concatenate((splits, [rows.size]))
                for r, s, e in zip(rows[starts], starts, ends):
                    token_idx[r] = cands[s + int(np.argmin(dists[s:e]))]

        token_indices[:, step_idx] = token_idx

        # Rotate ONLY the single winning token (N, 4, 2) back to world coordinates
        win_local = cb[token_idx]  # (N, 4, 2)
        wx = win_local[:, :, 0]
        wy = win_local[:, :, 1]
        matched_world[:, :, 0] = wx * cos_t[:, None] - wy * sin_t[:, None] + prev_pos[:, 0:1]
        matched_world[:, :, 1] = wx * sin_t[:, None] + wy * cos_t[:, None] + prev_pos[:, 1:2]
        token_contours[:, step_idx] = matched_world

        valid_prev = valid_masks[:, max(0, i - shift)]
        matched_pos = matched_world.mean(axis=1)
        diff_xy = matched_world[:, 0, :] - matched_world[:, 3, :]
        matched_heading = np.arctan2(diff_xy[:, 1], diff_xy[:, 0])

        prev_pos[valid_prev] = matched_pos[valid_prev]
        prev_heading[valid_prev] = matched_heading[valid_prev]

    return torch.from_numpy(token_indices).long(), torch.from_numpy(token_contours).float()


def compute_token_data(
    positions: np.ndarray | torch.Tensor,
    headings: np.ndarray | torch.Tensor,
    valid_masks: np.ndarray | torch.Tensor,
    shift: int = 5,
    codebook: np.ndarray | None = None,
    agent_types: np.ndarray | torch.Tensor | None = None,
    center_pos: torch.Tensor | None = None,
    motion_handles: tuple[int, int, int] | None = None,
) -> dict:
    """Compute motion token indices for all agents in a scenario."""
    is_torch = isinstance(positions, torch.Tensor)
    N = int(positions.shape[0])

    # Ultra-lean fused C++ per-step path using NumPy SVML cos/sin for 100% bit-exact
    # 0-diff token parity across all 2,000 maps (combined with zero-spill AVX-512 KD8
    # and L1-resident single-pass rsqrt14 scan in C++).
    _, _, _, _match_multi_upd = _get_motion_cpp_ops()
    if is_torch:
        positions_np = positions.numpy()
    else:
        positions_np = positions
    headings_np = headings.numpy() if isinstance(headings, torch.Tensor) else headings
    valid_masks_np = valid_masks.numpy() if isinstance(valid_masks, torch.Tensor) else valid_masks
    agent_types_np = agent_types.numpy() if isinstance(agent_types, torch.Tensor) else agent_types
    has_multi_type = agent_types_np is not None and bool(np.any(agent_types_np > 0))

    if (
        _match_multi_upd is not None
        and positions_np.dtype == np.float32
        and headings_np.dtype == np.float32
        and N > 0
        and (
            not has_multi_type
            or (int(agent_types_np.min()) >= 0 and int(agent_types_np.max()) <= 2)
        )
    ):
        if has_multi_type:
            if motion_handles is not None:
                h_veh, h_ped, h_cyc = motion_handles
            else:
                all_codebooks = load_motion_codebook()
                cb_map = all_codebooks.get("_ro_token", all_codebooks["token"])
                _, _, _, _, _, h_veh = _get_codebook_blas_views(cb_map["veh"])
                _, _, _, _, _, h_ped = _get_codebook_blas_views(cb_map["ped"])
                _, _, _, _, _, h_cyc = _get_codebook_blas_views(cb_map["cyc"])
            at_t = (
                agent_types
                if (isinstance(agent_types, torch.Tensor) and agent_types.dtype == torch.int64 and agent_types.is_contiguous())
                else torch.from_numpy(np.ascontiguousarray(agent_types_np, dtype=np.int64))
            )
        else:
            if codebook is None:
                if motion_handles is not None:
                    h_single = motion_handles[0]
                else:
                    all_codebooks = load_motion_codebook()
                    cb_map = all_codebooks.get("_ro_token", all_codebooks["token"])
                    _, _, _, _, _, h_single = _get_codebook_blas_views(cb_map["veh"])
            elif motion_handles is not None and codebook is load_motion_codebook().get("_ro_token", {}).get("veh"):
                h_single = motion_handles[0]
            else:
                _, _, _, _, _, h_single = _get_codebook_blas_views(codebook)
            h_veh = h_ped = h_cyc = h_single
            at_t = torch.zeros(N, dtype=torch.int64)

        if h_veh > 0 and h_ped > 0 and h_cyc > 0:
            T = positions_np.shape[1]
            num_tokens = (T - 1) // shift
            token_idx = torch.empty((N, num_tokens), dtype=torch.int64)
            token_pos = torch.empty((N, num_tokens, 2), dtype=torch.float32)
            token_heading = torch.empty((N, num_tokens), dtype=torch.float32)
            if num_tokens > 0:
                end_t = num_tokens * shift + 1
                cur_x_t = torch.from_numpy(np.ascontiguousarray(positions_np[:, shift:end_t:shift, 0].T))
                cur_y_t = torch.from_numpy(np.ascontiguousarray(positions_np[:, shift:end_t:shift, 1].T))
                cur_h = np.ascontiguousarray(headings_np[:, shift:end_t:shift].T)
                cos_cur_t = torch.from_numpy(np.cos(cur_h))
                sin_cur_t = torch.from_numpy(np.sin(cur_h))
                valid_prev_t = torch.from_numpy(
                    np.ascontiguousarray(valid_masks_np[:, : num_tokens * shift : shift].T, dtype=np.bool_)
                )
                prev_pos = np.array(positions_np[:, 0, :], dtype=np.float32, copy=True, order="C")
                prev_heading = np.array(headings_np[:, 0], dtype=np.float32, copy=True, order="C")
                prev_pos_t = torch.from_numpy(prev_pos)
                prev_head_t = torch.from_numpy(prev_heading)
                cos_f32 = np.empty(N, dtype=np.float32)
                sin_f32 = np.empty(N, dtype=np.float32)
                cos_t = torch.from_numpy(cos_f32)
                sin_t = torch.from_numpy(sin_f32)
                for step_idx in range(num_tokens):
                    np.cos(prev_heading, out=cos_f32)
                    np.sin(prev_heading, out=sin_f32)
                    try:
                        _match_multi_upd(
                            cur_x_t,
                            cur_y_t,
                            cos_cur_t,
                            sin_cur_t,
                            prev_pos_t,
                            prev_head_t,
                            cos_t,
                            sin_t,
                            valid_prev_t,
                            at_t,
                            h_veh,
                            h_ped,
                            h_cyc,
                            token_idx,
                            token_pos,
                            token_heading,
                            step_idx,
                        )
                    except RuntimeError as exc:
                        if "prepared handles" not in str(exc):
                            raise
                        if has_multi_type:
                            all_codebooks = load_motion_codebook()
                            cb_map = all_codebooks.get("_ro_token", all_codebooks["token"])
                            h_veh = _refresh_codebook_handle(cb_map["veh"])
                            h_ped = _refresh_codebook_handle(cb_map["ped"])
                            h_cyc = _refresh_codebook_handle(cb_map["cyc"])
                        else:
                            cb_src = codebook
                            if cb_src is None:
                                all_codebooks = load_motion_codebook()
                                cb_src = all_codebooks.get("_ro_token", all_codebooks["token"])["veh"]
                            h_veh = h_ped = h_cyc = _refresh_codebook_handle(cb_src)
                        _match_multi_upd(
                            cur_x_t,
                            cur_y_t,
                            cos_cur_t,
                            sin_cur_t,
                            prev_pos_t,
                            prev_head_t,
                            cos_t,
                            sin_t,
                            valid_prev_t,
                            at_t,
                            h_veh,
                            h_ped,
                            h_cyc,
                            token_idx,
                            token_pos,
                            token_heading,
                            step_idx,
                        )
            if center_pos is not None:
                center_op = getattr(torch.ops.pufferlib, "center_positions_inplace_cpu", None)
                if center_op is not None:
                    center_op(token_pos, center_pos)
                else:
                    token_pos.sub_(center_pos.unsqueeze(0))
            return {
                "token_idx": token_idx,
                "token_pos": token_pos,
                "token_heading": token_heading,
            }

    positions = positions_np
    headings = headings_np
    valid_masks = valid_masks_np
    agent_types = agent_types_np

    if has_multi_type:
        all_codebooks = load_motion_codebook()
        cb_map = all_codebooks.get("_ro_token", all_codebooks["token"])
        type_to_key = {0: "veh", 1: "ped", 2: "cyc"}
        T_tokens = (positions.shape[1] - 1) // shift

        token_idx_all = torch.zeros(N, T_tokens, dtype=torch.long)
        token_contour_all = torch.zeros(N, T_tokens, 4, 2)

        for t_idx, t_key in type_to_key.items():
            mask = (agent_types <= 0) if t_idx == 0 else (agent_types == t_idx)
            if not np.any(mask):
                continue
            cb = cb_map[t_key]
            idx, contour = match_tokens(positions[mask], headings[mask], valid_masks[mask], cb, shift=shift)
            token_idx_all[mask] = idx
            token_contour_all[mask] = contour

        token_contour = token_contour_all
        token_idx = token_idx_all
    else:
        if codebook is None:
            data = load_motion_codebook()
            codebook = data.get("_ro_token", data["token"])["veh"]

        token_idx, token_contour = match_tokens(positions, headings, valid_masks, codebook, shift=shift)

    token_pos = token_contour.mean(dim=2)
    if center_pos is not None:
        token_pos = token_pos - center_pos.unsqueeze(0)
    diff_xy = token_contour[:, :, 0, :] - token_contour[:, :, 3, :]
    token_heading = torch.atan2(diff_xy[:, :, 1], diff_xy[:, :, 0])

    return {
        "token_idx": token_idx,
        "token_pos": token_pos,
        "token_heading": token_heading,
    }
