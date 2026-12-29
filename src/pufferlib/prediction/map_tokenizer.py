# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Map tokenizer: converts raw road polylines into pt_token format.

Vectorized polyline interpolation and BLAS codebook matching (algo_exact).
"""

import pickle
from pathlib import Path

import numpy as np
import torch


_TOKENS_DIR = Path(__file__).parent / "smart" / "tokens"
_MAP_TOKEN_PATH = _TOKENS_DIR / "map_traj_token5.pkl"
_MAP_CB_CACHE: dict[str, dict] = {}

_MAP_CPP_PROBED = False
_INTERP_BATCH_OP = None
_PREPARE_MAP_CB_OP = None
_MATCH_MAP_OP = None
_MATCH_MAP_LOCAL_OP = None
_TOKENIZE_PREPACKED_OP = None
_ZERO_CENTER_F32 = torch.zeros(2, dtype=torch.float32)


def _get_map_cpp_ops():
    global _MAP_CPP_PROBED, _INTERP_BATCH_OP, _PREPARE_MAP_CB_OP, _MATCH_MAP_OP, _MATCH_MAP_LOCAL_OP, _TOKENIZE_PREPACKED_OP
    if not _MAP_CPP_PROBED:
        _MAP_CPP_PROBED = True
        try:
            import pufferlib._C  # noqa: F401

            _INTERP_BATCH_OP = getattr(torch.ops.pufferlib, "interpolate_polylines_batch", None)
            _PREPARE_MAP_CB_OP = getattr(torch.ops.pufferlib, "prepare_map_codebook_cpu", None)
            _MATCH_MAP_OP = getattr(torch.ops.pufferlib, "match_map_tokens_cpu", None)
            _MATCH_MAP_LOCAL_OP = getattr(torch.ops.pufferlib, "match_map_tokens_local_cpu", None)
            _TOKENIZE_PREPACKED_OP = getattr(torch.ops.pufferlib, "interp_roads_prepacked_pt0_cpu", None)
        except (ImportError, AttributeError):
            pass
    return _INTERP_BATCH_OP, _PREPARE_MAP_CB_OP, _MATCH_MAP_OP, _MATCH_MAP_LOCAL_OP, _TOKENIZE_PREPACKED_OP


def load_map_codebook(path: str | None = None) -> dict:
    """Load the map token codebook (1024 templates, cached per path)."""
    if path is None:
        path = str(_MAP_TOKEN_PATH)
    cached = _MAP_CB_CACHE.get(path)
    if cached is not None:
        return cached
    with open(path, "rb") as f:
        raw = pickle.load(f)
    traj_src = raw["traj_src"]  # numpy (1024, 11, 2)

    indices = np.linspace(0, traj_src.shape[1] - 1, num=3, dtype=np.int64)
    sample_pt_np = np.ascontiguousarray(traj_src[:, indices], dtype=np.float32)  # (1024, 3, 2)
    sample_pt = torch.from_numpy(sample_pt_np)

    traj_end_theta = np.arctan2(
        traj_src[:, -1, 1] - traj_src[:, -2, 1],
        traj_src[:, -1, 0] - traj_src[:, -2, 0],
    )

    # Float64 BLAS views eliminate float32 catastrophic cancellation in ||t - c||^2
    sample_flat_f64 = np.ascontiguousarray(sample_pt_np.reshape(sample_pt_np.shape[0], -1), dtype=np.float64)
    sample_flat_T_f64 = np.ascontiguousarray(sample_flat_f64.T)  # (6, 1024)
    sample_sq_f64 = np.ascontiguousarray((sample_flat_f64 * sample_flat_f64).sum(axis=1))  # (1024,)

    sample_flat_f64_t = torch.from_numpy(sample_flat_f64)
    sample_sq_f64_t = torch.from_numpy(sample_sq_f64)
    _, prep_cb_op, _, _, _ = _get_map_cpp_ops()
    map_cb_handle = -1
    if prep_cb_op is not None and sample_flat_f64.shape[0] > 0:
        map_cb_handle = int(prep_cb_op(sample_flat_f64_t, sample_sq_f64_t))

    result = {
        "traj_src": torch.from_numpy(traj_src).float(),
        "sample_pt": sample_pt,
        "traj_end_theta": torch.from_numpy(traj_end_theta).float(),
        "_sample_flat_f64": sample_flat_f64,
        "_sample_flat_T_f64": sample_flat_T_f64,
        "_sample_sq_f64": sample_sq_f64,
        "_sample_flat_f64_t": sample_flat_f64_t,
        "_sample_sq_f64_t": sample_sq_f64_t,
        "_map_cb_handle": map_cb_handle,
    }
    _MAP_CB_CACHE[path] = result
    return result


def _interpolate_polyline_np(px: np.ndarray, py: np.ndarray, distance: float = 0.5, split_distance: float = 5.0):
    """Fast numpy polyline interpolation returning (K, 3, 3) float32 or None."""
    n_pts = px.shape[0]
    if n_pts < 2:
        return None

    dx = np.diff(px)
    dy = np.diff(py)
    segment_lengths = np.sqrt(dx * dx + dy * dy)
    headings = np.arctan2(dy, dx)

    should_split = segment_lengths > 10.0
    if segment_lengths.shape[0] > 1:
        dh = np.abs(headings[1:] - headings[:-1])
        dh = np.minimum(dh, 2.0 * np.pi - dh)
        should_split[1:] |= (segment_lengths[1:] > 3.0) & (dh > 0.1)

    split_indices = np.flatnonzero(should_split)
    if split_indices.size == 0:
        seg_ranges = ((0, n_pts),)
    else:
        seg_ranges = []
        start = 0
        for si in split_indices:
            si_int = int(si)
            if si_int + 1 - start >= 2:
                seg_ranges.append((start, si_int + 1))
            start = si_int + 1
        if n_pts - start >= 2:
            seg_ranges.append((start, n_pts))
        if not seg_ranges:
            return None

    if not (np.isfinite(distance) and distance > 0.0):
        raise ValueError(f"distance must be finite and > 0, got {distance}")
    if not (np.isfinite(split_distance) and split_distance > 0.0):
        raise ValueError(f"split_distance must be finite and > 0, got {split_distance}")
    ratio = split_distance / distance
    if not np.isfinite(ratio) or int(ratio) < 2:
        raise ValueError(f"split_distance / distance must be finite and >= 2, got {ratio}")
    polyline_size = int(ratio)
    multi_polylines_list = []

    for s0, s1 in seg_ranges:
        if not (np.all(np.isfinite(px[s0:s1])) and np.all(np.isfinite(py[s0:s1]))):
            continue
        seglens = segment_lengths[s0 : s1 - 1]
        dist_along = np.empty(s1 - s0, dtype=np.float64)
        dist_along[0] = 0.0
        np.cumsum(seglens, dtype=np.float64, out=dist_along[1:])
        total_d = float(dist_along[-1])
        if not np.isfinite(total_d) or total_d < 0.01:
            continue

        new_dist = np.arange(0.0, total_d, distance)
        if new_dist.size >= 2 and (total_d - float(new_dist[-1])) < 1e-6 * distance:
            new_dist = new_dist.copy()
            new_dist[-1] = total_d
        else:
            new_dist = np.append(new_dist, total_d)

        new_x = np.interp(new_dist, dist_along, px[s0:s1]).astype(np.float32)
        new_y = np.interp(new_dist, dist_along, py[s0:s1]).astype(np.float32)

        m = new_x.shape[0]
        if m < 2:
            continue
        heading = np.empty(m, dtype=np.float32)
        dy_t = torch.from_numpy(new_y[1:] - new_y[:-1])
        dx_t = torch.from_numpy(new_x[1:] - new_x[:-1])
        heading[:-1] = torch.atan2(dy_t, dx_t).numpy()
        if m >= 3 and dx_t[-1].item() == 0.0 and dy_t[-1].item() == 0.0:
            heading[-2] = heading[-3]
        heading[-1] = heading[-2]

        poly = np.empty((m, 3), dtype=np.float32)
        poly[:, 0] = new_x
        poly[:, 1] = new_y
        poly[:, 2] = heading

        if m >= polyline_size + 1:
            num_full = (m - (polyline_size + 1)) // polyline_size + 1
            base = np.arange(num_full) * polyline_size
            idx = base[:, None] + np.array([0, polyline_size // 2, polyline_size], dtype=np.int64)
            multi_polylines_list.append(poly[idx])
            remainder_start = num_full * polyline_size
        else:
            remainder_start = 0

        rem_len = m - remainder_start
        if rem_len >= 3:
            rem_idx = np.linspace(0, rem_len - 1, num=3, dtype=np.int64) + remainder_start
            multi_polylines_list.append(poly[rem_idx][None, :, :])

    if not multi_polylines_list:
        return None
    if len(multi_polylines_list) == 1:
        return multi_polylines_list[0]
    return np.concatenate(multi_polylines_list, axis=0)


def interpolate_polyline(points_xy, distance=0.5, split_distance=5.0):
    """Interpolate a polyline to uniform spacing and split into chunks (vectorized)."""
    pts = np.asarray(points_xy)
    if pts.shape[0] < 2:
        return None
    out = _interpolate_polyline_np(pts[:, 0], pts[:, 1], distance=distance, split_distance=split_distance)
    return None if out is None else torch.from_numpy(out)


def tokenize_roads_prepacked(
    px_cat: torch.Tensor,
    py_cat: torch.Tensor,
    offsets: torch.Tensor,
    road_types: torch.Tensor,
    pl_types: torch.Tensor,
    map_codebook: dict,
    center_pos: torch.Tensor | None = None,
    include_edge_index: bool = True,
) -> dict:
    """Tokenize pre-concatenated road polylines directly in C++ (zero Python dict/concat overhead)."""
    polygon_idx = int(road_types.shape[0])
    if polygon_idx == 0:
        res = _empty_pt_token()
        if center_pos is not None:
            res["pt_token"]["position"][:, :2] -= center_pos
            res["map_save"]["traj_pos"] -= center_pos.unsqueeze(0)
        if not include_edge_index:
            res["pt_token"]["traj_pos"] = res["map_save"]["traj_pos"]
            res["pt_token"]["polygon_idx"] = res["token2pl_edge_index"][1]
            return {"pt_token": res["pt_token"]}
        return res

    interp_op, _, _, match_map_local_op, interp_pt0_op = _get_map_cpp_ops()
    if interp_pt0_op is not None and match_map_local_op is not None:
        sample_flat_f64_t = map_codebook.get("_sample_flat_f64_t")
        sample_sq_f64_t = map_codebook.get("_sample_sq_f64_t")
        map_cb_handle = int(map_codebook.get("_map_cb_handle", -1))
        if sample_flat_f64_t is None or sample_sq_f64_t is None:
            sample_flat_f64 = np.ascontiguousarray(map_codebook["sample_pt"].numpy().reshape(-1, 6), dtype=np.float64)
            sample_sq_f64 = np.ascontiguousarray((sample_flat_f64 * sample_flat_f64).sum(axis=1))
            sample_flat_f64_t = torch.from_numpy(sample_flat_f64)
            sample_sq_f64_t = torch.from_numpy(sample_sq_f64)
        cp = center_pos if center_pos is not None else _ZERO_CENTER_F32
        (
            position,
            traj_theta,
            raw_xy,
            all_types,
            all_pl_types,
            traj_pos,
            all_pl_indices,
            pt_pred_mask,
            pt_target_mask,
        ) = interp_pt0_op(px_cat, py_cat, offsets, road_types, pl_types, cp, 0.5, 5.0)
        M = int(traj_theta.shape[0])
        if M == 0:
            res = _empty_pt_token()
            if center_pos is not None:
                res["pt_token"]["position"][:, :2] -= center_pos
                res["map_save"]["traj_pos"] -= center_pos.unsqueeze(0)
            if not include_edge_index:
                res["pt_token"]["traj_pos"] = res["map_save"]["traj_pos"]
                res["pt_token"]["polygon_idx"] = res["token2pl_edge_index"][1]
                return {"pt_token": res["pt_token"]}
            return res
        # Vectorized NumPy SVML cos/sin (0 OpenMP overhead, 100% bit-exact with R11)
        ori_np = traj_theta.numpy()
        cos_t = torch.from_numpy(np.cos(ori_np))
        sin_t = torch.from_numpy(np.sin(ori_np))
        token_idx = match_map_local_op(
            raw_xy, cos_t, sin_t, sample_flat_f64_t, sample_sq_f64_t, map_cb_handle
        )
        pt_token = {
            "position": position,
            "orientation": traj_theta,
            "token_idx": token_idx,
            "type": all_types,
            "pl_type": all_pl_types,
            "side": torch.zeros(M, dtype=torch.long),
            "num_nodes": M,
            "pt_valid_mask": torch.ones(M, dtype=torch.bool),
            "pt_pred_mask": pt_pred_mask,
            "pt_target_mask": pt_target_mask,
        }
        if not include_edge_index:
            pt_token["traj_pos"] = traj_pos
            pt_token["polygon_idx"] = all_pl_indices
            return {"pt_token": pt_token}
        return {
            "pt_token": pt_token,
            "map_save": {
                "traj_pos": traj_pos,
                "traj_theta": traj_theta,
            },
            "token2pl_edge_index": torch.stack([torch.arange(M), all_pl_indices], dim=0),
            "map_polygon": {
                "type": torch.zeros(polygon_idx, dtype=torch.long),
                "num_nodes": polygon_idx,
            },
        }

    chunks_t, counts_t = interp_op(px_cat, py_cat, offsets, 0.5, 5.0)
    if chunks_t.shape[0] == 0:
        res = _empty_pt_token()
        if center_pos is not None:
            res["pt_token"]["position"][:, :2] -= center_pos
            res["map_save"]["traj_pos"] -= center_pos.unsqueeze(0)
        if not include_edge_index:
            res["pt_token"]["traj_pos"] = res["map_save"]["traj_pos"]
            res["pt_token"]["polygon_idx"] = res["token2pl_edge_index"][1]
            return {"pt_token": res["pt_token"]}
        return res

    chunks_np = chunks_t.numpy()
    counts_np = counts_t.numpy()
    all_types = torch.from_numpy(np.repeat(road_types.numpy(), counts_np))
    all_pl_types = torch.from_numpy(np.repeat(pl_types.numpy(), counts_np))
    all_pl_indices = torch.from_numpy(np.repeat(np.arange(polygon_idx, dtype=np.int64), counts_np))
    res = _finalize_tokenized_roads(
        chunks_np, all_types, all_pl_types, all_pl_indices, polygon_idx, map_codebook, True, chunks_t=chunks_t
    )
    if center_pos is not None:
        res["pt_token"]["position"][:, :2] -= center_pos
        res["map_save"]["traj_pos"] -= center_pos.unsqueeze(0)
    if not include_edge_index:
        res["pt_token"]["traj_pos"] = res["map_save"]["traj_pos"]
        res["pt_token"]["polygon_idx"] = res["token2pl_edge_index"][1]
        return {"pt_token": res["pt_token"]}
    return res


def _finalize_tokenized_roads(
    chunks_np: np.ndarray,
    all_types: torch.Tensor,
    all_pl_types: torch.Tensor,
    all_pl_indices: torch.Tensor,
    polygon_idx: int,
    map_codebook: dict,
    use_cpp: bool,
    chunks_t: torch.Tensor | None = None,
) -> dict:
    sample_flat_f64_t = map_codebook.get("_sample_flat_f64_t")
    sample_sq_f64_t = map_codebook.get("_sample_sq_f64_t")
    sample_flat_T_f64 = map_codebook.get("_sample_flat_T_f64")
    sample_sq_f64 = map_codebook.get("_sample_sq_f64")
    map_cb_handle = int(map_codebook.get("_map_cb_handle", -1))
    if sample_flat_f64_t is None or sample_sq_f64_t is None or sample_flat_T_f64 is None or sample_sq_f64 is None:
        sample_flat_f64 = np.ascontiguousarray(map_codebook["sample_pt"].numpy().reshape(-1, 6), dtype=np.float64)
        sample_flat_T_f64 = np.ascontiguousarray(sample_flat_f64.T)
        sample_sq_f64 = np.ascontiguousarray((sample_flat_f64 * sample_flat_f64).sum(axis=1))
        sample_flat_f64_t = torch.from_numpy(sample_flat_f64)
        sample_sq_f64_t = torch.from_numpy(sample_sq_f64)

    M = chunks_np.shape[0]
    traj_pos_np = chunks_np[:, :, :2]  # (M, 3, 2)
    traj_theta_np = np.ascontiguousarray(chunks_np[:, 0, 2])  # (M,)

    cos = np.cos(traj_theta_np)
    sin = np.sin(traj_theta_np)

    # Exact float64 distance minimization sum_{p=0..2} ||sample_pt - traj_pos_local||^2
    if use_cpp:
        _, _, match_map_op, match_map_local_op, _ = _get_map_cpp_ops()
        if match_map_local_op is not None and chunks_np.dtype == np.float32:
            ch_t = chunks_t if chunks_t is not None else torch.from_numpy(np.ascontiguousarray(chunks_np))
            token_idx = match_map_local_op(
                ch_t,
                torch.from_numpy(cos),
                torch.from_numpy(sin),
                sample_flat_f64_t,
                sample_sq_f64_t,
                map_cb_handle,
            )
        else:
            dx = traj_pos_np[:, :, 0] - traj_pos_np[:, 0:1, 0]
            dy = traj_pos_np[:, :, 1] - traj_pos_np[:, 0:1, 1]
            traj_flat_f64 = np.empty((M, 6), dtype=np.float64)
            traj_flat_f64[:, 0::2] = (dx * cos[:, None] + dy * sin[:, None]).astype(np.float64)
            traj_flat_f64[:, 1::2] = (-dx * sin[:, None] + dy * cos[:, None]).astype(np.float64)
            token_idx = match_map_op(
                torch.from_numpy(traj_flat_f64),
                sample_flat_f64_t,
                sample_sq_f64_t,
            )
    else:
        dx = traj_pos_np[:, :, 0] - traj_pos_np[:, 0:1, 0]
        dy = traj_pos_np[:, :, 1] - traj_pos_np[:, 0:1, 1]
        traj_flat_f64 = np.empty((M, 6), dtype=np.float64)
        traj_flat_f64[:, 0::2] = (dx * cos[:, None] + dy * sin[:, None]).astype(np.float64)
        traj_flat_f64[:, 1::2] = (-dx * sin[:, None] + dy * cos[:, None]).astype(np.float64)
        scores = sample_sq_f64[None, :] - 2.0 * (traj_flat_f64 @ sample_flat_T_f64)
        token_idx = torch.from_numpy(np.argmin(scores, axis=1).astype(np.int64))

    position_np = np.zeros((M, 3), dtype=np.float32)
    position_np[:, :2] = traj_pos_np[:, 0, :]
    position = torch.from_numpy(position_np)

    traj_pos = torch.from_numpy(np.ascontiguousarray(traj_pos_np))
    traj_theta = torch.from_numpy(np.ascontiguousarray(traj_theta_np))

    same_polyline = all_pl_indices[:-1] == all_pl_indices[1:]
    pt_valid_mask = torch.ones(M, dtype=torch.bool)
    pt_pred_mask = torch.zeros(M, dtype=torch.bool)
    pt_target_mask = torch.zeros(M, dtype=torch.bool)
    pt_pred_mask[:-1] = same_polyline
    pt_target_mask[1:] = same_polyline

    num_polygons = polygon_idx
    token2pl = torch.stack([torch.arange(M), all_pl_indices], dim=0)

    return {
        "pt_token": {
            "position": position,
            "orientation": traj_theta,
            "token_idx": token_idx,
            "type": all_types,
            "pl_type": all_pl_types,
            "side": torch.zeros(M, dtype=torch.long),
            "num_nodes": M,
            "pt_valid_mask": pt_valid_mask,
            "pt_pred_mask": pt_pred_mask,
            "pt_target_mask": pt_target_mask,
        },
        "map_save": {
            "traj_pos": traj_pos,
            "traj_theta": traj_theta,
        },
        "token2pl_edge_index": token2pl,
        "map_polygon": {
            "type": torch.zeros(num_polygons, dtype=torch.long),
            "num_nodes": num_polygons,
        },
    }


def tokenize_roads(roads: list[dict], map_codebook: dict) -> dict:
    """Tokenize road polylines from binary reader into pt_token format."""
    ALLOWED_ROAD_TYPES = {4, 5, 6, 8}
    road_type_to_pl_type = {4: 0, 5: 1, 6: 2, 8: 3}

    px_list = []
    py_list = []
    road_types_all = []
    pl_types_all = []
    lengths = []
    for road in roads:
        road_type = road.get("type", 4)
        if road_type not in ALLOWED_ROAD_TYPES:
            continue
        px_r = np.asarray(road["polyline_x"], dtype=np.float32)
        py_r = np.asarray(road["polyline_y"], dtype=np.float32)
        px_list.append(px_r)
        py_list.append(py_r)
        lengths.append(px_r.shape[0])
        road_types_all.append(min(road_type, 16))
        pl_types_all.append(road_type_to_pl_type.get(road_type, 0))

    polygon_idx = len(lengths)
    if polygon_idx == 0:
        return _empty_pt_token()

    try:
        import pufferlib._C  # noqa: F401

        _batch_interp = torch.ops.pufferlib.interpolate_polylines_batch
    except (ImportError, AttributeError):
        _batch_interp = None

    if _batch_interp is not None:
        offsets_np = np.empty(polygon_idx + 1, dtype=np.int64)
        offsets_np[0] = 0
        np.cumsum(lengths, dtype=np.int64, out=offsets_np[1:])
        px_cat = np.concatenate(px_list) if offsets_np[-1] > 0 else np.empty(0, dtype=np.float32)
        py_cat = np.concatenate(py_list) if offsets_np[-1] > 0 else np.empty(0, dtype=np.float32)
        chunks_t, counts_t = _batch_interp(
            torch.from_numpy(px_cat),
            torch.from_numpy(py_cat),
            torch.from_numpy(offsets_np),
            0.5,
            5.0,
        )
        if chunks_t.shape[0] == 0:
            return _empty_pt_token()
        chunks_np = chunks_t.numpy()
        counts_np = counts_t.numpy()
        all_types = torch.from_numpy(np.repeat(np.asarray(road_types_all, dtype=np.int64), counts_np))
        all_pl_types = torch.from_numpy(np.repeat(np.asarray(pl_types_all, dtype=np.int64), counts_np))
        all_pl_indices = torch.from_numpy(np.repeat(np.arange(polygon_idx, dtype=np.int64), counts_np))
    else:
        all_chunks = []
        chunk_counts = []
        road_types_kept = []
        pl_types_kept = []
        pl_indices_kept = []
        for idx_r in range(polygon_idx):
            chunks = _interpolate_polyline_np(px_list[idx_r], py_list[idx_r])
            if chunks is None:
                continue
            all_chunks.append(chunks)
            chunk_counts.append(chunks.shape[0])
            road_types_kept.append(road_types_all[idx_r])
            pl_types_kept.append(pl_types_all[idx_r])
            pl_indices_kept.append(idx_r)

        if not all_chunks:
            return _empty_pt_token()

        chunks_np = np.concatenate(all_chunks, axis=0)  # (M, 3, 3) float32
        counts_np = np.asarray(chunk_counts, dtype=np.int64)
        all_types = torch.from_numpy(np.repeat(np.asarray(road_types_kept, dtype=np.int64), counts_np))
        all_pl_types = torch.from_numpy(np.repeat(np.asarray(pl_types_kept, dtype=np.int64), counts_np))
        all_pl_indices = torch.from_numpy(np.repeat(np.asarray(pl_indices_kept, dtype=np.int64), counts_np))

    return _finalize_tokenized_roads(
        chunks_np, all_types, all_pl_types, all_pl_indices, polygon_idx, map_codebook, _batch_interp is not None
    )


def _empty_pt_token():
    """Return empty pt_token structure when no road data is available."""
    return {
        "pt_token": {
            "position": torch.zeros(1, 3),
            "orientation": torch.zeros(1),
            "token_idx": torch.zeros(1, dtype=torch.long),
            "type": torch.zeros(1, dtype=torch.long),
            "pl_type": torch.zeros(1, dtype=torch.long),
            "side": torch.zeros(1, dtype=torch.long),
            "num_nodes": 1,
            "pt_valid_mask": torch.ones(1, dtype=torch.bool),
            "pt_pred_mask": torch.zeros(1, dtype=torch.bool),
            "pt_target_mask": torch.zeros(1, dtype=torch.bool),
        },
        "map_save": {
            "traj_pos": torch.zeros(1, 3, 2),
            "traj_theta": torch.zeros(1),
        },
        "token2pl_edge_index": torch.zeros(2, 1, dtype=torch.long),
        "map_polygon": {
            "type": torch.zeros(1, dtype=torch.long),
            "num_nodes": 1,
        },
    }
