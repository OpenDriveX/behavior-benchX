"""Map-based metric features for WOSAC evaluation.

Adapted from Waymo Open Dataset:
https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/wdl_limited/sim_agents_metrics/map_metric_features.py
"""

import torch

from pufferlib.ocean.benchmark.geometry_utils import cross_product_2d, dot_product_2d, get_2d_box_corners


EXTREMELY_LARGE_DISTANCE = 1e10
OFFROAD_DISTANCE_THRESHOLD = 0.0
_C_OPS_LOADED = False
_PREPARE_BVH_POLY_CPU = None
_WOSAC_MAP_CPU = None
_WOSAC_MAP_BVH_CPU = None


def _load_c_ops():
    global _C_OPS_LOADED, _PREPARE_BVH_POLY_CPU, _WOSAC_MAP_CPU, _WOSAC_MAP_BVH_CPU
    if not _C_OPS_LOADED:
        _C_OPS_LOADED = True
        try:
            import pufferlib._C  # noqa: F401

            _PREPARE_BVH_POLY_CPU = getattr(torch.ops.pufferlib, "prepare_road_edge_bvh_from_polylines_cpu", None)
            _WOSAC_MAP_CPU = getattr(torch.ops.pufferlib, "wosac_distance_to_road_edge_cpu", None)
            _WOSAC_MAP_BVH_CPU = getattr(torch.ops.pufferlib, "wosac_distance_to_road_edge_bvh_cpu", None)
        except (ImportError, AttributeError):
            _PREPARE_BVH_POLY_CPU = None
            _WOSAC_MAP_CPU = None
            _WOSAC_MAP_BVH_CPU = None


def prepare_road_edge_bvh_only(
    polyline_x: torch.Tensor,
    polyline_y: torch.Tensor,
    polyline_lengths: torch.Tensor,
    cycle_tolerance: float = 1e-3,
) -> dict:
    """Fast CPU-only road-edge BVH builder skipping intermediate segment tensor materialization."""
    if (
        polyline_x.device.type == "cpu"
        and polyline_y.device.type == "cpu"
        and polyline_lengths.device.type == "cpu"
        and polyline_x.dtype == torch.float32
        and polyline_y.dtype == torch.float32
    ):
        _load_c_ops()
        if _PREPARE_BVH_POLY_CPU is not None:
            handle = int(_PREPARE_BVH_POLY_CPU(polyline_x, polyline_y, polyline_lengths, float(cycle_tolerance)))
            if handle < 0:
                return {"empty": True}
            return {
                "empty": False,
                "_bvh_only": True,
                "_bvh_handle": handle,
                "polyline_x": polyline_x,
                "polyline_y": polyline_y,
                "polyline_lengths": polyline_lengths,
                "cycle_tolerance": float(cycle_tolerance),
            }
    return prepare_road_edge_segments(polyline_x, polyline_y, polyline_lengths, cycle_tolerance=cycle_tolerance)


def prepare_road_edge_segments(
    polyline_x: torch.Tensor,
    polyline_y: torch.Tensor,
    polyline_lengths: torch.Tensor,
    cycle_tolerance: float = 1e-3,
) -> dict:
    """Precompute flat valid road-edge segments without padding or Python sync loops.

    Matches `_pad_polylines` + `_compute_signed_distance_to_polylines` boundary
    and cycle semantics exactly while eliminating padded dummy segments.
    """
    device = polyline_x.device
    lengths_long = polyline_lengths.to(dtype=torch.long, device=device)
    num_polylines = lengths_long.shape[0]
    poly_pts = torch.stack((polyline_x, polyline_y), dim=-1)
    num_pts = poly_pts.shape[0]

    seg_counts = (lengths_long - 1).clamp(min=0)
    total_segs = int(seg_counts.sum().item())
    if total_segs == 0 or num_polylines == 0:
        return {"empty": True}

    max_len = int(lengths_long.max().item())
    pt_starts = torch.empty(num_polylines, dtype=torch.long, device=device)
    pt_starts[0] = 0
    if num_polylines > 1:
        torch.cumsum(lengths_long[:-1], dim=0, out=pt_starts[1:])
    pt_ends = pt_starts + lengths_long

    seg_starts_off = torch.empty(num_polylines, dtype=torch.long, device=device)
    seg_starts_off[0] = 0
    if num_polylines > 1:
        torch.cumsum(seg_counts[:-1], dim=0, out=seg_starts_off[1:])

    seg_poly_id = torch.repeat_interleave(torch.arange(num_polylines, device=device), seg_counts)
    seg_idx = torch.arange(total_segs, device=device)
    seg_local = seg_idx - seg_starts_off[seg_poly_id]

    p0_idx = pt_starts[seg_poly_id] + seg_local
    xy_starts = poly_pts[p0_idx]          # (S, 2)
    xy_ends = poly_pts[p0_idx + 1]        # (S, 2)
    start_to_end = xy_ends - xy_starts    # (S, 2)
    dot_se_se = dot_product_2d(start_to_end, start_to_end)  # (S,)

    # Cycle check matching upstream padded tensor semantics
    has_enough = lengths_long >= 2
    first_pts = poly_pts[pt_starts.clamp(max=max(num_pts - 1, 0))]
    last_pts = poly_pts[(pt_ends - 1).clamp(min=0, max=max(num_pts - 1, 0))]
    is_cyclic_full = (
        (torch.linalg.norm(first_pts - last_pts, dim=-1) < cycle_tolerance)
        & has_enough
        & (lengths_long == max_len)
    )

    poly_seg_count = seg_counts[seg_poly_id]
    poly_first_seg = seg_starts_off[seg_poly_id]
    poly_last_seg = poly_first_seg + poly_seg_count - 1
    seg_cyclic = is_cyclic_full[seg_poly_id]

    is_first = seg_local == 0
    is_last = seg_local == (poly_seg_count - 1)

    prior_idx = torch.where(is_first, torch.where(seg_cyclic, poly_last_seg, seg_idx), seg_idx - 1)
    next_idx = torch.where(is_last, torch.where(seg_cyclic, poly_first_seg, seg_idx), seg_idx + 1)
    is_prior_valid = (~is_first) | seg_cyclic
    is_next_valid = (~is_last) | seg_cyclic

    is_convex_before = cross_product_2d(start_to_end[prior_idx], start_to_end) > 0.0
    is_convex_after = cross_product_2d(start_to_end, start_to_end[next_idx]) > 0.0

    bvh_handle = -1
    if device.type == "cpu" and xy_starts.dtype == torch.float32:
        try:
            import pufferlib._C  # noqa: F401

            bvh_handle = int(
                torch.ops.pufferlib.prepare_road_edge_bvh_cpu(
                    xy_starts,
                    start_to_end,
                    dot_se_se,
                    prior_idx,
                    next_idx,
                    is_prior_valid,
                    is_next_valid,
                    is_convex_before,
                    is_convex_after,
                )
            )
        except (ImportError, AttributeError):
            bvh_handle = -1

    return {
        "empty": False,
        "xy_starts": xy_starts,
        "start_to_end": start_to_end,
        "dot_se_se": dot_se_se,
        "prior_idx": prior_idx,
        "next_idx": next_idx,
        "is_prior_valid": is_prior_valid,
        "is_next_valid": is_next_valid,
        "is_convex_before": is_convex_before,
        "is_convex_after": is_convex_after,
        "_bvh_handle": bvh_handle,
    }


def _compute_signed_distance_to_flat_segments(
    xys: torch.Tensor,
    segs: dict,
    chunk_size: int = 8192,
) -> torch.Tensor:
    """Compute exact signed distances from points (P, 2) to precomputed flat segments.

    Finds closest segment via squared distance only, then evaluates exact cross-product
    signs ONLY for the winning segment (and its prior/next neighbor) per point.
    """
    num_points = xys.shape[0]
    if num_points == 0:
        return xys.new_empty((0,))
    if segs.get("empty", False):
        return xys.new_full((num_points,), EXTREMELY_LARGE_DISTANCE)

    xy_starts = segs["xy_starts"]          # (S, 2)
    start_to_end = segs["start_to_end"]    # (S, 2)
    dot_se_se = segs["dot_se_se"]          # (S,)
    prior_idx = segs["prior_idx"]
    next_idx = segs["next_idx"]
    is_prior_valid = segs["is_prior_valid"]
    is_next_valid = segs["is_next_valid"]
    is_convex_before = segs["is_convex_before"]
    is_convex_after = segs["is_convex_after"]

    # Fast exact C++ 2D Segment BVH on CPU (avoids O(P * S) dense tensor materialization)
    if xys.device.type == "cpu" and xys.dtype == torch.float32 and xy_starts.dtype == torch.float32:
        try:
            import pufferlib._C  # noqa: F401

            _sd_cpu = torch.ops.pufferlib.signed_distance_to_segments_cpu
        except (ImportError, AttributeError):
            _sd_cpu = None
        if _sd_cpu is not None:
            return _sd_cpu(
                xys,
                xy_starts,
                start_to_end,
                dot_se_se,
                prior_idx,
                next_idx,
                is_prior_valid,
                is_next_valid,
                is_convex_before,
                is_convex_after,
            )

    sx = xy_starts[:, 0].unsqueeze(0)      # (1, S)
    sy = xy_starts[:, 1].unsqueeze(0)      # (1, S)
    ex = start_to_end[:, 0].unsqueeze(0)   # (1, S)
    ey = start_to_end[:, 1].unsqueeze(0)   # (1, S)
    denom = dot_se_se.unsqueeze(0)         # (1, S)
    denom_nz = denom != 0.0

    num_segs = xy_starts.shape[0]
    # Keep working matrix (chunk * num_segs * 4B) <= ~16 MB
    eff_chunk = max(512, min(chunk_size, 4_000_000 // max(num_segs, 1)))
    out = xys.new_empty((num_points,))

    for p0 in range(0, num_points, eff_chunk):
        p1 = min(p0 + eff_chunk, num_points)
        pts = xys[p0:p1]  # (C, 2)
        c = p1 - p0

        spx = pts[:, 0:1] - sx             # (C, S)
        spy = pts[:, 1:2] - sy             # (C, S)
        dot_sp_se = spx * ex + spy * ey
        rel_t = torch.where(denom_nz, dot_sp_se / denom, torch.zeros_like(dot_sp_se))
        t_clamped = rel_t.clamp(0.0, 1.0)
        dx = spx - ex * t_clamped
        dy = spy - ey * t_clamped
        dist_2d_all = torch.sqrt(dx * dx + dy * dy)

        closest_idx = torch.argmin(dist_2d_all, dim=1)  # (C,)
        row_arange = torch.arange(c, device=xys.device)
        dist_2d = dist_2d_all[row_arange, closest_idx]
        rt_k = rel_t[row_arange, closest_idx]

        # Compute exact signs ONLY for the single winning segment k (and prior/next)
        sp_k = pts - xy_starts[closest_idx]
        n_k = torch.sign(cross_product_2d(sp_k, start_to_end[closest_idx]))

        p_idx = prior_idx[closest_idx]
        n_prior_k = torch.sign(cross_product_2d(pts - xy_starts[p_idx], start_to_end[p_idx]))

        nx_idx = next_idx[closest_idx]
        n_next_k = torch.sign(cross_product_2d(pts - xy_starts[nx_idx], start_to_end[nx_idx]))

        sign_if_before = torch.where(
            is_convex_before[closest_idx],
            torch.maximum(n_k, n_prior_k),
            torch.minimum(n_k, n_prior_k),
        )
        sign_if_after = torch.where(
            is_convex_after[closest_idx],
            torch.maximum(n_k, n_next_k),
            torch.minimum(n_k, n_next_k),
        )
        sign_k = torch.where(
            (rt_k < 0.0) & is_prior_valid[closest_idx],
            sign_if_before,
            torch.where((rt_k > 1.0) & is_next_valid[closest_idx], sign_if_after, n_k),
        )
        out[p0:p1] = sign_k * dist_2d

    return out


def compute_distance_to_road_edge_precomputed(
    center_x: torch.Tensor,
    center_y: torch.Tensor,
    length: torch.Tensor,
    width: torch.Tensor,
    heading: torch.Tensor,
    valid: torch.Tensor,
    segs: dict,
) -> torch.Tensor:
    """Compute signed distances to road edges for arbitrary leading shape (..., num_steps)."""
    lead_shape = center_x.shape
    if segs.get("empty", False):
        return torch.where(
            valid,
            center_x.new_full((), EXTREMELY_LARGE_DISTANCE),
            center_x.new_full((), -EXTREMELY_LARGE_DISTANCE),
        )

    # Fast CPU-only BVH handle path (no intermediate segment tensors)
    if segs.get("_bvh_only", False):
        if (
            center_x.device.type == "cpu"
            and center_y.device.type == "cpu"
            and length.device.type == "cpu"
            and width.device.type == "cpu"
            and heading.device.type == "cpu"
            and valid.device.type == "cpu"
            and center_x.dtype == torch.float32
            and center_y.dtype == torch.float32
            and length.dtype == torch.float32
            and width.dtype == torch.float32
            and heading.dtype == torch.float32
            and len(lead_shape) >= 1
        ):
            _load_c_ops()
            if _WOSAC_MAP_BVH_CPU is not None:
                len_arg = length
                wid_arg = width
                if len_arg.shape != lead_shape:
                    while len_arg.ndim < len(lead_shape) - 1:
                        len_arg = len_arg.unsqueeze(-1)
                    if len_arg.ndim == len(lead_shape) - 1:
                        len_arg = len_arg.expand(lead_shape[:-1])
                    else:
                        len_arg = len_arg.expand(lead_shape)
                if wid_arg.shape != lead_shape:
                    while wid_arg.ndim < len(lead_shape) - 1:
                        wid_arg = wid_arg.unsqueeze(-1)
                    if wid_arg.ndim == len(lead_shape) - 1:
                        wid_arg = wid_arg.expand(lead_shape[:-1])
                    else:
                        wid_arg = wid_arg.expand(lead_shape)
                return _WOSAC_MAP_BVH_CPU(
                    center_x,
                    center_y,
                    len_arg,
                    wid_arg,
                    heading,
                    valid,
                    segs["polyline_x"],
                    segs["polyline_y"],
                    segs["polyline_lengths"],
                    float(segs.get("cycle_tolerance", 1e-3)),
                    int(segs.get("_bvh_handle", -1)),
                )
        # Materialize full segment tensors lazily if queried on non-CPU or non-float32
        segs = prepare_road_edge_segments(
            segs["polyline_x"].to(device=center_x.device),
            segs["polyline_y"].to(device=center_x.device),
            segs["polyline_lengths"].to(device=center_x.device),
            cycle_tolerance=float(segs.get("cycle_tolerance", 1e-3)),
        )

    # Fused exact C++ CPU path: cached BVH handle + temporal warm-seeding + skips invalid frames
    if (
        center_x.device.type == "cpu"
        and center_y.device.type == "cpu"
        and length.device.type == "cpu"
        and width.device.type == "cpu"
        and heading.device.type == "cpu"
        and valid.device.type == "cpu"
        and segs["xy_starts"].device.type == "cpu"
        and center_x.dtype == torch.float32
        and center_y.dtype == torch.float32
        and length.dtype == torch.float32
        and width.dtype == torch.float32
        and heading.dtype == torch.float32
        and segs["xy_starts"].dtype == torch.float32
        and len(lead_shape) >= 1
    ):
        _load_c_ops()
        if _WOSAC_MAP_CPU is not None:
            len_arg = length
            wid_arg = width
            if len_arg.shape != lead_shape:
                while len_arg.ndim < len(lead_shape) - 1:
                    len_arg = len_arg.unsqueeze(-1)
                if len_arg.ndim == len(lead_shape) - 1:
                    len_arg = len_arg.expand(lead_shape[:-1])
                else:
                    len_arg = len_arg.expand(lead_shape)
            if wid_arg.shape != lead_shape:
                while wid_arg.ndim < len(lead_shape) - 1:
                    wid_arg = wid_arg.unsqueeze(-1)
                if wid_arg.ndim == len(lead_shape) - 1:
                    wid_arg = wid_arg.expand(lead_shape[:-1])
                else:
                    wid_arg = wid_arg.expand(lead_shape)
            return _WOSAC_MAP_CPU(
                center_x,
                center_y,
                len_arg,
                wid_arg,
                heading,
                valid,
                segs["xy_starts"],
                segs["start_to_end"],
                segs["dot_se_se"],
                segs["prior_idx"],
                segs["next_idx"],
                segs["is_prior_valid"],
                segs["is_next_valid"],
                segs["is_convex_before"],
                segs["is_convex_after"],
                int(segs.get("_bvh_handle", -1)),
            )

    if length.shape != lead_shape:
        while length.ndim < center_x.ndim:
            length = length.unsqueeze(-1)
        length = length.expand(lead_shape)
    if width.shape != lead_shape:
        while width.ndim < center_x.ndim:
            width = width.unsqueeze(-1)
        width = width.expand(lead_shape)

    boxes_flat = torch.stack((center_x, center_y, length, width, heading), dim=-1).reshape(-1, 5)
    corners = get_2d_box_corners(boxes_flat).reshape(-1, 2)
    corner_distances = _compute_signed_distance_to_flat_segments(corners, segs)
    signed_distances = corner_distances.reshape(*lead_shape, 4).amax(dim=-1)

    offroad_fill = signed_distances.new_full((), -EXTREMELY_LARGE_DISTANCE)
    return torch.where(valid, signed_distances, offroad_fill)


def compute_distance_to_road_edge(
    center_x: torch.Tensor,
    center_y: torch.Tensor,
    length: torch.Tensor,
    width: torch.Tensor,
    heading: torch.Tensor,
    valid: torch.Tensor,
    polyline_x: torch.Tensor,
    polyline_y: torch.Tensor,
    polyline_lengths: torch.Tensor,
) -> torch.Tensor:
    """Computes signed distance to road edge for each agent at each timestep."""
    segs = prepare_road_edge_segments(polyline_x, polyline_y, polyline_lengths)
    return compute_distance_to_road_edge_precomputed(
        center_x=center_x,
        center_y=center_y,
        length=length,
        width=width,
        heading=heading,
        valid=valid,
        segs=segs,
    )


def _pad_polylines(
    polyline_x: torch.Tensor,
    polyline_y: torch.Tensor,
    polyline_lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert flattened polylines to padded tensor format.

    Returns:
        polylines: Shape (num_polylines, max_length, 2)
        valid: Shape (num_polylines, max_length)
    """
    device = polyline_x.device
    num_polylines = polyline_lengths.shape[0]
    max_length = int(polyline_lengths.max().item())

    polylines = torch.zeros((num_polylines, max_length, 2), dtype=torch.float32, device=device)
    valid = torch.zeros((num_polylines, max_length), dtype=torch.bool, device=device)

    lengths_long = polyline_lengths.to(torch.long)
    boundaries = torch.cumsum(torch.cat([lengths_long.new_zeros(1), lengths_long]), dim=0)

    for i in range(num_polylines):
        start = int(boundaries[i].item())
        end = int(boundaries[i + 1].item())
        length_i = int(lengths_long[i].item())
        polylines[i, :length_i, 0] = polyline_x[start:end]
        polylines[i, :length_i, 1] = polyline_y[start:end]
        valid[i, :length_i] = True

    return polylines, valid


def _check_polyline_cycles(
    polylines: torch.Tensor,
    polylines_valid: torch.Tensor,
    tolerance: float = 1e-3,
) -> torch.Tensor:
    """Check if polylines are cyclic (first point == last point).

    Args:
        polylines: Shape (num_polylines, max_length, 2)
        polylines_valid: Shape (num_polylines, max_length)
        tolerance: Distance threshold for considering points equal

    Returns:
        Boolean array of shape (num_polylines,)
    """
    device = polylines.device
    max_length = polylines.shape[1]
    valid_counts = polylines_valid.sum(dim=-1)
    has_enough_points = valid_counts >= 2

    indices = torch.arange(max_length, device=device)
    last_idx = torch.argmax(polylines_valid.int() * indices, dim=-1)

    first_pts = polylines[:, 0]
    gather_idx = last_idx.view(-1, 1, 1).expand(-1, 1, 2)
    last_pts = torch.gather(polylines, 1, gather_idx).squeeze(1)
    dist = torch.linalg.norm(first_pts - last_pts, dim=-1)

    return (dist < tolerance) & has_enough_points


def _compute_signed_distance_to_polylines(
    xys: torch.Tensor,
    polylines: torch.Tensor,
    polylines_valid: torch.Tensor,
) -> torch.Tensor:
    """Computes signed distance from points to polylines (2D).

    Args:
        xys: Shape (num_points, 2)
        polylines: Shape (num_polylines, max_length, 2)
        polylines_valid: Shape (num_polylines, max_length)

    Returns:
        Signed distances, shape (num_points,).
        Negative = on-road (port side), positive = off-road (starboard).
    """
    num_points = xys.shape[0]
    num_polylines, max_length = polylines.shape[:2]
    num_segments = max_length - 1

    is_segment_valid = polylines_valid[:, :-1] & polylines_valid[:, 1:]
    is_polyline_cyclic = _check_polyline_cycles(polylines, polylines_valid)

    xy_starts = polylines[:, :-1, :]
    xy_ends = polylines[:, 1:, :]
    start_to_end = xy_ends - xy_starts

    start_to_point = xys.unsqueeze(0).unsqueeze(0) - xy_starts[:, :, None, :]

    dot_se_se = dot_product_2d(start_to_end, start_to_end)
    dot_sp_se = dot_product_2d(start_to_point, start_to_end[:, :, None, :])

    denom = dot_se_se[:, :, None]
    rel_t = torch.where(
        denom != 0,
        dot_sp_se / denom,
        torch.zeros_like(dot_sp_se),
    )

    n = torch.sign(cross_product_2d(start_to_point, start_to_end[:, :, None, :]))

    segment_to_point = start_to_point - (start_to_end[:, :, None, :] * torch.clamp(rel_t, 0.0, 1.0)[:, :, :, None])
    distance_to_segment_2d = torch.linalg.norm(segment_to_point, dim=-1)

    start_to_end_padded = torch.cat(
        [
            start_to_end[:, -1:, :],
            start_to_end,
            start_to_end[:, :1, :],
        ],
        dim=1,
    )

    is_locally_convex = (
        cross_product_2d(start_to_end_padded[:, :-1, None, :], start_to_end_padded[:, 1:, None, :]) > 0.0
    )

    n_prior = torch.cat(
        [
            torch.where(
                is_polyline_cyclic[:, None, None],
                n[:, -1:, :],
                n[:, :1, :],
            ),
            n[:, :-1, :],
        ],
        dim=1,
    )
    n_next = torch.cat(
        [
            n[:, 1:, :],
            torch.where(
                is_polyline_cyclic[:, None, None],
                n[:, :1, :],
                n[:, -1:, :],
            ),
        ],
        dim=1,
    )

    is_prior_valid = torch.cat(
        [
            torch.where(
                is_polyline_cyclic[:, None],
                is_segment_valid[:, -1:],
                is_segment_valid[:, :1],
            ),
            is_segment_valid[:, :-1],
        ],
        dim=1,
    )
    is_next_valid = torch.cat(
        [
            is_segment_valid[:, 1:],
            torch.where(
                is_polyline_cyclic[:, None],
                is_segment_valid[:, :1],
                is_segment_valid[:, -1:],
            ),
        ],
        dim=1,
    )

    sign_if_before = torch.where(
        is_locally_convex[:, :-1, :],
        torch.maximum(n, n_prior),
        torch.minimum(n, n_prior),
    )
    sign_if_after = torch.where(
        is_locally_convex[:, 1:, :],
        torch.maximum(n, n_next),
        torch.minimum(n, n_next),
    )

    sign_to_segment = torch.where(
        (rel_t < 0.0) & is_prior_valid[:, :, None],
        sign_if_before,
        torch.where((rel_t > 1.0) & is_next_valid[:, :, None], sign_if_after, n),
    )

    distance_to_segment_2d = distance_to_segment_2d.reshape(num_polylines * num_segments, num_points).T
    sign_to_segment = sign_to_segment.reshape(num_polylines * num_segments, num_points).T

    is_segment_valid_flat = is_segment_valid.reshape(num_polylines * num_segments)
    valid_mask = is_segment_valid_flat.unsqueeze(0).expand(num_points, -1)
    distance_to_segment_2d = distance_to_segment_2d.masked_fill(
        ~valid_mask,
        EXTREMELY_LARGE_DISTANCE,
    )

    closest_idx = torch.argmin(distance_to_segment_2d, dim=1)
    point_indices = torch.arange(num_points, device=xys.device)
    distance_2d = distance_to_segment_2d[point_indices, closest_idx]
    distance_sign = sign_to_segment[point_indices, closest_idx]

    return distance_sign * distance_2d
