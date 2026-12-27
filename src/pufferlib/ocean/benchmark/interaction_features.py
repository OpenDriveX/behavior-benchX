"""Interaction features for the computation of the WOSAC score.
Adapted from: https://github.com/waymo-research/waymo-open-dataset/blob/master/src/waymo_open_dataset/wdl_limited/sim_agents_metrics/interaction_features.py
"""

import math

import torch

from pufferlib.ocean.benchmark import geometry_utils


EXTREMELY_LARGE_DISTANCE = 1e10
COLLISION_DISTANCE_THRESHOLD = 0.0
CORNER_ROUNDING_FACTOR = 0.7
MAX_HEADING_DIFF = math.radians(75.0)
MAX_HEADING_DIFF_FOR_SMALL_OVERLAP = math.radians(10.0)
SMALL_OVERLAP_THRESHOLD = 0.5
MAXIMUM_TIME_TO_COLLISION = 5.0


def compute_signed_distances(
    center_x: torch.Tensor,
    center_y: torch.Tensor,
    length: torch.Tensor,
    width: torch.Tensor,
    heading: torch.Tensor,
    valid: torch.Tensor,
    evaluated_object_mask: torch.Tensor,
    corner_rounding_factor: float = CORNER_ROUNDING_FACTOR,
) -> torch.Tensor:
    """Computes pairwise signed distances between evaluated objects and all other objects.

    Objects are represented by 2D rectangles with rounded corners.

    Args:
        center_x: Shape (num_agents, num_rollouts, num_steps)
        center_y: Shape (num_agents, num_rollouts, num_steps)
        length: Shape (num_agents, num_rollouts) - constant per timestep
        width: Shape (num_agents, num_rollouts) - constant per timestep
        heading: Shape (num_agents, num_rollouts, num_steps)
        valid: Shape (num_agents, num_rollouts, num_steps)
        corner_rounding_factor: Rounding factor for box corners, between 0 (sharp) and 1 (capsule)

    Returns:
        signed_distances: shape (num_eval, num_agents, num_rollouts, num_steps)
    """

    num_agents = center_x.shape[0]
    num_rollouts = center_x.shape[1]
    num_steps = center_x.shape[2]

    eval_indices = torch.nonzero(evaluated_object_mask, as_tuple=False).squeeze(-1)
    num_eval = eval_indices.numel()

    if length.dim() == 2:
        length = length.unsqueeze(-1)
    if width.dim() == 2:
        width = width.unsqueeze(-1)
    length = length.expand(num_agents, num_rollouts, num_steps)
    width = width.expand(num_agents, num_rollouts, num_steps)

    boxes = torch.stack([center_x, center_y, length, width, heading], dim=-1)

    shrinking_distance = torch.minimum(boxes[..., 2], boxes[..., 3]) * corner_rounding_factor / 2.0

    shrunk_len = boxes[..., 2:3] - 2.0 * shrinking_distance.unsqueeze(-1)
    shrunk_wid = boxes[..., 3:4] - 2.0 * shrinking_distance.unsqueeze(-1)

    boxes = torch.cat(
        [
            boxes[..., :2],
            shrunk_len,
            shrunk_wid,
            boxes[..., 4:],
        ],
        dim=-1,
    )

    boxes_flat = boxes.reshape(num_agents * num_rollouts * num_steps, 5)
    box_corners = geometry_utils.get_2d_box_corners(boxes_flat)
    box_corners = box_corners.reshape(num_agents, num_rollouts, num_steps, 4, 2)

    eval_corners = box_corners[eval_indices]

    batch_size = num_eval * num_agents * num_rollouts * num_steps

    corners_flat_1 = (
        eval_corners.unsqueeze(1).expand(num_eval, num_agents, num_rollouts, num_steps, 4, 2).reshape(batch_size, 4, 2)
    )

    corners_flat_2 = (
        box_corners.unsqueeze(0).expand(num_eval, num_agents, num_rollouts, num_steps, 4, 2).reshape(batch_size, 4, 2)
    )

    corners_flat_2.neg_()

    minkowski_sum = geometry_utils.minkowski_sum_of_box_and_box_points(corners_flat_1, corners_flat_2)

    del corners_flat_1, corners_flat_2

    query_points = torch.zeros((batch_size, 2), dtype=center_x.dtype, device=center_x.device)

    signed_distances_flat = geometry_utils.signed_distance_from_point_to_convex_polygon(
        query_points=query_points, polygon_points=minkowski_sum
    )

    del minkowski_sum, query_points

    signed_distances = signed_distances_flat.reshape(num_eval, num_agents, num_rollouts, num_steps)

    eval_shrinking = shrinking_distance[eval_indices]

    signed_distances.sub_(eval_shrinking[:, None, :, :])
    signed_distances.sub_(shrinking_distance[None, :, :, :])

    agent_indices = torch.arange(num_agents, device=center_x.device)
    self_mask = eval_indices[:, None] == agent_indices[None, :]

    self_mask = self_mask.unsqueeze(-1).unsqueeze(-1)

    signed_distances.masked_fill_(self_mask, EXTREMELY_LARGE_DISTANCE)

    eval_valid = valid[eval_indices]

    valid_mask = torch.logical_and(eval_valid[:, None, :, :], valid[None, :, :, :])

    signed_distances.masked_fill_(~valid_mask, EXTREMELY_LARGE_DISTANCE)

    return signed_distances


def compute_distance_to_nearest_object(
    center_x: torch.Tensor,
    center_y: torch.Tensor,
    length: torch.Tensor,
    width: torch.Tensor,
    heading: torch.Tensor,
    valid: torch.Tensor,
    evaluated_object_mask: torch.Tensor,
    corner_rounding_factor: float = CORNER_ROUNDING_FACTOR,
) -> torch.Tensor:
    """Exact minimum pairwise rounded-box signed distance using bounding-circle pruning.

    For every rounded box k with shrinking radius s_k = (c/2)*min(L_k, W_k),
    inradius r_min_k = 0.5*min(L_k, W_k), and circumradius
    r_max_k = 0.5*hypot(L_k - 2*s_k, W_k - 2*s_k) + s_k, the exact signed
    distance satisfies:
        d_center(i, j) - r_max_i - r_max_j <= sd(i, j) <= d_center(i, j) - r_min_i - r_min_j
    for both disjoint and overlapping boxes. Any pair whose lower bound exceeds
    the minimum upper bound over all valid partners is pruned before running the
    exact Minkowski sum and convex-polygon distance kernels.
    """
    device = center_x.device
    num_agents, num_rollouts, num_steps = center_x.shape

    eval_indices = torch.nonzero(evaluated_object_mask, as_tuple=False).squeeze(-1)
    num_eval = eval_indices.numel()
    if num_eval == 0:
        return center_x.new_empty((0, num_rollouts, num_steps))

    # Fast exact C++ CPU kernel (zero 4D (E, N, R, T) tensor allocations, lazy trig)
    if (
        device.type == "cpu"
        and center_x.dtype == torch.float32
        and center_y.dtype == torch.float32
        and length.dtype == torch.float32
        and width.dtype == torch.float32
        and heading.dtype == torch.float32
        and 0.0 <= corner_rounding_factor < 1.0
    ):
        try:
            import pufferlib._C  # noqa: F401

            _wosac_dist_cpu = torch.ops.pufferlib.wosac_distance_to_nearest_object_cpu
        except (ImportError, AttributeError):
            _wosac_dist_cpu = None
        if _wosac_dist_cpu is not None:
            return _wosac_dist_cpu(
                center_x,
                center_y,
                length,
                width,
                heading,
                valid,
                eval_indices,
                float(corner_rounding_factor),
            )

    # When corner_rounding_factor >= 1.0 (degenerate zero-width shrunk box) or < 0.0,
    # fall back to the exact full signed distance calculation to preserve exact parity
    # with compute_signed_distances(...).min(dim=1).values.
    if corner_rounding_factor >= 1.0 or corner_rounding_factor < 0.0:
        return compute_signed_distances(
            center_x=center_x,
            center_y=center_y,
            length=length,
            width=width,
            heading=heading,
            valid=valid,
            evaluated_object_mask=evaluated_object_mask,
            corner_rounding_factor=corner_rounding_factor,
        ).amin(dim=1)

    if length.dim() == 2:
        length = length.unsqueeze(-1)
    if width.dim() == 2:
        width = width.unsqueeze(-1)
    length_exp = length.expand(num_agents, num_rollouts, num_steps)
    width_exp = width.expand(num_agents, num_rollouts, num_steps)

    min_lw = torch.minimum(length_exp, width_exp)
    shrinking = min_lw * (corner_rounding_factor * 0.5)
    shrunk_len = length_exp - 2.0 * shrinking
    shrunk_wid = width_exp - 2.0 * shrinking

    r_max = 0.5 * torch.hypot(shrunk_len, shrunk_wid) + shrinking  # (N, R, T)
    r_min = 0.5 * min_lw                                           # (N, R, T)

    eval_x = center_x[eval_indices]
    eval_y = center_y[eval_indices]
    d_c = torch.hypot(
        eval_x.unsqueeze(1) - center_x.unsqueeze(0),
        eval_y.unsqueeze(1) - center_y.unsqueeze(0),
    )  # (E, N, R, T)

    agent_indices = torch.arange(num_agents, device=device)
    self_mask = (eval_indices[:, None] == agent_indices[None, :]).unsqueeze(-1).unsqueeze(-1)
    valid_bool = valid.to(dtype=torch.bool)
    pair_valid = (valid_bool[eval_indices].unsqueeze(1) & valid_bool.unsqueeze(0)) & (~self_mask)

    ub_pair = d_c - r_min[eval_indices].unsqueeze(1) - r_min.unsqueeze(0)
    ub_pair.masked_fill_(~pair_valid, EXTREMELY_LARGE_DISTANCE)
    ub = ub_pair.amin(dim=1, keepdim=True)
    del ub_pair

    lb_pair = d_c - r_max[eval_indices].unsqueeze(1) - r_max.unsqueeze(0)
    ulp_pad = (
        8.0
        * torch.finfo(center_x.dtype).eps
        * torch.maximum(eval_x.abs(), eval_y.abs()).unsqueeze(1)
    )
    nonfinite_h = (~torch.isfinite(heading).unsqueeze(0)) | (~torch.isfinite(heading[eval_indices]).unsqueeze(1))
    cand_mask = pair_valid & (
        (lb_pair <= ub + 1e-4 + ulp_pad) | torch.isnan(lb_pair) | torch.isnan(ub) | nonfinite_h
    )
    del d_c, lb_pair, ub, ulp_pad, pair_valid, nonfinite_h

    e_idx, j_idx, r_idx, t_idx = torch.nonzero(cand_mask, as_tuple=True)
    del cand_mask

    min_dist_flat = center_x.new_full((num_eval * num_rollouts * num_steps,), EXTREMELY_LARGE_DISTANCE)
    num_cands = e_idx.numel()
    if num_cands == 0:
        return min_dist_flat.view(num_eval, num_rollouts, num_steps)

    # Compute centered 4-corner local boxes once for all (N, R, T) objects to preserve precision at UTM coords
    zeros_xy = torch.zeros_like(center_x)
    boxes_flat = torch.stack(
        (zeros_xy, zeros_xy, shrunk_len, shrunk_wid, heading), dim=-1
    ).reshape(num_agents * num_rollouts * num_steps, 5)
    local_box_corners = geometry_utils.get_2d_box_corners(boxes_flat).reshape(
        num_agents, num_rollouts, num_steps, 4, 2
    )
    del boxes_flat, zeros_xy

    # Chunk surviving candidates if huge so peak VRAM stays tiny
    chunk_size = 524288
    eval_orig_idx = eval_indices[e_idx]
    flat_ert_all = (e_idx * num_rollouts + r_idx) * num_steps + t_idx

    for c0 in range(0, num_cands, chunk_size):
        c1_end = min(c0 + chunk_size, num_cands)
        eo = eval_orig_idx[c0:c1_end]
        jo = j_idx[c0:c1_end]
        ro = r_idx[c0:c1_end]
        to = t_idx[c0:c1_end]

        corners_1 = local_box_corners[eo, ro, to]
        corners_2 = -local_box_corners[jo, ro, to]
        delta_center = torch.stack(
            (center_x[eo, ro, to] - center_x[jo, ro, to], center_y[eo, ro, to] - center_y[jo, ro, to]),
            dim=-1,
        ).unsqueeze(-2)
        minkowski = geometry_utils.minkowski_sum_of_box_and_box_points(corners_1, corners_2) + delta_center
        del corners_1, corners_2, delta_center

        query_pts = center_x.new_zeros((c1_end - c0, 2))
        sd_cand = geometry_utils.signed_distance_from_point_to_convex_polygon(
            query_points=query_pts, polygon_points=minkowski
        )
        del minkowski, query_pts

        sd_cand = sd_cand - shrinking[eo, ro, to] - shrinking[jo, ro, to]
        min_dist_flat.scatter_reduce_(
            0, flat_ert_all[c0:c1_end], sd_cand, reduce="amin", include_self=True
        )

    return min_dist_flat.view(num_eval, num_rollouts, num_steps)


def compute_time_to_collision(
    center_x: torch.Tensor,
    center_y: torch.Tensor,
    length: torch.Tensor,
    width: torch.Tensor,
    heading: torch.Tensor,
    valid: torch.Tensor,
    evaluated_object_mask: torch.Tensor,
    seconds_per_step: float,
) -> torch.Tensor:
    """Computes time-to-collision of the evaluated objects.

    The time-to-collision measures, in seconds, the time until an object collides
    with the object it is following, assuming constant speeds.

    Args:
        center_x: Shape (num_agents, num_rollouts, num_steps)
        center_y: Shape (num_agents, num_rollouts, num_steps)
        length: Shape (num_agents, num_rollouts) - constant per timestep
        width: Shape (num_agents, num_rollouts) - constant per timestep
        heading: Shape (num_agents, num_rollouts, num_steps)
        valid: Shape (num_agents, num_rollouts, num_steps)
        evaluated_object_mask: Shape (num_agents,) - boolean mask for evaluated agents
        seconds_per_step: Duration of one step in seconds

    Returns:
        Time-to-collision, shape (num_eval_agents, num_rollouts, num_steps)
    """

    valid = valid.to(dtype=torch.bool, device=center_x.device)
    evaluated_object_mask = evaluated_object_mask.to(dtype=torch.bool, device=center_x.device)

    num_agents = center_x.shape[0]
    num_rollouts = center_x.shape[1]
    num_steps = center_x.shape[2]

    eval_indices = torch.nonzero(evaluated_object_mask, as_tuple=False).squeeze(-1)
    num_eval = eval_indices.numel()

    # Fast exact C++ CPU kernel (zero 4D (T, E, N, R) tensor allocations)
    if (
        center_x.device.type == "cpu"
        and center_x.dtype == torch.float32
        and center_y.dtype == torch.float32
        and length.dtype == torch.float32
        and width.dtype == torch.float32
        and heading.dtype == torch.float32
    ):
        try:
            import pufferlib._C  # noqa: F401

            _wosac_ttc_cpu = torch.ops.pufferlib.wosac_time_to_collision_cpu
        except (ImportError, AttributeError):
            _wosac_ttc_cpu = None
        if _wosac_ttc_cpu is not None:
            return _wosac_ttc_cpu(
                center_x,
                center_y,
                length,
                width,
                heading,
                valid,
                eval_indices,
                float(seconds_per_step),
            )

    if num_eval == 0 or num_rollouts == 0 or num_steps <= 2 or num_agents == 0:
        return center_x.new_full((num_eval, num_rollouts, num_steps), MAXIMUM_TIME_TO_COLLISION)

    # Compute linear speed directly on GPU via exact central difference (zero CPU roundtrip)
    dx_cd = (center_x[..., 2:] - center_x[..., :-2]) * 0.5
    dy_cd = (center_y[..., 2:] - center_y[..., :-2]) * 0.5
    speed_mid = torch.hypot(dx_cd, dy_cd) / seconds_per_step
    nan_pad = center_x.new_full((num_agents, num_rollouts, 1), float("nan"))
    speed = torch.cat((nan_pad, speed_mid, nan_pad), dim=-1)

    if length.dim() == 2:
        length = length.unsqueeze(-1)
    if width.dim() == 2:
        width = width.unsqueeze(-1)

    length = length.expand(num_agents, num_rollouts, num_steps).permute(2, 0, 1)
    width = width.expand(num_agents, num_rollouts, num_steps).permute(2, 0, 1)

    center_x = center_x.permute(2, 0, 1)
    center_y = center_y.permute(2, 0, 1)
    heading = heading.permute(2, 0, 1)
    speed = speed.permute(2, 0, 1)
    valid = valid.permute(2, 0, 1)

    ego_x = center_x[:, eval_indices]
    ego_y = center_y[:, eval_indices]
    ego_len = length[:, eval_indices]
    ego_wid = width[:, eval_indices]
    ego_heading = heading[:, eval_indices]
    ego_speed = speed[:, eval_indices]

    yaw_diff = torch.abs(heading.unsqueeze(1) - ego_heading.unsqueeze(2))
    abs_cos_yd = torch.abs(torch.cos(yaw_diff))
    abs_sin_yd = torch.abs(torch.sin(yaw_diff))

    half_len = (length * 0.5).unsqueeze(1)
    half_wid = (width * 0.5).unsqueeze(1)
    other_long_offset = half_len * abs_cos_yd + half_wid * abs_sin_yd
    other_lat_offset = half_len * abs_sin_yd + half_wid * abs_cos_yd
    del abs_cos_yd, abs_sin_yd

    rel_x = center_x.unsqueeze(1) - ego_x.unsqueeze(2)
    rel_y = center_y.unsqueeze(1) - ego_y.unsqueeze(2)
    # Rotate by -ego_heading without allocating stacked (..., 2) buffers
    cos_neg = torch.cos(-ego_heading).unsqueeze(2)
    sin_neg = torch.sin(-ego_heading).unsqueeze(2)
    rot_x = cos_neg * rel_x - sin_neg * rel_y
    rot_y = sin_neg * rel_x + cos_neg * rel_y
    del rel_x, rel_y, cos_neg, sin_neg

    long_distance = rot_x - ego_len.unsqueeze(2) * 0.5 - other_long_offset
    lat_overlap = torch.abs(rot_y) - ego_wid.unsqueeze(2) * 0.5 - other_lat_offset
    del rot_x, rot_y, other_long_offset, other_lat_offset

    following_mask = (
        (long_distance > 0.0)
        & (yaw_diff <= MAX_HEADING_DIFF)
        & (lat_overlap < 0.0)
        & ((lat_overlap < -SMALL_OVERLAP_THRESHOLD) | (yaw_diff <= MAX_HEADING_DIFF_FOR_SMALL_OVERLAP))
    )
    del lat_overlap, yaw_diff

    valid_mask = valid.unsqueeze(1) & following_mask
    del following_mask

    long_distance.masked_fill_(~valid_mask, EXTREMELY_LARGE_DISTANCE)

    box_ahead_index = torch.argmin(long_distance, dim=2, keepdim=True)
    distance_to_box_ahead = torch.gather(long_distance, 2, box_ahead_index).squeeze(2)

    del long_distance

    speed_expanded = speed.unsqueeze(1).expand(-1, num_eval, -1, -1)
    box_ahead_speed = torch.gather(speed_expanded, 2, box_ahead_index).squeeze(2)

    rel_speed = ego_speed - box_ahead_speed

    rel_speed_safe = torch.where(rel_speed > 0.0, rel_speed, torch.ones_like(rel_speed))

    max_ttc = torch.full_like(rel_speed, MAXIMUM_TIME_TO_COLLISION)

    time_to_collision = torch.where(
        rel_speed > 0.0,
        torch.minimum(distance_to_box_ahead / rel_speed_safe, max_ttc),
        max_ttc,
    )

    return time_to_collision.permute(1, 2, 0)


def _get_object_following_mask(
    longitudinal_distance,
    lateral_overlap,
    yaw_diff,
):
    """Checks whether objects satisfy criteria for following another object.

    Args:
        longitudinal_distance: Shape (num_agents, num_agents, num_rollouts, num_steps)
            Longitudinal distances from back side of each ego box to other boxes.
        lateral_overlap: Shape (num_agents, num_agents, num_rollouts, num_steps)
            Lateral overlaps of other boxes over trails of ego boxes.
        yaw_diff: Shape (num_agents, num_agents, num_rollouts, num_steps)
            Absolute yaw differences between egos and other boxes.

    Returns:
        Boolean array indicating for each ego box if it is following the other boxes.
        Shape (num_agents, num_agents, num_rollouts, num_steps)
    """
    valid_mask = longitudinal_distance > 0.0
    valid_mask = torch.logical_and(valid_mask, yaw_diff <= MAX_HEADING_DIFF)
    valid_mask = torch.logical_and(valid_mask, lateral_overlap < 0.0)
    return torch.logical_and(
        valid_mask,
        torch.logical_or(
            lateral_overlap < -SMALL_OVERLAP_THRESHOLD,
            yaw_diff <= MAX_HEADING_DIFF_FOR_SMALL_OVERLAP,
        ),
    )
