# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Pure-PyTorch drop-in replacements for ``torch_cluster.radius`` and ``radius_graph``.

Matches ``torch_cluster`` CUDA semantics bit-for-bit:
- FMA squared Euclidean distance ``dx*dx + dy*dy < r*r`` (using ``torch.addcmul``
  for 2D points to match CUDA ``fmaf`` boundary rounding).
- Zero Python per-graph loops on GPU via padded 3D batched evaluation whenever
  ``G * max_nx * max_ny <= 24_000_000`` (covers all SMART a2a, pt2pt, and pl2a
  calls in a single GPU kernel launch).
- Ascending neighbor-index truncation to ``max_num_neighbors`` per query without
  CPU-GPU synchronization.
"""


import torch


_CUDA_RADIUS_OP = None
_CUDA_RADIUS_PROBED = False
_CPU_RADIUS_OP = None
_CPU_RADIUS_PROBED = False


def _get_cuda_radius_op():
    global _CUDA_RADIUS_OP, _CUDA_RADIUS_PROBED
    if not _CUDA_RADIUS_PROBED:
        _CUDA_RADIUS_PROBED = True
        try:
            import pufferlib._C  # noqa: F401
            _CUDA_RADIUS_OP = torch.ops.pufferlib.radius_2d_cuda
        except (ImportError, AttributeError, RuntimeError):
            _CUDA_RADIUS_OP = None
    return _CUDA_RADIUS_OP


def _get_cpu_radius_op():
    global _CPU_RADIUS_OP, _CPU_RADIUS_PROBED
    if not _CPU_RADIUS_PROBED:
        _CPU_RADIUS_PROBED = True
        try:
            import pufferlib._C  # noqa: F401
            _CPU_RADIUS_OP = torch.ops.pufferlib.radius_2d_cpu
        except (ImportError, AttributeError, RuntimeError):
            _CPU_RADIUS_OP = None
    return _CPU_RADIUS_OP


def _build_batch_ptrs(
    batch_x: torch.Tensor | None,
    batch_y: torch.Tensor | None,
    n_x: int,
    n_y: int,
    device: torch.device,
):
    """Build (ptr_x, ptr_y) CSR boundaries for sorted batch vectors; return None if unsorted."""
    if batch_x is None and batch_y is None:
        return (
            torch.tensor([0, n_x], dtype=torch.int64, device=device),
            torch.tensor([0, n_y], dtype=torch.int64, device=device),
        )
    if batch_x is None:
        batch_x = torch.zeros(n_x, dtype=torch.long, device=device)
    if batch_y is None:
        batch_y = torch.zeros(n_y, dtype=torch.long, device=device)
    bx_max = batch_x.max()
    by_max = batch_y.max()
    x_s = (batch_x[1:] >= batch_x[:-1]).all() if n_x > 1 else batch_x.new_tensor(True, dtype=torch.bool)
    y_s = (batch_y[1:] >= batch_y[:-1]).all() if n_y > 1 else batch_y.new_tensor(True, dtype=torch.bool)
    meta = torch.stack([bx_max, by_max, x_s.to(torch.long), y_s.to(torch.long)]).tolist()
    if not (bool(meta[2]) and bool(meta[3])):
        return None
    num_graphs = int(max(meta[0], meta[1])) + 1
    if num_graphs == 1:
        return (
            torch.tensor([0, n_x], dtype=torch.int64, device=device),
            torch.tensor([0, n_y], dtype=torch.int64, device=device),
        )
    x_counts = torch.bincount(batch_x, minlength=num_graphs)
    y_counts = torch.bincount(batch_y, minlength=num_graphs)
    ptr_x = torch.empty(num_graphs + 1, dtype=torch.int64, device=device)
    ptr_y = torch.empty(num_graphs + 1, dtype=torch.int64, device=device)
    ptr_x[0] = 0
    ptr_y[0] = 0
    torch.cumsum(x_counts, dim=0, out=ptr_x[1:])
    torch.cumsum(y_counts, dim=0, out=ptr_y[1:])
    return ptr_x, ptr_y


def _dist_sq_2d_fma(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute exact squared Euclidean distance between y (..., Ny, D) and x (..., Nx, D).

    Uses fused multiply-add (``torch.addcmul``) for D == 2 so boundary comparisons
    ``dist_sq < r * r`` match ``torch_cluster`` CUDA ``fmaf`` rounding exactly.
    """
    if y.shape[-1] == 2:
        dx = y[..., 0].unsqueeze(-1) - x[..., 0].unsqueeze(-2)
        dy = y[..., 1].unsqueeze(-1) - x[..., 1].unsqueeze(-2)
        return torch.addcmul(dx * dx, dy, dy)
    diff = y.unsqueeze(-2) - x.unsqueeze(-3)
    return (diff * diff).sum(dim=-1)


def _cap_neighbors_syncfree(
    row: torch.Tensor,
    col: torch.Tensor,
    num_rows: int,
    max_num_neighbors: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep at most ``max_num_neighbors`` edges per row (sync-free on GPU)."""
    if max_num_neighbors <= 0:
        return row[:0], col[:0]
    counts = torch.bincount(row, minlength=num_rows)
    row_starts = torch.empty(num_rows + 1, dtype=torch.long, device=row.device)
    row_starts[0] = 0
    torch.cumsum(counts, dim=0, out=row_starts[1:])
    rank = torch.arange(row.numel(), dtype=torch.long, device=row.device) - row_starts[row]
    keep = rank < max_num_neighbors
    return row[keep], col[keep]


def _block_radius_single(
    x: torch.Tensor,
    y: torch.Tensor,
    r: float,
    max_num_neighbors: int,
    exclude_self: bool,
    x_offset: int = 0,
    y_offset: int = 0,
    chunk_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact radius search between ``y`` (queries) and ``x`` (keys) for one graph."""
    n_x = x.shape[0]
    n_y = y.shape[0]
    if n_x == 0 or n_y == 0 or not (r > 0.0):
        empty = torch.empty(0, dtype=torch.long, device=x.device)
        return empty, empty

    r_sq = float(r) * float(r)
    step = chunk_size if n_y * n_x > 8_000_000 else n_y
    if step >= n_y:
        mask = _dist_sq_2d_fma(y, x) < r_sq
        if exclude_self:
            n_diag = min(n_x, n_y)
            diag = torch.arange(n_diag, device=x.device)
            mask[diag, diag] = False
        row, col = torch.nonzero(mask, as_tuple=True)
        if max_num_neighbors > 0 and row.numel() > 0:
            row, col = _cap_neighbors_syncfree(row, col, n_y, max_num_neighbors)
        if y_offset:
            row = row + y_offset
        if x_offset:
            col = col + x_offset
        return row, col

    rows_list = []
    cols_list = []
    for y0 in range(0, n_y, step):
        y1 = min(y0 + step, n_y)
        mask = _dist_sq_2d_fma(y[y0:y1], x) < r_sq
        if exclude_self:
            idx_y = torch.arange(y0, y1, device=x.device)
            valid_diag = idx_y < n_x
            if valid_diag.any():
                mask[torch.arange(y1 - y0, device=x.device)[valid_diag], idx_y[valid_diag]] = False
        local_row, local_col = torch.nonzero(mask, as_tuple=True)
        if local_row.numel() == 0:
            continue
        if max_num_neighbors > 0:
            local_row, local_col = _cap_neighbors_syncfree(local_row, local_col, y1 - y0, max_num_neighbors)
        rows_list.append(local_row + (y0 + y_offset))
        cols_list.append(local_col + x_offset)

    if not rows_list:
        empty = torch.empty(0, dtype=torch.long, device=x.device)
        return empty, empty
    if len(rows_list) == 1:
        return rows_list[0], cols_list[0]
    return torch.cat(rows_list, dim=0), torch.cat(cols_list, dim=0)


def _batched_padded_radius(
    x: torch.Tensor,
    y: torch.Tensor,
    r_sq: float,
    batch_x: torch.Tensor,
    batch_y: torch.Tensor,
    x_counts: torch.Tensor,
    y_counts: torch.Tensor,
    x_ptr: torch.Tensor,
    y_ptr: torch.Tensor,
    num_graphs: int,
    max_nx: int,
    max_ny: int,
    max_num_neighbors: int,
    exclude_self: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel padded 3D batched radius search across variable-size graphs."""
    device = x.device
    D = x.shape[-1]

    # Uniform fast path: zero padding/scatter needed!
    if x.shape[0] == num_graphs * max_nx and y.shape[0] == num_graphs * max_ny:
        xb = x.reshape(num_graphs, max_nx, D)
        yb = y.reshape(num_graphs, max_ny, D)
        mask = _dist_sq_2d_fma(yb, xb) < r_sq
        if exclude_self:
            n_diag = min(max_nx, max_ny)
            diag = torch.arange(n_diag, device=device)
            mask[:, diag, diag] = False
        g_idx, ly_idx, lx_idx = torch.nonzero(mask, as_tuple=True)
        row = g_idx * max_ny + ly_idx
        col = g_idx * max_nx + lx_idx
        if max_num_neighbors > 0 and row.numel() > 0:
            row, col = _cap_neighbors_syncfree(row, col, y.shape[0], max_num_neighbors)
        return row, col

    # Padded 3D scatter for variable graph sizes (single batched GPU kernel!)
    x_local = torch.arange(x.shape[0], dtype=torch.long, device=device) - x_ptr[batch_x]
    y_local = torch.arange(y.shape[0], dtype=torch.long, device=device) - y_ptr[batch_y]

    xb = x.new_zeros((num_graphs, max_nx, D))
    yb = y.new_zeros((num_graphs, max_ny, D))
    xb[batch_x, x_local] = x
    yb[batch_y, y_local] = y

    mask = _dist_sq_2d_fma(yb, xb) < r_sq  # (G, max_ny, max_nx)

    x_valid = torch.arange(max_nx, device=device).unsqueeze(0) < x_counts.unsqueeze(1)  # (G, max_nx)
    y_valid = torch.arange(max_ny, device=device).unsqueeze(0) < y_counts.unsqueeze(1)  # (G, max_ny)
    mask &= y_valid.unsqueeze(2) & x_valid.unsqueeze(1)

    if exclude_self:
        n_diag = min(max_nx, max_ny)
        diag = torch.arange(n_diag, device=device)
        mask[:, diag, diag] = False

    g_idx, ly_idx, lx_idx = torch.nonzero(mask, as_tuple=True)
    row = y_ptr[g_idx] + ly_idx
    col = x_ptr[g_idx] + lx_idx
    if max_num_neighbors > 0 and row.numel() > 0:
        row, col = _cap_neighbors_syncfree(row, col, y.shape[0], max_num_neighbors)
    return row, col


def _batched_radius_core(
    x: torch.Tensor,
    y: torch.Tensor,
    r: float,
    batch_x: torch.Tensor | None,
    batch_y: torch.Tensor | None,
    max_num_neighbors: int,
    exclude_self: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Core exact radius search returning ``(row_in_y, col_in_x)``."""
    device = x.device
    if x.numel() == 0 or y.numel() == 0 or not (r > 0.0):
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    if batch_x is None and batch_y is None:
        return _block_radius_single(x, y, r, max_num_neighbors, exclude_self)

    if batch_x is None:
        batch_x = torch.zeros(x.shape[0], dtype=torch.long, device=device)
    if batch_y is None:
        batch_y = torch.zeros(y.shape[0], dtype=torch.long, device=device)

    # Single combined scalar read to get (num_graphs, x_sorted, y_sorted) in one sync
    bx_max = batch_x.max()
    by_max = batch_y.max()
    x_s = (batch_x[1:] >= batch_x[:-1]).all() if batch_x.numel() > 1 else batch_x.new_tensor(True, dtype=torch.bool)
    y_s = (batch_y[1:] >= batch_y[:-1]).all() if batch_y.numel() > 1 else batch_y.new_tensor(True, dtype=torch.bool)
    meta = torch.stack([bx_max, by_max, x_s.to(torch.long), y_s.to(torch.long)]).tolist()
    num_graphs = int(max(meta[0], meta[1])) + 1
    x_sorted = bool(meta[2])
    y_sorted = bool(meta[3])

    if x_sorted and y_sorted:
        if num_graphs == 1:
            return _block_radius_single(x, y, r, max_num_neighbors, exclude_self)

        x_counts = torch.bincount(batch_x, minlength=num_graphs)
        y_counts = torch.bincount(batch_y, minlength=num_graphs)
        x_ptr = torch.empty(num_graphs + 1, dtype=torch.long, device=device)
        y_ptr = torch.empty(num_graphs + 1, dtype=torch.long, device=device)
        x_ptr[0] = 0
        y_ptr[0] = 0
        torch.cumsum(x_counts, dim=0, out=x_ptr[1:])
        torch.cumsum(y_counts, dim=0, out=y_ptr[1:])

        max_nx, max_ny = torch.stack([x_counts.max(), y_counts.max()]).tolist()
        if max_nx == 0 or max_ny == 0:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty

        if num_graphs * max_nx * max_ny <= 24_000_000:
            return _batched_padded_radius(
                x, y, float(r) * float(r), batch_x, batch_y,
                x_counts, y_counts, x_ptr, y_ptr,
                num_graphs, max_nx, max_ny, max_num_neighbors, exclude_self,
            )

        # Fallback for very large batched graphs: chunk by graph
        x_ptr_cpu = x_ptr.tolist()
        y_ptr_cpu = y_ptr.tolist()
        rows_list = []
        cols_list = []
        for g in range(num_graphs):
            xs, xe = x_ptr_cpu[g], x_ptr_cpu[g + 1]
            ys, ye = y_ptr_cpu[g], y_ptr_cpu[g + 1]
            if xe <= xs or ye <= ys:
                continue
            r_g, c_g = _block_radius_single(
                x[xs:xe], y[ys:ye], r, max_num_neighbors, exclude_self, x_offset=xs, y_offset=ys
            )
            if r_g.numel() > 0:
                rows_list.append(r_g)
                cols_list.append(c_g)
        if not rows_list:
            empty = torch.empty(0, dtype=torch.long, device=device)
            return empty, empty
        return torch.cat(rows_list, dim=0), torch.cat(cols_list, dim=0)

    # General fallback for unsorted batch tensors: sort stably, run fast sorted path, remap
    x_perm = torch.argsort(batch_x, stable=True)
    y_perm = torch.argsort(batch_y, stable=True)
    r_s, c_s = _batched_radius_core(
        x[x_perm], y[y_perm], r, batch_x[x_perm], batch_y[y_perm], max_num_neighbors, exclude_self
    )
    if r_s.numel() == 0:
        return r_s, c_s
    row = y_perm[r_s]
    col = x_perm[c_s]
    order = torch.argsort(row, stable=True)
    return row[order], col[order]


def radius(
    x: torch.Tensor,
    y: torch.Tensor,
    r: float,
    batch_x: torch.Tensor | None = None,
    batch_y: torch.Tensor | None = None,
    max_num_neighbors: int = 32,
    num_workers: int = 1,
    batch_size: int | None = None,
    ptr_x: torch.Tensor | None = None,
    ptr_y: torch.Tensor | None = None,
) -> torch.Tensor:
    """Find for each point in ``y`` all points in ``x`` within distance ``< r``."""
    if not (r > 0.0):
        return torch.empty((2, 0), dtype=torch.long, device=x.device)
    if (
        (x.is_cuda or x.device.type == "cpu")
        and x.device == y.device
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and x.ndim == 2
        and x.shape[1] == 2
        and y.ndim == 2
        and y.shape[1] == 2
    ):
        op = _get_cuda_radius_op() if x.is_cuda else _get_cpu_radius_op()
        if op is not None:
            if x.shape[0] == 0 or y.shape[0] == 0:
                return torch.empty((2, 0), dtype=torch.long, device=x.device)
            if ptr_x is not None and ptr_y is not None:
                return op(x, y, ptr_x, ptr_y, float(r), int(max_num_neighbors), False, False)
            ptrs = _build_batch_ptrs(batch_x, batch_y, x.shape[0], y.shape[0], x.device)
            if ptrs is not None:
                return op(x, y, ptrs[0], ptrs[1], float(r), int(max_num_neighbors), False, False)

    row, col = _batched_radius_core(
        x=x,
        y=y,
        r=r,
        batch_x=batch_x,
        batch_y=batch_y,
        max_num_neighbors=max_num_neighbors,
        exclude_self=False,
    )
    return torch.stack([row, col], dim=0)


def radius_graph(
    x: torch.Tensor,
    r: float,
    batch: torch.Tensor | None = None,
    loop: bool = False,
    max_num_neighbors: int = 32,
    flow: str = "source_to_target",
    num_workers: int = 1,
    batch_size: int | None = None,
    ptr: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute graph edges to all points within distance ``< r``."""
    if flow not in ("source_to_target", "target_to_source"):
        raise ValueError(f"Unsupported flow: {flow}")
    if not (r > 0.0):
        return torch.empty((2, 0), dtype=torch.long, device=x.device)
    swap_out = (flow == "source_to_target")
    if (
        (x.is_cuda or x.device.type == "cpu")
        and x.dtype == torch.float32
        and x.ndim == 2
        and x.shape[1] == 2
    ):
        op = _get_cuda_radius_op() if x.is_cuda else _get_cpu_radius_op()
        if op is not None:
            if x.shape[0] == 0:
                return torch.empty((2, 0), dtype=torch.long, device=x.device)
            if ptr is not None:
                return op(x, x, ptr, ptr, float(r), int(max_num_neighbors), not loop, swap_out)
            ptrs = _build_batch_ptrs(batch, batch, x.shape[0], x.shape[0], x.device)
            if ptrs is not None:
                return op(x, x, ptrs[0], ptrs[1], float(r), int(max_num_neighbors), not loop, swap_out)

    row, col = _batched_radius_core(
        x=x,
        y=x,
        r=r,
        batch_x=batch,
        batch_y=batch,
        max_num_neighbors=max_num_neighbors,
        exclude_self=not loop,
    )
    if swap_out:
        return torch.stack([col, row], dim=0)
    return torch.stack([row, col], dim=0)
