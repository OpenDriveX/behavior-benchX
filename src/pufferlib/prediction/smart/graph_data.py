# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Minimal pure-PyTorch heterogeneous graph data & sparse graph utilities.

Replaces ``torch_geometric`` (``HeteroData``, ``Batch``, ``dense_to_sparse``,
``subgraph``, ``coalesce``, and ``MessagePassing``/``softmax``) for SMART and
prediction pipelines with zero external graph-library dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch


class NodeStore(dict[str, Any]):
    """Dictionary-backed per-node-type tensor store with attribute access."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __getitem__(self, key: str) -> Any:
        if key == "num_nodes" and "num_nodes" not in self:
            return self._infer_num_nodes()
        return super().__getitem__(key)

    def _infer_num_nodes(self) -> int:
        for k, v in self.items():
            if k not in ("batch", "ptr") and torch.is_tensor(v) and v.ndim >= 1:
                return int(v.shape[0])
        return 0

    @property
    def num_nodes(self) -> int:
        val = super().get("num_nodes")
        if val is None:
            return self._infer_num_nodes()
        if torch.is_tensor(val):
            return int(val.sum().item())
        return int(val)

    def to(self, device: torch.device | str, non_blocking: bool = False) -> NodeStore:
        for k, v in list(self.items()):
            if torch.is_tensor(v):
                self[k] = v.to(device=device, non_blocking=non_blocking)
        return self

    def pin_memory(self) -> NodeStore:
        for k, v in list(self.items()):
            if torch.is_tensor(v) and not v.is_cuda:
                self[k] = v.pin_memory()
        return self

    def clone(self) -> NodeStore:
        out = NodeStore()
        for k, v in self.items():
            out[k] = v.clone() if torch.is_tensor(v) else v
        return out


class HeteroData:
    """Lightweight pure-PyTorch container for heterogeneous graph scenarios."""

    def __init__(self, stores: dict[str, NodeStore] | None = None) -> None:
        self._stores: dict[str, NodeStore] = {}
        if stores is not None:
            for k, v in stores.items():
                self._stores[k] = v if isinstance(v, NodeStore) else NodeStore(v)

    @property
    def node_types(self) -> list[str]:
        return list(self._stores.keys())

    def __contains__(self, key: object) -> bool:
        return key in self._stores

    def __getitem__(self, key: str) -> NodeStore:
        if key not in self._stores:
            self._stores[key] = NodeStore()
        return self._stores[key]

    def __setitem__(self, key: str, value: dict[str, Any] | NodeStore) -> None:
        self._stores[key] = value if isinstance(value, NodeStore) else NodeStore(value)

    def keys(self):
        return self._stores.keys()

    def items(self):
        return self._stores.items()

    def values(self):
        return self._stores.values()

    def to(self, device: torch.device | str, non_blocking: bool = False) -> HeteroData:
        for store in self._stores.values():
            store.to(device=device, non_blocking=non_blocking)
        return self

    def pin_memory(self) -> HeteroData:
        for store in self._stores.values():
            store.pin_memory()
        return self

    def clone(self) -> HeteroData:
        return HeteroData({k: v.clone() for k, v in self._stores.items()})

    def __repr__(self) -> str:
        parts = [f"{k}(num_nodes={v.num_nodes})" for k, v in self._stores.items()]
        return f"{type(self).__name__}({', '.join(parts)})"


class Batch(HeteroData):
    """Collated batch of ``HeteroData`` graphs with PyG-compatible batch/ptr/slice metadata."""

    def __init__(
        self,
        stores: dict[str, NodeStore] | None = None,
        num_graphs: int = 0,
        slice_dict: dict[str, dict[str, torch.Tensor]] | None = None,
        max_graph_nodes: dict[str, int] | None = None,
    ) -> None:
        super().__init__(stores)
        self.num_graphs = num_graphs
        self._slice_dict: dict[str, dict[str, torch.Tensor]] = slice_dict or {}
        self._max_graph_nodes: dict[str, int] = max_graph_nodes or {}

    @classmethod
    def from_data_list(cls, data_list: Sequence[HeteroData]) -> Batch:
        if not data_list:
            return cls(num_graphs=0)

        num_graphs = len(data_list)
        node_types = list(data_list[0].node_types)
        stores: dict[str, NodeStore] = {}
        slice_dict: dict[str, dict[str, torch.Tensor]] = {}
        max_graph_nodes: dict[str, int] = {}

        for ntype in node_types:
            out_store = NodeStore()
            ntype_slices: dict[str, torch.Tensor] = {}
            first_store = data_list[0][ntype]
            keys = list(first_store.keys())

            counts_list = [int(d[ntype].num_nodes) for d in data_list]
            max_graph_nodes[ntype] = max(counts_list) if counts_list else 0
            counts = torch.tensor(counts_list, dtype=torch.long)
            ptr = torch.zeros(num_graphs + 1, dtype=torch.long)
            torch.cumsum(counts, dim=0, out=ptr[1:])
            batch_vec = torch.arange(num_graphs, dtype=torch.long).repeat_interleave(counts)

            for key in keys:
                if key in ("batch", "ptr"):
                    continue
                vals = [d[ntype][key] for d in data_list]
                v0 = vals[0]
                if key == "num_nodes":
                    out_store[key] = counts.clone()
                elif torch.is_tensor(v0):
                    if v0.ndim == 0:
                        out_store[key] = torch.stack(vals, dim=0)
                    else:
                        out_store[key] = torch.cat(vals, dim=0)
                        k_counts_list = [int(v.shape[0]) for v in vals]
                        if k_counts_list == counts_list:
                            ntype_slices[key] = ptr
                        else:
                            k_counts = torch.tensor(k_counts_list, dtype=torch.long)
                            k_ptr = torch.zeros(num_graphs + 1, dtype=torch.long)
                            torch.cumsum(k_counts, dim=0, out=k_ptr[1:])
                            ntype_slices[key] = k_ptr
                elif isinstance(v0, (int, bool)):
                    out_store[key] = torch.tensor(vals, dtype=torch.long)
                elif isinstance(v0, float):
                    out_store[key] = torch.tensor(vals, dtype=torch.float32)
                else:
                    out_store[key] = vals

            if "num_nodes" not in out_store:
                out_store["num_nodes"] = counts.clone()
            out_store["batch"] = batch_vec
            out_store["ptr"] = ptr
            stores[ntype] = out_store
            slice_dict[ntype] = ntype_slices

        return cls(
            stores=stores,
            num_graphs=num_graphs,
            slice_dict=slice_dict,
            max_graph_nodes=max_graph_nodes,
        )

    def clone(self) -> Batch:
        return Batch(
            stores={k: v.clone() for k, v in self._stores.items()},
            num_graphs=self.num_graphs,
            slice_dict={
                nt: {k: t.clone() for k, t in sd.items()}
                for nt, sd in self._slice_dict.items()
            },
            max_graph_nodes=dict(self._max_graph_nodes),
        )


def dense_to_sparse(adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a 2D ``(N, N)`` or batched 3D ``(B, N, N)`` adjacency tensor to COO ``(edge_index, edge_attr)``."""
    if adj.ndim == 2:
        idx = adj.nonzero(as_tuple=False)
        if idx.numel() == 0:
            return adj.new_empty((2, 0), dtype=torch.long), adj.new_empty((0,))
        edge_index = idx.t().contiguous()
        edge_attr = adj[edge_index[0], edge_index[1]]
        return edge_index, edge_attr
    if adj.ndim == 3:
        n_nodes = adj.shape[1]
        idx = adj.nonzero(as_tuple=False)
        if idx.numel() == 0:
            return adj.new_empty((2, 0), dtype=torch.long), adj.new_empty((0,))
        b_idx, r_idx, c_idx = idx[:, 0], idx[:, 1], idx[:, 2]
        offset = b_idx * n_nodes
        edge_index = torch.stack((offset + r_idx, offset + c_idx), dim=0)
        edge_attr = adj[b_idx, r_idx, c_idx]
        return edge_index, edge_attr
    raise ValueError(f"dense_to_sparse expects 2D or 3D tensor, got {adj.ndim}D")


def subgraph(
    subset: torch.Tensor,
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor | None = None,
    relabel_nodes: bool = False,
    num_nodes: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Filter ``edge_index`` (and optional ``edge_attr``) to edges whose endpoints both belong to ``subset``."""
    if edge_index.size(1) == 0:
        return edge_index, edge_attr

    device = edge_index.device
    if subset.dtype == torch.bool:
        node_mask = subset.to(device=device)
        n_total = node_mask.size(0)
    else:
        subset = subset.to(device=device, dtype=torch.long)
        if num_nodes is None:
            max_e = int(edge_index.max().item()) + 1
            max_s = int(subset.max().item()) + 1 if subset.numel() > 0 else 0
            n_total = max(max_e, max_s)
        else:
            n_total = num_nodes
        node_mask = torch.zeros(n_total, dtype=torch.bool, device=device)
        node_mask[subset] = True

    edge_mask = node_mask[edge_index[0]] & node_mask[edge_index[1]]
    out_edge_index = edge_index[:, edge_mask]
    out_edge_attr = edge_attr[edge_mask] if edge_attr is not None else None

    if relabel_nodes:
        node_idx = torch.full((n_total,), -1, dtype=torch.long, device=device)
        node_idx[node_mask] = torch.arange(int(node_mask.sum().item()), dtype=torch.long, device=device)
        out_edge_index = node_idx[out_edge_index]

    return out_edge_index, out_edge_attr


def coalesce(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor | None = None,
    num_nodes: int | None = None,
    reduce: str = "add",
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Sort edges lexicographically by ``(row, col)`` and merge duplicate edges."""
    num_edges = edge_index.size(1)
    if num_edges == 0:
        return (edge_index, edge_attr) if edge_attr is not None else (edge_index, None)

    if num_nodes is None:
        num_nodes = int(edge_index.max().item()) + 1

    keys = edge_index[0] * num_nodes + edge_index[1]
    order = torch.argsort(keys, stable=True)
    keys_sorted = keys.index_select(0, order)
    ei_sorted = edge_index.index_select(1, order)

    unique_keys, inverse = torch.unique_consecutive(keys_sorted, return_inverse=True)
    num_unique = unique_keys.size(0)

    if num_unique == num_edges:
        out_attr = edge_attr.index_select(0, order) if edge_attr is not None else None
        return ei_sorted, out_attr

    # First position of each unique key
    is_first = torch.ones(num_edges, dtype=torch.bool, device=edge_index.device)
    is_first[1:] = keys_sorted[1:] != keys_sorted[:-1]
    out_ei = ei_sorted[:, is_first]

    if edge_attr is None:
        return out_ei, None

    attr_sorted = edge_attr.index_select(0, order)
    out_shape = (num_unique, *attr_sorted.shape[1:])
    if reduce in ("add", "sum"):
        out_attr = attr_sorted.new_zeros(out_shape)
        out_attr.index_add_(0, inverse, attr_sorted)
    elif reduce in ("mean", "amax", "amin", "prod"):
        out_attr = attr_sorted.new_zeros(out_shape)
        idx_exp = inverse.view(-1, *([1] * (attr_sorted.ndim - 1))).expand_as(attr_sorted)
        out_attr.scatter_reduce_(0, idx_exp, attr_sorted, reduce=reduce, include_self=False)
    else:
        raise ValueError(f"Unsupported coalesce reduce mode: {reduce}")
    return out_ei, out_attr
