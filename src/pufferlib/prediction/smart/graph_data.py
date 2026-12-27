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


_GRAPH_CPP_PROBED = False
_COLLATE_3SLAB_OP = None
_CLONE_3SLAB_OP = None
_H2D_COPY_OP = None
_COLLATE_WORKERS: int | None = None
_SLAB_DTYPES = frozenset((torch.float32, torch.int64, torch.bool))


def _get_graph_cpp_ops():
    global _GRAPH_CPP_PROBED, _COLLATE_3SLAB_OP, _CLONE_3SLAB_OP, _H2D_COPY_OP
    if not _GRAPH_CPP_PROBED:
        _GRAPH_CPP_PROBED = True
        try:
            import pufferlib._C  # noqa: F401

            _COLLATE_3SLAB_OP = getattr(torch.ops.pufferlib, "collate_tensors_3slab_cpu", None)
            _CLONE_3SLAB_OP = getattr(torch.ops.pufferlib, "clone_batch_3slab_cpu", None)
            _H2D_COPY_OP = getattr(torch.ops.pufferlib, "wosac_h2d_copy_cuda", None)
        except (ImportError, AttributeError):
            pass
    return _COLLATE_3SLAB_OP, _H2D_COPY_OP


def _get_collate_workers() -> int:
    global _COLLATE_WORKERS
    if _COLLATE_WORKERS is None:
        try:
            from pufferlib.hardware import conservative_cpu_workers

            _COLLATE_WORKERS = conservative_cpu_workers(max_workers=16)
        except Exception:
            _COLLATE_WORKERS = 4
    return _COLLATE_WORKERS


def _normalize_target_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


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

    def copy_to(self, device: torch.device | str, non_blocking: bool = False) -> NodeStore:
        target_dev = _normalize_target_device(device)
        out = NodeStore()
        for k, v in self.items():
            if torch.is_tensor(v):
                if v.device == target_dev:
                    out[k] = v.clone()
                else:
                    out[k] = v.to(device=target_dev, non_blocking=non_blocking)
            else:
                out[k] = v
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

    def copy_to(self, device: torch.device | str, non_blocking: bool = False) -> HeteroData:
        return HeteroData({k: v.copy_to(device=device, non_blocking=non_blocking) for k, v in self._stores.items()})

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
        slabs: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        super().__init__(stores)
        self.num_graphs = num_graphs
        self._slice_dict: dict[str, dict[str, torch.Tensor]] = slice_dict or {}
        self._max_graph_nodes: dict[str, int] = max_graph_nodes or {}
        self._slabs: tuple[torch.Tensor, ...] | None = slabs
        self._slab_clone_plan: tuple | None = None

    @classmethod
    def from_data_list(cls, data_list: Sequence[HeteroData]) -> Batch:
        if not data_list:
            return cls(num_graphs=0)

        num_graphs = len(data_list)
        node_types = list(data_list[0].node_types)
        stores: dict[str, NodeStore] = {}
        slice_dict: dict[str, dict[str, torch.Tensor]] = {}
        max_graph_nodes: dict[str, int] = {}

        collate_op, _ = _get_graph_cpp_ops()
        use_3slab = collate_op is not None and num_graphs >= 2

        flat_tensors: list[torch.Tensor] = []
        group_lens: list[int] = []
        group_modes: list[int] = []
        group_targets: list[tuple[str, str]] = []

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
                    if use_3slab:
                        flat_tensors.append(counts)
                        group_lens.append(1)
                        group_modes.append(2)
                        group_targets.append((ntype, key))
                    else:
                        out_store[key] = counts.clone()
                elif torch.is_tensor(v0):
                    can_slab = (
                        use_3slab
                        and v0.device.type == "cpu"
                        and v0.dtype in _SLAB_DTYPES
                        and not v0.requires_grad
                        and all(
                            torch.is_tensor(v)
                            and v.device.type == "cpu"
                            and v.dtype == v0.dtype
                            and v.ndim == v0.ndim
                            and (v0.ndim == 0 or v.shape[1:] == v0.shape[1:])
                            and not v.requires_grad
                            for v in vals
                        )
                    )
                    if v0.ndim == 0:
                        if can_slab:
                            flat_tensors.extend(vals)
                            group_lens.append(num_graphs)
                            group_modes.append(1)
                            group_targets.append((ntype, key))
                        else:
                            out_store[key] = torch.stack(vals, dim=0)
                    else:
                        if can_slab:
                            flat_tensors.extend(vals)
                            group_lens.append(num_graphs)
                            group_modes.append(0)
                            group_targets.append((ntype, key))
                        else:
                            out_store[key] = torch.cat(vals, dim=0)
                        k_counts_list = [v.shape[0] for v in vals]
                        if k_counts_list == counts_list:
                            ntype_slices[key] = ptr
                        else:
                            k_counts = torch.tensor(k_counts_list, dtype=torch.long)
                            k_ptr = torch.zeros(num_graphs + 1, dtype=torch.long)
                            torch.cumsum(k_counts, dim=0, out=k_ptr[1:])
                            ntype_slices[key] = k_ptr
                elif isinstance(v0, (int, bool)):
                    t_val = torch.tensor(vals, dtype=torch.long)
                    if use_3slab:
                        flat_tensors.append(t_val)
                        group_lens.append(1)
                        group_modes.append(2)
                        group_targets.append((ntype, key))
                    else:
                        out_store[key] = t_val
                elif isinstance(v0, float):
                    t_val = torch.tensor(vals, dtype=torch.float32)
                    if use_3slab:
                        flat_tensors.append(t_val)
                        group_lens.append(1)
                        group_modes.append(2)
                        group_targets.append((ntype, key))
                    else:
                        out_store[key] = t_val
                else:
                    out_store[key] = vals

            if "num_nodes" not in out_store and not (use_3slab and (ntype, "num_nodes") in group_targets):
                if use_3slab:
                    flat_tensors.append(counts)
                    group_lens.append(1)
                    group_modes.append(2)
                    group_targets.append((ntype, "num_nodes"))
                else:
                    out_store["num_nodes"] = counts.clone()

            if use_3slab:
                flat_tensors.append(batch_vec)
                group_lens.append(1)
                group_modes.append(2)
                group_targets.append((ntype, "batch"))
                flat_tensors.append(ptr)
                group_lens.append(1)
                group_modes.append(2)
                group_targets.append((ntype, "ptr"))
            else:
                out_store["batch"] = batch_vec
                out_store["ptr"] = ptr
            stores[ntype] = out_store
            slice_dict[ntype] = ntype_slices

        slabs_tuple: tuple[torch.Tensor, ...] | None = None
        if use_3slab and group_targets:
            res = collate_op(flat_tensors, group_lens, group_modes, _get_collate_workers())
            slabs_tuple = (res[0], res[1], res[2])
            for (ntype, key), view_t in zip(group_targets, res[3:]):
                stores[ntype][key] = view_t

        return cls(
            stores=stores,
            num_graphs=num_graphs,
            slice_dict=slice_dict,
            max_graph_nodes=max_graph_nodes,
            slabs=slabs_tuple,
        )

    def _rebind_slabs(
        self,
        new_slabs: tuple[torch.Tensor, ...],
        ptr_map: dict[int, torch.Tensor],
        fallback_fn,
    ) -> None:
        for store in self._stores.values():
            for k, v in list(store.items()):
                if torch.is_tensor(v):
                    ns = ptr_map.get(v.untyped_storage().data_ptr())
                    if (
                        ns is not None
                        and ns.dim() == 1
                        and not v.requires_grad
                        and v.is_contiguous()
                        and v.dtype == ns.dtype
                        and 0 <= v.storage_offset() <= ns.numel()
                        and v.numel() <= ns.numel() - v.storage_offset()
                    ):
                        store[k] = ns.narrow(0, v.storage_offset(), v.numel()).view(v.shape)
                    else:
                        store[k] = fallback_fn(v)
        self._slabs = new_slabs
        self._slab_clone_plan = None

    def _move_slice_dict(self, target_dev: torch.device, non_blocking: bool) -> None:
        moved_cache: dict[int, torch.Tensor] = {}
        for sd in self._slice_dict.values():
            for k, t in list(sd.items()):
                if torch.is_tensor(t) and t.device != target_dev:
                    tid = id(t)
                    mt = moved_cache.get(tid)
                    if mt is None:
                        mt = t.to(device=target_dev, non_blocking=non_blocking)
                        moved_cache[tid] = mt
                    sd[k] = mt

    def to(self, device: torch.device | str, non_blocking: bool = False) -> Batch:
        target_dev = _normalize_target_device(device)
        if self._slabs is None:
            super().to(device=target_dev, non_blocking=non_blocking)
            self._move_slice_dict(target_dev, non_blocking)
            return self
        _, h2d_op = _get_graph_cpp_ops()
        ptr_map: dict[int, torch.Tensor] = {}
        new_slabs: list[torch.Tensor] = []
        all_same_dev = True
        for s in self._slabs:
            if s.numel() == 0:
                ns = s.to(device=target_dev, non_blocking=non_blocking)
            elif s.device == target_dev:
                ns = s
            else:
                all_same_dev = False
                if (
                    target_dev.type == "cuda"
                    and s.device.type == "cpu"
                    and not s.is_pinned()
                    and not s.requires_grad
                    and s.nbytes >= 4 * 1024 * 1024
                    and h2d_op is not None
                ):
                    ns = h2d_op(s, int(target_dev.index or 0), 4)
                else:
                    ns = s.to(device=target_dev, non_blocking=non_blocking)
            if s.numel() > 0:
                ptr_map[s.untyped_storage().data_ptr()] = ns
            new_slabs.append(ns)
        if all_same_dev:
            mutated = False
            for store in self._stores.values():
                for k, v in list(store.items()):
                    if torch.is_tensor(v) and v.device != target_dev:
                        store[k] = v.to(device=target_dev, non_blocking=non_blocking)
                        mutated = True
            if mutated:
                self._slab_clone_plan = None
            self._move_slice_dict(target_dev, non_blocking)
            return self
        self._rebind_slabs(
            tuple(new_slabs),
            ptr_map,
            lambda v: v.to(device=target_dev, non_blocking=non_blocking),
        )
        self._move_slice_dict(target_dev, non_blocking)
        return self

    def pin_memory(self) -> Batch:
        if self._slabs is None:
            super().pin_memory()
            return self
        ptr_map: dict[int, torch.Tensor] = {}
        new_slabs: list[torch.Tensor] = []
        for s in self._slabs:
            ns = s.pin_memory() if (s.numel() > 0 and not s.is_cuda and not s.is_pinned()) else s
            if s.numel() > 0:
                ptr_map[s.untyped_storage().data_ptr()] = ns
            new_slabs.append(ns)
        self._rebind_slabs(
            tuple(new_slabs),
            ptr_map,
            lambda v: v.pin_memory() if not v.is_cuda else v,
        )
        return self

    def copy_to(self, device: torch.device | str, non_blocking: bool = False) -> Batch:
        """Return an independent copy of this ``Batch`` on ``device`` without mutating ``self``."""
        target_dev = _normalize_target_device(device)
        if self._slabs is None:
            sd_cache: dict[int, torch.Tensor] = {}
            new_slice_dict: dict[str, dict[str, torch.Tensor]] = {}
            for nt, sd in self._slice_dict.items():
                nsd: dict[str, torch.Tensor] = {}
                for k, t in sd.items():
                    tid = id(t)
                    ct = sd_cache.get(tid)
                    if ct is None:
                        ct = t.clone()
                        sd_cache[tid] = ct
                    nsd[k] = ct
                new_slice_dict[nt] = nsd
            return Batch(
                stores={
                    k: v.copy_to(device=target_dev, non_blocking=non_blocking)
                    for k, v in self._stores.items()
                },
                num_graphs=self.num_graphs,
                slice_dict=new_slice_dict,
                max_graph_nodes=dict(self._max_graph_nodes),
            )

        if all(s.device == target_dev for s in self._slabs) and all(
            (not torch.is_tensor(v)) or v.device == target_dev
            for store in self._stores.values()
            for v in store.values()
        ):
            return self.clone()

        sd_cache = {}
        new_slice_dict = {}
        for nt, sd in self._slice_dict.items():
            nsd = {}
            for k, t in sd.items():
                tid = id(t)
                ct = sd_cache.get(tid)
                if ct is None:
                    ct = t.clone()
                    sd_cache[tid] = ct
                nsd[k] = ct
            new_slice_dict[nt] = nsd

        _, h2d_op = _get_graph_cpp_ops()
        ptr_map: dict[int, tuple[torch.Tensor, int]] = {}
        new_slabs: list[torch.Tensor] = []
        for s in self._slabs:
            if s.numel() == 0:
                ns = s.to(device=target_dev, non_blocking=non_blocking).clone()
            elif s.device == target_dev:
                ns = s.clone()
            elif (
                target_dev.type == "cuda"
                and s.device.type == "cpu"
                and not s.is_pinned()
                and not s.requires_grad
                and s.is_contiguous()
                and s.dim() == 1
                and s.storage_offset() == 0
                and s.nbytes >= 4 * 1024 * 1024
                and h2d_op is not None
            ):
                ns = h2d_op(s, int(target_dev.index or 0), 4)
            else:
                ns = s.to(device=target_dev, non_blocking=non_blocking)
            if s.numel() > 0 and s.dim() == 1 and s.storage_offset() == 0 and not s.requires_grad and s.is_contiguous():
                ptr_map[s.untyped_storage().data_ptr()] = (ns, s.numel())
            new_slabs.append(ns)

        new_stores: dict[str, NodeStore] = {}
        for nt, store in self._stores.items():
            ns_store = NodeStore()
            for k, v in store.items():
                if isinstance(v, torch.Tensor):
                    hit = ptr_map.get(v.untyped_storage().data_ptr())
                    if (
                        hit is not None
                        and not v.requires_grad
                        and v.is_contiguous()
                        and v.dtype == hit[0].dtype
                        and 0 <= v.storage_offset() <= hit[1]
                        and v.numel() <= hit[1] - v.storage_offset()
                    ):
                        ns_store[k] = hit[0].narrow(0, v.storage_offset(), v.numel()).view(v.shape)
                    elif v.device == target_dev:
                        ns_store[k] = v.clone()
                    else:
                        ns_store[k] = v.to(device=target_dev, non_blocking=non_blocking)
                else:
                    ns_store[k] = v
            new_stores[nt] = ns_store

        return Batch(
            stores=new_stores,
            num_graphs=self.num_graphs,
            slice_dict=new_slice_dict,
            max_graph_nodes=dict(self._max_graph_nodes),
            slabs=tuple(new_slabs),
        )

    def _get_slab_clone_plan(self):
        slabs = self._slabs
        if slabs is None or len(slabs) != 3:
            return None
        s0, s1, s2 = slabs
        for s in (s0, s1, s2):
            if (
                s.device.type != "cpu"
                or not s.is_contiguous()
                or s.dim() != 1
                or s.storage_offset() != 0
                or s.requires_grad
            ):
                return None
        slab_sig = (
            (s0.untyped_storage().data_ptr() if s0.numel() > 0 else 0, s0.numel(), s0.dtype),
            (s1.untyped_storage().data_ptr() if s1.numel() > 0 else 0, s1.numel(), s1.dtype),
            (s2.untyped_storage().data_ptr() if s2.numel() > 0 else 0, s2.numel(), s2.dtype),
        )
        plan = self._slab_clone_plan
        if plan is not None and plan[0] == slab_sig:
            # Verify no external store/tensor mutations occurred (immune to key deletion,
            # in-place requires_grad_/transpose_/resize_/set_, and Python id() ABA reuse)
            if len(self._stores) == plan[8] and all(
                (nt in self._stores) and len(self._stores[nt]) == nkeys for nt, nkeys in plan[9]
            ):
                valid = True
                for nt, k, kind, expected_meta in plan[7]:
                    store = self._stores[nt]
                    if k not in store:
                        valid = False
                        break
                    cur = store[k]
                    if kind == 1:
                        if (
                            not isinstance(cur, torch.Tensor)
                            or cur.requires_grad
                            or not cur.is_contiguous()
                            or cur.dtype != expected_meta[3]
                            or cur.storage_offset() != expected_meta[1]
                            or cur.shape != expected_meta[2]
                            or cur.untyped_storage().data_ptr() != expected_meta[0]
                        ):
                            valid = False
                            break
                    elif kind == -1:
                        if not isinstance(cur, torch.Tensor):
                            valid = False
                            break
                    else:
                        if isinstance(cur, torch.Tensor):
                            valid = False
                            break
                if valid:
                    return plan

        ptr_to_sid: dict[int, tuple[int, torch.dtype, int]] = {}
        for sid, s in enumerate(slabs):
            if s.numel() > 0:
                ptr_to_sid[s.untyped_storage().data_ptr()] = (sid, s.dtype, s.numel())

        view_slab_ids: list[int] = []
        view_offsets: list[int] = []
        view_numels: list[int] = []
        view_shapes_flat: list[int] = []
        view_shape_lens: list[int] = []
        store_entries: list[tuple[str, list[tuple[str, int]]]] = []
        orig_checks: list[tuple[str, str, int, Any]] = []
        store_lens: list[tuple[str, int]] = []
        # mode: >=0 index into C++ returned views, -1 fallback clone tensor, -2 non-tensor literal
        for nt, store in self._stores.items():
            entries: list[tuple[str, int]] = []
            store_lens.append((nt, len(store)))
            for k, v in store.items():
                if isinstance(v, torch.Tensor):
                    v_ptr = v.untyped_storage().data_ptr()
                    hit = ptr_to_sid.get(v_ptr)
                    if (
                        hit is not None
                        and not v.requires_grad
                        and v.is_contiguous()
                        and v.dtype == hit[1]
                        and 0 <= v.storage_offset() <= hit[2]
                        and v.numel() <= hit[2] - v.storage_offset()
                    ):
                        v_idx = len(view_slab_ids)
                        v_off = v.storage_offset()
                        shp = v.shape
                        view_slab_ids.append(hit[0])
                        view_offsets.append(v_off)
                        view_numels.append(v.numel())
                        view_shapes_flat.extend(shp)
                        view_shape_lens.append(len(shp))
                        entries.append((k, v_idx))
                        orig_checks.append((nt, k, 1, (v_ptr, v_off, shp, v.dtype)))
                    else:
                        entries.append((k, -1))
                        orig_checks.append((nt, k, -1, None))
                else:
                    entries.append((k, -2))
                    orig_checks.append((nt, k, -2, None))
            store_entries.append((nt, entries))

        plan = (
            slab_sig,
            view_slab_ids,
            view_offsets,
            view_numels,
            view_shapes_flat,
            view_shape_lens,
            store_entries,
            orig_checks,
            len(self._stores),
            store_lens,
        )
        self._slab_clone_plan = plan
        return plan

    def clone(self) -> Batch:
        sd_cache: dict[int, torch.Tensor] = {}
        new_slice_dict: dict[str, dict[str, torch.Tensor]] = {}
        for nt, sd in self._slice_dict.items():
            nsd: dict[str, torch.Tensor] = {}
            for k, t in sd.items():
                tid = id(t)
                ct = sd_cache.get(tid)
                if ct is None:
                    ct = t.clone()
                    sd_cache[tid] = ct
                nsd[k] = ct
            new_slice_dict[nt] = nsd

        if self._slabs is None:
            return Batch(
                stores={k: v.clone() for k, v in self._stores.items()},
                num_graphs=self.num_graphs,
                slice_dict=new_slice_dict,
                max_graph_nodes=dict(self._max_graph_nodes),
            )

        _get_graph_cpp_ops()
        clone_op = _CLONE_3SLAB_OP
        if clone_op is not None:
            plan = self._get_slab_clone_plan()
            if plan is not None:
                s0, s1, s2 = self._slabs
                res = clone_op(
                    s0, s1, s2,
                    plan[1], plan[2], plan[3], plan[4], plan[5],
                    _get_collate_workers(),
                )
                new_slabs_t = (res[0], res[1], res[2])
                new_stores: dict[str, NodeStore] = {}
                for nt, entries in plan[6]:
                    src_store = self._stores[nt]
                    d: dict[str, Any] = {}
                    for k, mode in entries:
                        if mode >= 0:
                            d[k] = res[3 + mode]
                        elif mode == -1:
                            d[k] = src_store[k].clone()
                        else:
                            d[k] = src_store[k]
                    new_stores[nt] = NodeStore(d)
                return Batch(
                    stores=new_stores,
                    num_graphs=self.num_graphs,
                    slice_dict=new_slice_dict,
                    max_graph_nodes=dict(self._max_graph_nodes),
                    slabs=new_slabs_t,
                )

        ptr_map: dict[int, tuple[torch.Tensor, int]] = {}
        new_slabs: list[torch.Tensor] = []
        for s in self._slabs:
            ns = s.clone()
            if s.numel() > 0 and s.dim() == 1 and s.storage_offset() == 0 and not s.requires_grad and s.is_contiguous():
                ptr_map[s.untyped_storage().data_ptr()] = (ns, s.numel())
            new_slabs.append(ns)
        new_stores = {}
        for nt, store in self._stores.items():
            ns_store = NodeStore()
            for k, v in store.items():
                if isinstance(v, torch.Tensor):
                    hit = ptr_map.get(v.untyped_storage().data_ptr())
                    if (
                        hit is not None
                        and not v.requires_grad
                        and v.is_contiguous()
                        and v.dtype == hit[0].dtype
                        and 0 <= v.storage_offset() <= hit[1]
                        and v.numel() <= hit[1] - v.storage_offset()
                    ):
                        ns_store[k] = hit[0].narrow(0, v.storage_offset(), v.numel()).view(v.shape)
                    else:
                        ns_store[k] = v.clone()
                else:
                    ns_store[k] = v
            new_stores[nt] = ns_store
        return Batch(
            stores=new_stores,
            num_graphs=self.num_graphs,
            slice_dict=new_slice_dict,
            max_graph_nodes=dict(self._max_graph_nodes),
            slabs=tuple(new_slabs),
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
        n_rows = adj.shape[1]
        n_cols = adj.shape[2]
        idx = adj.nonzero(as_tuple=False)
        if idx.numel() == 0:
            return adj.new_empty((2, 0), dtype=torch.long), adj.new_empty((0,))
        b_idx, r_idx, c_idx = idx[:, 0], idx[:, 1], idx[:, 2]
        edge_index = torch.stack((b_idx * n_rows + r_idx, b_idx * n_cols + c_idx), dim=0)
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

    max_col = int(edge_index[1].max().item()) + 1
    col_stride = max(int(num_nodes) if num_nodes is not None else 0, max_col, 1)

    keys = edge_index[0] * col_stride + edge_index[1]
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
