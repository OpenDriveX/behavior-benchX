# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Datasets for prediction model training.

WaymoBinaryDataset: Loads .bin files for supervised pretraining.
OnPolicyDataset: Loads .pt files from transition collection for fine-tuning.
"""

import math
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from pufferlib.prediction.binary_reader import list_binary_files, read_binary_scenario
from pufferlib.prediction.map_tokenizer import load_map_codebook, tokenize_roads, tokenize_roads_prepacked
from pufferlib.prediction.smart.graph_data import Batch, HeteroData
from pufferlib.prediction.trajectory_tokenizer import (
    _get_codebook_blas_views,
    compute_token_data,
    load_motion_codebook,
)

_DS_CPP_PROBED = False
_READ_FAST_OP = None
_CLEAN_TRAJ_OP = None
_FINALIZE_AGENT_OP = None
_STAGE1_BATCH_OP = None
_MATCH_MAP_MT_OP = None
_MATCH_MOTION_MT_OP = None


def _get_dataset_cpp_ops():
    global _DS_CPP_PROBED, _READ_FAST_OP, _CLEAN_TRAJ_OP, _FINALIZE_AGENT_OP
    global _STAGE1_BATCH_OP, _MATCH_MAP_MT_OP, _MATCH_MOTION_MT_OP
    if not _DS_CPP_PROBED:
        _DS_CPP_PROBED = True
        try:
            import pufferlib._C  # noqa: F401

            _READ_FAST_OP = getattr(torch.ops.pufferlib, "read_binary_scenario_tensors_cpu", None)
            _CLEAN_TRAJ_OP = getattr(torch.ops.pufferlib, "clean_agent_trajectories_cpu", None)
            _FINALIZE_AGENT_OP = getattr(torch.ops.pufferlib, "finalize_agent_metadata_cpu", None)
            _STAGE1_BATCH_OP = getattr(torch.ops.pufferlib, "prepare_scenarios_stage1_cpu", None)
            _MATCH_MAP_MT_OP = getattr(torch.ops.pufferlib, "match_map_tokens_local_mt_cpu", None)
            _MATCH_MOTION_MT_OP = getattr(torch.ops.pufferlib, "match_tokens_multi_type_step_update_mt_cpu", None)
        except (ImportError, AttributeError):
            pass
    return (
        _READ_FAST_OP,
        _CLEAN_TRAJ_OP,
        _FINALIZE_AGENT_OP,
        _STAGE1_BATCH_OP,
        _MATCH_MAP_MT_OP,
        _MATCH_MOTION_MT_OP,
    )


class WaymoBinaryDataset(Dataset):
    """Dataset that loads Waymo .bin files and produces HeteroData for training.

    Processes each scenario into the format expected by the SMART-based model:
    - Agent trajectories with positions, headings, velocities
    - GT motion tokens via polygon contour matching (original SMART codebook)
    - Map tokens via road polyline tokenization
    - Vehicles (type==1), pedestrians (type==2), and cyclists (type==3) are included.
    """

    def __init__(self,
                 data_dir: str,
                 split: str = 'training',
                 num_historical_steps: int = 11,
                 num_future_steps: int = 80,
                 max_agents: int = -1,
                 max_files: int = -1,
                 shift: int = 5,
                 cache_dir: str | None = None,
                 num_actions: int = -1,
                 num_workers: int | str = "auto"):
        self.data_dir = data_dir
        self.split = split
        self.num_historical_steps = num_historical_steps
        self.num_future_steps = num_future_steps
        self.max_agents = max_agents
        self.shift = shift
        # Handle string "None" from .ini config
        self.cache_dir = None if cache_dir in (None, 'None', '') else cache_dir
        self.cache_hits = 0
        self.cache_misses = 0
        self._num_workers_spec = num_workers
        self._resolved_prep_workers: int | None = None
        # Ephemeral pop-once sequential lookahead window (zero cross-run or repeat-access caching)
        self._last_idx: int = -2
        self._prefetch_buf: dict[int, HeteroData] = {}
        self._prefetch_window: int = 32

        self.file_list = list_binary_files(data_dir, split)
        if max_files > 0:
            self.file_list = self.file_list[:max_files]

        # Log cache status
        if self.cache_dir:
            cache_split_dir = os.path.join(self.cache_dir, self.split)
            if os.path.isdir(cache_split_dir):
                cached = len([f for f in os.listdir(cache_split_dir) if f.endswith('.pt')])
            else:
                cached = 0
            print(f"  [{split}] {len(self.file_list)} files, "
                  f"cache: {cached}/{len(self.file_list)} "
                  f"({cache_split_dir})")
        else:
            print(f"  [{split}] {len(self.file_list)} files, cache: disabled")

        self.map_codebook = load_map_codebook()
        motion_data = load_motion_codebook()
        cb_map = motion_data.get("_ro_token", motion_data["token"])
        codebook_veh = cb_map["veh"]  # (2048, 4, 2)
        if num_actions > 0 and num_actions < codebook_veh.shape[0]:
            self.motion_codebook_veh = codebook_veh[:num_actions]
            self._motion_handles = None
        else:
            self.motion_codebook_veh = codebook_veh
            _, _, _, _, _, h_veh = _get_codebook_blas_views(cb_map["veh"], ensure_live=True)
            _, _, _, _, _, h_ped = _get_codebook_blas_views(cb_map["ped"], ensure_live=True)
            _, _, _, _, _, h_cyc = _get_codebook_blas_views(cb_map["cyc"], ensure_live=True)
            self._motion_handles = (h_veh, h_ped, h_cyc) if (h_veh > 0 and h_ped > 0 and h_cyc > 0) else None

    def __len__(self):
        return len(self.file_list)

    def _resolve_prep_workers(self) -> int:
        if self._resolved_prep_workers is None:
            from pufferlib.hardware import is_auto, probe_hardware, resolve_num_workers

            if is_auto(self._num_workers_spec):
                hw = probe_hardware()
                self._resolved_prep_workers = max(
                    1, min(hw.effective_physical_cores, 24, max(1, len(self.file_list)))
                )
            else:
                self._resolved_prep_workers = resolve_num_workers(
                    self._num_workers_spec,
                    workload="drive_eval_pdm",
                    num_items=max(1, len(self.file_list)),
                    in_process=True,
                )
        return self._resolved_prep_workers

    def _load_batch_native(
        self, indices: list[int], num_workers: int | None = None
    ) -> dict[int, HeteroData] | None:
        """Multi-threaded C++ Stage-1 + NumPy SVML trig + MT map/motion token matching (0 token flips)."""
        if not indices or self._motion_handles is None:
            return None
        _, _, _, stage1_op, match_map_mt, match_motion_mt = _get_dataset_cpp_ops()
        if stage1_op is None or match_map_mt is None or match_motion_mt is None:
            return None

        sample_flat_f64_t = self.map_codebook.get("_sample_flat_f64_t")
        sample_sq_f64_t = self.map_codebook.get("_sample_sq_f64_t")
        map_cb_handle = int(self.map_codebook.get("_map_cb_handle", -1))
        if sample_flat_f64_t is None or sample_sq_f64_t is None:
            sample_flat_f64 = np.ascontiguousarray(
                self.map_codebook["sample_pt"].numpy().reshape(-1, 6), dtype=np.float64
            )
            sample_sq_f64 = np.ascontiguousarray((sample_flat_f64 * sample_flat_f64).sum(axis=1))
            sample_flat_f64_t = torch.from_numpy(sample_flat_f64)
            sample_sq_f64_t = torch.from_numpy(sample_sq_f64)

        nw = self._resolve_prep_workers() if num_workers is None else max(1, int(num_workers))
        T = self.num_historical_steps + self.num_future_steps
        filepaths = [str(self.file_list[i]) for i in indices]

        (
            position,
            heading,
            velocity,
            valid_mask,
            agent_type,
            shape,
            category,
            agent_valid_mask,
            agent_center_pos,
            cur_x,
            cur_y,
            cur_h,
            valid_prev,
            prev_pos,
            prev_h,
            pt_pos,
            pt_ori,
            pt_raw_xy,
            pt_type,
            pt_pl_type,
            pt_side,
            pt_valid_mask,
            pt_pred_mask,
            pt_target_mask,
            pt_traj_pos,
            pt_pl_idx,
            agent_ptr,
            pt_ptr,
            av_indices,
            pt_empty,
            ok_mask,
        ) = stage1_op(filepaths, T, self.num_historical_steps, self.shift, self.max_agents, nw)

        N_tot = int(position.shape[0])
        M_tot = int(pt_ori.shape[0])
        num_tokens = (T - 1) // self.shift

        # Stage 2: Batched NumPy SVML cos/sin + multi-threaded MapKdTree matching (0 flips)
        if M_tot > 0:
            pt_ori_np = pt_ori.numpy()
            pt_cos_t = torch.from_numpy(np.cos(pt_ori_np))
            pt_sin_t = torch.from_numpy(np.sin(pt_ori_np))
            pt_token_idx = match_map_mt(
                pt_raw_xy, pt_cos_t, pt_sin_t, sample_flat_f64_t, sample_sq_f64_t, map_cb_handle, nw
            )
        else:
            pt_token_idx = torch.empty((0,), dtype=torch.int64)

        # Stage 3: Batched NumPy SVML cos/sin + multi-threaded MotionKdTree matching (0 flips)
        token_idx = torch.empty((N_tot, num_tokens), dtype=torch.int64)
        token_pos = torch.empty((N_tot, num_tokens, 2), dtype=torch.float32)
        token_heading = torch.empty((N_tot, num_tokens), dtype=torch.float32)
        if N_tot > 0 and num_tokens > 0:
            h_veh, h_ped, h_cyc = self._motion_handles
            cur_h_np = cur_h.numpy()
            cos_cur_t = torch.from_numpy(np.cos(cur_h_np))
            sin_cur_t = torch.from_numpy(np.sin(cur_h_np))
            prev_h_np = prev_h.numpy()
            cos_f32 = np.empty(N_tot, dtype=np.float32)
            sin_f32 = np.empty(N_tot, dtype=np.float32)
            cos_t = torch.from_numpy(cos_f32)
            sin_t = torch.from_numpy(sin_f32)
            for step_idx in range(num_tokens):
                np.cos(prev_h_np, out=cos_f32)
                np.sin(prev_h_np, out=sin_f32)
                match_motion_mt(
                    cur_x,
                    cur_y,
                    cos_cur_t,
                    sin_cur_t,
                    prev_pos,
                    prev_h,
                    cos_t,
                    sin_t,
                    valid_prev,
                    agent_type,
                    agent_center_pos,
                    h_veh,
                    h_ped,
                    h_cyc,
                    token_idx,
                    token_pos,
                    token_heading,
                    step_idx,
                    nw,
                )

        aptr = agent_ptr.tolist()
        pptr = pt_ptr.tolist()
        av_list = av_indices.tolist()
        pemp_list = pt_empty.tolist()
        ok_list = ok_mask.tolist()

        out_map: dict[int, HeteroData] = {}
        for b, ds_idx in enumerate(indices):
            if not ok_list[b]:
                continue
            a0, a1 = aptr[b], aptr[b + 1]
            m0, m1 = pptr[b], pptr[b + 1]
            if pemp_list[b] and m0 < m1:
                pt_token_idx[m0] = 0
            data = HeteroData()
            data["agent"] = {
                "position": position[a0:a1],
                "heading": heading[a0:a1],
                "velocity": velocity[a0:a1],
                "valid_mask": valid_mask[a0:a1],
                "type": agent_type[a0:a1],
                "shape": shape[a0:a1],
                "category": category[a0:a1],
                "num_nodes": a1 - a0,
                "av_index": av_list[b],
                "token_pos": token_pos[a0:a1],
                "token_heading": token_heading[a0:a1],
                "token_idx": token_idx[a0:a1],
                "agent_valid_mask": agent_valid_mask[a0:a1],
            }
            data["pt_token"] = {
                "position": pt_pos[m0:m1],
                "orientation": pt_ori[m0:m1],
                "token_idx": pt_token_idx[m0:m1],
                "type": pt_type[m0:m1],
                "pl_type": pt_pl_type[m0:m1],
                "side": pt_side[m0:m1],
                "num_nodes": m1 - m0,
                "pt_valid_mask": pt_valid_mask[m0:m1],
                "pt_pred_mask": pt_pred_mask[m0:m1],
                "pt_target_mask": pt_target_mask[m0:m1],
                "traj_pos": pt_traj_pos[m0:m1],
                "polygon_idx": pt_pl_idx[m0:m1],
            }
            if a1 > a0:
                data._center_pos = agent_center_pos[a0].numpy().copy()
            out_map[ds_idx] = data
        return out_map

    def load_batch(self, indices, num_workers: int | None = None) -> list[HeteroData]:
        """Load a list of scenario indices using the multi-threaded native pipeline when available."""
        n_files = len(self.file_list)
        norm_indices = [int(i) + n_files if int(i) < 0 else int(i) for i in indices]
        if not norm_indices:
            return []
        if (
            self.cache_dir is None
            and self._motion_handles is not None
            and len(norm_indices) >= 2
            and torch.utils.data.get_worker_info() is None
        ):
            unique_ok = all(0 <= i < n_files for i in norm_indices) and (len(set(norm_indices)) == len(norm_indices))
            if unique_ok:
                loaded = self._load_batch_native(norm_indices, num_workers=num_workers)
                if loaded is not None:
                    return [loaded[i] if i in loaded else self._getitem_single(i) for i in norm_indices]
        return [self[i] for i in norm_indices]

    def _try_prefetch_window(self, start_idx: int) -> bool:
        n_files = len(self.file_list)
        end_idx = min(n_files, start_idx + self._prefetch_window)
        if end_idx - start_idx < 2:
            return False
        indices = list(range(start_idx, end_idx))
        loaded = self._load_batch_native(indices)
        if not loaded:
            return False
        self._prefetch_buf = loaded
        self._prefetch_window = min(256, self._prefetch_window * 2)
        return True

    def _getitem_single(self, idx: int) -> HeteroData:
        filepath = self.file_list[idx]

        # Check cache (split subdirectory prevents train/val collision)
        if self.cache_dir:
            cache_path = os.path.join(
                self.cache_dir, self.split,
                Path(filepath).stem + '.pt')
            if os.path.exists(cache_path):
                self.cache_hits += 1
                return torch.load(cache_path, weights_only=False)
            self.cache_misses += 1

        _read_fast = _get_dataset_cpp_ops()[0]

        if _read_fast is not None:
            T = self.num_historical_steps + self.num_future_steps
            pos_t, head_t, vel_t, valid_t, type_t, shape_t, sdc_t, px_t, py_t, off_t, rtype_t, pltype_t = _read_fast(
                filepath, T
            )
            data = self._process_tensors_torch(
                pos_t,
                head_t,
                vel_t,
                valid_t,
                type_t,
                shape_t,
                int(sdc_t.item()),
                prepacked_roads=(px_t, py_t, off_t, rtype_t, pltype_t),
            )
        else:
            scenario = read_binary_scenario(filepath)
            data = self._process_scenario(scenario)

        # Save to cache
        if self.cache_dir:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            torch.save(data, cache_path)

        return data

    def __getitem__(self, idx) -> HeteroData:
        n_files = len(self.file_list)
        norm_idx = idx + n_files if idx < 0 else idx

        # Pop-once ephemeral sequential lookahead hit (never retains consumed items;
        # any non-sequential jump clears the lookahead window immediately).
        if norm_idx == self._last_idx + 1 and norm_idx in self._prefetch_buf:
            item = self._prefetch_buf.pop(norm_idx)
            self._last_idx = norm_idx
            return item

        if self._prefetch_buf:
            self._prefetch_buf.clear()

        if (
            self.cache_dir is None
            and self._motion_handles is not None
            and norm_idx >= 0
            and norm_idx == self._last_idx + 1
            and norm_idx + 1 < n_files
            and torch.utils.data.get_worker_info() is None
        ):
            if self._try_prefetch_window(norm_idx):
                item = self._prefetch_buf.pop(norm_idx, None)
                if item is not None:
                    self._last_idx = norm_idx
                    return item
        elif norm_idx != self._last_idx + 1:
            self._prefetch_window = 32

        data = self._getitem_single(idx)
        self._last_idx = norm_idx
        return data

    def _process_scenario(self, scenario: dict) -> HeteroData:
        """Convert binary scenario to HeteroData."""
        objects = scenario['objects']
        roads = scenario['roads']
        sdc_index = scenario['sdc_track_index']

        T = self.num_historical_steps + self.num_future_steps  # 91

        # --- Filter to vehicles, pedestrians, and cyclists (types 1, 2, 3) ---
        agent_indices = [i for i, obj in enumerate(objects) if obj['type'] in (1, 2, 3)]
        if len(agent_indices) == 0:
            agent_indices = [sdc_index] if sdc_index >= 0 else [0]
        objects = [objects[i] for i in agent_indices]
        # Update sdc_index
        if sdc_index in agent_indices:
            sdc_index = agent_indices.index(sdc_index)
        else:
            sdc_index = 0

        N = len(objects)

        # Select closest agents to SDC if max_agents limit is set
        if self.max_agents > 0 and N > self.max_agents and sdc_index >= 0:
            sdc_obj = objects[sdc_index]
            sdc_x = sdc_obj['traj_x'][self.num_historical_steps - 1]
            sdc_y = sdc_obj['traj_y'][self.num_historical_steps - 1]
            distances = []
            for obj in objects:
                ox = obj['traj_x'][self.num_historical_steps - 1]
                oy = obj['traj_y'][self.num_historical_steps - 1]
                distances.append((ox - sdc_x)**2 + (oy - sdc_y)**2)
            sorted_indices = np.argsort(distances)[:self.max_agents]
            objects = [objects[i] for i in sorted_indices]
            sdc_index = int(np.where(sorted_indices == sdc_index)[0][0]) if sdc_index in sorted_indices else 0
            N = len(objects)

        # Build agent arrays in NumPy first (avoids per-element PyTorch indexing overhead)
        pos_np = np.zeros((N, T, 2), dtype=np.float32)
        head_np = np.zeros((N, T), dtype=np.float32)
        vel_np = np.zeros((N, T, 2), dtype=np.float32)
        valid_np = np.zeros((N, T), dtype=bool)
        type_np = np.zeros((N,), dtype=np.int64)
        shape_np = np.zeros((N, T, 3), dtype=np.float32)  # width, length, height

        for i, obj in enumerate(objects):
            t_max = min(len(obj['traj_x']), T)
            pos_np[i, :t_max, 0] = obj['traj_x'][:t_max]
            pos_np[i, :t_max, 1] = obj['traj_y'][:t_max]
            head_np[i, :t_max] = obj['traj_heading'][:t_max]
            vel_np[i, :t_max, 0] = obj['traj_vx'][:t_max]
            vel_np[i, :t_max, 1] = obj['traj_vy'][:t_max]
            valid_np[i, :t_max] = obj['traj_valid'][:t_max] != 0
            # Map raw Waymo types to SMART indices: 1->0 (veh), 2->1 (ped), 3->2 (cyc)
            type_np[i] = obj['type'] - 1
            shape_np[i, :, 0] = obj['width']
            shape_np[i, :, 1] = obj['length']
            shape_np[i, :, 2] = obj['height']

        return self._process_tensors(pos_np, head_np, vel_np, valid_np, type_np, shape_np, sdc_index, roads=roads)

    def _process_tensors_torch(
        self,
        position: torch.Tensor,
        heading: torch.Tensor,
        velocity: torch.Tensor,
        valid_mask: torch.Tensor,
        agent_type: torch.Tensor,
        shape: torch.Tensor,
        sdc_index: int,
        prepacked_roads: tuple[torch.Tensor, ...],
    ) -> HeteroData:
        """Pure-PyTorch zero-NumPy-ping-pong HeteroData builder for C++ _read_fast path."""
        N, T, _ = position.shape

        if self.max_agents > 0 and N > self.max_agents and sdc_index >= 0:
            t_ref = self.num_historical_steps - 1
            pos_ref = position[:, t_ref].to(torch.float64)
            diff = pos_ref - pos_ref[sdc_index]
            distances = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]
            sorted_idx = torch.argsort(distances, stable=True)[:self.max_agents]
            position = position.index_select(0, sorted_idx).contiguous()
            heading = heading.index_select(0, sorted_idx).contiguous()
            velocity = velocity.index_select(0, sorted_idx).contiguous()
            valid_mask = valid_mask.index_select(0, sorted_idx).contiguous()
            agent_type = agent_type.index_select(0, sorted_idx).contiguous()
            shape = shape.index_select(0, sorted_idx).contiguous()
            matches = (sorted_idx == sdc_index).nonzero(as_tuple=False)
            sdc_index = int(matches[0].item()) if matches.numel() > 0 else 0
            N = int(sorted_idx.shape[0])

        t_center = self.num_historical_steps - 1
        sdc_i = max(0, min(sdc_index, N - 1))
        if bool(valid_mask[sdc_i, t_center].item()):
            center_pos = position[sdc_i, t_center].clone()
        else:
            valid_t = valid_mask[sdc_i].nonzero(as_tuple=False)
            if valid_t.numel() > 0:
                center_pos = position[sdc_i, int(valid_t[0].item())].clone()
            else:
                center_pos = torch.zeros(2, dtype=torch.float32)

        _, _clean_traj, _finalize_agent, _, _, _ = _get_dataset_cpp_ops()
        if _clean_traj is not None:
            _clean_traj(position, heading, velocity, valid_mask, center_pos)
        else:
            return self._process_tensors(
                position.numpy(),
                heading.numpy(),
                velocity.numpy(),
                valid_mask.numpy(),
                agent_type.numpy(),
                shape.numpy(),
                sdc_index,
                prepacked_roads=prepacked_roads,
            )

        token_data = compute_token_data(
            positions=position,
            headings=heading,
            valid_masks=valid_mask,
            shift=self.shift,
            codebook=self.motion_codebook_veh,
            agent_types=agent_type,
            center_pos=center_pos,
            motion_handles=self._motion_handles,
        )

        # Single-thread C++ helper: centers position in-place + computes token_valid + category
        if _finalize_agent is not None:
            token_valid, category = _finalize_agent(
                position, valid_mask, center_pos, int(sdc_index), int(self.num_historical_steps), int(self.shift), 32
            )
        else:
            position.sub_(center_pos)
            num_tokens = (T - 1) // self.shift
            end_idx = num_tokens * self.shift
            token_valid = (
                valid_mask[:, self.shift:end_idx + 1:self.shift]
                & valid_mask[:, :end_idx - self.shift + 1:self.shift]
            )
            category = torch.zeros(N, dtype=torch.long)
            vehicle2pred = valid_mask[:, self.num_historical_steps:].any(dim=1)
            if 0 <= sdc_index < N:
                vehicle2pred[sdc_index] = False
            max_pred_agents = 32
            if int(vehicle2pred.sum().item()) > max_pred_agents:
                sdc_pos = position[max(0, sdc_index), self.num_historical_steps - 1, :2]
                dist = torch.linalg.vector_norm(position[:, self.num_historical_steps - 1, :2] - sdc_pos, ord=2, dim=-1)
                dist[~vehicle2pred] = float('inf')
                _, sorted_idx = dist.sort()
                vehicle2pred.fill_(False)
                vehicle2pred[sorted_idx[:max_pred_agents]] = True
            category[vehicle2pred] = 3
            if 0 <= sdc_index < N:
                category[sdc_index] = 5

        map_data = tokenize_roads_prepacked(
            *prepacked_roads, self.map_codebook, center_pos=center_pos, include_edge_index=False
        )

        data = HeteroData()
        data['agent'] = {
            'position': position,
            'heading': heading,
            'velocity': velocity,
            'valid_mask': valid_mask,
            'type': agent_type,
            'shape': shape,
            'category': category,
            'num_nodes': N,
            'av_index': max(0, sdc_index),
            'token_pos': token_data['token_pos'],
            'token_heading': token_data['token_heading'],
            'token_idx': token_data['token_idx'],
            'agent_valid_mask': token_valid,
        }
        data['pt_token'] = map_data['pt_token']
        return data

    def _process_tensors(
        self,
        pos_np: np.ndarray,
        head_np: np.ndarray,
        vel_np: np.ndarray,
        valid_np: np.ndarray,
        type_np: np.ndarray,
        shape_np: np.ndarray,
        sdc_index: int,
        roads: list[dict] | None = None,
        prepacked_roads: tuple[torch.Tensor, ...] | None = None,
    ) -> HeteroData:
        """Build HeteroData from dense agent arrays + raw or prepacked roads."""
        N, T, _ = pos_np.shape

        # Select closest agents to SDC if max_agents limit is set
        if self.max_agents > 0 and N > self.max_agents and sdc_index >= 0:
            t_ref = self.num_historical_steps - 1
            sdc_xy = pos_np[sdc_index, t_ref].astype(np.float64)
            diff = pos_np[:, t_ref].astype(np.float64) - sdc_xy
            distances = diff[:, 0] ** 2 + diff[:, 1] ** 2
            sorted_indices = np.argsort(distances)[:self.max_agents]
            pos_np = np.ascontiguousarray(pos_np[sorted_indices])
            head_np = np.ascontiguousarray(head_np[sorted_indices])
            vel_np = np.ascontiguousarray(vel_np[sorted_indices])
            valid_np = np.ascontiguousarray(valid_np[sorted_indices])
            type_np = np.ascontiguousarray(type_np[sorted_indices])
            shape_np = np.ascontiguousarray(shape_np[sorted_indices])
            matches = np.where(sorted_indices == sdc_index)[0]
            sdc_index = int(matches[0]) if matches.size > 0 else 0
            N = len(sorted_indices)

        # --- Determine scene center (SDC at last historical step) ---
        t_center = self.num_historical_steps - 1
        sdc_i = max(0, min(sdc_index, N - 1))
        if valid_np[sdc_i, t_center]:
            center_pos_np = pos_np[sdc_i, t_center].copy()
        else:
            valid_t = np.flatnonzero(valid_np[sdc_i])
            if valid_t.size > 0:
                center_pos_np = pos_np[sdc_i, int(valid_t[0])].copy()
            else:
                center_pos_np = np.zeros(2, dtype=np.float32)

        position = torch.from_numpy(pos_np)
        heading = torch.from_numpy(head_np)
        velocity = torch.from_numpy(vel_np)
        valid_mask = torch.from_numpy(valid_np)
        agent_type = torch.from_numpy(type_np)
        shape = torch.from_numpy(shape_np)
        center_pos = torch.from_numpy(center_pos_np)

        # --- Fill invalid positions with nearest valid + clean >1.0 rad heading jumps ---
        _clean_traj = _get_dataset_cpp_ops()[1]
        if _clean_traj is not None and position.is_contiguous() and heading.is_contiguous() and velocity.is_contiguous() and valid_mask.is_contiguous():
            _clean_traj(position, heading, velocity, valid_mask, center_pos)
        else:
            any_valid = valid_np.any(axis=1)
            if not any_valid.all():
                pos_np[~any_valid] = center_pos_np
            valid_rows = np.flatnonzero(any_valid)
            if valid_rows.size > 0:
                v_sub = valid_np[valid_rows]
                first_valid = np.argmax(v_sub, axis=1)
                t_grid = np.arange(T, dtype=np.int64)[None, :]
                fwd_idx = np.maximum.accumulate(np.where(v_sub, t_grid, 0), axis=1)
                fill_idx = np.where(t_grid < first_valid[:, None], first_valid[:, None], fwd_idx)
                r_idx = valid_rows[:, None]
                pos_np[valid_rows] = pos_np[r_idx, fill_idx]
                head_np[valid_rows] = head_np[r_idx, fill_idx]
                vel_np[valid_rows] = vel_np[r_idx, fill_idx]

                two_pi = 2.0 * math.pi
                dh_all = np.fmod(np.abs(head_np[valid_rows, 1:] - head_np[valid_rows, :-1]).astype(np.float64), two_pi)
                dh_all = np.minimum(dh_all, two_pi - dh_all)
                jump_mask = (dh_all > 1.0).any(axis=1)
                for row_i in valid_rows[jump_mask]:
                    vt = np.flatnonzero(valid_np[row_i])
                    if vt.size <= 1:
                        continue
                    h_row = head_np[row_i]
                    prev_h = float(h_row[int(vt[0])])
                    for t_idx in vt[1:]:
                        ti = int(t_idx)
                        cur_h = float(h_row[ti])
                        hdiff = math.fmod(abs(float(np.float32(cur_h) - np.float32(prev_h))), two_pi)
                        hdiff = min(hdiff, two_pi - hdiff)
                        if hdiff > 1.0:
                            h_row[ti] = prev_h
                        else:
                            prev_h = cur_h

        # --- Compute GT motion tokens via codebook matching ---
        # Pass filled (un-centered) positions/headings so agents with
        # invalid t=0 data still get correct matching.
        token_data = compute_token_data(
            positions=position.numpy(),
            headings=heading.numpy(),
            valid_masks=valid_mask.numpy(),
            shift=self.shift, codebook=self.motion_codebook_veh,
            agent_types=agent_type.numpy())
        # token_data keys: token_idx (N, 18)

        # --- Center all agent positions on scene center ---
        position = position - center_pos.unsqueeze(0).unsqueeze(0)

        # --- Token positions and headings from codebook matching ---
        # Use matched contour positions/headings (not GT) to match original SMART.
        # The model must learn to predict next tokens from the same distribution
        # it sees during autoregressive inference.
        num_tokens = (T - 1) // self.shift
        # Center matched positions the same way as GT positions
        token_pos = token_data['token_pos'] - center_pos.unsqueeze(0)  # (N, 18, 2)
        token_heading_gt = token_data['token_heading']                  # (N, 18)
        end_idx = num_tokens * self.shift
        token_valid = valid_mask[:, self.shift:end_idx + 1:self.shift] & valid_mask[:, :end_idx - self.shift + 1:self.shift]

        # Category: 3 for agents to predict, 0 for background
        # Following original SMART: max 32 prediction targets, closest to SDC
        category = torch.zeros(N, dtype=torch.long)
        has_future = valid_mask[:, self.num_historical_steps:].any(dim=1)
        vehicle2pred = has_future.clone()
        if sdc_index >= 0 and sdc_index < N:
            vehicle2pred[sdc_index] = False  # SDC gets category=5 separately
        max_pred_agents = 32
        if vehicle2pred.sum() > max_pred_agents:
            # Keep closest 32 to SDC (matching original SMART clip logic)
            sdc_pos = position[max(0, sdc_index), self.num_historical_steps - 1, :2]
            dist = torch.linalg.vector_norm(position[:, self.num_historical_steps - 1, :2] - sdc_pos, ord=2, dim=-1)
            dist[~vehicle2pred] = float('inf')
            _, sorted_idx = dist.sort()
            vehicle2pred.fill_(False)
            vehicle2pred[sorted_idx[:max_pred_agents]] = True
        category[vehicle2pred] = 3
        if sdc_index >= 0 and sdc_index < N:
            category[sdc_index] = 5

        # Tokenize map
        if prepacked_roads is not None:
            map_data = tokenize_roads_prepacked(*prepacked_roads, self.map_codebook)
        else:
            map_data = tokenize_roads(roads or [], self.map_codebook)

        # --- Center map token positions on scene center ---
        map_data['pt_token']['position'][:, :2] -= center_pos
        map_data['map_save']['traj_pos'] -= center_pos.unsqueeze(0)

        # Build HeteroData
        data = HeteroData()

        # Agent data (per-step, full resolution for GT evaluation)
        data['agent'] = {}
        data['agent']['position'] = position      # (N, 91, 2)
        data['agent']['heading'] = heading         # (N, 91)
        data['agent']['velocity'] = velocity       # (N, 91, 2)
        data['agent']['valid_mask'] = valid_mask   # (N, 91)
        data['agent']['type'] = agent_type         # (N,)
        data['agent']['shape'] = shape             # (N, 91, 3)
        data['agent']['category'] = category       # (N,)
        data['agent']['num_nodes'] = N
        data['agent']['av_index'] = max(0, sdc_index)

        # Token-level data for agent decoder
        # Use GT positions/headings at shift boundaries (already centered)
        data['agent']['token_pos'] = token_pos                        # (N, 18, 2)
        data['agent']['token_heading'] = token_heading_gt             # (N, 18)
        data['agent']['token_idx'] = token_data['token_idx']          # (N, 18)
        data['agent']['agent_valid_mask'] = token_valid               # (N, 18)

        # Map token data
        for key, val in map_data['pt_token'].items():
            data['pt_token'][key] = val

        # Map visualization data
        data['pt_token']['traj_pos'] = map_data['map_save']['traj_pos']
        data['pt_token']['polygon_idx'] = map_data['token2pl_edge_index'][1]

        return data


class OnPolicyDataset(Dataset):
    """Dataset for fine-tuning on policy-collected transitions."""

    def __init__(self, transition_dir: str, max_files: int = -1):
        self.transition_dir = transition_dir
        self.file_list = sorted(Path(transition_dir).glob('*.pt'))
        if max_files > 0:
            self.file_list = self.file_list[:max_files]

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx) -> HeteroData:
        return torch.load(str(self.file_list[idx]), weights_only=False)


def create_dataloaders(config: dict, mode: str = 'pretrain',
                       distributed: bool = False) -> tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders.

    Args:
        config: Configuration dict.
        mode: 'pretrain' or 'finetune'.
        distributed: If True, use DistributedSampler for multi-GPU training.
    """
    from torch.utils.data.distributed import DistributedSampler

    data_cfg = config.get('data', config)
    model_cfg = config.get('model', config)
    batch_size = int(data_cfg.get('batch_size', 32))
    num_workers = int(data_cfg.get('num_workers', 8))
    shift = int(data_cfg.get('shift', 5))
    num_actions = int(model_cfg.get('num_actions', -1))

    if mode == 'pretrain':
        train_dataset = WaymoBinaryDataset(
            data_dir=data_cfg.get('data_dir', 'experiments/prediction'),
            split=data_cfg.get('train_split', 'training'),
            num_historical_steps=int(data_cfg.get('num_historical_steps', 11)),
            num_future_steps=int(data_cfg.get('num_future_steps', 80)),
            max_agents=int(data_cfg.get('max_agents', -1)),
            max_files=int(data_cfg.get('max_train_files', -1)),
            shift=shift,
            cache_dir=data_cfg.get('cache_dir', None),
            num_actions=num_actions,
        )
        val_dataset = WaymoBinaryDataset(
            data_dir=data_cfg.get('data_dir', 'experiments/prediction'),
            split=data_cfg.get('val_split', 'validation'),
            num_historical_steps=int(data_cfg.get('num_historical_steps', 11)),
            num_future_steps=int(data_cfg.get('num_future_steps', 80)),
            max_agents=int(data_cfg.get('max_agents', -1)),
            max_files=int(data_cfg.get('max_val_files', 500)),
            shift=shift,
            cache_dir=data_cfg.get('cache_dir', None),
            num_actions=num_actions,
        )
    elif mode == 'finetune':
        finetune_cfg = config.get('finetune', config)
        transition_dir = finetune_cfg.get('transition_dir', 'experiments/transitions')
        mix_ratio = float(finetune_cfg.get('mix_ratio', 0.5))

        onpolicy_dataset = OnPolicyDataset(transition_dir=transition_dir)

        if mix_ratio < 1.0 and mix_ratio > 0.0:
            waymo_dataset = WaymoBinaryDataset(
                data_dir=data_cfg.get('data_dir', 'experiments/prediction'),
                split=data_cfg.get('train_split', 'training'),
                num_historical_steps=int(data_cfg.get('num_historical_steps', 11)),
                num_future_steps=int(data_cfg.get('num_future_steps', 80)),
                max_agents=int(data_cfg.get('max_agents', -1)),
                max_files=int(len(onpolicy_dataset) * (1 - mix_ratio) / mix_ratio),
                shift=shift,
                cache_dir=data_cfg.get('cache_dir', None),
                num_actions=num_actions,
            )
            train_dataset = ConcatDataset([onpolicy_dataset, waymo_dataset])
        else:
            train_dataset = onpolicy_dataset

        val_dataset = WaymoBinaryDataset(
            data_dir=data_cfg.get('data_dir', 'experiments/prediction'),
            split=data_cfg.get('val_split', 'validation'),
            num_historical_steps=int(data_cfg.get('num_historical_steps', 11)),
            num_future_steps=int(data_cfg.get('num_future_steps', 80)),
            max_agents=int(data_cfg.get('max_agents', -1)),
            max_files=int(data_cfg.get('max_val_files', 500)),
            shift=shift,
            cache_dir=data_cfg.get('cache_dir', None),
            num_actions=num_actions,
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Samplers for distributed training
    train_sampler = DistributedSampler(train_dataset, shuffle=True) if distributed else None
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if distributed else None

    use_pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        drop_last=True,
        collate_fn=_collate_hetero,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        drop_last=True,
        collate_fn=_collate_hetero,
    )
    return train_loader, val_loader


def _collate_hetero(batch: list[HeteroData]) -> Batch:
    """Custom collate function for HeteroData batching."""
    return Batch.from_data_list(batch)
