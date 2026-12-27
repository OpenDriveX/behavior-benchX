# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Agent decoder adapted from SMART/smart/modules/agent_decoder.py.

Key design:
- 2048 motion tokens from pre-computed trajectory codebook (k-means on Waymo)
- shift=5: each token covers a 5-timestep segment (0.5s at 10Hz)
- MLPEmbedding(input_dim=8) for token embedding (flattened 4-corner polygon)
- Codebook-based autoregressive inference (no bicycle dynamics)
- Vehicles only (single token embedding head)
- Token sequence: T=91 steps -> 18 token positions at [5, 10, ..., 90]
"""

import math
from collections.abc import Mapping

import torch
from torch import nn

from pufferlib.prediction.smart.attention_layer import AttentionLayer
from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding, MLPEmbedding
from pufferlib.prediction.smart.graph_data import Batch, HeteroData, dense_to_sparse, subgraph
from pufferlib.prediction.smart.mlp_layer import MLPLayer
from pufferlib.prediction.smart.radius_ops import radius, radius_graph
from pufferlib.prediction.smart.utils import angle_between_2d_vectors, weight_init, wrap_angle


class SMARTAgentDecoder(nn.Module):

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 num_historical_steps: int,
                 time_span: int | None,
                 pl2a_radius: float,
                 a2a_radius: float,
                 num_freq_bands: int,
                 num_layers: int,
                 num_heads: int,
                 head_dim: int,
                 dropout: float,
                 token_data: dict,
                 num_actions: int = 2048,
                 shift: int = 5,
                 hist_drop_prob: float = 0.1,
                 num_t_layers: int | None = None,
                 num_pt2a_layers: int | None = None,
                 num_a2a_layers: int | None = None) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_historical_steps = num_historical_steps
        self.shift = shift
        self.num_historical_tokens = (num_historical_steps - 1) // shift  # 2
        self.time_span = time_span if time_span is not None else num_historical_steps
        self.pl2a_radius = pl2a_radius
        self.a2a_radius = a2a_radius
        self.num_freq_bands = num_freq_bands
        self.num_t_layers = num_t_layers or num_layers
        self.num_pt2a_layers = num_pt2a_layers or num_layers
        self.num_a2a_layers = num_a2a_layers or num_layers
        self.num_layers = max(self.num_t_layers, self.num_pt2a_layers, self.num_a2a_layers)
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.num_actions = num_actions

        input_dim_x_a = 2
        input_dim_r_t = 4
        input_dim_r_pt2a = 3
        input_dim_r_a2a = 3
        input_dim_token = 8  # 4 corners x 2 coords

        self.type_a_emb = nn.Embedding(4, hidden_dim)
        self.shape_emb = MLPLayer(3, hidden_dim, hidden_dim)

        # Motion token embedding: MLP on flattened polygon contour (4x2=8D)
        self.token_emb_veh = MLPEmbedding(
            input_dim=input_dim_token, hidden_dim=hidden_dim)
        self.token_emb_ped = MLPEmbedding(
            input_dim=input_dim_token, hidden_dim=hidden_dim)
        self.token_emb_cyc = MLPEmbedding(
            input_dim=input_dim_token, hidden_dim=hidden_dim)

        self.x_a_emb = FourierEmbedding(
            input_dim=input_dim_x_a, hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands)
        self.r_t_emb = FourierEmbedding(
            input_dim=input_dim_r_t, hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands)
        self.r_pt2a_emb = FourierEmbedding(
            input_dim=input_dim_r_pt2a, hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands)
        self.r_a2a_emb = FourierEmbedding(
            input_dim=input_dim_r_a2a, hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands)

        self.fusion_emb = MLPEmbedding(
            input_dim=hidden_dim * 2, hidden_dim=hidden_dim)

        self.t_attn_layers = nn.ModuleList([
            AttentionLayer(
                hidden_dim=hidden_dim, num_heads=num_heads,
                head_dim=head_dim, dropout=dropout,
                bipartite=False, has_pos_emb=True)
            for _ in range(self.num_t_layers)])
        self.pt2a_attn_layers = nn.ModuleList([
            AttentionLayer(
                hidden_dim=hidden_dim, num_heads=num_heads,
                head_dim=head_dim, dropout=dropout,
                bipartite=True, has_pos_emb=True)
            for _ in range(self.num_pt2a_layers)])
        self.a2a_attn_layers = nn.ModuleList([
            AttentionLayer(
                hidden_dim=hidden_dim, num_heads=num_heads,
                head_dim=head_dim, dropout=dropout,
                bipartite=False, has_pos_emb=True)
            for _ in range(self.num_a2a_layers)])

        self.token_predict_head = MLPLayer(
            input_dim=hidden_dim, hidden_dim=hidden_dim,
            output_dim=num_actions)

        # Store codebook data + non-persistent device buffers (zero CPU->GPU copy per call)
        self.trajectory_token = token_data['token']
        self.trajectory_token_all = token_data['token_all']
        _type_keys = ('veh', 'ped', 'cyc')
        _tok_raw = [torch.as_tensor(self.trajectory_token[k], dtype=torch.float32) for k in _type_keys]
        self.register_buffer(
            '_traj_token_flat',
            torch.stack([t.reshape(t.shape[0], -1) for t in _tok_raw], dim=0).contiguous(),
            persistent=False,
        )  # (3, 2048, 8)
        _tok_all = []
        for idx, k in enumerate(_type_keys):
            raw_all = torch.as_tensor(self.trajectory_token_all[k], dtype=torch.float32)
            _tok_all.append(torch.cat([raw_all[:, :self.shift], _tok_raw[idx][:, None, ...]], dim=1))
        self.register_buffer(
            '_traj_token_all',
            torch.stack(_tok_all, dim=0).contiguous(),
            persistent=False,
        )  # (3, 2048, shift+1, 4, 2)

        self.beam_size = 5
        self.hist_drop_prob = hist_drop_prob
        self.apply(weight_init)

    def _compute_all_token_embs(self, device: torch.device) -> torch.Tensor:
        buf = self._traj_token_flat
        if buf.device != device:
            buf = buf.to(device)
        return torch.stack([
            self.token_emb_veh(buf[0]),
            self.token_emb_ped(buf[1]),
            self.token_emb_cyc(buf[2]),
        ], dim=0)  # (3, 2048, hidden_dim)

    def _get_traj_token_all(self, device: torch.device) -> torch.Tensor:
        buf = self._traj_token_all
        if buf.device != device:
            buf = buf.to(device)
        return buf

    def _get_graph_batch_vectors(self, data, device):
        """Return per-graph (agent_batch, pt_batch, num_graphs) for a single time slice."""
        if isinstance(data, Batch):
            if "batch" in data["agent"]:
                return data["agent"]["batch"], data["pt_token"]["batch"], int(data.num_graphs)
            agent_num_nodes = data['agent']['num_nodes']
            if isinstance(agent_num_nodes, int):
                agent_batch = torch.zeros(
                    agent_num_nodes, dtype=torch.long, device=device)
            else:
                agent_batch = torch.arange(
                    len(agent_num_nodes), device=device
                ).repeat_interleave(agent_num_nodes)
            return agent_batch, data['pt_token']['batch'], int(data.num_graphs)
        return None, None, 1

    def agent_token_embedding(self, data, agent_category, agent_token_index,
                              pos_a, head_vector_a, valid_mask=None,
                              inference=False):
        """Compute agent feature embeddings at token level."""
        num_agent, num_tokens, _ = pos_a.shape
        motion_vector_a = torch.cat([
            pos_a.new_zeros(num_agent, 1, self.input_dim),
            pos_a[:, 1:] - pos_a[:, :-1]], dim=1)

        if valid_mask is not None:
            both_valid = torch.cat([
                valid_mask[:, :1],
                valid_mask[:, 1:] & valid_mask[:, :-1],
            ], dim=1)
            motion_vector_a = motion_vector_a * both_valid.unsqueeze(-1)

        device = pos_a.device
        all_token_embs = self._compute_all_token_embs(device)
        self._all_token_embs = all_token_embs

        agent_types = data['agent']['type'].long()  # (num_agent,)
        # Direct 2D gather: avoids materializing (N, 2048, hidden_dim)
        agent_token_emb = all_token_embs[
            agent_types.unsqueeze(1), agent_token_index
        ]  # (num_agent, num_tokens, hidden_dim)

        type_emb_1 = self.type_a_emb(agent_types)
        shape_emb_1 = self.shape_emb(data['agent']['shape'][:, self.num_historical_steps - 1, :])
        categorical_embs = [
            type_emb_1.repeat_interleave(repeats=num_tokens, dim=0),
            shape_emb_1.repeat_interleave(repeats=num_tokens, dim=0),
        ]
        feature_a = torch.stack([
            torch.linalg.vector_norm(motion_vector_a[:, :, :2], ord=2, dim=-1),
            angle_between_2d_vectors(
                ctr_vector=head_vector_a,
                nbr_vector=motion_vector_a[:, :, :2]),
        ], dim=-1)

        x_a = self.x_a_emb(
            continuous_inputs=feature_a.view(-1, feature_a.size(-1)),
            categorical_embs=categorical_embs)
        x_a = x_a.view(num_agent, num_tokens, self.hidden_dim)

        feat_a = torch.cat((agent_token_emb, x_a), dim=-1)
        feat_a = self.fusion_emb(feat_a)

        if inference:
            return (feat_a, self._get_traj_token_all(device),
                    agent_token_emb, (type_emb_1, shape_emb_1))
        return feat_a

    def build_temporal_edge(self, pos_a, head_a, head_vector_a,
                            num_agent, mask, inference_mask=None):
        """Build temporal self-attention edges."""
        pos_t = pos_a.reshape(-1, self.input_dim)
        head_t = head_a.reshape(-1)
        head_vector_t = head_vector_a.reshape(-1, 2)
        hist_mask = mask.clone()

        if self.hist_drop_prob > 0 and self.training:
            keep_mask = torch.bernoulli(
                torch.ones_like(mask, dtype=torch.float) * (1 - self.hist_drop_prob)
            ).bool()
            hist_mask = mask & keep_mask
            mask_t = hist_mask.unsqueeze(2) & hist_mask.unsqueeze(1)
        elif inference_mask is not None:
            mask_t = hist_mask.unsqueeze(2) & inference_mask.unsqueeze(1)
        else:
            mask_t = hist_mask.unsqueeze(2) & hist_mask.unsqueeze(1)

        edge_index_t = dense_to_sparse(mask_t.contiguous())[0]
        edge_index_t = edge_index_t[:, edge_index_t[1] > edge_index_t[0]]
        edge_index_t = edge_index_t[:, edge_index_t[1] - edge_index_t[0] <= self.time_span // self.shift]

        rel_pos_t = pos_t[edge_index_t[0]] - pos_t[edge_index_t[1]]
        rel_head_t = wrap_angle(head_t[edge_index_t[0]] - head_t[edge_index_t[1]])
        r_t = torch.stack([
            torch.linalg.vector_norm(rel_pos_t[:, :2], ord=2, dim=-1),
            angle_between_2d_vectors(
                ctr_vector=head_vector_t[edge_index_t[1]],
                nbr_vector=rel_pos_t[:, :2]),
            rel_head_t,
            (edge_index_t[0] - edge_index_t[1]).float()], dim=-1)
        r_t = self.r_t_emb(continuous_inputs=r_t, categorical_embs=None)
        return edge_index_t, r_t

    def build_interaction_edge(self, pos_a, head_a, head_vector_a,
                               batch_s, mask_s, ptr_s=None):
        """Build agent-to-agent interaction edges."""
        pos_s = pos_a.transpose(0, 1).reshape(-1, self.input_dim)
        head_s = head_a.transpose(0, 1).reshape(-1)
        head_vector_s = head_vector_a.transpose(0, 1).reshape(-1, 2)
        edge_index_a2a = radius_graph(
            x=pos_s[:, :2], r=self.a2a_radius, batch=batch_s,
            loop=False, max_num_neighbors=300, ptr=ptr_s)
        edge_index_a2a = subgraph(subset=mask_s, edge_index=edge_index_a2a)[0]

        rel_pos_a2a = pos_s[edge_index_a2a[0]] - pos_s[edge_index_a2a[1]]
        rel_head_a2a = wrap_angle(head_s[edge_index_a2a[0]] - head_s[edge_index_a2a[1]])
        r_a2a = torch.stack([
            torch.linalg.vector_norm(rel_pos_a2a[:, :2], ord=2, dim=-1),
            angle_between_2d_vectors(
                ctr_vector=head_vector_s[edge_index_a2a[1]],
                nbr_vector=rel_pos_a2a[:, :2]),
            rel_head_a2a], dim=-1)
        r_a2a = self.r_a2a_emb(continuous_inputs=r_a2a, categorical_embs=None)
        return edge_index_a2a, r_a2a

    def build_map2agent_edge(self, data, num_tokens, pos_a, head_a,
                             head_vector_a, mask, batch_s, batch_pl,
                             ptr_s=None, ptr_pl=None):
        """Build map-to-agent cross-attention edges indexed into unrepeated map tokens."""
        mask_pl2a = mask.transpose(0, 1).reshape(-1)
        pos_s = pos_a.transpose(0, 1).reshape(-1, self.input_dim)
        head_s = head_a.transpose(0, 1).reshape(-1)
        head_vector_s = head_vector_a.transpose(0, 1).reshape(-1, 2)

        pos_pl_base = data['pt_token']['position'][:, :self.input_dim].contiguous()
        orient_pl_base = data['pt_token']['orientation'].contiguous()
        num_pt = pos_pl_base.shape[0]
        if num_tokens == 1:
            pos_pl_rep = pos_pl_base
        else:
            pos_pl_rep = pos_pl_base.repeat(num_tokens, 1)

        edge_index_pl2a = radius(
            x=pos_s[:, :2], y=pos_pl_rep[:, :2], r=self.pl2a_radius,
            batch_x=batch_s, batch_y=batch_pl, max_num_neighbors=300,
            ptr_x=ptr_s, ptr_y=ptr_pl)
        edge_index_pl2a = edge_index_pl2a[:, mask_pl2a[edge_index_pl2a[1]]]
        if num_tokens > 1 and edge_index_pl2a.size(1) > 0:
            edge_index_pl2a = torch.stack(
                (edge_index_pl2a[0].remainder(num_pt), edge_index_pl2a[1]), dim=0
            )

        rel_pos_pl2a = pos_pl_base[edge_index_pl2a[0]] - pos_s[edge_index_pl2a[1]]
        rel_orient_pl2a = wrap_angle(
            orient_pl_base[edge_index_pl2a[0]] - head_s[edge_index_pl2a[1]])
        r_pl2a = torch.stack([
            torch.linalg.vector_norm(rel_pos_pl2a[:, :2], ord=2, dim=-1),
            angle_between_2d_vectors(
                ctr_vector=head_vector_s[edge_index_pl2a[1]],
                nbr_vector=rel_pos_pl2a[:, :2]),
            rel_orient_pl2a], dim=-1)
        r_pl2a = self.r_pt2a_emb(continuous_inputs=r_pl2a, categorical_embs=None)
        return edge_index_pl2a, r_pl2a

    def _build_batch_vectors(self, data, num_tokens, device):
        """Build batch vectors for spatial edge construction."""
        agent_batch, pt_batch, num_graphs = self._get_graph_batch_vectors(data, device)
        if agent_batch is not None:
            if num_tokens == 1:
                return agent_batch, pt_batch
            offsets = (torch.arange(num_tokens, device=device) * num_graphs).unsqueeze(1)
            batch_s = (agent_batch.unsqueeze(0) + offsets).reshape(-1)
            batch_pl = (pt_batch.unsqueeze(0) + offsets).reshape(-1)
        else:
            if num_tokens == 1:
                return None, None
            batch_s = torch.arange(
                num_tokens, device=device
            ).repeat_interleave(data['agent']['num_nodes'])
            batch_pl = torch.arange(
                num_tokens, device=device
            ).repeat_interleave(data['pt_token']['num_nodes'])
        return batch_s, batch_pl

    def _can_use_cuda_fused(self, x: torch.Tensor) -> bool:
        if self.training or torch.is_grad_enabled():
            return False
        if not (x.is_cuda and x.dtype == torch.float32 and self.head_dim <= 32):
            return False
        try:
            import pufferlib._C  # noqa: F401
            _ = torch.ops.pufferlib.smart_decoder_step_eval
            return True
        except (ImportError, AttributeError, RuntimeError):
            return False

    def _pack_all_decoder_weights(self, return_pt2a: bool = False):
        """Flatten packed eval weights for all (t, pt2a, a2a) layers without redundant packs."""
        hd = self.num_heads * self.head_dim
        zeros_hd = self.t_attn_layers[0].to_v.bias.new_zeros((hd,))
        t_packed = [layer.pack_eval_weights(mode="temporal", zeros_hd=zeros_hd) for layer in self.t_attn_layers]
        pt2a_packed = [layer.pack_eval_weights(mode="cross", zeros_hd=zeros_hd) for layer in self.pt2a_attn_layers]
        a2a_packed = [layer.pack_eval_weights(mode="self", zeros_hd=zeros_hd) for layer in self.a2a_attn_layers]
        flat = []
        for i in range(self.num_layers):
            flat.extend(t_packed[i % self.num_t_layers])
            flat.extend(pt2a_packed[i % self.num_pt2a_layers])
            flat.extend(a2a_packed[i % self.num_a2a_layers])
        if return_pt2a:
            return flat, pt2a_packed
        return flat

    def _build_single_slice_ptrs(self, data, num_agent, num_pt, device):
        """Build constant CSR graph pointers (ptr_agent, ptr_pt) for single-slice CUDA radius."""
        if isinstance(data, Batch) and "ptr" in data["agent"] and "ptr" in data["pt_token"]:
            return data["agent"]["ptr"], data["pt_token"]["ptr"]
        agent_batch, pt_batch, num_graphs = self._get_graph_batch_vectors(data, device)
        if agent_batch is None or num_graphs == 1:
            return (
                torch.tensor([0, num_agent], dtype=torch.int64, device=device),
                torch.tensor([0, num_pt], dtype=torch.int64, device=device),
            )
        ac = torch.bincount(agent_batch, minlength=num_graphs)
        pc = torch.bincount(pt_batch, minlength=num_graphs)
        ptr_a = torch.empty(num_graphs + 1, dtype=torch.int64, device=device)
        ptr_p = torch.empty(num_graphs + 1, dtype=torch.int64, device=device)
        ptr_a[0] = 0
        ptr_p[0] = 0
        torch.cumsum(ac, dim=0, out=ptr_a[1:])
        torch.cumsum(pc, dim=0, out=ptr_p[1:])
        return ptr_a, ptr_p

    def _run_encoder(self, data, map_enc, feat_a, pos_a, head_a, head_vector_a,
                     num_agent, num_tokens, mask, pl2a_mask, batch_s, batch_pl,
                     inference_mask=None):
        """Run temporal + spatial + map attention layers with unrepeated map embeddings."""
        edge_index_t, r_t = self.build_temporal_edge(
            pos_a, head_a, head_vector_a, num_agent, mask, inference_mask)

        mask_s = (inference_mask if inference_mask is not None else mask
                  ).transpose(0, 1).reshape(-1)
        edge_index_a2a, r_a2a = self.build_interaction_edge(
            pos_a, head_a, head_vector_a, batch_s, mask_s)
        edge_index_pl2a, r_pl2a = self.build_map2agent_edge(
            data, num_tokens, pos_a, head_a, head_vector_a,
            inference_mask if inference_mask is not None else pl2a_mask,
            batch_s, batch_pl)

        x_pt = map_enc['x_pt']
        if self._can_use_cuda_fused(feat_a):
            build_csr = torch.ops.pufferlib.build_csr_cuda
            n_flat = num_agent * num_tokens
            dst_ptr_t, src_t, perm_t = build_csr(edge_index_t, n_flat)
            r_t_s = r_t.index_select(0, perm_t) if r_t.size(0) > 0 else r_t
            dst_ptr_p, src_p, perm_p = build_csr(edge_index_pl2a, n_flat)
            r_p_s = r_pl2a.index_select(0, perm_p) if r_pl2a.size(0) > 0 else r_pl2a
            dst_ptr_a, src_a, perm_a = build_csr(edge_index_a2a, n_flat)
            r_a_s = r_a2a.index_select(0, perm_a) if r_a2a.size(0) > 0 else r_a2a
            all_weights, pt2a_packed = self._pack_all_decoder_weights(return_pt2a=True)
            pt2a_kv = [
                layer.precompute_kv_packed(x_pt, packed_weights=pw)
                for layer, pw in zip(self.pt2a_attn_layers, pt2a_packed)
            ]
            return torch.ops.pufferlib.smart_decoder_full_eval(
                feat_a, pt2a_kv, [],
                r_t_s, dst_ptr_t, src_t,
                r_p_s, dst_ptr_p, src_p,
                r_a_s, dst_ptr_a, src_a,
                all_weights,
                self.num_layers, self.num_heads, self.head_dim,
                self.head_dim ** -0.5,
            )

        for i in range(self.num_layers):
            feat_a = feat_a.reshape(-1, self.hidden_dim)
            feat_a = self.t_attn_layers[i % self.num_t_layers](feat_a, r_t, edge_index_t)
            feat_a = feat_a.reshape(
                num_agent, num_tokens, self.hidden_dim
            ).transpose(0, 1).reshape(-1, self.hidden_dim)
            feat_a = self.pt2a_attn_layers[i % self.num_pt2a_layers](
                (x_pt, feat_a), r_pl2a, edge_index_pl2a)
            feat_a = self.a2a_attn_layers[i % self.num_a2a_layers](feat_a, r_a2a, edge_index_a2a)
            feat_a = feat_a.reshape(num_tokens, num_agent, self.hidden_dim).transpose(0, 1)

        return feat_a

    def forward(self, data: HeteroData,
                map_enc: Mapping[str, torch.Tensor],
                skip_token_head: bool = False) -> dict[str, torch.Tensor]:
        """Training forward pass (teacher-forced) on token-level data.

        Data shapes (token-level, shift=5):
            'token_pos': (N, 18, 2)
            'token_heading': (N, 18)
            'token_idx': (N, 18)
            'agent_valid_mask': (N, 18)
        """
        pos_a = data['agent']['token_pos']
        head_a = data['agent']['token_heading']
        head_vector_a = torch.stack([head_a.cos(), head_a.sin()], dim=-1)
        num_agent, num_tokens, _traj_dim = pos_a.shape
        agent_category = data['agent']['category']
        agent_token_index = data['agent']['token_idx']

        mask = data['agent']['agent_valid_mask'].clone()

        feat_a = self.agent_token_embedding(
            data, agent_category, agent_token_index, pos_a, head_vector_a,
            valid_mask=mask)

        batch_s, batch_pl = self._build_batch_vectors(
            data, num_tokens, pos_a.device)

        # Map-to-agent mask: only agents to predict (cat 3) + SDC (cat 5)
        pl2a_mask = mask.clone()
        pl2a_mask[(agent_category != 3) & (agent_category != 5)] = False

        feat_a = self._run_encoder(
            data, map_enc, feat_a, pos_a, head_a, head_vector_a,
            num_agent, num_tokens, mask, pl2a_mask, batch_s, batch_pl)

        # Predict next motion token (skipped when fused linear CE consumes x_a directly)
        next_token_prob = None if skip_token_head else self.token_predict_head(feat_a)

        # GT: next token is the token at k+1
        next_token_index_gt = agent_token_index.roll(shifts=-1, dims=1)

        # Loss mask: cat 3 + SDC cat 5, valid at current and neighbors
        eval_mask = mask.clone()
        eval_mask[(agent_category != 3) & (agent_category != 5)] = False
        next_token_eval_mask = (
            eval_mask
            * eval_mask.roll(shifts=-1, dims=1)
            * eval_mask.roll(shifts=1, dims=1))
        next_token_eval_mask[:, -1] = False

        return {
            'x_a': feat_a,
            'next_token_prob': next_token_prob,
            'next_token_idx_gt': next_token_index_gt,
            'next_token_eval_mask': next_token_eval_mask,
        }

    def inference(self, data: HeteroData,
                  map_enc: Mapping[str, torch.Tensor],
                  greedy: bool = False,
                  temperature: float = 1.0,
                  ego_condition: bool = False,
                  max_steps: int = 0) -> dict[str, torch.Tensor]:
        """Autoregressive inference with active-slice causal KV-cache (algo_exact)."""
        T_full = data['agent']['position'].shape[1]  # 91
        num_future = T_full - self.num_historical_steps  # 80
        H_tok = self.num_historical_tokens  # 2

        pos_a = data['agent']['token_pos'].clone()
        head_a = data['agent']['token_heading'].clone()
        num_agent, num_tokens, _ = pos_a.shape
        device = pos_a.device

        agent_category = data['agent']['category']
        agent_token_index = data['agent']['token_idx']
        agent_types = data['agent']['type'].long()
        eval_mask = data['agent']['valid_mask'][:, self.num_historical_steps - 1]

        pos_a[:, H_tok:] = 0
        head_a[:, H_tok:] = 0
        head_vector_a = torch.zeros((num_agent, num_tokens, 2), dtype=pos_a.dtype, device=device)
        head_vector_a[:, :H_tok, 0] = head_a[:, :H_tok].cos()
        head_vector_a[:, :H_tok, 1] = head_a[:, :H_tok].sin()

        mask = data['agent']['agent_valid_mask'].clone()
        mask[:, H_tok:] = True
        mask = mask & eval_mask.unsqueeze(1)

        # Embed ONLY the H_tok historical slots at initialization (slots H_tok..T-1 are built on demand)
        all_token_embs = self._compute_all_token_embs(device)
        self._all_token_embs = all_token_embs
        traj_all_buf = self._get_traj_token_all(device)  # (3, 2048, shift+1, 4, 2)

        type_emb_1 = self.type_a_emb(agent_types)
        shape_emb_1 = self.shape_emb(data['agent']['shape'][:, self.num_historical_steps - 1, :])
        static_cat_1 = [type_emb_1, shape_emb_1]
        static_cat_sum_1 = type_emb_1 + shape_emb_1
        static_cat_h = [
            type_emb_1.repeat_interleave(repeats=H_tok, dim=0),
            shape_emb_1.repeat_interleave(repeats=H_tok, dim=0),
        ]
        x_a_prepacked = (
            self.x_a_emb._pack_eval_weights_fresh()
            if (not self.training and not torch.is_grad_enabled() and self.x_a_emb.input_dim >= 1)
            else None
        )

        motion_hist = torch.cat([
            pos_a.new_zeros(num_agent, 1, self.input_dim),
            pos_a[:, 1:H_tok] - pos_a[:, :H_tok - 1],
        ], dim=1)
        feat_hist_in = torch.stack([
            torch.linalg.vector_norm(motion_hist[:, :, :2], ord=2, dim=-1),
            angle_between_2d_vectors(
                ctr_vector=head_vector_a[:, :H_tok],
                nbr_vector=motion_hist[:, :, :2]),
        ], dim=-1)
        x_a_hist = self.x_a_emb(
            continuous_inputs=feat_hist_in.view(-1, feat_hist_in.size(-1)),
            categorical_embs=static_cat_h,
        ).view(num_agent, H_tok, self.hidden_dim)
        tok_emb_hist = all_token_embs[agent_types.unsqueeze(1), agent_token_index[:, :H_tok]]
        feat_hist = self.fusion_emb(torch.cat((tok_emb_hist, x_a_hist), dim=-1))

        # Precompute map K/V once per pt2a layer (avoids 16 * 18 redundant projections)
        x_pt = map_enc['x_pt']
        use_cuda_fused = self._can_use_cuda_fused(feat_hist)
        pos_pl_base = data['pt_token']['position'][:, :self.input_dim].contiguous()
        orient_pl_base = data['pt_token']['orientation'].contiguous()
        batch_s_h, batch_pl_h = self._build_batch_vectors(data, H_tok, device)
        batch_s_1, batch_pl_1 = self._build_batch_vectors(data, 1, device)

        if use_cuda_fused:
            build_csr = torch.ops.pufferlib.build_csr_cuda
            full_eval_op = torch.ops.pufferlib.smart_decoder_full_eval
            step_eval_op = torch.ops.pufferlib.smart_decoder_step_eval
            radius_csr_feat_op = torch.ops.pufferlib.radius_2d_csr_rel_feat_cuda
            temporal_csr_feat_op = torch.ops.pufferlib.temporal_csr_rel_feat_cuda
            step_edges_op = getattr(torch.ops.pufferlib, "smart_step_edges_cuda", None)
            t0_edges_op = getattr(torch.ops.pufferlib, "smart_t0_edges_cuda", None)
            fourier_cuda_op = getattr(torch.ops.pufferlib, "fourier_embed_eval_cuda", None)
            rollout_op = getattr(torch.ops.pufferlib, "smart_decoder_rollout_cuda", None)
            postprocess_op = (
                getattr(torch.ops.pufferlib, "smart_step_postprocess_cuda", None)
                if self.input_dim == 2
                else None
            )
            all_weights, pt2a_packed = self._pack_all_decoder_weights(return_pt2a=True)
            # Pre-pack live Fourier embedding weights once for this inference() call (.data mutation safe)
            r_t_w = self.r_t_emb.pack_eval_cuda_args() if fourier_cuda_op is not None else None
            r_a2a_w = self.r_a2a_emb.pack_eval_cuda_args() if fourier_cuda_op is not None else None
            r_pt2a_w = self.r_pt2a_emb.pack_eval_cuda_args() if fourier_cuda_op is not None else None
            pt2a_kv_packed = [
                layer.precompute_kv_packed(x_pt, packed_weights=pw)
                for layer, pw in zip(self.pt2a_attn_layers, pt2a_packed)
            ]
            hd2 = 2 * self.num_heads * self.head_dim
            kv_t_caches = [
                pos_a.new_empty((num_agent, num_tokens, hd2))
                for _ in range(self.num_layers)
            ]
            ptr_agent_1, ptr_pl_1 = self._build_single_slice_ptrs(
                data, num_agent, pos_pl_base.shape[0], device
            )
            if H_tok == 1:
                ptr_agent_h, ptr_pl_h = ptr_agent_1, ptr_pl_1
            else:
                h_steps = torch.arange(H_tok, dtype=torch.int64, device=device).unsqueeze(1)
                ptr_agent_h = torch.cat([
                    (ptr_agent_1[:-1].unsqueeze(0) + h_steps * num_agent).reshape(-1),
                    ptr_agent_1.new_full((1,), H_tok * num_agent),
                ])
                num_pt_base = pos_pl_base.shape[0]
                ptr_pl_h = torch.cat([
                    (ptr_pl_1[:-1].unsqueeze(0) + h_steps * num_pt_base).reshape(-1),
                    ptr_pl_1.new_full((1,), H_tok * num_pt_base),
                ])
            max_graph_agents = (
                getattr(data, "_max_graph_nodes", {}).get("agent")
                if isinstance(data, Batch)
                else num_agent
            )
            if max_graph_agents is not None:
                can_fuse_pl2a = max_graph_agents <= 300
            else:
                can_fuse_pl2a = num_agent <= 300 or int((ptr_agent_1[1:] - ptr_agent_1[:-1]).max().item()) <= 300
            scale_val = self.head_dim ** -0.5
        else:
            postprocess_op = None
            pt2a_kv_cache = [
                self.pt2a_attn_layers[i].precompute_kv(x_pt)
                for i in range(self.num_pt2a_layers)
            ]
            k_t_cache = [
                pos_a.new_empty((num_agent, num_tokens, self.num_heads, self.head_dim))
                for _ in range(self.num_layers)
            ]
            v_t_cache = [
                pos_a.new_empty((num_agent, num_tokens, self.num_heads, self.head_dim))
                for _ in range(self.num_layers)
            ]
            ptr_agent_1 = ptr_pl_1 = None
            ptr_agent_h = ptr_pl_h = None

        pred_traj = torch.zeros(num_agent, num_future, 2, device=device)
        pred_head = torch.zeros(num_agent, num_future, device=device)

        num_recurrent = num_future // self.shift  # 16
        if max_steps > 0:
            num_recurrent = min(num_recurrent, math.ceil(max_steps / self.shift))

        if postprocess_op is not None:
            next_token_out = torch.empty((num_agent, num_recurrent), dtype=torch.int64, device=device)
            feat_nxt_buf = torch.empty((num_agent, 2), dtype=pos_a.dtype, device=device)
            next_token_idx_list = None
        else:
            next_token_out = None
            feat_nxt_buf = None
            next_token_idx_list = []

        if ego_condition:
            ego_cond_mask = (agent_category == 5)
            has_ego_cond = bool(ego_cond_mask.any())
            gt_token_pos = data['agent']['token_pos']
            gt_token_heading = data['agent']['token_heading']
        else:
            ego_cond_mask = None
            has_ego_cond = False

        t_window = self.time_span // self.shift
        h_q_next = None

        for t in range(num_recurrent):
            q = H_tok - 1 + t

            if has_ego_cond and q < num_tokens:
                pos_a[ego_cond_mask, q] = gt_token_pos[ego_cond_mask, q]
                head_a[ego_cond_mask, q] = gt_token_heading[ego_cond_mask, q]
                head_vector_a[ego_cond_mask, q, 0] = head_a[ego_cond_mask, q].cos()
                head_vector_a[ego_cond_mask, q, 1] = head_a[ego_cond_mask, q].sin()

            if t == 0:
                pos_h = pos_a[:, :H_tok]
                head_h = head_a[:, :H_tok]
                head_vec_h = head_vector_a[:, :H_tok]
                mask_h = mask[:, :H_tok]

                if use_cuda_fused and can_fuse_pl2a and t0_edges_op is not None and ptr_agent_1 is not None and self.input_dim == 2:
                    (
                        dst_ptr_t, src_t, rel_t,
                        dst_ptr_a, src_a, rel_a,
                        dst_ptr_p, src_p, rel_p,
                    ) = t0_edges_op(
                        mask_h, pos_h, head_h, head_vec_h,
                        pos_pl_base, orient_pl_base,
                        ptr_agent_1, ptr_pl_1,
                        t_window,
                        self.a2a_radius, 300,
                        self.pl2a_radius, 0,
                    )
                    r_t_s = (
                        self.r_t_emb(continuous_inputs=rel_t, categorical_embs=None)
                        if rel_t.size(0) > 0 else pos_h.new_empty((0, self.hidden_dim))
                    )
                    r_a_s = (
                        self.r_a2a_emb(continuous_inputs=rel_a, categorical_embs=None)
                        if rel_a.size(0) > 0 else pos_h.new_empty((0, self.hidden_dim))
                    )
                    r_p_s = (
                        self.r_pt2a_emb(continuous_inputs=rel_p, categorical_embs=None)
                        if rel_p.size(0) > 0 else pos_h.new_empty((0, self.hidden_dim))
                    )
                    h_cur = full_eval_op(
                        feat_hist, pt2a_kv_packed, kv_t_caches,
                        r_t_s, dst_ptr_t, src_t,
                        r_p_s, dst_ptr_p, src_p,
                        r_a_s, dst_ptr_a, src_a,
                        all_weights,
                        self.num_layers, self.num_heads, self.head_dim, scale_val,
                    )
                else:
                    edge_index_t, r_t = self.build_temporal_edge(
                        pos_h, head_h, head_vec_h, num_agent, mask_h, mask_h)
                    mask_s_h = mask_h.transpose(0, 1).reshape(-1)
                    edge_index_a2a, r_a2a = self.build_interaction_edge(
                        pos_h, head_h, head_vec_h, batch_s_h, mask_s_h, ptr_s=ptr_agent_h)
                    edge_index_pl2a, r_pl2a = self.build_map2agent_edge(
                        data, H_tok, pos_h, head_h, head_vec_h, mask_h, batch_s_h, batch_pl_h,
                        ptr_s=ptr_agent_h, ptr_pl=ptr_pl_h)

                    if use_cuda_fused:
                        n_flat_h = num_agent * H_tok
                        dst_ptr_t, src_t, perm_t = build_csr(edge_index_t, n_flat_h)
                        r_t_s = r_t.index_select(0, perm_t) if r_t.size(0) > 0 else r_t
                        dst_ptr_p, src_p, perm_p = build_csr(edge_index_pl2a, n_flat_h)
                        r_p_s = r_pl2a.index_select(0, perm_p) if r_pl2a.size(0) > 0 else r_pl2a
                        dst_ptr_a, src_a, perm_a = build_csr(edge_index_a2a, n_flat_h)
                        r_a_s = r_a2a.index_select(0, perm_a) if r_a2a.size(0) > 0 else r_a2a
                        h_cur = full_eval_op(
                            feat_hist, pt2a_kv_packed, kv_t_caches,
                            r_t_s, dst_ptr_t, src_t,
                            r_p_s, dst_ptr_p, src_p,
                            r_a_s, dst_ptr_a, src_a,
                            all_weights,
                            self.num_layers, self.num_heads, self.head_dim, scale_val,
                        )
                    else:
                        h_cur = feat_hist
                        for i in range(self.num_layers):
                            t_layer = self.t_attn_layers[i % self.num_t_layers]
                            h_flat, (k_h, v_h) = t_layer(
                                h_cur.reshape(-1, self.hidden_dim), r_t, edge_index_t, return_kv=True
                            )
                            k_t_cache[i][:, :H_tok] = k_h.view(num_agent, H_tok, self.num_heads, self.head_dim)
                            v_t_cache[i][:, :H_tok] = v_h.view(num_agent, H_tok, self.num_heads, self.head_dim)

                            h_s = h_flat.view(num_agent, H_tok, self.hidden_dim).transpose(0, 1).reshape(-1, self.hidden_dim)
                            pt2a_idx = i % self.num_pt2a_layers
                            h_s = self.pt2a_attn_layers[pt2a_idx](
                                h_s, r_pl2a, edge_index_pl2a, precomputed_kv=pt2a_kv_cache[pt2a_idx]
                            )
                            h_s = self.a2a_attn_layers[i % self.num_a2a_layers](h_s, r_a2a, edge_index_a2a)
                            h_cur = h_s.view(H_tok, num_agent, self.hidden_dim).transpose(0, 1)

                h_query_out = h_cur[:, H_tok - 1]

                # Single-dispatch fused C++/CUDA autoregressive rollout for t = 0..num_recurrent-1
                # Eliminates all per-step Python/ATen dispatch, allocs, slices, and cumsum overhead!
                if (
                    use_cuda_fused
                    and rollout_op is not None
                    and postprocess_op is not None
                    and can_fuse_pl2a
                    and greedy
                    and temperature > 0.0
                    and not has_ego_cond
                    and num_agent > 0
                    and self.input_dim == 2
                    and self.hidden_dim == 64
                    and self.num_freq_bands == 64
                    and r_t_w is not None
                    and r_a2a_w is not None
                    and r_pt2a_w is not None
                    and self.x_a_emb.input_dim == 2
                    and len(self.token_predict_head.mlp) == 4
                    and len(self.fusion_emb.mlp) == 7
                    and self.fusion_emb.mlp[0].in_features == 128
                    and self.fusion_emb.mlp[0].out_features == 128
                    and self.fusion_emb.mlp[3].out_features == 64
                    and self.fusion_emb.mlp[6].out_features == 64
                ):
                    x_a_w = self.x_a_emb.pack_eval_cuda_args()
                    _ft_idx = (0, 1, 2, 3, 4, 6, 7, 8, 9, 11, 12)
                    r_t_wt = [r_t_w[i] for i in _ft_idx]
                    r_a2a_wt = [r_a2a_w[i] for i in _ft_idx]
                    r_pt2a_wt = [r_pt2a_w[i] for i in _ft_idx]
                    x_a_wt = [x_a_w[i] for i in _ft_idx]
                    fourier_eps = [
                        float(r_t_w[5]), float(r_t_w[10]),
                        float(r_a2a_w[5]), float(r_a2a_w[10]),
                        float(r_pt2a_w[5]), float(r_pt2a_w[10]),
                        float(x_a_w[5]), float(x_a_w[10]),
                    ]
                    hm = self.token_predict_head.mlp
                    fm = self.fusion_emb.mlp
                    head_fusion_w = [
                        hm[0].weight, hm[0].bias, hm[1].weight, hm[1].bias, hm[3].weight, hm[3].bias,
                        fm[0].weight, fm[0].bias, fm[1].weight, fm[1].bias,
                        fm[3].weight, fm[3].bias, fm[4].weight, fm[4].bias,
                        fm[6].weight, fm[6].bias,
                    ]
                    head_fusion_eps = [float(hm[1].eps), float(fm[1].eps), float(fm[4].eps)]
                    rollout_op(
                        h_query_out, kv_t_caches, pt2a_kv_packed,
                        traj_all_buf, all_token_embs, agent_types, static_cat_sum_1,
                        mask, pos_a, head_a, head_vector_a,
                        pos_pl_base, orient_pl_base, ptr_agent_1, ptr_pl_1,
                        pred_traj, pred_head, next_token_out,
                        all_weights, r_t_wt, r_a2a_wt, r_pt2a_wt, x_a_wt, fourier_eps,
                        head_fusion_w, head_fusion_eps,
                        H_tok, num_recurrent, self.shift, t_window,
                        self.num_layers, self.num_heads, self.head_dim, scale_val,
                        self.a2a_radius, 300, self.pl2a_radius, 0,
                    )
                    break
            else:
                # Active-slice step: ONLY slot q (N nodes, 1 time slice!)
                r_start = max(0, q - t_window)
                win_len = q - r_start
                pos_q = pos_a[:, q]           # (N, 2 or 3)
                head_q = head_a[:, q]         # (N,)
                head_vec_q = head_vector_a[:, q]  # (N, 2)
                src_valid = mask[:, r_start:q]  # (N, win_len)
                need_future_kv = (t + 1 < num_recurrent)

                if use_cuda_fused:
                    if can_fuse_pl2a and step_edges_op is not None:
                        # Single-sync combined edge builder for (temporal, a2a, pl2a): 1 D2H sync instead of 3!
                        (
                            dst_ptr_t, src_t, rel_t,
                            dst_ptr_a, src_a, rel_a,
                            dst_ptr_p, src_p, rel_p,
                        ) = step_edges_op(
                            src_valid, pos_a, head_a, pos_q, head_q, head_vec_q,
                            pos_pl_base, orient_pl_base, ptr_agent_1, ptr_pl_1,
                            r_start, q, self.a2a_radius, 300, self.pl2a_radius, 0,
                        )
                        if fourier_cuda_op is not None:
                            r_t = fourier_cuda_op(rel_t, *r_t_w) if rel_t.size(0) > 0 else pos_a.new_empty((0, self.hidden_dim))
                            r_a_s = fourier_cuda_op(rel_a, *r_a2a_w) if rel_a.size(0) > 0 else pos_a.new_empty((0, self.hidden_dim))
                            r_p_s = fourier_cuda_op(rel_p, *r_pt2a_w) if rel_p.size(0) > 0 else pos_a.new_empty((0, self.hidden_dim))
                        else:
                            r_t = self.r_t_emb(continuous_inputs=rel_t, categorical_embs=None) if rel_t.size(0) > 0 else pos_a.new_empty((0, self.hidden_dim))
                            r_a_s = self.r_a2a_emb(continuous_inputs=rel_a, categorical_embs=None) if rel_a.size(0) > 0 else pos_a.new_empty((0, self.hidden_dim))
                            r_p_s = self.r_pt2a_emb(continuous_inputs=rel_p, categorical_embs=None) if rel_p.size(0) > 0 else pos_a.new_empty((0, self.hidden_dim))
                    else:
                        # 1) Fused temporal CSR + 4D relative geometry features
                        dst_ptr_t, src_t, rel_t = temporal_csr_feat_op(
                            src_valid, pos_a, head_a, head_vec_q, r_start, q
                        )
                        r_t = (
                            fourier_cuda_op(rel_t, *r_t_w)
                            if (rel_t.size(0) > 0 and fourier_cuda_op is not None)
                            else (
                                self.r_t_emb(continuous_inputs=rel_t, categorical_embs=None)
                                if rel_t.size(0) > 0
                                else pos_a.new_empty((0, self.hidden_dim))
                            )
                        )

                        # 2) Fused agent-to-agent radius -> CSR + 3D relative geometry features
                        dst_ptr_a, src_a, rel_a = radius_csr_feat_op(
                            pos_q, head_q, pos_q, head_q, head_vec_q,
                            ptr_agent_1, ptr_agent_1, self.a2a_radius, 300, True,
                        )
                        r_a_s = (
                            fourier_cuda_op(rel_a, *r_a2a_w)
                            if (rel_a.size(0) > 0 and fourier_cuda_op is not None)
                            else (
                                self.r_a2a_emb(continuous_inputs=rel_a, categorical_embs=None)
                                if rel_a.size(0) > 0
                                else pos_a.new_empty((0, self.hidden_dim))
                            )
                        )

                        # 3) Fused map-to-agent radius -> CSR + 3D relative geometry features
                        if can_fuse_pl2a:
                            dst_ptr_p, src_p, rel_p = radius_csr_feat_op(
                                pos_pl_base, orient_pl_base, pos_q, head_q, head_vec_q,
                                ptr_pl_1, ptr_agent_1, self.pl2a_radius, 0, False,
                            )
                            r_p_s = (
                                fourier_cuda_op(rel_p, *r_pt2a_w)
                                if (rel_p.size(0) > 0 and fourier_cuda_op is not None)
                                else (
                                    self.r_pt2a_emb(continuous_inputs=rel_p, categorical_embs=None)
                                    if rel_p.size(0) > 0
                                    else pos_a.new_empty((0, self.hidden_dim))
                                )
                            )
                        else:
                            edge_index_pl2a = radius(
                                x=pos_q[:, :2], y=pos_pl_base[:, :2], r=self.pl2a_radius,
                                batch_x=batch_s_1, batch_y=batch_pl_1, max_num_neighbors=300,
                                ptr_x=ptr_agent_1, ptr_y=ptr_pl_1)
                            if edge_index_pl2a.size(1) > 0:
                                rel_pos_pl2a = pos_pl_base[edge_index_pl2a[0]] - pos_q[edge_index_pl2a[1]]
                                rel_orient_pl2a = wrap_angle(
                                    orient_pl_base[edge_index_pl2a[0]] - head_q[edge_index_pl2a[1]])
                                r_pl2a = torch.stack([
                                    torch.linalg.vector_norm(rel_pos_pl2a[:, :2], ord=2, dim=-1),
                                    angle_between_2d_vectors(
                                        ctr_vector=head_vec_q[edge_index_pl2a[1]],
                                        nbr_vector=rel_pos_pl2a[:, :2]),
                                    rel_orient_pl2a,
                                ], dim=-1)
                                r_pl2a = (
                                    fourier_cuda_op(r_pl2a, *r_pt2a_w)
                                    if fourier_cuda_op is not None
                                    else self.r_pt2a_emb(continuous_inputs=r_pl2a, categorical_embs=None)
                                )
                            else:
                                r_pl2a = pos_a.new_empty((0, self.hidden_dim))
                            dst_ptr_p, src_p, perm_p = build_csr(edge_index_pl2a, num_agent)
                            r_p_s = r_pl2a.index_select(0, perm_p) if r_pl2a.size(0) > 0 else r_pl2a

                    h_query_out = step_eval_op(
                        h_q_next, kv_t_caches, pt2a_kv_packed,
                        r_start, q, need_future_kv,
                        r_t, dst_ptr_t, src_t,
                        r_p_s, dst_ptr_p, src_p,
                        r_a_s, dst_ptr_a, src_a,
                        all_weights,
                        self.num_layers, self.num_heads, self.head_dim, scale_val,
                    )
                else:
                    # 1) Temporal edges strictly from [r_start, q) -> q
                    a_ids, rel_r = src_valid.nonzero(as_tuple=True)
                    abs_r = rel_r + r_start
                    if a_ids.numel() > 0:
                        rel_pos_t = pos_a[a_ids, abs_r] - pos_q[a_ids]
                        rel_head_t = wrap_angle(head_a[a_ids, abs_r] - head_q[a_ids])
                        r_t = torch.stack([
                            torch.linalg.vector_norm(rel_pos_t[:, :2], ord=2, dim=-1),
                            angle_between_2d_vectors(
                                ctr_vector=head_vec_q[a_ids],
                                nbr_vector=rel_pos_t[:, :2]),
                            rel_head_t,
                            (abs_r - q).float(),
                        ], dim=-1)
                        r_t = self.r_t_emb(continuous_inputs=r_t, categorical_embs=None)
                    else:
                        r_t = pos_a.new_empty((0, self.hidden_dim))

                    # 2) Agent-to-agent edges on single slice q
                    edge_index_a2a = radius_graph(
                        x=pos_q[:, :2], r=self.a2a_radius, batch=batch_s_1,
                        loop=False, max_num_neighbors=300, ptr=ptr_agent_1)
                    if edge_index_a2a.size(1) > 0:
                        rel_pos_a2a = pos_q[edge_index_a2a[0]] - pos_q[edge_index_a2a[1]]
                        rel_head_a2a = wrap_angle(head_q[edge_index_a2a[0]] - head_q[edge_index_a2a[1]])
                        r_a2a = torch.stack([
                            torch.linalg.vector_norm(rel_pos_a2a[:, :2], ord=2, dim=-1),
                            angle_between_2d_vectors(
                                ctr_vector=head_vec_q[edge_index_a2a[1]],
                                nbr_vector=rel_pos_a2a[:, :2]),
                            rel_head_a2a,
                        ], dim=-1)
                        r_a2a = self.r_a2a_emb(continuous_inputs=r_a2a, categorical_embs=None)
                    else:
                        r_a2a = pos_a.new_empty((0, self.hidden_dim))

                    # 3) Map-to-agent edges on single slice q against unrepeated map tokens
                    edge_index_pl2a = radius(
                        x=pos_q[:, :2], y=pos_pl_base[:, :2], r=self.pl2a_radius,
                        batch_x=batch_s_1, batch_y=batch_pl_1, max_num_neighbors=300,
                        ptr_x=ptr_agent_1, ptr_y=ptr_pl_1)
                    if edge_index_pl2a.size(1) > 0:
                        rel_pos_pl2a = pos_pl_base[edge_index_pl2a[0]] - pos_q[edge_index_pl2a[1]]
                        rel_orient_pl2a = wrap_angle(
                            orient_pl_base[edge_index_pl2a[0]] - head_q[edge_index_pl2a[1]])
                        r_pl2a = torch.stack([
                            torch.linalg.vector_norm(rel_pos_pl2a[:, :2], ord=2, dim=-1),
                            angle_between_2d_vectors(
                                ctr_vector=head_vec_q[edge_index_pl2a[1]],
                                nbr_vector=rel_pos_pl2a[:, :2]),
                            rel_orient_pl2a,
                        ], dim=-1)
                        r_pl2a = self.r_pt2a_emb(continuous_inputs=r_pl2a, categorical_embs=None)
                    else:
                        r_pl2a = pos_a.new_empty((0, self.hidden_dim))

                    edge_index_t = torch.stack((a_ids * win_len + rel_r, a_ids), dim=0)
                    h_q = h_q_next
                    for i in range(self.num_layers):
                        t_layer = self.t_attn_layers[i % self.num_t_layers]
                        if need_future_kv:
                            k_q, v_q = t_layer.precompute_kv(h_q)
                            k_t_cache[i][:, q] = k_q
                            v_t_cache[i][:, q] = v_q

                        k_win = k_t_cache[i][:, r_start:q].reshape(-1, self.num_heads, self.head_dim)
                        v_win = v_t_cache[i][:, r_start:q].reshape(-1, self.num_heads, self.head_dim)
                        h_q = t_layer(h_q, r_t, edge_index_t, precomputed_kv=(k_win, v_win))

                        pt2a_idx = i % self.num_pt2a_layers
                        h_q = self.pt2a_attn_layers[pt2a_idx](
                            h_q, r_pl2a, edge_index_pl2a, precomputed_kv=pt2a_kv_cache[pt2a_idx]
                        )
                        h_q = self.a2a_attn_layers[i % self.num_a2a_layers](h_q, r_a2a, edge_index_a2a)

                    h_query_out = h_q

            # Predict next token from features at current position
            logits = self.token_predict_head(h_query_out)
            if temperature < 0.0:
                raise ValueError(f"temperature must be non-negative, got {temperature}")
            if greedy:
                next_token_idx = logits.argmax(dim=-1, keepdim=True)
            else:
                if temperature == 0.0:
                    raise ValueError("temperature must be > 0 when greedy=False")
                probs = torch.softmax(logits / temperature, dim=-1)
                k_beam = min(self.beam_size, probs.shape[-1])
                topk_prob, topk_idx = torch.topk(
                    probs, k=k_beam, dim=-1)
                sample_idx = torch.multinomial(topk_prob, 1)
                next_token_idx = topk_idx.gather(-1, sample_idx)

            next_token_idx = next_token_idx.squeeze(-1)  # (N,)

            if has_ego_cond:
                next_token_idx = next_token_idx.clone()
                next_token_idx[ego_cond_mask] = agent_token_index[
                    ego_cond_mask, H_tok + t]

            nxt = H_tok + t
            compute_nxt = (t + 1 < num_recurrent)
            if postprocess_op is not None:
                postprocess_op(
                    traj_all_buf, agent_types, next_token_idx,
                    pos_a, head_a, head_vector_a,
                    pred_traj, pred_head, next_token_out, feat_nxt_buf,
                    q, nxt, t, self.shift, compute_nxt,
                )
                if compute_nxt:
                    if x_a_prepacked is not None:
                        x_a_nxt = self.x_a_emb.forward_prepacked(feat_nxt_buf, x_a_prepacked, static_cat_sum_1)
                    else:
                        x_a_nxt = self.x_a_emb(
                            continuous_inputs=feat_nxt_buf,
                            categorical_embs=static_cat_1,
                        )
                    tok_emb_nxt = all_token_embs[agent_types, next_token_idx]
                    h_q_next = self.fusion_emb(torch.cat((tok_emb_nxt, x_a_nxt), dim=-1))
            else:
                # Direct 2D codebook lookup: (N, shift+1, 4, 2) without materializing (N, 2048, ...)
                next_token_traj = traj_all_buf[agent_types, next_token_idx]

                # Rotate by current heading (reuse cached cos/sin in head_vector_a) and translate to world coords
                cos_t = head_vector_a[:, q, 0][:, None, None]
                sin_t = head_vector_a[:, q, 1][:, None, None]
                tx = next_token_traj[..., 0]
                ty = next_token_traj[..., 1]
                origin = pos_a[:, q, :]
                wx = tx * cos_t - ty * sin_t + origin[:, None, None, 0]
                wy = tx * sin_t + ty * cos_t + origin[:, None, None, 1]
                traj_world = torch.stack((wx, wy), dim=-1)

                step_positions = traj_world[:, 1:].mean(dim=2)  # (N, 5, 2)
                diff_xy = traj_world[:, 1:, 0, :] - traj_world[:, 1:, 3, :]
                step_headings = torch.atan2(diff_xy[:, :, 1], diff_xy[:, :, 0])

                pred_traj[:, t * self.shift:(t + 1) * self.shift] = step_positions
                pred_head[:, t * self.shift:(t + 1) * self.shift] = step_headings

                pos_nxt = step_positions[:, -1]
                head_nxt = step_headings[:, -1]
                pos_a[:, nxt] = pos_nxt
                head_a[:, nxt] = head_nxt

                next_token_idx_list.append(next_token_idx[:, None])

                # Build ONLY the single newly predicted slot's input embedding for t + 1
                if compute_nxt:
                    head_vec_nxt = torch.stack((head_nxt.cos(), head_nxt.sin()), dim=-1)
                    head_vector_a[:, nxt] = head_vec_nxt
                    motion_nxt = pos_nxt - pos_a[:, q]
                    feat_nxt_in = torch.stack([
                        torch.linalg.vector_norm(motion_nxt[:, :2], ord=2, dim=-1),
                        angle_between_2d_vectors(
                            ctr_vector=head_vec_nxt,
                            nbr_vector=motion_nxt[:, :2]),
                    ], dim=-1)
                    if x_a_prepacked is not None:
                        x_a_nxt = self.x_a_emb.forward_prepacked(feat_nxt_in, x_a_prepacked, static_cat_sum_1)
                    else:
                        x_a_nxt = self.x_a_emb(
                            continuous_inputs=feat_nxt_in,
                            categorical_embs=static_cat_1,
                        )
                    tok_emb_nxt = all_token_embs[agent_types, next_token_idx]
                    h_q_next = self.fusion_emb(torch.cat((tok_emb_nxt, x_a_nxt), dim=-1))

        gt_valid = data['agent']['valid_mask'][:, self.num_historical_steps:]
        gt_valid = gt_valid & eval_mask.unsqueeze(1)

        return {
            'pred_traj': pred_traj,
            'pred_head': pred_head,
            'gt': data['agent']['position'][
                :, self.num_historical_steps:, :self.input_dim
            ].contiguous(),
            'valid_mask': gt_valid,
            'next_token_idx': (
                next_token_out if next_token_out is not None
                else (
                    torch.cat(next_token_idx_list, dim=-1)
                    if next_token_idx_list
                    else torch.empty((num_agent, 0), dtype=torch.long, device=device)
                )
            ),
        }

    def get_token_logits(self, data: HeteroData,
                         map_enc: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Get raw logits for the NEXT motion token (first future step only)."""
        H_tok = self.num_historical_tokens
        pos_h = data['agent']['token_pos'][:, :H_tok].clone()
        head_h = data['agent']['token_heading'][:, :H_tok].clone()
        num_agent = pos_h.shape[0]
        device = pos_h.device

        agent_category = data['agent']['category']
        agent_token_index_h = data['agent']['token_idx'][:, :H_tok]
        eval_mask = data['agent']['valid_mask'][:, self.num_historical_steps - 1]
        head_vec_h = torch.stack([head_h.cos(), head_h.sin()], dim=-1)

        mask_h = data['agent']['agent_valid_mask'][:, :H_tok].clone()
        mask_h[~eval_mask] = False

        feat_h = self.agent_token_embedding(
            data, agent_category, agent_token_index_h,
            pos_h, head_vec_h, inference=False)

        batch_s_h, batch_pl_h = self._build_batch_vectors(data, H_tok, device)
        feat_h = self._run_encoder(
            data, map_enc, feat_h, pos_h, head_h, head_vec_h,
            num_agent, H_tok, mask_h, mask_h, batch_s_h, batch_pl_h,
            inference_mask=mask_h)

        logits = self.token_predict_head(feat_h[:, H_tok - 1])
        return logits, eval_mask
