# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

"""Map decoder adapted from SMART/smart/modules/map_decoder.py.

Uses 1024 pre-computed road trajectory templates for map representation.
Encodes map tokens via self-attention and produces map embeddings
used as context for agent cross-attention.
"""


import torch
from torch import nn

from pufferlib.prediction.smart.attention_layer import AttentionLayer
from pufferlib.prediction.smart.fourier_embedding import FourierEmbedding, MLPEmbedding
from pufferlib.prediction.smart.graph_data import Batch, HeteroData
from pufferlib.prediction.smart.mlp_layer import MLPLayer
from pufferlib.prediction.smart.radius_ops import radius_graph
from pufferlib.prediction.smart.utils import angle_between_2d_vectors, weight_init, wrap_angle


class SMARTMapDecoder(nn.Module):

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 pl2pl_radius: float,
                 num_freq_bands: int,
                 num_layers: int,
                 num_heads: int,
                 head_dim: int,
                 dropout: float,
                 map_token: dict) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.pl2pl_radius = pl2pl_radius
        self.num_freq_bands = num_freq_bands
        self.num_layers = num_layers

        input_dim_r_pt2pt = 3 if input_dim == 2 else 4

        self.type_pt_emb = nn.Embedding(17, hidden_dim)
        self.polygon_type_emb = nn.Embedding(4, hidden_dim)

        self.r_pt2pt_emb = FourierEmbedding(
            input_dim=input_dim_r_pt2pt, hidden_dim=hidden_dim,
            num_freq_bands=num_freq_bands)
        self.pt2pt_layers = nn.ModuleList([
            AttentionLayer(
                hidden_dim=hidden_dim, num_heads=num_heads,
                head_dim=head_dim, dropout=dropout,
                bipartite=False, has_pos_emb=True)
            for _ in range(num_layers)])

        self.token_size = 1024
        self.token_predict_head = MLPLayer(
            input_dim=hidden_dim, hidden_dim=hidden_dim,
            output_dim=self.token_size)
        input_dim_token = 22  # 11 points * 2 coords
        self.token_emb = MLPEmbedding(input_dim=input_dim_token, hidden_dim=hidden_dim)
        self.map_token = map_token
        traj_src = map_token['traj_src'].float()
        self.register_buffer(
            '_map_traj_src',
            traj_src.view(traj_src.shape[0], -1).contiguous(),
            persistent=False,
        )
        self.apply(weight_init)

    def _sample_pt_pred(self, data: HeteroData):
        """BERT-style random masking for road NTP (matching original SMART).

        Randomly masks ~1/3 of non-first tokens within each polyline.
        Unmasked predecessors of masked tokens become predictors.
        """
        polygon_idx = data['pt_token']['polygon_idx']
        M = polygon_idx.shape[0]
        if M == 0:
            empty_bool = torch.zeros(0, dtype=torch.bool, device=polygon_idx.device)
            return empty_bool, empty_bool, empty_bool
        batch_idx = data['pt_token']['batch'] if isinstance(data, Batch) else torch.zeros(M, dtype=torch.long, device=polygon_idx.device)

        # Create unique polyline IDs across batch (collision-free even for >100k polygons per scene)
        poly_stride = max(100000, int(polygon_idx.max().item()) + 1)
        unique_poly_id = batch_idx * poly_stride + polygon_idx

        # Identify non-first tokens within polylines (candidates for masking)
        same_polyline = unique_poly_id[:-1] == unique_poly_id[1:]
        is_not_first = torch.zeros(M, dtype=torch.bool, device=polygon_idx.device)
        is_not_first[1:] = same_polyline

        # Randomly mask ~1/3 of candidate tokens
        candidate_indices = is_not_first.nonzero(as_tuple=True)[0]
        if len(candidate_indices) == 0:
            return (torch.ones(M, dtype=torch.bool, device=polygon_idx.device),
                    torch.zeros(M, dtype=torch.bool, device=polygon_idx.device),
                    torch.zeros(M, dtype=torch.bool, device=polygon_idx.device))

        num_to_mask = max(1, len(candidate_indices) // 3)
        perm = torch.randperm(len(candidate_indices), device=polygon_idx.device)[:num_to_mask]
        masked_indices = candidate_indices[perm]

        # pt_valid_mask: all tokens except masked ones
        pt_valid_mask = torch.ones(M, dtype=torch.bool, device=polygon_idx.device)
        pt_valid_mask[masked_indices] = False

        # pt_pred_mask: unmasked predecessor of a masked token (same polyline)
        # pt_target_mask: the masked token itself
        pred_indices = masked_indices - 1
        valid_preds = pt_valid_mask[pred_indices]  # predecessor must be unmasked

        pt_pred_mask = torch.zeros(M, dtype=torch.bool, device=polygon_idx.device)
        pt_target_mask = torch.zeros(M, dtype=torch.bool, device=polygon_idx.device)
        pt_pred_mask[pred_indices[valid_preds]] = True
        pt_target_mask[masked_indices[valid_preds]] = True

        return pt_valid_mask, pt_pred_mask, pt_target_mask

    def forward(self, data: HeteroData, compute_ntp: bool = True) -> dict[str, torch.Tensor]:
        # BERT-style random masking during training, static masks during eval
        if self.training:
            pt_valid_mask, pt_pred_mask, pt_target_mask = self._sample_pt_pred(data)
        else:
            pt_valid_mask = data['pt_token']['pt_valid_mask']
            pt_pred_mask = data['pt_token']['pt_pred_mask']
            pt_target_mask = data['pt_token']['pt_target_mask']

        pos_pt = data['pt_token']['position'][:, :self.input_dim].contiguous()
        orient_pt = data['pt_token']['orientation'].contiguous()
        orient_vector_pt = torch.stack([orient_pt.cos(), orient_pt.sin()], dim=-1)

        # Embed map tokens (persistent=False buffer avoids CPU->GPU copy each call)
        token_sample_pt = self._map_traj_src
        if token_sample_pt.device != pos_pt.device:
            token_sample_pt = token_sample_pt.to(pos_pt.device)
        pt_token_emb_src = self.token_emb(token_sample_pt)
        pt_token_emb = pt_token_emb_src[data['pt_token']['token_idx']]

        # Zero out embeddings of masked tokens without GPU boolean-nonzero sync
        x_pt = torch.where(pt_valid_mask.unsqueeze(-1), pt_token_emb, pt_token_emb.new_zeros(()))

        # Add categorical embeddings
        x_pt = (
            x_pt
            + self.type_pt_emb(data['pt_token']['type'].long())
            + self.polygon_type_emb(data['pt_token']['pl_type'].long())
        )

        # Self-attention layers (fused C++/CUDA CSR path in eval no_grad mode)
        use_cuda_fused = (
            not self.training
            and not torch.is_grad_enabled()
            and x_pt.is_cuda
            and x_pt.dtype == torch.float32
            and self.num_layers > 0
            and self.pt2pt_layers[0].head_dim <= 32
        )
        if use_cuda_fused:
            try:
                import pufferlib._C  # noqa: F401
                build_csr = torch.ops.pufferlib.build_csr_cuda
                attn_eval = torch.ops.pufferlib.smart_attn_layer_eval
                radius_csr_feat = torch.ops.pufferlib.radius_2d_csr_rel_feat_cuda
            except (ImportError, AttributeError, RuntimeError):
                use_cuda_fused = False

        if use_cuda_fused:
            ptr_pt = None
            if not isinstance(data, Batch):
                ptr_pt = torch.tensor([0, x_pt.size(0)], dtype=torch.int64, device=x_pt.device)
            elif 'ptr' in data['pt_token']:
                ptr_pt = data['pt_token']['ptr']

            if ptr_pt is not None and pos_pt.size(0) > 0 and self.input_dim == 2:
                dst_ptr, src_sorted, rel_pt2pt = radius_csr_feat(
                    pos_pt, orient_pt, pos_pt, orient_pt, orient_vector_pt,
                    ptr_pt, ptr_pt, self.pl2pl_radius, 100, True,
                )
                r_sorted = (
                    self.r_pt2pt_emb(continuous_inputs=rel_pt2pt, categorical_embs=None)
                    if rel_pt2pt.size(0) > 0
                    else pos_pt.new_empty((0, self.hidden_dim))
                )
                del rel_pt2pt
            else:
                edge_index_pt2pt = radius_graph(
                    x=pos_pt[:, :2], r=self.pl2pl_radius,
                    batch=data['pt_token']['batch'] if isinstance(data, Batch) else None,
                    loop=False, max_num_neighbors=100)
                if edge_index_pt2pt.size(1) > 0:
                    rel_pos_pt2pt = pos_pt[edge_index_pt2pt[0]] - pos_pt[edge_index_pt2pt[1]]
                    rel_orient_pt2pt = wrap_angle(
                        orient_pt[edge_index_pt2pt[0]] - orient_pt[edge_index_pt2pt[1]])
                    r_feats = [
                        torch.linalg.vector_norm(rel_pos_pt2pt[:, :2], ord=2, dim=-1),
                        angle_between_2d_vectors(
                            ctr_vector=orient_vector_pt[edge_index_pt2pt[1]],
                            nbr_vector=rel_pos_pt2pt[:, :2]),
                        rel_orient_pt2pt,
                    ]
                    if self.input_dim == 3:
                        r_feats.append(rel_pos_pt2pt[:, 2])
                    r_pt2pt = torch.stack(r_feats, dim=-1)
                    r_pt2pt = self.r_pt2pt_emb(continuous_inputs=r_pt2pt, categorical_embs=None)
                else:
                    r_pt2pt = pos_pt.new_empty((0, self.hidden_dim))
                dst_ptr, src_sorted, perm = build_csr(edge_index_pt2pt, x_pt.size(0))
                r_sorted = r_pt2pt.index_select(0, perm) if r_pt2pt.size(0) > 0 else r_pt2pt

            zeros_hd = self.pt2pt_layers[0].to_v.bias.new_zeros((self.pt2pt_layers[0].num_heads * self.pt2pt_layers[0].head_dim,))
            for i in range(self.num_layers):
                layer = self.pt2pt_layers[i]
                x_pt, _ = attn_eval(
                    x_pt, None, None, r_sorted, dst_ptr, src_sorted,
                    layer.pack_eval_weights(mode="self", zeros_hd=zeros_hd),
                    layer.num_heads, layer.head_dim, layer.scale,
                    True, layer.has_pos_emb, False,
                )
        else:
            # Build spatial edges (NOTE: do NOT filter edges based on BERT masking,
            # matching original SMART where mask_pt=False).
            edge_index_pt2pt = radius_graph(
                x=pos_pt[:, :2], r=self.pl2pl_radius,
                batch=data['pt_token']['batch'] if isinstance(data, Batch) else None,
                loop=False, max_num_neighbors=100)
            rel_pos_pt2pt = pos_pt[edge_index_pt2pt[0]] - pos_pt[edge_index_pt2pt[1]]
            rel_orient_pt2pt = wrap_angle(
                orient_pt[edge_index_pt2pt[0]] - orient_pt[edge_index_pt2pt[1]])
            r_feats = [
                torch.linalg.vector_norm(rel_pos_pt2pt[:, :2], ord=2, dim=-1),
                angle_between_2d_vectors(
                    ctr_vector=orient_vector_pt[edge_index_pt2pt[1]],
                    nbr_vector=rel_pos_pt2pt[:, :2]),
                rel_orient_pt2pt,
            ]
            if self.input_dim == 3:
                r_feats.append(rel_pos_pt2pt[:, 2])
            r_pt2pt = torch.stack(r_feats, dim=-1)
            r_pt2pt = self.r_pt2pt_emb(continuous_inputs=r_pt2pt, categorical_embs=None)
            for i in range(self.num_layers):
                x_pt = self.pt2pt_layers[i](x_pt, r_pt2pt, edge_index_pt2pt)

        if not compute_ntp:
            return {'x_pt': x_pt}

        # Map next-token prediction (for training loss)
        next_token_prob = self.token_predict_head(x_pt[pt_pred_mask])
        next_token_index_gt = data['pt_token']['token_idx'][pt_target_mask]

        return {
            'x_pt': x_pt,
            'map_next_token_prob': next_token_prob,
            'map_next_token_idx_gt': next_token_index_gt,
            'map_next_token_eval_mask': pt_pred_mask[pt_pred_mask],
        }
