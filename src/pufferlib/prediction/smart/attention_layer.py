# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0


import torch
from torch import nn

from pufferlib.prediction.smart.utils import weight_init


_CPU_EDGE_ATTN_OP = None
_CPU_EDGE_ATTN_PROBED = False


def _get_cpu_edge_attn_op():
    global _CPU_EDGE_ATTN_OP, _CPU_EDGE_ATTN_PROBED
    if not _CPU_EDGE_ATTN_PROBED:
        _CPU_EDGE_ATTN_PROBED = True
        try:
            import pufferlib._C  # noqa: F401
            _CPU_EDGE_ATTN_OP = torch.ops.pufferlib.smart_edge_attn_cpu
        except (ImportError, AttributeError, RuntimeError):
            _CPU_EDGE_ATTN_OP = None
    return _CPU_EDGE_ATTN_OP


class AttentionLayer(nn.Module):

    def __init__(self,
                 hidden_dim: int,
                 num_heads: int,
                 head_dim: int,
                 dropout: float,
                 bipartite: bool,
                 has_pos_emb: bool,
                 **kwargs) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.has_pos_emb = has_pos_emb
        self.scale = head_dim ** -0.5

        self.to_q = nn.Linear(hidden_dim, head_dim * num_heads)
        self.to_k = nn.Linear(hidden_dim, head_dim * num_heads, bias=False)
        self.to_v = nn.Linear(hidden_dim, head_dim * num_heads)
        if has_pos_emb:
            self.to_k_r = nn.Linear(hidden_dim, head_dim * num_heads, bias=False)
            self.to_v_r = nn.Linear(hidden_dim, head_dim * num_heads)
        self.to_s = nn.Linear(hidden_dim, head_dim * num_heads)
        self.to_g = nn.Linear(head_dim * num_heads + hidden_dim, head_dim * num_heads)
        self.to_out = nn.Linear(head_dim * num_heads, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.ff_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        if bipartite:
            self.attn_prenorm_x_src = nn.LayerNorm(hidden_dim)
            self.attn_prenorm_x_dst = nn.LayerNorm(hidden_dim)
        else:
            self.attn_prenorm_x_src = nn.LayerNorm(hidden_dim)
            self.attn_prenorm_x_dst = self.attn_prenorm_x_src
        if has_pos_emb:
            self.attn_prenorm_r = nn.LayerNorm(hidden_dim)
        self.attn_postnorm = nn.LayerNorm(hidden_dim)
        self.ff_prenorm = nn.LayerNorm(hidden_dim)
        self.ff_postnorm = nn.LayerNorm(hidden_dim)
        self.apply(weight_init)
        self._eval_weights_key = None
        self._eval_weights_cache = None
        self._eval_weights_refs = None
        self._cpu_r_key = None
        self._cpu_r_cache = None
        self._cpu_r_refs = None

    def _apply(self, fn, recurse=True):
        self._eval_weights_key = None
        self._eval_weights_cache = None
        self._eval_weights_refs = None
        self._cpu_r_key = None
        self._cpu_r_cache = None
        self._cpu_r_refs = None
        return super()._apply(fn, recurse=recurse)

    def _pack_cpu_r_weights(self):
        """Pack and cache contiguous (pr_w, pr_b, w_krvr_t, b_krvr) for CPU eval fused edge attention."""
        refs = (
            self.attn_prenorm_r.weight,
            self.attn_prenorm_r.bias,
            self.to_k_r.weight,
            self.to_v_r.weight,
            self.to_v_r.bias,
        )
        key = tuple((id(t), t.data_ptr(), t.device, t.dtype, t._version) for t in refs)
        if self._cpu_r_cache is not None and self._cpu_r_key == key:
            return self._cpu_r_cache
        with torch.no_grad():
            hd = self.num_heads * self.head_dim
            zeros_hd = self.to_v_r.bias.new_zeros((hd,))
            w_krvr_t = torch.cat((self.to_k_r.weight, self.to_v_r.weight), dim=0).transpose(0, 1).contiguous()
            b_krvr = torch.cat((zeros_hd, self.to_v_r.bias), dim=0).contiguous()
            packed = (
                self.attn_prenorm_r.weight.contiguous(),
                self.attn_prenorm_r.bias.contiguous(),
                w_krvr_t,
                b_krvr,
            )
        self._cpu_r_key = key
        self._cpu_r_cache = packed
        self._cpu_r_refs = refs
        return packed

    def pack_eval_weights(self):
        """Pack and cache contiguous fused weights for C++/CUDA eval kernels."""
        if self.has_pos_emb:
            refs = (
                self.attn_prenorm_x_src.weight,
                self.attn_prenorm_x_src.bias,
                self.attn_prenorm_x_dst.weight,
                self.attn_prenorm_x_dst.bias,
                self.attn_prenorm_r.weight,
                self.attn_prenorm_r.bias,
                self.to_q.weight,
                self.to_q.bias,
                self.to_k.weight,
                self.to_v.weight,
                self.to_v.bias,
                self.to_k_r.weight,
                self.to_v_r.weight,
                self.to_v_r.bias,
                self.to_s.weight,
                self.to_s.bias,
                self.to_g.weight,
                self.to_g.bias,
                self.to_out.weight,
                self.to_out.bias,
                self.attn_postnorm.weight,
                self.attn_postnorm.bias,
                self.ff_prenorm.weight,
                self.ff_prenorm.bias,
                self.ff_mlp[0].weight,
                self.ff_mlp[0].bias,
                self.ff_mlp[3].weight,
                self.ff_mlp[3].bias,
                self.ff_postnorm.weight,
                self.ff_postnorm.bias,
            )
        else:
            refs = (
                self.attn_prenorm_x_src.weight,
                self.attn_prenorm_x_src.bias,
                self.attn_prenorm_x_dst.weight,
                self.attn_prenorm_x_dst.bias,
                self.to_q.weight,
                self.to_q.bias,
                self.to_k.weight,
                self.to_v.weight,
                self.to_v.bias,
                self.to_s.weight,
                self.to_s.bias,
                self.to_g.weight,
                self.to_g.bias,
                self.to_out.weight,
                self.to_out.bias,
                self.attn_postnorm.weight,
                self.attn_postnorm.bias,
                self.ff_prenorm.weight,
                self.ff_prenorm.bias,
                self.ff_mlp[0].weight,
                self.ff_mlp[0].bias,
                self.ff_mlp[3].weight,
                self.ff_mlp[3].bias,
                self.ff_postnorm.weight,
                self.ff_postnorm.bias,
            )
        key = tuple((id(t), t.data_ptr(), t.device, t.dtype, t._version) for t in refs)
        if self._eval_weights_cache is not None and self._eval_weights_key == key:
            return self._eval_weights_cache

        with torch.no_grad():
            hd = self.num_heads * self.head_dim
            zeros_hd = self.to_v.bias.new_zeros((hd,))
            w_g1 = self.to_g.weight[:, :hd].contiguous()
            w_g2 = self.to_g.weight[:, hd:].contiguous()

            w_qgs = torch.cat((self.to_q.weight, w_g2, self.to_s.weight), dim=0).contiguous()
            b_qgs = torch.cat((self.to_q.bias, self.to_g.bias, self.to_s.bias), dim=0).contiguous()
            w_kv = torch.cat((self.to_k.weight, self.to_v.weight), dim=0).contiguous()
            b_kv = torch.cat((zeros_hd, self.to_v.bias), dim=0).contiguous()
            w_qkvgs = torch.cat(
                (self.to_q.weight, self.to_k.weight, self.to_v.weight, w_g2, self.to_s.weight), dim=0
            ).contiguous()
            b_qkvgs = torch.cat(
                (self.to_q.bias, zeros_hd, self.to_v.bias, self.to_g.bias, self.to_s.bias), dim=0
            ).contiguous()

            if self.has_pos_emb:
                pr_w = self.attn_prenorm_r.weight.contiguous()
                pr_b = self.attn_prenorm_r.bias.contiguous()
                w_krvr = torch.cat((self.to_k_r.weight, self.to_v_r.weight), dim=0).contiguous()
                b_krvr = torch.cat((zeros_hd, self.to_v_r.bias), dim=0).contiguous()
            else:
                empty = self.to_q.weight.new_empty((0,))
                pr_w = pr_b = w_krvr = b_krvr = empty

            packed = [
                self.attn_prenorm_x_src.weight.contiguous(),
                self.attn_prenorm_x_src.bias.contiguous(),
                self.attn_prenorm_x_dst.weight.contiguous(),
                self.attn_prenorm_x_dst.bias.contiguous(),
                pr_w,
                pr_b,
                w_qgs,
                b_qgs,
                w_kv,
                b_kv,
                w_krvr,
                b_krvr,
                w_g1,
                self.to_out.weight.contiguous(),
                self.to_out.bias.contiguous(),
                self.attn_postnorm.weight.contiguous(),
                self.attn_postnorm.bias.contiguous(),
                self.ff_prenorm.weight.contiguous(),
                self.ff_prenorm.bias.contiguous(),
                self.ff_mlp[0].weight.contiguous(),
                self.ff_mlp[0].bias.contiguous(),
                self.ff_mlp[3].weight.contiguous(),
                self.ff_mlp[3].bias.contiguous(),
                self.ff_postnorm.weight.contiguous(),
                self.ff_postnorm.bias.contiguous(),
                w_qkvgs,
                b_qkvgs,
            ]
        self._eval_weights_key = key
        self._eval_weights_cache = packed
        self._eval_weights_refs = refs
        return packed

    def precompute_kv_packed(self, x_src: torch.Tensor) -> torch.Tensor:
        """Compute packed (N_src, 2*H*D) [K, V] via single fused GEMM."""
        w = self.pack_eval_weights()
        x_src_norm = self.attn_prenorm_x_src(x_src)
        return torch.nn.functional.linear(x_src_norm, w[8], w[9]).contiguous()

    def precompute_kv(self, x_src: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_src_norm = self.attn_prenorm_x_src(x_src)
        k = self.to_k(x_src_norm).view(-1, self.num_heads, self.head_dim)
        v = self.to_v(x_src_norm).view(-1, self.num_heads, self.head_dim)
        return k, v

    def forward(self,
                x: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
                r: torch.Tensor | None,
                edge_index: torch.Tensor,
                precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
                return_kv: bool = False):
        if precomputed_kv is not None:
            x_dst_raw = x[1] if isinstance(x, tuple) else x
            x_src = None
            x_dst = self.attn_prenorm_x_dst(x_dst_raw)
            x = x_dst_raw
        elif isinstance(x, torch.Tensor):
            x_src = x_dst = self.attn_prenorm_x_src(x)
        else:
            x_src, x_dst = x
            x_src = self.attn_prenorm_x_src(x_src)
            x_dst = self.attn_prenorm_x_dst(x_dst)
            x = x[1]
        use_cpu_fast = (
            not self.training
            and not torch.is_grad_enabled()
            and x_dst.device.type == "cpu"
            and x_dst.dtype == torch.float32
            and _get_cpu_edge_attn_op() is not None
        )
        if not use_cpu_fast and self.has_pos_emb and r is not None and r.shape[0] > 0:
            r = self.attn_prenorm_r(r)
        attn_out, kv = self._attn_block_fast(
            x_src, x_dst, r, edge_index, precomputed_kv=precomputed_kv, return_kv=return_kv,
            use_cpu_fast=use_cpu_fast,
        )
        x = x + self.attn_postnorm(attn_out)
        x = x + self.ff_postnorm(self._ff_block(self.ff_prenorm(x)))
        if return_kv:
            return x, kv
        return x

    def _attn_block_fast(self,
                         x_src: torch.Tensor | None,
                         x_dst: torch.Tensor,
                         r: torch.Tensor | None,
                         edge_index: torch.Tensor,
                         precomputed_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
                         return_kv: bool = False,
                         use_cpu_fast: bool | None = None):
        n_dst = x_dst.size(0)
        h = self.num_heads
        d = self.head_dim

        if precomputed_kv is not None:
            k, v = precomputed_kv
        else:
            k = self.to_k(x_src).view(-1, h, d)
            v = self.to_v(x_src).view(-1, h, d)

        kv = (k, v) if return_kv else None
        num_edges = edge_index.size(1)

        if num_edges == 0:
            agg = x_dst.new_zeros((n_dst, h * d))
        elif use_cpu_fast:
            q_flat = self.to_q(x_dst)
            if self.has_pos_emb and r is not None:
                pr_w, pr_b, w_krvr_t, b_krvr = self._pack_cpu_r_weights()
                pr_eps = float(self.attn_prenorm_r.eps)
                r_arg = r
            else:
                r_arg = pr_w = pr_b = w_krvr_t = b_krvr = None
                pr_eps = 1e-5
            agg = _get_cpu_edge_attn_op()(
                q_flat,
                k.reshape(-1, h * d),
                v.reshape(-1, h * d),
                r_arg,
                pr_w,
                pr_b,
                pr_eps,
                w_krvr_t,
                b_krvr,
                edge_index,
                h,
                d,
                float(self.scale),
            )
        else:
            q = self.to_q(x_dst).view(n_dst, h, d)
            src = edge_index[0]
            dst = edge_index[1]
            q_i = q.index_select(0, dst)
            k_j = k.index_select(0, src)
            v_j = v.index_select(0, src)
            if self.has_pos_emb and r is not None:
                k_j = k_j + self.to_k_r(r).view(num_edges, h, d)
                v_j = v_j + self.to_v_r(r).view(num_edges, h, d)

            sim = (q_i * k_j).sum(dim=-1) * self.scale
            dst_idx = dst.unsqueeze(-1).expand(-1, h)
            sim_max = sim.new_zeros((n_dst, h)).scatter_reduce(
                0, dst_idx, sim.detach(), reduce='amax', include_self=False
            )
            attn_num = (sim - sim_max.index_select(0, dst)).exp()
            attn_den = sim.new_zeros((n_dst, h)).index_add(0, dst, attn_num)
            attn = attn_num / (attn_den.index_select(0, dst) + 1e-16)
            if self.training and self.attn_drop.p > 0.0:
                attn = self.attn_drop(attn)

            msg = v_j * attn.unsqueeze(-1)
            agg = msg.new_zeros((n_dst, h, d)).index_add(0, dst, msg).view(n_dst, h * d)

        g = torch.sigmoid(self.to_g(torch.cat((agg, x_dst), dim=-1)))
        gated = agg + g * (self.to_s(x_dst) - agg)
        return self.to_out(gated), kv

    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff_mlp(x)
