# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0

import math

import torch
import torch.nn.functional as F
from torch import nn

from pufferlib.prediction.smart.utils import weight_init


_FOURIER_CUDA_OP = None
_FOURIER_CUDA_PROBED = False
_FOURIER_CPU_OP = None
_FOURIER_CPU_PROBED = False


def _get_fourier_cuda_op():
    global _FOURIER_CUDA_OP, _FOURIER_CUDA_PROBED
    if not _FOURIER_CUDA_PROBED:
        _FOURIER_CUDA_PROBED = True
        try:
            import pufferlib._C  # noqa: F401
            _FOURIER_CUDA_OP = torch.ops.pufferlib.fourier_embed_eval_cuda
        except (ImportError, AttributeError, RuntimeError):
            _FOURIER_CUDA_OP = None
    return _FOURIER_CUDA_OP


def _get_fourier_cpu_op():
    global _FOURIER_CPU_OP, _FOURIER_CPU_PROBED
    if not _FOURIER_CPU_PROBED:
        _FOURIER_CPU_PROBED = True
        try:
            import pufferlib._C  # noqa: F401
            _FOURIER_CPU_OP = torch.ops.pufferlib.fourier_embed_eval_cpu
        except (ImportError, AttributeError, RuntimeError):
            _FOURIER_CPU_OP = None
    return _FOURIER_CPU_OP


class FourierEmbedding(nn.Module):

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 num_freq_bands: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.freqs = nn.Embedding(input_dim, num_freq_bands) if input_dim != 0 else None
        self.mlps = nn.ModuleList(
            [nn.Sequential(
                nn.Linear(num_freq_bands * 2 + 1, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, hidden_dim),
            )
                for _ in range(input_dim)])
        self.to_out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.apply(weight_init)

    def _pack_eval_weights_fresh(self):
        with torch.no_grad():
            freq_2pi = (self.freqs.weight * (2.0 * math.pi)).contiguous()
            ln_eps = self.mlps[0][1].eps
            if self.input_dim == 1:
                m = self.mlps[0]
                w0 = m[0].weight.transpose(0, 1).unsqueeze(0).contiguous()
                b0 = m[0].bias.unsqueeze(0).unsqueeze(1).contiguous()
                ln_w = m[1].weight.unsqueeze(0).unsqueeze(1).contiguous()
                ln_b = m[1].bias.unsqueeze(0).unsqueeze(1).contiguous()
                w1 = m[3].weight.transpose(0, 1).unsqueeze(0).contiguous()
                b1_sum = m[3].bias.contiguous()
            else:
                w0 = torch.stack([m[0].weight.transpose(0, 1) for m in self.mlps], dim=0).contiguous()
                b0 = torch.stack([m[0].bias for m in self.mlps], dim=0).unsqueeze(1).contiguous()
                ln_w = torch.stack([m[1].weight for m in self.mlps], dim=0).unsqueeze(1).contiguous()
                ln_b = torch.stack([m[1].bias for m in self.mlps], dim=0).unsqueeze(1).contiguous()
                w1 = torch.stack([m[3].weight.transpose(0, 1) for m in self.mlps], dim=0).contiguous()
                b1_sum = torch.stack([m[3].bias for m in self.mlps], dim=0).sum(dim=0).contiguous()
        return (freq_2pi, w0, b0, ln_w, ln_b, ln_eps, w1, b1_sum)

    def pack_eval_cuda_args(self):
        """Pack fresh live weights once for a multi-step eval call (.data mutation safe).

        Pads ``w0`` along ``feat_dim`` (2*F+1) to a multiple of 4 (e.g. 129 -> 132)
        with zeros so cuBLAS strided-batched SGEMM uses 16-byte aligned LDG.128.
        """
        freq_2pi, w0, b0, ln_w, ln_b, ln_eps, w1, b1_sum = self._pack_eval_weights_fresh()
        feat_dim = w0.size(1)
        pad = (-feat_dim) & 3
        if pad:
            w0 = F.pad(w0, (0, 0, 0, pad)).contiguous()
        ln_out = self.to_out[0]
        lin_out = self.to_out[2]
        return (
            freq_2pi,
            w0,
            b0.squeeze(1).contiguous(),
            ln_w.squeeze(1).contiguous(),
            ln_b.squeeze(1).contiguous(),
            ln_eps,
            w1,
            b1_sum,
            ln_out.weight.contiguous(),
            ln_out.bias.contiguous(),
            ln_out.eps,
            lin_out.weight.contiguous(),
            lin_out.bias.contiguous(),
        )

    def forward_prepacked(
        self,
        continuous_inputs: torch.Tensor,
        packed_weights: tuple,
        cat_sum: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Eval forward reusing fresh weights packed once at the start of an inference call."""
        freq_2pi, w0, b0, ln_w, ln_b, ln_eps, w1, b1_sum = packed_weights
        c_unsq = continuous_inputs.unsqueeze(-1)
        ang = c_unsq * freq_2pi
        feat = torch.cat((ang.cos(), ang.sin(), c_unsq), dim=-1).transpose(0, 1).contiguous()
        h = torch.bmm(feat, w0).add_(b0)
        h = F.layer_norm(h, (self.hidden_dim,), eps=ln_eps).mul_(ln_w).add_(ln_b)
        F.relu_(h)
        x = torch.bmm(h, w1).sum(dim=0).add_(b1_sum)
        if cat_sum is not None:
            x = x + cat_sum
        ln_out = self.to_out[0]
        lin_out = self.to_out[2]
        x = F.layer_norm(x, (self.hidden_dim,), ln_out.weight, ln_out.bias, ln_out.eps)
        x = F.relu_(x)
        return F.linear(x, lin_out.weight, lin_out.bias)

    def forward(self,
                continuous_inputs: torch.Tensor | None = None,
                categorical_embs: list[torch.Tensor] | None = None) -> torch.Tensor:
        if continuous_inputs is None:
            if categorical_embs is not None:
                x = categorical_embs[0]
                for emb in categorical_embs[1:]:
                    x = x + emb
            else:
                raise ValueError('Both continuous_inputs and categorical_embs are None')
        else:
            if continuous_inputs.shape[0] == 0:
                return continuous_inputs.new_empty((0, self.hidden_dim))
            if not self.training and not torch.is_grad_enabled() and self.input_dim >= 1:
                if (
                    categorical_embs is None
                    and continuous_inputs.dtype == torch.float32
                    and self.freqs.weight.dtype == torch.float32
                ):
                    if continuous_inputs.is_cuda:
                        fused_op = _get_fourier_cuda_op()
                        if fused_op is not None:
                            return fused_op(continuous_inputs, *self.pack_eval_cuda_args())
                    elif continuous_inputs.device.type == "cpu":
                        fused_op = _get_fourier_cpu_op()
                        if fused_op is not None:
                            freq_2pi, w0, b0, ln_w, ln_b, ln_eps, w1, b1_sum = self._pack_eval_weights_fresh()
                            ln_out = self.to_out[0]
                            lin_out = self.to_out[2]
                            return fused_op(
                                continuous_inputs,
                                freq_2pi,
                                w0,
                                b0.squeeze(1),
                                ln_w.squeeze(1),
                                ln_b.squeeze(1),
                                ln_eps,
                                w1,
                                b1_sum,
                                ln_out.weight,
                                ln_out.bias,
                                ln_out.eps,
                                lin_out.weight,
                                lin_out.bias,
                            )
                freq_2pi, w0, b0, ln_w, ln_b, ln_eps, w1, b1_sum = self._pack_eval_weights_fresh()
                c_unsq = continuous_inputs.unsqueeze(-1)
                ang = c_unsq * freq_2pi
                feat = torch.cat((ang.cos(), ang.sin(), c_unsq), dim=-1).transpose(0, 1).contiguous()  # (D, N, 2F+1)
                h = torch.bmm(feat, w0).add_(b0)  # (D, N, H)
                h = F.layer_norm(h, (self.hidden_dim,), eps=ln_eps).mul_(ln_w).add_(ln_b)
                F.relu_(h)
                x = torch.bmm(h, w1).sum(dim=0).add_(b1_sum)  # (N, H)
            else:
                x = continuous_inputs.unsqueeze(-1) * (self.freqs.weight * (2.0 * math.pi))
                x = torch.cat([x.cos(), x.sin(), continuous_inputs.unsqueeze(-1)], dim=-1)
                acc = self.mlps[0](x[:, 0])
                for i in range(1, self.input_dim):
                    acc = acc + self.mlps[i](x[:, i])
                x = acc
            if categorical_embs is not None:
                for emb in categorical_embs:
                    x = x + emb
        if not self.training and not torch.is_grad_enabled():
            ln_out = self.to_out[0]
            lin_out = self.to_out[2]
            x = F.layer_norm(x, (self.hidden_dim,), ln_out.weight, ln_out.bias, ln_out.eps)
            x = F.relu_(x)
            return F.linear(x, lin_out.weight, lin_out.bias)
        return self.to_out(x)


class MLPEmbedding(nn.Module):
    def __init__(self,
                 input_dim: int,
                 hidden_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim))
        self.apply(weight_init)

    def forward(self,
                continuous_inputs: torch.Tensor | None = None,
                categorical_embs: list[torch.Tensor] | None = None) -> torch.Tensor:
        if continuous_inputs is None:
            if categorical_embs is not None:
                x = torch.stack(categorical_embs).sum(dim=0)
            else:
                raise ValueError('Both continuous_inputs and categorical_embs are None')
        else:
            x = self.mlp(continuous_inputs)
            if categorical_embs is not None:
                x = x + torch.stack(categorical_embs).sum(dim=0)
        return x
