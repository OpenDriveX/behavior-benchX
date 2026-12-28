# Copyright (c) 2026 Copyright holder of the paper "Scaling RL for Autonomous Driving Is Not Enough: A Behavior Benchmark for True Generalization" submitted to NeurIPS2026 for review.
# SPDX-License-Identifier: AGPL-3.0
#
# This source code is derived from PufferDrive V2.0
# (https://github.com/Emerge-Lab/PufferDrive/)
# Copyright (c) 2026 PufferDrive, licensed under the MIT license.

from torch import nn
import torch
import torch.nn.functional as F

import pufferlib
import pufferlib.models

from pufferlib.models import Default as Policy  # noqa: F401
from pufferlib.models import Convolutional as Conv  # noqa: F401


Recurrent = pufferlib.models.LSTMWrapper


def _encode_road_objects(road_encoder: nn.Sequential, road_objects: torch.Tensor, road_features: int) -> torch.Tensor:
    """Apply road_encoder without materializing (B, R, 7) one-hot + (B, R, 13) concat tensors.

    Mathematically identical to F.one_hot(cat, 7) + torch.cat + road_encoder, with exact autograd
    and unchanged state_dict layout.
    """
    n_cont = road_features - 1
    road_continuous = road_objects[:, :, :n_cont]
    road_categorical = road_objects[:, :, n_cont].long()
    if (
        isinstance(road_encoder, nn.Sequential)
        and len(road_encoder) >= 1
        and isinstance(road_encoder[0], nn.Linear)
        and road_encoder[0].in_features == n_cont + 7
    ):
        lin0 = road_encoder[0]
        h = F.linear(road_continuous, lin0.weight[:, :n_cont], lin0.bias)
        h.add_(F.embedding(road_categorical, lin0.weight[:, n_cont:].t()))
        for idx in range(1, len(road_encoder)):
            h = road_encoder[idx](h)
        return h
    road_onehot = F.one_hot(road_categorical, num_classes=7)
    return road_encoder(torch.cat([road_continuous, road_onehot], dim=2))


def _entity_mlp(in_dim: int, out_dim: int, *, with_gelu: bool = False) -> nn.Sequential:
    layers = [
        pufferlib.pytorch.layer_init(nn.Linear(in_dim, out_dim)),
        nn.LayerNorm(out_dim),
    ]
    if with_gelu:
        layers.append(nn.GELU())
    layers.append(pufferlib.pytorch.layer_init(nn.Linear(out_dim, out_dim)))
    return nn.Sequential(*layers)


class _DrivePolicyMixin:
    """Shared observation parsing, action/value decoding, and encoder scaffolding for Drive policies."""

    def _init_drive_metadata(self, env, hidden_size: int, *, include_creward: bool = False) -> None:
        self.hidden_size = hidden_size
        self.observation_size = env.single_observation_space.shape[0]
        self.max_partner_objects = env.max_partner_objects
        self.partner_features = env.partner_features
        self.max_road_objects = env.max_road_objects
        self.road_features = env.road_features
        self.road_features_after_onehot = env.road_features + 6
        self.ego_dim = 10 if env.dynamics_model == "jerk" else 7
        if include_creward:
            from pufferlib.ocean.drive import binding
            self.creward_dim = binding.CREWARD_FEATURES

    def _init_action_value_heads(self, env, hidden_size: int) -> None:
        self.is_continuous = isinstance(env.single_action_space, pufferlib.spaces.Box)
        self.atn_dim = (
            (env.single_action_space.shape[0],) * 2
            if self.is_continuous
            else env.single_action_space.nvec.tolist()
        )
        self.actor = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, sum(self.atn_dim)), std=0.01)
        self.value_fn = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 1), std=1)

    def _parse_obs(self, observations: torch.Tensor, *, ego_offset: int = 0, include_creward: bool = False):
        ego_dim = self.ego_dim
        partner_dim = self.max_partner_objects * self.partner_features
        road_dim = self.max_road_objects * self.road_features
        ego_obs = observations[:, ego_offset:ego_dim]
        p_start = ego_dim
        r_start = p_start + partner_dim
        partner_objects = observations[:, p_start:r_start].view(-1, self.max_partner_objects, self.partner_features)
        road_objects = observations[:, r_start:r_start + road_dim].view(-1, self.max_road_objects, self.road_features)
        if not include_creward:
            return ego_obs, partner_objects, road_objects
        c_start = r_start + road_dim
        creward_obs = observations[:, c_start:c_start + self.creward_dim]
        return ego_obs, partner_objects, road_objects, creward_obs

    def forward(self, observations, state=None, trunc_or_term_before=None, episode_ended=False):
        hidden = self.encode_observations(observations)
        return self.decode_actions(hidden)

    def forward_train(self, x, state=None):
        return self.forward(x, state)

    def forward_eval(self, x, state=None):
        return self.forward(x, state)

    def _decode_from_actor_critic_hidden(self, actor_h: torch.Tensor, critic_h: torch.Tensor):
        if self.is_continuous:
            loc, scale = torch.split(self.actor(actor_h), self.atn_dim, dim=1)
            action = torch.distributions.Normal(loc, F.softplus(scale) + 1e-4)
        else:
            action = torch.split(self.actor(actor_h), self.atn_dim, dim=1)
        return action, self.value_fn(critic_h)

    def decode_actions(self, flat_hidden):
        return self._decode_from_actor_critic_hidden(flat_hidden, flat_hidden)


class Drive(_DrivePolicyMixin, nn.Module):
    _conditioned = False

    def __init__(self, env, input_size=128, hidden_size=128, action_chunk_size=1, **kwargs):
        super().__init__()
        self.action_chunk_size = action_chunk_size
        self._init_drive_metadata(env, hidden_size, include_creward=self._conditioned)
        self.ego_encoder = _entity_mlp(self.ego_dim, input_size)
        self.road_encoder = _entity_mlp(self.road_features_after_onehot, input_size)
        self.partner_encoder = _entity_mlp(self.partner_features, input_size)
        branches = 3
        if self._conditioned:
            self.creward_encoder = _entity_mlp(self.creward_dim, input_size)
            branches = 4
        self.shared_embedding = nn.Sequential(
            nn.GELU(),
            pufferlib.pytorch.layer_init(nn.Linear(branches * input_size, hidden_size)),
        )
        self._init_action_value_heads(env, hidden_size)

    def encode_observations(self, observations, state=None):
        parsed = self._parse_obs(observations, include_creward=self._conditioned)
        ego_obs, partner_objects, road_objects = parsed[:3]
        parts = [
            self.ego_encoder(ego_obs),
            _encode_road_objects(self.road_encoder, road_objects, self.road_features).max(dim=1)[0],
            self.partner_encoder(partner_objects).max(dim=1)[0],
        ]
        if self._conditioned:
            parts.append(self.creward_encoder(parsed[3]))
        return F.relu(self.shared_embedding(torch.cat(parts, dim=1)))


class DriveConditioned(Drive):
    """Drive policy with Gigaflow-paper reward conditioning (Creward)."""
    _conditioned = True


class DriveTransformer(nn.Module):
    """Drive policy with ego-centric cross-attention over partner and road entities.

    Replaces the max-pool aggregation in Drive with a single cross-attention layer
    where the ego embedding queries against all partner and road entity embeddings.
    Drop-in replacement for Drive -- same encode_observations/decode_actions interface.
    """

    def __init__(self, env, input_size=128, hidden_size=128, num_heads=4, num_layers=1, **kwargs):
        super().__init__()
        self.hidden_size = hidden_size
        self.observation_size = env.single_observation_space.shape[0]
        self.max_partner_objects = env.max_partner_objects
        self.partner_features = env.partner_features
        self.max_road_objects = env.max_road_objects
        self.road_features = env.road_features
        self.road_features_after_onehot = env.road_features + 6

        self.ego_dim = 10 if env.dynamics_model == "jerk" else 7

        # Per-entity encoders (same as Drive)
        self.ego_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.ego_dim, input_size)),
            nn.LayerNorm(input_size),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )
        self.partner_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.partner_features, input_size)),
            nn.LayerNorm(input_size),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )
        self.road_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.road_features_after_onehot, input_size)),
            nn.LayerNorm(input_size),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )

        # Type embeddings: 0=ego, 1=partner, 2=road
        self.type_embed = nn.Embedding(3, input_size)

        # Cross-attention layers
        self.num_layers = num_layers
        self.cross_attns = nn.ModuleList()
        self.attn_norms = nn.ModuleList()
        self.ffns = nn.ModuleList()
        self.ffn_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.cross_attns.append(
                nn.MultiheadAttention(input_size, num_heads, batch_first=True)
            )
            self.attn_norms.append(nn.LayerNorm(input_size))
            self.ffns.append(nn.Sequential(
                nn.Linear(input_size, input_size * 2),
                nn.GELU(),
                nn.Linear(input_size * 2, input_size),
            ))
            self.ffn_norms.append(nn.LayerNorm(input_size))

        # Output projection
        self.output_proj = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(input_size, hidden_size)),
            nn.GELU(),
        )

        self.is_continuous = isinstance(env.single_action_space, pufferlib.spaces.Box)
        if self.is_continuous:
            self.atn_dim = (env.single_action_space.shape[0],) * 2
        else:
            self.atn_dim = env.single_action_space.nvec.tolist()

        self.actor = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, sum(self.atn_dim)), std=0.01)
        self.value_fn = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 1), std=1)

    def forward(self, observations, state=None):
        hidden = self.encode_observations(observations)
        actions, value = self.decode_actions(hidden)
        return actions, value

    def forward_train(self, x, state=None):
        return self.forward(x, state)

    def forward_eval(self, x, state=None):
        return self.forward(x, state)

    def encode_observations(self, observations, state=None):
        B = observations.shape[0]
        device = observations.device
        ego_dim = self.ego_dim
        partner_dim = self.max_partner_objects * self.partner_features
        road_dim = self.max_road_objects * self.road_features

        # 1. Parse flat observation into structured components
        ego_obs = observations[:, :ego_dim]
        partner_obs = observations[:, ego_dim:ego_dim + partner_dim]
        road_obs = observations[:, ego_dim + partner_dim:ego_dim + partner_dim + road_dim]

        # 2. Reshape into entity sets
        partner_objects = partner_obs.view(B, self.max_partner_objects, self.partner_features)
        road_objects = road_obs.view(B, self.max_road_objects, self.road_features)

        # 3. Build padding masks BEFORE one-hot (True = ignore zero-padded slots)
        partner_mask = partner_objects.abs().sum(-1) == 0          # (B, P)
        road_mask = road_objects.abs().sum(-1) == 0                # (B, R)
        kv_mask = torch.cat([partner_mask, road_mask], dim=1)      # (B, P+R)

        # 4-5. Encode each entity type without materializing road one-hot tensor
        ego_emb = self.ego_encoder(ego_obs).unsqueeze(1)          # (B, 1, D)
        partner_emb = self.partner_encoder(partner_objects)        # (B, P, D)
        road_emb = _encode_road_objects(self.road_encoder, road_objects, self.road_features)  # (B, R, D)

        # 6. Add type embeddings (direct weight indexing avoids per-forward index allocations)
        ego_emb = ego_emb + self.type_embed.weight[0].view(1, 1, -1)
        partner_emb = partner_emb + self.type_embed.weight[1].view(1, 1, -1)
        road_emb = road_emb + self.type_embed.weight[2].view(1, 1, -1)

        # 7. Build K/V sequence (include ego so attention never has all-masked keys)
        ego_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)  # ego is never masked
        kv = torch.cat([ego_emb, partner_emb, road_emb], dim=1)   # (B, 1+P+R, D)
        kv_mask = torch.cat([ego_mask, kv_mask], dim=1)            # (B, 1+P+R)

        # 8. Cross-attention layers (need_weights=False enables PyTorch SDPA fast path)
        q = ego_emb
        for i in range(self.num_layers):
            attn_out, _ = self.cross_attns[i](
                query=q, key=kv, value=kv,
                key_padding_mask=kv_mask,
                need_weights=False,
            )
            q = self.attn_norms[i](q + attn_out)
            q = self.ffn_norms[i](q + self.ffns[i](q))

        # 9. Output projection
        out = q.squeeze(1)                                         # (B, D)
        return self.output_proj(out)                               # (B, hidden_size)

    def decode_actions(self, flat_hidden):
        if self.is_continuous:
            parameters = self.actor(flat_hidden)
            loc, scale = torch.split(parameters, self.atn_dim, dim=1)
            std = torch.nn.functional.softplus(scale) + 1e-4
            action = torch.distributions.Normal(loc, std)
        else:
            action = self.actor(flat_hidden)
            action = torch.split(action, self.atn_dim, dim=1)
        value = self.value_fn(flat_hidden)
        return action, value


class DriveNoGoal(Drive):
    """Drive policy that ignores the 2 goal features (obs[0:2]).

    Accepts the same full observation vector but only uses ego[2:7]
    (speed, width, length, collision, respawn) = 5 features.
    """

    def __init__(self, env, input_size=128, hidden_size=128, **kwargs):
        super().__init__(env, input_size=input_size, hidden_size=hidden_size, **kwargs)
        # Override ego_dim and ego_encoder for 5 features (no goal)
        self.ego_dim_no_goal = self.ego_dim - 2  # 5 for classic, 8 for jerk
        self.ego_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.ego_dim_no_goal, input_size)),
            nn.LayerNorm(input_size),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )

    def encode_observations(self, observations, state=None):
        ego_dim = self.ego_dim  # full ego dim (7) for slicing the obs vector
        partner_dim = self.max_partner_objects * self.partner_features
        road_dim = self.max_road_objects * self.road_features

        # Skip first 2 features (goal_x, goal_y)
        ego_obs = observations[:, 2:ego_dim]
        partner_obs = observations[:, ego_dim : ego_dim + partner_dim]
        road_obs = observations[:, ego_dim + partner_dim : ego_dim + partner_dim + road_dim]

        partner_objects = partner_obs.view(-1, self.max_partner_objects, self.partner_features)
        road_objects = road_obs.view(-1, self.max_road_objects, self.road_features)

        ego_features = self.ego_encoder(ego_obs)
        partner_features, _ = self.partner_encoder(partner_objects).max(dim=1)
        road_features, _ = _encode_road_objects(self.road_encoder, road_objects, self.road_features).max(dim=1)

        concat_features = torch.cat([ego_features, road_features, partner_features], dim=1)
        embedding = F.relu(self.shared_embedding(concat_features))
        return embedding


class _DriveGameFormerBase(_DrivePolicyMixin, nn.Module):
    """Shared GameFormer encoder-decoder backbone (optionally reward-conditioned)."""
    _conditioned = False

    def __init__(self, env, input_size=128, hidden_size=128,
                 num_heads=4, num_enc_layers=2, ffn_expansion=2, dropout=0.0,
                 **kwargs):
        super().__init__()
        self._init_drive_metadata(env, hidden_size, include_creward=self._conditioned)
        self.num_agents = 1 + self.max_partner_objects
        self.ego_encoder = _entity_mlp(self.ego_dim, input_size)
        self.partner_encoder = _entity_mlp(self.partner_features, input_size)
        self.road_encoder = _entity_mlp(self.road_features_after_onehot, input_size)
        if self._conditioned:
            self.creward_encoder = _entity_mlp(self.creward_dim, input_size)
        self.type_embed = nn.Embedding(4 if self._conditioned else 3, input_size)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=input_size, nhead=num_heads, dim_feedforward=input_size * ffn_expansion,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_enc_layers, enable_nested_tensor=False)

        def _dec_ffn():
            return nn.Sequential(
                nn.Linear(input_size, input_size * ffn_expansion),
                nn.GELU(),
                nn.Linear(input_size * ffn_expansion, input_size),
            )

        self.dec_self_norm = nn.LayerNorm(input_size)
        self.dec_self_attn = nn.MultiheadAttention(input_size, num_heads, dropout=dropout, batch_first=True)
        self.dec_self_ffn_norm = nn.LayerNorm(input_size)
        self.dec_self_ffn = _dec_ffn()

        self.dec_cross_norm = nn.LayerNorm(input_size)
        self.dec_cross_attn = nn.MultiheadAttention(input_size, num_heads, dropout=dropout, batch_first=True)
        self.dec_cross_ffn_norm = nn.LayerNorm(input_size)
        self.dec_cross_ffn = _dec_ffn()

        self.output_proj = nn.Sequential(
            nn.LayerNorm(input_size),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, hidden_size)),
            nn.GELU(),
        )
        self._init_action_value_heads(env, hidden_size)

    def encode_observations(self, observations, state=None):
        B = observations.shape[0]
        device = observations.device
        parsed = self._parse_obs(observations, include_creward=self._conditioned)
        ego_obs, partner_objects, road_objects = parsed[:3]

        ego_mask = torch.zeros(B, 1, dtype=torch.bool, device=device)
        partner_mask = partner_objects.abs().sum(-1) == 0
        road_mask = road_objects.abs().sum(-1) == 0
        agent_mask = torch.cat([ego_mask, partner_mask], dim=1)

        toks = [
            self.ego_encoder(ego_obs).unsqueeze(1) + self.type_embed.weight[0].view(1, 1, -1),
            self.partner_encoder(partner_objects) + self.type_embed.weight[1].view(1, 1, -1),
            _encode_road_objects(self.road_encoder, road_objects, self.road_features) + self.type_embed.weight[2].view(1, 1, -1),
        ]
        masks = [ego_mask, partner_mask, road_mask]
        if self._conditioned:
            toks.append(self.creward_encoder(parsed[3]).unsqueeze(1) + self.type_embed.weight[3].view(1, 1, -1))
            masks.append(torch.zeros(B, 1, dtype=torch.bool, device=device))

        tokens = torch.cat(toks, dim=1)
        scene_mask = torch.cat(masks, dim=1)
        enc_out = self.encoder(tokens, src_key_padding_mask=scene_mask)
        agents = enc_out[:, :self.num_agents]

        an = self.dec_self_norm(agents)
        agents = agents + self.dec_self_attn(an, an, an, key_padding_mask=agent_mask, need_weights=False)[0]
        agents = agents + self.dec_self_ffn(self.dec_self_ffn_norm(agents))

        an = self.dec_cross_norm(agents)
        agents = agents + self.dec_cross_attn(an, enc_out, enc_out, key_padding_mask=scene_mask, need_weights=False)[0]
        agents = agents + self.dec_cross_ffn(self.dec_cross_ffn_norm(agents))
        return self.output_proj(agents[:, 0])


class DriveGameFormer(_DriveGameFormerBase):
    """GameFormer-style encoder-decoder policy for Drive."""
    _conditioned = False


class _DrivePaperBase(_DrivePolicyMixin, nn.Module):
    """Shared paper-exact Gigaflow separate-tower MLP architecture."""
    _conditioned = False

    def __init__(self, env, input_size=128, hidden_size=1024, **kwargs):
        super().__init__()
        self._init_drive_metadata(env, hidden_size, include_creward=self._conditioned)
        self.input_size = input_size
        branches = 4 if self._conditioned else 3

        def build_tower():
            tower = nn.ModuleDict()
            tower["ego"] = _entity_mlp(self.ego_dim, input_size, with_gelu=True)
            tower["partner"] = _entity_mlp(self.partner_features, input_size, with_gelu=True)
            tower["road"] = _entity_mlp(self.road_features_after_onehot, input_size, with_gelu=True)
            if self._conditioned:
                tower["creward"] = _entity_mlp(self.creward_dim, input_size, with_gelu=True)
            tower["backbone"] = nn.Sequential(
                pufferlib.pytorch.layer_init(nn.Linear(branches * input_size, hidden_size)),
                nn.GELU(),
                pufferlib.pytorch.layer_init(nn.Linear(hidden_size, hidden_size)),
                nn.GELU(),
                pufferlib.pytorch.layer_init(nn.Linear(hidden_size, hidden_size)),
                nn.GELU(),
            )
            return tower

        self.actor_tower = build_tower()
        self.critic_tower = build_tower()
        self._init_action_value_heads(env, hidden_size)

    def _tower_forward(self, tower, parsed):
        feats = [
            tower["ego"](parsed[0]),
            tower["partner"](parsed[1]).max(dim=1)[0],
            _encode_road_objects(tower["road"], parsed[2], self.road_features).max(dim=1)[0],
        ]
        if self._conditioned:
            feats.append(tower["creward"](parsed[3]))
        return tower["backbone"](torch.cat(feats, dim=1))

    def encode_observations(self, observations, state=None):
        parsed = self._parse_obs(observations, include_creward=self._conditioned)
        return torch.cat([
            self._tower_forward(self.actor_tower, parsed),
            self._tower_forward(self.critic_tower, parsed),
        ], dim=1)

    def decode_actions(self, flat_hidden):
        actor_h, critic_h = torch.split(flat_hidden, self.hidden_size, dim=1)
        return self._decode_from_actor_critic_hidden(actor_h, critic_h)

    def forward_actor_only(self, observations):
        """Evaluate only the actor tower and action head (bit-exact vs ``forward(...)[0]``)."""
        parsed = self._parse_obs(observations, include_creward=self._conditioned)
        actor_h = self._tower_forward(self.actor_tower, parsed)
        if self.is_continuous:
            loc, scale = torch.split(self.actor(actor_h), self.atn_dim, dim=1)
            return torch.distributions.Normal(loc, F.softplus(scale) + 1e-4)
        return torch.split(self.actor(actor_h), self.atn_dim, dim=1)


class DriveConditionedPaper(_DrivePaperBase):
    """Paper-exact Gigaflow MLP architecture with reward conditioning."""
    _conditioned = True


class DrivePaper(_DrivePaperBase):
    """Paper-exact Gigaflow MLP architecture without reward conditioning."""
    _conditioned = False


class DriveGameFormerConditioned(_DriveGameFormerBase):
    """DriveGameFormer + reward conditioning (Gigaflow paper S. 14)."""
    _conditioned = True


class DriveLatentWorldModel(nn.Module):
    """Drive policy with a latent world model for N-step imagination.

    Encoder maps observations to latent z_t, from which action and value are predicted.
    A transition model predicts z_t from (z_{t-1}, a_{t-1}), enabling multi-step
    rollouts without stepping through the environment.
    """

    def __init__(self, env, input_size=128, hidden_size=256, transition_loss_coef=1.0, **kwargs):
        super().__init__()
        self.hidden_size = hidden_size
        self.transition_loss_coef = transition_loss_coef
        self.observation_size = env.single_observation_space.shape[0]
        self.max_partner_objects = env.max_partner_objects
        self.partner_features = env.partner_features
        self.max_road_objects = env.max_road_objects
        self.road_features = env.road_features
        self.road_features_after_onehot = env.road_features + 6

        # Encoder (identical to Drive)
        self.ego_dim = 10 if env.dynamics_model == "jerk" else 7
        self.ego_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.ego_dim, input_size)),
            nn.LayerNorm(input_size),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )
        self.road_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.road_features_after_onehot, input_size)),
            nn.LayerNorm(input_size),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )
        self.partner_encoder = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(self.partner_features, input_size)),
            nn.LayerNorm(input_size),
            pufferlib.pytorch.layer_init(nn.Linear(input_size, input_size)),
        )
        self.shared_embedding = nn.Sequential(
            nn.GELU(),
            pufferlib.pytorch.layer_init(nn.Linear(3 * input_size, hidden_size)),
        )

        # Action space
        self.is_continuous = isinstance(env.single_action_space, pufferlib.spaces.Box)
        if self.is_continuous:
            self.atn_dim = (env.single_action_space.shape[0],) * 2
        else:
            self.atn_dim = env.single_action_space.nvec.tolist()

        # Transition model: (z_{t-1}, action_embedding) -> z_t_hat
        action_input_dim = sum(self.atn_dim)  # one-hot encoded actions
        self.transition_model = nn.Sequential(
            pufferlib.pytorch.layer_init(nn.Linear(hidden_size + action_input_dim, hidden_size)),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            pufferlib.pytorch.layer_init(nn.Linear(hidden_size, hidden_size)),
        )

        # Actor and value heads
        self.actor = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, sum(self.atn_dim)), std=0.01)
        self.value_fn = pufferlib.pytorch.layer_init(nn.Linear(hidden_size, 1), std=1)

    def encode_observations(self, observations, state=None):
        ego_dim = self.ego_dim
        partner_dim = self.max_partner_objects * self.partner_features
        road_dim = self.max_road_objects * self.road_features
        ego_obs = observations[:, :ego_dim]
        partner_obs = observations[:, ego_dim : ego_dim + partner_dim]
        road_obs = observations[:, ego_dim + partner_dim : ego_dim + partner_dim + road_dim]

        partner_objects = partner_obs.view(-1, self.max_partner_objects, self.partner_features)
        road_objects = road_obs.view(-1, self.max_road_objects, self.road_features)

        ego_features = self.ego_encoder(ego_obs)
        partner_features, _ = self.partner_encoder(partner_objects).max(dim=1)
        road_features, _ = _encode_road_objects(self.road_encoder, road_objects, self.road_features).max(dim=1)

        concat_features = torch.cat([ego_features, road_features, partner_features], dim=1)
        embedding = F.relu(self.shared_embedding(concat_features))
        return embedding

    def transition(self, z_prev, action_prev):
        """Predict next latent from previous latent and action."""
        action_onehots = []
        offset = 0
        for dim_size in self.atn_dim:
            a = action_prev[:, offset] if action_prev.dim() > 1 else action_prev
            action_onehots.append(F.one_hot(a.long(), num_classes=dim_size).float())
            offset += 1
        action_embed = torch.cat(action_onehots, dim=-1)
        transition_input = torch.cat([z_prev, action_embed], dim=-1)
        return self.transition_model(transition_input)

    def decode_actions(self, flat_hidden):
        if self.is_continuous:
            parameters = self.actor(flat_hidden)
            loc, scale = torch.split(parameters, self.atn_dim, dim=1)
            std = torch.nn.functional.softplus(scale) + 1e-4
            action = torch.distributions.Normal(loc, std)
        else:
            action = self.actor(flat_hidden)
            action = torch.split(action, self.atn_dim, dim=1)
        value = self.value_fn(flat_hidden)
        return action, value

    def forward(self, observations, state=None):
        hidden = self.encode_observations(observations)
        actions, value = self.decode_actions(hidden)
        return actions, value

    def forward_eval(self, x, state=None):
        return self.forward(x, state)

    def forward_train(self, x, state=None):
        return self.forward(x, state)

    def imagine(self, z_0, n_steps):
        """Generate N-step action proposals from initial latent z_0 (for evaluation)."""
        z = z_0
        actions_list = []
        values_list = []
        for _ in range(n_steps):
            logits, value = self.decode_actions(z)
            action = pufferlib.pytorch.sample_logits(logits)[0]
            actions_list.append(action)
            values_list.append(value)
            z = self.transition(z, action)
        return actions_list, values_list


class LatentWorldModelWrapper(nn.Module):
    """Wrapper for DriveLatentWorldModel following the LSTMWrapper protocol.

    During eval: encodes obs, stores latent in state for continuity.
    During training: iterates over timesteps, computes transition consistency loss.
    """

    def __init__(self, env, policy, input_size=256, hidden_size=256,
                 imagination_horizon=4, **kwargs):
        super().__init__()
        self.policy = policy
        self.obs_shape = env.single_observation_space.shape
        self.hidden_size = hidden_size
        self.is_continuous = self.policy.is_continuous
        self.atn_dim = self.policy.atn_dim
        self.imagination_horizon = imagination_horizon
        self._transition_loss = None

    def forward_eval(self, observations, state):
        z = self.policy.encode_observations(observations)
        state["lstm_h"] = z.detach()
        state["lstm_c"] = torch.zeros_like(z)
        logits, value = self.policy.decode_actions(z)
        return logits, value

    def forward(self, observations, state, trunc_or_term_before, episode_ended=False):
        device = observations.device
        x = observations
        x_shape, space_shape = x.shape, self.obs_shape
        x_n, space_n = len(x_shape), len(space_shape)

        if x_n == space_n + 1:
            B, TT = x_shape[0], 1
        elif x_n == space_n + 2:
            B, TT = x_shape[:2]
        else:
            raise ValueError("Invalid input tensor shape", x.shape)

        values = torch.zeros(B, TT, device=device)
        logits = torch.zeros(B, TT, sum(self.atn_dim), device=device)
        transition_losses = []

        z_prev = state["lstm_h"]  # latent from previous BPTT window (or None)
        K = self.imagination_horizon
        steps_since_encode = 0  # counts steps since last encoder re-anchor

        for t in range(TT):
            mask = trunc_or_term_before[:, t] == 1.0
            if z_prev is not None and mask.any():
                z_prev = torch.where(mask.unsqueeze(-1), torch.zeros_like(z_prev), z_prev)

            # Re-anchor from encoder every K steps, at first step, or after episode reset
            use_encoder = (z_prev is None) or (steps_since_encode >= K) or mask.any()

            if use_encoder:
                z_t_encoded = self.policy.encode_observations(x[:, t, :])
                if t > 0 and z_prev is not None and not mask.all():
                    # Transition step for non-reset agents
                    a_prev = state["action"][:, t - 1, :]
                    z_t_trans = self.policy.transition(z_prev, a_prev)
                    # Consistency loss: transition should match encoder
                    valid = ~mask
                    if valid.any():
                        loss = F.mse_loss(z_t_trans[valid], z_t_encoded.detach()[valid])
                        transition_losses.append(loss)
                # Use encoder output and reset imagination counter
                z_t = z_t_encoded
                steps_since_encode = 0
            else:
                # Imagination: use transition model only
                a_prev = state["action"][:, t - 1, :]
                z_t = self.policy.transition(z_prev, a_prev)
                # Consistency loss against encoder target
                with torch.no_grad():
                    z_t_encoded = self.policy.encode_observations(x[:, t, :])
                valid = ~mask
                if valid.any():
                    loss = F.mse_loss(z_t[valid], z_t_encoded[valid])
                    transition_losses.append(loss)

            logits_t, value_t = self.policy.decode_actions(z_t)
            logits[:, t, :] = logits_t[0] if isinstance(logits_t, tuple) else logits_t
            values[:, t] = value_t.flatten()

            z_prev = z_t  # no detach within imagination window
            steps_since_encode += 1

        state["lstm_h"] = z_prev.detach()
        state["lstm_c"] = torch.zeros_like(z_prev)

        if episode_ended:
            state["lstm_h"] = state["lstm_h"].detach()
            state["lstm_c"] = state["lstm_c"].detach()

        if transition_losses:
            self._transition_loss = self.policy.transition_loss_coef * torch.stack(transition_losses).mean()
        else:
            self._transition_loss = torch.tensor(0.0, device=device)

        logits = logits.reshape(B * TT, sum(self.atn_dim))
        logits_tuple = (logits,)
        return logits_tuple, values

    def compute_auxiliary_loss(self):
        loss = self._transition_loss if self._transition_loss is not None else torch.tensor(0.0)
        logs = {"transition_loss": loss.item()}
        self._transition_loss = None
        return loss, logs
