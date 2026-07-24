import torch
import torch.nn as nn
from ray.rllib.algorithms.dqn.dqn_torch_model import DQNTorchModel
from ray.rllib.utils.torch_utils import FLOAT_MIN, FLOAT_MAX
import gymnasium as gym


class SetTransformerSchedulerDQN(DQNTorchModel):
    """
    Kestrel DQN Set Transformer .
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kw):
        DQNTorchModel.__init__(
            self, obs_space, action_space, num_outputs, model_config, name, **kw
        )

        # ── Static dimensions──
        self.waiting_job_feats = 7
        self.running_job_feats = 8
        self.waiting_jobs = 32
        self.running_jobs = 16

        self.waiting_dim = self.waiting_jobs * self.waiting_job_feats        # 32 * 7 = 224
        self.running_dim = self.running_jobs * self.running_job_feats        # 16 * 8 = 128

        if hasattr(obs_space, "original_space"):
            self.total_obs_dim = obs_space.original_space["obs"].shape[0]
        elif isinstance(obs_space, gym.spaces.Dict):
            self.total_obs_dim = obs_space["obs"].shape[0]
        else:
            self.total_obs_dim = obs_space.shape[0]

        embed_dim = 64
        n_heads   = 4

        # ── Jobs Embedding ─────────────────────────────────────
        self.waiting_embed = nn.Sequential(
            nn.Linear(self.waiting_job_feats, embed_dim),
            nn.ReLU(),
        )
        self.running_embed = nn.Sequential(
            nn.Linear(self.running_job_feats, embed_dim),
            nn.ReLU(),
        )

        # ── Self-Attention (only in queue_rest) ─────────────────────
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=n_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(embed_dim)

        # Final MLP
        rest_dim = self.total_obs_dim - self.waiting_dim - self.running_dim

        assert rest_dim > 0, (
            f"rest_dim={rest_dim}. "
            f"obs_dim={self.total_obs_dim}, "
            f"waiting_dim={self.waiting_dim}, "
            f"running_dim={self.running_dim}"
        )

        mlp_input_dim = embed_dim * 6 + rest_dim

        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 256), nn.Tanh(),
            nn.Linear(256, 256), nn.Tanh(),
        )

        self.q_layer = nn.Linear(256, num_outputs)
        self._features = None

        assert self.total_obs_dim >= (self.waiting_dim + self.running_dim), (
            f"obs_dim={self.total_obs_dim} "
            f"too small for waiting={self.waiting_dim} "
            f"and running={self.running_dim}"
        )

    def forward(self, input_dict, state, seq_lens):
        if isinstance(input_dict["obs"], dict):
            obs = input_dict["obs"]["obs"].float()
        else:
            obs = input_dict["obs"].float()

        mask = (input_dict["obs"]["action_mask"].float()
                if isinstance(input_dict["obs"], dict)
                else input_dict.get("action_mask", None))

        # ── Split queue / rest ────────────────────────────────
        waiting = obs[:, :self.waiting_dim].reshape(-1, self.waiting_jobs, self.waiting_job_feats)
        running = obs[:, self.waiting_dim:self.waiting_dim + self.running_dim].reshape(-1, self.running_jobs, self.running_job_feats)
        rest = obs[:, self.waiting_dim + self.running_dim:]

        # ── Separate the priority job ──────────────────────────
        job_current  = waiting[:, 0, :]
        waiting_rest = waiting[:, 1:, :]

        # ── Embeddings ─────────────────────────────────────────
        job_emb     = self.waiting_embed(job_current)
        waiting_emb = self.waiting_embed(waiting_rest)
        running_emb = self.running_embed(running)

        # ── Self-Attention ─────────────────────────────────────
        waiting_out, _ = self.attn(waiting_emb, waiting_emb, waiting_emb)
        waiting_ctx = self.attn_norm(waiting_emb + waiting_out)

        running_out, _ = self.attn(running_emb, running_emb, running_emb)
        running_ctx = self.attn_norm(running_emb + running_out)

        # Cross-attention: job queries the queue context
        job_q = job_emb.unsqueeze(1)
        waiting_cross, _ = self.attn(job_q, waiting_ctx, waiting_ctx)
        waiting_job_ctx = waiting_cross.squeeze(1)

        running_cross, _ = self.attn(job_q, running_ctx, running_ctx)
        running_job_ctx = running_cross.squeeze(1)

        waiting_mean, waiting_max = waiting_ctx.mean(dim=1), waiting_ctx.max(dim=1).values
        running_mean, running_max = running_ctx.mean(dim=1), running_ctx.max(dim=1).values

        combined = torch.cat(
            [waiting_job_ctx, running_job_ctx, waiting_mean, waiting_max,
             running_mean, running_max, rest], dim=1
        )

        self._features = self.mlp(combined)
        q_values = self.q_layer(self._features)

        if mask is not None:
            inf_mask = torch.clamp(torch.log(mask), FLOAT_MIN, FLOAT_MAX)
            q_values = q_values + inf_mask

        return q_values, state

    def value_function(self):
        return torch.zeros(self._features.shape[0], device=self._features.device)