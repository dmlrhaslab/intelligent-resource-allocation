import torch
import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.annotations import override
import gymnasium as gym   


class SetTransformerScheduler(TorchModelV2, nn.Module):
    """
    Set Transformer para Eagle HPC Scheduler.
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        # ── Static dimensions ──
        self.job_feats = 7
        self.n_jobs    = 32
        self.queue_dim = self.n_jobs * self.job_feats          # 7 * 32 = 224
        if hasattr(obs_space, "original_space"):
            self.total_obs_dim = obs_space.original_space["obs"].shape[0]

        elif isinstance(obs_space, gym.spaces.Dict):
            self.total_obs_dim = obs_space["obs"].shape[0]

        else:
            self.total_obs_dim = obs_space.shape[0]
        #391 - kestrel  #369 - eagle                             

        embed_dim = 64
        n_heads   = 4

        # ── Jobs Embedding ─────────────────────────────────────
        self.job_embed = nn.Sequential(
            nn.Linear(self.job_feats, embed_dim),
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

        # ── Final MLP (273 dimensions) ──────────────────────
        #mlp_input_dim = embed_dim * 2 + (self.total_obs_dim - self.queue_dim)  # 64*2+145 = 273
        
        mlp_input_dim = embed_dim * 3 + (self.total_obs_dim - self.queue_dim) # 64*3+145 = 348


        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
        )

        self.logits_layer = nn.Linear(256, num_outputs)
        self.value_layer  = nn.Linear(256, 1)

        self._features = None

        rest_dim = self.total_obs_dim - self.queue_dim
        print(f"[SetTransformer] obs_dim={self.total_obs_dim} | "
            f"queue_dim={self.queue_dim} | rest_dim={rest_dim} | "
            f"mlp_input={mlp_input_dim} | outputs={num_outputs}")

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):

        if isinstance(input_dict["obs"], dict):
            obs = input_dict["obs"]["obs"].float()      # (B, 369)
        else:
            obs = input_dict["obs"].float()             # fallback if obs is not a dict

        mask = input_dict["obs"]["action_mask"].float() if isinstance(input_dict["obs"], dict) else input_dict.get("action_mask", None)

        # ── Split queue / rest ────────────────────────────────
        queue = obs[:, :self.queue_dim].reshape(-1, self.n_jobs, self.job_feats)   # (B, 32, 7)
        rest  = obs[:, self.queue_dim:]                                            # (B, 145)

        # ── Separate the priority job ──────────────────────────────────
        job_current = queue[:, 0, :]      # (B, 7)
        queue_rest  = queue[:, 1:, :]     # (B, 31, 7)

        # ── Embeddings ─────────────────────────────────────────
        job_emb   = self.job_embed(job_current)          # (B, 64)
        queue_emb = self.job_embed(queue_rest)           # (B, 31, 64)

        # ── Self-Attention ─────────────────────────────────────
        self_out, _ = self.attn(queue_emb, queue_emb, queue_emb)
        queue_ctx = self.attn_norm(queue_emb + self_out)     # (B, 31, 64)

        # Cross-attention: job queries the queue context
        job_q = job_emb.unsqueeze(1)                         # (B, 1, 64)
        cross_out, _ = self.attn(job_q, queue_ctx, queue_ctx)
        job_ctx = cross_out.squeeze(1)                       # (B, 64)

        #combined = torch.cat([job_ctx, queue_ctx.mean(dim=1), rest], dim=1)

        queue_mean = queue_ctx.mean(dim=1)
        queue_max  = queue_ctx.max(dim=1).values
        combined   = torch.cat([job_ctx, queue_mean, queue_max, rest], dim=1)

        self._features = self.mlp(combined)

        logits = self.logits_layer(self._features)

        # ── Action mask ────────────────────────────────────────
        if mask is not None:
            inf_mask = torch.clamp(torch.log(mask), min=-1e9)
            logits = logits + inf_mask

        return logits, state

    @override(TorchModelV2)
    def value_function(self):
        return self.value_layer(self._features).squeeze(1)