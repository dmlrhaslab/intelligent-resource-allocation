import torch
import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.annotations import override
import gymnasium as gym   

class SetTransformerScheduler(TorchModelV2, nn.Module):
    """
    Set Transformer for Eagle HPC Scheduler.
    """

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)

        # ── Static dimensions ──
        self.waiting_job_feats = 7
        self.running_job_feats = 8
        self.waiting_jobs = 32
        self.running_jobs = 16

        self.waiting_dim = self.waiting_jobs * self.waiting_job_feats        # 7 * 32 = 224
        self.running_dim = self.running_jobs * self.running_job_feats        # 8 * 16 = 128

        # ── Dynamic observation dimension extraction ──
        # Eagle historical obs_dim values for reference:
        # - No co-allocation, 4 actions: 369
        # - No co-allocation, 5 actions: 388
        # - Co-allocation, 7 actions: 383
        # - Co-allocation, 9 actions (current): 408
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

        #Final MLP  
        rest_dim = self.total_obs_dim - self.waiting_dim - self.running_dim

        assert rest_dim > 0, (
            f"rest_dim={rest_dim}. "
            f"obs_dim={self.total_obs_dim}, "
            f"waiting_dim={self.waiting_dim}, "
            f"running_dim={self.running_dim}"
        )

        mlp_input_dim = embed_dim * 6 + rest_dim 

        print(f"[SetTransformer Eagle] obs_dim={self.total_obs_dim} | "
            f"waiting_dim={self.waiting_dim} | running_dim={self.running_dim} | rest_dim={rest_dim} | "
            f"mlp_input={mlp_input_dim} | outputs={num_outputs}")

        self.mlp = nn.Sequential(
            nn.Linear(mlp_input_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
        )

        self.logits_layer = nn.Linear(256, num_outputs)
        self.value_layer  = nn.Linear(256, 1)

        self._features = None

        assert self.total_obs_dim >= (
            self.waiting_dim + self.running_dim
        ), (
            f"obs_dim={self.total_obs_dim} "
            f"too small for waiting={self.waiting_dim} "
            f"and running={self.running_dim}"
        )

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):

        if isinstance(input_dict["obs"], dict):
            obs = input_dict["obs"]["obs"].float()      # (B, total_obs_dim)
        else:
            obs = input_dict["obs"].float()             # fallback if obs is not a dict

        mask = input_dict["obs"]["action_mask"].float() if isinstance(input_dict["obs"], dict) else input_dict.get("action_mask", None)

        # ── Split queue / rest ────────────────────────────────
        waiting = obs[:, :self.waiting_dim].reshape(-1, self.waiting_jobs, self.waiting_job_feats)   # (B, 32, 7)
        running = obs[:, self.waiting_dim:self.waiting_dim + self.running_dim].reshape(-1, self.running_jobs, self.running_job_feats)  # (B, 16, 8)
        rest  = obs[:, self.waiting_dim + self.running_dim:]                                            # (B, rest_dim)

        # ── Separate the priority job ──────────────────────────────────
        job_current = waiting[:, 0, :]      # (B, 7)
        waiting_rest  = waiting[:, 1:, :]     # (B, 31, 7)

        # ── Embeddings ─────────────────────────────────────────
        job_emb   = self.waiting_embed(job_current)          # (B, 64)
        waiting_emb = self.waiting_embed(waiting_rest)       # (B, 31, 64)
        running_emb = self.running_embed(running)            # (B, 16, 64)

        # ── Self-Attention ─────────────────────────────────────
        # waiting 
        waiting_out, _ = self.attn(waiting_emb, waiting_emb, waiting_emb)
        waiting_ctx = self.attn_norm(waiting_emb + waiting_out)     # (B, 31, 64)

        # running
        running_out, _ = self.attn(running_emb, running_emb, running_emb)
        running_ctx = self.attn_norm(running_emb + running_out)     # (B, 16, 64)

        # Cross-attention: job queries the queue context
        # waiting
        job_q = job_emb.unsqueeze(1)                         # (B, 1, 64)
        waiting_cross, _ = self.attn(job_q, waiting_ctx, waiting_ctx)
        waiting_job_ctx = waiting_cross.squeeze(1)                       # (B, 64)

        # running
        running_cross, _ = self.attn(job_q, running_ctx, running_ctx)
        running_job_ctx = running_cross.squeeze(1)                # (B, 64)

        # waiting mean and max
        waiting_mean = waiting_ctx.mean(dim=1)
        waiting_max  = waiting_ctx.max(dim=1).values

        # running mean and max
        running_mean = running_ctx.mean(dim=1)
        running_max  = running_ctx.max(dim=1).values

        combined   = torch.cat([waiting_job_ctx, running_job_ctx, waiting_mean, waiting_max, running_mean, running_max, rest], dim=1)

        self._features = self.mlp(combined)

        logits = self.logits_layer(self._features)

        if mask is not None:
            inf_mask = torch.clamp(torch.log(mask), min=-1e9)
            logits = logits + inf_mask

        return logits, state

    @override(TorchModelV2)
    def value_function(self):
        return self.value_layer(self._features).squeeze(1)