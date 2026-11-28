"""JEPA-style latent world model.

    z_t      = Encoder(s_t)                       (online encoder)
    z*_t     = TargetEncoder(s_t)                 (EMA copy, no gradients)
    z_{t+1}' = z_t + Predictor(z_t, a_t, ctx)     (residual latent dynamics)

Training predicts the *target encoder's* latent of future states (JEPA), with
VICReg variance/covariance terms on z to prevent collapse. A small decoder
"probe" is trained on detached latents so we can report errors in state space
without letting reconstruction shape the representation.

`ctx` is the hook for retrieval: tomorrow's retrieval-augmented predictor
passes the k retrieved transitions here (shape B x k x ctx_dim). Today it is
None and the predictor is purely parametric.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from sim import STATE_DIM, ACTION_DIM


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class Predictor(nn.Module):
    def __init__(self, z_dim, a_dim, hidden, ctx_dim: int | None = None):
        super().__init__()
        self.ctx_dim = ctx_dim
        self.net = mlp(z_dim + a_dim + (z_dim if ctx_dim else 0), hidden, z_dim, n=3)
        if ctx_dim:
            # Cross-attention from the current (z, a) query to retrieved memories.
            self.q = nn.Linear(z_dim + a_dim, z_dim)
            self.kv = nn.Linear(ctx_dim, 2 * z_dim)

    def forward(self, z, a, ctx=None):
        x = torch.cat([z, a], -1)
        if self.ctx_dim:
            if ctx is None:
                read = torch.zeros_like(z)
            else:
                q = self.q(x).unsqueeze(1)                       # B,1,Z
                k, v = self.kv(ctx).chunk(2, -1)                 # B,K,Z
                w = torch.softmax((q * k).sum(-1) / k.shape[-1] ** 0.5, -1)
                read = (w.unsqueeze(-1) * v).sum(1)
            x = torch.cat([x, read], -1)
        return z + self.net(x)


class WorldModel(nn.Module):
    def __init__(self, z_dim=32, hidden=256, ema=0.99, ctx_dim: int | None = None):
        super().__init__()
        self.z_dim, self.ema = z_dim, ema
        self.encoder = mlp(STATE_DIM, hidden, z_dim)
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.predictor = Predictor(z_dim, ACTION_DIM, hidden, ctx_dim)
        self.decoder = mlp(z_dim, hidden, STATE_DIM)  # probe

    @torch.no_grad()
    def update_target(self):
        for p, tp in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            tp.mul_(self.ema).add_(p.detach(), alpha=1 - self.ema)

    def encode(self, s):
        return self.encoder(s)

    def step(self, z, a, ctx=None):
        return self.predictor(z, a, ctx)

    def rollout(self, s0, actions, ctx_fn=None):
        """Open-loop latent rollout. s0: B x 8, actions: B x H x 2.
        Returns latents B x H x Z (predictions for t=1..H).
        ctx_fn(z, a) -> ctx lets a retriever plug in at every step."""
        z = self.encode(s0)
        out = []
        for t in range(actions.shape[1]):
            a = actions[:, t]
            z = self.step(z, a, ctx_fn(z, a) if ctx_fn else None)
            out.append(z)
        return torch.stack(out, 1)

    def loss(self, states, actions, ctx_fn=None, var_w=1.0, cov_w=0.04):
        """states: B x (H+1) x 8, actions: B x H x 2."""
        z0 = self.encode(states[:, 0])
        with torch.no_grad():
            targets = self.target_encoder(states[:, 1:])
        preds = self.rollout(states[:, 0], actions, ctx_fn)
        pred_loss = F.mse_loss(preds, targets)

        # VICReg-style anti-collapse on online latents.
        zc = z0 - z0.mean(0)
        std = torch.sqrt(zc.var(0) + 1e-4)
        var_loss = F.relu(1.0 - std).mean()
        cov = (zc.T @ zc) / (zc.shape[0] - 1)
        off = cov - torch.diag(torch.diag(cov))
        cov_loss = off.pow(2).sum() / self.z_dim

        # Probe: decode detached latents (both encoded and predicted).
        probe = F.mse_loss(self.decoder(z0.detach()), states[:, 0]) + \
            F.mse_loss(self.decoder(preds.detach()), states[:, 1:])

        total = pred_loss + var_w * var_loss + cov_w * cov_loss + probe
        return total, {"pred": pred_loss.item(), "var": var_loss.item(),
                       "cov": cov_loss.item(), "probe": probe.item()}


class RAWorldModel(nn.Module):
    """Retrieval-augmented world model built on a FROZEN base model.

        c        = mean_i phi(e_i)                      evidence code (neural-process style)
        z_{t+1}' = base.step(z_t, a_t) + Corr(z_t, a_t, attn(situation items), c)

    Every memory item is [z, a, r] for a past transition, where r is the base
    model's one-step error there (r = z_next_true - base.step(z, a)).

    - Evidence set: many items sampled from the retrieved episodes (and/or the
      current episode's own history), where the object moves. Pooled once per
      rollout into a code c that says how this world deviates from what the
      base model expects.
    - Situation set: the k items nearest to the current (z, a), re-retrieved
      every step and read with multi-head attention.

    The correction's last layer is zero-initialized, so at step 0 the model
    equals the base model. Either input can be absent (None).
    """

    def __init__(self, base: WorldModel, item_dim: int, hidden=256, heads=4, ev_dim=64, sources=1, ev_enc="mean"):
        super().__init__()
        # ev_enc="attn": evidence items attend to each other (2 transformer layers) before
        # pooling, so the code can compare transitions instead of just averaging them.
        self.ev_enc = ev_enc
        # sources=2: the evidence tensor holds two equal-size blocks (long-term memory,
        # then own history), pooled by separate encoders and concatenated, so one source
        # can't dilute the other in the average.
        self.sources = sources
        self.base = base.requires_grad_(False)
        Z = base.z_dim
        self.z_dim, self.heads, self.ev_dim = Z, heads, ev_dim
        self.q = nn.Linear(Z + ACTION_DIM, Z * 2)
        self.kv = nn.Linear(item_dim, Z * 4)
        self.phi = mlp(item_dim, hidden, ev_dim)
        if sources == 2:
            self.phi2 = mlp(item_dim, hidden, ev_dim)
        if ev_enc == "attn":
            layer = nn.TransformerEncoderLayer(ev_dim, 4, 2 * ev_dim, dropout=0.0, batch_first=True)
            self.set_enc = nn.TransformerEncoder(layer, 2)
            self.pma_seed = nn.Parameter(torch.randn(1, 1, ev_dim) * 0.02)
            self.pma = nn.MultiheadAttention(ev_dim, 4, batch_first=True)
            self.pool_out = nn.Linear(2 * ev_dim, ev_dim)
        self.corr = mlp(Z + ACTION_DIM + 2 * Z + Z + ev_dim * sources, hidden, Z, n=2)
        nn.init.zeros_(self.corr[-1].weight)
        nn.init.zeros_(self.corr[-1].bias)

    @property
    def decoder(self):
        return self.base.decoder

    @property
    def target_encoder(self):
        return self.base.target_encoder

    def encode(self, s):
        return self.base.encode(s)

    def evidence_code(self, ev, ev_mask, B):
        """ev: (B, N, item_dim), ev_mask: (B, N) bool -> (B, ev_dim); zeros if no evidence."""
        if ev is None:
            return torch.zeros(B, self.ev_dim * self.sources)
        if self.sources == 2:
            (e1, e2), (m1, m2) = ev.chunk(2, 1), ev_mask.chunk(2, 1)
            return torch.cat([self._pool(self.phi, e1, m1), self._pool(self.phi2, e2, m2)], -1)
        return self._pool(self.phi, ev, ev_mask)

    def _pool(self, phi, ev, ev_mask):
        w = ev_mask.float().unsqueeze(-1)
        h = phi(ev)
        if self.ev_enc != "attn":
            return (h * w).sum(1) / w.sum(1).clamp(min=1)
        empty = ~ev_mask.any(1)
        m = ev_mask | empty[:, None]                       # avoid all-masked rows
        h = self.set_enc(h, src_key_padding_mask=~m)
        mean = (h * w).sum(1) / w.sum(1).clamp(min=1)
        att, _ = self.pma(self.pma_seed.expand(len(h), -1, -1), h, h, key_padding_mask=~m)
        out = self.pool_out(torch.cat([mean, att.squeeze(1)], -1))
        return out.masked_fill(empty[:, None], 0.0)

    def step(self, z, a, ctx, c):
        x = torch.cat([z, a], -1)
        B = z.shape[0]
        if ctx is None:
            read, mean_res = torch.zeros(B, 2 * self.z_dim), torch.zeros(B, self.z_dim)
        else:
            K, h = ctx.shape[1], self.heads
            q = self.q(x).view(B, 1, h, -1)
            k, v = self.kv(ctx).view(B, K, h, -1).chunk(2, -1)
            w = torch.softmax((q * k).sum(-1) / k.shape[-1] ** 0.5, 1)       # B, K, h
            read = (w.unsqueeze(-1) * v).sum(1).reshape(B, -1)                 # B, 2Z
            mean_res = ctx[..., -self.z_dim:].mean(1)
        return self.base.step(z, a) + self.corr(torch.cat([x, read, mean_res, c], -1))

    def rollout(self, s0, actions, ctx_fn=None, evidence=None, ev_mask=None):
        z = self.encode(s0)
        c = self.evidence_code(evidence, ev_mask, z.shape[0])
        out = []
        for t in range(actions.shape[1]):
            a = actions[:, t]
            z = self.step(z, a, ctx_fn(z, a) if ctx_fn else None, c)
            out.append(z)
        return torch.stack(out, 1)
