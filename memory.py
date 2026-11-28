"""Two-stage episodic memory for the retrieval-augmented world model.

Stage 1, "which past experiences behaved like this one?"
    Query: dynamics key of the current episode's recent history.
    Documents: past episodes, each represented by the keys of all its history
    windows. Episode score = max similarity over its windows (MaxSim, as in
    ColBERT late interaction).

Stage 2, "what happened in a similar situation there?"
    Candidates: every transition of the top-m episodes.
    Query: the current latent state and action (z, a).
    Returns the k nearest transitions, each as [z_t, a_t, r_t], where r_t is
    the base model's one-step error on that transition. The RA model reads these
    with cross-attention to correct the base prediction.

Retrieval modes, used as ablations:
    "dynkey"  learned contrastive dynamics key (our method)
    "raw"     standardized hand-crafted window features, cosine similarity
    "random"  random episodes
    "oracle"  nearest episodes by the TRUE hidden physics params (upper bound)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from dynkey import DynKey, HIST, MOVING, step_features, informative

# Width of the normal-physics range per param, so distances are comparable.
PARAM_SCALE = torch.tensor([1.5, 2.0, 0.6])


def param_dist(p, q):
    """Normalized L2 distance between physics params. p: (..., 3), q: (..., 3)."""
    return ((p - q) / PARAM_SCALE).norm(dim=-1)


def all_windows(S, A):
    """Every history window per episode. S: (E,T+1,8), A: (E,T,2)
    -> states (E,R,HIST+1,8), actions (E,R,HIST,2), with R = T-HIST+1 end times HIST..T."""
    T = A.shape[1]
    ends = torch.arange(HIST, T + 1)
    ar = torch.arange(HIST + 1)
    return S[:, ends[:, None] - HIST + ar], A[:, ends[:, None] - HIST + ar[:-1]]


class RawKey:
    """Baseline key: standardized flattened window features (no learning)."""

    def __init__(self, S, A):
        f = step_features(*all_windows(S, A)).flatten(-2)
        self.mu, self.sd = f.mean((0, 1)), f.std((0, 1)) + 1e-6

    def __call__(self, S, A):
        return F.normalize((step_features(S, A).flatten(-2) - self.mu) / self.sd, dim=-1)


class Memory:
    def __init__(self, datasets, key_fn, wm=None, action_scale=1.0):
        self.S = torch.cat([torch.from_numpy(d["states"]) for d in datasets])
        self.A = torch.cat([torch.from_numpy(d["actions"]) for d in datasets])
        self.P = torch.cat([torch.from_numpy(d["params"]) for d in datasets])
        self.E, self.T = self.A.shape[:2]
        self.key_fn = key_fn
        with torch.no_grad():
            Sw, Aw = all_windows(self.S, self.A)
            K = key_fn(Sw, Aw)                                       # E, R, Dk
            mask = informative(Sw)                                   # only informative windows are indexed
            self.K = K[mask]                                         # M, Dk  (the flat vector index)
            self.K_ep = torch.arange(self.E)[:, None].expand_as(mask)[mask]  # M: owning episode
            # Set-level key (setkey.py): one pooled dense vector per episode.
            self.doc_emb = key_fn.pool(K, mask) if hasattr(key_fn, "pool") else None
            if wm is not None:
                Z = wm.encode(self.S)                                # E, T+1, Z
                # Residual: how far the base model's one-step prediction was off here.
                R = Z[:, 1:] - wm.step(Z[:, :-1], self.A)
                self.items = torch.cat([Z[:, :-1], self.A, R], -1)   # E, T, 2Z+2
                self.item_keys = torch.cat([Z[:, :-1], self.A * action_scale], -1)    # E, T, Z+2
        self.action_scale = action_scale
        self.moving = self.S[:, :-1, 6:8].norm(dim=-1) > MOVING     # E, T: transitions carrying physics evidence

    @property
    def item_dim(self):
        return self.items.shape[-1]

    @torch.no_grad()
    def query_key(self, S_hist, A_hist):
        """Multi-vector query from an episode's history so far.
        S_hist: (B, t+1, 8), A_hist: (B, t, 2) -> keys (B, W, Dk), mask (B, W)
        with one key per window ending at HIST..t; mask marks informative ones."""
        Sw, Aw = all_windows(S_hist, A_hist)
        return self.key_fn(Sw, Aw), informative(Sw)

    @torch.no_grad()
    def search_episodes(self, q, m, mode="dynkey", exclude=None, q_params=None, chunk=8):
        """Stage 1. q = (keys (B, W, Dk), mask (B, W)) from query_key.

        Late-interaction scoring (ColBERT-style): for each informative query
        window take its best-matching window in the episode, then average.
        Returns (episode ids (B, m), scores (B, E))."""
        keys, qmask = q
        B = keys.shape[0]
        if mode == "random":
            scores = torch.rand(B, self.E)
        elif mode == "oracle":
            scores = -param_dist(q_params[:, None], self.P[None])
        elif self.doc_emb is not None:
            scores = self.key_fn.pool(keys, qmask) @ self.doc_emb.T
            scores[qmask.sum(1) == 0] = 0.0
            scores += 1e-6 * torch.rand_like(scores)
        else:
            scores = torch.empty(B, self.E)
            idx = self.K_ep[None, None]
            for i in range(0, B, chunk):
                sims = torch.einsum("bwd,md->bwm", keys[i:i + chunk], self.K)
                per_ep = torch.full(sims.shape[:2] + (self.E,), -2.0)
                per_ep.scatter_reduce_(2, idx.expand_as(sims), sims, "amax")   # MaxSim per episode
                w = qmask[i:i + chunk].float()
                scores[i:i + chunk] = (per_ep * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1)
            # No informative history => no evidence: break ties randomly.
            scores += 1e-6 * torch.rand_like(scores)
        if exclude is not None:
            scores[torch.arange(B), exclude] = -float("inf")
        return scores.topk(m, dim=1).indices, scores

    @torch.no_grad()
    def sample_evidence(self, episodes, n, t_max=None):
        """Evidence set: n items sampled (with replacement) from the moving-object
        transitions of the given episodes (B, m). With t_max, only transitions
        before t_max are used (for an episode's own history).
        Returns items (B, n, item_dim), mask (B, n) (False if no such transition)."""
        B, m = episodes.shape
        mask = self.moving[episodes]                                       # B, m, T
        if t_max is not None:
            mask = mask & (torch.arange(self.T) < t_max)
        w = mask.reshape(B, -1).float()
        valid = w.sum(1) > 0
        idx = torch.multinomial(w + (~valid)[:, None].float(), n, replacement=True)
        cand = self.items[episodes].reshape(B, m * self.T, -1)
        ev = torch.gather(cand, 1, idx[..., None].expand(-1, -1, cand.shape[-1]))
        return ev, valid[:, None].expand(-1, n)

    def ctx_fn(self, episodes, k, stage2=True):
        """Stage-2 retriever bound to each query's stage-1 episodes (B, m).
        Returns f(z, a) -> (B, k, item_dim) for WorldModel.rollout(ctx_fn=...)."""
        B, m = episodes.shape
        cand = self.items[episodes].reshape(B, m * self.T, -1)
        ckeys = self.item_keys[episodes].reshape(B, m * self.T, -1)

        def f(z, a):
            if stage2:
                q = torch.cat([z, a * self.action_scale], -1).detach()
                idx = torch.cdist(q[:, None], ckeys).squeeze(1).topk(k, largest=False).indices
            else:
                idx = torch.randint(0, m * self.T, (B, k))
            return torch.gather(cand, 1, idx[..., None].expand(-1, -1, cand.shape[-1]))
        return f


def load_dynkey(path="checkpoints/dynkey.pt"):
    dk = DynKey()
    dk.load_state_dict(torch.load(path))
    return dk.eval()
