"""Dataset helpers shared by training, evaluation and retrieval."""
import numpy as np
import torch


def load(path):
    d = np.load(path)
    return {k: d[k] for k in ("states", "actions", "params")}


def windows(d, H):
    """Slice episodes into overlapping windows of H actions.
    Returns states (M, H+1, 8), actions (M, H, 2), params (M, 3)."""
    S, A, P = d["states"], d["actions"], d["params"]
    N, T = A.shape[:2]
    idx = np.arange(T - H + 1)
    s = np.stack([S[:, i:i + H + 1] for i in idx], 1).reshape(-1, H + 1, S.shape[-1])
    a = np.stack([A[:, i:i + H] for i in idx], 1).reshape(-1, H, A.shape[-1])
    p = np.repeat(P, len(idx), 0)
    return torch.from_numpy(s), torch.from_numpy(a), torch.from_numpy(p)


def transitions(d):
    """Flatten to single-step transitions (s, a, s', params, episode_id, t)
    — the unit that goes into the retrieval index."""
    S, A, P = d["states"], d["actions"], d["params"]
    N, T = A.shape[:2]
    return {
        "s": S[:, :-1].reshape(-1, S.shape[-1]),
        "a": A.reshape(-1, A.shape[-1]),
        "s_next": S[:, 1:].reshape(-1, S.shape[-1]),
        "params": np.repeat(P, T, 0),
        "episode": np.repeat(np.arange(N), T),
        "t": np.tile(np.arange(T), N),
    }
