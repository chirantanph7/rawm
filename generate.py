"""Generate datasets into data/*.npz.

Each file holds:
    states  float32 (N, T+1, 8)
    actions float32 (N, T, 2)
    params  float32 (N, 3)   # hidden physics: obj_mass, obj_friction, elasticity
    split   str              # "normal" or "shifted"

Usage:  python generate.py [--train 2000 --test 300 --shifted 300 --T 60]
"""
import argparse
import os
import time

import numpy as np

from sim import Physics, rollout_episode, PARAM_NAMES


def make(n: int, split: str, T: int, seed: int, path: str):
    rng = np.random.default_rng(seed)
    S, A, P = [], [], []
    for _ in range(n):
        phys = Physics.sample(rng, split)
        s, a = rollout_episode(phys, rng, T)
        S.append(s); A.append(a); P.append(phys.as_array())
    np.savez_compressed(path, states=np.stack(S), actions=np.stack(A), params=np.stack(P),
                        split=split, param_names=np.array(PARAM_NAMES))
    print(f"{path}: {n} episodes x {T} steps")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--shifted", type=int, default=300)
    ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    make(args.train, "normal", args.T, 0, f"{args.out}/train.npz")
    make(args.test, "normal", args.T, 1, f"{args.out}/test.npz")
    make(args.shifted, "shifted", args.T, 2, f"{args.out}/shifted.npz")
    # Separate shifted-physics pool used only to *populate the memory* in the
    # adaptation experiment (never evaluated on, never trained on).
    make(args.shifted, "shifted", args.T, 3, f"{args.out}/shifted_memory.npz")
    make(args.train, "core", args.T, 4, f"{args.out}/train_core.npz")
    print(f"done in {time.time() - t0:.1f}s")
