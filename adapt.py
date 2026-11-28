"""Few-shot adaptation to unseen (shifted) physics.

Memory insertion alone does not adapt the model (eval_ra.py). Here we allow a
small, fixed budget of gradient steps on n new shifted-physics episodes and ask
which adapts best and most sample-efficiently:

    base             no adaptation
    base-FT          fine-tune the whole base world model on the n episodes
    RA[self]-FT      fine-tune the self-history head on the n episodes (no memory)
    RA[memory]-FT    fine-tune the retrieval head on the n episodes, with the n
                     episodes also inserted into memory (leave-one-out while
                     fine-tuning). Retrieval decides which of them each query uses.
    RA[memory]-FT/random   same, random stage-1 retrieval at test time

All runs use the same steps, batch size and learning rate. Test: data/shifted.npz,
rollouts from t0 in {12, 24, 36}, 20 steps, paired-bootstrap CIs vs base.

Usage:  python adapt.py [--n 10 50 300 --steps 300]   -> results/adapt.json
"""
import argparse
import copy
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from data import load
from eval_ra import bootstrap, load_ra, subset
from evaluate import load_model
from memory import Memory
from model import RAWorldModel
from setkey import load_key
from train_ra import ra_inputs, stage1_cache

T0S_TRAIN = (12, 20, 28, 36, 44)
T0S_TEST = (12, 24, 36)
H_TEST = 20


def batches(N, steps, bs, g):
    for _ in range(steps):
        yield torch.randint(0, N, (bs,), generator=g), T0S_TRAIN[torch.randint(len(T0S_TRAIN), (1,), generator=g).item()]


def fit(params, loss_fn, N, args):
    """Shared optimizer: AdamW, 10% linear warmup, cosine decay, fixed step budget."""
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    warm = max(1, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / warm)
                                              * 0.5 * (1 + math.cos(math.pi * min(i, args.steps) / args.steps)))
    g = torch.Generator().manual_seed(0)
    for b, t0 in batches(N, args.steps, args.bs, g):
        loss = loss_fn(b, t0)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()


def finetune_base(base, d, args):
    """Fine-tune only the base's dynamics predictor (encoder and decoder probe stay
    fixed, so the latent space and the state-space readout stay valid)."""
    wm = copy.deepcopy(base)
    wm.predictor.requires_grad_(True)
    S, A = torch.from_numpy(d["states"]), torch.from_numpy(d["actions"])

    def loss_fn(b, t0):
        s, a = S[b, t0:t0 + args.H + 1], A[b, t0:t0 + args.H]
        with torch.no_grad():
            tgt = wm.target_encoder(s[:, 1:])
        return F.mse_loss(wm.rollout(s[:, 0], a), tgt)
    fit(list(wm.predictor.parameters()), loss_fn, len(S), args)
    return wm.requires_grad_(False).eval()


def finetune_head(ra, variant, mem, self_mem, d, n_train, args):
    """Fine-tune the RA head on the new episodes. In `mem` they sit at ids n_train.."""
    ra = copy.deepcopy(ra)
    S, A = torch.from_numpy(d["states"]), torch.from_numpy(d["actions"])
    N = len(S)
    cache = stage1_cache(mem, S, A, T0S_TRAIN, args.m, exclude=n_train + torch.arange(N))

    def loss_fn(b, t0):
        s, a = S[b, t0:t0 + args.H + 1], A[b, t0:t0 + args.H]
        ctx, ev, evm = ra_inputs(variant, mem, cache[t0][b], self_mem, b, t0, args.k, args.n_ev)
        with torch.no_grad():
            tgt = ra.target_encoder(s[:, 1:])
        return F.mse_loss(ra.rollout(s[:, 0], a, ctx_fn=ctx, evidence=ev, ev_mask=evm), tgt)
    fit([p for p in ra.parameters() if p.requires_grad], loss_fn, N, args)
    return ra.eval()


@torch.no_grad()
def evaluate(test, methods, mem, key, args):
    """methods: name -> (kind, model). Returns per-rollout squared errors per name."""
    S, A, P = (torch.from_numpy(test[k]) for k in ("states", "actions", "params"))
    N = len(S)
    self_mem = Memory([test], key, wm=methods["base"][1])
    errs = {name: [] for name in methods}
    for t0 in T0S_TEST:
        s0, a, true = S[:, t0], A[:, t0:t0 + H_TEST], S[:, t0 + 1:t0 + H_TEST + 1]
        eps = {mode: stage1_cache(mem, S, A, [t0], args.m, mode=mode, P=P)[t0] for mode in ("dynkey", "random")}
        for name, (kind, model) in methods.items():
            if kind == "wm":
                z = model.rollout(s0, a)
            else:
                variant, mode, m_ = kind if len(kind) == 3 else (*kind, mem)
                # Stage 1 depends only on the key and the episodes, so eps is shared;
                # m_ may hold items whose residuals come from a different (fine-tuned) base.
                ctx, ev, evm = ra_inputs(variant, m_, eps[mode], self_mem, torch.arange(N), t0, args.k, args.n_ev)
                z = model.rollout(s0, a, ctx_fn=ctx, evidence=ev, ev_mask=evm)
            errs[name].append((model.decoder(z) - true) ** 2)
    return {name: torch.cat(e) for name, e in errs.items()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="checkpoints/wm_core.pt")
    ap.add_argument("--ra_suffix", default="_sk")
    ap.add_argument("--n", nargs="+", type=int, default=[10, 50, 300])
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--out", default="results/adapt.json")
    args = ap.parse_args()
    torch.manual_seed(0)

    base = load_model(args.base)
    key = load_key()
    ra_mem, ra_args = load_ra(base, f"checkpoints/ra_memory{args.ra_suffix}.pt")
    ra_self, _ = load_ra(base, f"checkpoints/ra_self{args.ra_suffix}.pt")
    args.m, args.k, args.n_ev = ra_args["m"], ra_args["k"], ra_args["n_ev"]
    train, test, pool = load("data/train.npz"), load("data/shifted.npz"), load("data/shifted_memory.npz")
    n_train = len(train["states"])

    results = {}
    for n in args.n:
        t0 = time.time()
        d = subset(pool, n)
        mem = Memory([train, d], key, wm=base)
        self_mem_d = Memory([d], key, wm=base)
        methods = {
            "base": ("wm", base),
            "base-FT": ("wm", finetune_base(base, d, args)),
            "RA[memory] zero-shot": (("memory", "dynkey"), ra_mem),
            "RA[self]-FT": (("self", "dynkey"), finetune_head(ra_self, "self", mem, self_mem_d, d, n_train, args)),
        }
        ft = finetune_head(ra_mem, "memory", mem, self_mem_d, d, n_train, args)
        methods["RA[memory]-FT"] = (("memory", "dynkey"), ft)
        methods["RA[memory]-FT/random"] = (("memory", "random"), ft)
        # Retrieval on top of the adapted base: memory residuals recomputed with base-FT.
        base_ft = methods["base-FT"][1]
        mem_ft = Memory([train, d], key, wm=base_ft)
        ra_ft = RAWorldModel(base_ft, mem_ft.item_dim)
        ra_ft.load_state_dict({k: v for k, v in ra_mem.state_dict().items() if not k.startswith("base.")}, strict=False)  # head only
        ra_ft.eval()
        methods["base-FT + RA[memory]"] = (("memory", "dynkey", mem_ft), ra_ft)
        both_ft = finetune_head(ra_ft, "memory", mem_ft, self_mem_d, d, n_train, args)
        methods["base-FT + RA[memory]-FT"] = (("memory", "dynkey", mem_ft), both_ft)
        methods["base-FT + RA[memory]-FT/random"] = (("memory", "random", mem_ft), both_ft)
        errs = evaluate(test, methods, mem, key, args)
        r = {}
        for name, e in errs.items():
            r[name] = {f"h{h}_state": e[:, h - 1].mean().item() for h in (10, 20)}
            if name != "base":
                for h in (10, 20):
                    r[name][f"h{h}_vs_base"] = bootstrap(errs["base"][:, h - 1].mean(1), e[:, h - 1].mean(1))
        results[f"n={n}"] = r
        print(f"\n== {n} new shifted episodes ({time.time() - t0:.0f}s) ==")
        print(f"{'method':24s}{'state h10':>11s}{'state h20':>11s}   {'Δh20 vs base [95% CI]':>28s}")
        for name, x in r.items():
            line = f"{name:24s}{x['h10_state'] * 1e3:11.3f}{x['h20_state'] * 1e3:11.3f}"
            if "h20_vs_base" in x:
                b = x["h20_vs_base"]
                line += f"   {b['rel']:+7.1%} [{b['ci95'][0]:+.1%}, {b['ci95'][1]:+.1%}]"
            print(line, flush=True)

    os.makedirs("results", exist_ok=True)
    json.dump(results, open(args.out, "w"), indent=2)
    print("\nsaved", args.out)
