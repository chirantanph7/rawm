import torch
from ens_stats import per_rollout, paired
c = torch.load("checkpoints/ens_preds.pt"); true, eb = c["true"], per_rollout(c["base"], c["true"])
h = torch.load("checkpoints/head_preds.pt")
e = lambda p: per_rollout(p, true)
for tag in ("A10k", "C2k3x", "B10k3x"):
    for mem in ("train", "10k"):
        for mode in ("dynkey", "oracle"):
            o = torch.stack([e(h[("orig", s, "train", mode)]) for s in (0, 2)]).mean(0)
            n = torch.stack([e(h[(tag, s, mem, mode)]) for s in (0, 2)]).mean(0)
            r, b = paired(o, n), paired(eb, n)
            print(f"{tag:7s} mem={mem:5s} {mode:6s}  vs base {b['rel']:+6.1%}   vs orig(train mem) {r['rel']:+6.1%} [{r['ci95'][0]:+.1%},{r['ci95'][1]:+.1%}] P(no gain)={r['p_not_better']:.3f}")
