"""Extract one V-JEPA 2 embedding (and a cheap pixel baseline) per Physion clip.
Run this on the GPU machine. Output: a small .npz to send back.

    python extract.py --root /data/physion --out physion_feats.npz --obs_frames N

--root     folder with the unzipped Physion v1.5 readout (train) and test sets, any layout.
--obs_frames  number of frames the model may see (the benchmark's observation window).
           THIS MUST MATCH THE PHYSION PROTOCOL: models see only the start of each clip,
           and the contact label is about what happens after. Find the value in the Physion
           repo/paper and record where you found it. Using the full clip leaks the answer.

Two things you (or your Claude Code) must fill in after looking at the unzipped data,
both marked TODO below:
  1. list_clips(): find every clip, and for each one: path, scenario, split
     ("train" = readout set, "test" = test set), and its object-contact label (0/1).
  2. read_frames(): load the clip's frames as a uint8 array (T, H, W, 3).
Print a few parsed clips and check them before the full run.
"""
import argparse
import time

import numpy as np
import torch

REPO = "facebook/vjepa2-vitl-fpc64-256"   # official ViT-L checkpoint on Hugging Face


def list_clips(root):
    """TODO: return a list of dicts {"path", "scenario", "split", "label"}.
    Inspect the unzipped files first (mp4 vs hdf5, where the labels live:
    per-clip metadata, a CSV/JSON, or a field inside each hdf5)."""
    raise NotImplementedError("fill in after inspecting the data layout")


def read_frames(path):
    """TODO: return uint8 frames (T, H, W, 3). For mp4, e.g.:
        import av; c = av.open(path); return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)])
    For hdf5, read the per-frame image arrays (decode PNG/JPEG bytes if stored compressed)."""
    raise NotImplementedError


def pixel_feature(frames):
    """Cheap non-learned baseline: 4 evenly spaced observed frames, each average-pooled
    to 8x8 RGB, plus the differences between them (motion). -> 4*192 + 3*192 = 1344-d."""
    x = torch.from_numpy(frames).float().permute(0, 3, 1, 2) / 255          # T, 3, H, W
    idx = torch.linspace(0, len(x) - 1, 4).round().long()
    p = torch.nn.functional.adaptive_avg_pool2d(x[idx], 8).flatten(1)        # 4, 192
    return torch.cat([p.flatten(), (p[1:] - p[:-1]).flatten()]).numpy()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="physion_feats.npz")
    ap.add_argument("--obs_frames", type=int, required=True)
    ap.add_argument("--n_frames", type=int, default=64,
                    help="frames fed to V-JEPA 2, sampled evenly from the observed part; use 32 or 16 if out of GPU memory")
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (for a timing test)")
    args = ap.parse_args()

    from transformers import AutoModel, AutoVideoProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoVideoProcessor.from_pretrained(REPO)
    model = AutoModel.from_pretrained(REPO, torch_dtype=torch.float16 if dev == "cuda" else torch.float32).to(dev).eval()

    clips = list_clips(args.root)
    if args.limit:
        clips = clips[:args.limit]
    print(f"{len(clips)} clips; first: {clips[:3]}")
    feats, pix, meta = [], [], []
    t0 = time.time()
    for i, c in enumerate(clips):
        frames = read_frames(c["path"])
        obs = frames[:args.obs_frames]
        sel = obs[np.linspace(0, len(obs) - 1, args.n_frames).round().astype(int)]
        inputs = proc(sel, return_tensors="pt").to(dev)
        inputs = {k: (v.half() if v.is_floating_point() and dev == "cuda" else v) for k, v in inputs.items()}
        with torch.no_grad():
            h = model(**inputs).last_hidden_state                              # 1, tokens, D (encoder output)
        feats.append(h.float().mean(1).squeeze(0).cpu().numpy())             # mean-pool tokens -> one vector
        pix.append(pixel_feature(obs))
        meta.append((c["scenario"], c["split"], int(c["label"]), str(c["path"]), len(frames)))
        if i % 50 == 0:
            print(f"{i}/{len(clips)}  {(time.time() - t0) / (i + 1):.2f}s/clip", flush=True)
    sc, sp, lb, pa, nf = zip(*meta)
    np.savez_compressed(args.out, vjepa=np.stack(feats).astype(np.float16), pixel=np.stack(pix).astype(np.float16),
                        scenario=np.array(sc), split=np.array(sp), label=np.array(lb), path=np.array(pa),
                        n_frames=np.array(nf), obs_frames=args.obs_frames, model=REPO)
    print("saved", args.out)
