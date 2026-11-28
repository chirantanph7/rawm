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


import io
import json
import os
import zipfile

# Data: the official Physion v1.5 evaluation release used by neuroailab/physion_evaluator
# (https://storage.googleapis.com/physion-dataset/physion_dataset.zip, 24.7 GB). It holds the same
# stimuli as the per-scenario S3 HDF5 zips (5608 readout + 1035 test clips), as 100 fps MP4s plus
# physion_mp4s/{train,test}/all_video_labels.json = {stem: {"label": 0/1, "contact_frame_label": int}}.
# The S3 HDF5 zips are 59-307 GB *each* (~1.8 TB total) because they carry depth/flow/normals.
#
# Scenario from file name. Order matters: 'pilot_it2_rollingSliding_simple_collision_*' is roll.
SCENARIO_KEYS = [("rollingSliding", "roll"), ("collision", "collide"), ("dominoes", "dominoes"), ("drop", "drop"),
                 ("linking", "link"), ("towers", "support"), ("containment", "contain")]
# Brief's priority order, so a partial run is still made of complete scenario pairs.
PRIORITY = ["collide", "dominoes", "drop", "support", "roll", "link", "contain"]
COLLIDE_OBS_FRAMES = 16   # see obs_window()


def scenario_of(stem):
    for key, name in SCENARIO_KEYS:
        if key in stem:
            return name
    raise ValueError(f"unknown scenario for {stem}")


def obs_window(stem, obs_frames):
    """Official OCP observation window, physion_evaluator/dataloader_mp4s.py, Physion.__getitem__:
        if 'collision' in filename and 'roll' not in filename: max_frame = 15
        else: max_frame = 45
        indices = np.arange(max_frame, -1, -frame_gap // 10) ...      # frames 0..max_frame inclusive
    So the model may see frames [0, max_frame], i.e. the first 46 frames (16 for collide).
    --obs_frames sets the general window (46); collide clips get the official shorter one."""
    if "collision" in stem and "roll" not in stem:
        return min(obs_frames, COLLIDE_OBS_FRAMES)
    return obs_frames


_ZIPS = {}


def _zip(path):
    if path not in _ZIPS:
        _ZIPS[path] = zipfile.ZipFile(path)
    return _ZIPS[path]


def list_clips(root):
    """root = physion_dataset.zip itself (read in place, no unzip needed) or the folder it was
    unzipped into (containing physion_mp4s/). Paths inside a zip are written as '<zip>::<member>'."""
    if root.endswith(".zip"):
        z = _zip(root)
        names = z.namelist()
        read_json = lambda n: json.loads(z.read(n))
        mk = lambda n: f"{root}::{n}"
    else:
        base = root
        names = [os.path.relpath(os.path.join(d, f), base).replace(os.sep, "/")
                 for d, _, fs in os.walk(base) for f in fs]
        read_json = lambda n: json.load(open(os.path.join(base, n)))
        mk = lambda n: os.path.join(base, n)
    clips = []
    for split in ("test", "train"):
        lab_name = next(n for n in names if n.endswith(f"{split}/all_video_labels.json"))
        labels = read_json(lab_name)
        mp4s = sorted(n for n in names if n.endswith(".mp4") and n.split("/")[-2] == split)
        assert len(mp4s) == len(labels), (split, len(mp4s), len(labels))
        for n in mp4s:
            stem = n.split("/")[-1][:-4]
            lab = labels[stem]["label"]
            assert lab in (0.0, 1.0)
            clips.append({"path": mk(n), "scenario": scenario_of(stem), "split": split, "label": int(lab), "stem": stem})
    # scenario priority, then test before train within a scenario
    clips.sort(key=lambda c: (PRIORITY.index(c["scenario"]), c["split"] != "test", c["stem"]))
    return clips


def read_frames(path, stop=None):
    """uint8 frames (T, H, W, 3) from an MP4, decoding only the first `stop` frames when given.
    Returns (frames, total frame count of the clip)."""
    import av
    if "::" in path:
        zp, member = path.split("::", 1)
        src = io.BytesIO(_zip(zp).read(member))
    else:
        src = path
    with av.open(src) as c:
        st = c.streams.video[0]
        total = st.frames
        out = []
        for f in c.decode(video=0):
            out.append(f.to_ndarray(format="rgb24"))
            if stop and len(out) >= stop:
                break
    if not total:          # metadata missing: we must have decoded everything
        assert not stop or len(out) < stop
        total = len(out)
    return np.stack(out), total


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

    def save(dst):
        sc, sp, lb, pa, nf, ow = zip(*meta)
        np.savez_compressed(dst, vjepa=np.stack(feats).astype(np.float16), pixel=np.stack(pix).astype(np.float16),
                            scenario=np.array(sc), split=np.array(sp), label=np.array(lb), path=np.array(pa),
                            n_frames=np.array(nf), obs_frames=args.obs_frames, obs_frames_clip=np.array(ow),
                            model=REPO, vjepa_n_frames=args.n_frames)

    t0 = time.time()
    for i, c in enumerate(clips):
        ow = obs_window(c["stem"], args.obs_frames)                           # per-clip official window
        obs, total = read_frames(c["path"], stop=ow)                         # only frames [0, ow) are decoded
        assert len(obs) <= ow
        sel = obs[np.linspace(0, len(obs) - 1, args.n_frames).round().astype(int)]
        inputs = proc(sel, return_tensors="pt").to(dev)
        inputs = {k: (v.half() if v.is_floating_point() and dev == "cuda" else v) for k, v in inputs.items()}
        with torch.no_grad():
            # skip_predictor: the predictor head isn't used; last_hidden_state is the encoder output either way
            h = model(**inputs, skip_predictor=True).last_hidden_state         # 1, tokens, D (encoder output)
        feats.append(h.float().mean(1).squeeze(0).cpu().numpy())             # mean-pool tokens -> one vector
        pix.append(pixel_feature(obs))
        meta.append((c["scenario"], c["split"], int(c["label"]), str(c["path"]), total, len(obs)))
        if i % 50 == 0:
            print(f"{i}/{len(clips)}  {(time.time() - t0) / (i + 1):.2f}s/clip  [{c['scenario']} {c['split']}]", flush=True)
        if i and i % 500 == 0:
            save(args.out.replace(".npz", "_partial.npz"))                   # checkpoint in case of a crash
    save(args.out)
    print(f"saved {args.out}  ({len(meta)} clips, {time.time() - t0:.0f}s total)")
