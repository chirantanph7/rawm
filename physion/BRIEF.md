# GPU job: V-JEPA 2 features for Physion

**For:** whoever runs this, and their Claude Code. Read the whole brief first.
**Deadline:** the results are needed back by the morning of 29 Nov. If any step looks like it won't
finish in time, send back whatever is done (even one scenario helps) plus a note.

## What this is for

Our course project (information retrieval) is about *retrieval-augmented world models*: predicting
physics better by retrieving similar past experiences. We built it on a small 2-D simulator. This job
tests the same idea on **real rendered physics video**. It uses the Physion benchmark and Meta's pretrained video
world model **V-JEPA 2** (frozen, no training).

**Your machine does one thing:** turn every Physion clip into one embedding vector, and send back a single
small `.npz` file. All experiments (retrieval, probes, statistics) run on our side with `analyze.py`.

## What to send back

1. `physion_feats.npz` (written by `extract.py`)
2. the console log of the extraction run
3. a short note with:
   - where the observation window (`--obs_frames`) came from (file / page / line)
   - where the contact labels came from, and how you parsed them
   - any clips or scenarios you skipped or capped, and why
   - GPU model, `--n_frames` used, seconds per clip, total time

## Steps

### 1. Environment
Python 3.10+, PyTorch with CUDA, then:
```bash
pip install -U transformers av h5py numpy
```
The V-JEPA 2 model card says to use a recent Transformers. If `AutoModel.from_pretrained("facebook/vjepa2-vitl-fpc64-256")`
fails, install Transformers from GitHub (`pip install git+https://github.com/huggingface/transformers`).
Model: https://huggingface.co/facebook/vjepa2-vitl-fpc64-256 ·
Docs: https://huggingface.co/docs/transformers/model_doc/vjepa2

### 2. Download Physion v1.5 (check sizes first)
Official page: https://physion-benchmark.github.io/physion_v15. Code and protocol:
https://github.com/cogtoolslab/physics-benchmarking-neurips2021

Each scenario has a **readout set** ("train": used as our memory and for probe training) and a **test set**.
Scenarios: dominoes, roll, collide, drop, link, support, contain.
```
readout: https://physion-model-readout-set-test.s3.us-east-2.amazonaws.com/<scenario>.zip
test:    https://physion-model-test-set-test.s3.us-east-2.amazonaws.com/<scenario>.zip
```
Check each zip's size before downloading:
```bash
curl -sI https://physion-model-test-set-test.s3.us-east-2.amazonaws.com/collide.zip | grep -i content-length
```
**Priority if disk or time is short:** all **test** zips first, then readout zips in this order:
collide, dominoes, drop, support, roll, link, contain. Minimum useful result: 3 scenarios with both sets.

### 3. Inspect the data, then fill in the two TODOs in `extract.py`
- `list_clips(root)`: one entry per clip with `path`, `scenario`, `split` ("train" for readout, "test"),
  `label` (1 if the two cued objects come into contact, else 0). Find where the labels are stored:
  per-clip metadata, a CSV/JSON, or inside each file. Check against the official repo's readout/eval code.
- `read_frames(path)`: return the clip's RGB frames as `uint8 (T, H, W, 3)`.
- **Observation window (critical):** in Physion, models only see the *start* of each clip, and the label is about
  what happens later. Find the official cutoff in the repo or paper, and pass it as `--obs_frames`
  (in frames, at the data's frame rate). **Never use the whole clip**: that leaks the answer and makes the
  experiment worthless. Record the source in your note.
- Print about 5 parsed clips. Check the label balance per scenario (roughly 50/50 is typical, but don't force it).

### 4. Timing test, then the full run
```bash
python extract.py --root /path/to/physion --obs_frames <N> --limit 20 --out timing_test.npz
python extract.py --root /path/to/physion --obs_frames <N> --out physion_feats.npz 2>&1 | tee extract_log.txt
```
- Out of GPU memory: add `--n_frames 32` (or 16). Keep the same value for every clip.
- Too slow (more than about 8 h projected): cap readout clips per scenario (e.g. 300) inside `list_clips`,
  keep **all** test clips, and say so in the note.
- The output file is small (about 2–3 KB per clip).

### 5. Optional: sanity check
```bash
python analyze.py physion_feats.npz
```
It's CPU-only and takes seconds. If V-JEPA kNN or probe accuracy isn't clearly above the "majority class" line,
the observation window or the label parsing is probably wrong. Please double-check them before sending.

## Please don't
- train or fine-tune anything (frozen features only)
- feed full clips past the observation window
- change `analyze.py`, `pixel_feature`, or how embeddings are pooled (mean over tokens), so results stay comparable

## What the experiments will be (our side, for context)
- **E1:** for each test clip, retrieve the most similar readout clips and predict contact by their labels' weighted vote.
  This is compared with a trained linear probe (the standard Physion readout), a non-learned pixel feature, and
  random retrieval. IR metrics: P@10, MRR.
- **E2:** a scenario the system has never seen. We compare a probe trained without it, retrieval without it, and
  retrieval after simply *inserting* its readout clips into memory (no training), with a retrained probe as the reference.
