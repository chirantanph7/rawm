# Physion × V-JEPA 2 extraction: run note

**Files:** `physion_feats.npz` (6643 clips, 27.8 MB), `extract_log.txt` (console log), `physion_results.json`
(our `analyze.py` sanity run, unchanged script), `extract.py` (with the TODOs filled; diff summary below).

## Run
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), PyTorch 2.11.0+cu128, Transformers 5.24.1, Windows 11.
- Model: `facebook/vjepa2-vitl-fpc64-256`, fp16, frozen. `--n_frames 64` for every clip (peak GPU mem ~0.9 GB).
- 1.14 s/clip, **7574 s total** (27 Nov 23:48 → 28 Nov 01:54 IST).
- **Nothing skipped or capped:** all 7 scenarios, 5608 readout ("train") + 1035 test clips.

## Data source (differs from the brief: please read)
The per-scenario S3 zips in the brief are HDF5 with depth/flow/normals and are **59–307 GB each (~1.8 TB total)**;
this machine had 67 GB free and ~11 MB/s. I used instead the **official Physion v1.5 evaluation release** that the
official evaluator reads: `https://storage.googleapis.com/physion-dataset/physion_dataset.zip` (24.7 GB, linked from
`neuroailab/physion_evaluator`, `physion_evaluator/download_dataset.py`). It contains `physion_mp4s/{train,test}/*.mp4`
(100 fps) plus labels. Checks that it is the same stimulus set:
- per-scenario clip counts equal the S3 zips' HDF5 counts exactly (e.g. collide 105 test / 800 readout, dominoes 159/800,
  support 147/800, roll 157/804, link 157/804 …; checked by reading each S3 zip's central directory);
- two clips fetched from both sources have identical frame counts (103 and 251) and matching labels (below).

## Observation window: where it came from
`neuroailab/physion_evaluator`, file `physion_evaluator/dataloader_mp4s.py`, class `Physion`, `__getitem__`, OCP branch
(~lines 175–182 at the time of reading):
```python
if 'collision' in filename and 'roll' not in filename:
    max_frame = 15
else:
    max_frame = 45
indices = np.arange(max_frame, -1, -self.frame_gap // 10).clip(0, num_frames - 1)[::-1]
```
So the official model input is drawn from frames **0..45 inclusive** (0..15 for collide). The CWM paper (arXiv 2312.06721)
says image models get "4 frames that are 150 ms apart", i.e. frames 0,15,30,45 at 100 fps.
- I ran `--obs_frames 46` (= frames 0..45). Collide clips (`collision` in the name, not `roll`) get the official
  **16** (frames 0..15). The per-clip window is saved as an extra key `obs_frames_clip`. The scalar `obs_frames` stays 46.
- Only frames inside the window are decoded at all (`read_frames(..., stop=window)`), so nothing past it can leak.
- With `n_frames=64` > window, frames are repeated by the even sampling. Same `n_frames` for every clip as requested.
- Caveat (it comes from the official protocol): some positive clips already touch inside the window. Using the
  official `contact_frame_label` (coarse, multiples of 15), positives with contact ≤ window are, readout/test: collide 55/6,
  drop 147/30, link 105/24, roll ~64/14, contain 49/8, dominoes 0/0, support 0/0.

## Contact labels: where and how parsed
`physion_mp4s/{train,test}/all_video_labels.json` inside the zip: `{stem: {"label": 0.0|1.0, "contact_frame_label": int}}`.
This is the file the official evaluator uses (`ret['label'] = labels['label']`). Parsed as `int(label)`; asserted that every
mp4 has exactly one entry and every label is 0 or 1. Cross-check against the HDF5 ground truth
(`frames/XXXX/labels/target_contacting_zone`, label = any frame true, as in `neuroailab/physics-models`
`physion/data/pydata.py`): readout `pilot_it2_collision_assorted_targets_tdw_1_dis_1_occ_0019` HDF5 contact from frame 25 → JSON 1;
test `pilot_it2_collision_non-sphere_box_0038` never in contact → JSON 0.

Scenario from file name: rollingSliding→roll (checked first, because 181 roll clips are named
`…rollingSliding_simple_collision…`), collision→collide, dominoes, drop, linking→link, towers→support, containment→contain.

| scenario | readout n (pos rate) | test n (pos rate) | window |
|---|---|---|---|
| collide | 800 (0.50) | 105 (0.50) | 16 |
| contain | 800 (0.50) | 153 (0.49) | 46 |
| dominoes | 800 (0.50) | 159 (0.50) | 46 |
| drop | 800 (0.50) | 157 (0.51) | 46 |
| link | 804 (0.50) | 157 (0.52) | 46 |
| roll | 804 (0.50) | 157 (0.52) | 46 |
| support | 800 (0.53) | 147 (0.49) | 46 |

## Changes to extract.py (beyond the two TODOs)
- per-clip window (above) + extra npz keys `obs_frames_clip`, `vjepa_n_frames`;
- `read_frames` reads MP4s directly from inside the zip and decodes only the window; `n_frames` meta = full clip length
  from the stream header;
- `model(..., skip_predictor=True)`: the predictor head isn't used; `last_hidden_state` is still the encoder output.
  Pooling (mean over tokens), `pixel_feature`, and `analyze.py` are unchanged;
- clips processed in the brief's priority order (test before readout) with a checkpoint every 500 clips.

## Sanity check (`python analyze.py physion_feats.npz`)
Majority class 0.505. V-JEPA: probe 0.689 [0.660, 0.717], kNN k=10 0.722 [0.695, 0.749]; pixel: probe 0.615, kNN k=10 0.675.
All clearly above majority. E2 mean (V-JEPA): probe w/o G 0.614, kNN w/o G 0.543, kNN + G inserted 0.721, probe retrained 0.693.
Full numbers are in `physion_results.json`.
