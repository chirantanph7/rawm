# RAWM: Retrieval-Augmented World Models (CS F469 project)

**Live demo:** [RAWM Rollout Explorer](https://claude.ai/artifact/VigcdUth9HtecJ4FbwZpgk): step through real test rollouts (true path vs base model vs retrieval) on normal and unseen physics. Source in `demo/` (`python demo/export_demo.py` regenerates `demo/rollouts.json`). **Paper:** `paper/main.pdf`. **Poster:** `paper/poster_preview.png`.

A world model predicts how a scene will move. Ours first **retrieves past
experiences whose dynamics resemble the current episode** from an episodic
memory, then uses them to correct its prediction, the way RAG does for text.
The main question: can adding new experiences to the memory, with no
retraining, adapt the model to physics it was never trained on?

## Setup

```bash
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python torch numpy pymunk matplotlib
```

## Pipeline (all CPU)

```bash
python generate.py                     # ~10 s  -> data/*.npz
python train.py                        # base model on full normal range -> checkpoints/wm_base.pt
python train.py --data data/train_core.npz --out checkpoints/wm_core.pt   # base on core range
python -c "from generate import make; make(8000,'normal',60,5,'data/key_unlabeled.npz')"  # unlabeled key data
python dynkey.py                       # ~30 s  window-level key (baseline) -> checkpoints/dynkey.pt
python setkey.py                       # ~7 min set-level key (ours) -> checkpoints/setkey.pt
python ir_eval.py                      # stage-1 retrieval IR metrics -> results/ir_eval.json
python train_ra.py --variant self --out checkpoints/ra_self_sk.pt
for v in memory both; do python train_ra.py --variant $v --key setkey --out checkpoints/ra_${v}_sk.pt; done
python eval_ra.py --key setkey --ckpt_suffix _sk --out results/ra_eval_setkey.json   # main table
python eval_ra.py --key dynkey --out results/ra_eval_dynkey.json                     # old window key
python adapt.py                        # ~4 min few-shot adaptation -> results/adapt.json
python -c "from generate import make; make(2000,'normal',60,7,'data/test_big.npz'); make(300,'normal',60,6,'data/val.npz')"
for s in 1 2 3 4; do python setkey.py --seed $s --out checkpoints/setkey_s$s.pt; done
python train_ra.py --variant memory --epochs 30 --H 20 --out checkpoints/ra_memory_long.pt   # + one per key seed (--key_path)
python train_ra.py --variant self --epochs 30 --H 20 --seed 0 --out checkpoints/ra_self_long_s0.pt  # seeds 0-2
python long_eval.py                    # 2k-head rows (final_eval.py = default-head rows)
# ★★ final: heads on 10k episodes, then unseen physics + key adaptation + forgetting
python train_ra.py --variant memory --epochs 30 --H 20 --data data/train.npz data/key_unlabeled.npz --out checkpoints/ra_memory_10k_s0.pt
python train_ra.py --variant self   --epochs 30 --H 20 --data data/train.npz data/key_unlabeled.npz --out checkpoints/ra_self_10k_s0.pt
python -c "from generate import make; make(2000,'shifted',60,8,'data/shifted_big.npz')"
python setkey.py --init checkpoints/setkey.pt --lr 3e-4 --epochs 15 --data data/train.npz data/shifted_memory.npz --out checkpoints/setkey_adapt300.pt
python data10k_eval.py; python shift10k_eval.py; python adaptkey_eval.py; python adaptn_eval.py; python forget_eval.py
python evaluate.py; python plot_rollout.py --split shifted    # base-model sanity checks
```

Each base-model run takes 5–13 min depending on CPU load.

## Files

| File | What it does |
|---|---|
| `sim.py` | pymunk top-down push environment, randomized hidden physics, scripted pushing policy |
| `generate.py` | dataset splits: train, test, shifted, shifted_memory, train_core |
| `data.py` | loading and training windows |
| `model.py` | `WorldModel` (JEPA: encoder, EMA target, predictor, decoder probe) and `RAWorldModel` (frozen base + retrieval correction head) |
| `train.py` / `evaluate.py` / `plot_rollout.py` | base model training, evaluation, figures |
| `dynkey.py` | window-level contrastive dynamics key (baseline encoder; also defines the features) |
| `setkey.py` | **set-level** contrastive key: pools all history windows into one vector per query/episode (ours) |
| `memory.py` | two-stage episodic memory: MaxSim episode search, then situation kNN |
| `ir_eval.py` | nDCG@10 / P@10 / MRR of stage-1 retrieval, with hidden physics as relevance |
| `train_ra.py` / `eval_ra.py` | retrieval head training (`--variant self|memory|both`); main experiment, ablations, bootstrap CIs |
| `utilkey.py` | utility-supervised (REPLUG-style) key fine-tuning from measured per-episode usefulness |
| `seeds_eval.py` | head-seed variance per key |
| `rerank_eval.py` | model-based reranking by history replay |
| `datastore_eval.py` / `trainmode_eval.py` | memory-size scaling; heads trained with oracle/mixed retrieval |
| `physion/` (`physion_job.zip`) | real-video experiment: `BRIEF.md` for the GPU machine, `extract.py` (V-JEPA 2 features), `analyze.py` (retrieval vs probe, memory insertion) |
| `data10k_eval.py` / `shift10k_eval.py` | ★★ heads trained on 10k episodes; unseen physics with them |
| `replay_eval.py` / `headreplay_eval.py` | fine-tuning with replay; RA head fine-tuning with replay (best adaptation/forgetting balance) |
| `adaptkey_eval.py` / `adaptn_eval.py` / `forget_eval.py` | key adaptation on inserted episodes; sample efficiency vs fine-tuning; forgetting |
| `long_eval.py` / `reeval_big.py` | final heads over 5 key seeds; re-scoring all variants on the big test |
| `final_eval.py` / `select_eval.py` | **final main table** on 2000 test episodes; key-seed selection on a validation split |
| `heads_eval.py` | RA head design ablation on the normal test |
| `adapt.py` | few-shot adaptation to shifted physics: base fine-tuning vs fine-tuning the RA heads |

## Method

1. **Base world model (JEPA).** Encoder → 32-d latent. A predictor rolls the latent forward
   given actions and is trained to match an EMA target encoder, with VICReg anti-collapse.
   A detached decoder "probe" reports errors in state space.
2. **Retrieval key (`dynkey.py`).** An MLP maps an 8-step history window to a unit vector.
   It's trained with InfoNCE, using two windows from the *same episode* as positives,
   so it needs **no physics labels**. Features are translation-invariant (velocities,
   speed-decay ratio, relative offsets) to block a position-matching shortcut.
   Only *informative* windows (object moving) are indexed or used as queries.
3. **Stage 1, episode retrieval.** *Set-level key (`setkey.py`, final method):* a per-window MLP,
   masked mean over all informative windows, then an MLP head gives **one dense vector** for the
   query history and one per stored episode. It's trained contrastively on the real stage-1 task:
   view A = 1–12 windows from the early part of an episode (a "query"), view B = all windows from
   the rest (a "document"); the views share no transitions. Also D4 rotation/reflection augmentation
   and 8000 extra **unlabeled** episodes. *Baseline:* the window key from step 2 with ColBERT-style
   MaxSim (best-matching window per query window, averaged). MaxSim beat centroid and mean-sim pooling
   of the window key, so pooling only helps when the pooling is *learned*.
4. **Stage 2, situation retrieval.** Within the top-m=16 episodes, take the k=16 transitions
   nearest to the current (latent, action).
5. **Correction.** Each memory item is `[z, a, r]`, with `r` the base model's one-step error on
   that past transition. The RA model is `frozen base + correction head`. The head reads
   (a) an *evidence code*: an MLP over many moving-object items from the retrieved episodes
   and/or the episode's own history, averaged (neural-process style), and (b) attention over
   the situation kNN items. It's zero-initialized, so it starts identical to the base model.
6. **Training trick.** The base is trained on a narrow **core** physics range. The head is
   trained (leave-one-out memory) on the full normal range, where the base is
   systematically wrong, so it learns *when retrieved errors are worth trusting*.

## Physics ranges (hidden, never given to any model)

| Param | core (base training) | normal (head training, test) | shifted (held out) |
|---|---|---|---|
| object mass | 1.0 – 1.5 | 0.5 – 2.0 | 3.0 – 5.0 |
| object friction (1/s) | 1.7 – 2.3 | 1.0 – 3.0 | 0.1 – 0.4 |
| elasticity | 0.4 – 0.6 | 0.2 – 0.8 | 0.2 – 0.8 |

## Results so far

### ★★ Final results: use these in the paper

All on fresh 2000-episode test sets (`data/test_big.npz` normal, `data/shifted_big.npz` shifted; 6000 rollouts
from t0 ∈ {12, 24, 36}). Δ full-state MSE at 20 steps vs the frozen core-range base. Per-seed paired-bootstrap CIs
are about ±4 points (normal) and ±2 (shifted); spreads across seeds are given.

**Final heads** are trained for 30 epochs on 20-step rollouts on **10k unlabeled normal-range episodes**
(train + `key_unlabeled`, memory = same 10k, leave-one-out). Head training needs no physics labels.
At test time the memory is the 2k train episodes (a 10k test memory gives about the same: −24.5%).

**A. Normal physics** (`data10k_eval.py`, `results/self_10k_eval.json`)

| method | Δ h20 vs base |
|---|---|
| **RA[memory], learned set key (ours)** | **−26.9% ± 0.5** (key seeds 0/1/2: −26.6, −26.5, −27.6), CIs about [−31, −22] |
| RA[memory], oracle retrieval | −29.1% ± 0.6 (−28.4, −29.0, −29.9) |
| RA[self], own history only, same training | −24.4% ± 1.1 (head seeds −25.5, −23.3) |
| RA[memory], random retrieval | −7.8% ± 0.4 (−7.3, −7.7, −8.3) |
| *heads trained on 2k only:* learned / oracle / self / random | −14.5% ± 1.0 / −16.6% / −12.3% / +0.3% (5, 5, 3, 5 seeds) |
| *default 2k heads (15 ep, H=16):* learned / oracle / self / random | −11.3% ± 0.5 / −14.9% / −8.4% / −0.5% |
| old window key + MaxSim (default head) | −7.3% |
| kNN-correct (no learning) | +27.1% |

- Retrieval contributes about 19 points over random retrieval with the same head (−26.6% vs −7.5%).
  The learned key gets within about 2 points of oracle retrieval.
- **Long-term memory vs own history is NOT significant on normal physics** (paired test, `controls_eval.py normal`, `results/controls_normal.json`): memory / self − 1 = −1.4% to −5.7% over the 6 head pairs; 5 of 6 CIs include 0. In distribution, a single memory head ≈ a single own-history head; but they are complementary (see A2). Retrieval *quality* still matters (learned −26.9% vs random −7.8%).
- The oracle ceiling (about −29%) now matches the earlier *privileged* model that is given the true physics (about −30%).
  The "head ceiling" we used to report was a training-data limit.

**A2. Test-time ensembles: memory and own history are complementary** (`ens10k_eval.py`, `results/ens10k_{normal,shifted}.json`;
idea from machine B's `ens_eval.py`, older results in `results/machineB/`). Decoded predictions averaged over heads, no retraining;
test_big / shifted_big, paired-bootstrap CIs.

| normal physics (memory = train) | Δ h20 vs base |
|---|---|
| single RA[memory] head | −26.1% [−30.2, −21.7] |
| self ensemble (2 own-history heads) | −27.3% [−31.0, −23.3] |
| memory ensemble (3 key-seed heads) | −31.5% [−35.2, −27.7] |
| **memory + self ensemble (5 heads)** | **−34.1% [−37.5, −30.6]** |
| control: random-retrieval heads + self heads (same 5 heads) | −26.5% [−29.4, −23.7] |

Paired: memory + self vs self **−9.4% [−11.6, −7.1]**; the control (random retrieval) + self vs self **+1.1% [−1.9, +4.2]**;
memory + self vs control −10.4% [−12.6, −8.0]; memory + self vs memory −3.8% [−5.6, −2.1]; memory ensemble vs single −7.4% [−9.8, −5.1].
- **So on normal physics retrieval does add information beyond own history.** A single memory head only ties a single self
  head, but the two are complementary: adding retrieval heads to the own-history heads cuts error by 9 points, while adding the
  *same* heads with random retrieval adds nothing. The 5-head ensemble (−34.1%) beats single-head oracle retrieval (−29%).
- Unseen physics (memory = train + 300 shifted, adapted key, 1 memory head): memory −15.1%, self ensemble −4.9%, memory + self
  −13.2% (+2.2% [+0.5, +4.1] vs memory alone). Out of distribution own history doesn't help; retrieval carries the gain
  (memory + self vs random + self −4.8% [−5.6, −4.1]).
- Machine B's older runs (2k heads, 300-episode test) agree in direction: 5 key-seed heads −3.1% vs single, + self −2.7%,
  fused multi-key retrieval no gain; their 10k-head pilot replicates our 10k-head result.

**B. Unseen (shifted) physics** (`shift10k_eval.py`, `adaptkey_eval.py`, `adaptn_eval.py`)

With a data-rich head, the right episodes adapt the model even to unseen physics. Now **retrieval is the bottleneck**:

| memory = train + n shifted episodes | n = 0 | 10 | 50 | 300 |
|---|---|---|---|---|
| RA, oracle retrieval | −17.3% | −19.7% | −16.7% | −18.1% |
| RA, original key | −0.9% | −0.9% | −2.2% | −4.1% |
| **RA, key adapted on the n inserted episodes** (self-supervised, world model frozen) | | **−8.3%** | **−13.2%** | **−14.1%** |
| control: key fine-tuned the same way on train only | | | | −3.9% |
| control: RA[self], own history only (no retrieval; same for every n) | −3.3% | | | −3.3% |
| base-FT: fine-tune the base predictor on the n episodes | | −7.5% | −32.6% | −50.6% |
| *previous 2k head, oracle* | −3.5% | | | −3.0% |

Paired vs own history at n = 300 (`controls_eval.py shifted`): adapted-key retrieval is −11.1% [−13.6, −8.5] and −10.8% [−13.3, −8.1] better than the two RA[self] heads. With no new episodes (n = 0) retrieval is slightly worse than own history (+1.9%, +2.4%). **On unseen physics, retrieval helps only once the new episodes are in memory and the key is adapted.**

Adapting the key (InfoNCE on train + the inserted episodes, 15 epochs from the trained key, no labels) raises shifted
nDCG@10 from 0.211 to 0.274. It cuts the world-model error on unseen physics from −4% to −14%, without touching
the world model. With 10 episodes it matches fine-tuning; with more, fine-tuning adapts better.

**C. Adaptation vs forgetting** (`forget_eval.py`, `replay_eval.py`, `headreplay_eval.py`). Every method adapts to
n shifted episodes with the same budget (300 AdamW steps, bs 64), then is scored on **unseen physics** (shifted_big)
**and back on normal physics** (test_big). Each cell is "unseen / normal", Δ h20 vs base:

| method (what gets updated) | n = 10 | n = 50 | n = 300 |
|---|---|---|---|
| base-FT (world model) | −7.5% / **+114%** | −32.6% / **+105%** | **−50.6%** / **+113%** |
| base-FT + 50/50 replay of normal episodes (world model) | −1.2% / +52% | −23.9% / +54% | −35.9% / +20% |
| RA + adapted key (key only; world model and head frozen) | −8.3% / −25.3% | −13.2% / −26.9% | −14.1% / −25.4% |
| **RA + adapted key + head-FT with replay** (key + small head; 25% new / 75% replay from all train; lr 1e-4); mean ± std over 3 runs | **−17.7% ± 2.5 / −19.6% ± 0.5** | **−26.8% ± 0.7 / −22.0% ± 0.7** | −28.6% ± 0.0 / −20.8% ± 0.9 |
| control: same head-FT + replay, **random retrieval** | −8.9% / −2.6% | −11.9% / −5.4% | |
| control: same head-FT + replay, **own-history head (no retrieval)** | −7.8% / −18.7% | −14.0% / −16.3% | |

- **Fine-tuning the world model forgets catastrophically.** Normal-physics error doubles. Replay halves the damage but
  still leaves the model worse than before on normal physics, and it costs adaptation. A predictor with no physics
  input can't fit both regimes, so it compromises.
- **The retrieval head can serve both regimes**, because it conditions on retrieved evidence. Fine-tuning it with replay
  gives the best *balance*. With 10 episodes it adapts more than base-FT (−17.7% ± 2.5 over 3 episode subsets vs −7.5%) and stays −19.5% better on
  normal physics. With 50 episodes it gets 27% vs base-FT's 33% on unseen physics, while base-FT doubles normal error.
  With 300 episodes base-FT adapts more (−51% vs −29%), at the cost of doubling normal error.
- **Controls** (`headreplay_eval.py --mode random|self`, one run each, first subset): with random retrieval the head adapts half as much and loses most of its normal-physics gain; with own history only it keeps normal physics but adapts about half as much. Both gaps (9–13 points on unseen physics) are far larger than the seed spread (±2.5), so **the adaptation-without-forgetting result does come from retrieval**, not just from fine-tuning a small head with replay.
- **Seeds** (`headreplay_eval.py --seed s --offset o`). For n = 10 and 50 each run uses a *different set* of new episodes (shifted_memory[0:n], [100:100+n], [200:200+n]), each with its own adapted key; per-run unseen / normal: n=10 −17.0/−19.5, −15.1/−20.3, −21.1/−19.1; n=50 −27.2/−22.8, −25.8/−21.0, −27.5/−22.1. n=300 uses all 300 episodes, so only the sampling seed changes: −28.6/−21.5, −28.7/−19.6, −28.6/−21.4. Which 10 episodes you get matters most (±2.5 on unseen); normal physics is stable. The base-FT rows are single runs on the first subset.
- Tuning (n=50, full replay pool): new-fraction 0.5 gives −27.3% / −19.0%; 0.25 gives −27.2% / −22.8% (used);
  lr 3e-5 gives −25.3% / −18.9%. A small replay pool (max(n, 50) episodes) overfits: −25.4% / −5.5%.
- Key-adaptation variants (n=300, frozen head): 40 epochs −15.1% (nDCG 0.316); shifted upweighted ×4 −13.3%
  (nDCG 0.339, higher nDCG but *worse* world model again); +8k normal episodes −9.5%.

**D. Real video: Physion + frozen V-JEPA 2** (`physion/`; features extracted on a friend's RTX 4060, see
`physion/EXTRACTION_NOTE.md`; analysis `python physion/analyze.py physion/physion_feats.npz` and `python physion/extra.py
physion/physion_feats.npz`, CPU, seconds). Physion v1.5 object-contact prediction: all 7 scenarios, 5,608 readout clips
(memory / probe training) + 1,035 test clips. The model sees only the official observation window (frames 0–45 at 100 fps;
0–15 for collide, from `physion_evaluator/dataloader_mp4s.py`). Features: V-JEPA 2 ViT-L encoder, mean over tokens, no training.

| test accuracy (all 1,035 clips) | V-JEPA 2 | pixel baseline |
|---|---|---|
| majority class | 0.505 | 0.505 |
| linear probe, analyze.py default (wd 1e-3, untuned) | 0.689 [0.660, 0.717] | 0.615 |
| **linear probe, wd tuned on a readout validation split** (`probe_sweep.py`) | **0.747** | 0.647 |
| kNN retrieval, k = 10 (also the k picked on validation) | 0.722 [0.695, 0.749] | 0.675 |

IR view (V-JEPA, relevant = same outcome): P@10 0.650 vs 0.493 random, MRR 0.806 vs 0.676; 97% of the top 10 come from the
query's scenario (random: 14%).

Unseen scenario (leave one scenario out, accuracy pooled over all 7 held-out scenarios, V-JEPA):

| method (readouts tuned on validation, `probe_sweep.py`) | accuracy | memory insertion minus this (paired 95% CI) |
|---|---|---|
| probe trained without G | 0.584 | +13.8 pts [+10.0, +17.6] |
| kNN, memory without G | 0.537 | +18.4 pts [+14.5, +22.2] (k = 10, `extra.py`) |
| **kNN, G's readout clips inserted into memory (no training)** | **0.722** | |
| probe retrained with G (reference) | **0.747** | −2.5 pts [−5.5, +0.4] |

(With the untuned default probe these were 0.612 and 0.689, which made insertion look better than retraining.)

- **Correction (control): the earlier "insertion beats retraining" claim came from an untuned probe.** With weight decay tuned on a validation split of the readout clips (test used once), the probe beats kNN: kNN − probe = −2.5 pts [−5.4, +0.2]; with tuned readouts in E2, insertion − retrained probe = −2.5 [−5.5, +0.4]. Insertion still beats every no-G method by a wide margin (+13.8 [+10.0, +17.6] vs the tuned no-G probe).
- What survives: **adding a new scenario's clips to memory, with no training, recovers most of the unseen-scenario gap (0.54 → 0.72) and comes within about 2.5 points of retraining** (0.747). Retrieval is not better than a tuned linear readout on these features. V-JEPA beats the pixel feature with both readouts.
- **Leakage checks.** Only frames inside the window are decoded. No test clip is a near-duplicate of a memory clip (max cosine
  0.98, median 0.85). The 8 exact-duplicate feature rows are all readout `drop` clips with identical openings and
  *different* outcomes. Caveat from the official protocol: some positives already touch inside the window (about 82 of 1,035 test
  clips, none in dominoes/support). On dominoes + support alone (306 clips, no in-window contact): kNN 0.752, untuned probe 0.729,
  pixel kNN 0.699, so the results don't depend on seeing the contact.

### Earlier main table (heads trained on 2k episodes) (`long_eval.py`, `final_eval.py`, `results/self_long_eval.json`)

Normal physics, **2000 fresh test episodes** (`data/test_big.npz`, 6000 rollouts from t0 ∈ {12, 24, 36}),
memory = train, frozen core-range base. Δ full-state MSE at 20 steps vs base. Mean ± std over seeds, and
per-seed paired-bootstrap 95% CIs are in the result files (about ±4.5 points each).
**Final heads are trained for 30 epochs on 20-step rollouts** (`--epochs 30 --H 20`).

| method | Δ h20 vs base | seeds, per-seed range |
|---|---|---|
| **RA[memory], learned set key (ours)** | **−14.5% ± 1.0** | 5 key seeds, −13.4 … −15.8, every CI excludes 0 |
| RA[memory], oracle retrieval (true physics) | −16.6% ± 0.6 | 5 |
| RA[self], own history only (same training) | −12.3% ± 0.2 | 3 head seeds, −12.0 … −12.6 |
| RA[memory], random retrieval | +0.3% ± 0.6 | 5 |
| *same, default heads (15 ep, H=16):* learned key | −11.3% ± 0.5 | 5 |
| *same, default heads:* oracle / random / own history | −14.9% / −0.5% / −8.4% | 5 / 5 / 3 |
| *default head:* old window key + MaxSim | −7.3% [−11.4, −3.0] | 1 |
| kNN-correct (no learning) | +27.1% ± 2.6 | 5 |

- **Retrieval quality drives the world model:** random 0% → window key −7% → set key −11% (default head) → −14.5%
  (final head) → oracle −16.6%. The learned, label-free key closes about **88% of the random-to-oracle gap**.
- **Long-term memory beats own history** under identical training (−14.5% vs −12.3%).
- **Longer head training** was a real gain that the 300-episode test hid (−14.1% vs −14.5% there). Re-scoring every
  saved variant on 2000 episodes (`reeval_big.py`) found only this one. 45 epochs / H=24 adds nothing (−14.8% vs −15.8% on seed 0).
  Within noise or worse: 80-epoch key (−11.6% avg of 3), attention evidence (−10.9%), m=32/n_ev=128 (−12.9%),
  oracle- or mix-trained heads (−8.7% / −10.6%), both-sources (−11.5% / −8.4%).
- **The earlier "key-seed variance" was evaluation noise.** On the 300-episode test, seeds ranged −6% to −15%, and
  validation and test seed rankings were *anti*-correlated (−0.71, `select_eval.py` on `data/val.npz`). On 2000 episodes
  the spread is about ±1. The 300-episode numbers further down are noisier and somewhat optimistic. Prefer this table.

### Stage-1 retrieval (IR metrics, `results/ir_eval.json`, ablations in `results/ir_eval_ablation_log.txt`)

Relevance = normalized physics-param distance (gain `max(0, 1 - d/0.5)`, relevant if `d < 0.2`).
Queries with ≥5 informative history windows (~1000 per setting):

| retriever | normal nDCG@10 | P@10 | MRR | shifted nDCG@10 | P@10 | MRR |
|---|---|---|---|---|---|---|
| **set key (ours)** | **0.505** | **0.359** | **0.601** | **0.218** | **0.090** | **0.242** |
| set key, no D4 augmentation | 0.278 | 0.125 | 0.314 | 0.126 | 0.049 | 0.142 |
| set key, no extra unlabeled data | 0.464 | 0.317 | 0.571 | 0.218 | 0.097 | 0.239 |
| set key, attention pooling (PMA) instead of mean | 0.471 | 0.345 | 0.569 | 0.224 | 0.099 | 0.236 |
| window key + MaxSim | 0.207 | 0.077 | 0.207 | 0.143 | 0.058 | 0.151 |
| raw window features + MaxSim | 0.129 | 0.041 | 0.114 | 0.060 | 0.023 | 0.068 |
| random | 0.091 | 0.028 | 0.079 | 0.020 | 0.008 | 0.019 |

(Shifted memory = train + shifted_memory.) Training the key on the task stage 1 actually does,
set-vs-set, gives **2.4× the nDCG of the window key** in-distribution and 1.5× on shifted physics.
**Augmentation is essential:** without it the key reaches the *highest* in-batch accuracy (0.66 vs
0.34) but much worse retrieval, so it is matching episodes by non-physical cues such as the push
direction. Extra unlabeled data helps a little in-distribution. Attention pooling (`--attn`) is no
better than mean pooling, so the final key uses the mean.

**Seed variance (report this in the paper):** three training seeds give normal nDCG@10 0.505 / 0.467 / 0.481
(mean **0.484**) and shifted 0.218 / 0.215 / 0.208 (mean **0.214**). The table above uses seed 0,
the best one. Even the worst seed is 2.3× the window key (0.207).

**Retrieval-side ideas that did not help** (normal / shifted nDCG@10, seed-0 key = 0.505 / 0.218):
- *Residual re-ranker* (no training): re-score the top 50 by how well each candidate's base-model errors
  match the query's own past errors at the nearest (z, a). Alone it gets 0.434 / 0.164; any blend with the
  key score is ≤ the key alone. The base-error signal is noisier than the learned key.
- *Test-time D4 augmentation* (average embedding over 8 rotations/reflections): 0.505 / 0.219, unchanged,
  which confirms that the key really is rotation-invariant.
- *3-seed ensemble* (with TTA): 0.482 / 0.222, no better than the best single key. Untrained pooling of the window key
(centroid 0.201, mean-sim 0.197 normal; 0.068 / 0.022 shifted) is no better than MaxSim.

### Main experiment (`results/ra_eval_setkey.json`; window-key version in `results/ra_eval_dynkey.json`)

The RA head is neural-process style: many retrieved transitions where the object moves (each
`[z, a, base-error]`) are each passed through an MLP and averaged into an "evidence code", plus
per-step situation kNN. It's trained with 16-step rollouts. Three variants share the same frozen
core-range base: `self` (only the episode's own history), `memory` (long-term retrieval only), `both`.
`memory` and `both` heads are trained with the retrieval key they're evaluated with.

Full-state MSE ×1e3 at 20 steps, change vs base with **paired-bootstrap 95% CI**
(rollouts from t0 ∈ {12, 24, 36}, 900 per setting). **Normal physics (test, memory = train), base 4.74:**

| method | state h20 | Δ vs base [95% CI] |
|---|---|---|
| RA[memory], random retrieval | 4.71 | −0.7% [−6.9, +6.8] |
| RA[memory], window key (previous) | 4.35 | −8.2% [−19.4, +4.4] |
| **RA[memory], set key (ours)** | **3.97** | **−16.3% [−25.1, −6.4]** |
| RA[memory], oracle retrieval | 3.71 | −21.8% [−30.6, −11.4] |
| RA[self] (own history, no retrieval) | 4.18 | −11.8% [−21.1, −1.1] |
| RA[both], set key | 4.15 | −12.4% [−20.1, −3.6] |
| kNN-correct (no learning) | 5.68 | +19.8% [+7.5, +32.6] |

> **Read with the seed analysis below.** The −16.3% row is one key seed (seed 0) and one head seed.
> Over 3 key seeds × matched heads the learned-key gain is **about −10.5% (range −6.3% to −14.9%)**.
> The oracle (about −19%) and random (about 0%) rows are stable across seeds.

**Retrieval quality matters:** random retrieval gives about 0%, the old window key −8%, the set key about
−10% on average (best seed −15%), and oracle retrieval about −19%. That's the same head architecture and base;
only the retrieved episodes differ. With an average key seed, long-term memory is about as good as the episode's
own history (−11.8%); with the best key seed it beats it.

**Shifted physics (out of range):** still no gain. At 20 steps no variant beats the base at any
memory size; RA[memory] is slightly *worse* (+3.5% to +6.0%, the CI excludes 0 at +300 memories).
At 10 steps RA[self] and RA[both] are about 5–6% better. Adding shifted episodes to memory
doesn't help, even though stage 1 now retrieves them (60% of picks at +300). The likely cause:
the correction head is itself parametric and was trained only on the normal range, so it can't
map out-of-range evidence to out-of-range corrections. **Memory insertion alone does not adapt
the model to unseen physics in our setup.** This is a negative result we report honestly.

Earlier designs (`results/ra_eval_core.json`: one-step-residual attention head;
the full-range base with an attention head) showed 4–8% shifted gains *without* CIs.
With the bootstrap, effects that size fall within noise.

### Few-shot adaptation with gradient steps (`results/adapt.json`, `python adapt.py`)

Since memory insertion alone doesn't adapt, we allow 300 AdamW steps (bs 64, lr 1e-4, warmup + cosine)
on n new shifted episodes, the same budget for every method. Shifted test, Δ full-state h20 vs base:

| method | n = 10 | n = 50 | n = 300 |
|---|---|---|---|
| **base-FT** (fine-tune base dynamics predictor) | −6.0% [−14.9, +3.8] | **−33.2%** [−41.2, −24.3] | **−50.4%** [−56.6, −43.6] |
| RA[self]-FT (fine-tune self-history head) | +7.2% [−2.5, +18.3] | −14.7% [−22.9, −6.0] | −30.7% [−38.8, −21.8] |
| RA[memory]-FT (fine-tune retrieval head, n episodes in memory) | +18.3% [+7.5, +30.2] | −12.0% [−19.7, −3.0] | −25.4% [−33.1, −16.8] |
| RA[memory]-FT, random retrieval | +19.8% | −8.0% | −24.6% |
| RA[memory] zero-shot (no steps) | +4.4% | +4.5% | +5.4% |
| base-FT + RA[memory] head (residuals from base-FT, no head steps) | −1.7% | −32.3% | −46.5% |
| base-FT + RA[memory]-FT (head also fine-tuned) | −5.3% | −33.4% | −50.5% |
| base-FT + RA[memory]-FT, random retrieval | −6.6% | −32.6% | −50.3% |

**Plain fine-tuning of the base wins at every n**, and putting the retrieval head on top of the
fine-tuned base adds nothing (−50.5% vs −50.4%). Fine-tuning the retrieval head adapts less, and the
choice of retrieved episodes barely matters (learned key vs random within the CI). So out of distribution,
the frozen-base correction head is the bottleneck, not retrieval. Our method's value is **in-distribution
improvement with no retraining** (−16%, previous section). It is not a replacement for fine-tuning on new physics.

### Seed variance, and nDCG vs downstream utility (`results/seeds_eval.json`, `python seeds_eval.py`)

**Key seed matters more than anything else we tuned.** RA[memory] on the normal test, Δ h20 vs base,
each key with heads trained on its own retrieval:

| key (40 epochs) | nDCG@10 | learned retrieval | oracle |
|---|---|---|---|
| seed 0 (3 head seeds) | 0.505 | −14.9% ± 0.7 | −18.9% ± 1.2 |
| seed 1 | 0.467 | −10.4% | −19.2% |
| seed 2 | 0.481 | −6.3% | −18.9% |
| **mean** | 0.484 | **≈ −10.5%** | **≈ −19%** |
| 80 epochs (3 head seeds) | 0.624 | −7.0% ± 0.8 | −15.4% ± 0.6 |

Head seeds change results by under 1 point, key seeds by up to 9. The key determines which episodes the head
is trained on, and that shapes the head too.

**nDCG doesn't predict downstream utility.** Swapping each key's retrieval under the same seed-0 heads
(2 head seeds; the matched seed-0 key gets −14.4% here, but that comparison is biased toward the key the heads were
trained with):

| key | nDCG@10 | Δ h20 |
|---|---|---|
| 20 epochs | 0.377 | −7.4% |
| 30 epochs | 0.452 | −10.5% |
| 40 epochs, seed 1 | 0.467 | −8.9% |
| 40 epochs, seed 2 | 0.481 | −10.1% |
| utility-trained (below) | 0.492 | −10.5% |
| 80 epochs | 0.624 | −10.5% |
| 160 epochs | 0.663 | −4.9% |

From nDCG 0.38 to 0.66 the downstream gain stays flat at about −5% to −10%. Physics-param relevance stops
tracking usefulness once retrieval is decent. Choose keys on downstream error, not nDCG.

**Why: usefulness isn't about physics similarity.** For each training query we measured each top-32
candidate's actual utility: the head's 16-step loss with that one episode as memory. These labels are reliable
(test-retest Spearman 0.94 across evidence resamples) and vary a lot (22% within-query spread in loss).
They are almost unrelated to everything we can name: param distance ρ = +0.03 (|Δmass| +0.05, |Δfriction| +0.03,
|Δelasticity| −0.01), key rank ≈ 0, candidate moving fraction −0.06, residual size +0.02, and kNN distance to the
query's history +0.05 or even its *future* situations +0.07.

**Utility-supervised key (`utilkey.py`, REPLUG-style):** fine-tune the key with KL to softmax(−utility loss)
over those 32 candidates (+ 0.1 × InfoNCE). It barely learns: top-1 agreement with the best candidate goes
0.034 → 0.053 (chance 0.031). nDCG is 0.492 / 0.224, and downstream −11.6% / −9.4% under the seed-0 heads
(vs −14.4% for the key it started from). What makes a memory useful depends on how the head nonlinearly reads it,
which a two-tower embedding can't capture.

**Model-based reranking (`rerank_eval.py`):** retrieve the top 32 with the key, then rerank by *history replay*:
the head's loss re-predicting the query's own last 8 steps with each candidate as memory, keeping the best 16.
This uses the head itself, so it's a cross-encoder with no training. Replay loss is the best predictor of
future utility we found (Spearman +0.17 to +0.20 vs ≤ 0.07 for any simple feature), but its top-8 picks are
only 2–3% more useful than an average candidate, against 20–23% for the true best 8. Downstream (3 key/head pairs),
reranked vs plain key retrieval: +5.2%, +2.4%, −0.8%, all CIs include 0. **No gain.** Selecting on the recent past
picks episodes that happen to fit the history and doesn't generalize to the next 20 steps.
(The same run gives the plain key −14.3% / −12.6% / −9.2% for key seeds 0/1/2, vs −14.9 / −10.4 / −6.3 in `seeds_eval.py`.
A repeat evaluation moves results by 2–3 points, so key-seed means of about −10.5% to −12% are what to report.)

### Datastore scaling and the head ceiling (`datastore_eval.py`, `trainmode_eval.py`)

**Bigger memory doesn't help (RETRO-style scaling).** Memory = first n of train + 8000 unlabeled
normal-range episodes, no retraining; mean over the 3 key seeds with their own heads, Δ h20 vs base:

| memory episodes | 500 | 1000 | 2000 | 5000 | 10000 |
|---|---|---|---|---|---|
| learned key | −11.6% | −7.4% | −10.4% | −10.0% | −6.6% |
| random | +0.7% | −3.4% | −1.2% | −1.6% | +1.1% |
| oracle | −18.9% | −16.8% | −19.5% | −19.3% | −17.8% |

Even oracle retrieval is flat from 500 to 10,000 episodes. Closer physics neighbours exist in a bigger
memory, but the head can't use them. With the learned key, a bigger memory mostly adds distractors.

**How the head is trained (uses physics labels for the head only; disclose if reported):**

| head trained with stage-1 = | learned key (3 seeds) | random | oracle |
|---|---|---|---|
| learned key (default) | ≈ −10.5% (−6.3 to −14.9) | ≈ 0% | ≈ −19% |
| oracle | −4.4% (−3.4 to −5.2) | +0.5% | −18.4% |
| 50/50 oracle/learned per batch | −8.5% (−7.4 to −9.4) | −1.1% | −23.3% |

A head trained on clean evidence over-trusts memory and degrades with real retrieval, without a higher ceiling.
The mix gives the highest oracle ceiling and the lowest key-seed spread, but no better mean with the learned key.

**Attention over evidence (`--ev_enc attn`: 2 transformer layers + attention pooling, in place of the mean):**
key seed 0, normal test: learned −13.5% [−23.2, −2.2], oracle −19.4%, vs the mean head's −14.5% / −20.5% in the same run.
No change, so the ceiling isn't just the averaging step.

**Takeaway:** the RA head saturates at about −19% to −23% even with perfect retrieval and any memory size, short of
the about −30% of a model *given* the physics. The mean-pooled evidence code loses information. Further gains need a
different head (an evidence encoder that can estimate the physics more precisely), not better retrieval.

### Head design ablation (`results/heads_eval.json`, `python heads_eval.py`)

Normal test, set-key retrieval, Δ full-state h20 vs base [95% CI]:

| head | learned key | random | oracle |
|---|---|---|---|
| memory (default: m=16, n_ev=64, 15 ep, H=16) | −14.5% [−24.5, −3.8] | −0.8% | −20.5% |
| memory, m=32 episodes, n_ev=128 | −9.3% [−19.1, +1.6] | +5.6% | −22.8% |
| memory, 30 epochs, H=20 | −14.1% [−24.4, −1.6] | −1.3% | −18.4% |
| self | −10.0% [−19.3, +0.6] | | |
| both, shared pooling | −13.9% [−21.9, −5.0] | −4.5% | −15.4% |
| both, separate pooling per source | −13.1% [−22.7, −2.2] | +0.3% | −16.7% |

No variant beats the default; all differences are well inside the CIs. Retrieving more episodes (m=32)
helps with oracle retrieval but hurts with the learned key, because lower-ranked episodes are less
relevant. Separate pooling doesn't make own history and memory add up. **Run-to-run noise:** the
default head scores −16.3% in `eval_ra.py` and −14.5% here. The only difference is random evidence
sampling, so differences of about 2 points are noise. In the paper, report the main number as roughly −15%.

### Diagnostics that shaped the design

- **Privileged upper bound** (model told the true physics): about 27–30% lower 20-step error in-distribution,
  but *worse* on shifted physics (it can't extrapolate parameter conditioning). This is the argument for
  non-parametric memory.
- **Probe:** a supervised regressor on one 8-step window explains R² 0.65 of friction, 0.51 of
  mass and 0.18 of elasticity. Physics is only partly visible per window, which is why queries are multi-vector.
- **Earlier version** (`results/ra_eval.json`: base on full normal range, head on the same range) showed almost
  no benefit from retrieval: the head learned to ignore memories. That motivated the core-range training.

### Open issues / next steps

- Remaining key → oracle gap (about −10.5% vs −19%). Tried without success: attention pooling, longer training,
  ensembling, TTA, residual re-ranking, utility-supervised fine-tuning, model-based (history-replay) reranking.
  Untried: a learned cross-encoder on the utility labels (replay suggests little signal is available at query time),
  and reducing key-seed variance (e.g. pick the key seed on a validation split by downstream error).
- Out of distribution, fine-tuning the base beats every retrieval variant (`adapt.py`). Retrieval on top of
  an adapted base (re-train the head on base-FT) is untested.
- Head design looks saturated (see the ablation); further gains would have to come from retrieval.
- FAISS index ablation (exact vs HNSW/IVF-PQ), Gradio demo, figures.
