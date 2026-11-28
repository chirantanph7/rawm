# Machine B: extra seeds + test-time ensembling

Normal test, memory = train, Δ full-state MSE at h=20 vs the frozen core base, paired bootstrap 95% CI.

## 1. Seed sweep (`final_eval.json`, run_seeds.sh as given)

| head | seeds | Δ (mean ± std) |
|---|---|---|
| RA[memory], mean evidence | 5 key seeds | −10.3% ± 2.6% |
| RA[memory], attention evidence | 5 key seeds | −9.5% ± 2.1% |
| RA[self] | 3 seeds | −8.2% ± 1.4% |

Random retrieval ≈ −1% (all seeds), oracle ≈ −14% to −20%. The attention evidence head does not beat the mean head.

## 2. Test-time ensembling, no retraining (`ens_eval.json`, `ens_stats.json`; code in `code/`)

A separate evaluation pass, 4 evidence resamples per head. Its single-head numbers (−13.0%) differ from
section 1 (−10.3%) only by evaluation sampling, so compare within this table.

| method | Δ vs base [95% CI] |
|---|---|
| single mean head (avg of 5 key seeds) | −13.0% [−21.1, −3.9] |
| 5 key-seed heads, predictions averaged | −15.7% [−23.6, −6.8] |
| **5 key-seed heads + 3 self heads** | **−18.0% [−25.5, −9.7]** |
| single head, oracle retrieval | ≈ −19% to −21% |

Paired gains:
- 5-head ensemble vs single head: −3.1% [−4.1, −2.3]. The same averaging with random retrieval gives only −1.7% [−2.1, −1.3], so part of the gain is specific to retrieval.
- adding the 3 self heads: a further −2.7% [−5.1, −0.1]. Own history and long-term memory add up when averaged, though not inside one jointly trained "both" head.
- fused stage-1 retrieval (z-scored scores summed over 5 keys, each head on fused results): +1.7% [−0.8, +4.1], no gain. The ensemble's benefit comes from the diversity of key/head pairs, not from better retrieval.
- 2- and 3-head subsets: −14.7% and −15.3% on average, so gains keep growing with ensemble size.

**Shifted physics** (memory = train + 300 shifted, `ens_eval_shifted300.json`): still no gain. 5-head ensemble +3.5%, + self +0.8%, oracle −1.2%. The negative OOD result stands.

## 3. Multi-key head (`ens_multikey.json`, `train_ra_multikey.py`)

One RA[memory] head trained with a randomly chosen key's stage-1 retrieval per batch, 2 seeds.

| method | Δ vs base |
|---|---|
| multi-key head, one key | −13.3% |
| multi-key head, averaged over 5 keys' retrieval | −14.6% |
| 2 multi-key heads × 5 keys | −16.0% |
| 2 multi-key heads × 5 keys + 3 self | −17.8% |
| multi-key head, oracle / random | −19.2% / −2.6% |

vs the 5-head ensemble: one multi-key head +1.3% [−2.6, +5.1] (n.s.); 2 heads −0.3% [−4.2, +3.5] (n.s.).
So one multi-key head gets close to the 5-head ensemble at a fifth of the head cost, with no significant gain over it.

## Takeaway

Best in-distribution number: **−18.0%** (memory heads + self heads averaged), about −5 points over a single head in the same run,
and close to the single-head oracle (≈ −20%). There is no shifted-physics gain.

## 4. Training the head on more data (pilot, key seeds 0 and 2; `head_eval*.txt`, `pilot_pooled_log.txt`)

The head was trained on only the 2,000 labelled train episodes (~525 steps). The 8,000 normal-range episodes in
`key_unlabeled.npz` need no physics labels, so they can train the head too (head training and memory = all 10k, leave-one-out).
`train_ra.py` gained a `--data` option (its default is unchanged). Paired vs the original heads, both keys pooled, Δ h20:

| variant | episodes | steps | learned key, train memory | vs orig [95% CI] | oracle, 10k memory |
|---|---|---|---|---|---|
| original | 2k | ~525 | −12.9% (avg of 2 keys) | | −19.8% (train memory) |
| A | 10k | ~585 (`--epochs 3`) | −13.7% | −0.7% [−7.9, +7.1] | −20.6% |
| C (control) | 2k | ~1575 (`--epochs 45`) | −11.3% | +2.0% [−5.9, +11.2] | −18.7% |
| **B** | **10k** | **~1755 (`--epochs 9`)** | **−17.7%** | **−5.4% [−13.4, +3.0], P=0.11** | **−27.6%** (−9.7% vs orig, P=0.011) |

Per key with B: key 0 −20.3% (orig −15.7%), key 2 −15.2% (orig −10.5%).
- More steps on the same 2k episodes overfit (train loss 0.036 vs 0.043, no test gain). More data at the same steps does nothing.
  More data together with more steps helps.
- The oracle ceiling with B and a 10k memory reaches −27.6%, close to the ≈ −30% of a model *given* the true physics.
  The earlier "head saturates at −19 to −23%" was a data limit of the head, not a fixed ceiling.
- Learned-key gain (−5.4%) is not yet significant with 2 key seeds. Next: train B for all 5 keys (+ self heads on 10k) and re-run the ensembles.
