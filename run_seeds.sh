#!/usr/bin/env bash
# Extra-seed sweep. Run from the rawm/ folder:  bash run_seeds.sh
# CPU only, ~2-4 h. Jobs run 3 at a time. Results land in results_seeds/.
set -e
PY=${PY:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
mkdir -p results_seeds logs
# reuse existing key seeds 0-2; train key seeds 3, 4
cp -n checkpoints/ra_memory_sk.pt checkpoints/ra_memory_key0.pt
cp -n checkpoints/ra_memory_k40s1.pt checkpoints/ra_memory_key1.pt
cp -n checkpoints/ra_memory_k40s2.pt checkpoints/ra_memory_key2.pt
for s in 3 4; do $PY setkey.py --seed $s --out checkpoints/setkey_s$s.pt > logs/setkey_s$s.log 2>&1 & done; wait
key() { [ "$1" = 0 ] && echo checkpoints/setkey.pt || echo checkpoints/setkey_s$1.pt; }
for s in 3 4; do $PY train_ra.py --variant memory --key_path $(key $s) --out checkpoints/ra_memory_key$s.pt > logs/ra_mem_$s.log 2>&1 & done
$PY train_ra.py --variant self --seed 1 --out checkpoints/ra_self_seed1.pt > logs/self1.log 2>&1 &
wait
$PY train_ra.py --variant self --seed 2 --out checkpoints/ra_self_seed2.pt > logs/self2.log 2>&1 &
cp -n checkpoints/ra_self_sk.pt checkpoints/ra_self_seed0.pt
for s in 0 1; do $PY train_ra.py --variant memory --ev_enc attn --key_path $(key $s) --out checkpoints/ra_memory_attn_key$s.pt > logs/attn_$s.log 2>&1 & done; wait
for s in 2 3 4; do $PY train_ra.py --variant memory --ev_enc attn --key_path $(key $s) --out checkpoints/ra_memory_attn_key$s.pt > logs/attn_$s.log 2>&1 & done; wait
$PY final_eval.py | tee results_seeds/final_eval_log.txt
cp logs/*.log results_seeds/
echo "DONE. Send back the results_seeds/ folder."
