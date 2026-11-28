# Job for machine B: extra seeds (CPU is fine)

1. Unzip, `cd rawm`
2. `python3.12 -m venv .venv && .venv/bin/pip install torch numpy pymunk matplotlib`
3. `PY=.venv/bin/python bash run_seeds.sh` (about 2-4 h; leave it running)
4. Zip and send back the `results_seeds/` folder.

What it does: trains key seeds 3 and 4 with their RA[memory] heads, two more seeds for the own-history
(`self`) head, and the new attention-evidence head for all 5 key seeds, then evaluates everything
on the normal-physics test (`final_eval.py`). If something fails, the logs are in `logs/`.
