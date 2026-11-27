#!/usr/bin/env bash
# Full sim pipeline, end to end (~2 h on 2 CPU cores). Each step can be run on its own.
set -e
cd "$(dirname "$0")/scripts"
W=${WORKERS:-2}

# 0. sanity checks
python3 ../tests/test_env.py
# 1. teacher-labelled data, round 0 (B1 + beta*teacher + OU noise, curriculum 50%->110% ranges)
python3 gen_data.py --round 0 --episodes 240 --workers $W
python3 train.py --data round0 --members 5 --epochs 6 --out ../models/ens_r0.pt
python3 calibrate_gate.py --model ../models/ens_r0.pt
# 2. DAgger round 1 (student in the loop, teacher labels)
python3 gen_data.py --round 1 --episodes 120 --student ../models/ens_r0.pt --workers $W
python3 train.py --data round0 round1 --members 5 --epochs 6 --out ../models/ensemble.pt
python3 calibrate_gate.py --model ../models/ensemble.pt --episodes 12
# 3. main experiment: S1-S6 x 50 seeds
python3 evaluate.py --scenarios S1 S2 S3 S4 S5 --seeds 50 --out ../results/main.csv --workers $W
python3 evaluate.py --scenarios S6 --seeds 50 --methods B1 B2 A1 A2 A2su2 Oracle --out ../results/main_s6.csv --workers $W
# gate tuning on held-out tuning seeds (offset 500), then the tuned gate on the test seeds
python3 evaluate.py --scenarios S3 S4 S5 S6 --seeds 8 --seed_offset 500 --traces 2 \
  --methods A1 A2 A2s A2u2 A2su2 B1 --out ../results/gate_tuning.csv --workers $W
python3 evaluate.py --scenarios S1 S2 S3 S4 S5 --seeds 50 --methods A2su2 --out ../results/main_a2tuned.csv --workers $W
python3 plots.py --csv ../results/main.csv --extra ../results/main_s6.csv ../results/main_a2tuned.csv
# 4. ablations (2-member ensembles, S4 + S5, 20 seeds) vs. the 5-member GRU
python3 train.py --data round0 round1 --members 2 --epochs 3 --arch mlp   --out ../models/abl_mlp.pt
python3 train.py --data round0 round1 --members 2 --epochs 3 --arch split --out ../models/abl_nopartner.pt
python3 train.py --data round0 round1 --members 2 --epochs 3 --mask no_wrench --out ../models/abl_nowrench.pt
python3 train.py --data round0 round1 --members 2 --epochs 3 --k 8 --out ../models/abl_k8.pt
python3 evaluate.py --scenarios S4 S5 --seeds 20 --traces 0 --out ../results/ablations.csv --workers $W \
  --methods A1 "A1:models/abl_mlp.pt" "A1:models/abl_nopartner.pt" "A1:models/abl_nowrench.pt" \
            "A1:models/abl_k8.pt" "A1#1" "A1#3"
python3 plots.py --csv ../results/ablations.csv
# 5. videos
python3 render.py --method B1 --scenario S3 --seed 0
python3 render.py --method A1 --scenario S3 --seed 0
