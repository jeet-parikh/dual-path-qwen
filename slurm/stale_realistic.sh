#!/bin/bash
# Train the staleness router on realistic stale examples, then run it in the loop
# (default: push, 20 episodes, same seeds/heads/threshold/cooldown as the 2026-10-18 router comparison).
#
# From the repo root:   mkdir -p outputs/logs && sbatch slurm/stale_realistic.sh
# Quick smoke test:     SMOKE=1 sbatch slurm/stale_realistic.sh            (2k states, 1 episode)
# Reuse a trained router, other threshold:   SKIP_TRAIN=1 THRESHOLD=0.9 sbatch slurm/stale_realistic.sh
# Old router through the same loop:          SKIP_TRAIN=1 ROUTER=outputs/routers/Qwen3-1.7B/stale_layer16.pt TAG=old sbatch ...
# Other settings: EPISODES, TASK, COOLDOWN, MODEL, DATA, HEADS, OLD_ROUTER, OUT
#SBATCH --job-name=stale_realistic
#SBATCH --output=outputs/logs/%x_%J.log
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=32G
#SBATCH --time=2:00:00

set -euo pipefail
date; hostname; pwd
module load miniconda
conda deactivate || true
conda activate dpq

MODEL=${MODEL:-Qwen/Qwen3-1.7B}
DATA=${DATA:-outputs/data_d1}
HEADS=${HEADS:-outputs/heads/Qwen3-1.7B-subtask-d1}
OLD_ROUTER=${OLD_ROUTER:-outputs/routers/Qwen3-1.7B/stale_layer16.pt}
OUT=${OUT:-outputs/routers/Qwen3-1.7B-realistic}
TASK=${TASK:-push-v3}
THRESHOLD=${THRESHOLD:-0.8}
COOLDOWN=${COOLDOWN:-10}
STATES=40000
EPISODES=${EPISODES:-20}
if [ "${SMOKE:-0}" = 1 ]; then STATES=2000; EPISODES=1; OUT=$OUT-smoke; fi
ROUTER=${ROUTER:-$OUT/stale_layer16.pt}
TAG=${TAG:-$(basename "$OUT")}

if [ "${SKIP_TRAIN:-0}" != 1 ]; then
  COMPARE=()
  if [ -f "$OLD_ROUTER" ]; then COMPARE=(--compare "$OLD_ROUTER"); else echo "No old router at $OLD_ROUTER; skipping comparison"; fi
  echo "== 1. Train router on realistic stale examples =="
  python src/stale_router_realistic.py --model "$MODEL" --data "$DATA" --layers 16 --states $STATES \
      --out "$OUT" "${COMPARE[@]}"
fi

echo "== 2. $TASK, layer 16, planner triggered by $ROUTER (threshold $THRESHOLD, cooldown $COOLDOWN, $EPISODES episodes) =="
python src/rollout.py --model "$MODEL" --subtask planner --heads-dir "$HEADS" --layers 16 --tasks "$TASK" \
    --episodes $EPISODES --stale-router "$ROUTER" --stale-threshold $THRESHOLD --cooldown $COOLDOWN \
    --out "outputs/rollouts/${TAG}-${TASK}-thr${THRESHOLD}"
date
