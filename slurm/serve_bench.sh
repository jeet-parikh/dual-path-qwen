#!/bin/bash
# Serving benchmark: shared Qwen3-1.7B vs. separate executor + planner, Hugging Face vs. vLLM.
# Runs every setup with 1 robot (latency) and 16 robots at once (throughput), then prints one table.
#
# From the repo root:   mkdir -p outputs/logs && sbatch slurm/serve_bench.sh
# Quick smoke test:     SMOKE=1 sbatch slurm/serve_bench.sh      (2 instructions, 1 and 2 robots)
# Settings: SETUPS="hf_shared hf_split vllm_dup vllm_split", ROBOTS="1 16", VLLM=<path to vllm executable>
#SBATCH --job-name=serve_bench
#SBATCH --output=outputs/logs/%x_%J.log
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --time=3:00:00

set -euo pipefail
date; hostname; pwd; nvidia-smi --query-gpu=name,memory.total --format=csv
module load miniconda
conda deactivate || true
conda activate dpq

SETUPS=${SETUPS:-"hf_shared hf_split vllm_dup vllm_split"}
ROBOTS=${ROBOTS:-"1 16"}
VLLM=${VLLM:-$HOME/.conda/envs/dpq-vllm/bin/vllm}
OUT=${OUT:-outputs/serve_bench}
if [ "${SMOKE:-0}" = 1 ]; then ROBOTS="1 2"; OUT=$OUT-smoke; fi

for setup in $SETUPS; do
  for r in $ROBOTS; do
    n=$(( r == 1 ? 8 : r ))                  # 8 instructions alone; one per robot when several
    [ "${SMOKE:-0}" = 1 ] && n=2
    extra=()
    [[ $setup == vllm_* ]] && extra=(--vllm "$VLLM" --check-features)
    echo "== $setup, $r robot(s), $n instructions =="
    python src/serve_bench.py --setup "$setup" --robots "$r" --instructions "$n" --out-dir "$OUT" "${extra[@]}" \
      || echo "!! $setup with $r robot(s) failed; continuing"
  done
done
python src/serve_bench.py --summarize --out-dir "$OUT"
date
