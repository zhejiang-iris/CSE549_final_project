#!/bin/bash
#SBATCH --job-name=intent-full-da
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/full-da-%j.out
#SBATCH --error=logs/full-da-%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

module load python3.11-anaconda/2024.02
source .venv/bin/activate
source gl_env.sh

export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

OUTPUT_DIR="artifacts/greatlakes_all_qwen3_4b_da_results_fp16"
RESUME_ARGS=()

if [[ -f "$OUTPUT_DIR/config.json" ]]; then
    RESUME_ARGS=(--resume)
fi

hostname
nvidia-smi

python -u evaluate_intent_grasp.py \
  --model-name Qwen/Qwen3-4B \
  --method da \
  --split all \
  --tasks all \
  --orders original 7 42 365 \
  --thinking disabled \
  --device cuda \
  --precision float16 \
  --max-input-tokens 16384 \
  --max-new-tokens 2048 \
  --output-dir "$OUTPUT_DIR" \
  "${RESUME_ARGS[@]}"
