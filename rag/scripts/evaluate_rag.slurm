#!/bin/bash
#SBATCH --job-name=rag60-v2
#SBATCH --account=si650f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/rag60-v2-%j.out
#SBATCH --error=slurm_logs/rag60-v2-%j.err

set -eo pipefail

MODE=${1:?Supply llm_only, dense_rag, or intent_rag}

case "$MODE" in
    llm_only|dense_rag|intent_rag) ;;
    *) echo "Invalid mode: $MODE"; exit 1 ;;
esac

module load python3.11-anaconda/2024.02
PROJECT_ROOT="$SLURM_SUBMIT_DIR"
cd "$PROJECT_ROOT/rag"
source .venv-rag/bin/activate

export HF_HOME="/scratch/si650f26_class_root/si650f26_class/$USER/huggingface"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

EXTRA_ARGS=()
if [[ "$MODE" == "intent_rag" ]]; then
    EXTRA_ARGS+=(
      --intent-model "$PROJECT_ROOT/intent/results/domains_focal_cb_seed549/final_model"
    )
fi

python -u src/rag.py \
  --mode "$MODE" \
  --model-name results/longt5_finetuned/final_model \
  --queries data/manual_eval_60_aligned/model_inputs.jsonl \
  --corpus data/processed/corpus.jsonl \
  --output "results/final60_v2_${MODE}/answers.jsonl" \
  --device cuda \
  --chunk-size 128 \
  --overlap 32 \
  --candidate-k 100 \
  --top-k 10 \
  --intent-weight 0.2 \
  --document-keywords 5 \
  --context-tokens 1024 \
  --max-input-tokens 4096 \
  --max-new-tokens 256 \
  --seed 42 \
  "${EXTRA_ARGS[@]}"
