#!/bin/bash
#SBATCH --job-name=rag60-v3
#SBATCH --account=si650f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/rag60-v3-%j.out
#SBATCH --error=slurm_logs/rag60-v3-%j.err

# Same as evaluate_rag.slurm but with the retrieval upgrades. Override via env:
#   RETRIEVAL=dense|hybrid  CROSS_ENCODER=<hf id or "">  TOP_K=5  TAG=v3
#   sbatch scripts/evaluate_rag_v3.slurm dense_rag
#   RETRIEVAL=dense CROSS_ENCODER= TOP_K=5 TAG=v3_topk5 sbatch scripts/evaluate_rag_v3.slurm dense_rag
set -eo pipefail

MODE=${1:?Supply llm_only, dense_rag, or intent_rag}
RETRIEVAL=${RETRIEVAL:-hybrid}
CROSS_ENCODER=${CROSS_ENCODER-cross-encoder/ms-marco-MiniLM-L-6-v2}
TOP_K=${TOP_K:-5}
TAG=${TAG:-v3}

case "$MODE" in
    llm_only|dense_rag|intent_rag) ;;
    *) echo "Invalid mode: $MODE"; exit 1 ;;
esac

module load python3.11-anaconda/2024.02
cd "$HOME/rag"
source .venv-rag/bin/activate

export HF_HOME="/scratch/si650f26_class_root/si650f26_class/$USER/huggingface"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

EXTRA_ARGS=(--retrieval "$RETRIEVAL" --rerank-depth 30)
if [[ -n "$CROSS_ENCODER" ]]; then
    EXTRA_ARGS+=(--cross-encoder "$CROSS_ENCODER")
fi
if [[ "$MODE" == "intent_rag" ]]; then
    EXTRA_ARGS+=(
      --intent-model "$HOME/intent/results/domains_focal_cb_seed549/final_model"
    )
fi

python -u src/rag.py \
  --mode "$MODE" \
  --model-name results/longt5_finetuned/final_model \
  --queries data/manual_eval_60_aligned/model_inputs.jsonl \
  --corpus data/processed/corpus.jsonl \
  --output "results/final60_${TAG}_${MODE}/answers.jsonl" \
  --device cuda \
  --chunk-size 128 \
  --overlap 32 \
  --candidate-k 100 \
  --top-k "$TOP_K" \
  --intent-weight 0.2 \
  --document-keywords 5 \
  --context-tokens 1024 \
  --max-input-tokens 4096 \
  --max-new-tokens 256 \
  --seed 42 \
  "${EXTRA_ARGS[@]}"
