#!/bin/bash
#SBATCH --job-name=longt5-ft
#SBATCH --account=si650f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/ft-%j.out
#SBATCH --error=slurm_logs/ft-%j.err

# Fine-tunes LongT5 for the RAG generator. Needs BM25 rankings for train/dev first.
#   sbatch scripts/finetune_rag.slurm
set -eo pipefail

PROJECT_DIR=${PROJECT_DIR:-$HOME/cse549/project/rag}
VENV=${VENV:-$HOME/.venv}
OUT=${OUT:-results/longt5_finetuned_v2}

cd "$PROJECT_DIR"
source "$VENV/bin/activate"

export HF_HOME="/scratch/si650f26_class_root/si650f26_class/$USER/huggingface"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

[[ -f results/bm25_train/rankings.jsonl && -f results/bm25_dev/rankings.jsonl ]] \
  || { echo "Run the BM25 ranking step first"; exit 1; }

nvidia-smi | head -15
python - <<'PY'
import torch
assert torch.cuda.is_available(), "No usable CUDA GPU in this allocation."
print("GPU:", torch.cuda.get_device_name(0))
PY

python -u scripts/finetune_rag.py \
  --data-dir data/processed \
  --train-rankings results/bm25_train/rankings.jsonl \
  --dev-rankings results/bm25_dev/rankings.jsonl \
  --output-dir "$OUT"
