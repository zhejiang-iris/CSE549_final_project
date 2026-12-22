#!/bin/bash
#SBATCH --job-name=insurance-domains
#SBATCH --account=si650f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/domains-%j.out
#SBATCH --error=slurm_logs/domains-%j.err

set -eo pipefail

LOSS=${1:?Supply ce or focal_cb}

if [[ "$LOSS" != "ce" && "$LOSS" != "focal_cb" ]]; then
    echo "LOSS must be ce or focal_cb"
    exit 1
fi

module load python3.11-anaconda/2024.02
<<<<<<< HEAD
cd "$HOME/intent"
=======
PROJECT_ROOT="$SLURM_SUBMIT_DIR"
cd "$PROJECT_ROOT/intent"
>>>>>>> origin/intent
source .venv-baseline/bin/activate

export HF_HOME="/scratch/si650f26_class_root/si650f26_class/$USER/huggingface"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4

<<<<<<< HEAD
=======
# Fixed 60-question set created by rag/scripts/prepare_manual_eval.py.
EVAL_SET="$PROJECT_ROOT/rag/data/manual_eval_60_aligned"

>>>>>>> origin/intent
hostname
nvidia-smi

python - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("No usable CUDA GPU in this allocation.")
print("GPU:", torch.cuda.get_device_name(0), flush=True)
PY

python -u scripts/train_intent_ablation.py \
  --dataset data/insurance_intent.csv \
<<<<<<< HEAD
  --exclude-queries data/final_rag_queries.jsonl \
=======
  --exclude-queries "$EVAL_SET/model_inputs.jsonl" \
>>>>>>> origin/intent
  --output-dir "results/domains_${LOSS}_seed549" \
  --loss "$LOSS" \
  --seed 549 \
  --max-length 512 \
  --train-batch-size 16 \
  --eval-batch-size 32

python scripts/evaluate_intents.py \
<<<<<<< HEAD
  --run-dir "results/domains_${LOSS}_seed549"
=======
  --run-dir "results/domains_${LOSS}_seed549"

python scripts/predict_insuranceqa.py \
  --run-dir "results/domains_${LOSS}_seed549" \
  --queries "$EVAL_SET/evaluation_queries.jsonl" \
  --output-dir "results/domains_${LOSS}_seed549_insuranceqa60"

python scripts/evaluate_intents.py \
  --run-dir "results/domains_${LOSS}_seed549_insuranceqa60"
>>>>>>> origin/intent
