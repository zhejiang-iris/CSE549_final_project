#!/bin/bash
#SBATCH --job-name=acid-ablation
#SBATCH --account=si650f26_class
#SBATCH --partition=spgpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/ablation-%j.out
#SBATCH --error=slurm_logs/ablation-%j.err

set -eo pipefail

LOSS=${1:?Supply ce or focal_cb}
SEED=${2:-42}

module load python3.11-anaconda/2024.02
cd "$HOME/intent"
source .venv-baseline/bin/activate

GL_SCRATCH=$(cat scratch_path.txt)
export HF_HOME="$GL_SCRATCH/huggingface"
export TOKENIZERS_PARALLELISM=false

python -u scripts/train_intent_ablation.py \
  --data-dir data/intent_grasp/raw_data/acid \
  --output-dir "results/acid_${LOSS}_seed${SEED}" \
  --loss "$LOSS" \
  --seed "$SEED"