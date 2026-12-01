#!/bin/bash
# ============================================================================
# TC1 (NTU CCDS GPU Cluster) — Stage-2 Landmark Detection Training
#
# Target: single 6-hour job finishes training on V100 (32 GB).
#
# Estimated wall time with V100 + AMP + random sampling + preload:
#   ~80 s/epoch × 120 epochs ≈ 2.7 h  (inside 6h; early stopping likely
#   exits earlier at patience=20)
#
# Run this job IN PARALLEL with train_seg.sh — the landmark network uses
# GT FDI labels from _kpt.json directly, so it does NOT depend on the
# segmentation model's output.  Submit both at the same time:
#
#   sbatch slurm/train_seg.sh
#   sbatch slurm/train_landmark.sh
# ============================================================================

#SBATCH --job-name=teeth_lm
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=360
#SBATCH --output=logs/landmark_%j.out
#SBATCH --error=logs/landmark_%j.err

# ---- User configuration — edit these two lines --------------------------
CONDA_ENV="teeth_env"
DATA_ROOT="/tc1home/FYP/lotz0001/data/teeth3ds"
# -------------------------------------------------------------------------

set -e
mkdir -p logs checkpoints/landmark

echo "====================================================="
echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $(hostname)"
echo "Start   : $(date)"
module load cuda/12.9
echo "GPU     : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "====================================================="

module load anaconda
source activate "$CONDA_ENV"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

python train_landmark.py \
    --data-root     "$DATA_ROOT"           \
    --train-split   splits/train.txt       \
    --val-split     splits/val.txt         \
    --ckpt-dir      checkpoints/landmark   \
    --epochs        120                    \
    --batch-size    64                     \
    --npoints       3000                   \
    --lr            1e-3                   \
    --weight-decay  1e-4                   \
    --num-workers   8                      \
    --offset-weight 1.0                    \
    --t0            20                     \
    --patience      20                     \
    --sampling      random                 \
    --resume

echo "====================================================="
echo "End     : $(date)"
echo "====================================================="
