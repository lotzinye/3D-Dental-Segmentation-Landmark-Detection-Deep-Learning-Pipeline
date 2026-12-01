#!/bin/bash
# ============================================================================
# TC1 (NTU CCDS GPU Cluster) — Stage-1 Segmentation Training
#
# Target: single 6-hour job finishes all 100 epochs on V100 (32 GB).
#
# Estimated wall time with V100 + AMP + random sampling + preload:
#   ~40 s/epoch × 100 epochs ≈ 1.1 h  (well inside 6h limit)
#
# Usage:
#   1. Run setup_env.sh once to create the conda env.
#   2. Generate splits:  python splits/make_splits.py --data-root $DATA_ROOT
#   3. Submit: sbatch slurm/train_seg.sh
#   4. Monitor: squeue -u $USER  /  tail -f logs/seg_*.out
#   5. Evaluate when done: sbatch slurm/eval_seg.sh
# ============================================================================

#SBATCH --job-name=teeth_seg
#SBATCH --partition=UGGPU-TC1
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=20G
#SBATCH --time=360
#SBATCH --output=logs/seg_%j.out
#SBATCH --error=logs/seg_%j.err

# ---- User configuration — edit these two lines --------------------------
CONDA_ENV="teeth_env"
DATA_ROOT="/tc1home/FYP/lotz0001/data/teeth3ds"
# -------------------------------------------------------------------------

set -e
mkdir -p logs checkpoints/seg

echo "====================================================="
echo "Job ID  : $SLURM_JOB_ID"
echo "Node    : $(hostname)"
echo "Start   : $(date)"
module load cuda/12.9
echo "CUDA    : $(nvcc --version 2>&1 | head -1)"
echo "GPU     : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "====================================================="

module load anaconda
source activate "$CONDA_ENV"

# Navigate to simple_pipeline directory
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

python train_seg.py \
    --data-root    "$DATA_ROOT"            \
    --train-split  splits/train.txt        \
    --val-split    splits/val.txt          \
    --ckpt-dir     checkpoints/seg         \
    --epochs       100                     \
    --batch-size   16                      \
    --npoints      10000                   \
    --lr           1e-3                    \
    --weight-decay 1e-4                    \
    --num-workers  8                       \
    --t0           20                      \
    --patience     15                      \
    --sampling     random                  \
    --resume

echo "====================================================="
echo "End     : $(date)"
echo "====================================================="
