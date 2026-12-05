#!/bin/bash
# Inputs for Round5/analysis/plot_round5_feedback.ipynb that the training outputs do not hold:
# feedback weights per checkpoint (-> <run>/feedback_weights.csv) and the monkey time course on val
# (Round5/analysis/prepare_feedback_plots.py). CPU work, about a minute; the GPU is only requested
# because the partitions are GPU partitions, so use whichever is free.
#   cd CordsNet/Round5/slurm && sbatch --partition=l40s_public,a100_cds,h200_public prepare_plots.sbatch \
#       --runs Round5/outputs/feedback/control Round5/outputs/feedback/multi3_w1each \
#       --neural_out Round5/outputs/feedback/neural_timecourse_val.npz

#SBATCH --job-name=r5_prepare_plots
#SBATCH --account=torch_pr_628_cds
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/wz2723/cordsnet_runs/slurm_logs/%x_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=wz2723@nyu.edu

set -euo pipefail
REPO=/scratch/wz2723/dynvision/DynVision
OVERLAY=/scratch/wz2723/dynvision/overlay-15GB-500K.ext3
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
EXTRA="$*"

echo "==== START $(date)  job ${SLURM_JOB_ID} on $(hostname)  code $(git -C "$REPO" rev-parse --short HEAD)"
singularity exec --overlay "$OVERLAY:ro" "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate dynvision
cd '$REPO/CordsNet'
python -u Round5/analysis/prepare_feedback_plots.py $EXTRA
"
echo "==== DONE $(date)"
