#!/bin/bash
# Round 5 training on one GPU (ImageNet train mounted at /imagenet/train), with neuralign/train.py.
# Resumes from <output_dir>/checkpoints/last.pt if present, so the same command can be chained (see submit_round5.sh).
#   cd CordsNet/Round5/slurm && sbatch --partition=h200_cds,h200_public train.sbatch Round5/configs/warmup/control.yaml [extra train.py arguments]
# The config path is relative to CordsNet/ (where the job runs). Batch 96 needs an H200 (~142 GB).
# Feedback runs: TRAIN=Round5/feedback/train.py sbatch ... train.sbatch Round5/configs/feedback/<config>.yaml

#SBATCH --job-name=r5_train
#SBATCH --account=torch_pr_628_cds
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/wz2723/cordsnet_runs/slurm_logs/%x_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=wz2723@nyu.edu

set -euo pipefail
REPO=/scratch/wz2723/dynvision/DynVision
OVERLAY=/scratch/wz2723/dynvision/overlay-15GB-500K.ext3
IMAGENET_TRAIN=/projects/work/public/ml-datasets/imagenet/imagenet-train.sqf   # mounted at /imagenet/train
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
CONFIG=$1
TRAIN=${TRAIN:-"-m neuralign.train"}         # or Round5/feedback/train.py
shift
EXTRA="$*"

echo "==== START $(date)  job ${SLURM_JOB_ID} on $(hostname)"
echo "train: ${TRAIN}  config: ${CONFIG}  extra: ${EXTRA}  code: $(git -C "$REPO" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv
singularity exec --nv --overlay "$OVERLAY:ro" --overlay "$IMAGENET_TRAIN:ro" "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate dynvision
cd '$REPO/CordsNet'
python -u $TRAIN --config '$CONFIG' --num_workers 8 $EXTRA
"
echo "==== DONE $(date)"
