#!/bin/bash
# ImageNet-val accuracy over time of saved checkpoints, with neuralign/eval_imagenet.py (forward only).
# All arguments go to eval_imagenet.py; paths are relative to CordsNet/ (where the job runs).
# Full val set: ~20-30 min per checkpoint; --subsample 5 (10,000 images, all classes): ~5 min.
#   cd CordsNet/Round5/slurm
#   sbatch --partition=h200_cds,h200_public,a100_cds eval_imagenet.sbatch \
#       --runs Round5/outputs/warmup/control Round5/outputs/warmup/multi3_w1each Round5/outputs/warmup/multi3_w0p33each \
#       --epochs 1 2 3 4 5 --subsample 5 --pretrained --out_dir Round5/outputs/warmup/imagenet_val

#SBATCH --job-name=r5_imagenet
#SBATCH --account=torch_pr_628_cds
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
#SBATCH --output=/scratch/wz2723/cordsnet_runs/slurm_logs/%x_%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=wz2723@nyu.edu

set -euo pipefail
REPO=/scratch/wz2723/dynvision/DynVision
OVERLAY=/scratch/wz2723/dynvision/overlay-15GB-500K.ext3
IMAGENET_VAL=/projects/work/public/ml-datasets/imagenet/imagenet-val.sqf   # mounted at /imagenet/val
SIF=/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif
EXTRA="$*"
SCRIPT=${SCRIPT:-"-m neuralign.eval_imagenet"}   # feedback runs: SCRIPT=Round5/feedback/eval_imagenet.py

echo "==== START $(date)  job ${SLURM_JOB_ID} on $(hostname)"
echo "extra: ${EXTRA}  code: $(git -C "$REPO" rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv
singularity exec --nv --overlay "$OVERLAY:ro" --overlay "$IMAGENET_VAL:ro" "$SIF" /bin/bash -c "
set -euo pipefail
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate dynvision
cd '$REPO/CordsNet'
python -u $SCRIPT --num_workers ${SLURM_CPUS_PER_TASK} $EXTRA
"
echo "==== DONE $(date)"
