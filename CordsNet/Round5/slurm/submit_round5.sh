#!/bin/bash
# Submit Round 5 runs, one GPU job each, in parallel: warmup / lowlr x (control, 3 areas x 1, 3 areas x 1/3),
# feedback x (control, 3 areas x 1) with Round5/feedback/train.py.
# Each run is chained N_JOBS times with afterany: every job resumes from the run's last finished
# epoch (checkpoints/last.pt) and exits at once if all epochs are done.
#
#   bash /scratch/wz2723/dynvision/DynVision/CordsNet/Round5/slurm/submit_round5.sh
#   EXPERIMENTS="warmup" PARTITION=h200_public N_JOBS=3 bash .../submit_round5.sh
#   EXPERIMENTS="feedback" bash .../submit_round5.sh
# Batch 96 needs an H200, so only H200 partitions.
set -euo pipefail
SLURM_DIR=$(cd "$(dirname "$0")" && pwd)
CORDSNET_DIR=$(cd "$SLURM_DIR/../.." && pwd)
cd "$SLURM_DIR"
PARTITION=${PARTITION:-h200_cds,h200_public}
N_JOBS=${N_JOBS:-2}
EXPERIMENTS=${EXPERIMENTS:-"warmup lowlr"}

for EXP in $EXPERIMENTS; do
    NAMES="control multi3_w1each multi3_w0p33each"
    TRAIN="-m neuralign.train"
    if [ "$EXP" = feedback ]; then NAMES="control multi3_w1each"; TRAIN="Round5/feedback/train.py"; fi
    for NAME in $NAMES; do
        CONFIG="Round5/configs/${EXP}/${NAME}.yaml"          # relative to CordsNet/, where the job runs
        [ -f "$CORDSNET_DIR/$CONFIG" ] || { echo "missing $CONFIG"; exit 1; }
        DEP=""
        for i in $(seq 1 "$N_JOBS"); do
            JOB=$(TRAIN="$TRAIN" sbatch --parsable --partition="$PARTITION" --job-name="r5_${EXP}_${NAME}" $DEP train.sbatch "$CONFIG")
            echo "${EXP}/${NAME}: job $JOB ($i of $N_JOBS) on $PARTITION"
            DEP="--dependency=afterany:${JOB}"
        done
    done
done
