# Round 5: does the early drop in epochs 1-4 come from the learning rate?

In Round 4, every run (control included) lost THINGS val accuracy in the first epochs (0.629 ->
~0.59 by epoch 4, val CE peaking at epoch 2) before recovering, and ImageNet-val accuracy was below
the pretrained model at epoch 5. The training logs show train CE (ImageNet and THINGS) jumping
within the first tens of steps, with a normal gradient norm and an almost constant learning rate.
Round 5 tests two changes to the learning rate, each with Round 4's three configs:

| experiment | learning rate | config folder |
|---|---|---|
| warmup | linear warmup over epoch 1 (194 steps) from 3e-5/194 to 3e-5, then cosine to 0 over the remaining 19 epochs | `configs/warmup/` |
| lowlr | 1e-5 (1/3 of Round 4), cosine to 0, no warmup | `configs/lowlr/` |

Everything else as Round 4 (THINGS head over all 1854 concepts, batch 96, every THINGS image used
every epoch, AdamW wd 0.01, 20 epochs, seed 2723, CKA targets V1-layer2 / V4-layer6 / IT-layer8).
Baseline: the existing Round 4 runs (same val images, same evaluation).

Extra outputs, to see the early epochs in detail:
- `val_within_epoch.csv`: THINGS head on all val images every 25 steps in epochs 1-3, then 3 times per
  epoch (with epoch 0 and the end of every epoch, so it holds the whole curve);
- checkpoints at epochs 1, 2, 3, 4, 5, 10, 15, 20 for ImageNet-val.

Code: everything runs from the shared package `CordsNet/neuralign/` (the new settings
`train.warmup_epochs`, `train.save_epochs`, `eval.within_epoch` are explained in `neuralign/train.py`).
This folder holds only the configs, Slurm scripts and analysis.

## Steps (on Torch)

1. Pilot (about 30 min; checks the new settings on real data):
   ```bash
   cd /scratch/wz2723/dynvision/DynVision/CordsNet/Round5/slurm
   sbatch --partition=h200_cds,h200_public train.sbatch Round5/configs/warmup/multi3_w1each.yaml \
       --epochs 1 --max_steps 60 --output_dir /scratch/wz2723/dynvision/DynVision/CordsNet/Round5/outputs/pilot
   ```
2. All six runs (about 6-7 h each on one H200, in parallel): `bash submit_round5.sh`
3. ImageNet-val, per experiment, e.g. warmup (epochs 1-5 on every 5th val image, then 5-20 on all):
   ```bash
   R=Round5/outputs/warmup
   sbatch --partition=h200_cds,h200_public,a100_cds eval_imagenet.sbatch --runs $R/control $R/multi3_w1each $R/multi3_w0p33each \
       --epochs 1 2 3 4 5 --subsample 5 --pretrained --out_dir $R/imagenet_val
   sbatch --partition=h200_cds,h200_public,a100_cds eval_imagenet.sbatch --runs $R/control $R/multi3_w1each $R/multi3_w0p33each \
       --epochs 5 10 15 20 --out_dir $R/imagenet_val
   ```

## Outputs

`outputs/<experiment>/<config>/`: `val_metrics.csv`, `val_within_epoch.csv`, `train_metrics.csv`,
`eval/epoch_XXX.npz`, `checkpoints/`, `model_card.yaml`; `outputs/<experiment>/imagenet_val/`.
