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

## Feedback (second line of Round 5)

In every model so far, per-bin CKA peaks early and then declines over time (V1 after ~55 ms, V4 after
~60 ms, IT after ~100 ms), already in the pretrained model. DynVision's CordsNet has no top-down
feedback. `feedback/fbmodel.py` adds two connections with DynVision's Feedback module:
layer8 -> layer6 (IT -> V4) and layer6 -> layer2 (V4 -> V1): the source layer's output 10 ms earlier,
1x1 convolution + upsampling, added to the target layer's input. The weights start at 0, so the
model starts exactly as the pretrained one (checked: identical epoch-0 evaluation); 147,456 new
parameters. Configs `configs/feedback/` (control and 3 areas x 1), learning rate as Round 4, so the
Round 4 runs are the direct baseline. `feedback/train.py`, `memtest.py`, `eval_imagenet.py` run the
neuralign scripts with this model (neuralign itself is unchanged; the feedback model moves there if
it proves useful).

Feedback steps: memory test first (`sbatch memtest.sbatch`; Round 4 used 141.8 of 150 GB at batch 96),
then `EXPERIMENTS=feedback bash submit_round5.sh`. ImageNet-val: as below, with
`Round5/feedback/eval_imagenet.py` (set `SCRIPT` in eval_imagenet.sbatch or run it directly).

Feedback plots: `analysis/plot_round5_feedback.ipynb` (feedback runs vs their baseline: Round 4, or
Round 5 warmup if the feedback runs use the warmup; set `BASELINE` in the first code cell). Most of it
reads the training outputs (`val_metrics.csv`, `eval/epoch_XXX.npz`); two extra inputs come from
`analysis/prepare_feedback_plots.py` (CPU, about a minute), after the feedback runs:
```bash
cd /scratch/wz2723/dynvision/DynVision/CordsNet/Round5/slurm
sbatch --partition=l40s_public,a100_cds,h200_public prepare_plots.sbatch \
    --runs Round5/outputs/feedback/control Round5/outputs/feedback/multi3_w1each \
    --neural_out Round5/outputs/feedback/neural_timecourse_val.npz
```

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
