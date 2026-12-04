# neuralign

Shared code for fine-tuning CordsNet-R8 (DynVision) on object recognition while aligning its
layers to neural activity (TVSD; V1, V4, IT) with time-resolved CKA. Used from Round 5 on; each
round keeps only its own configs, Slurm scripts and analysis notebooks in `CordsNet/RoundN/`.
Rounds 1-4 are unchanged and keep using their own code.

## Modules

| file | what it does | taken from |
|---|---|---|
| `model.py` | `build_cordsnet`: DynVision's CordsNet-R8 from the authors' checkpoint, every tensor verified. `build_cordsnet_things`: same model with ImageNet head (outputs 0-999) + THINGS head (outputs 1000-2853) and a `heads` object (output slices, THINGS class order, concept name -> label) | `common/cordsnet_model.py`, `common/cordsnet_things.py` |
| `data.py` | `Cache`: the offline THINGS cache (images, binned z-scored neural data, metadata) on the GPU. `train_batches` / `eval_batches`: one recording day per batch, every image used every epoch, a day's last batch filled with other images of that day | `Round1/core/data.py`, `Round4/core4/batches.py` |
| `imagenet.py` | ImageNet training images with CordsNet's own augmentation, seeded order | `Round3/lib/imagenet_data.py` |
| `recording.py` | `BinRecorder`: layer activity per 10 ms bin, only the layers and bins needed; idle steps without gradients (keeps DynVision from storing every response) | `Round1/core/recording.py` |
| `cka.py` | CKA estimators: CKA_0 (plug-in), CKA_S (Song, unbiased), CKA_C | `Round1/cka_estimators.py` |
| `losses.py` | CordsNet's weighted CE over steps 70-99; CKA_S per bin; CKA loss mean log(1 - CKA_S); alignment targets from the config | `Round1/core/losses.py` |
| `evaluate.py` | Per-epoch evaluation on val: CKA of every layer with every area in every bin; THINGS head top-1 / top-5 / CE | `Round1/core/evaluate.py`, `Round4/core4/evaluate4.py` |
| `train.py` | Training script (see its docstring for the loss, the step and the outputs). Optional settings, off by default: `train.warmup_epochs` (linear learning-rate warmup), `train.save_epochs` (checkpoints at given epochs), `eval.within_epoch` (THINGS val inside epochs) | `Round4/train/train.py` |
| `memtest.py` | Peak GPU memory and seconds per step for given batch sizes | `Round4/train/memtest.py` |
| `eval_imagenet.py` | ImageNet-val accuracy over time of saved checkpoints; `--subsample k` for every k-th image | `Round3/imagenet/eval_imagenet.py` |

The code was moved, not rewritten: without the optional settings, `train.py` reproduces Round 4's
training exactly (all logged numbers and evaluation arrays identical, checked on test data), and the
within-epoch evaluation does not change the training (checked the same way).

## How to run

Run from `CordsNet/` as modules, so the package imports work:

```bash
cd CordsNet
python -m neuralign.train --config Round5/configs/control.yaml
python -m neuralign.memtest --config Round5/configs/multi3_w1each.yaml --batch_sizes 96 --out memtest.json
python -m neuralign.eval_imagenet --runs Round5/outputs/<run> --epochs 5 10 15 20 --out_dir Round5/outputs/imagenet_val
```

Paths inside configs are relative to the repository root (e.g. `CordsNet/checkpoints/cordsnetr8.pth`);
paths given on the command line are relative to the working directory. Requirements: DynVision
installed in the environment, PyTorch, torchvision, PyYAML.

## One-time preparation (not in the package)

These run once and stay where they are: the data split (`Round1/make_split.py`), the THINGS cache
(`Round1/prepare/build_cache.py`), the THINGS head (`Round3/things_head/extract_features.py`,
`Round4/things_head/train_head.py`, `export_head.py`). See `Round4/PIPELINE.md`.
