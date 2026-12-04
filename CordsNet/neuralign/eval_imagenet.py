"""
ImageNet-val accuracy over time of saved checkpoints (ImageNet head only, outputs 0-999).
(From Round3/imagenet/eval_imagenet.py, Round 4 path, for runs trained with neuralign/train.py.)

Preprocessing as in CordsNet's own ImageNet evaluation: Resize(256) + CenterCrop(224),
ImageNet normalization (the paper's Table 1 reports 57.90% top-1 for R8 on ImageNet val).
Images are read with torchvision ImageFolder from the 1000 synset folders of --imagenet_val
(imagenet-val.sqf mounted into the container); the folder order is checked against CordsNet's
class order (prepare_images/imagenet_wnids.json).

The model sees each image for n_timesteps stimulus steps after the idle steps (as in training);
the top-5 classes are stored at every stimulus step, so accuracy over time can be plotted.

--subsample k: every k-th image of the val set (all 1000 classes, 50 / k images per class), e.g.
k = 5 -> 10,000 images, for quick checks of many checkpoints. Output names get "_sub<k>".

Output, one file per checkpoint: <out_dir>/<run name>_epochXXX[_sub<k>].npz
  top5      (N, T, 5) int16   top-5 ImageNet classes per image and stimulus step
  label     (N,) int16        true class of each image
  top1_t, top5_t   (T,)       accuracy at every step
  time_ms   (T,)              end of each 2 ms step after image onset
  checkpoint, epoch           weights used ("pretrained" = the original checkpoint)
A file that already exists is skipped (rerun the job to finish after a timeout).

Usage (from CordsNet/; command-line paths are relative to the working directory, paths inside
configs relative to the repository root; GPU job with ImageNet val mounted):
  python -m neuralign.eval_imagenet --runs Round5/outputs/warmup/control Round5/outputs/warmup/multi3_w1each \
      --epochs 1 2 3 4 5 10 15 20 --out_dir Round5/outputs/imagenet_val
  python -m neuralign.eval_imagenet --runs <run dir> --pretrained --epochs 20 --subsample 5 --out_dir <dir>
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.transforms import v2

from .imagenet import IMAGENET_MEAN, IMAGENET_STD
from .model import build_cordsnet_things
from .recording import N_BINS, BinRecorder

CORDSNET_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CORDSNET_DIR.parent


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run directories (with config_used.yaml and checkpoints/)")
    ap.add_argument("--epochs", type=int, nargs="+", default=[5, 10, 15, 20])
    ap.add_argument("--pretrained", action="store_true", help="also evaluate the pretrained model (epoch 0)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--subsample", type=int, default=1, help="every k-th val image (1 = all 50,000)")
    ap.add_argument("--imagenet_val", default="/imagenet/val")
    ap.add_argument("--wnids", default="CordsNet/prepare_images/imagenet_wnids.json")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--max_batches", type=int, default=None, help="only for quick checks")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    log = lambda s: print(f"[{datetime.now():%H:%M:%S}] {s}", flush=True)  # noqa: E731
    device = torch.device(args.device)
    out_dir = Path(args.out_dir).resolve()                                # command-line paths: relative to the working directory
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_sub{args.subsample}" if args.subsample > 1 else ""

    # ---- model settings: identical for every run; jobs = (output name, checkpoint, epoch) ----
    runs = [Path(r).resolve() for r in args.runs]
    cfg_model = yaml.safe_load(open(runs[0] / "config_used.yaml"))["model"]
    jobs = [(f"pretrained{suffix}", None, 0)] if args.pretrained else []
    for run in runs:
        c = yaml.safe_load(open(run / "config_used.yaml"))["model"]
        assert c == cfg_model, f"{run.name}: model settings differ from {runs[0].name}"
        jobs += [(f"{run.name}_epoch{e:03d}{suffix}", run / "checkpoints" / f"epoch_{e:03d}.pt", e) for e in args.epochs]

    # ---- data ----
    tf = v2.Compose([
        v2.Resize(256, antialias=True),
        v2.CenterCrop(224),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    ds = ImageFolder(args.imagenet_val, transform=tf)
    wnids = [d["wnid"] for d in json.load(open(resolve(args.wnids)))]
    assert ds.classes == wnids, "ImageNet folder order differs from CordsNet's class order"
    idx = np.arange(0, len(ds), args.subsample)
    data = Subset(ds, idx.tolist()) if args.subsample > 1 else ds
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
    n_batches = len(loader) if args.max_batches is None else min(args.max_batches, len(loader))
    n_img = min(len(data), n_batches * args.batch_size)
    labels = np.array([ds.targets[i] for i in idx[:n_img]], dtype=np.int16)
    log(f"{len(ds)} images in {args.imagenet_val}; evaluating {n_img} ({n_batches} batches, every {args.subsample}. image)")

    # ---- model (built once; weights swapped per checkpoint) ----
    ckpt_path = resolve(cfg_model["checkpoint"])
    mk = {k: v for k, v in cfg_model.items() if k not in ("checkpoint", "things_head")}
    model, heads, info = build_cordsnet_things(ckpt_path, resolve(cfg_model["things_head"]), trainable=False, **mk)
    model = model.to(device).eval()
    pretrained_state = {k: v.clone() for k, v in model.state_dict().items()}
    n_t, dt = info["model_kwargs"]["n_timesteps"], info["model_kwargs"]["dt"]
    # Without this wrapper DynVision copies every layer's activity at every step to CPU memory.
    rec = BinRecorder(model, [], steps_per_bin=max(1, n_t // N_BINS))

    for name, ckpt, epoch in jobs:
        path = out_dir / f"{name}.npz"
        if path.exists():
            log(f"{name}: {path} exists, skipped")
            continue
        if ckpt is None:
            model.load_state_dict(pretrained_state)
            ckpt = f"pretrained ({ckpt_path})"
        else:
            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            ckpt = str(ckpt)
        model.eval()

        t0 = time.time()
        top5 = np.zeros((n_img, n_t, 5), dtype=np.int16)
        start = 0
        with torch.no_grad():
            for b, (x, _) in enumerate(loader):
                if b == n_batches:
                    break
                rec.reset()
                x = x.to(device, non_blocking=True)
                logits = model(x.unsqueeze(1).expand(-1, n_t, -1, -1, -1))[..., heads.imagenet]   # (B, T, 1000)
                top5[start:start + len(x)] = logits.topk(5, dim=-1).indices.cpu().numpy()
                start += len(x)
                if (b + 1) % 100 == 0 or b + 1 == n_batches:
                    log(f"  {name} batch {b + 1}/{n_batches}")
        assert start == n_img

        hit1 = top5[:, :, 0] == labels[:, None]                                         # (N, T)
        hit5 = (top5 == labels[:, None, None]).any(-1)
        np.savez(path, top5=top5, label=labels, top1_t=hit1.mean(0), top5_t=hit5.mean(0),
                 time_ms=(np.arange(n_t) + 1) * dt, checkpoint=ckpt, epoch=epoch, subsample=args.subsample,
                 preprocessing="Resize(256) + CenterCrop(224), ImageNet normalization")
        log(f"{name}: last-step top-1 {hit1[:, -1].mean():.4f}, top-5 {hit5[:, -1].mean():.4f} "
            f"({time.time() - t0:.0f}s) -> {path}")
    rec.detach()


if __name__ == "__main__":
    main()
