"""
Two small inputs for Round5/analysis/plot_round5_feedback.ipynb that the training outputs do not hold
(CPU only, about a minute; no forward pass through the model).

1. Feedback weights. For every feedback run: the weight of each feedback connection's 1x1 convolution
   in every saved checkpoint (checkpoints/epoch_XXX.pt; epoch 0 is 0 by construction)
   -> <run>/feedback_weights.csv with columns epoch, connection, rms, frobenius, max_abs.
2. Monkey time course. Mean z-scored response of each area over all electrodes and all val images,
   per 10 ms bin (the cache's z-scoring pools the 20 bins, so the time course is kept)
   -> --neural_out (.npz): areas, bin_start_ms, mean (areas x 20), days, per_day (areas x days x 20).

The cache is the one in the first run's config_used.yaml (or --cache).

Run from CordsNet/ (command-line paths relative to the working directory, config paths relative to
the repository root):
  python Round5/analysis/prepare_feedback_plots.py \
      --runs Round5/outputs/feedback/control Round5/outputs/feedback/multi3_w1each \
      --neural_out Round5/outputs/feedback/neural_timecourse_val.npz
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[3]          # CordsNet/Round5/analysis/ -> repository root
KEY = re.compile(r"^addfeedback_(layer\d+)\.conv\.weight$")


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else REPO / p


def feedback_weights(run):
    """Rows (epoch, connection, rms, frobenius, max_abs) from the run's epoch checkpoints."""
    cfg = yaml.safe_load(open(run / "config_used.yaml"))
    source = {tgt: src for src, tgt in cfg["model"].get("feedback_connections") or []}
    assert source, f"{run}: no feedback_connections in config_used.yaml"
    ckpts = sorted((run / "checkpoints").glob("epoch_*.pt"))
    assert ckpts, f"{run}: no checkpoints/epoch_XXX.pt"
    rows = [{"epoch": 0, "connection": f"{s}->{t}", "rms": 0.0, "frobenius": 0.0, "max_abs": 0.0} for t, s in source.items()]
    for path in ckpts:
        epoch = int(path.stem.split("_")[1])
        sd = torch.load(path, map_location="cpu", weights_only=True)
        found = 0
        for key, w in sd.items():
            m = KEY.match(key)
            if m:
                w = w.float()
                rows.append({"epoch": epoch, "connection": f"{source[m.group(1)]}->{m.group(1)}",
                             "rms": float(w.pow(2).mean().sqrt()), "frobenius": float(w.norm()),
                             "max_abs": float(w.abs().max())})
                found += 1
        assert found == len(source), f"{path}: {found} feedback weights, expected {len(source)}"
    return rows


def neural_timecourse(cache_dir):
    meta = np.load(cache_dir / "meta.npz")
    rows = np.where(meta["split"] == "val")[0]
    day = meta["day"][rows]
    days = np.unique(day)
    nz = np.load(cache_dir / "neural.npz")
    areas = ["V1", "V4", "IT"]
    mean, per_day = [], []
    for a in areas:
        x = nz[a][rows]                                   # (val images, 20 bins, electrodes), z-scored
        mean.append(np.nanmean(x, axis=(0, 2)))
        per_day.append([np.nanmean(x[day == d], axis=(0, 2)) for d in days])
    return {"areas": np.array(areas), "bin_start_ms": np.arange(20) * 10, "mean": np.array(mean),
            "days": days, "per_day": np.array(per_day), "n_images": np.array(len(rows)),
            "cache_dir": np.array(str(cache_dir))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="feedback run folders")
    ap.add_argument("--neural_out", required=True, help=".npz for the monkey time course")
    ap.add_argument("--cache", default=None, help="cache folder (default: from the first run's config)")
    args = ap.parse_args()
    runs = [Path(r).resolve() for r in args.runs]

    for run in runs:
        rows = feedback_weights(run)
        with open(run / "feedback_weights.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        last = max(r["epoch"] for r in rows)
        print(f"{run.name}: epochs {sorted({r['epoch'] for r in rows})}; at epoch {last}: "
              + ", ".join(f"{r['connection']} rms {r['rms']:.2e}" for r in rows if r["epoch"] == last))

    cache = Path(args.cache).resolve() if args.cache else resolve(yaml.safe_load(open(runs[0] / "config_used.yaml"))["data"]["cache_dir"])
    tc = neural_timecourse(cache)
    out = Path(args.neural_out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **tc)
    print(f"monkey time course ({int(tc['n_images'])} val images, days {tc['days'].tolist()}) -> {out}")


if __name__ == "__main__":
    main()
