"""
THINGS data on the GPU and the THINGS batches.

Cache: the offline cache (Round1/prepare/build_cache.py: images as uint8, neural data in 20 bins
of 10 ms z-scored per day and electrode, metadata) is loaded once onto the GPU; a batch is an index
tensor into it, so training never decodes an image. (From Round1/core/data.py.)

Batches (from Round4/core4/batches.py): one recording day per batch (CKA compares the images of
one batch, so they must come from the same day), every image used, every batch full. Per day: the
day's images in random order, cut into batches; if the last batch is not full, it is filled with
images drawn at random (without replacement) from the same day's other batches, so a few images
appear twice in the epoch but never twice in one batch. A day with fewer images than the batch
size gives one smaller batch; a day with fewer than MIN_SIZE (4) images is skipped (the unbiased
CKA_S needs at least 4).

  train_batches  new order every epoch, deterministic in (seed, epoch); the batches of all days are
                 shuffled together. The number of batches per epoch is the same every epoch.
  eval_batches   fixed for a given seed (same every evaluation), days in ascending order.

Same seed -> same batches in every run (control and aligned runs see the same images in the same order).
"""
from pathlib import Path

import numpy as np
import torch

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Cache:
    """The whole Round 1 cache (images, z-scored neural data, labels) on one device.

    Row k of every array = stim_idx k + 1.
    """

    def __init__(self, cache_dir, device, areas=("V1", "V4", "IT")):
        cache_dir = Path(cache_dir)
        meta = np.load(cache_dir / "meta.npz")
        self.stim_idx = meta["stim_idx"]
        self.day = meta["day"]
        self.split = meta["split"]
        self.concept = meta["concept"]
        self.device = device
        self.images = torch.from_numpy(np.load(cache_dir / "images_uint8.npy")).to(device)          # uint8
        self.pseudo_label = torch.from_numpy(meta["pseudo_label"]).to(device)
        nz = np.load(cache_dir / "neural.npz")
        self.neural = {a: torch.from_numpy(nz[a]).to(device) for a in areas}                         # (N, 20, E)
        self.mean, self.std = IMAGENET_MEAN.to(device), IMAGENET_STD.to(device)

    def images_for(self, rows):
        """ImageNet-normalized float images (B, 3, H, W) for row indices (LongTensor on device)."""
        return (self.images[rows].float() / 255.0 - self.mean) / self.std


MIN_SIZE = 4


def day_batches(rows, batch_size, rng):
    """Batches (arrays of row indices) covering every row of one day; see the module docstring."""
    if len(rows) < MIN_SIZE:
        return []
    rows = rng.permutation(rows)
    if len(rows) <= batch_size:
        return [rows]
    n_full = len(rows) // batch_size
    out = [rows[i * batch_size:(i + 1) * batch_size] for i in range(n_full)]
    rest = rows[n_full * batch_size:]
    if len(rest):
        fill = rng.choice(rows[:n_full * batch_size], batch_size - len(rest), replace=False)
        out.append(np.concatenate([rest, fill]))
    return out


def _days(cache, splits):
    return [(d, np.where((cache.day == d) & np.isin(cache.split, splits))[0]) for d in sorted(set(cache.day.tolist()))]


def train_batches(cache, split, batch_size, seed, epoch):
    """List of (day, row_indices) for one training epoch."""
    rng = np.random.default_rng([seed, epoch])
    out = [(d, b) for d, rows in _days(cache, [split]) if len(rows) for b in day_batches(rows, batch_size, rng)]
    return [out[i] for i in rng.permutation(len(out))]


def eval_batches(cache, splits, batch_size, seed):
    """List of (day, row_indices): fixed evaluation batches (days ascending)."""
    rng = np.random.default_rng(seed)
    return [(d, b) for d, rows in _days(cache, list(splits)) if len(rows) for b in day_batches(rows, batch_size, rng)]
