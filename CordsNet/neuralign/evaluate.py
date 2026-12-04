"""
Evaluation on the val split (epoch 0 and after every training epoch).

evaluate_cka (from Round1/core/evaluate.py): one day per batch, all layers x areas x 20 bins, three
CKA estimators (CKA_0, CKA_S, CKA_C); per batch and pooled over batches (numerators and
denominators averaged over batches, then one ratio). Also, for the ImageNet head, the CE against
the cache's pseudo-labels at every step and the top-5 classes of every image at every step.

things_eval (from Round4/core4/evaluate4.py): THINGS head on every val image once (batches of 64
without the day constraint, classification only): top-1 / top-5 at every stimulus step, weighted
CE (steps 70-99).

evaluate_epoch: both, on data.eval_batches (every val image; a day's last batch filled).
"""
import warnings

import numpy as np
import torch

from .cka import cka_all, h_cross, h_self, moments
from .data import eval_batches
from .losses import ce_per_step, ce_weights, weighted_ce
from .recording import N_BINS, BinRecorder

ESTIMATORS = ["CKA_0", "CKA_S", "CKA_C"]


@torch.no_grad()
def evaluate_cka(model, cache, layers, areas, batches, n_steps=100, ce_steps=(70, 100), log=print, out_slice=None):
    """CKA of every layer with every area in every bin, on the given batches (list of (day,
    row_indices), from data.eval_batches; batches may differ in size).
    out_slice: model outputs used for the pseudo-label CE and the top-5 (the ImageNet head)."""
    nb, nl, na = len(batches), len(layers), len(areas)
    h_num = np.full((nb, nl, na, N_BINS, 2), np.nan)
    h_den_model = np.full((nb, nl, N_BINS, 3), np.nan)
    h_den_neural = np.full((nb, na, N_BINS, 3), np.nan)
    cka_batch = np.full((nb, nl, na, N_BINS, 3), np.nan)
    timecourse = np.zeros((nl, N_BINS))
    ce_t = np.zeros(n_steps)
    eval_rows = np.concatenate([rows for _, rows in batches]) if batches else np.zeros(0, dtype=int)
    top5 = np.zeros((len(eval_rows), n_steps, 5), dtype=np.int16)     # (image, step, rank), order of eval_rows
    start = np.cumsum([0] + [len(rows) for _, rows in batches])

    was_training = model.training
    model.eval()
    rec = BinRecorder(model, layers, steps_per_bin=n_steps // N_BINS)
    try:
        for b, (day, rows) in enumerate(batches):
            rows_t = torch.as_tensor(rows, device=cache.device)
            rec.reset()
            x = cache.images_for(rows_t)
            logits = model(x.unsqueeze(1).expand(-1, n_steps, -1, -1, -1))
            if out_slice is not None:
                logits = logits[..., out_slice]
            rec.check_complete(n_steps)
            ce_t += ce_per_step(logits, cache.pseudo_label[rows_t]).cpu().numpy() / nb
            top5[start[b]:start[b + 1]] = logits.float().topk(5, dim=-1).indices.cpu().numpy()

            for k in range(N_BINS):
                hy = {}
                for j, area in enumerate(areas):
                    my = moments(cache.neural[area][rows_t, k])
                    hy[area] = (my, h_self(my))
                    h_den_neural[b, j, k] = [float(v) for v in hy[area][1]]
                for i, name in enumerate(layers):
                    a = rec.bins[name][k]
                    mx = moments(a)
                    hx = h_self(mx)
                    h_den_model[b, i, k] = [float(v) for v in hx]
                    timecourse[i, k] += float(a.mean()) / nb
                    for j, area in enumerate(areas):
                        my, hyy = hy[area]
                        h_num[b, i, j, k] = [float(v) for v in h_cross(mx, my)]
                        cka_batch[b, i, j, k] = [float(v) for v in cka_all(mx, my, hx, hyy)]
            if (b + 1) % 10 == 0 or b + 1 == nb:
                log(f"    eval batch {b + 1}/{nb}")
    finally:
        rec.detach()
        model.train(was_training)

    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cka_mean = np.nanmean(cka_batch, axis=0)
        undefined = np.isnan(cka_batch).all(axis=0)
        num, dm, dn = h_num.mean(0), h_den_model.mean(0), h_den_neural.mean(0)
        cka_pooled = np.stack([
            num[..., 0] / np.sqrt(dm[:, None, :, 0] * dn[None, :, :, 0]),
            num[..., 1] / np.sqrt(dm[:, None, :, 1] * dn[None, :, :, 1]),
            num[..., 1] / np.sqrt(dm[:, None, :, 2] * dn[None, :, :, 2]),
        ], axis=-1)
        cka_pooled[undefined] = np.nan

    w = ce_weights(ce_steps[1] - ce_steps[0]).numpy()
    return {
        "cka_batch": cka_batch, "cka_mean": cka_mean, "cka_pooled": cka_pooled,
        "h_num": h_num, "h_den_model": h_den_model, "h_den_neural": h_den_neural,
        "model_timecourse": timecourse, "batch_day": np.array([d for d, _ in batches]),
        "ce_per_step": ce_t, "ce_weighted": float((w * ce_t[ce_steps[0]:ce_steps[1]]).sum()),
        "top5": top5, "eval_rows": eval_rows,
        "layers": np.array(layers), "areas": np.array(areas), "estimators": np.array(ESTIMATORS),
        "bin_start_ms": np.arange(N_BINS) * 10,
    }


@torch.no_grad()
def things_eval(model, cache, things_lab, things_slice, splits=("val",), batch_size=64, n_steps=100, ce_steps=(70, 100)):
    rows = np.where(np.isin(cache.split, list(splits)))[0]
    top5 = np.zeros((len(rows), n_steps, 5), dtype=np.int16)
    ce_sum = 0.0
    was_training = model.training
    model.eval()
    rec = BinRecorder(model, [], steps_per_bin=n_steps // N_BINS)   # records nothing; keeps DynVision from storing responses
    try:
        for i in range(0, len(rows), batch_size):
            r = torch.as_tensor(rows[i:i + batch_size], device=cache.device)
            rec.reset()
            logits = model(cache.images_for(r).unsqueeze(1).expand(-1, n_steps, -1, -1, -1))[..., things_slice]
            top5[i:i + len(r)] = logits.float().topk(5, dim=-1).indices.cpu().numpy()
            ce_sum += float(weighted_ce(logits, things_lab[r], *ce_steps)) * len(r)
    finally:
        rec.detach()
        model.train(was_training)
    lab = things_lab.cpu().numpy()[rows]
    hit1 = top5[:, :, 0] == lab[:, None]
    hit5 = (top5 == lab[:, None, None]).any(-1)
    return {"rows": rows, "top5": top5, "label": lab, "top1_t": hit1.mean(0), "top5_t": hit5.mean(0),
            "ce": ce_sum / len(rows)}


def evaluate_epoch(model, heads, cache, things_lab, ev, n_steps, ce_steps, log=print):
    """Returns (arrays to save, dict of summary numbers)."""
    batches = eval_batches(cache, ev["splits"], ev["batch_size"], ev["seed"])
    r = evaluate_cka(model, cache, ev["layers"], ev["areas"], batches, n_steps, ce_steps, log=log, out_slice=heads.imagenet)
    th = things_eval(model, cache, things_lab, heads.things, tuple(ev["splits"]), ev["batch_size"], n_steps, ce_steps)
    arrays = {**r, "batch_size": np.array([len(b) for _, b in batches]),
              **{f"things_head_{k}": v for k, v in th.items()}}
    summary = {"things_top1": float(th["top1_t"][-1]), "things_top5": float(th["top5_t"][-1]),
               "things_ce": th["ce"], "things_n": len(th["rows"]), "cka_batches": len(batches)}
    return arrays, summary
