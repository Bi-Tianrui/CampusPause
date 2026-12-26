"""Fit only on timely development rows. The diary is immutable elsewhere."""

import numpy as np
import torch
from torch import nn
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

from ..fit import _logit, SEEDS
from ..metrics import weights
from .sleep import AVAIL, MEASURED


def update(base, adjusted, available, consent):
    if (
        base.shape != adjusted.shape
        or available.shape != base.shape
        or available.dtype != bool
        or type(consent) is not bool
    ):
        raise ValueError("Unaligned device update")
    out = base.copy()
    if consent:
        out[available] = adjusted[available]
    return out


def standardise(x, idx):
    fit = x[idx]
    counts = np.isfinite(fit).sum(0)
    center = np.nansum(fit, axis=0) / np.maximum(counts, 1)
    scale = np.sqrt(np.nansum((fit - center) ** 2, axis=0) / np.maximum(counts, 1))
    scale = np.where(scale > 1e-7, scale, 1.0)
    z = np.nan_to_num((x - center) / scale, nan=0.0)
    return z, dict(center=center.tolist(), scale=scale.tolist())


def linear(ids, y, offset, raw, fit, *, C=0.05):
    """Logistic residual with a train-only slope adjustment and free intercept."""
    z, params = standardise(raw, fit)
    design = np.column_stack((np.ones(len(y)), z))
    w = weights(ids[fit]) * len(fit)
    xx, base, labels = design[fit], offset[fit], y[fit]

    def loss(beta):
        s = base + xx @ beta
        nll = w @ (np.logaddexp(0, s) - labels * s)
        g = (w * (expit(s) - labels)) @ xx
        g[1:] += beta[1:] / C
        return nll + (beta[1:] @ beta[1:]) / (2 * C), g

    opt = minimize(
        loss,
        np.zeros(xx.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-12, gtol=1e-7, maxiter=500),
    )
    if not opt.success:
        raise ValueError("Invalid device correction fit")
    return expit(offset + design @ opt.x), dict(params, coefficients=opt.x.tolist())


def _net(ids, y, offset, raw, train, predict):
    """Fixed diagnostic network. Training epochs and width do not use outer results."""
    z, _ = standardise(raw, train)
    x = torch.tensor(z, dtype=torch.float32)
    base = torch.tensor(offset, dtype=torch.float32)
    labels = torch.tensor(y[train], dtype=torch.float32)
    w = torch.tensor(weights(ids[train]) * len(train), dtype=torch.float32)
    preds = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1], 8), nn.ReLU(), nn.Linear(8, 1))
        nn.init.zeros_(net[2].bias)
        nn.init.zeros_(net[2].weight)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)
        generator = torch.Generator().manual_seed(seed)
        ind = torch.from_numpy(train)
        for _ in range(20):
            for b in torch.randperm(len(train), generator=generator).split(128):
                optimizer.zero_grad(set_to_none=True)
                logits = base[ind[b]] + net(x[ind[b]]).reshape(-1)
                loss = nn.functional.binary_cross_entropy_with_logits(
                    logits, labels[b], weight=w[b]
                )
                loss.backward()
                optimizer.step()
        with torch.inference_mode():
            scores = base[predict] + net(x[predict]).reshape(-1)
            preds.append(scores.sigmoid().numpy())
    return np.mean(preds, axis=0, dtype=float)


def neural(ids, y, offset, raw, fit, apply, dates=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if dates is None:
        parts = [(fit[a], fit[b]) for a, b in GroupKFold(3).split(fit, groups=ids[fit])]
    else:
        dates = np.asarray(dates)
        times = np.sort(dates[fit])
        points = [times[int(len(fit) * q)] for q in (0.4, 0.6, 0.8)]
        parts = []
        for j, when in enumerate(points):
            future = dates[fit] >= when
            if j < 2:
                future &= dates[fit] < points[j + 1]
            parts.append((fit[dates[fit] < when], fit[future]))
    oof = np.full(len(y), np.nan)
    for tr, va in parts:
        if len(tr) == 0 or len(va) == 0:
            raise ValueError("Empty training-only wearable split")
        oof[va] = _net(ids, y, offset, raw, tr, va)
    raw_p = _net(ids, y, offset, raw, fit, apply)
    logits = np.zeros(len(y))
    logits[apply] = _logit(raw_p)
    cal = np.flatnonzero(np.isfinite(oof))
    train_logits = logits.copy()
    train_logits[cal] = _logit(oof[cal])
    _, coeff = linear(ids, y, train_logits, train_logits[:, None], cal, C=1.0)
    pred = expit(
        logits
        + coeff["coefficients"][0]
        + coeff["coefficients"][1] * (logits - coeff["center"][0]) / coeff["scale"][0]
    )
    return pred


def corrections(ids, y, base, snapshot, train, val, *, secondary=True, dates=None):
    """base[train] must be the selected diary's inner out-of-fold predictions."""
    known = np.concatenate((train, val))
    if len(known) != len(np.unique(known)) or not ((base[known] >= 0) & (base[known] <= 1)).all():
        raise ValueError("Diary OOF coverage or split error")
    ok = np.zeros(len(base), bool)
    ok[known] = snapshot.ok[known]
    fit = train[ok[train]]
    if not len(fit):
        raise ValueError("No timely records in fitting subset")
    apply = np.flatnonzero(ok)
    offset = np.zeros(len(base))
    offset[apply] = _logit(base[apply])
    out, info = {"diary": base.copy()}, {}
    for key, cols in (("availability", AVAIL), ("values", AVAIL + MEASURED)):
        # Outside the valid branch the correction is identically zero; within
        # that branch the current availability indicator is identically one.
        raw = np.column_stack([offset, snapshot.values[cols].to_numpy(float)])
        q, coeff = linear(ids, y, offset, raw, fit)
        out[key] = update(base, q, ok, True)
        info[key] = dict(coeff, features=["prior_logit", *cols], fit=len(fit))
        if not np.array_equal(update(base, q, ok, False)[known], base[known]):
            raise ValueError("Consent fallback mismatch")
        if secondary:
            q = neural(ids, y, offset, raw, fit, apply, dates)
            out[key + "_nn"] = update(base, q, ok, True)
    for v in out.values():
        absent = known[~ok[known]]
        if not np.array_equal(v[absent], base[absent]):
            raise ValueError("Nonzero correction on unavailable nights")
    return out, info
