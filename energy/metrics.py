"""Diagnostics for fixed out-of-fold probabilities; students are the sampling units."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score


def weights(ids):
    """Each person has mass 1/N regardless of number of records."""
    codes, people = pd.factorize(ids)
    if len(people) == 0 or np.any(codes < 0):
        raise ValueError('Expected a nonempty sample with identified students.')
    return (1 / np.bincount(codes)[codes]) / len(people)


def _person_auc(ids, y, p):
    # Mann-Whitney statistic with 0.5 credit for ties. A student needs both labels.
    values = []
    for idx in pd.Series(ids).groupby(pd.Series(ids), sort=False).indices.values():
        n = y[idx].sum()
        m = len(idx) - n
        if n and m:
            u = rankdata(p[idx]) @ y[idx] - n * (n + 1) / 2
            values.append(u / (n * m))
    return np.mean(values) if values else np.nan, len(values)


def metrics(ids, y, p):
    ids, y, p = np.asarray(ids), np.asarray(y), np.asarray(p, dtype=float)
    if (ids.shape != y.shape or y.shape != p.shape or p.ndim != 1 or
            not np.isin(y, [0, 1]).all() or not ((p >= 0) & (p <= 1)).all()):
        raise ValueError('Invalid target/probability array.')
    w = weights(ids)
    auc, n_auc = _person_auc(ids, y, p)
    pc = p.clip(1e-7, 1-1e-7)
    return dict(people=len(np.unique(ids)), pairs=len(y), low=int(y.sum()), rate=w @ y,
                brier=w @ ((p-y)**2), brier_day=np.mean((p-y)**2), bias=w @ (p-y),
                log_loss=-(w @ (y*np.log(pc) + (1-y)*np.log1p(-pc))),
                ap=average_precision_score(y, p, sample_weight=w) if y.sum() else np.nan,
                within_auc=auc, auc_students=n_auc)


def paired(ids, y, reference, candidate):
    """Positive means that the candidate reduced Brier relative to the reference."""
    delta = (np.asarray(reference)-y)**2 - (np.asarray(candidate)-y)**2
    d = pd.Series(delta).groupby(np.asarray(ids)).mean().to_numpy()
    rng = np.random.default_rng(42)
    draws = rng.choice(d, size=(2000,len(d)), replace=True).mean(axis=1)
    lo, hi = np.quantile(draws, [.025, .975])
    return dict(gain=d.mean(), lower=lo, upper=hi, wins=int((d>1e-12).sum()),
                ties=int((np.abs(d)<=1e-12).sum()), losses=int((d < -1e-12).sum()),
                n_people=len(d), n_pairs=len(y))
