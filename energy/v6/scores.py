"""Fixed decisions, separate clinical-free metrics, paired whole-person uncertainty."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from ..metrics import weights


def per_student(ids, y, p):
    if not len(ids) or not np.all(np.isfinite(p)) or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Empty or invalid probabilities")
    f = pd.DataFrame(dict(pid=ids, y=y, p=p, brier=(p - y) ** 2))
    by = f.groupby("pid", sort=True)
    positives = by.y.sum()
    pairs = positives * (by.size() - positives)
    scores = (by.p.rank(method="average") * y).groupby(f.pid).sum()
    auc = (scores - positives * (positives + 1) / 2) / pairs.mask(pairs == 0)
    return pd.DataFrame(dict(auc=auc, brier=by.brier.mean()))


def quick(ids, y, p):
    people = per_student(ids, y, p)
    return float(people.auc.mean()), float(people.brier.mean())


def compare(ids, y, a, b):
    """Gain in within-person ranking; cost in Brier. Conditional on saved fits."""
    d = per_student(ids, y, b) - per_student(ids, y, a)
    out = {}
    for k in ("auc", "brier"):
        vals = d[k].dropna().to_numpy()
        if len(vals) < 2:
            raise ValueError("Too few people")
        draws = np.random.default_rng(42).choice(vals, size=(2000, len(vals)), replace=True)
        lo, hi = np.quantile(draws.mean(axis=1), [0.025, 0.975])
        out.update(
            {
                k + ("_gain" if k == "auc" else "_cost"): float(vals.mean()),
                k + "_lo": float(lo),
                k + "_hi": float(hi),
                "n_" + k: len(vals),
            }
        )
    return out


def _mean(condition, mask):
    return float(condition[mask].mean()) if mask.any() else np.nan


def summary(ids, y, turns, p, budget):
    """The 40% alert rule is fixed. Budget thresholds were set inside training."""
    m = per_student(ids, y, p)
    w = weights(ids)
    truth, alert, limited = y == 1, p >= 0.4, p >= budget
    correct = truth == alert
    bins = np.minimum(9, (p * 10).astype(int))
    ece = np.abs(np.bincount(bins, weights=w * (p - y), minlength=10)).sum()
    pc = p.clip(1e-7, 1 - 1e-7)
    switch = weights(ids[turns]) @ alert[turns] if turns.any() else np.nan
    return dict(
        people=len(m),
        pairs=len(y),
        low=int(y.sum()),
        rate=float(w @ y),
        auc_students=int(m.auc.notna().sum()),
        within_auc=float(m.auc.mean()),
        brier=float(m.brier.mean()),
        brier_day=float(np.mean((p - y) ** 2)),
        ece=float(ece),
        log_loss=float(-w @ (y * np.log(pc) + (1 - y) * np.log1p(-pc))),
        ap=float(average_precision_score(y, p, sample_weight=w)),
        bias=float(w @ (p - y)),
        accuracy=float(w @ correct),
        accuracy_day=float(correct.mean()),
        alert_rate=float(alert.mean()),
        recall=_mean(alert, truth),
        precision=_mean(truth, alert),
        tp=int((truth & alert).sum()),
        fn=int((truth & ~alert).sum()),
        fp=int((~truth & alert).sum()),
        tn=int((~truth & ~alert).sum()),
        new_days=int(turns.sum()),
        hits=int(alert[turns].sum()),
        new_recall=_mean(alert, turns),
        new_recall_person=float(switch),
        budget_rate=float(limited.mean()),
        budget_recall=_mean(limited, truth),
        budget_new_recall=_mean(limited, turns),
        budget_alerts=int(limited.sum()),
    )
