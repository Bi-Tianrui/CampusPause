"""Nested probability stacking and selection. No outer label is read in this file."""

import json
from pathlib import Path
import argparse
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..fit import _logit
from ..metrics import weights
from ..source import canonical
from .acquire import atomic
from .scores import quick
from .train import digest, execute, lock, path_for, read_bank, study_and_splits

ORDER = ("B", "B_week", "A", "A_week", "AH", "AH_week", "rank")


def budget_line(p):
    if not np.isfinite(p).all():
        raise ValueError("Cannot budget with missing probabilities")
    return float(np.quantile(p, 0.7))


def eligible(scores):
    return [
        k for k in ORDER if k in scores and scores[k][1] <= scores["current"][1] + 0.001 + 1e-12
    ]


def select(scores):
    options = eligible(scores)
    if not options:
        return "current"
    best = max(scores[k][0] for k in options)
    return next(k for k in options if scores[k][0] >= best - 0.0005)


def extra_required(scores):
    return not any(
        scores[k][0] >= scores["current"][0] + 0.010 for k in eligible(scores) if k != "rank"
    )


def tables(st, train, val, raw, group):
    """Fit Platt scaling or a joint two-logit stack only on prior out-of-fold rows."""
    if np.intersect1d(train, val).size:
        raise ValueError("Invalid stacking split")
    p = {"constant": raw["constant"][val]}
    info = {}
    enough = st.x.complete >= 3

    def add(key, cols, *, fallback=None):
        tr = train if fallback is None else train[enough[train]]
        xx = np.column_stack([_logit(raw[k][tr]) for k in cols])
        model = LogisticRegression(C=1.0, solver="lbfgs", tol=1e-9, max_iter=500)
        model.fit(xx, st.y[tr], sample_weight=weights(st.ids[tr]) * len(tr))
        vv = np.column_stack([_logit(raw[k][val]) for k in cols])
        p[key] = model.predict_proba(vv)[:, 1]
        if fallback:
            p[key] = np.where(enough[val], p[key], p[fallback])
        info[key] = dict(
            columns=cols,
            slope=model.coef_[0].tolist(),
            intercept=float(model.intercept_[0]),
            fallback=fallback,
        )

    add("rule", ["recent"])
    for suffix in ("", "_week"):
        long = f"long_{group}" + suffix
        short = f"short_{group}" + suffix
        for label, k in (
            ("current", "long"),
            ("short", "short"),
            ("B", "single"),
            ("linear", "lr"),
            ("tree", "tree"),
        ):
            add(label + suffix, [f"{k}_{group}" + suffix])
        add("A" + suffix, [long, short])
        if group == "F6":
            add("AH" + suffix, [long, "short_F6-H" + suffix], fallback="A" + suffix)
            for label, k in (("linearH", "lr"), ("treeH", "tree")):
                add(label + suffix, [k + "_F6-H" + suffix], fallback=label + suffix)
    if group == "F6":
        add("extra9", ["long_F9"])
        if "rank_F6" in raw:
            add("rank", ["rank_F6"])
    return p, info


@dataclass
class Result:
    group: str
    name: str
    idx: np.ndarray
    pred: dict
    budget: dict
    inside: np.ndarray
    oof: dict
    scores: dict
    selected: str
    meta: dict


class Banks:
    def __init__(self, home, *, with_rank=False):
        self.home = home
        self.signature = lock(home)
        self.study, self.parts = study_and_splits(home)
        self.base = json.loads((home / "v6/private/base.json").read_bytes())
        self.rank = json.loads((home / "v6/private/rank.json").read_bytes()) if with_rank else {}
        if set(self.base) != set(self.parts):
            raise ValueError("Missing registered splits")

    def read(self, cut, rank=False):
        path = path_for(self.home, cut.name, rank)
        if digest(path) != (self.rank if rank else self.base)[cut.name]:
            raise ValueError("Fold receipt mismatch")
        return read_bank(path, cut.eval, self.signature)

    def stack(self, cut, group):
        st = self.study
        raw = {}
        used = np.zeros(len(st.y), bool)
        for part in (*cut.inner, cut):
            if used[part.eval].any():
                raise ValueError("Overlapping fold predictions")
            used[part.eval] = True
            pred, _ = self.read(part)
            if group == "F6" and cut.name in self.rank:
                extra, _ = self.read(part, True)
                pred.update(extra)
            for key, p in pred.items():
                if key not in raw:
                    raw[key] = np.full(len(st.y), np.nan)
                raw[key][part.eval] = p
        inside = np.flatnonzero(used & np.isin(np.arange(len(st.y)), cut.train))
        predictions, metadata = tables(st, inside, cut.eval, raw, group)
        return predictions, metadata

    def internal(self, cut, group):
        st = self.study
        idx = np.concatenate([s.eval for s in cut.inner])
        if not np.isin(idx, cut.train).all() or np.intersect1d(idx, cut.eval).size:
            raise ValueError("Selection must stay within training")
        sub = [self.stack(s, group)[0] for s in cut.inner]
        predictions = {k: np.concatenate([a[k] for a in sub]) for k in sub[0]}
        scores = {
            k: quick(st.ids[idx], st.y[idx], predictions[k])
            for k in ("current", *ORDER)
            if k in predictions
        }
        return idx, predictions, scores

    def folds(self):
        return [s for s in self.parts.values() if "." not in s.name]

    def outer(self, cut, group):
        idx, inner, scores = self.internal(cut, group)
        choice = select(scores)
        pred, info = self.stack(cut, group)
        pred["selected"] = pred[choice].copy()
        inner["selected"] = inner[choice].copy()
        budgets = {k: budget_line(v) for k, v in inner.items()}
        return Result(group, cut.name, cut.eval, pred, budgets, idx, inner, scores, choice, info)


def trigger(home, workers):
    banks = Banks(home)
    required = []
    for cut in banks.folds():
        _, _, scores = banks.internal(cut, "F6")
        if extra_required(scores):
            required.append(cut.name)
    print("F6 rank checks triggered on training-only splits", required, flush=True)
    folder = home / "v6/private"
    atomic(folder / "triggers.json", canonical(required))
    if required:
        execute(home, workers, rank_parents=required)
    else:
        atomic(folder / "rank.json", canonical({}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    trigger(args.home, args.workers)
