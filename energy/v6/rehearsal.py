"""Exercise the locked local prediction and metric path using synthetic people only.

There is no data-download or file-input option here. The rehearsal checks the
scoring pipeline, not the performance of the model on new participants.
"""

import argparse
import json
from datetime import timedelta

import numpy as np
import pandas as pd

from campuspause.runtime import FIELDS, forecast, load_network
from ..diary import QUESTIONS, clean, pairs
from .scores import compare, summary


def synthetic():
    rows = []
    for i in range(4):
        for j in range(35):
            day = pd.Timestamp("2024-02-10") + pd.Timedelta(days=j)
            answers = {k: 1 + (i + 2 * j + n) % 5 for n, k in enumerate(QUESTIONS)}
            answers["q4"] = 1 + i % 2 if j % 4 == 3 else 3 + i % 3
            rows.append(
                dict(
                    pid=f"demo-{i}",
                    start=day + pd.Timedelta(hours=19),
                    end=day + pd.Timedelta(hours=19, minutes=2),
                    **answers,
                )
            )
    return pd.DataFrame(rows)


def infer(daily, targets):
    """Use portable release weights. Do not pass target answers to forecast()."""
    history = {}
    for r in daily.itertuples():
        d = r.day.date()
        history[r.pid, d] = dict(
            day=str(d), **{k: int(getattr(r, k)) for k in FIELDS if pd.notna(getattr(r, k))}
        )
    if len(history) != len(daily):
        raise ValueError("Non-unique diary day")
    model, _, threshold = load_network("light")
    rate = model["preprocess"]["rate"]
    if threshold != 0.4 or load_network("full")[2] != threshold:
        raise ValueError("Unexpected operating threshold")
    predictions = dict(constant=[], rule28=[], light=[], full=[])
    for key in targets[["pid", "day"]].itertuples():
        target = key.day.date()
        prior = {
            lag: history[key.pid, src]
            for lag in range(1, 30)
            if (key.pid, src := target - timedelta(days=lag)) in history
        }
        recent = [r["q4"] for lag, r in prior.items() if lag <= 28]
        predictions["constant"].append(rate)
        predictions["rule28"].append((sum(v <= 2 for v in recent) + 3 * rate) / (len(recent) + 3))
        for mode in ("light", "full"):
            decision = forecast(list(prior.values()), str(target), mode)
            if decision is None or decision["fallback"] or decision["mode"] != mode:
                raise ValueError("Missing full yesterday answers on a paired row")
            predictions[mode].append(decision["probability"])
    return {k: np.array(v, dtype=float) for k, v in predictions.items()}


def score(daily, targets):
    if not len(targets) or not targets.F6.all() or targets.duplicated(["pid", "day"]).any():
        raise ValueError("Require unique, complete common prediction keys")
    predictions = infer(daily, targets)
    truth = targets.low.to_numpy()
    onset = (targets.q4.to_numpy() >= 3) & (truth == 1)
    ids = targets.pid.to_numpy()
    metrics = {}
    for name, p in predictions.items():
        # Only the actual 40% policy is in the deployment artifact. Do not
        # estimate or report a new budget threshold from evaluation outcomes.
        values = summary(ids, truth, onset, p, 0.4)
        metrics[name] = {k: v for k, v in values.items() if not k.startswith("budget_")}
    diffs = {}
    for a, b in (("constant", "light"), ("rule28", "light"), ("rule28", "full"), ("light", "full")):
        if metrics[a]["auc_students"] >= 2:
            diffs[f"{b}_vs_{a}"] = compare(ids, truth, predictions[a], predictions[b])
    return metrics, diffs


def rehearsal():
    days, _ = clean(synthetic())
    eligible = pairs(days)
    targets = eligible.loc[eligible.F6]
    metrics, deltas = score(days, targets)
    cut = targets.day.sort_values().iloc[len(targets) // 2]
    early = targets.loc[targets.day <= cut]
    altered = days.copy()
    altered.loc[altered.day >= cut, list(FIELDS)] = 5
    reference = infer(days, early)
    other = infer(altered, early)
    for key, stats in metrics.items():
        np.testing.assert_array_equal(reference[key], other[key])
        if stats["tp"] + stats["fp"] + stats["fn"] + stats["tn"] != len(targets):
            raise ValueError("Confusion matrix size mismatch")
    if len(deltas) != 4 or any(v["n_brier"] != 4 for v in deltas.values()):
        raise ValueError("Synthetic paired comparisons incomplete")
    return dict(
        input="synthetic",
        people=metrics["light"]["people"],
        paired_days=len(targets),
        onsets=metrics["light"]["new_days"],
        models=list(metrics),
        threshold=0.4,
        future_rows_ignored=True,
        paired_comparisons=len(deltas),
    )


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(rehearsal(), indent=2))
