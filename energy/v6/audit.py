"""Audit fixed predictions and portable model behavior without any parameter fitting."""

import argparse
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from campuspause.runtime import FIELDS, forecast
from scripts.check_runtime import compare
from ..features import features
from ..source import canonical
from .acquire import atomic
from .analysis import write_csv
from .scores import quick
from .train import study_and_splits


def movement(y, onset, a, b):
    """Describe crossings without optimizing the 40% line on evaluation rows."""
    if (
        not (y.shape == onset.shape == a.shape == b.shape)
        or onset.dtype != bool
        or (onset & (y != 1)).any()
        or not np.isin(y, [0, 1]).all()
        or not all(((p >= 0) & (p <= 1)).all() for p in (a, b))
    ):
        raise ValueError("Incompatible outcomes or scores")
    orig, now = a >= 0.4, b >= 0.4
    add, drop = ~orig & now, orig & ~now

    def n(mask):
        return int(mask.sum())

    return dict(
        rows=len(y),
        transitions=n(onset),
        gained=n(onset & add),
        lost=n(onset & drop),
        retained=n(onset & orig & now),
        still_missed=n(onset & ~orig & ~now),
        below_0_40_within_0_03=n(onset & drop & (b >= 0.37)),
        other_gained=n(~onset & add & (y == 1)),
        other_lost=n(~onset & drop & (y == 1)),
        new_fp=n((y == 0) & add),
        old_fp_removed=n((y == 0) & drop),
    )


def simulate(days, keys):
    """Re-use real histories, mask answers or dates and check the expected path."""
    raw = {}
    for r in days.itertuples():
        d = r.day.date()
        raw[r.pid, d] = dict(
            day=d.isoformat(),
            **{q: int(getattr(r, q)) for q in FIELDS if np.isfinite(getattr(r, q))},
        )
    worst = 0.0
    sparse = 0
    for r in keys.itertuples():
        d, target = r.day.date(), r.day.date().isoformat()
        history = {
            lag: raw[r.pid, k]
            for lag in range(1, 30)
            if (r.pid, k := d - timedelta(days=lag)) in raw
        }
        sparse += sum(set(FIELDS) <= set(row) for lag, row in history.items() if 2 <= lag <= 8) < 3
        full = list(history.values())
        if set(FIELDS) - set(history[1]):
            raise ValueError("Only complete yesterday records can be masked")
        light = [dict(q4=row["q4"], day=row["day"]) for row in full]
        missed = [row for k, row in history.items() if k != 1]
        gaps = [row for k, row in history.items() if k % 3 == 1]
        if forecast(missed, target, "full") is not None:
            raise ValueError("Inferred missing yesterday")
        all_light = forecast(light, target, "full")
        latest_only = forecast([full[0], *light[1:]], target, "full")
        gapped = forecast(gaps, target, "full")
        if (
            not all_light["fallback"]
            or latest_only["fallback"]
            or gapped["fallback"]
            or gapped["observations"] != len(gaps) - 1
        ):
            raise ValueError("Changed the intended input branch")
        for answer, reference in (
            (all_light, forecast(full, target, "light")),
            (latest_only, forecast(full, target, "full")),
            (gapped, forecast(list(reversed(gaps)), target, "full")),
        ):
            worst = max(worst, abs(answer["probability"] - reference["probability"]))
    if worst != 0.0:
        raise ValueError("Inexact sparse-day fallback")
    return dict(
        rows=len(keys),
        all_light_to_full=len(keys),
        only_latest_full=len(keys),
        missing_yesterday=len(keys),
        sparse_prior=sparse,
        gaps=len(keys),
        max_abs=worst,
    )


def audit(home):
    s, parts = study_and_splits(home)
    root = home / "v6"
    out = root / "summary"
    rows, by_slot = [], []
    windows = [parts[key] for key in ("T1", "T2", "T3")]
    idx = np.concatenate([part.eval for part in windows])
    sections = {"all": np.ones(len(idx), bool)}
    for f in windows:
        sections[f.name] = np.isin(idx, f.eval)
    y, onset = s.y[idx], s.turns_low[idx]
    for group in ("Q1", "F6", "09", "12"):
        path = f"diary_{group}_time" if group in {"Q1", "F6"} else f"sleep_{int(group)}_30_time"
        with np.load(root / "private" / (path + ".npz"), allow_pickle=False) as a:
            np.testing.assert_array_equal(a["idx"], idx)
            reference = [("current", "selected"), ("archive", "selected")]
            if "ready" in a:
                reference = [("diary", "values"), ("availability", "values")]
                for branch in ("values", "availability", "values_nn", "availability_nn"):
                    np.testing.assert_array_equal(a["diary"][~a["ready"]], a[branch][~a["ready"]])
            for key, mask in sections.items():
                for src, dst in reference:
                    rows.append(
                        dict(
                            group=group,
                            section=key,
                            reference=src,
                            candidate=dst,
                            **movement(y[mask], onset[mask], a[src][mask], a[dst][mask]),
                        )
                    )
                if "ready" in a:
                    match = mask & a["ready"]
                    ids = s.ids[idx[match]]
                    for branch in ["diary", "availability", "values"]:
                        pr = a[branch][match]
                        auc, brier = quick(ids, y[match], pr)
                        by_slot.append(
                            dict(
                                hour=int(group),
                                section=key,
                                method=branch,
                                pairs=len(pr),
                                people=len(np.unique(ids)),
                                within_auc=auc,
                                brier=brier,
                                brier_day=np.mean((pr - y[match]) ** 2),
                                mean_day=pr.mean(),
                                low_rate_day=y[match].mean(),
                            )
                        )
    write_csv(out, "threshold_crossings", rows)
    write_csv(out, "sleep_matched_periods", by_slot)
    report = compare(SimpleNamespace(days=s.days, frame=s.rows, f=features(s.days, s.rows)))
    if any(v["max_abs"] >= 1e-7 or v["threshold_disagreements"] for v in report.values()):
        raise ValueError("Portable inference does not meet V6 tolerances")
    report["sparse_checks"] = simulate(s.days, s.rows)
    atomic(out / "runtime_parity.json", canonical(report))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path, required=True)
    audit(cli.parse_args().home)
