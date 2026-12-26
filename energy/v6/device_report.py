"""Paired F6-only experiment at pre-registered cutoffs with explicit no-device rows."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from multiprocessing import get_context
import os
from pathlib import Path
import time

import numpy as np

from .acquire import atomic
from .analysis import write_csv
from .device import corrections
from .diary import Banks, budget_line
from .gates import device_gate, SCHEMES
from .scores import summary, compare
from .sleep import TIMES, load_sleep, snapshot
from .train import digest
from ..source import canonical


@lru_cache(maxsize=1)
def prepare(home):
    audit = home / "v6/summary/diary_decision.json"
    decide = json.loads(audit.read_bytes())
    b = Banks(home, with_rank=True)
    if b.signature != decide["signature"]:
        raise ValueError("Mismatched base experiment")
    f = b.study
    rec, people, _ = load_sleep(home)
    snaps = {k: snapshot(rec, f.rows, people, *k) for k in TIMES}
    return b, decide["models"]["F6"], snaps


def one_fold(home, key):
    b, decision, snaps = prepare(home)
    s = b.study
    f = b.outer(b.parts[key], "F6")
    if decision["chosen_folds"][key] != f.selected:
        raise ValueError("Changed training-only selector")
    method = "selected" if decision["passed"] else "current"
    base = np.full(len(s.y), np.nan)
    base[f.inside] = f.oof[method]
    base[f.idx] = f.pred[method]
    dates = s.rows.day.to_numpy() if key.startswith("T") else None
    results = {}
    for slot, snap in snaps.items():
        pred, info = corrections(s.ids, s.y, base, snap, f.inside, f.idx, dates=dates)
        full = {k: p[f.idx] for k, p in pred.items()}
        budget = {k: budget_line(p[f.inside]) for k, p in pred.items()}
        matched = {k: budget_line(p[f.inside[snap.ok[f.inside]]]) for k, p in pred.items()}
        results[slot] = dict(pred=full, budget=budget, matched=matched, info=info)
    return key, results


def generate(home, workers):
    if not 1 <= workers <= 6:
        raise ValueError("Choose up to 6 workers")
    b, decision, snaps = prepare(home)
    s = b.study
    start = time.monotonic()
    print("Device experiment. Diary pipeline:", decision["active"], flush=True)
    results = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        tasks = [pool.submit(one_fold, home, f.name) for f in b.folds()]
        for task in as_completed(tasks):
            key, rows = task.result()
            results[key] = rows
            print(
                "completed",
                len(results),
                "of",
                len(tasks),
                f"{time.monotonic() - start:.1f}s",
                flush=True,
            )
    stats, gains, curves, availability, coefficients = [], [], [], [], []
    reports = {}
    for (h, delay), snap in snaps.items():
        adjusted = {}
        matched = {}
        availability_gain = {}
        on_all = {}
        worst = 0.0
        for scheme in SCHEMES:
            prefix = "G" if scheme == "group" else "T"
            cuts = [cut for cut in b.folds() if cut.name.startswith(prefix)]
            idx = np.concatenate([c.eval for c in cuts])
            parts = [results[c.name][h, delay] for c in cuts]
            p = {k: np.concatenate([a["pred"][k] for a in parts]) for k in parts[0]["pred"]}
            timely = snap.ok[idx]
            saved = dict(idx=idx, **p, ready=timely)
            for cut, item in zip(cuts, parts, strict=True):
                for name, info in item["info"].items():
                    for label, num in zip(
                        ["intercept", *info["features"]], info["coefficients"], strict=True
                    ):
                        coefficients.append(
                            dict(
                                hour=h,
                                latency=delay,
                                fold=cut.name,
                                branch=name,
                                fit=info["fit"],
                                feature=label,
                                coefficient=num,
                            )
                        )
                if prefix == "T":
                    for name in p:
                        sub_idx = cut.eval
                        curves.append(
                            dict(
                                hour=h,
                                latency=delay,
                                fold=cut.name,
                                branch=name,
                                **summary(
                                    s.ids[sub_idx],
                                    s.y[sub_idx],
                                    s.turns_low[sub_idx],
                                    item["pred"][name],
                                    item["budget"][name],
                                ),
                            )
                        )
            with np.load(home / "v6/private" / f"diary_F6_{scheme}.npz", allow_pickle=False) as ds:
                expected = ds["selected" if decision["passed"] else "current"]
                np.testing.assert_array_equal(ds["idx"], idx)
                np.testing.assert_array_equal(expected, p["diary"])
            for k in p:
                worst = max(worst, float(abs(p[k][~timely] - p["diary"][~timely]).max(initial=0)))
            for observed in (True, False):
                active = idx[timely == observed]
                availability.append(
                    dict(
                        hour=h,
                        latency=delay,
                        scheme=scheme,
                        available=observed,
                        pairs=len(active),
                        low=int(s.y[active].sum()),
                        low_rate=s.y[active].mean(),
                        transition_days=int(s.turns_low[active].sum()),
                    )
                )
            for subset, mask in (("all", np.ones(len(idx), bool)), ("matched", timely)):
                group = idx[mask]
                ids, y, on = s.ids[group], s.y[group], s.turns_low[group]
                meta = dict(hour=h, latency=delay, scheme=scheme, subset=subset)
                metrics = {}
                for method, scores in p.items():
                    q = "budget" if subset == "all" else "matched"
                    lines = np.concatenate(
                        [
                            np.full(len(c.eval), item[q][method])
                            for c, item in zip(cuts, parts, strict=True)
                        ]
                    )
                    saved[q + "_" + method] = lines
                    row = summary(ids, y, on, scores[mask], lines[mask])
                    metrics[method] = row
                    stats.append(dict(meta, method=method, **row))
                for ref, cand in (
                    ("diary", "availability"),
                    ("diary", "values"),
                    ("availability", "values"),
                    ("diary", "availability_nn"),
                    ("diary", "values_nn"),
                    ("availability_nn", "values_nn"),
                ):
                    delta = compare(ids, y, p[ref][mask], p[cand][mask])
                    gains.append(dict(meta, ref=ref, method=cand, **delta))
                    if cand == "values":
                        if ref == "diary" and subset == "all":
                            on_all[scheme] = delta
                        elif ref == "diary":
                            matched[scheme] = delta
                        elif subset == "matched":
                            availability_gain[scheme] = delta
                if subset == "all" and scheme == "time":
                    adjusted = metrics
            np.savez_compressed(home / "v6/private" / f"sleep_{h}_{delay}_{scheme}.npz", **saved)
        gates = device_gate(
            matched, availability_gain, on_all, adjusted["diary"], adjusted["values"], worst
        )
        reports[f"{h}_{delay}"] = dict(
            gates=gates,
            max_absent_difference=worst,
            passes=all(gates.values()),
            primary=(h, delay) == (9, 30),
            matched_vs_diary=matched,
            matched_vs_available=availability_gain,
            all_vs_diary=on_all,
        )
    out = home / "v6/summary"
    for name, rows in (
        ("sleep_scores", stats),
        ("sleep_gains", gains),
        ("sleep_periods", curves),
        ("sleep_availability", availability),
        ("sleep_corrections", coefficients),
    ):
        write_csv(out, name, rows)
    primary = reports["9_30"]["passes"]
    second = primary and reports["12_30"]["passes"]
    result = dict(
        diary=decision["active"],
        experiment=reports,
        use_at_09=primary,
        use_at_12=second,
        receipts={
            f: digest(Path(__file__).parent / f)
            for f in [
                "sleep.py",
                "device.py",
                "device_report.py",
                "scores.py",
                "gates.py",
                "diary.py",
            ]
        },
        diary_sha256=digest(out / "diary_decision.json"),
        device_sha256=digest(home / "v6/sleep_dev/receipts.json"),
    )
    atomic(out / "sleep_decision.json", canonical(result))
    print("Adopt at 09/12", primary, second, flush=True)
    for slot in ("9_30", "12_30"):
        print(slot, reports[slot]["gates"])


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=3)
    args = cli.parse_args()
    generate(args.home, args.workers)
