"""Aggregate only. Keep row predictions under the private experiment home."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..run import read_prediction
from ..source import ROOT, canonical
from .acquire import atomic
from .diary import Banks, select
from .gates import SCHEMES, diary_gate
from .scores import compare, summary
from .train import digest


def write_csv(folder, name, lines):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = pd.DataFrame(lines)
    content = data.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    atomic(folder / (name + ".csv"), content.encode("utf-8-sig"))


def receipt(home):
    """Verify archival compatibility. A public text-only edit changed the V5 signature."""
    private = home / "results/private/refine/signature.json"
    sig = json.loads(private.read_bytes())
    expected = json.loads((home / "results/refine/selection.json").read_bytes())
    if expected["sha256"] != digest(private):
        raise ValueError("Unverified historical run")
    for k, v in sig["sha256"].items():
        if k == "docs/实验约定.md":
            sig["sha256"][k] = digest(ROOT / k)
        elif digest((home if k.startswith("data/") else ROOT) / k) != v:
            raise ValueError("Training material incompatible with archive")
    manifest = json.loads((ROOT / "models/energy/manifest.json").read_bytes())
    if hashlib.sha256(canonical(sig)).hexdigest() != manifest["training_sha256"]:
        raise ValueError("Unexpected historical model signature")
    return manifest["training_sha256"]


def legacy(home, group, fold):
    name = f"{fold.name}_residual_{group}_28_day.npz"
    data = read_prediction(home / "results/private/refine/runs/main" / name)
    if (
        not np.array_equal(data["idx"], fold.idx)
        or data["meta"]["spec"] != dict(family="residual", group=group, window=28, weighting="day")
        or data["meta"]["fold"] != fold.name
    ):
        raise ValueError("Archive is not aligned")
    return data["cal"]


def evaluate_diary(home):
    banks = Banks(home, with_rank=True)
    st = banks.study
    out = home / "v6/summary"
    dec = dict(signature=banks.signature, release=receipt(home), models={})
    scores, gains, split_scores, selections, stages, exposure, seedlogs = [], [], [], [], [], [], []
    triggered = json.loads((home / "v6/private/triggers.json").read_bytes())
    if set(banks.rank) != {key for key in banks.parts if key.split(".")[0] in triggered}:
        raise ValueError("Wrong folds for the fallback experiment")
    for group in ("Q1", "F6"):
        results = [banks.outer(c, group) for c in banks.folds()]
        for f in results:
            if group == "F6" and f.name in triggered and f.selected not in (None, ""):
                # Inactive folds never pay for or select a ranking loss.
                if "rank" not in f.pred:
                    raise ValueError("Missing triggered ranking experiment")
            archived = legacy(home, group, f)
            if f.name.startswith("G"):
                np.testing.assert_allclose(f.pred["current"], archived, rtol=0, atol=1e-10)
            f.pred["archive"] = archived
            f.budget["archive"] = np.nan
            if group == "F6" and "rank" not in f.pred:
                # Reference for the conditional experiment. When not triggered
                # keep the A/B choice from that fold, not an untrained model.
                f.pred["rank_if_needed"] = f.pred["selected"]
                f.budget["rank_if_needed"] = f.budget["selected"]
            elif group == "F6":
                f.pred["rank_if_needed"] = f.pred["rank"]
                f.budget["rank_if_needed"] = f.budget["rank"]
            for k, (auc, brier) in f.scores.items():
                selections.append(
                    dict(
                        group=group,
                        fold=f.name,
                        method=k,
                        auc=auc,
                        brier=brier,
                        chosen=k == f.selected,
                        budget=f.budget[k],
                        inner_n=len(f.inside),
                    )
                )
            stages.append(
                dict(
                    group=group,
                    fold=f.name,
                    method=f.selected,
                    rank_triggered=f.name in triggered and group == "F6",
                )
            )
            for method, p in f.pred.items():
                if method.startswith(("A", "B")) or method in (
                    "current",
                    "selected",
                    "archive",
                    "rank",
                ):
                    detail = summary(
                        st.ids[f.idx], st.y[f.idx], st.turns_low[f.idx], p, f.budget[method]
                    )
                    if method == "archive":
                        for k in [k for k in detail if k.startswith("budget")]:
                            detail.pop(k)
                    split_scores.append(dict(group=group, fold=f.name, method=method, **detail))
            for key, meta in f.meta.items():
                if key.startswith("A"):
                    exposure.append(
                        dict(
                            group=group,
                            fold=f.name,
                            method=key,
                            long_coef=meta["slope"][0],
                            short_coef=meta["slope"][1],
                            intercept=meta["intercept"],
                        )
                    )
            if group == "F6":
                _, traces = banks.read(banks.parts[f.name])
                if f.name in triggered:
                    traces.update(banks.read(banks.parts[f.name], True)[1])
                seedlogs.extend(
                    dict(fold=f.name, method=k, **log) for k, v in traces.items() for log in v
                )

        all_metrics, all_gains, prior_gains = {}, {}, {}
        for scheme in SCHEMES:
            prefix = "T" if scheme == "time" else "G"
            folds = [f for f in results if f.name.startswith(prefix)]
            idx = np.concatenate([r.idx for r in folds])
            if len(np.unique(idx)) != len(idx) or len(idx) != (9053 if prefix == "T" else 13857):
                raise ValueError("Overlapping or incomplete development scores")
            ids, y, on = st.ids[idx], st.y[idx], st.turns_low[idx]
            keys = sorted(set.intersection(*(set(f.pred) for f in folds)))
            arrays = {key: np.concatenate([r.pred[key] for r in folds]) for key in keys}
            arrays.update({"idx": idx})
            curves = {}
            for k in keys:
                p = arrays[k]
                b = np.concatenate([np.full(len(f.idx), f.budget[k]) for f in folds])
                curves[k] = summary(ids, y, on, p, b)
                if k == "archive":
                    for name in [n for n in curves[k] if n.startswith("budget")]:
                        curves[k].pop(name)
                else:
                    arrays["budget_" + k] = b
                scores.append(dict(group=group, scheme=scheme, method=k, **curves[k]))
                if k != "current":
                    d = compare(ids, y, arrays["current"], p)
                    gains.append(
                        dict(group=group, scheme=scheme, method=k, reference="current", **d)
                    )
                    if k == "selected":
                        all_gains[scheme] = d
            prior_gains[scheme] = compare(ids, y, arrays["archive"], arrays["selected"])
            gains.append(
                dict(
                    group=group,
                    scheme=scheme,
                    method="selected",
                    reference="archive",
                    **prior_gains[scheme],
                )
            )
            np.savez_compressed(home / "v6/private" / f"diary_{group}_{scheme}.npz", **arrays)
            all_metrics[scheme] = curves
        current, candidate = all_metrics["time"]["current"], all_metrics["time"]["selected"]
        gate = diary_gate(all_gains, current, candidate)
        old = all_metrics["time"]["archive"]
        vs_old = diary_gate(
            prior_gains, dict(old, budget_recall=current["budget_recall"]), candidate
        )
        for k, v in vs_old.items():
            if k != "budget":
                gate["archive_" + k] = v
        # Choice for production, if the nested procedure qualifies. Never cherry-pick
        # a column simply because its post-hoc validation performance looks best.
        choices = {
            k: (v["within_auc"], v["brier"])
            for k, v in all_metrics["group"].items()
            if k not in ("rank_if_needed", "rank", "selected")
        }
        if all(f.name in triggered for f in results if f.name.startswith("G")) and group == "F6":
            choices["rank"] = tuple(
                all_metrics["group"]["rank"][k] for k in ("within_auc", "brier")
            )
        accepted = all(gate.values())
        dec["models"][group] = dict(
            passed=accepted,
            gates=gate,
            active=select(choices) if accepted else "current",
            chosen_folds={f.name: f.selected for f in results},
            vs_matched=all_gains,
            vs_release=prior_gains,
        )
    for name, rows in [
        ("diary_scores", scores),
        ("diary_gains", gains),
        ("diary_folds", split_scores),
        ("inner_validation", selections),
        ("fold_choices", stages),
        ("stack_weights", exposure),
        ("seed_summary", seedlogs),
    ]:
        write_csv(out, name, rows)
    atomic(out / "diary_decision.json", canonical(dec))
    print(json.dumps(dec["models"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, required=True)
    evaluate_diary(parser.parse_args().home)
