"""Retrospective wearable experiment. Never infer wear or actual sync times."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from .acquire import atomic, verify, whitelist
from ..diary import KEY

COLUMNS = (
    "local_date_time",
    "local_start_date_time",
    "local_end_date_time",
    "minutes_asleep",
    "efficiency",
    "minutes_in_bed",
    "is_main_sleep",
)
AVAIL = ["n_history", "has_baseline"]
MEASURED = ["minutes_asleep", "delta_sleep", "delta_wake", "efficiency"]
TIMES = ((9, 30), (12, 30), (9, 0), (9, 60), (12, 0), (12, 60))


@dataclass
class Snapshot:
    values: pd.DataFrame
    ok: np.ndarray
    reason: np.ndarray

    def coverage(self, rows):
        counts = pd.Series(self.reason).value_counts()
        return dict(
            pairs=len(rows),
            people=rows.pid.nunique(),
            ready_people=rows.loc[self.ok, "pid"].nunique(),
            enough=int((self.ok & self.values.has_baseline.eq(1)).sum()),
            **{
                k: int(counts.get(k, 0))
                for k in ("ready", "no_file", "no_main", "late", "delay", "invalid", "conflict")
            },
        )


def clean_main(frame):
    main = frame.is_main_sleep.astype(str).str.lower().isin({"true", "1", "1.0"})
    x = frame.loc[main, ["pid", *COLUMNS]].drop(columns="is_main_sleep").copy()
    for col in COLUMNS[:3]:
        x[col] = pd.to_datetime(x[col], format="mixed", errors="coerce")
    for col in COLUMNS[3:-1]:
        x[col] = pd.to_numeric(x[col], errors="coerce")
    # Keep unknown/bad records out of the fit. Keep an audit of the reason.
    x["day"] = x.local_end_date_time.dt.normalize()
    x["wake"] = (x.local_end_date_time - x.day).dt.total_seconds() / 60
    delta = (x.local_end_date_time - x.local_start_date_time).dt.total_seconds() / 60
    x["valid"] = (
        x.day.eq(x.local_date_time.dt.normalize())
        & x.minutes_asleep.gt(0)
        & x.minutes_asleep.le(x.minutes_in_bed)
        & x.efficiency.between(0, 100)
        & x.minutes_in_bed.between(1, 1440)
        & delta.between(1, 1440)
        & (delta - x.minutes_in_bed).abs().lt(1)
    )
    duplicate = x.duplicated()
    stats = dict(
        records=len(frame),
        main=int(main.sum()),
        non_main=int((~main).sum()),
        invalid=int((~x.valid).sum()),
        missing_end=int(x.day.isna().sum()),
        zero_minutes=int(x.minutes_asleep.eq(0).sum()),
        date_mismatch=int(x.day.ne(x.local_date_time.dt.normalize()).sum()),
        duplicates=int(duplicate.sum()),
    )
    return x.loc[~duplicate & x.day.notna()].reset_index(drop=True), stats


def resolve(frame):
    """Reduce only the records already visible at the specified cutoff."""
    multi = frame.duplicated(KEY, keep=False)
    first = frame[~multi].copy()
    first["conflict"] = False
    if not multi.any():
        return first.set_index(KEY, verify_integrity=True)
    more = []
    for _, group in frame[multi].groupby(KEY):
        group = group.sort_values("local_start_date_time")
        starts = group.local_start_date_time.to_numpy()
        ends = group.local_end_date_time.to_numpy()
        conflict = (starts[1:] < ends[:-1]).any()
        top = group.sort_values(["minutes_asleep", "local_end_date_time"]).iloc[[-1]]
        more.append(top.assign(conflict=bool(conflict)))
    return pd.concat([first, *more]).set_index(KEY, verify_integrity=True)


def snapshot(records, keys, has_file, hour, latency):
    if (hour, latency) not in TIMES:
        raise ValueError("Unregistered sleep clock")
    idx = pd.MultiIndex.from_frame(keys[KEY])
    deadline = hour * 60
    via = records.wake + latency <= deadline
    filtered = records[via & records.valid]
    cur = resolve(filtered).reindex(idx).reset_index()

    # Availability features only. Categories used for audit must not become predictors.
    def has(mask):
        return idx.isin(pd.MultiIndex.from_frame(records.loc[mask, KEY]))

    any_main = idx.isin(pd.MultiIndex.from_frame(records[KEY]))
    conflict = cur.conflict.eq(True).to_numpy()
    reasons = np.select(
        [
            ~keys.pid.isin(has_file),
            ~any_main,
            ~has(records.wake <= deadline),
            ~has(via),
            conflict,
            cur.minutes_asleep.isna(),
        ],
        ["no_file", "no_main", "late", "delay", "conflict", "invalid"],
        default="ready",
    )
    ok = reasons == "ready"
    # All records from the previous 14 calendar days have cleared any of the
    # modelled delays by 09:00. Do not confine history to prior early risers.
    history = resolve(records[records.valid])
    history = history[~history.conflict][["minutes_asleep", "wake"]]
    lag = np.stack(
        [
            history.reindex(
                pd.MultiIndex.from_arrays([keys.pid, keys.day - pd.Timedelta(days=k)])
            ).to_numpy(float)
            for k in range(1, 15)
        ],
        1,
    )
    n = np.isfinite(lag[:, :, 0]).sum(1)
    # Unwrap the wake clock around 08:00 so 23:55 and 00:05 remain adjacent.
    lag[:, :, 1] = (lag[:, :, 1] + 240) % 1440 - 240
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        med = np.nanmedian(lag, axis=1)
    med[n < 3, :] = np.nan
    values = pd.DataFrame(
        dict(
            n_history=n,
            has_baseline=(n >= 3).astype(float),
            minutes_asleep=cur.minutes_asleep,
            delta_sleep=cur.minutes_asleep - med[:, 0],
            delta_wake=(cur.wake - med[:, 1] + 720) % 1440 - 720,
            efficiency=cur.efficiency,
        )
    )
    values.loc[~ok, MEASURED] = np.nan
    return Snapshot(values, ok, reasons)


def load_sleep(home):
    receipts = verify(home)
    mapping = {p: f"D{j:03d}" for j, p in enumerate(sorted(whitelist(home)), 1)}
    frames = []
    for pid in sorted(receipts):
        path = home / "v6/sleep_dev" / (pid + ".csv")
        d = pd.read_csv(path, usecols=list(COLUMNS), encoding="utf-8-sig")
        frames.append(d.assign(pid=mapping[pid]))
    records, audit = clean_main(pd.concat(frames, ignore_index=True))
    return (
        records,
        {mapping[p] for p in receipts},
        dict(
            audit,
            files=len(receipts),
            lfs=sum(f["lfs"] for f in receipts.values()),
            bytes=sum(f["bytes"] for f in receipts.values()),
        ),
    )


def audit_sleep(home):
    from .data import dev_diary

    study = dev_diary(home)
    data, participants, audit = load_sleep(home)
    rows = study.rows
    coverage = []
    for hour, delay in TIMES:
        x = snapshot(data, rows, participants, hour, delay)
        for subset, mask in [
            ("group", np.ones(len(rows), bool)),
            ("forward", rows.day.ge("2022-01-01").to_numpy()),
        ]:
            s = Snapshot(x.values.loc[mask].reset_index(drop=True), x.ok[mask], x.reason[mask])
            counts = s.coverage(rows[mask].reset_index(drop=True))
            if counts["pairs"] != sum(counts[k] for k in np.unique(s.reason)):
                raise ValueError("Mismatch in sleep join audit")
            coverage.append(dict(hour=hour, simulated_latency=delay, subset=subset, **counts))
    result = dict(audit=audit, coverage=coverage)
    atomic(home / "v6/sleep_audit.json", json.dumps(result, indent=2, default=int).encode())
    print(audit)
    print(pd.DataFrame(coverage).to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--home", required=True, type=Path)
    audit_sleep(cli.parse_args().home)
