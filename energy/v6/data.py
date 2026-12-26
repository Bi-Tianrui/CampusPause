"""V6 uses the original frozen person/day order. No user-level exports."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

from ..source import _get_dev_file, canonical
from ..diary import KEY, FIELDS, QUESTIONS, clean, pairs
from ..features import features
from ..refine.inputs import calendar
from .acquire import whitelist


@dataclass
class Diary:
    frames: dict
    complete: np.ndarray
    prior: object
    weekday: pd.DataFrame


@dataclass
class Study:
    rows: pd.DataFrame
    x: Diary
    ids: np.ndarray
    y: np.ndarray
    turns_low: np.ndarray
    days: pd.DataFrame


def build_features(daily, keys):
    base = features(daily, keys)
    frames = {k: base.tables[k] for k in ("Q1", "F6", "F6-H")}
    latest = daily[KEY + ["q7", "q8", "q9"]].copy()
    latest["day"] += pd.Timedelta(days=1)
    extra = keys[KEY].merge(latest, on=KEY, how="left", validate="1:1")
    frames["F9"] = pd.concat([frames["F6"], extra[["q7","q8","q9"]]], axis=1)
    full = daily[FIELDS["F6"]].notna().all(axis=1)
    series = daily.loc[full].set_index(KEY).q4
    counts = sum(series.reindex(pd.MultiIndex.from_arrays(
        [keys.pid, keys.day-pd.Timedelta(days=lag)])).notna().astype(int).to_numpy()
                 for lag in range(2, 9))
    week = pd.DataFrame({f"dow_bin{k}": (keys.day.dt.weekday == k).astype(int)
                         for k in range(7)}).reset_index(drop=True)
    return Diary(frames, counts, calendar(daily, keys)[28], week)


def dev_diary(home):
    """Bind every file to the original ID + receipt before loading its rows."""
    dev = whitelist(home)
    raw = home / "data/raw/dev"
    if {p.stem for p in raw.glob("*.csv")} != set(dev):
        raise ValueError("Development survey folder mismatch")
    records = [_get_dev_file(key, dev[key], raw, offline=True) for key in sorted(dev)]
    if (home/"data/manifest/files.json").read_bytes() != canonical(records):
        raise ValueError("Survey checksums changed")
    parts = []
    for i, key in enumerate(sorted(dev), 1):
        part = pd.read_csv(raw/(key+".csv"), dtype=str, encoding="utf-8-sig", keep_default_na=False)
        if (not part.PID.str.lower().eq(key).all()
                or [col.split(":")[0].lower() for col in part.columns[4:]] != QUESTIONS):
            raise ValueError("Unexpected diary schema")
        part.columns = ["pid","response","start","end",*QUESTIONS]
        part["pid"] = f"D{i:03d}"
        parts.append(part.drop(columns="response").replace("", float("nan")))
    daily, _ = clean(pd.concat(parts, ignore_index=True))
    p = pairs(daily)
    rows = p[p.F6].reset_index(drop=True)
    if (len(rows), rows.pid.nunique()) != (13857,132):
        raise ValueError("Development keys changed")
    cached = home/"data/processed/pairs.csv"
    if cached.exists():
        keys = ["pid", "day", "q4", "target", "low"]
        expected = pd.read_csv(cached, parse_dates=["day"])
        pd.testing.assert_frame_equal(expected[keys], rows[keys], check_dtype=False)
    pack = build_features(daily, rows)
    y = rows.low.to_numpy()
    return Study(rows, pack, rows.pid.to_numpy(), y, rows.q4.ge(3).to_numpy() & (y==1), daily)
