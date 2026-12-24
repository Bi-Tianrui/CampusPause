"""As-of joins on the local calendar. No target fields in the output."""
from dataclasses import dataclass
import numpy as np
import pandas as pd

from .diary import CATEGORIES, FIELDS, KEY

@dataclass
class Inputs:
    tables: dict[str, pd.DataFrame]
    smooth_n: np.ndarray
    smooth_k: np.ndarray
    sequence: np.ndarray
    observed: np.ndarray
    last: np.ndarray


def _sequence(raw):
    """D-8..D-2 in order. Channel masks, gap in days / 8, 1 means no prior visit."""
    visible = np.isfinite(raw)
    observed = visible[:, :-1, 0]
    parts = []
    for j, q in enumerate(FIELDS['F6']):
        values = raw[:, :, j]
        if q in CATEGORIES:
            parts.extend(values == k for k in range(1, 7))
        else:
            parts.append(np.where(visible[:, :, j], (values - 3) / 2, 0))
    encoded = np.stack(parts, axis=2)
    gaps = np.ones_like(raw[:, :, 0])
    for t in range(1, 8):
        gaps[:, t] = np.where(observed[:, t-1], 1/8, np.minimum(1., gaps[:, t-1]+1/8))
    seq = np.concatenate((encoded[:, :-1], visible[:, :-1], gaps[:, :-1, None]), axis=2)
    last = np.column_stack((encoded[:, -1], gaps[:, -1]))
    return seq.astype('float32'), observed, last.astype('float32')


def features(daily, keys):
    """Produce features in keys' row order. Keys refer to prediction day D."""
    fields = FIELDS['F6']
    lookup = daily.set_index(KEY, verify_integrity=True)[fields]
    lags = []
    for lag in range(8, 0, -1):
        idx = pd.MultiIndex.from_arrays([keys.pid, keys.day - pd.Timedelta(days=lag)], names=KEY)
        lags.append(lookup.reindex(idx).to_numpy(float))
    raw = np.stack(lags, axis=1)
    prior, yesterday = raw[:, :-1], raw[:, -1]
    series = prior[:, :, 0]
    count = np.isfinite(series).sum(1)
    nonzero = np.where(count > 0, count, np.nan)
    base = pd.DataFrame({
        'q4': yesterday[:, 0], 'q4_mean': np.nansum(series, 1) / nonzero,
        'q4_n': count, 'q4_low': (series <= 2).sum(1) / nonzero,
        'q4_has': (count > 0).astype(int),
    })
    base['q4_delta'] = base['q4'] - base['q4_mean']  # shared re-expression of Q4
    current, history = {}, {}
    for j, q in enumerate(fields[1:], start=1):
        values, last = prior[:, :, j], yesterday[:, j]
        n = np.isfinite(values).sum(1)
        denom = np.where(n > 0, n, np.nan)
        h = {q + '_n': n, q + '_has': (n > 0).astype(int)}
        if q in CATEGORIES:
            current[q] = {f'{q}_bin{k}': (last == k).astype(int) for k in range(1, 7)}
            h.update({f'{q}_freq{k}': (values == k).sum(1) / denom for k in range(1, 7)})
        else:
            current[q] = {q: last}
            h[q + '_mean'] = np.nansum(values, 1) / denom
            h[q + '_delta'] = last - h[q + '_mean']
        history[q] = h
    tables = {}
    for name, allowed in FIELDS.items():
        table = base.copy()
        for q in allowed[1:]:
            table = table.assign(**current[q])
        tables[name] = table
        if name in {'B3', 'F6'}:
            for q in allowed[1:]:
                table = table.assign(**history[q])
            tables[name + '-H'] = table
    smooth = raw[:, -7:, 0]
    return Inputs(tables, np.isfinite(smooth).sum(1), (smooth <= 2).sum(1), *_sequence(raw))
