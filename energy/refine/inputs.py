"""Calendar-based estimates for a single participant. No statistics across future days."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

PROTOCOL = json.loads(Path(__file__).with_name('protocol.json').read_text())
WINDOWS = tuple(PROTOCOL['windows'])
GROUPS = tuple(PROTOCOL['groups'])


@dataclass
class History:
    count: np.ndarray
    low: np.ndarray
    recent_count: np.ndarray
    recent_low: np.ndarray

    def probability(self, rate, *, recent=False):
        n, k = (self.recent_count, self.recent_low) if recent else (self.count, self.low)
        alpha = PROTOCOL['smoothing']
        return (k + alpha * rate) / (n + alpha)


def calendar(days, keys):
    """For each target D keep W prior days ending D-2 and a rule ending D-1."""
    series = days.set_index(['pid','day'], verify_integrity=True).q4
    cols = []
    for lag in range(1, max(WINDOWS)+2):
        index = pd.MultiIndex.from_arrays([keys.pid,keys.day-pd.Timedelta(days=lag)])
        cols.append(series.reindex(index).to_numpy(dtype=float))
    raw = np.stack(cols, axis=1)
    present = np.isfinite(raw)
    low = raw <= 2
    return {w:History(present[:,1:w+1].sum(1),low[:,1:w+1].sum(1),
                      present[:,:w].sum(1),low[:,:w].sum(1)) for w in WINDOWS}


def loss_weights(ids, scheme):
    """Average multiplier one. The total mass of each student is N/K in person mode."""
    from ..metrics import weights
    if scheme == 'person':
        return len(ids) * weights(ids)
    if scheme == 'day':
        return np.ones(len(ids), dtype=float)
    raise ValueError(scheme)


def design_matrix(table, history, window, *, rate=None, train=None, state=None):
    """Same columns and scaling for a plain predictor and an explicit logit offset."""
    from ..fit import prepare, _logit
    if state is not None:
        if train is not None or rate is not None or window != state['window']:
            raise ValueError('Use the training state unchanged for prediction.')
        rate = state['rate']
    elif train is None or not (0 <= rate <= 1):
        raise ValueError('Need a fold-local rate and fit rows.')
    offset = np.zeros(len(table))
    if window:
        offset = _logit(history.probability(rate))
        table = table.assign(prior_logit=offset, prior_coverage=history.count/window)
    z, scaler = prepare(table, train, state=state['scaler'] if state else None)
    return z, offset.astype('float32'), dict(rate=float(rate),window=window,scaler=scaler)
